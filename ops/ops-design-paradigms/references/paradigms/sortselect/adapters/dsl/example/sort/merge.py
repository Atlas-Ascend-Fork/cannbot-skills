# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with
# the License.
# THIS SOFTWARE IS PROVIDED BY ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


"""共享归并常量、4 路归并逐级操作与按可用 UB 的容量求解。"""

import cannbotdsl as cb
from cannbotdsl import reg

from sort_common import BF16_INFINITY_BITS, FP16_INFINITY_BITS, dtype_bytes

VBSORT_LANE = 32
MERGE_RECORD_ALIGN = 64
VBSORT_REPEAT_MAX = 255
VMRGSORT4_SRC_MAX = 4095
MERGE_ONE_MAX_LENGTH = 4 * 2048


def align_up(value, alignment):
    return (value + alignment - 1) // alignment * alignment


def merge_tree_plan(width):
    """vbitsort 之后各层的 4 路归并操作；width 须为 VBSORT_LANE 的整数倍。

    每级操作：("p", 目的起点, 段长, 组数, 输出长) 等长 4 路打包归并；
    ("m", 目的起点, [(源起点, 段长), ...], 有效掩码, 1, 输出长) 不足 4 路归并；
    ("c", 目的起点, 源起点, 段长) 整段搬运。
    """
    if width <= 0 or width % VBSORT_LANE:
        raise ValueError("merge tree width must be a positive multiple of 32 records")
    runs = [(i * VBSORT_LANE, VBSORT_LANE) for i in range(width // VBSORT_LANE)]
    levels = []
    while len(runs) > 1:
        run = runs[0][1]
        uniform = 0
        while uniform < len(runs) and runs[uniform][1] == run:
            uniform += 1
        groups = uniform // 4
        ops, outputs = [], []
        if groups:
            span = 4 * run
            ops.append(("p", 0, run, groups, span * groups))
            outputs.extend((g * span, span) for g in range(groups))
        rest = runs[groups * 4:]
        if rest:
            total = sum(count for _, count in rest)
            if max(run, rest[-1][1]) > VMRGSORT4_SRC_MAX:
                raise ValueError("merge tree source exceeds vmrgsort4 source limit")
            if len(rest) == 1:
                ops.append(("c", 4 * run * groups, rest[0][0], rest[0][1]))
            else:
                ops.append(
                    ("m", 4 * run * groups, rest, (1 << len(rest)) - 1, 1, total)
                )
            outputs.append((4 * run * groups, total))
        levels.append(tuple(ops))
        runs = outputs
    return tuple(levels)


def sort_groups(records, scores, indices, width):
    """vbitsort 把 width 条记录分组降序；超过单条指令的 repeat 上限时分成两段。"""
    repeats = width // VBSORT_LANE
    if cb.const_expr(repeats <= VBSORT_REPEAT_MAX):
        cb.vbitsort(records, scores, indices, repeat=repeats)
    else:
        done = VBSORT_REPEAT_MAX * VBSORT_LANE
        cb.vbitsort(
            records[0:2 * done],
            scores[0:done],
            indices[0:done],
            repeat=VBSORT_REPEAT_MAX,
        )
        cb.vbitsort(
            records[2 * done:2 * width],
            scores[done:width],
            indices[done:width],
            repeat=repeats - VBSORT_REPEAT_MAX,
        )


def run_merge_tree(first, second, plan):
    """按 plan 在 first/second 间乒乓归并，每级结束后等待流水；返回最终记录所在的缓冲。"""
    source, target = first, second
    for level in plan:
        for op in level:
            if cb.const_expr(op[0] == "p"):
                dst, run, repeat, total = op[1], op[2], op[3], op[4]
                end = 2 * total
                cb.vmrgsort4(
                    target[2 * dst:2 * (dst + total)],
                    (
                        source[0:end],
                        source[2 * run:end],
                        source[4 * run:end],
                        source[6 * run:end],
                    ),
                    lengths=[run] * 4,
                    repeat=repeat,
                )
            elif cb.const_expr(op[0] == "m"):
                dst, sources, valid, total = op[1], op[2], op[3], op[5]
                views = [
                    source[2 * begin:2 * (begin + count)]
                    for begin, count in sources
                ]
                cb.vmrgsort4(
                    target[2 * dst:2 * (dst + total)],
                    views + [source[0:64]] * (4 - len(views)),
                    lengths=[count for _, count in sources] + [0] * (4 - len(views)),
                    valid_bit=valid,
                )
            else:
                dst, begin, count = op[1], op[2], op[3]
                cb.mem_copy(
                    target[2 * dst:2 * (dst + count)],
                    source[2 * begin:2 * (begin + count)],
                )
        cb.vec_pipe_barrier(cb.PIPE.ALL)
        source, target = target, source
    return source


def ub_merge_plan(length, elem_bytes, usable):
    """返回 (单行容量, 1)；超出归并树容量或 UB 放不下时返回 None；含 1024 字节固定余量。"""
    if length <= 0 or length > MERGE_ONE_MAX_LENGTH:
        return None
    width = align_up(length, MERGE_RECORD_ALIGN)
    load_width = align_up(width, 256) if elem_bytes == 2 else width
    live = 16 * width + (8 + elem_bytes) * load_width + 1024
    if live > usable:
        return None
    return width, 1


@cb.jit
def ordered_key16(k, dense, dtype: cb.Constexpr, descending: cb.Constexpr[bool]):
    """16 位浮点键的有序键变换，与 sort_common.ordered_key 的规则一致，按向量执行。"""
    u32 = cb.dtypes.uint32
    full = reg.vdups(0xFFFF, u32)
    sign = reg.vdups(0x8000, u32)
    infinity = (
        FP16_INFINITY_BITS if dtype == cb.dtypes.float16 else BF16_INFINITY_BITS
    )
    magnitude = reg.vbitwise_and(k, reg.vdups(0x7FFF, u32), mask=dense)
    positive = reg.vbitwise_xor(k, sign, mask=dense)
    negative = reg.vnot(k, mask=dense)
    negative_key = reg.vges(k, cb.dtypes.uint32(0x8000), mask=dense)
    k = reg.vselect(negative, positive, cond_mask=negative_key)
    zero = reg.veqs(magnitude, cb.dtypes.uint32(0), mask=dense)
    k = reg.vselect(sign, k, cond_mask=zero)
    nan = reg.vgts(magnitude, cb.dtypes.uint32(infinity), mask=dense)
    k = reg.vselect(full, k, cond_mask=nan)
    if descending:
        k = reg.vsub(full, k, mask=dense)
    return k


@cb.jit
def build_keys(
    raw,
    key,
    width: cb.Constexpr[int],
    dtype: cb.Constexpr,
    descending: cb.Constexpr[bool],
):
    """把 raw 中的 width 个原值展开成有序键写入 key；width 按类型对齐，不足部分为空位。"""
    u32 = cb.dtypes.uint32
    size = dtype_bytes(dtype)
    with cb.vf(mode="simd"):
        dense = reg.create_mask(elem_bits=32)
        if size == 2:
            for m in range(width // 256):
                even, odd = reg.vload_deinterleave(raw, 128 * m, width="b16")
                e_lo = ordered_key16(
                    reg.vunpack(even, u32, part="lower"), dense, dtype, descending
                )
                e_hi = ordered_key16(
                    reg.vunpack(even, u32, part="upper"), dense, dtype, descending
                )
                o_lo = ordered_key16(
                    reg.vunpack(odd, u32, part="lower"), dense, dtype, descending
                )
                o_hi = ordered_key16(
                    reg.vunpack(odd, u32, part="upper"), dense, dtype, descending
                )
                reg.vstore_interleave(key, 256 * m, e_lo, o_lo)
                reg.vstore_interleave(key, 256 * m + 128, e_hi, o_hi)
        else:
            for seg in range(width // 64):
                k = reg.vload(raw, seg * 64)
                sign = reg.vdups(0x80000000, u32)
                magnitude = reg.vbitwise_and(
                    k, reg.vdups(0x7FFFFFFF, u32), mask=dense
                )
                positive = reg.vbitwise_xor(k, sign, mask=dense)
                negative = reg.vnot(k, mask=dense)
                k = reg.vselect(
                    negative,
                    positive,
                    cond_mask=reg.vges(k, cb.dtypes.uint32(0x80000000), mask=dense),
                )
                zero = reg.veqs(magnitude, cb.dtypes.uint32(0), mask=dense)
                k = reg.vselect(sign, k, cond_mask=zero)
                nan = reg.vgts(magnitude, cb.dtypes.uint32(0x7F800000), mask=dense)
                k = reg.vselect(reg.vdups(0xFFFFFFFF, u32), k, cond_mask=nan)
                if descending:
                    k = reg.vnot(k, mask=dense)
                reg.vstore(key, seg * 64, k, dense)
