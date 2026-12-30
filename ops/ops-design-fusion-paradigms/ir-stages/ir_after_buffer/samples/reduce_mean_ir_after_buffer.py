# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""reduce_mean 物理 IR：每核私有 UB，顺序模拟各核独立任务。"""

from dataclasses import dataclass

import numpy as np


# ---- 侧别标注（@host / @kernel 为纯可读性装饰器，无运行时语义）----
def host(fn):
    return fn


def kernel(fn):
    return fn


# ---- 常量 ----
REDUCE_AXIS = -1
VECTOR_CORE_NUM = 56
CUBE_CORE_NUM = 28
UB_SIZE = 256 * 1024
CACHE_BUF_SIZE = 16 * 1024


# ---- DAG（来自 ir_after_dag.py，保持不变）----
def reduce_mean_dag(x):
    s = x.sum(axis=REDUCE_AXIS)
    y = s / x.shape[REDUCE_AXIS]
    return y


# ---- 预处理（来自 ir_after_preprocess.py，保持不变）----
def _stride(shape):
    s = [1] * len(shape)
    for i in range(len(shape) - 2, -1, -1):
        s[i] = s[i + 1] * shape[i + 1]
    return tuple(s)


@host
def preprocess(x):
    shape = tuple(x.shape)
    rank = len(shape)
    assert 1 <= rank <= 8
    rows = int(np.prod(shape[:-1], dtype=np.int64))
    merged_shape = (rows, shape[-1])
    return "AR", merged_shape, _stride(merged_shape), x.dtype


# ---- 切分（来自 ir_after_tiling.py，保持不变）----
@dataclass
class TilingData:
    block_dim: int
    block_split_a: int
    block_split_r: int
    base_a: int
    rem_a: int
    base_r: int
    rem_r: int
    ub_split_axis_a: int
    ub_inner_a: int
    ub_outer_a: int
    ub_split_axis_r: int
    ub_inner_r: int
    ub_outer_r: int


@host
def compute_tiling(pattern, merged_shape, stride, dtype):
    a_axis = pattern.index("A")
    r_axis = pattern.index("R")
    a_len, r_len = merged_shape[a_axis], merged_shape[r_axis]
    if r_len == 0:
        raise ValueError("ReduceMean 样例要求归约轴非空")
    block_split_a = max(1, min(VECTOR_CORE_NUM, a_len))
    base_a, rem_a = divmod(a_len, block_split_a)
    max_a = base_a + int(rem_a > 0)

    # 双槽输入、分片部分和及每核累加器共享同一 UB 预算。
    # 两个输入槽、部分和与累加槽各自按 32 B 对齐，预留最多 4 个槽的补齐。
    acc_width = np.result_type(dtype, np.float32).itemsize
    input_width = dtype.itemsize
    scratch = UB_SIZE - CACHE_BUF_SIZE - 4 * 31 - max_a * acc_width
    if scratch < 2 * input_width + acc_width:
        raise ValueError("ReduceMean 的 UB 预算不足以容纳一片")
    ub_inner_r = min(r_len, (scratch - acc_width) // (2 * input_width))
    ub_inner_a = min(
        max(1, max_a), scratch // (2 * ub_inner_r * input_width + acc_width)
    )
    ub_outer_a = (max_a + ub_inner_a - 1) // ub_inner_a
    ub_outer_r = (r_len + ub_inner_r - 1) // ub_inner_r
    return TilingData(
        block_split_a,
        block_split_a,
        1,
        base_a,
        rem_a,
        r_len,
        0,
        a_axis,
        ub_inner_a,
        ub_outer_a,
        r_axis,
        ub_inner_r,
        ub_outer_r,
    )


UB_BUFFERS = [
    {
        "name": "ub_x",
        "role": "输入 tile",
        "stages": ["CopyIn", "Reduce"],
        "residency": "STREAMING",
        "resident_scope": None,
        "db": 2,
        "shape": "(td.ub_inner_a, td.ub_inner_r)",
        "dtype": "dtype",
        "slots": ["ub_x0", "ub_x1"],
        "capacity_bytes": "td.ub_inner_a * td.ub_inner_r * dtype.itemsize",
        "alignment": "32",
    },
    {
        "name": "ub_partial",
        "role": "分块部分和",
        "stages": ["Reduce", "Accumulate"],
        "residency": "STREAMING",
        "resident_scope": None,
        "db": 1,
        "shape": "(td.ub_inner_a,)",
        "dtype": "acc_dtype",
        "slots": ["ub_partial"],
        "capacity_bytes": "td.ub_inner_a * acc_dtype.itemsize",
        "alignment": "32",
    },
    {
        "name": "ub_sum",
        "role": "行累加器",
        "stages": ["Accumulate", "Scale", "CopyOut"],
        "residency": "STREAMING",
        "resident_scope": None,
        "db": 1,
        "shape": "(td.base_a + (td.rem_a > 0),)",
        "dtype": "acc_dtype",
        "slots": ["ub_sum"],
        "capacity_bytes": "(td.base_a + (td.rem_a > 0)) * acc_dtype.itemsize",
        "alignment": "32",
    },
]
BLOCK_DIM = "td.block_dim"
PHASE_PLAN = [
    {
        "name": "rows",
        "role": "mixed",
        "domain": "td.block_dim",
        "partition": "work_begin/length",
        "publish": [],
        "consume": [],
        "sync_after": "NONE",
    },
]


def _ub_alloc(name, shape, dtype):
    return np.empty(shape, dtype=dtype)


# ---- UB buffer 申请（每核一份）----
@kernel
def init_buffer(td, dtype):
    ub_x0 = _ub_alloc("ub_x0", (td.ub_inner_a, td.ub_inner_r), dtype)
    ub_x1 = _ub_alloc("ub_x1", (td.ub_inner_a, td.ub_inner_r), dtype)
    ub_x = (ub_x0, ub_x1)
    acc_dtype = np.result_type(dtype, np.float32)
    ub_partial = _ub_alloc("ub_partial", (td.ub_inner_a,), acc_dtype)
    ub_sum = _ub_alloc("ub_sum", (td.base_a + int(td.rem_a > 0),), acc_dtype)
    return ub_x, ub_partial, ub_sum


# ---- VF 链 ----
@kernel
def vf_scale(ub_sum, m, r, dtype):
    rounded = ub_sum[:m].astype(dtype, copy=False)
    ub_sum.view(dtype)[:m] = rounded / r


# ---- 计算流 ----
@kernel
def ir_after_buffer(gm_x, td, a_len, r_len, dtype):
    gm_y = np.empty((a_len,), dtype=dtype)
    matrix = gm_x.reshape(a_len, r_len)
    for block_idx in range(td.block_dim):
        length = td.base_a + int(block_idx < td.rem_a)
        if length:
            work_begin = block_idx * td.base_a + min(block_idx, td.rem_a)
            process_block(matrix, gm_y, work_begin, length, r_len, td, dtype)
    return gm_y.reshape(gm_x.shape[:-1])


def process_block(gm_x, gm_y, work_begin, length, r_len, td, dtype):
    work_end = work_begin + length
    ub_x, ub_partial, ub_sum = init_buffer(td, dtype)
    ub_sum[:] = 0.0
    for oa in range(0, length, td.ub_inner_a):
        la = min(td.ub_inner_a, length - oa)
        begin = work_begin + oa
        end = begin + la
        sum_end = oa + la
        for or_ in range(0, r_len, td.ub_inner_r):
            lr = min(td.ub_inner_r, r_len - or_)
            r_end = or_ + lr
            slot = (or_ // td.ub_inner_r) % 2
            ub_x_tile = ub_x[slot]
            # ---- CopyIn 段（PIPE_MTE2）----
            # 依赖：RAW MTE2→V  保护 ub_x
            ub_x_tile[:la, :lr] = gm_x[begin:end, or_:r_end]
            # ---- Compute 段（PIPE_V）：reduce + 累加 ----
            ub_partial[:la] = ub_x_tile[:la, :lr].sum(axis=-1, dtype=ub_partial.dtype)
            ub_sum[oa:sum_end] += ub_partial[:la]
    # ---- scale（PIPE_V 段内）+ CopyOut 段（PIPE_MTE3）----
    vf_scale(ub_sum, length, r_len, dtype)
    # 依赖：RAW V→MTE3  保护 ub_sum
    ub_y = ub_sum.view(dtype)[:length]  # 累加结束，同槽转作输出
    gm_y[work_begin:work_end] = ub_y
