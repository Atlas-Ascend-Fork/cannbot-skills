# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""ReduceMean P0 IR（ir_after_p0）

在 ir_after_tiling 基础上增量式新增具名UB计算流：按 tiling 循环约定实例化三段流水
（CopyIn → 计算 → CopyOut），引入具名 UB buffer（db=2 搬入槽位 + 临时量 + 累加器），
计算并冻结 P0 值（无 VF 时 UB buffer 代码UB实体同时需求峰值）。
"""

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


# ---- UB buffer 申请（本阶段新增）----
@kernel
def init_buffer(td, dtype):
    # 具名 UB buffer，每核一份；搬入 buffer 开 db=2 槽位（预取与计算重叠）
    ub_x = np.empty((2, td.ub_inner_a, td.ub_inner_r), dtype=dtype)  # 搬入分片（db=2）
    acc_dtype = np.result_type(dtype, np.float32)
    ub_partial = np.empty((td.ub_inner_a,), dtype=acc_dtype)  # 每片 reduce 临时
    ub_sum = np.empty((td.base_a + int(td.rem_a > 0),), dtype=acc_dtype)
    return ub_x, ub_partial, ub_sum


# ---- 计算流（本阶段新增：三段流水 + 运行时分支）----
@kernel
def simulate_kernel(gm_x, td, a_len, r_len, dtype):
    gm_y = np.empty((a_len,), dtype=dtype)
    matrix = gm_x.reshape(a_len, r_len)
    for block_idx in range(td.block_dim):
        # 运行时分支：大小核均衡（主尾块分流）
        len_a = td.base_a + int(block_idx < td.rem_a)
        if not len_a:
            continue
        offset_a = block_idx * td.base_a + min(block_idx, td.rem_a)
        ub_x, ub_partial, ub_sum = init_buffer(td, dtype)
        # 累加器清零
        ub_sum[:] = 0.0
        for oa in range(0, len_a, td.ub_inner_a):
            a_begin = offset_a + oa
            la = min(td.ub_inner_a, len_a - oa)
            a_end = a_begin + la
            sum_end = oa + la
            for or_ in range(0, r_len, td.ub_inner_r):
                lr = min(td.ub_inner_r, r_len - or_)
                # CopyIn（membase）：搬入本片
                r_end = or_ + lr
                ub_x[0, :la, :lr] = matrix[a_begin:a_end, or_:r_end]
                # Compute：reduce R，平铺（无 VF 融合）
                ub_partial[:la] = ub_x[0, :la, :lr].sum(axis=-1, dtype=ub_partial.dtype)
                ub_sum[oa:sum_end] += ub_partial[:la]
        rounded = ub_sum[:len_a].astype(dtype, copy=False)
        ub_y = ub_sum.view(dtype)[:len_a]  # 累加结束，同槽转作输出
        ub_y[:] = rounded / r_len
        # CopyOut（membase）：mean = sum / R
        output_end = offset_a + len_a
        gm_y[offset_a:output_end] = ub_y
    return gm_y.reshape(gm_x.shape[:-1])
