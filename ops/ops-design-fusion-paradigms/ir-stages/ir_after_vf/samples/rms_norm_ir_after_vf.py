# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""RMSNorm VF IR（ir_after_vf）

在 ir_after_p0 基础上增量式表达 VF 融合：square 供 mean_sq 归约（断点，落 UB），归一化段
（mul rstd → mul gamma）成链，链内 normed / scaled 留寄存器，融合消除相应UB声明，实际峰值按计数器结果记录。
"""

from dataclasses import dataclass

import numpy as np


# ---- 侧别标注（@host / @kernel 为纯可读性装饰器，无运行时语义）----
def host(fn):
    return fn


def kernel(fn):
    return fn


# ---- 常量 ----
EPS = 1e-5
VECTOR_CORE_NUM = 56
UB_SIZE = 256 * 1024


# ---- DAG（来自 ir_after_dag.py，保持不变）----
def rms_norm_dag(x, gamma):
    sq = x * x
    mean_sq = sq.mean(axis=-1)
    mean_sq_eps = mean_sq + EPS
    sqrt_m = np.sqrt(mean_sq_eps)
    rstd = 1.0 / sqrt_m
    normed = x * rstd[..., None]
    y = normed * gamma
    return y


# ---- 预处理（来自 ir_after_preprocess.py，保持不变）----
def _stride(shape):
    s = [1] * len(shape)
    for i in range(len(shape) - 2, -1, -1):
        s[i] = s[i + 1] * shape[i + 1]
    return tuple(s)


@host
def preprocess(x, gamma):
    shape = tuple(x.shape)
    rank = len(shape)
    assert 2 <= rank <= 8
    pattern = "A" * (rank - 1) + "R"
    merged_shape = shape
    dtype = x.dtype
    stride = _stride(merged_shape)
    return pattern, merged_shape, stride, dtype


# ---- 切分（来自 ir_after_tiling.py，保持不变）----
@dataclass
class TilingData:
    block_dim: int
    base: int
    rem: int
    ub_split_axis: int
    ub_inner: int
    ub_outer: int
    h: int


@host
def compute_tiling(pattern, merged_shape, stride, dtype):
    n = merged_shape[0]
    h = int(np.prod(merged_shape[1:]))
    block_dim = min(VECTOR_CORE_NUM, n)
    base = n // block_dim
    rem = n % block_dim
    return TilingData(block_dim, base, rem, 0, 1, n, h)


# ---- UB buffer 申请（本阶段更新：链内 normed/scaled 移除）----
@kernel
def init_buffer(td):
    ub_x = np.empty((2, td.h), dtype=np.float32)  # 搬入分片（db=2）
    ub_sq = np.empty((td.h,), dtype=np.float32)  # square 结果（供归约）
    ub_gamma = np.empty((td.h,), dtype=np.float32)  # 参数（常驻）
    ub_y = np.empty((td.h,), dtype=np.float32)  # 输出
    return ub_x, ub_sq, ub_gamma, ub_y


# ---- VF 链（本阶段新增）----
@kernel
def vf_square(ub_sq, ub_x, m):
    ub_sq[:m] = ub_x[:m] * ub_x[:m]  # vf_mul（链尾，写 UB 供归约）


@kernel
def vf_norm_scale(ub_y, ub_x, ub_gamma, m, rstd):
    normed = ub_x[:m] * rstd  # vf_muls（寄存器）
    ub_y[:m] = normed * ub_gamma[:m]  # vf_mul（链尾，写 UB）


# ---- 计算流（更新：调用 VF 链）----
@kernel
def simulate_kernel(gm_x, gm_gamma, td):
    gm_y = np.empty(gm_x.shape, dtype=gm_x.dtype)

    for block_idx in range(td.block_dim):
        ub_x, ub_sq, ub_gamma, ub_y = init_buffer(td)
        ub_gamma[: td.h] = gm_gamma[: td.h]
        length = td.base + 1 if block_idx < td.rem else td.base
        offset = block_idx * td.base + min(block_idx, td.rem)
        for local_i in range(length):
            row = offset + local_i
            ub_x[0, : td.h] = gm_x[row, : td.h]  # CopyIn
            vf_square(ub_sq, ub_x[0], td.h)  # VF 链（square）
            mean_sq = ub_sq[: td.h].sum() / td.h  # 归约（标量）
            rstd = 1.0 / np.sqrt(mean_sq + EPS)
            vf_norm_scale(ub_y, ub_x[0], ub_gamma, td.h, rstd)  # VF 链（归一化）
            gm_y[row, : td.h] = ub_y[: td.h]  # CopyOut

    return gm_y
