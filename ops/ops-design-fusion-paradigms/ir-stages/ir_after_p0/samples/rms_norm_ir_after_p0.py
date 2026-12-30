# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""RMSNorm P0 IR（ir_after_p0）

在 ir_after_tiling 基础上增量式新增具名UB计算流：三段流水 + 具名 UB buffer（无 VF 融合）。
RMSNorm 无中心化，仅 square → mean_sq 归约 → rstd → 归一化缩放。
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


# ---- UB buffer 申请（本阶段新增）----
@kernel
def init_buffer(td):
    ub_x = np.empty((2, td.h), dtype=np.float32)  # 搬入分片（db=2）
    ub_sq = np.empty((td.h,), dtype=np.float32)  # square 结果（供归约）
    ub_normed = np.empty((td.h,), dtype=np.float32)  # x * rstd
    ub_scaled = np.empty((td.h,), dtype=np.float32)  # normed * gamma
    ub_gamma = np.empty((td.h,), dtype=np.float32)  # 参数（常驻）
    ub_y = np.empty((td.h,), dtype=np.float32)  # 输出
    return ub_x, ub_sq, ub_normed, ub_scaled, ub_gamma, ub_y


# ---- 计算流（本阶段新增）----
@kernel
def simulate_kernel(gm_x, gm_gamma, td):
    gm_y = np.empty(gm_x.shape, dtype=gm_x.dtype)

    for block_idx in range(td.block_dim):
        ub_x, ub_sq, ub_normed, ub_scaled, ub_gamma, ub_y = init_buffer(td)
        ub_gamma[: td.h] = gm_gamma[: td.h]
        length = td.base + 1 if block_idx < td.rem else td.base
        offset = block_idx * td.base + min(block_idx, td.rem)
        for local_i in range(length):
            row = offset + local_i
            ub_x[0, : td.h] = gm_x[row, : td.h]  # CopyIn
            ub_sq[: td.h] = ub_x[0, : td.h] * ub_x[0, : td.h]  # square
            mean_sq = ub_sq[: td.h].sum() / td.h  # 归约（标量）
            rstd = 1.0 / np.sqrt(mean_sq + EPS)  # 标量派生态
            ub_normed[: td.h] = ub_x[0, : td.h] * rstd
            ub_scaled[: td.h] = ub_normed[: td.h] * ub_gamma[: td.h]
            ub_y[: td.h] = ub_scaled[: td.h]
            gm_y[row, : td.h] = ub_y[: td.h]  # CopyOut

    return gm_y
