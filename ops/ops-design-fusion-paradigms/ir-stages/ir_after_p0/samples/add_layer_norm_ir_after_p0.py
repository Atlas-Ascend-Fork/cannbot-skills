# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""AddLayerNorm P0 IR（ir_after_p0）

在 ir_after_tiling 基础上增量式新增具名UB计算流：先残差相加，再沿最后一维归一化。
三段流水 + 具名 UB buffer（无 VF 融合）。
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
def add_layer_norm_dag(x, residual, gamma, beta):
    h = x + residual
    mean = h.mean(axis=-1)
    centered = h - mean[..., None]
    sq = centered * centered
    var = sq.mean(axis=-1)
    var_eps = var + EPS
    sqrt_var = np.sqrt(var_eps)
    rstd = 1.0 / sqrt_var
    normed = centered * rstd[..., None]
    scaled = normed * gamma
    y = scaled + beta
    return y


# ---- 预处理（来自 ir_after_preprocess.py，保持不变）----
def _stride(shape):
    s = [1] * len(shape)
    for i in range(len(shape) - 2, -1, -1):
        s[i] = s[i + 1] * shape[i + 1]
    return tuple(s)


@host
def preprocess(x, residual, gamma, beta):
    shape = tuple(x.shape)
    rank = len(shape)
    assert 2 <= rank <= 8
    assert tuple(residual.shape) == shape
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
    ub_x = np.empty((2, td.h), dtype=np.float32)  # 搬入 x（db=2）
    ub_res = np.empty((2, td.h), dtype=np.float32)  # 搬入 residual（db=2）
    ub_h = np.empty((td.h,), dtype=np.float32)  # x + residual
    ub_centered = np.empty((td.h,), dtype=np.float32)  # h - mean
    ub_sq = np.empty((td.h,), dtype=np.float32)  # centered^2
    ub_normed = np.empty((td.h,), dtype=np.float32)  # centered * rstd
    ub_scaled = np.empty((td.h,), dtype=np.float32)  # normed * gamma
    ub_gamma = np.empty((td.h,), dtype=np.float32)  # 参数（常驻）
    ub_beta = np.empty((td.h,), dtype=np.float32)  # 参数（常驻）
    ub_y = np.empty((td.h,), dtype=np.float32)  # 输出
    return (
        ub_x,
        ub_res,
        ub_h,
        ub_centered,
        ub_sq,
        ub_normed,
        ub_scaled,
        ub_gamma,
        ub_beta,
        ub_y,
    )


# ---- 计算流（本阶段新增）----
@kernel
def simulate_kernel(gm_x, gm_residual, gm_gamma, gm_beta, td):
    gm_y = np.empty(gm_x.shape, dtype=gm_x.dtype)

    for block_idx in range(td.block_dim):
        (
            ub_x,
            ub_res,
            ub_h,
            ub_centered,
            ub_sq,
            ub_normed,
            ub_scaled,
            ub_gamma,
            ub_beta,
            ub_y,
        ) = init_buffer(td)
        ub_gamma[: td.h] = gm_gamma[: td.h]
        ub_beta[: td.h] = gm_beta[: td.h]
        length = td.base + 1 if block_idx < td.rem else td.base
        offset = block_idx * td.base + min(block_idx, td.rem)
        for local_i in range(length):
            row = offset + local_i
            ub_x[0, : td.h] = gm_x[row, : td.h]  # CopyIn x
            ub_res[0, : td.h] = gm_residual[row, : td.h]  # CopyIn residual
            ub_h[: td.h] = ub_x[0, : td.h] + ub_res[0, : td.h]  # 残差相加
            mean = ub_h[: td.h].sum() / td.h  # 归约（标量）
            ub_centered[: td.h] = ub_h[: td.h] - mean
            ub_sq[: td.h] = ub_centered[: td.h] * ub_centered[: td.h]
            var = ub_sq[: td.h].sum() / td.h  # 归约（标量）
            rstd = 1.0 / np.sqrt(var + EPS)
            ub_normed[: td.h] = ub_centered[: td.h] * rstd
            ub_scaled[: td.h] = ub_normed[: td.h] * ub_gamma[: td.h]
            ub_y[: td.h] = ub_scaled[: td.h] + ub_beta[: td.h]
            gm_y[row, : td.h] = ub_y[: td.h]  # CopyOut

    return gm_y
