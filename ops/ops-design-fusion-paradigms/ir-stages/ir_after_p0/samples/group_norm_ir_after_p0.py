# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""GroupNorm P0 IR（ir_after_p0）

在 ir_after_tiling 基础上增量式新增具名UB计算流：沿 batch 轴（N）分核，每个 N 处理 (G, CpG)
完整数据，沿 CpG 做组内归一化。三段流水 + 具名 UB buffer（无 VF 融合）。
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
def group_norm_dag(x, gamma, beta):
    mean = x.mean(axis=-1)
    centered = x - mean[..., None]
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
def preprocess(x, gamma, beta):
    shape = tuple(x.shape)
    rank = len(shape)
    assert rank == 3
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
    g: int
    cpg: int


@host
def compute_tiling(pattern, merged_shape, stride, dtype):
    n = merged_shape[0]
    g = merged_shape[1]
    cpg = merged_shape[2]
    block_dim = min(VECTOR_CORE_NUM, n)
    base = n // block_dim
    rem = n % block_dim
    return TilingData(block_dim, base, rem, 0, 1, n, g, cpg)


# ---- UB buffer 申请（本阶段新增）----
@kernel
def init_buffer(td):
    ub_x = np.empty((2, td.g, td.cpg), dtype=np.float32)  # 搬入分片（db=2）
    ub_centered = np.empty((td.g, td.cpg), dtype=np.float32)  # x - mean
    ub_sq = np.empty((td.g, td.cpg), dtype=np.float32)  # centered^2
    ub_normed = np.empty((td.g, td.cpg), dtype=np.float32)  # centered * rstd
    ub_scaled = np.empty((td.g, td.cpg), dtype=np.float32)  # normed * gamma
    ub_gamma = np.empty((td.g, td.cpg), dtype=np.float32)  # 参数（常驻）
    ub_beta = np.empty((td.g, td.cpg), dtype=np.float32)  # 参数（常驻）
    ub_y = np.empty((td.g, td.cpg), dtype=np.float32)  # 输出
    ub_mean = np.empty((td.g, 1), dtype=np.float32)  # 显式组间UB向量
    ub_var = np.empty((td.g, 1), dtype=np.float32)  # 显式组间UB向量
    ub_var_eps = np.empty((td.g, 1), dtype=np.float32)  # 显式组间UB向量
    ub_sqrt = np.empty((td.g, 1), dtype=np.float32)  # 显式组间UB向量
    ub_rstd = np.empty((td.g, 1), dtype=np.float32)  # 显式组间UB向量
    return (
        ub_x,
        ub_centered,
        ub_sq,
        ub_normed,
        ub_scaled,
        ub_gamma,
        ub_beta,
        ub_y,
        ub_mean,
        ub_var,
        ub_var_eps,
        ub_sqrt,
        ub_rstd,
    )


# ---- 计算流（本阶段新增）----
@kernel
def simulate_kernel(gm_x, gm_gamma, gm_beta, td):
    gm_y = np.empty(gm_x.shape, dtype=gm_x.dtype)

    for block_idx in range(td.block_dim):
        (
            ub_x,
            ub_centered,
            ub_sq,
            ub_normed,
            ub_scaled,
            ub_gamma,
            ub_beta,
            ub_y,
            ub_mean,
            ub_var,
            ub_var_eps,
            ub_sqrt,
            ub_rstd,
        ) = init_buffer(td)
        ub_gamma[:, :] = gm_gamma[:, :]
        ub_beta[:, :] = gm_beta[:, :]
        length = td.base + 1 if block_idx < td.rem else td.base
        offset = block_idx * td.base + min(block_idx, td.rem)
        for local_i in range(length):
            row = offset + local_i
            ub_x[0, :, :] = gm_x[row, :, :]  # CopyIn
            np.sum(ub_x[0, :, :], axis=-1, keepdims=True, out=ub_mean)
            np.divide(ub_mean, td.cpg, out=ub_mean)  # 原地标量缩放
            ub_centered[:, :] = ub_x[0, :, :] - ub_mean
            ub_sq[:, :] = ub_centered[:, :] * ub_centered[:, :]
            np.sum(ub_sq, axis=-1, keepdims=True, out=ub_var)
            np.divide(ub_var, td.cpg, out=ub_var)
            np.add(ub_var, EPS, out=ub_var_eps)
            np.sqrt(ub_var_eps, out=ub_sqrt)
            np.divide(1.0, ub_sqrt, out=ub_rstd)
            ub_normed[:, :] = ub_centered[:, :] * ub_rstd
            ub_scaled[:, :] = ub_normed[:, :] * ub_gamma[:, :]
            ub_y[:, :] = ub_scaled[:, :] + ub_beta[:, :]
            gm_y[row, :, :] = ub_y[:, :]  # CopyOut

    return gm_y
