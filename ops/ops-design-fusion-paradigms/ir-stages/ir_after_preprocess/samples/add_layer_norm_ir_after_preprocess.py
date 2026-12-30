# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""AddLayerNorm 预处理 IR（ir_after_preprocess）

在 ir_after_dag 基础上增量式新增 preprocess：输入校验、pattern（最后一维 R 归一化轴）、
shape 推导、dtype、stride。AddLayerNorm 先做残差相加，再沿最后一维归一化并广播回原 shape。
"""

import numpy as np

# ---- 常量 ----
EPS = 1e-5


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


# ---- 预处理（按预处理 C++ 代码逐段映射）----
def _stride(shape):
    s = [1] * len(shape)
    for i in range(len(shape) - 2, -1, -1):
        s[i] = s[i + 1] * shape[i + 1]
    return tuple(s)


def preprocess(x, residual, gamma, beta):
    shape = tuple(x.shape)
    rank = len(shape)
    # 段 1 输入校验：x 与 residual 同 shape
    assert 2 <= rank <= 8
    assert tuple(residual.shape) == shape
    # 段 2 pattern 推导：最后一维 R（归一化轴），其余 A
    pattern = "A" * (rank - 1) + "R"
    # 段 3 shape 推导：输出 shape = 输入 shape
    merged_shape = shape
    # 段 4 dtype 推导：保持输入 dtype
    dtype = x.dtype
    # 段 5 stride 计算
    stride = _stride(merged_shape)
    return pattern, merged_shape, stride, dtype
