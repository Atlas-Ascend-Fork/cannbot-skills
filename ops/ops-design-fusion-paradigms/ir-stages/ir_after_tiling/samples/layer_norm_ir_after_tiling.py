# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""LayerNorm Tiling IR（ir_after_tiling）

在 ir_after_preprocess 基础上增量式新增 compute_tiling：沿 batch 轴（A）多核切分，norm 轴（R）
完整放入 UB；大小核均衡（base/rem）。LayerNorm 沿最后一维归一化，每行独立，故 UB 每片 1 行。
"""

from dataclasses import dataclass

import numpy as np

# ---- 常量 ----
EPS = 1e-5
VECTOR_CORE_NUM = 56
UB_SIZE = 256 * 1024


# ---- DAG（来自 ir_after_dag.py，保持不变）----
def layer_norm_dag(x, gamma, beta):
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


def preprocess(x, gamma, beta):
    shape = tuple(x.shape)
    rank = len(shape)
    assert 2 <= rank <= 8
    pattern = "A" * (rank - 1) + "R"
    merged_shape = shape
    dtype = x.dtype
    stride = _stride(merged_shape)
    return pattern, merged_shape, stride, dtype


# ---- 切分（本阶段新增：切分 C++ 代码的 Python 翻译）----
@dataclass
class TilingData:
    block_dim: int  # 核数（沿 batch 轴）
    base: int  # 每核基础行数
    rem: int  # 余数（前 rem 核各多 1 行）
    ub_split_axis: int  # UB 切分轴（batch 轴 = 0）
    ub_inner: int  # 每片行数（每行独立归一化，=1）
    ub_outer: int  # 片数（= batch 行数）
    h: int  # 每行元素数（norm 轴长度 = prod(merged_shape[1:])）


def compute_tiling(pattern, merged_shape, stride, dtype):
    n = merged_shape[0]  # batch 轴长度
    h = int(np.prod(merged_shape[1:]))  # 每行元素数（norm 轴）
    block_dim = min(VECTOR_CORE_NUM, n)  # 数据量不足时缩减核数
    base = n // block_dim
    rem = n % block_dim
    ub_split_axis = 0
    ub_inner = 1  # 每片 1 行（norm 轴全载）
    ub_outer = n  # 片数 = 行数
    return TilingData(block_dim, base, rem, ub_split_axis, ub_inner, ub_outer, h)


# ---- 循环边界示意（仅描述边界与遍历顺序）----
# for block_idx in range(block_dim):
#     length = base + 1 if block_idx < rem else base   # 大小核均衡
#     offset = block_idx * base + min(block_idx, rem)  # 本核起始行
#     for i in range(ub_outer):                        # 每片 1 行
#         ...
