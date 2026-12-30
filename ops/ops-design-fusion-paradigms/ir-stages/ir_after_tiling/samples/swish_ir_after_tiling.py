# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Swish Tiling IR（ir_after_tiling）

在 ir_after_preprocess 基础上增量式新增 compute_tiling：Swish 为逐元素算子，沿 batch 轴（A）
多核切分，每行完整放入 UB；大小核均衡（base/rem）。每片 1 行。
"""

from dataclasses import dataclass

import numpy as np

# ---- 常量 ----
VECTOR_CORE_NUM = 56
UB_SIZE = 256 * 1024


# ---- DAG（来自 ir_after_dag.py，保持不变）----
def swish_dag(x):
    neg_x = -x
    exp_neg = np.exp(neg_x)
    one_plus = 1.0 + exp_neg
    sigmoid = 1.0 / one_plus
    y = x * sigmoid
    return y


# ---- 预处理（来自 ir_after_preprocess.py，保持不变）----
def _stride(shape):
    s = [1] * len(shape)
    for i in range(len(shape) - 2, -1, -1):
        s[i] = s[i + 1] * shape[i + 1]
    return tuple(s)


def preprocess(x):
    shape = tuple(x.shape)
    assert 1 <= len(shape) <= 8
    pattern = "A" * len(shape)
    merged_shape = shape
    dtype = x.dtype
    stride = _stride(merged_shape)
    return pattern, merged_shape, stride, dtype


# ---- 切分（本阶段新增）----
@dataclass
class TilingData:
    block_dim: int
    base: int
    rem: int
    ub_split_axis: int
    ub_inner: int
    ub_outer: int
    h: int


def compute_tiling(pattern, merged_shape, stride, dtype):
    n = merged_shape[0]
    h = int(np.prod(merged_shape[1:]))
    block_dim = min(VECTOR_CORE_NUM, n)
    base = n // block_dim
    rem = n % block_dim
    ub_split_axis = 0
    ub_inner = 1
    ub_outer = n
    return TilingData(block_dim, base, rem, ub_split_axis, ub_inner, ub_outer, h)
