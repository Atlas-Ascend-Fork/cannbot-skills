# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""GELU 预处理 IR（ir_after_preprocess）

在 ir_after_dag 基础上增量式新增 preprocess：归一化输入并推导 axis/pattern/shape/dtype/stride。
GELU 为逐元素算子，预处理只做输入校验、pattern（全 A）、shape 推导、dtype、stride。
"""

import numpy as np

# ---- 常量 ----
SQRT_2_OVER_PI = 0.7978845608028654
COEFF = 0.044715


# ---- DAG（来自 ir_after_dag.py，保持不变）----
def gelu_dag(x):
    x2 = x * x
    x3 = x2 * x
    coeff_term = COEFF * x3
    inner = x + coeff_term
    tanh_arg = SQRT_2_OVER_PI * inner
    tanh_val = np.tanh(tanh_arg)
    one_plus = 1.0 + tanh_val
    half_x = 0.5 * x
    y = half_x * one_plus
    return y


# ---- 预处理（按预处理 C++ 代码逐段映射）----
def _stride(shape):
    s = [1] * len(shape)
    for i in range(len(shape) - 2, -1, -1):
        s[i] = s[i + 1] * shape[i + 1]
    return tuple(s)


def preprocess(x):
    shape = tuple(x.shape)
    # 段 1 输入校验：非空、rank 上限
    assert 1 <= len(shape) <= 8
    # 段 2 pattern 推导：逐元素，全 A（对齐）
    pattern = "A" * len(shape)
    # 段 3 shape 推导：输出 shape = 输入 shape
    merged_shape = shape
    # 段 4 dtype 推导：保持输入 dtype
    dtype = x.dtype
    # 段 5 stride 计算
    stride = _stride(merged_shape)
    return pattern, merged_shape, stride, dtype
