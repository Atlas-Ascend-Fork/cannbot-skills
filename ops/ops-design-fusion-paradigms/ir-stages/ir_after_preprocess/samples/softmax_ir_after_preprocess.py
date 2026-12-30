# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Softmax 预处理 IR（ir_after_preprocess）

在 ir_after_dag 基础上增量式新增 preprocess：输入校验、pattern（最后一维 R 归约轴）、
shape 推导、dtype、stride。Softmax 沿最后一维做归约（max/sum）并广播回原 shape。
"""

import numpy as np

# ---- 常量 ----
REDUCE_AXIS = -1


# ---- DAG（来自 ir_after_dag.py，保持不变）----
def softmax_dag(x):
    max_x = x.max(axis=REDUCE_AXIS)
    shifted = x - max_x[..., None]
    exp_x = np.exp(shifted)
    sum_exp = exp_x.sum(axis=REDUCE_AXIS)
    y = exp_x / sum_exp[..., None]
    return y


# ---- 预处理（按预处理 C++ 代码逐段映射）----
def _stride(shape):
    s = [1] * len(shape)
    for i in range(len(shape) - 2, -1, -1):
        s[i] = s[i + 1] * shape[i + 1]
    return tuple(s)


def preprocess(x):
    shape = tuple(x.shape)
    rank = len(shape)
    # 段 1 输入校验：rank 下限
    assert 2 <= rank <= 8
    # 段 2 pattern 推导：最后一维 R（归约轴），其余 A
    pattern = "A" * (rank - 1) + "R"
    # 段 3 shape 推导：输出 shape = 输入 shape
    merged_shape = shape
    # 段 4 dtype 推导：保持输入 dtype
    dtype = x.dtype
    # 段 5 stride 计算
    stride = _stride(merged_shape)
    return pattern, merged_shape, stride, dtype
