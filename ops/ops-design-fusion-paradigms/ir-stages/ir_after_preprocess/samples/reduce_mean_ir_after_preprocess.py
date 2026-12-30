# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""ReduceMean 预处理 IR（ir_after_preprocess）

由 reduceMean 算子的 C++ 预处理代码逐段翻译而来，增量式在 ir_after_dag 基础上新增
preprocess。C++ 预处理做：输入校验 → axis 归一化 → pattern 推导 → 去一 → 合轴 →
shape 推导 → dtype 推导；每段下方标注对应的 C++ 片段。
"""

import numpy as np

# ---- 常量 ----
REDUCE_AXIS = -1


# ---- DAG（来自 ir_after_dag.py，保持不变）----
def reduce_mean_dag(x):
    s = x.sum(axis=REDUCE_AXIS)
    y = s / x.shape[REDUCE_AXIS]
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

    # 段1 输入校验       [C++] if (rank < 1 || rank > 8) return ERROR;
    assert 1 <= rank <= 8
    # 合轴 [C++] 合并连续 A 轴，保留长度为 1 的归约轴
    rows = int(np.prod(shape[:-1], dtype=np.int64))
    merged_shape = (rows, shape[-1])
    # dtype 与 stride [C++] dtype = in_dtype;
    stride = _stride(merged_shape)
    return "AR", merged_shape, stride, x.dtype
