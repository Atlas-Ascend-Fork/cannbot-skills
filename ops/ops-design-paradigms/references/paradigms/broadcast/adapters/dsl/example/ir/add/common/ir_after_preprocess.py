# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""BroadcastAdd 预处理 IR（ir_after_preprocess）

在 ir_after_dag 基础上增量式新增 preprocess：补轴对齐、广播 shape 推导、pattern（A/B）、
dtype、stride。BroadcastAdd 为广播算子，广播轴标 B、对齐轴标 A。
"""

import numpy as np

# ---- 常量 ----
# 无


# ---- DAG（来自 ir_after_dag.py，保持不变）----
def broadcast_add_dag(a, b, c):
    ab = a + b
    y = ab + c
    return y


# ---- 预处理（按预处理 C++ 代码逐段映射）----
def _stride(shape):
    s = [1] * len(shape)
    for i in range(len(shape) - 2, -1, -1):
        s[i] = s[i + 1] * shape[i + 1]
    return tuple(s)


def preprocess(a, b, c):
    shapes = [tuple(t.shape) for t in (a, b, c)]
    # 段 1 输入校验：非空、rank 上限
    assert all(1 <= len(s) <= 8 for s in shapes)
    # 段 2 shape 补轴：右对齐补 1 到共同 rank
    rank = max(len(s) for s in shapes)
    aligned = [(1,) * (rank - len(s)) + s for s in shapes]
    # 段 3 shape 推导：广播输出 shape
    merged_shape = np.broadcast_shapes(*shapes)
    # 段 4 pattern 推导：某维有输入为 1 且需广播 → B，否则 A
    pattern = "".join(
        "B" if any(s[i] != merged_shape[i] for s in aligned) else "A"
        for i in range(rank)
    )
    # 段 5 dtype 推导：按两次加法顺序提升
    dtype = np.result_type(np.result_type(a.dtype, b.dtype), c.dtype)
    # 段 6 stride 计算
    stride = _stride(merged_shape)
    return pattern, merged_shape, stride, dtype
