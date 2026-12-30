# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""BroadcastAdd Tiling IR（ir_after_tiling）

在 ir_after_preprocess 基础上增量式新增 compute_tiling：广播算子沿广播输出 shape 的 batch 轴（A）
多核切分，每行完整放入 UB；大小核均衡（base/rem）。广播搬入由随路广播（NDDMA）表达，本阶段只记录
切分参数。
"""

from dataclasses import dataclass

import numpy as np

# ---- 常量 ----
VECTOR_CORE_NUM = 56
UB_SIZE = 256 * 1024


# ---- DAG（来自 ir_after_dag.py，保持不变）----
def broadcast_add_dag(a, b, c):
    ab = a + b
    y = ab + c
    return y


# ---- 预处理（来自 ir_after_preprocess.py，保持不变）----
def _stride(shape):
    s = [1] * len(shape)
    for i in range(len(shape) - 2, -1, -1):
        s[i] = s[i + 1] * shape[i + 1]
    return tuple(s)


def preprocess(a, b, c):
    shapes = [tuple(t.shape) for t in (a, b, c)]
    assert all(1 <= len(s) <= 8 for s in shapes)
    rank = max(len(s) for s in shapes)
    aligned = [(1,) * (rank - len(s)) + s for s in shapes]
    merged_shape = np.broadcast_shapes(*shapes)
    pattern = "".join(
        "B" if any(s[i] != merged_shape[i] for s in aligned) else "A"
        for i in range(rank)
    )
    dtype = np.result_type(np.result_type(a.dtype, b.dtype), c.dtype)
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
    base, rem = divmod(n, block_dim) if block_dim else (0, 0)
    ub_split_axis = 0
    ub_inner = 1
    ub_outer = n
    return TilingData(block_dim, base, rem, ub_split_axis, ub_inner, ub_outer, h)
