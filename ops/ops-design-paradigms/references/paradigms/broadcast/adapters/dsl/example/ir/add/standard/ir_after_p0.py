# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""BroadcastAdd P0 IR（ir_after_p0）

在 ir_after_tiling 基础上增量式新增具名UB计算流：三输入广播相加，广播搬入用随路广播（NDDMA）
表达，三段流水 + 具名 UB buffer（无 VF 融合）。
"""

from dataclasses import dataclass

import numpy as np


# ---- 侧别标注（@host / @kernel 为纯可读性装饰器，无运行时语义）----
def host(fn):
    return fn


def kernel(fn):
    return fn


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


@host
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
    base, rem = divmod(n, block_dim) if block_dim else (0, 0)
    return TilingData(block_dim, base, rem, 0, 1, n, h)


# ---- UB buffer 申请（本阶段新增）----
@kernel
def init_buffer(td, a_dtype=np.float32, b_dtype=np.float32, c_dtype=np.float32):
    ub_a = np.empty((2, td.h), dtype=a_dtype)  # 搬入 a（db=2）
    ub_b = np.empty((2, td.h), dtype=b_dtype)  # 搬入 b（db=2）
    ub_c = np.empty((td.h,), dtype=c_dtype)  # 搬入 c（db=1）
    ub_ab = np.empty((td.h,), dtype=np.result_type(a_dtype, b_dtype))  # a + b
    ub_y = np.empty(
        (td.h,), dtype=np.result_type(np.result_type(a_dtype, b_dtype), c_dtype)
    )  # 输出
    return ub_a, ub_b, ub_c, ub_ab, ub_y


# ---- 计算流（本阶段新增）----
@kernel
def simulate_kernel(gm_a, gm_b, gm_c, td, out_shape):
    dtype = np.result_type(np.result_type(gm_a.dtype, gm_b.dtype), gm_c.dtype)
    gm_y = np.empty(out_shape, dtype=dtype)
    if gm_y.size == 0:
        return gm_y
    row_shape = out_shape[1:]

    a_bc = np.broadcast_to(gm_a, out_shape)
    b_bc = np.broadcast_to(gm_b, out_shape)
    c_bc = np.broadcast_to(gm_c, out_shape)

    for block_idx in range(td.block_dim):
        ub_a, ub_b, ub_c, ub_ab, ub_y = init_buffer(
            td, gm_a.dtype, gm_b.dtype, gm_c.dtype
        )
        length = td.base + 1 if block_idx < td.rem else td.base
        offset = block_idx * td.base + min(block_idx, td.rem)
        for local_i in range(length):
            row = offset + local_i
            ub_a[0, : td.h].reshape(row_shape)[...] = a_bc[row]  # CopyIn（随路广播）
            ub_b[0, : td.h].reshape(row_shape)[...] = b_bc[row]  # CopyIn（随路广播）
            ub_c[: td.h].reshape(row_shape)[...] = c_bc[row]  # CopyIn（c 广播行）
            ub_ab[: td.h] = ub_a[0, : td.h] + ub_b[0, : td.h]  # a + b
            ub_y[: td.h] = ub_ab[: td.h] + ub_c[: td.h]  # + c
            gm_y[row] = ub_y[: td.h].reshape(row_shape)  # CopyOut

    return gm_y
