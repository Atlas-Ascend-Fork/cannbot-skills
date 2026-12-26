# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""broadcast_add 物理 IR：每核私有 UB，顺序模拟各核独立任务。"""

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


UB_BUFFERS = [
    {
        "name": "ub_a",
        "role": "a 输入",
        "stages": ["CopyIn", "VF"],
        "residency": "STREAMING",
        "resident_scope": None,
        "db": 2,
        "shape": "(h,)",
        "dtype": "gm_a.dtype",
        "slots": ["ub_a0", "ub_a1"],
        "capacity_bytes": "h * gm_a.dtype.itemsize",
        "alignment": "32",
    },
    {
        "name": "ub_b",
        "role": "b 输入",
        "stages": ["CopyIn", "VF"],
        "residency": "STREAMING",
        "resident_scope": None,
        "db": 2,
        "shape": "(h,)",
        "dtype": "gm_b.dtype",
        "slots": ["ub_b0", "ub_b1"],
        "capacity_bytes": "h * gm_b.dtype.itemsize",
        "alignment": "32",
    },
    {
        "name": "ub_c",
        "role": "c 输入",
        "stages": ["CopyIn", "VF"],
        "residency": "STREAMING",
        "resident_scope": None,
        "db": 1,
        "shape": "(h,)",
        "dtype": "gm_c.dtype",
        "slots": ["ub_c"],
        "capacity_bytes": "h * gm_c.dtype.itemsize",
        "alignment": "32",
    },
    {
        "name": "ub_y",
        "role": "输出",
        "stages": ["VF", "CopyOut"],
        "residency": "STREAMING",
        "resident_scope": None,
        "db": 1,
        "shape": "(h,)",
        "dtype": "gm_y.dtype",
        "slots": ["ub_y"],
        "capacity_bytes": "h * gm_y.dtype.itemsize",
        "alignment": "32",
    },
]
BLOCK_DIM = "td.block_dim"
PHASE_PLAN = [
    {
        "name": "rows",
        "role": "mixed",
        "domain": "td.block_dim",
        "partition": "work_begin/length",
        "publish": [],
        "consume": [],
        "sync_after": "NONE",
    },
]


def _ub_alloc(name, shape, dtype):
    return np.empty(shape, dtype=dtype)


# ---- UB buffer 申请（每核一份）----
@kernel
def init_buffer(h, a_dtype, b_dtype, c_dtype, output_dtype):
    ub_a0 = _ub_alloc("ub_a0", (h,), a_dtype)
    ub_a1 = _ub_alloc("ub_a1", (h,), a_dtype)
    ub_b0 = _ub_alloc("ub_b0", (h,), b_dtype)
    ub_b1 = _ub_alloc("ub_b1", (h,), b_dtype)
    ub_c = _ub_alloc("ub_c", (h,), c_dtype)
    ub_y = _ub_alloc("ub_y", (h,), output_dtype)
    ub_a = (ub_a0, ub_a1)
    ub_b = (ub_b0, ub_b1)
    return ub_a, ub_b, ub_c, ub_y


# ---- VF 链 ----
@kernel
def vf_add_add(ub_y, ub_a, ub_b, ub_c, m):
    ab = ub_a[:m] + ub_b[:m]  # vf_add（寄存器）
    ub_y[:m] = ab + ub_c[:m]


# ---- 计算流 ----
@kernel
def ir_after_buffer(gm_a, gm_b, gm_c, td, out_shape):
    dtype = np.result_type(np.result_type(gm_a.dtype, gm_b.dtype), gm_c.dtype)
    gm_y = np.empty(out_shape, dtype=dtype)
    if gm_y.size == 0:
        return gm_y
    widths = (
        gm_a.dtype.itemsize,
        gm_a.dtype.itemsize,
        gm_b.dtype.itemsize,
        gm_b.dtype.itemsize,
        gm_c.dtype.itemsize,
        dtype.itemsize,
    )
    if sum((td.h * width + 31) // 32 * 32 for width in widths) > UB_SIZE:
        raise ValueError("BroadcastAdd 样例的整行 UB 分配超出容量")
    a_bc = np.broadcast_to(gm_a, out_shape)
    b_bc = np.broadcast_to(gm_b, out_shape)
    c_bc = np.broadcast_to(gm_c, out_shape)
    for block_idx in range(td.block_dim):
        work_begin = block_idx * td.base + min(block_idx, td.rem)
        length = td.base + int(block_idx < td.rem)
        process_block(a_bc, b_bc, c_bc, gm_y, work_begin, length, td.h)
    return gm_y


def process_block(gm_a, gm_b, gm_c, gm_y, work_begin, length, h):
    ub_a, ub_b, ub_c, ub_y = init_buffer(
        h, gm_a.dtype, gm_b.dtype, gm_c.dtype, gm_y.dtype
    )
    row_shape = gm_y.shape[1:]
    for local_i in range(length):
        row = work_begin + local_i
        slot = local_i % 2
        ub_a_tile = ub_a[slot]
        ub_b_tile = ub_b[slot]
        # ---- CopyIn 段（PIPE_MTE2）----
        # 依赖：RAW MTE2→V  保护 ub_a / ub_b / ub_c
        ub_a_tile.reshape(row_shape)[...] = gm_a[row]
        ub_b_tile.reshape(row_shape)[...] = gm_b[row]
        ub_c.reshape(row_shape)[...] = gm_c[row]
        # ---- Compute 段（PIPE_V）：VF 链 ----
        vf_add_add(ub_y, ub_a_tile, ub_b_tile, ub_c, h)
        # ---- CopyOut 段（PIPE_MTE3）----
        # 依赖：RAW V→MTE3  保护 ub_y
        gm_y[row] = ub_y.reshape(row_shape)
