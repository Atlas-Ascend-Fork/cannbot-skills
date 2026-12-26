# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""ReduceSum binary-base 物理访问 IR（ir_after_buffer）。

P1 参考：2。
"""

from dataclasses import dataclass

import numpy as np

MAX_RANK = 8
SUPPORTED_DTYPES = (np.float32, np.float16)
UB_SIZE = 256 * 1024
UB_RESERVED = 16 * 1024
VECTOR_CORE_NUM = 56


def host(fn):
    return fn


def kernel(fn):
    return fn


def reduce_sum_dag(x, axes):
    return np.sum(x, axis=tuple(axes))


@dataclass
class Meta:
    shape: tuple
    axes: tuple
    pattern: str
    a_axes: tuple
    r_axes: tuple
    a_shape: tuple
    r_shape: tuple
    out_shape: tuple
    a_total: int
    r_total: int
    is_empty_a: bool
    is_empty_r: bool


def _prod(values):
    result = 1
    for value in values:
        result *= int(value)
    return result


def _axes_tuple(shape, axes):
    ndim = len(shape)
    for axis in axes:
        if not -ndim <= int(axis) < ndim:
            raise ValueError(f"axis 越界: {axis}, rank={ndim}")
    normalized = tuple(sorted({int(axis) % ndim for axis in axes}))
    if not normalized:
        raise ValueError("至少需要一个归约轴")
    return normalized


@host
def preprocess(x, axes):
    shape = tuple(int(size) for size in x.shape)
    if not 1 <= len(shape) <= MAX_RANK:
        raise ValueError(f"rank 必须在 [1, {MAX_RANK}]")
    if np.dtype(x.dtype) not in SUPPORTED_DTYPES:
        raise ValueError(f"不支持的 dtype: {x.dtype}")
    normalized = _axes_tuple(shape, axes)
    pattern = "".join("R" if i in normalized else "A" for i in range(len(shape)))
    a_axes = tuple(i for i, p in enumerate(pattern) if p == "A")
    r_axes = tuple(i for i, p in enumerate(pattern) if p == "R")
    a_shape = tuple(shape[i] for i in a_axes)
    r_shape = tuple(shape[i] for i in r_axes)
    out_shape = tuple(shape[i] for i in a_axes)
    a_total = _prod(a_shape)
    r_total = _prod(r_shape)
    return Meta(
        shape,
        normalized,
        pattern,
        a_axes,
        r_axes,
        a_shape,
        r_shape,
        out_shape,
        a_total,
        r_total,
        a_total == 0,
        r_total == 0,
    )


@dataclass
class TilingData:
    block_dim: int
    base: int
    rem: int
    a_ub: int
    a_outer: int
    a_total: int
    r_total: int


@host
def compute_tiling(meta, dtype, block_dim=VECTOR_CORE_NUM, ub_size=UB_SIZE):
    if meta.is_empty_a or meta.is_empty_r:
        raise ValueError("空 tensor 不进入 base 模板")
    in_bytes = np.dtype(dtype).itemsize
    acc_bytes = np.dtype(np.result_type(dtype, np.float32)).itemsize
    per_a = meta.r_total * in_bytes + acc_bytes
    budget = ub_size - UB_RESERVED
    if per_a > budget:
        raise ValueError("R 整根放不下 UB，base 模板不适用，请使用 group 模板")
    a_ub = min(meta.a_total, max(1, budget // per_a))
    block_dim = min(int(block_dim), -(-meta.a_total // a_ub))
    if block_dim <= 0:
        raise ValueError("block_dim 必须为正整数")
    base, rem = divmod(meta.a_total, block_dim)
    return TilingData(
        block_dim, base, rem, a_ub, -(-meta.a_total // a_ub), meta.a_total, meta.r_total
    )


UB_BUFFERS = [
    {
        "name": "ub_x",
        "role": "A tile 的 R 行",
        "stages": ["CopyIn", "Reduce"],
        "residency": "STREAMING",
        "resident_scope": None,
        "db": 1,
        "shape": "(td.a_ub, td.r_total)",
        "dtype": "dtype",
        "slots": ["ub_x"],
        "capacity_bytes": "td.a_ub * td.r_total * dtype.itemsize",
        "alignment": "32",
    },
    {
        "name": "ub_partial",
        "role": "A tile 每行归约结果",
        "stages": ["Reduce", "CopyOut"],
        "residency": "STREAMING",
        "resident_scope": None,
        "db": 1,
        "shape": "(td.a_ub,)",
        "dtype": "acc_dtype",
        "slots": ["ub_partial"],
        "capacity_bytes": "td.a_ub * acc_dtype.itemsize",
        "alignment": "32",
    },
]
BLOCK_DIM = "td.block_dim"
PHASE_PLAN = [
    {
        "name": "a_loop",
        "role": "mixed",
        "domain": "td.block_dim",
        "partition": "work_begin/items_per_core",
        "publish": [],
        "consume": [],
        "sync_after": "NONE",
    },
]


@kernel
def init_buffer(td, dtype):
    acc_dtype = np.result_type(dtype, np.float32)
    ub_x = np.empty((td.a_ub, td.r_total), dtype=dtype)
    ub_partial = np.empty((td.a_ub,), dtype=acc_dtype)
    return ub_x, ub_partial


def _gather_r(x, meta, a_index):
    if meta.a_axes:
        a_coord = np.unravel_index(a_index, meta.a_shape)
        a_map = dict(zip(meta.a_axes, a_coord))
    else:
        a_map = {}
    slices = tuple(
        a_map[i] if i in a_map else slice(None) for i in range(len(meta.shape))
    )
    return np.asarray(x[slices]).reshape(-1)


@kernel
def simulate_kernel(x, meta, td, dtype):
    out = np.empty(meta.out_shape, dtype=dtype)
    out_flat = out.reshape(-1)
    for block_idx in range(td.block_dim):
        work_begin = block_idx * td.base + min(block_idx, td.rem)
        items_per_core = td.base + (1 if block_idx < td.rem else 0)
        process_block(x, out_flat, meta, td, dtype, work_begin, items_per_core)
    return out


@kernel
def process_block(x, out_flat, meta, td, dtype, work_begin, items_per_core):
    ub_x, ub_partial = init_buffer(td, dtype)
    a_end = work_begin + items_per_core
    a_start = work_begin
    while a_start < a_end:
        num = min(td.a_ub, a_end - a_start)
        for local in range(num):
            ub_x[local, :] = _gather_r(x, meta, a_start + local)
            ub_partial[local] = ub_x[local, :].sum(dtype=ub_partial.dtype)
        block_end = a_start + num
        out_flat[a_start:block_end] = ub_partial[:num].astype(dtype)
        a_start += num


ir_after_buffer = simulate_kernel
