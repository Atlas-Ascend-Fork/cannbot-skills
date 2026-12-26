# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""ReduceSum binary-group 物理访问 IR（ir_after_buffer）。

P1 参考：4。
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
    block_dim_a: int
    block_dim_r: int
    base_a: int
    rem_a: int
    base_r: int
    rem_r: int
    a_ub: int
    r_ub: int
    a_total: int
    r_total: int


@host
def compute_tiling(meta, dtype, block_dim=VECTOR_CORE_NUM, ub_size=UB_SIZE):
    if meta.is_empty_a or meta.is_empty_r:
        raise ValueError("空 tensor 不进入 group 模板")
    if block_dim <= 0:
        raise ValueError("block_dim 必须为正整数")
    block_dim_a = min(int(block_dim), meta.a_total)
    block_dim_r = max(1, min(int(block_dim) // block_dim_a, meta.r_total))
    base_a, rem_a = divmod(meta.a_total, block_dim_a)
    base_r, rem_r = divmod(meta.r_total, block_dim_r)
    max_a = base_a + (1 if rem_a else 0)
    max_r = base_r + (1 if rem_r else 0)
    in_bytes = np.dtype(dtype).itemsize
    acc_bytes = np.dtype(np.result_type(dtype, np.float32)).itemsize
    budget = ub_size - UB_RESERVED
    if budget <= block_dim_r * acc_bytes:
        raise ValueError("UB 预算不足以容纳 workspace 合并槽")
    r_ub = min(max_r, max(1, (budget // 2) // in_bytes))
    a_ub = min(
        max_a,
        max(1, (budget - block_dim_r * acc_bytes) // (r_ub * in_bytes + 2 * acc_bytes)),
    )
    return TilingData(
        block_dim_a,
        block_dim_r,
        base_a,
        rem_a,
        base_r,
        rem_r,
        a_ub,
        r_ub,
        meta.a_total,
        meta.r_total,
    )


UB_BUFFERS = [
    {
        "name": "ub_x",
        "role": "A tile x R chunk",
        "stages": ["CopyIn", "Reduce"],
        "residency": "STREAMING",
        "resident_scope": None,
        "db": 1,
        "shape": "(td.a_ub, td.r_ub)",
        "dtype": "dtype",
        "slots": ["ub_x"],
        "capacity_bytes": "td.a_ub * td.r_ub * dtype.itemsize",
        "alignment": "32",
    },
    {
        "name": "ub_partial",
        "role": "R chunk 部分和",
        "stages": ["Reduce", "Accumulate"],
        "residency": "STREAMING",
        "resident_scope": None,
        "db": 1,
        "shape": "(td.a_ub,)",
        "dtype": "acc_dtype",
        "slots": ["ub_partial"],
        "capacity_bytes": "td.a_ub * acc_dtype.itemsize",
        "alignment": "32",
    },
    {
        "name": "ub_sum",
        "role": "A tile 的 R 段累加器",
        "stages": ["Accumulate", "CopyOut"],
        "residency": "STREAMING",
        "resident_scope": None,
        "db": 1,
        "shape": "(td.a_ub,)",
        "dtype": "acc_dtype",
        "slots": ["ub_sum"],
        "capacity_bytes": "td.a_ub * acc_dtype.itemsize",
        "alignment": "32",
    },
    {
        "name": "ub_ws",
        "role": "Phase2 workspace 合并槽",
        "stages": ["CopyIn", "Merge"],
        "residency": "STREAMING",
        "resident_scope": None,
        "db": 1,
        "shape": "(td.block_dim_r,)",
        "dtype": "acc_dtype",
        "slots": ["ub_ws"],
        "capacity_bytes": "td.block_dim_r * acc_dtype.itemsize",
        "alignment": "32",
    },
]
BLOCK_DIM = "td.block_dim_a * td.block_dim_r"
PHASE_PLAN = [
    {
        "name": "partial",
        "role": "producer",
        "domain": "td.block_dim_a * td.block_dim_r",
        "partition": "block_idx",
        "publish": ["gm_workspace"],
        "consume": [],
        "sync_after": "ALL_CORE_BARRIER",
        "exec_domain": "PHASE",
        "kernel_group": "K0",
    },
    {
        "name": "merge",
        "role": "consumer",
        "domain": "td.block_dim_a",
        "partition": "work_begin",
        "publish": [],
        "consume": ["gm_workspace"],
        "sync_after": "NONE",
        "exec_domain": "PHASE",
        "kernel_group": "K0",
    },
]


@kernel
def init_buffer(td, dtype):
    acc_dtype = np.result_type(dtype, np.float32)
    ub_x = np.empty((td.a_ub, td.r_ub), dtype=dtype)
    ub_partial = np.empty((td.a_ub,), dtype=acc_dtype)
    ub_sum = np.empty((td.a_ub,), dtype=acc_dtype)
    ub_ws = np.empty((td.block_dim_r,), dtype=acc_dtype)
    return ub_x, ub_partial, ub_sum, ub_ws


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
    acc_dtype = np.result_type(dtype, np.float32)
    gm_workspace = np.empty((td.block_dim_r, td.a_total), dtype=acc_dtype)
    out = np.empty(meta.out_shape, dtype=dtype)
    out_flat = out.reshape(-1)
    for block_idx in range(td.block_dim_a * td.block_dim_r):
        ba, br = divmod(block_idx, td.block_dim_r)
        a_begin = ba * td.base_a + min(ba, td.rem_a)
        a_len = td.base_a + (1 if ba < td.rem_a else 0)
        r_begin = br * td.base_r + min(br, td.rem_r)
        r_len = td.base_r + (1 if br < td.rem_r else 0)
        process_partial(
            x, gm_workspace, meta, td, dtype, br, a_begin, a_len, r_begin, r_len
        )
    for a_start in range(0, td.a_total, td.a_ub):
        process_merge(
            gm_workspace,
            out_flat,
            td,
            dtype,
            a_start,
            min(td.a_ub, td.a_total - a_start),
        )
    return out


@kernel
def process_partial(
    x, gm_workspace, meta, td, dtype, br, a_begin, a_len, r_begin, r_len
):
    ub_x, ub_partial, ub_sum, _ = init_buffer(td, dtype)
    a_end = a_begin + a_len
    r_end = r_begin + r_len
    for a_tile in range(a_begin, a_end, td.a_ub):
        num_a = min(td.a_ub, a_end - a_tile)
        a_tile_end = a_tile + num_a
        ub_sum[:num_a] = 0.0
        for r_tile in range(r_begin, r_end, td.r_ub):
            num_r = min(td.r_ub, r_end - r_tile)
            r_tile_end = r_tile + num_r
            for local in range(num_a):
                values = _gather_r(x, meta, a_tile + local)
                ub_x[local, :num_r] = values[r_tile:r_tile_end]
            ub_partial[:num_a] = ub_x[:num_a, :num_r].sum(
                axis=1, dtype=ub_partial.dtype
            )
            ub_sum[:num_a] += ub_partial[:num_a]
        gm_workspace[br, a_tile:a_tile_end] = ub_sum[:num_a]


@kernel
def process_merge(gm_workspace, out_flat, td, dtype, a_start, num_a):
    _, _, ub_sum, ub_ws = init_buffer(td, dtype)
    for local in range(num_a):
        ub_ws[:] = gm_workspace[:, a_start + local]
        ub_sum[local] = ub_ws.sum(dtype=ub_sum.dtype)
    out_end = a_start + num_a
    out_flat[a_start:out_end] = ub_sum[:num_a].astype(dtype)


ir_after_buffer = simulate_kernel
