# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Reduction 范式 DSL 参照实现：Base(tail-R/tail-A) / Group / Empty。

本文件只展示代码形态：
- Host 入口只做元数据检查、输出/workspace 分配和 launch；
- 核内搬运在 VF 外，寄存器归约在 ``vf(mode="simd")`` 内；
- 跨 VF 的累加量放在 UB Buffer，不跨 VF 传递 RawVReg；
- RingBuffer 选槽在 VF 外完成。
"""

import torch
import torch_npu  # noqa: F401

from cannbotdsl import (
    Buffer,
    MemLoc,
    RingBuffer,
    Tensor,
    dtypes,
    host,
    kernel,
    mem_copy,
)
from cannbotdsl.lang.vf import vf
from cannbotdsl.ops.arch import get_block_idx
from cannbotdsl.ops.info import get_mem_size, get_platform_info
from cannbotdsl.ops.reg import (
    create_mask,
    update_mask,
    vadd,
    vdups,
    vload,
    vreduce_sum,
    vstore,
    vstore_first,
)
from cannbotdsl import BlockSync, PIPE, vec_pipe_barrier
from cannbotdsl.tensor import make_layout, tile_slice

from host_preprocess import VectorLayout, parse_layout


def _ceil_div(a, b):
    return (a + b - 1) // b


@kernel
class _ReduceLastKernel:
    """Base tail-R：[A, R] 按 A 分核，R 分 chunk，partial 写 UB 缓存。"""

    def __init__(self, rows_per_block, cols, lanes, tiles, blocks):
        self._lanes = lanes
        self._tiles = tiles
        self._blocks = blocks
        self._rows_per_block = rows_per_block
        self._cols = cols
        self._chunks = _ceil_div(cols, lanes)
        self._last = cols - (self._chunks - 1) * lanes
        self._stage = RingBuffer(
            MemLoc.UB, dtypes.float32, make_layout((1, lanes)), depth=2
        )
        self._tail = Buffer(MemLoc.UB, dtypes.float32, make_layout((1, lanes)))
        self._tail_start = (self._chunks - 1) * lanes
        self._cache = Buffer(
            MemLoc.UB, dtypes.float32, make_layout((rows_per_block, self._lanes))
        )
        self._out = Buffer(MemLoc.UB, dtypes.float32, make_layout((rows_per_block,)))

    def __call__(self, gm_x: Tensor, gm_y: Tensor):
        bi = get_block_idx()
        chunks = self._chunks
        for tile in range(bi, self._tiles, self._blocks):
            row0 = tile * self._rows_per_block

            for row in range(self._rows_per_block):
                grow = row0 + row
                for c in range(chunks - 1):
                    mem_copy(
                        self._stage.next_write(),
                        tile_slice(gm_x, (1, self._lanes), (grow, c)),
                    )
                    slot = self._stage.next_read()
                    with vf(mode="simd"):
                        vstore_first(
                            self._cache,
                            row * self._lanes + c,
                            vreduce_sum(
                                vload(slot, 0),
                                mask=create_mask(pattern="all", elem_bits=32),
                            ),
                        )

                row_end = grow + 1
                tail_start, tail_end = self._tail_start, self._cols
                mem_copy(
                    tile_slice(self._tail, (1, self._last), (0, 0)),
                    gm_x[grow:row_end, tail_start:tail_end],
                )
                with vf(mode="simd"):
                    m, _ = update_mask(self._last, elem_bits=32)
                    vstore_first(
                        self._cache,
                        row * self._lanes + chunks - 1,
                        vreduce_sum(vload(self._tail, 0), mask=m),
                    )

                with vf(mode="simd"):
                    m, _ = update_mask(chunks, elem_bits=32)
                    total = vreduce_sum(vload(self._cache, row * self._lanes), mask=m)
                    vstore_first(self._out, row, total)

            mem_copy(tile_slice(gm_y, (self._rows_per_block,), (tile,)), self._out)


class ReduceLastTailR:
    def __init__(self, rows, cols, rows_per_block, lanes, max_cores):
        self._lanes = lanes
        self._tiles = rows // rows_per_block
        self._cols = cols
        self._rows_per_block = rows_per_block
        self._blocks = min(self._tiles, max_cores)

    @host
    def run(self, gm_x, gm_y):
        op = _ReduceLastKernel(
            self._rows_per_block, self._cols, self._lanes, self._tiles, self._blocks
        )
        op[self._blocks](gm_x, gm_y)


@kernel
class _ReduceMidKernel:
    """Base tail-A：[A1, R, A0] 按 A1 分核，R 方向逐行向量累加。"""

    def __init__(self, a1, r, a0, tile_rows, blocks):
        self._a1 = a1
        self._blocks = blocks
        self._r = r
        self._a0 = a0
        self._tile = Buffer(MemLoc.UB, dtypes.float32, make_layout((1, tile_rows, a0)))
        self._out = Buffer(MemLoc.UB, dtypes.float32, make_layout((1, a0)))

    def __call__(self, gm_x: Tensor, gm_y: Tensor):
        bi = get_block_idx()
        for group in range(bi, self._a1, self._blocks):
            mem_copy(
                tile_slice(self._tile, (1, self._r, self._a0), (0, 0, 0)),
                tile_slice(gm_x, (1, self._r, self._a0), (group, 0, 0)),
            )
            with vf(mode="simd"):
                full = create_mask(pattern="all", elem_bits=32)
                acc = vload(self._tile, 0)
                for r in range(1, self._r):
                    acc = vadd(acc, vload(self._tile, r * self._a0), mask=full)
                m, _ = update_mask(self._a0, elem_bits=32)
                vstore(self._out, 0, acc, m)
            mem_copy(tile_slice(gm_y, (1, self._a0), (group, 0)), self._out)


class ReduceMidTailA:
    def __init__(self, a1, r, a0, tile_rows, blocks):
        self._tile_rows = tile_rows
        self._blocks = blocks
        self._a1 = a1
        self._r = r
        self._a0 = a0

    @host
    def run(self, gm_x, gm_y):
        op = _ReduceMidKernel(
            self._a1, self._r, self._a0, self._tile_rows, self._blocks
        )
        op[self._blocks](gm_x, gm_y)


@kernel
class _GroupKernel:
    """Group：[A, R] 按 R 拆组写 workspace，BlockSync 后二次归约。"""

    def __init__(self, rows, per_block, blocks, lanes):
        self._lanes = lanes
        self._rows = rows
        self._per_block = per_block
        self._blocks = blocks
        self._chunks = per_block // lanes
        self._tile = Buffer(MemLoc.UB, dtypes.float32, make_layout((1, per_block)))
        self._part = Buffer(MemLoc.UB, dtypes.float32, make_layout((1, 1)))
        self._all = Buffer(MemLoc.UB, dtypes.float32, make_layout((lanes, 1)))
        self._out = Buffer(MemLoc.UB, dtypes.float32, make_layout((rows,)))

    def __call__(self, gm_x: Tensor, gm_y: Tensor, gm_ws: Tensor):
        bi = get_block_idx()
        for row in range(self._rows):
            mem_copy(self._tile, tile_slice(gm_x, (1, self._per_block), (row, bi)))
            with vf(mode="simd"):
                full = create_mask(pattern="all", elem_bits=32)
                acc = vreduce_sum(vload(self._tile, 0), mask=full)
                for c in range(1, self._chunks):
                    acc = vadd(
                        acc,
                        vreduce_sum(vload(self._tile, c * self._lanes), mask=full),
                        mask=full,
                    )
                vstore_first(self._part, 0, acc)
            mem_copy(tile_slice(gm_ws, (1, 1), (bi, row)), self._part)

        # 纯 AIV 单波驻留，空任务核也按相同顺序参与。
        vec_pipe_barrier(PIPE.ALL)
        ready = BlockSync("all_vec_to_vec", flag_id=1)
        ready.arrive(PIPE.MTE3)
        ready.wait(PIPE.S)

        if bi == 0:
            for row in range(self._rows):
                mem_copy(
                    tile_slice(self._all, (self._blocks, 1), (0, 0)),
                    tile_slice(gm_ws, (self._blocks, 1), (0, row)),
                )
                with vf(mode="simd"):
                    m, _ = update_mask(self._blocks, elem_bits=32)
                    vstore_first(
                        self._out, row, vreduce_sum(vload(self._all, 0), mask=m)
                    )
            mem_copy(gm_y, self._out)


class GroupSumLast:
    def __init__(self, rows, per_block, blocks, lanes):
        self._lanes = lanes
        self._rows = rows
        self._per_block = per_block
        self._blocks = blocks

    @host
    def run(self, gm_x, gm_y, gm_ws):
        op = _GroupKernel(self._rows, self._per_block, self._blocks, self._lanes)
        op[self._blocks](gm_x, gm_y, gm_ws)


@kernel
class _FillZeroKernel:
    def __init__(self, length, lanes):
        self._whole, self._tail = divmod(length, lanes)
        self._length = length
        self._lanes = lanes
        self._buf = Buffer(MemLoc.UB, dtypes.float32, make_layout((lanes,)))

    def __call__(self, gm_y: Tensor):
        with vf(mode="simd"):
            mask = create_mask(pattern="all", elem_bits=32)
            vstore(self._buf, 0, vdups(0.0, dtypes.float32, mask=mask), mask)
        if self._whole:
            for tile in range(self._whole):
                mem_copy(tile_slice(gm_y, (self._lanes,), (tile,)), self._buf)
        if self._tail:
            start, length, tail = self._whole * self._lanes, self._length, self._tail
            mem_copy(gm_y[start:length], self._buf[0:tail])


class FillZero:
    def __init__(self, length, lanes):
        self._length = length
        self._lanes = lanes

    @host
    def run(self, gm_y):
        op = _FillZeroKernel(self._length, self._lanes)
        op[1](gm_y)


def _validate_input(x, rank):
    if x.dim() != rank:
        raise ValueError(f"x must be {rank}D")
    if x.dtype != torch.float32:
        raise TypeError("this example supports float32 only")
    if x.device.type != "npu" or not x.is_contiguous():
        raise ValueError("x must be a contiguous NPU tensor")


def _vector_core_limit(device):
    info = get_platform_info(stream=torch.npu.current_stream(device))
    if not info.available or info.vector_core_num <= 0:
        raise RuntimeError("no effective vector core count for the executing stream")
    return info.vector_core_num


def _check_ub(layout, *f32_allocations):
    # Each independent allocation starts at the supplied UB address alignment.
    required = sum(
        _ceil_div(n, layout.f32_unit) * layout.unit_bytes for n in f32_allocations
    )
    capacity = get_mem_size("ub")
    if required > capacity:
        raise ValueError(
            f"example requires {required} UB bytes, target provides {capacity}"
        )


def _fill_empty_sum(out, layout):
    _check_ub(layout, layout.f32_lanes)
    FillZero(out.numel(), layout.f32_lanes).run(out.reshape(-1))
    return out


def reduce_sum_last_dim(x: torch.Tensor, *, layout: VectorLayout) -> torch.Tensor:
    """2D f32 末轴 sum，R 可占至多一整个寄存器的 partial。"""
    _validate_input(x, 2)
    rows, cols = x.shape
    lanes = layout.f32_lanes
    out = torch.empty((rows,), dtype=x.dtype, device=x.device)
    if not rows:
        return out
    with torch.npu.device(x.device):
        cores = _vector_core_limit(x.device)
        if not cols:
            return _fill_empty_sum(out, layout)
        if cols > lanes * lanes:
            raise ValueError(
                "the two-pass example supports at most f32_lanes squared columns"
            )
        rows_per_block = 2 if rows % 2 == 0 else 1
        _check_ub(layout, lanes, lanes, lanes, rows_per_block * lanes, rows_per_block)
        ReduceLastTailR(rows, cols, rows_per_block, lanes, cores).run(x, out)
    return out


def reduce_sum_mid_dim(x: torch.Tensor, *, layout: VectorLayout) -> torch.Tensor:
    """3D f32 中间轴 sum，非空时 A0 对齐并可放入单条寄存器。"""
    _validate_input(x, 3)
    a1, r, a0 = x.shape
    lanes = layout.f32_lanes
    out = torch.empty((a1, a0), dtype=x.dtype, device=x.device)
    if not a1 or not a0:
        return out
    with torch.npu.device(x.device):
        cores = _vector_core_limit(x.device)
        if not r:
            return _fill_empty_sum(out, layout)
        if a0 > lanes or a0 % layout.f32_unit:
            raise ValueError(
                "a0 must fit one register and obey the UB address alignment"
            )
        # vload reads a full register, including when the last row is shorter.
        tile_rows = r - 1 + _ceil_div(lanes, a0)
        _check_ub(layout, tile_rows * a0, a0)
        ReduceMidTailA(a1, r, a0, tile_rows, min(a1, cores)).run(x, out)
    return out


def group_sum_last_dim(
    x: torch.Tensor, blocks: int | None = None, *, layout: VectorLayout
) -> torch.Tensor:
    """2D f32 末轴分组 sum，每个 R 组的 partial 在栅栏后参与第二遍归约。"""
    _validate_input(x, 2)
    rows, cols = x.shape
    lanes = layout.f32_lanes
    with torch.npu.device(x.device):
        limit = min(lanes, _vector_core_limit(x.device))
        if blocks is not None and (type(blocks) is not int or not 1 <= blocks <= limit):
            raise ValueError(
                f"blocks must be a positive integer within the stream and register limit ({limit})"
            )
        if not rows or not cols:
            out = torch.empty((rows,), dtype=x.dtype, device=x.device)
            return _fill_empty_sum(out, layout) if rows else out
        if cols % lanes:
            raise ValueError("each group must contain a whole number of vector chunks")
        chunks = cols // lanes
        if blocks is None:
            blocks = min(chunks, limit)
            while chunks % blocks:
                blocks -= 1
        if chunks % blocks:
            raise ValueError("the number of vector chunks must be divisible by blocks")
        per_block = cols // blocks
        _check_ub(layout, per_block, 1, lanes, rows)
        out = torch.empty((rows,), dtype=x.dtype, device=x.device)
        ws = torch.empty((blocks, rows), dtype=x.dtype, device=x.device)
        GroupSumLast(rows, per_block, blocks, lanes).run(x, out, ws)
    return out


def main():
    torch.manual_seed(0)
    layout = parse_layout("ub-alignment")
    lanes = layout.f32_lanes
    unit = layout.f32_unit
    dev = torch.device("npu")

    x = torch.randn(8, min(8, lanes) * lanes, dtype=torch.float32, device=dev)
    torch.testing.assert_close(
        reduce_sum_last_dim(x, layout=layout).cpu(), x.cpu().sum(dim=-1)
    )
    print("base tail-R aligned: PASS")

    tail_cols = min(lanes, 4) * lanes - (lanes // 2)
    x = torch.randn(8, tail_cols, dtype=torch.float32, device=dev)
    torch.testing.assert_close(
        reduce_sum_last_dim(x, layout=layout).cpu(), x.cpu().sum(dim=-1)
    )
    print("base tail-R tail chunk: PASS")

    short_tail_cols = min(2, lanes - 1) * lanes + 1
    x = torch.randn(3, short_tail_cols, dtype=torch.float32, device=dev)
    torch.testing.assert_close(
        reduce_sum_last_dim(x, layout=layout).cpu(), x.cpu().sum(dim=-1)
    )
    print("base tail-R odd rows + short tail: PASS")

    x = torch.randn(4, 8, min(2 * unit, lanes), dtype=torch.float32, device=dev)
    torch.testing.assert_close(
        reduce_sum_mid_dim(x, layout=layout).cpu(), x.cpu().sum(dim=1)
    )
    print("base tail-A: PASS")

    x = torch.randn(3, 5, unit, dtype=torch.float32, device=dev)
    torch.testing.assert_close(
        reduce_sum_mid_dim(x, layout=layout).cpu(), x.cpu().sum(dim=1)
    )
    print("base tail-A odd r: PASS")

    x = torch.randn(2, 16 * lanes, dtype=torch.float32, device=dev)
    torch.testing.assert_close(
        group_sum_last_dim(x, layout=layout).cpu(), x.cpu().sum(dim=-1)
    )
    print("group + BlockSync: PASS")

    x = torch.randn(1, 16 * lanes, dtype=torch.float32, device=dev)
    torch.testing.assert_close(
        group_sum_last_dim(x, layout=layout).cpu(), x.cpu().sum(dim=-1)
    )
    print("group single row: PASS")

    x = torch.empty((8, 0), dtype=torch.float32, device=dev)
    y = reduce_sum_last_dim(x, layout=layout)
    torch.testing.assert_close(y.cpu(), torch.zeros(8))
    print("EMPTY_R: PASS")

    x = torch.empty((0, 8), dtype=torch.float32, device=dev)
    y = reduce_sum_last_dim(x, layout=layout)
    assert y.shape == (0,)
    print("EMPTY_A(no launch): PASS")

    torch.npu.synchronize()


if __name__ == "__main__":
    main()
