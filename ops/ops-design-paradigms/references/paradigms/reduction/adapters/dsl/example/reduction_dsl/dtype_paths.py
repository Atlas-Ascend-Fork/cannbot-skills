# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Reduction 范式的 dtype 路径，输入长度和数据块数由目标参数推导。

f16/bf16 解包并转换到 f32 后累加。有符号 int16 的标量求和用 vcast
保留符号，分块求和用返回 int32 的 vreduce_sum_datablock。
"""

import torch
import torch_npu  # noqa: F401

from cannbotdsl import Buffer, MemLoc, dtypes, host, kernel, mem_copy
from cannbotdsl.lang.vf import vf
from cannbotdsl.ops.reg import (
    RegLayout,
    UnpackMode,
    create_mask,
    update_mask,
    vadd,
    vcast,
    vload,
    vload_unpack,
    vreduce_sum,
    vreduce_sum_datablock,
    vstore,
    vstore_first,
)
from cannbotdsl.tensor import make_layout

from host_preprocess import VectorLayout, parse_layout


@kernel
class FloatSum:
    def __init__(self, src_dtype, f32_lanes):
        self._half = f32_lanes
        self._b = Buffer(MemLoc.UB, src_dtype, make_layout((2 * f32_lanes,)))
        self._o = Buffer(MemLoc.UB, dtypes.float32, make_layout((1,)))

    def __call__(self, src, dst):
        mem_copy(self._b, src)
        with vf(mode="simd"):
            m32 = create_mask(pattern="all", elem_bits=32)
            low = vload_unpack(self._b, 0, unpack_mode=UnpackMode.B16_TO_B32)
            high = vload_unpack(self._b, self._half, unpack_mode=UnpackMode.B16_TO_B32)
            x0 = vcast(low, dtypes.float32, mask=m32)
            x1 = vcast(high, dtypes.float32, mask=m32)
            total = vadd(vreduce_sum(x0, mask=m32), vreduce_sum(x1, mask=m32), mask=m32)
            vstore_first(self._o, 0, total)
        mem_copy(dst, self._o)


class SumFloat:
    def __init__(self, src_dtype, f32_lanes):
        self._dtype = src_dtype
        self._lanes = f32_lanes

    @host
    def run(self, src, dst):
        FloatSum(self._dtype, self._lanes)[1](src, dst)


@kernel
class I16Sum:
    """有符号 int16：vcast 分半符号扩展到 int32，再归约。"""

    def __init__(self, i16_lanes):
        self._b = Buffer(MemLoc.UB, dtypes.int16, make_layout((i16_lanes,)))
        self._o = Buffer(MemLoc.UB, dtypes.int32, make_layout((1,)))

    def __call__(self, src, dst):
        mem_copy(self._b, src)
        with vf(mode="simd"):
            m16 = create_mask(pattern="all", elem_bits=16)
            m32 = create_mask(pattern="all", elem_bits=32)
            r16 = vload(self._b, 0)
            lo = vcast(r16, dtypes.int32, mask=m16, reg_layout=RegLayout.ZERO)
            hi = vcast(r16, dtypes.int32, mask=m16, reg_layout=RegLayout.ONE)
            total = vadd(vreduce_sum(lo, mask=m32), vreduce_sum(hi, mask=m32), mask=m32)
            vstore_first(self._o, 0, total)
        mem_copy(dst, self._o)


class SumI16:
    def __init__(self, i16_lanes):
        self._lanes = i16_lanes

    @host
    def run(self, src, dst):
        I16Sum(self._lanes)[1](src, dst)


@kernel
class I16SumDataBlock:
    """每个输入数据块输出一个 int32 和。"""

    def __init__(self, i16_lanes, block_count):
        self._block_count = block_count
        self._b = Buffer(MemLoc.UB, dtypes.int16, make_layout((i16_lanes,)))
        self._o = Buffer(MemLoc.UB, dtypes.int32, make_layout((block_count,)))

    def __call__(self, src, dst):
        mem_copy(self._b, src)
        with vf(mode="simd"):
            m16 = create_mask(pattern="all", elem_bits=16)
            out_mask, _ = update_mask(self._block_count, elem_bits=32)
            block_sums = vreduce_sum_datablock(vload(self._b, 0), mask=m16)
            vstore(self._o, 0, block_sums, out_mask)
        mem_copy(dst, self._o)


class SumI16DataBlock:
    def __init__(self, i16_lanes, block_count):
        self._lanes = i16_lanes
        self._block_count = block_count

    @host
    def run(self, src, dst):
        I16SumDataBlock(self._lanes, self._block_count)[1](src, dst)


def check_paths(layout: VectorLayout):
    device = torch.device("npu", torch.npu.current_device())
    i16_lanes = 2 * layout.f32_lanes
    i16_per_block = 2 * layout.f32_unit
    block_count = i16_lanes // i16_per_block

    seq = torch.arange(i16_lanes, dtype=torch.float32)
    for torch_dtype, dsl_dtype, values in (
        (torch.float16, dtypes.float16, seq * 0.5),
        (torch.bfloat16, dtypes.bfloat16, 0.25 - seq * 0.75),
    ):
        src = values.to(torch_dtype)
        out = torch.full((1,), float("nan"), dtype=torch.float32, device=device)
        SumFloat(dsl_dtype, layout.f32_lanes).run(src.to(device), out)
        torch.testing.assert_close(out.cpu(), src.float().sum().reshape(1))
        print(f"{torch_dtype} -> f32 sum: PASS")

    signed = (torch.arange(i16_lanes, dtype=torch.int32) - i16_lanes // 2).to(
        torch.int16
    )
    src = signed.to(device)
    sentinel = torch.iinfo(torch.int32).min
    out = torch.full((1,), sentinel, dtype=torch.int32, device=device)
    SumI16(i16_lanes).run(src, out)
    torch.testing.assert_close(out.cpu(), signed.sum(dtype=torch.int32).reshape(1))
    print("int16 -> int32 signed sum: PASS")

    blocks = torch.full((block_count,), sentinel, dtype=torch.int32, device=device)
    SumI16DataBlock(i16_lanes, block_count).run(src, blocks)
    expected = signed.reshape(block_count, i16_per_block).sum(dim=1, dtype=torch.int32)
    torch.testing.assert_close(blocks.cpu(), expected)
    print("int16 datablock sums: PASS")


if __name__ == "__main__":
    check_paths(parse_layout("datablock"))
