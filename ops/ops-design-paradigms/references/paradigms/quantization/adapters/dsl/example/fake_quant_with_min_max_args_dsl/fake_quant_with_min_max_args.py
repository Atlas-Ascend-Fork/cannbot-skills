# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""fake_quant_with_min_max_args on Ascend950 (CANNBot-DSL, DAV_3510).

Exact CANNBot-DSL translation of the AscendC arch35 implementation
(ops-nn quant/fake_quant_with_min_max_args, op_host/arch35 tiling + regbase kernel):

* Host Nudge: same numpy.float32 chain (H1-H5).
* Tiling: baseLen = min(DEFAULT_BASE_LEN=8192, maxBaseLen=15744); n < baseLen
  shrinks to ceil(n/64)*64. Core split: numCore = min(coreNum, ceil(n/64));
  blockFactor = align_up(ceil(n/numCore), 8); numCore = ceil(n/blockFactor);
  blockTailFactor = n - blockFactor*(numCore-1).
* Kernel: Init (blockOffset/blockLen) -> Process (loopNum/loopTail ->
  CopyIn / Compute / CopyOut); in/out RingBuffer depth=2 mirrors AscendC TQue.
* Compute: NaN mask -> upper clamp -> lower clamp -> floor(z+0.5) ->
  cast int32 -> cast float32 -> subtract quantZero -> multiply scale ->
  NaN passthrough -> store, matching the regbase instruction order.
Empty tensors return early on the Host; no kernel is launched.
"""

__all__ = ["fake_quant_with_min_max_args", "run", "FakeQuantArgumentError"]

import math
import threading

import numpy as np
import torch
import torch_npu  # noqa: F401  # registers the Ascend NPU device backend

import cannbotdsl
from cannbotdsl import (
    Dim,
    MemLoc,
    Tensor,
    TensorSpec,
    dtypes,
    get_platform_info,
    jit,
    make_layout,
)
from cannbotdsl.aot import export
from cannbotdsl.lang.host import host
from cannbotdsl.lang.kernel import kernel
from cannbotdsl.lang.vf import vf
from cannbotdsl.ops.arch import get_block_idx, get_block_num
from cannbotdsl.ops.info import get_mem_size
from cannbotdsl.ops.memcpy import mem_copy
from cannbotdsl.ops.reg import (
    mask_counter,
    update_mask,
    vadd,
    vcast,
    vdups,
    vfloor,
    vgt,
    vload,
    vlt,
    vmul,
    vne,
    vselect,
    vstore,
    vsub,
)
from cannbotdsl.ring_buffer import RingBuffer


class FakeQuantArgumentError(ValueError):
    """Spec-coded argument rejection (DESIGN §2.3); raised before any allocation or launch."""

    def __init__(self, message, error_code):
        super().__init__(message)
        self.error_code = error_code
        self.code = error_code


# Exact translation of AscendC op_host/arch35/..._tiling_arch35.cpp constants:
#   DEFAULT_BASE_LEN=8192, UB_RESERVE_BYTES=2048, IO_BUFFER_NUM=2, BUFF_NUM=2,
#   BLOCK_ALIGN_FP32=8, VL_ELEM_FP32=64, MIN_BLOCK_FACTOR=64.
_FLOAT32_BITS = 32
_FLOAT32_BYTES = 4
_VECTOR_REGISTER_BYTES = 256
_VECTOR_LANES = _VECTOR_REGISTER_BYTES // _FLOAT32_BYTES
_RING_DEPTH = 2
_DEFAULT_BASE_LEN = 8192
_UB_RESERVE_BYTES = 2048
_IO_BUFFER_NUM = 2
_BUFF_NUM = 2
_BLOCK_ALIGN_FP32 = 8
_MIN_BLOCK_FACTOR = 64

# Public contract bounds (spec.yaml attributes / inputs[0]).
_SUPPORTED_RANK = (1, 8)
_NUM_BITS_LIMITS = (2, 16)
_FLOAT32_LIMIT_ABS = 3.4e38


def _align_up(value, granularity):
    return ((value + granularity - 1) // granularity) * granularity


def _ascendc_tiling(n, core_num, ub_size):
    """Exact translation of AscendC FakeQuantWithMinMaxArgsTilingArch35::CalcTiling()."""
    if n == 0:
        return _DEFAULT_BASE_LEN, 0, 0, 0
    ub_avail = int(ub_size) - _UB_RESERVE_BYTES
    max_base_len = (
        (ub_avail // (_IO_BUFFER_NUM * _BUFF_NUM * _FLOAT32_BYTES))
        // _VECTOR_LANES
        * _VECTOR_LANES
    )
    if max_base_len <= 0:
        raise RuntimeError(
            "fake_quant_with_min_max_args: UB too small for the four ring slots "
            f"({ub_size} B queried); max base len={max_base_len}"
        )
    base_len = min(_DEFAULT_BASE_LEN, max_base_len)
    if base_len > n:
        base_len = _align_up(n, _VECTOR_LANES)
        if base_len == 0:
            base_len = _VECTOR_LANES
    core_upper = (n + _MIN_BLOCK_FACTOR - 1) // _MIN_BLOCK_FACTOR
    num_core = min(int(core_num), core_upper)
    if num_core < 1:
        num_core = 1
    block_factor = (n + num_core - 1) // num_core
    block_factor = _align_up(block_factor, _BLOCK_ALIGN_FP32)
    if block_factor == 0:
        block_factor = _BLOCK_ALIGN_FP32
    num_core = (n + block_factor - 1) // block_factor
    if num_core > int(core_num):
        num_core = int(core_num)
    block_tail = n - block_factor * (num_core - 1)
    if block_tail <= 0 or block_tail > block_factor:
        raise RuntimeError(
            "fake_quant_with_min_max_args: tiling not conservative "
            f"(totalLen={n}, numCore={num_core}, bf={block_factor}, bt={block_tail})"
        )
    return base_len, num_core, block_factor, block_tail


def _canonical_base_len(ub_size):
    ub_avail = int(ub_size) - _UB_RESERVE_BYTES
    max_base_len = (
        (ub_avail // (_IO_BUFFER_NUM * _BUFF_NUM * _FLOAT32_BYTES))
        // _VECTOR_LANES
        * _VECTOR_LANES
    )
    if max_base_len <= 0:
        raise RuntimeError("fake_quant_with_min_max_args: UB too small for export")
    return min(_DEFAULT_BASE_LEN, max_base_len)


def _normalize_bounds(min_value, max_value):
    """spec.attributes min/max: finite float32 values with min < max (DESIGN §5.1 step 5)."""
    bounds = []
    for name, value in (("min", min_value), ("max", max_value)):
        if isinstance(value, bool) or not isinstance(
            value, (int, float, np.integer, np.floating)
        ):
            raise FakeQuantArgumentError(
                f"{name} must be a real number, got {type(value).__name__}",
                "attribute_value_out_of_range",
            )
        number = float(value)
        if not math.isfinite(number):
            raise FakeQuantArgumentError(
                f"{name} must be a finite float32 value, got {number!r}",
                "attribute_value_out_of_range",
            )
        if abs(number) > _FLOAT32_LIMIT_ABS:
            raise FakeQuantArgumentError(
                f"{name}={number!r} exceeds the float32 finite domain +/-3.4e38",
                "attribute_value_out_of_range",
            )
        bounds.append(np.float32(number))
    min_f32, max_f32 = bounds
    if not min_f32 < max_f32:
        raise FakeQuantArgumentError(
            f"min={float(min_f32)!r} must be strictly less than max={float(max_f32)!r}",
            "attribute_value_out_of_range",
        )
    return min_f32, max_f32


def _normalize_num_bits(num_bits):
    """spec.attributes num_bits: integer in [2, 16] (DESIGN §5.1 step 5)."""
    if isinstance(num_bits, bool) or not isinstance(num_bits, (int, np.integer)):
        raise FakeQuantArgumentError(
            f"num_bits must be an integer, got {type(num_bits).__name__}",
            "attribute_value_out_of_range",
        )
    bits = int(num_bits)
    if not _NUM_BITS_LIMITS[0] <= bits <= _NUM_BITS_LIMITS[1]:
        raise FakeQuantArgumentError(
            f"num_bits={bits} outside the supported range "
            f"[{_NUM_BITS_LIMITS[0]}, {_NUM_BITS_LIMITS[1]}]",
            "attribute_value_out_of_range",
        )
    return bits


def _normalize_narrow_range(narrow_range):
    if not isinstance(narrow_range, (bool, np.bool_)):
        raise FakeQuantArgumentError(
            f"narrow_range must be a bool, got {type(narrow_range).__name__}",
            "attribute_value_out_of_range",
        )
    return bool(narrow_range)


def _host_nudge(min_f32, max_f32, num_bits, narrow_range):
    """DESIGN §1.1 HOST-NUDGE / §5.2: every step in numpy.float32, frozen order.

    Independent scale_inv division, division-based zero point, round-half-away
    nudged_zp, strict open-interval clipping and the integer-valued quant_zero
    recomputed from nudged_min.
    """
    qmin = np.float32(1.0) if narrow_range else np.float32(0.0)
    qmax = np.float32(float(2 ** int(num_bits) - 1))
    span = qmax - qmin
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        scale = (max_f32 - min_f32) / span
        scale_inv = span / (max_f32 - min_f32)
        zp_from_min = qmin - min_f32 / scale
        nudged_zp = np.copysign(
            np.floor(np.abs(zp_from_min) + np.float32(0.5)), zp_from_min
        )
        if zp_from_min < qmin:
            nudged_zp = qmin
        elif zp_from_min > qmax:
            nudged_zp = qmax
        nudged_min = (qmin - nudged_zp) * scale
        nudged_max = (qmax - nudged_zp) * scale
        quant_zero = np.floor(-nudged_min * scale_inv + np.float32(0.5))
    return nudged_min, nudged_max, quant_zero, scale, scale_inv


def _check_representable(min_f32, max_f32, scalars):
    """DESIGN §5.1 step 6: the interval and all derived scalars stay finite and positive."""
    nudged_min, nudged_max, quant_zero, scale, scale_inv = scalars
    span_value = np.float32(max_f32) - np.float32(min_f32)
    if not np.isfinite(span_value) or span_value <= 0:
        raise FakeQuantArgumentError(
            f"max-min={float(span_value)!r} is not representable as a positive finite float32",
            "attribute_value_out_of_range",
        )
    for name, value in (
        ("scale", scale),
        ("scale_inv", scale_inv),
        ("nudged_min", nudged_min),
        ("nudged_max", nudged_max),
        ("quant_zero", quant_zero),
    ):
        if not np.isfinite(value):
            raise FakeQuantArgumentError(
                f"derived {name}={float(value)!r} is not finite for the requested interval",
                "attribute_value_out_of_range",
            )
    if scale <= 0 or scale_inv <= 0:
        raise FakeQuantArgumentError(
            f"derived scale={float(scale)!r} / scale_inv={float(scale_inv)!r} must stay positive",
            "attribute_value_out_of_range",
        )


def _validate_and_nudge(x, min_value, max_value, num_bits, narrow_range):
    """HOST-VALIDATE (DESIGN §5.1 order) followed by HOST-NUDGE (§5.2)."""
    if not isinstance(x, torch.Tensor):
        raise TypeError("x must be a torch.Tensor")
    if x.device.type not in ("npu", "privateuseone"):
        raise ValueError(f"x must live on an NPU device, got {x.device}")
    if x.dtype is not torch.float32:
        raise FakeQuantArgumentError(
            f"x.dtype must be float32, got {x.dtype}", "dtype_not_supported"
        )
    if x.layout is not torch.strided or not x.is_contiguous() or x.is_neg():
        raise ValueError(
            "x must be a contiguous row-major (ND) strided tensor without negative strides"
        )
    rank = x.dim()
    if not _SUPPORTED_RANK[0] <= rank <= _SUPPORTED_RANK[1]:
        raise ValueError(
            f"x rank must be in [{_SUPPORTED_RANK[0]}, {_SUPPORTED_RANK[1]}], got {rank}"
        )
    min_f32, max_f32 = _normalize_bounds(min_value, max_value)
    bits = _normalize_num_bits(num_bits)
    narrow = _normalize_narrow_range(narrow_range)
    scalars = _host_nudge(min_f32, max_f32, bits, narrow)
    _check_representable(min_f32, max_f32, scalars)
    return scalars


@kernel
class _FakeQuantKernel:
    """Exact translation of AscendC regbase Init -> Process(CopyIn/Compute/CopyOut)."""

    def __init__(self, base_len):
        self.base_len = base_len

    def __call__(
        self,
        gm_x: Tensor,
        gm_y: Tensor,
        nudged_min: dtypes.float32,
        nudged_max: dtypes.float32,
        scale_inv: dtypes.float32,
        quant_zero: dtypes.float32,
        scale: dtypes.float32,
    ):
        start, count, tiles = self._core_range(gm_x)
        base_len = self.base_len
        x_ring = RingBuffer(
            MemLoc.UB, gm_x.dtype, make_layout((1, base_len)), depth=_RING_DEPTH
        )
        y_ring = RingBuffer(
            MemLoc.UB, gm_y.dtype, make_layout((1, base_len)), depth=_RING_DEPTH
        )
        for i in cannbotdsl.range(tiles):
            self._load_tile(x_ring, gm_x, start, count, i)
            self._compute_tile(
                x_ring,
                y_ring,
                count,
                i,
                nudged_min,
                nudged_max,
                scale_inv,
                quant_zero,
                scale,
            )
            self._store_tile(y_ring, gm_y, start, count, i)

    @jit
    def _core_range(self, gm_x):
        """AscendC CalcTiling split: blockFactor/tail, numCore from get_block_num()."""
        n = gm_x.shape[0]
        block_num = get_block_num()
        block_idx = get_block_idx()
        block_factor = (n + block_num - 1) // block_num
        block_factor = (
            (block_factor + _BLOCK_ALIGN_FP32 - 1) // _BLOCK_ALIGN_FP32
        ) * _BLOCK_ALIGN_FP32
        if block_factor == 0:
            block_factor = _BLOCK_ALIGN_FP32
        start = 0
        count = 0
        if block_idx < block_num:
            start = block_idx * block_factor
            if block_idx == block_num - 1:
                count = n - block_factor * (block_num - 1)
            else:
                count = block_factor
        tiles = (count + self.base_len - 1) // self.base_len
        return start, count, tiles

    @jit
    def _tile_bounds(self, start, count, tile_index):
        base_len = self.base_len
        offset = start + tile_index * base_len
        actual = min(base_len, count - tile_index * base_len)
        return offset, actual

    @jit
    def _load_tile(self, x_ring, gm_x, start, count, tile_index):
        g0, actual = self._tile_bounds(start, count, tile_index)
        g1 = g0 + actual
        x_slot = x_ring.next_write()
        mem_copy(
            x_slot[0:1, 0:actual],
            gm_x.view(1, gm_x.shape[0])[0:1, g0:g1],
        )

    @jit
    def _store_tile(self, y_ring, gm_y, start, count, tile_index):
        g0, actual = self._tile_bounds(start, count, tile_index)
        g1 = g0 + actual
        y_slot = y_ring.next_read()
        mem_copy(
            gm_y.view(1, gm_y.shape[0])[0:1, g0:g1],
            y_slot[0:1, 0:actual],
        )

    @jit
    def _compute_tile(
        self,
        x_ring,
        y_ring,
        count,
        tile_index,
        nudged_min,
        nudged_max,
        scale_inv,
        quant_zero,
        scale,
    ):
        base_len = self.base_len
        lanes = _VECTOR_LANES
        actual = min(base_len, count - tile_index * base_len)
        seg = (actual + lanes - 1) // lanes
        x_slot = x_ring.next_read().view(-1)
        y_slot = y_ring.next_write().view(-1)
        with vf(mode="simd"):
            min_reg = vdups(nudged_min, dtypes.float32)
            max_reg = vdups(nudged_max, dtypes.float32)
            sinv_reg = vdups(scale_inv, dtypes.float32)
            half_reg = vdups(0.5, dtypes.float32)
            scale_reg = vdups(scale, dtypes.float32)
            zero_point = vdups(quant_zero, dtypes.float32)
            remaining = mask_counter(actual)
            for segment in range(seg):
                offset = segment * lanes
                xv = vload(x_slot, offset)
                lane_mask, remaining = update_mask(remaining, elem_bits=_FLOAT32_BITS)

                nan_lanes = vne(xv, xv, mask=lane_mask)
                above = vgt(xv, max_reg, mask=lane_mask)
                clamped = vselect(max_reg, xv, cond_mask=above)
                below = vlt(clamped, min_reg, mask=lane_mask)
                clamped = vselect(min_reg, clamped, cond_mask=below)

                shifted = vsub(clamped, min_reg, mask=lane_mask)
                normalized = vmul(shifted, sinv_reg, mask=lane_mask)
                biased = vadd(normalized, half_reg, mask=lane_mask)
                floored = vfloor(biased, mask=lane_mask)

                quantized = vcast(floored, dtypes.int32, mask=lane_mask)
                quantized_f = vcast(quantized, dtypes.float32, mask=lane_mask)
                offset_f = vsub(quantized_f, zero_point, mask=lane_mask)
                dequantized = vmul(offset_f, scale_reg, mask=lane_mask)

                result = vselect(xv, dequantized, cond_mask=nan_lanes)
                vstore(y_slot, offset, result, lane_mask)


class _FakeQuantLauncher:
    """Host entry: binds runtime scalars and launches kernel[block_dim]."""

    def __init__(self, base_len):
        self.base_len = base_len

    @host
    def run(
        self,
        gm_x: Tensor,
        gm_y: Tensor,
        nudged_min: dtypes.float32,
        nudged_max: dtypes.float32,
        scale_inv: dtypes.float32,
        quant_zero: dtypes.float32,
        scale: dtypes.float32,
        block_dim: dtypes.int64,
    ):
        device_kernel = _FakeQuantKernel(self.base_len)
        device_kernel[block_dim](
            gm_x, gm_y, nudged_min, nudged_max, scale_inv, quant_zero, scale
        )


def build_program(base_len):
    """Compile factory for one base_len; five Nudge scalars + block_dim."""
    length = Dim("N", min=0, max=None)
    input_spec = TensorSpec((length,), dtypes.float32)
    output_spec = TensorSpec((length,), dtypes.float32)
    return cannbotdsl.compile(
        _FakeQuantLauncher(base_len).run,
        input_spec,
        output_spec,
        dtypes.float32,  # nudged_min
        dtypes.float32,  # nudged_max
        dtypes.float32,  # scale_inv
        dtypes.float32,  # quant_zero
        dtypes.float32,  # scale
        dtypes.int64,  # block_dim
    )


_PROGRAM_LOCK = threading.Lock()
_PROGRAM_CACHE = {}


def _launch_program(base_len):
    """Process-level program cache keyed by base_len."""
    with _PROGRAM_LOCK:
        program = _PROGRAM_CACHE.get(base_len)
        if program is None:
            program = build_program(base_len)
            _PROGRAM_CACHE[base_len] = program
        return program


def fake_quant_with_min_max_args(
    x, min_value=-6.0, max_value=6.0, num_bits=8, narrow_range=False
):
    """Per-tensor fake quantization (QAT) translated from the AscendC arch35 implementation."""
    scalars = _validate_and_nudge(x, min_value, max_value, num_bits, narrow_range)
    if x.numel() == 0:
        return torch.empty(x.shape, dtype=x.dtype, device=x.device)
    nudged_min, nudged_max, quant_zero, scale, scale_inv = scalars
    with torch.npu.device(x.device):
        y = torch.empty(x.shape, dtype=torch.float32, device=x.device)
        input_view = x.view(-1)
        output_view = y.view(-1)
        n = input_view.numel()
        stream = torch.npu.current_stream(x.device)
        core_count = int(get_platform_info(stream=stream).vector_core_num)
        ub_size = get_mem_size("ub")
        base_len, num_core, _block_factor, _block_tail = _ascendc_tiling(
            n, core_count, ub_size
        )
        program = _launch_program(base_len)
        program(
            input_view,
            output_view,
            float(nudged_min),
            float(nudged_max),
            float(scale_inv),
            float(quant_zero),
            float(scale),
            num_core,
        )
    return y


# DESIGN §2.1: the fixed runner entry resolves to the very same callable.
run = fake_quant_with_min_max_args


@export("fake_quant_with_min_max_args")
def export_fake_quant_with_min_max_args():
    """AOT export callback: same build factory, canonical base_len variant.

    Runtime uses base_len = ceil(n/64)*64 for n < 8192; those variants are JIT
    compiled on demand. Export demonstrates the canonical 8192 variant.
    """
    with build_program(_canonical_base_len(get_mem_size("ub"))):
        pass
