# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Value-dependent output length: Python reads count, DSL copies x[:count]."""

import cannbotdsl as cb
import torch
import torch_npu  # noqa: F401
from cannbotdsl import Dim, Tensor, TensorSpec, dtypes
from cannbotdsl.lang.host import host
from cannbotdsl.lang.kernel import kernel
from cannbotdsl.lang.vf import vf
from cannbotdsl.ops import simt
from cannbotdsl.ops.info import get_platform_info

THREADS = 256
_programs = {}


@kernel
class PrefixCopy:
    def __call__(self, x: Tensor, y: Tensor, total):
        with vf(mode="simt", thread=THREADS):
            tid = simt.cast(
                simt.block_idx()[0] * simt.thread_dim()[0] + simt.thread_idx()[0],
                dtype=dtypes.int64,
            )
            step = simt.cast(
                simt.grid_dim()[0] * simt.thread_dim()[0], dtype=dtypes.int64
            )
            for i in cb.range(tid, total, step):
                y[i] = x[i]


@host
def _run(x: Tensor, y: Tensor):
    # count was resolved by the Python wrapper; @host reads shape metadata only.
    total = dtypes.int64(y.shape[0])
    cores = get_platform_info().vector_core_num
    blocks = (total + THREADS - 1) // THREADS
    if blocks > cores:
        blocks = cores
    PrefixCopy()[blocks](x, y, total)


def dynamic_prefix(x: torch.Tensor, count: torch.Tensor) -> torch.Tensor:
    """Return a new FP32 NPU tensor containing the first count elements of x.

    count is a single-element int32/int64 tensor on x's device. Reading it with
    item() intentionally synchronizes the device value before output allocation.
    This wrapper is an eager example, not a graph-capture implementation.
    """
    if x.device.type != "npu" or count.device != x.device:
        raise ValueError("x and count must be on the same NPU device")
    if x.device.index != torch.npu.current_device():
        raise ValueError("set the current NPU device to x.device before calling")
    if x.dtype != torch.float32 or count.dtype not in (torch.int32, torch.int64):
        raise TypeError("x must be float32 and count must be int32/int64")
    if x.ndim != 1 or not x.is_contiguous() or count.numel() != 1:
        raise ValueError("x must be contiguous and rank 1; count needs one element")

    length = int(count.item())
    if not 0 <= length <= x.numel():
        raise ValueError("count must be in [0, x.numel()]")
    y = torch.empty((length,), dtype=x.dtype, device=x.device)
    if length == 0:
        return y

    device = x.device.index
    if device not in _programs:
        n = Dim("input_length", min=1)
        m = Dim("output_length", min=1)
        _programs[device] = cb.compile(
            _run, TensorSpec((n,), dtypes.float32), TensorSpec((m,), dtypes.float32)
        )
    _programs[device](x, y)
    return y


def clear_program_cache():
    """Wait for outstanding work, then release programs retained by this example."""
    for device, program in list(_programs.items()):
        torch.npu.synchronize(device)
        program.close()
        del _programs[device]
