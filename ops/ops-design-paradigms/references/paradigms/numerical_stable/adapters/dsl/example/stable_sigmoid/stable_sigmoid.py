# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""T6 piecewise sigmoid: exp's argument is nonpositive on either finite branch."""

import cannbotdsl as cb
import torch
import torch_npu  # noqa: F401
from cannbotdsl import Dim, Tensor, TensorSpec, dtypes
from cannbotdsl.lang.constexpr import const_expr
from cannbotdsl.lang.host import host
from cannbotdsl.lang.kernel import kernel
from cannbotdsl.lang.vf import vf
from cannbotdsl.ops import simt
from cannbotdsl.ops.info import get_platform_info

THREADS = 256
DTYPES = {
    torch.float16: dtypes.float16,
    torch.bfloat16: dtypes.bfloat16,
    torch.float32: dtypes.float32,
}
_programs = {}


@kernel
class SigmoidKernel:
    def __init__(self, dtype):
        self.dtype = dtype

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
                value = x[i]
                if const_expr(self.dtype != dtypes.float32):
                    value = simt.cast(value, dtype=dtypes.float32)
                one = dtypes.float32(1.0)
                # T6: a real SIMT branch avoids evaluating exp(-x) for x < 0.
                if value >= dtypes.float32(0.0):
                    e = simt.exp(-value)
                    result = one / (one + e)
                    if const_expr(self.dtype != dtypes.float32):
                        result = simt.cast(result, dtype=self.dtype)
                    y[i] = result
                else:
                    e = simt.exp(value)
                    result = e / (one + e)
                    if const_expr(self.dtype != dtypes.float32):
                        result = simt.cast(result, dtype=self.dtype)
                    y[i] = result


class SigmoidProgram:
    def __init__(self, dtype):
        self.dtype = dtype

    @host
    def run(self, x: Tensor, y: Tensor):
        total = dtypes.int64(x.shape[0])
        cores = get_platform_info().vector_core_num
        blocks = (total + THREADS - 1) // THREADS
        if blocks > cores:
            blocks = cores
        SigmoidKernel(self.dtype)[blocks](x, y, total)


def stable_sigmoid(x: torch.Tensor) -> torch.Tensor:
    """Preserve the shape and FP16/BF16/FP32 dtype of a contiguous NPU tensor."""
    if x.device.type != "npu":
        raise ValueError("x must be an NPU tensor")
    if x.device.index != torch.npu.current_device():
        raise ValueError("set the current NPU device to x.device before calling")
    if x.dtype not in DTYPES:
        raise TypeError("supported dtypes are float16, bfloat16 and float32")
    if not x.is_contiguous():
        raise ValueError("x must be contiguous")
    y = torch.empty_like(x)
    if x.numel() == 0:
        return y

    key = (x.device.index, x.dtype)
    if key not in _programs:
        n = Dim("elements", min=1)
        spec = TensorSpec((n,), DTYPES[x.dtype])
        _programs[key] = cb.compile(SigmoidProgram(DTYPES[x.dtype]).run, spec, spec)
    _programs[key](x.reshape(-1), y.reshape(-1))
    return y


def clear_program_cache():
    """Wait for outstanding work, then release programs retained by this example."""
    for key, program in list(_programs.items()):
        torch.npu.synchronize(key[0])
        program.close()
        del _programs[key]
