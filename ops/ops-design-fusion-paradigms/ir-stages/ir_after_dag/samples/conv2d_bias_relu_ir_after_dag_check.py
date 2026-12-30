#!/usr/bin/env python3
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""conv2d_bias_relu_ir_after_dag 算子特定校验（gate_lib 反例驱动）"""

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_COMMON = os.path.join(_HERE, "..", "..", "..", "common")
sys.path.insert(0, _COMMON)
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
from gate_lib import GateSet, Parts, Verdict

import numpy as np
import conv2d_bias_relu_ir_after_dag as ir

globals().update({k: v for k, v in vars(ir).items() if not k.startswith("__")})


# ---- 输入构造 ----
def make_inputs(shape=(1, 2, 5, 5), cout=3, ksize=(2, 2), dtype=np.float32):
    rng = np.random.default_rng(0)
    n, c, h, w = shape
    x = rng.standard_normal((n, c, h, w)).astype(dtype)
    weight = rng.standard_normal((cout, c, ksize[0], ksize[1])).astype(dtype)
    bias = rng.standard_normal(cout).astype(dtype)
    return x, weight, bias


def _golden(x, w, bias):
    n, c, h, wd = x.shape
    co, _, kh, kw = w.shape
    ho, wo = h - kh + 1, wd - kw + 1
    out = np.zeros((n, co, ho, wo), dtype=x.dtype)
    for i in range(ho):
        row_end = i + kh
        for j in range(wo):
            col_end = j + kw
            patch = x[:, :, i:row_end, j:col_end]
            out[:, :, i, j] = (patch[:, None] * w[None]).sum((2, 3, 4))
    return np.maximum(out + bias[None, :, None, None], 0.0)


def _dag_no_bias(x, w, bias):
    windows = np.lib.stride_tricks.sliding_window_view(
        x, (w.shape[2], w.shape[3]), axis=(2, 3)
    )
    conv = np.einsum("nchwab,ocab->nohw", windows, w)
    y = np.maximum(conv, 0)
    return y


def _dag_no_relu(x, w, bias):
    windows = np.lib.stride_tricks.sliding_window_view(
        x, (w.shape[2], w.shape[3]), axis=(2, 3)
    )
    conv = np.einsum("nchwab,ocab->nohw", windows, w)
    y = conv + bias[None, :, None, None]
    return y


# ---- 校验（gate_lib 反例驱动）----
def check():
    x, w, bias = make_inputs()
    parts = Parts(x=x, w=w, bias=bias, dag=conv2d_bias_relu_dag)
    gates = GateSet("conv2d_bias_relu ir_after_dag", parts)

    @gates.gate(
        "GOLDEN",
        inputs=("dag",),
        covers=("GOLDEN",),
        must_catch=[("丢掉偏置", lambda p: p.mutate("dag", lambda _: _dag_no_bias))],
    )
    def golden(p):
        errs = []
        for dtype in (np.float32, np.float64):
            for shape, cout, ksize in [
                ((1, 2, 5, 5), 3, (2, 2)),
                ((2, 1, 6, 6), 4, (3, 3)),
            ]:
                x, w, bias = make_inputs(shape, cout, ksize, dtype)
                y = p.dag(x, w, bias)
                g = _golden(x, w, bias)
                if not np.allclose(y, g, rtol=1e-2, atol=1e-4):
                    errs.append((shape, cout, ksize, dtype))
        x0 = np.zeros((1, 2, 5, 5), dtype=np.float32)
        w0 = np.ones((3, 2, 2, 2), dtype=np.float32)
        b0 = np.zeros(3, dtype=np.float32)
        y0 = p.dag(x0, w0, b0)
        if not np.all(np.isfinite(y0)):
            errs.append(("病态全零",))
        return Verdict(bool(not errs), evidence={"errs": errs})

    @gates.gate(
        "INVARIANT",
        inputs=("x", "w", "bias", "dag"),
        covers=("INVARIANT",),
        must_catch=[
            ("去掉 relu 激活", lambda p: p.mutate("dag", lambda _: _dag_no_relu))
        ],
    )
    def invariant(p):
        y = p.dag(p.x, p.w, p.bias)
        return Verdict(
            bool(np.all(y >= 0)), evidence={"negative_count": int(np.sum(y < 0))}
        )

    gates.require_coverage(("GOLDEN", "INVARIANT"))
    ok = gates.run(exit_on_finish=False)
    assert ok, "gate_lib 反例驱动校验未通过"


if __name__ == "__main__":
    check()
