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

"""layer_norm_ir_after_preprocess 算子特定校验（gate_lib 反例驱动）"""

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_COMMON = os.path.join(_HERE, "..", "..", "..", "common")
sys.path.insert(0, _COMMON)
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
from gate_lib import GateSet, Parts, Verdict

import numpy as np
import layer_norm_ir_after_preprocess as ir

globals().update({k: v for k, v in vars(ir).items() if not k.startswith("__")})


# ---- 输入构造 ----
def make_inputs(shape=(4, 8), dtype=np.float32):
    rng = np.random.default_rng(0)
    x = rng.standard_normal(shape).astype(dtype)
    gamma = rng.standard_normal(shape[-1]).astype(dtype)
    beta = rng.standard_normal(shape[-1]).astype(dtype)
    return x, gamma, beta


def _preprocess_bad_shape(x, gamma, beta):
    shape = tuple(x.shape)
    rank = len(shape)
    pattern = "A" * (rank - 1) + "R"
    merged_shape = shape[:-1]
    dtype = x.dtype
    stride = _stride(merged_shape)
    return pattern, merged_shape, stride, dtype


def _preprocess_bad_stride(x, gamma, beta):
    shape = tuple(x.shape)
    rank = len(shape)
    pattern = "A" * (rank - 1) + "R"
    merged_shape = shape
    dtype = x.dtype
    stride = tuple(reversed(_stride(merged_shape)))
    return pattern, merged_shape, stride, dtype


# ---- 校验（gate_lib 反例驱动）----
def check():
    x, gamma, beta = make_inputs()
    parts = Parts(x=x, gamma=gamma, beta=beta, preprocess=preprocess)
    gates = GateSet("layer_norm preprocess", parts)

    @gates.gate(
        "SHAPE",
        inputs=("x", "gamma", "beta", "preprocess"),
        covers=("SHAPE",),
        must_catch=[
            (
                "merged_shape 丢维",
                lambda p: p.mutate("preprocess", lambda _: _preprocess_bad_shape),
            )
        ],
    )
    def shape(p):
        _, merged_shape, _, _ = p.preprocess(p.x, p.gamma, p.beta)
        ok = bool(
            np.prod(merged_shape) == np.prod(p.x.shape)
            and merged_shape == tuple(p.x.shape)
        )
        return Verdict(
            ok, evidence={"merged_shape": merged_shape, "raw": tuple(p.x.shape)}
        )

    @gates.gate(
        "PATTERN_DTYPE",
        inputs=("x", "gamma", "beta", "preprocess"),
        covers=("PATTERN_DTYPE",),
        must_catch=[
            (
                "stride 反序",
                lambda p: p.mutate("preprocess", lambda _: _preprocess_bad_stride),
            )
        ],
    )
    def pattern_dtype(p):
        pattern, merged_shape, stride, dtype = p.preprocess(p.x, p.gamma, p.beta)
        ok = (
            len(pattern) == len(merged_shape)
            and pattern == "A" * (len(p.x.shape) - 1) + "R"
            and stride == _stride(merged_shape)
            and dtype == p.x.dtype
        )
        return Verdict(
            bool(ok),
            evidence={"pattern": pattern, "stride": stride, "dtype": str(dtype)},
        )

    gates.require_coverage(("SHAPE", "PATTERN_DTYPE"))
    ok = gates.run(exit_on_finish=False)
    assert ok, "gate_lib 反例驱动校验未通过"


if __name__ == "__main__":
    check()
