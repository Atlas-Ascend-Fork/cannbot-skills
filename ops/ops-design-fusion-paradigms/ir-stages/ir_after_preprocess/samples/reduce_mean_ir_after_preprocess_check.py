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

"""reduce_mean_ir_after_preprocess 算子特定校验（gate_lib 反例驱动）"""

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_COMMON = os.path.join(_HERE, "..", "..", "..", "common")
sys.path.insert(0, _COMMON)
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
from gate_lib import GateSet, Parts, Verdict

import numpy as np
import reduce_mean_ir_after_preprocess as ir

globals().update({k: v for k, v in vars(ir).items() if not k.startswith("__")})


# ---- 输入构造 ----
def make_inputs(shape=(4, 8), dtype=np.float32):
    rng = np.random.default_rng(0)
    x = rng.standard_normal(shape).astype(dtype)
    return (x,)


def _run_preprocess(x, flip_stride=False):
    shape = tuple(x.shape)
    rank = len(shape)
    norm_axes = sorted({(a + rank) % rank for a in (REDUCE_AXIS,)})
    raw_pattern = ["A"] * rank
    for a in norm_axes:
        raw_pattern[a] = "R"
    dedup_shape, dedup_pattern = [], []
    for i in range(rank):
        if shape[i] == 1:
            continue
        dedup_shape.append(shape[i])
        dedup_pattern.append(raw_pattern[i])
    merged_shape, pattern_chars = [], []
    for i in range(len(dedup_shape)):
        if i > 0 and dedup_pattern[i] == pattern_chars[-1]:
            merged_shape[-1] *= dedup_shape[i]
        else:
            merged_shape.append(dedup_shape[i])
            pattern_chars.append(dedup_pattern[i])
    merged_shape = tuple(merged_shape)
    pattern = "".join(pattern_chars)
    dtype = x.dtype
    stride = _stride(merged_shape)
    if flip_stride:
        stride = tuple(reversed(stride))
    return pattern, merged_shape, stride, dtype


def _preprocess_bad_shape(x):
    pattern, merged_shape, stride, dtype = _run_preprocess(x)
    merged_shape = merged_shape[1:]
    return pattern[1:], merged_shape, _stride(merged_shape), dtype


def _preprocess_bad_stride(x):
    return _run_preprocess(x, flip_stride=True)


def check():
    (x,) = make_inputs()
    parts = Parts(x=x, preprocess=preprocess)
    gates = GateSet("reduce_mean preprocess", parts)

    @gates.gate(
        "SHAPE",
        inputs=("x", "preprocess"),
        covers=("SHAPE",),
        must_catch=[
            (
                "merged_shape 加维破坏守恒",
                lambda p: p.mutate("preprocess", lambda _: _preprocess_bad_shape),
            )
        ],
    )
    def shape(p):
        _, merged_shape, _, _ = p.preprocess(p.x)
        ok = bool(np.prod(merged_shape) == np.prod(p.x.shape))
        return Verdict(
            ok, evidence={"merged_shape": merged_shape, "raw": tuple(p.x.shape)}
        )

    @gates.gate(
        "PATTERN_DTYPE",
        inputs=("x", "preprocess"),
        covers=("PATTERN_DTYPE",),
        must_catch=[
            (
                "stride 反序",
                lambda p: p.mutate("preprocess", lambda _: _preprocess_bad_stride),
            )
        ],
    )
    def pattern_dtype(p):
        pattern, merged_shape, stride, dtype = p.preprocess(p.x)
        ok = bool(
            len(pattern) == len(merged_shape)
            and pattern == "AR"
            and stride == _stride(merged_shape)
            and dtype == p.x.dtype
        )
        return Verdict(
            ok, evidence={"pattern": pattern, "stride": stride, "dtype": str(dtype)}
        )

    gates.require_coverage(("SHAPE", "PATTERN_DTYPE"))
    ok = gates.run(exit_on_finish=False)
    assert ok, "gate_lib 反例驱动校验未通过"


if __name__ == "__main__":
    check()
