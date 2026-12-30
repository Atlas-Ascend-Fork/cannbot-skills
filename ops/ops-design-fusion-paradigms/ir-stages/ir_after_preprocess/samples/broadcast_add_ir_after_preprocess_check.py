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

"""broadcast_add_ir_after_preprocess 算子特定校验（gate_lib 反例驱动）"""

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_COMMON = os.path.join(_HERE, "..", "..", "..", "common")
sys.path.insert(0, _COMMON)
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
from gate_lib import GateSet, Parts, Verdict

import numpy as np
import broadcast_add_ir_after_preprocess as ir

globals().update({k: v for k, v in vars(ir).items() if not k.startswith("__")})


# ---- 输入构造 ----
def make_inputs(shapes=((4, 1), (1, 8), (8,)), dtype=np.float32):
    rng = np.random.default_rng(0)
    a = rng.standard_normal(shapes[0]).astype(dtype)
    b = rng.standard_normal(shapes[1]).astype(dtype)
    c = rng.standard_normal(shapes[2]).astype(dtype)
    return a, b, c


def _preprocess_bad_shape(a, b, c):
    shapes = [tuple(t.shape) for t in (a, b, c)]
    rank = max(len(s) for s in shapes)
    aligned = [(1,) * (rank - len(s)) + s for s in shapes]
    merged_shape = tuple(max(d) for d in zip(*aligned))[:-1]
    pattern = "".join(
        "B" if any(s[i] == 1 and merged_shape[i] > 1 for s in aligned) else "A"
        for i in range(len(merged_shape))
    )
    dtype = a.dtype
    stride = _stride(merged_shape)
    return pattern, merged_shape, stride, dtype


def _preprocess_bad_stride(a, b, c):
    shapes = [tuple(t.shape) for t in (a, b, c)]
    rank = max(len(s) for s in shapes)
    aligned = [(1,) * (rank - len(s)) + s for s in shapes]
    merged_shape = tuple(max(d) for d in zip(*aligned))
    pattern = "".join(
        "B" if any(s[i] == 1 and merged_shape[i] > 1 for s in aligned) else "A"
        for i in range(rank)
    )
    dtype = a.dtype
    stride = tuple(reversed(_stride(merged_shape)))
    return pattern, merged_shape, stride, dtype


def check():
    a, b, c = make_inputs()
    parts = Parts(a=a, b=b, c=c, preprocess=preprocess)
    gates = GateSet("broadcast_add preprocess", parts)

    @gates.gate(
        "SHAPE",
        inputs=("a", "b", "c", "preprocess"),
        covers=("SHAPE",),
        must_catch=[
            (
                "merged_shape 丢维",
                lambda p: p.mutate("preprocess", lambda _: _preprocess_bad_shape),
            )
        ],
    )
    def shape(p):
        _, merged_shape, _, _ = p.preprocess(p.a, p.b, p.c)
        ref = np.broadcast_shapes(p.a.shape, p.b.shape, p.c.shape)
        ok = bool(merged_shape == ref)
        return Verdict(ok, evidence={"merged_shape": merged_shape, "ref": tuple(ref)})

    @gates.gate(
        "PATTERN_DTYPE",
        inputs=("a", "b", "c", "preprocess"),
        covers=("PATTERN_DTYPE",),
        must_catch=[
            (
                "stride 反序",
                lambda p: p.mutate("preprocess", lambda _: _preprocess_bad_stride),
            )
        ],
    )
    def pattern_dtype(p):
        pattern, merged_shape, stride, dtype = p.preprocess(p.a, p.b, p.c)
        ok = bool(
            len(pattern) == len(merged_shape)
            and "B" in pattern
            and stride == _stride(merged_shape)
            and dtype == p.a.dtype
        )
        return Verdict(
            ok, evidence={"pattern": pattern, "stride": stride, "dtype": str(dtype)}
        )

    gates.require_coverage(("SHAPE", "PATTERN_DTYPE"))
    ok = gates.run(exit_on_finish=False)
    assert ok, "gate_lib 反例驱动校验未通过"


if __name__ == "__main__":
    check()
