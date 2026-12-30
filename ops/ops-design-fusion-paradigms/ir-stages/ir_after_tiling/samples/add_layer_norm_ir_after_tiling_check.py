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

"""add_layer_norm_ir_after_tiling 算子特定校验（gate_lib 反例驱动）"""

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_COMMON = os.path.join(_HERE, "..", "..", "..", "common")
sys.path.insert(0, _COMMON)
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
from gate_lib import GateSet, Parts, Verdict

import numpy as np
import add_layer_norm_ir_after_tiling as ir

globals().update({k: v for k, v in vars(ir).items() if not k.startswith("__")})


def make_inputs(shape=(4, 8), dtype=np.float32):
    rng = np.random.default_rng(0)
    x = rng.standard_normal(shape).astype(dtype)
    residual = rng.standard_normal(shape).astype(dtype)
    gamma = rng.standard_normal(shape[-1]).astype(dtype)
    beta = rng.standard_normal(shape[-1]).astype(dtype)
    return x, residual, gamma, beta


def _compute_tiling_bad_base(pattern, merged_shape, stride, dtype):
    n = merged_shape[0]
    h = int(np.prod(merged_shape[1:]))
    block_dim = min(VECTOR_CORE_NUM, n)
    base = n // block_dim + 1
    rem = n % block_dim
    return TilingData(block_dim, base, rem, 0, 1, n, h)


def _compute_tiling_bad_outer(pattern, merged_shape, stride, dtype):
    n = merged_shape[0]
    h = int(np.prod(merged_shape[1:]))
    block_dim = min(VECTOR_CORE_NUM, n)
    base = n // block_dim
    rem = n % block_dim
    return TilingData(block_dim, base, rem, 0, 1, n - 1, h)


def check():
    x, residual, gamma, beta = make_inputs()
    pattern, merged_shape, stride, dtype = preprocess(x, residual, gamma, beta)
    parts = Parts(
        pattern=pattern,
        merged_shape=merged_shape,
        stride=stride,
        dtype=dtype,
        compute_tiling=compute_tiling,
    )
    gates = GateSet("add_layer_norm tiling", parts)

    @gates.gate(
        "SPLIT",
        inputs=("pattern", "merged_shape", "stride", "dtype", "compute_tiling"),
        covers=("SPLIT",),
        must_catch=[
            (
                "base 多 1",
                lambda p: p.mutate(
                    "compute_tiling", lambda _: _compute_tiling_bad_base
                ),
            )
        ],
    )
    def split(p):
        td = p.compute_tiling(p.pattern, p.merged_shape, p.stride, p.dtype)
        n = p.merged_shape[0]
        ok = bool(
            td.block_dim == min(VECTOR_CORE_NUM, n)
            and td.rem * (td.base + 1) + (td.block_dim - td.rem) * td.base == n
            and 0 <= td.rem < td.block_dim
        )
        return Verdict(
            ok,
            evidence={
                "block_dim": td.block_dim,
                "base": td.base,
                "rem": td.rem,
                "n": n,
            },
        )

    @gates.gate(
        "UB_OUTER",
        inputs=("pattern", "merged_shape", "stride", "dtype", "compute_tiling"),
        covers=("UB_OUTER",),
        must_catch=[
            (
                "ub_outer 少 1",
                lambda p: p.mutate(
                    "compute_tiling", lambda _: _compute_tiling_bad_outer
                ),
            ),
        ],
    )
    def ub_outer(p):
        td = p.compute_tiling(p.pattern, p.merged_shape, p.stride, p.dtype)
        n = p.merged_shape[0]
        ok = bool(
            td.ub_outer == (n + td.ub_inner - 1) // td.ub_inner
            and td.h == int(np.prod(p.merged_shape[1:]))
            and td.h * p.dtype.itemsize <= UB_SIZE
        )
        return Verdict(
            ok, evidence={"ub_outer": td.ub_outer, "ub_inner": td.ub_inner, "n": n}
        )

    gates.require_coverage(("SPLIT", "UB_OUTER"))
    ok = gates.run(exit_on_finish=False)
    assert ok, "gate_lib 反例驱动校验未通过"


if __name__ == "__main__":
    check()
