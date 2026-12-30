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

"""reduce_mean_ir_after_tiling 算子特定校验（gate_lib 反例驱动）"""

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_COMMON = os.path.join(_HERE, "..", "..", "..", "common")
sys.path.insert(0, _COMMON)
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
from gate_lib import GateSet, Parts, Verdict

import numpy as np
import reduce_mean_ir_after_tiling as ir

globals().update({k: v for k, v in vars(ir).items() if not k.startswith("__")})


def make_inputs(shape=(10, 10240), dtype=np.float32):
    rng = np.random.default_rng(0)
    x = rng.standard_normal(shape).astype(dtype)
    return (x,)


def _compute_tiling_bad_base(pattern, merged_shape, stride, dtype):
    a_axis = pattern.index("A")
    r_axis = pattern.index("R")
    a_len = merged_shape[a_axis]
    r_len = merged_shape[r_axis]
    ub_cap = (UB_SIZE - CACHE_BUF_SIZE) // dtype.itemsize
    block_split_a = min(VECTOR_CORE_NUM, a_len)
    block_split_r = VECTOR_CORE_NUM // block_split_a
    block_dim = block_split_a * block_split_r
    base_a = a_len // block_split_a + 1
    rem_a = a_len % block_split_a
    base_r = r_len // block_split_r
    rem_r = r_len % block_split_r
    ub_inner_r = min(r_len, ub_cap)
    ub_outer_r = (r_len + ub_inner_r - 1) // ub_inner_r
    ub_inner_a = max(1, min(a_len, ub_cap // ub_inner_r))
    ub_outer_a = (a_len + ub_inner_a - 1) // ub_inner_a
    return TilingData(
        block_dim,
        block_split_a,
        block_split_r,
        base_a,
        rem_a,
        base_r,
        rem_r,
        a_axis,
        ub_inner_a,
        ub_outer_a,
        r_axis,
        ub_inner_r,
        ub_outer_r,
    )


def _compute_tiling_bad_outer(pattern, merged_shape, stride, dtype):
    a_axis = pattern.index("A")
    r_axis = pattern.index("R")
    a_len = merged_shape[a_axis]
    r_len = merged_shape[r_axis]
    ub_cap = (UB_SIZE - CACHE_BUF_SIZE) // dtype.itemsize
    block_split_a = min(VECTOR_CORE_NUM, a_len)
    block_split_r = VECTOR_CORE_NUM // block_split_a
    block_dim = block_split_a * block_split_r
    base_a = a_len // block_split_a
    rem_a = a_len % block_split_a
    base_r = r_len // block_split_r
    rem_r = r_len % block_split_r
    ub_inner_r = min(r_len, ub_cap)
    ub_outer_r = (r_len + ub_inner_r - 1) // ub_inner_r
    ub_inner_a = max(1, min(a_len, ub_cap // ub_inner_r))
    ub_outer_a = (base_a + int(rem_a > 0) + ub_inner_a - 1) // ub_inner_a - 1
    return TilingData(
        block_dim,
        block_split_a,
        block_split_r,
        base_a,
        rem_a,
        base_r,
        rem_r,
        a_axis,
        ub_inner_a,
        ub_outer_a,
        r_axis,
        ub_inner_r,
        ub_outer_r,
    )


def check():
    (x,) = make_inputs()
    pattern, merged_shape, stride, dtype = preprocess(x)
    parts = Parts(
        pattern=pattern,
        merged_shape=merged_shape,
        stride=stride,
        dtype=dtype,
        compute_tiling=compute_tiling,
    )
    gates = GateSet("reduce_mean tiling", parts)

    @gates.gate(
        "SPLIT",
        inputs=("pattern", "merged_shape", "stride", "dtype", "compute_tiling"),
        covers=("SPLIT",),
        must_catch=[
            (
                "base_a 多 1",
                lambda p: p.mutate(
                    "compute_tiling", lambda _: _compute_tiling_bad_base
                ),
            )
        ],
    )
    def split(p):
        td = p.compute_tiling(p.pattern, p.merged_shape, p.stride, p.dtype)
        a_axis = td.ub_split_axis_a
        r_axis = td.ub_split_axis_r
        a_len = p.merged_shape[a_axis]
        r_len = p.merged_shape[r_axis]
        ok = bool(
            td.block_dim == td.block_split_a * td.block_split_r
            and td.rem_a * (td.base_a + 1) + (td.block_split_a - td.rem_a) * td.base_a
            == a_len
            and 0 <= td.rem_a < td.block_split_a
            and td.rem_r * (td.base_r + 1) + (td.block_split_r - td.rem_r) * td.base_r
            == r_len
            and 0 <= td.rem_r < td.block_split_r
        )
        return Verdict(
            ok,
            evidence={
                "block_dim": td.block_dim,
                "base_a": td.base_a,
                "rem_a": td.rem_a,
            },
        )

    @gates.gate(
        "UB_OUTER",
        inputs=("pattern", "merged_shape", "stride", "dtype", "compute_tiling"),
        covers=("UB_OUTER",),
        must_catch=[
            (
                "ub_outer_a 少 1",
                lambda p: p.mutate(
                    "compute_tiling", lambda _: _compute_tiling_bad_outer
                ),
            ),
        ],
    )
    def ub_outer(p):
        td = p.compute_tiling(p.pattern, p.merged_shape, p.stride, p.dtype)
        r_axis = td.ub_split_axis_r
        r_len = p.merged_shape[r_axis]
        ub_cap = (UB_SIZE - CACHE_BUF_SIZE) // p.dtype.itemsize
        ok = bool(
            td.ub_outer_r == (r_len + td.ub_inner_r - 1) // td.ub_inner_r
            and td.ub_outer_a
            == (td.base_a + int(td.rem_a > 0) + td.ub_inner_a - 1) // td.ub_inner_a
            and td.ub_inner_r <= ub_cap
            and td.ub_inner_a * td.ub_inner_r <= ub_cap
        )
        return Verdict(
            ok, evidence={"ub_outer_a": td.ub_outer_a, "ub_outer_r": td.ub_outer_r}
        )

    gates.require_coverage(("SPLIT", "UB_OUTER"))
    ok = gates.run(exit_on_finish=False)
    assert ok, "gate_lib 反例驱动校验未通过"


if __name__ == "__main__":
    check()
