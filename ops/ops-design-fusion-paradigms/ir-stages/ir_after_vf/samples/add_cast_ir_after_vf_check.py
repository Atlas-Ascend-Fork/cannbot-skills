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

"""add_cast_ir_after_vf 算子特定校验（gate_lib 反例驱动）

覆盖「VF 链头从输入 dtype 载体升位」正例：fp16 必须与 DAG 逐位一致；
反例「链头漏掉升位 Cast（在输入 dtype 域直接算）」对 fp16 不成立——
注意 fp16 单次加法的正确舍入与 fp32 加法再舍入等价，故反例取「漏 Muls」。
"""

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_COMMON = os.path.join(_HERE, "..", "..", "..", "common")
sys.path.insert(0, _COMMON)
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
from gate_lib import GateSet, Parts, Verdict

import numpy as np
import add_cast_ir_after_vf as ir

globals().update({k: v for k, v in vars(ir).items() if not k.startswith("__")})


def make_inputs(n=4096, dtype=np.float16):
    rng = np.random.default_rng(0)
    x1 = rng.standard_normal(n).astype(dtype)
    x2 = rng.standard_normal(n).astype(dtype)
    return x1, x2


def _vf_no_muls(ub_dst, ub_x1, ub_x2, n_len, in_dtype):
    r1 = ub_x1[0, :n_len].astype(np.float32)
    r2 = ub_x2[0, :n_len].astype(np.float32)
    ub_dst[:n_len] = (r1 + r2).astype(in_dtype)
    return ub_dst


def _process_no_muls(gm_x1, gm_x2, td, in_dtype):
    ub_x1, ub_x2, ub_y = init_buffer(td, in_dtype)
    n = td.block_dim * td.base + td.rem
    gm_y = np.empty((n,), dtype=in_dtype)
    for block_idx in range(td.block_dim):
        length = td.base + 1 if block_idx < td.rem else td.base
        offset = block_idx * td.base + min(block_idx, td.rem)
        for i in range(td.ub_outer):
            off = offset + i * td.ub_inner
            n_len = min(td.ub_inner, offset + length - off)
            if n_len <= 0:
                continue
            end = off + n_len
            ub_x1[0, :n_len] = gm_x1[off:end]
            ub_x2[0, :n_len] = gm_x2[off:end]
            ub_y = _vf_no_muls(ub_y, ub_x1, ub_x2, n_len, in_dtype)
            gm_y[off:end] = ub_y[:n_len]
    return gm_y


def check():
    cases = [(np.float16, "fp16"), (np.float32, "fp32")]
    parts = Parts(cases=cases, process=simulate_kernel)
    gates = GateSet("add_cast vf", parts)

    @gates.gate(
        "GOLDEN",
        inputs=("cases", "process"),
        covers=("GOLDEN",),
        must_catch=[
            (
                "VF 链漏掉 Muls（×2.0）",
                lambda p: p.mutate("process", lambda _: _process_no_muls),
            )
        ],
    )
    def golden(p):
        detail = {}
        ok = True
        for dt, name in p.cases:
            x1, x2 = make_inputs(dtype=dt)
            pattern, in_dtype = preprocess(x1, x2)
            td = compute_tiling(pattern, in_dtype)
            got = p.process(x1, x2, td, in_dtype)
            ref = add_cast_dag(x1, x2)
            same = bool(np.array_equal(got, ref))
            detail[name] = {"exact": same, "dtype": str(got.dtype)}
            ok = ok and same
        return Verdict(ok, evidence=detail)

    gates.require_coverage(("GOLDEN",))
    ok = gates.run(exit_on_finish=False)
    assert ok, "gate_lib 反例驱动校验未通过"
    print(f"P1 = {5}")


if __name__ == "__main__":
    check()
