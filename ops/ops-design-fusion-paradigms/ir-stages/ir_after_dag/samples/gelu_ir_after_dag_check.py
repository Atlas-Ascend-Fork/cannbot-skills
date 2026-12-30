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

"""gelu_ir_after_dag 算子特定校验（gate_lib 反例驱动）"""

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_COMMON = os.path.join(_HERE, "..", "..", "..", "common")
sys.path.insert(0, _COMMON)
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
from gate_lib import GateSet, Parts, Verdict

import numpy as np
import gelu_ir_after_dag as ir

globals().update({k: v for k, v in vars(ir).items() if not k.startswith("__")})


# ---- 输入构造 ----
def make_inputs(shape=(4, 8), dtype=np.float32):
    rng = np.random.default_rng(0)
    x = rng.standard_normal(shape).astype(dtype)
    return (x,)


def _golden(x):
    return 0.5 * x * (1.0 + np.tanh(SQRT_2_OVER_PI * (x + COEFF * x * x * x)))


def _dag_no_half(x):
    x2 = x * x
    x3 = x2 * x
    coeff_term = COEFF * x3
    inner = x + coeff_term
    tanh_val = np.tanh(SQRT_2_OVER_PI * inner)
    one_plus = 1.0 + tanh_val
    y = x * one_plus
    return y


def _dag_neg(x):
    x2 = x * x
    x3 = x2 * x
    coeff_term = COEFF * x3
    inner = x + coeff_term
    tanh_val = np.tanh(SQRT_2_OVER_PI * inner)
    one_plus = 1.0 + tanh_val
    y = -0.5 * x * one_plus
    return y


# ---- 校验（gate_lib 反例驱动）----
def check():
    (x,) = make_inputs()
    parts = Parts(x=x, dag=gelu_dag)
    gates = GateSet("gelu ir_after_dag", parts)

    @gates.gate(
        "GOLDEN",
        inputs=("dag",),
        covers=("GOLDEN",),
        must_catch=[
            ("去掉 0.5 系数", lambda p: p.mutate("dag", lambda _: _dag_no_half))
        ],
    )
    def golden(p):
        errs = []
        for dtype in (np.float16, np.float32, np.float64):
            for shape in [(2, 3, 4), (1, 1), (5,)]:
                (x,) = make_inputs(shape, dtype)
                y = p.dag(x)
                g = _golden(x)
                if not (y.shape == x.shape and np.allclose(y, g, rtol=1e-2, atol=1e-4)):
                    errs.append((shape, dtype))
        x0 = np.full((4, 8), 100.0, dtype=np.float32)
        y0 = p.dag(x0)
        if not np.all(np.isfinite(y0)):
            errs.append(("病态极大值",))
        return Verdict(bool(not errs), evidence={"errs": errs})

    @gates.gate(
        "INVARIANT",
        inputs=("x", "dag"),
        covers=("INVARIANT",),
        must_catch=[
            ("保号破坏（取负）", lambda p: p.mutate("dag", lambda _: _dag_neg))
        ],
    )
    def invariant(p):
        y = p.dag(p.x)
        return Verdict(
            bool(np.all(np.sign(y) == np.sign(p.x))),
            evidence={"sign_mismatch": int(np.sum(np.sign(y) != np.sign(p.x)))},
        )

    gates.require_coverage(("GOLDEN", "INVARIANT"))
    ok = gates.run(exit_on_finish=False)
    assert ok, "gate_lib 反例驱动校验未通过"


if __name__ == "__main__":
    check()
