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

"""rms_norm_ir_after_dag 算子特定校验（gate_lib 反例驱动）"""

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_COMMON = os.path.join(_HERE, "..", "..", "..", "common")
sys.path.insert(0, _COMMON)
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
from gate_lib import GateSet, Parts, Verdict

import numpy as np
import rms_norm_ir_after_dag as ir

globals().update({k: v for k, v in vars(ir).items() if not k.startswith("__")})


# ---- 输入构造 ----
def make_inputs(shape=(4, 8), dtype=np.float32):
    rng = np.random.default_rng(0)
    x = rng.standard_normal(shape).astype(dtype)
    gamma = rng.standard_normal(shape[-1]).astype(dtype)
    return x, gamma


def _golden(x, gamma):
    return x / np.sqrt((x**2).mean(axis=-1, keepdims=True) + EPS) * gamma


def _dag_no_gamma(x, gamma):
    sq = x * x
    mean_sq = sq.mean(axis=-1)
    mean_sq_eps = mean_sq + EPS
    sqrt_m = np.sqrt(mean_sq_eps)
    rstd = 1.0 / sqrt_m
    y = x * rstd[..., None]
    return y


def _dag_no_sqrt(x, gamma):
    sq = x * x
    mean_sq = sq.mean(axis=-1)
    mean_sq_eps = mean_sq + EPS
    rstd = 1.0 / mean_sq_eps
    normed = x * rstd[..., None]
    y = normed * gamma
    return y


# ---- 校验（gate_lib 反例驱动）----
def check():
    x, gamma = make_inputs()
    parts = Parts(x=x, gamma=gamma, dag=rms_norm_dag)
    gates = GateSet("rms_norm ir_after_dag", parts)

    @gates.gate(
        "GOLDEN",
        inputs=("dag",),
        covers=("GOLDEN",),
        must_catch=[
            ("去掉 gamma 缩放", lambda p: p.mutate("dag", lambda _: _dag_no_gamma))
        ],
    )
    def golden(p):
        errs = []
        for dtype in (np.float16, np.float32, np.float64):
            for shape in [(2, 3, 4), (1, 5), (3, 1)]:
                x, gamma = make_inputs(shape, dtype)
                y = p.dag(x, gamma)
                g = _golden(x, gamma)
                if not (y.shape == x.shape and np.allclose(y, g, rtol=1e-2, atol=1e-4)):
                    errs.append((shape, dtype))
        x0 = np.zeros((4, 8), dtype=np.float32)
        g0 = np.ones(8, dtype=np.float32)
        y0 = p.dag(x0, g0)
        if not np.all(np.isfinite(y0)):
            errs.append(("病态全零",))
        return Verdict(bool(not errs), evidence={"errs": errs})

    @gates.gate(
        "INVARIANT",
        inputs=("x", "gamma", "dag"),
        covers=("INVARIANT",),
        must_catch=[("去掉 sqrt", lambda p: p.mutate("dag", lambda _: _dag_no_sqrt))],
    )
    def invariant(p):
        y = p.dag(p.x, p.gamma)
        normed = y / p.gamma
        return Verdict(
            bool(np.abs((normed * normed).mean(axis=-1) - 1).max() < 1e-2),
            evidence={
                "sq_mean_max_err": float(
                    np.abs((normed * normed).mean(axis=-1) - 1).max()
                )
            },
        )

    gates.require_coverage(("GOLDEN", "INVARIANT"))
    ok = gates.run(exit_on_finish=False)
    assert ok, "gate_lib 反例驱动校验未通过"


if __name__ == "__main__":
    check()
