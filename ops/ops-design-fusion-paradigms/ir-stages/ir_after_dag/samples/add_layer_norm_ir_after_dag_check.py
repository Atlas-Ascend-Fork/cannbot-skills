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

"""add_layer_norm_ir_after_dag 算子特定校验（gate_lib 反例驱动）"""

import os
from pathlib import Path
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_COMMON = os.path.join(_HERE, "..", "..", "..", "common")
sys.path.insert(0, _COMMON)
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
from gate_lib import GateSet, Parts, Verdict

import numpy as np
import add_layer_norm_ir_after_dag as ir

globals().update({k: v for k, v in vars(ir).items() if not k.startswith("__")})


# ---- 输入构造 ----
def make_inputs(shape=(4, 8), dtype=np.float32):
    rng = np.random.default_rng(0)
    x = rng.standard_normal(shape).astype(dtype)
    residual = rng.standard_normal(shape).astype(dtype)
    gamma = rng.standard_normal(shape[-1]).astype(dtype)
    beta = rng.standard_normal(shape[-1]).astype(dtype)
    return x, residual, gamma, beta


def _golden(x, residual, gamma, beta):
    h = x + residual
    mu = h.mean(axis=-1, keepdims=True)
    var = ((h - mu) ** 2).mean(axis=-1, keepdims=True)
    return (h - mu) / np.sqrt(var + EPS) * gamma + beta


def _dag_no_residual(x, residual, gamma, beta):
    h = x
    mean = h.mean(axis=-1)
    centered = h - mean[..., None]
    sq = centered * centered
    var = sq.mean(axis=-1)
    var_eps = var + EPS
    sqrt_var = np.sqrt(var_eps)
    rstd = 1.0 / sqrt_var
    normed = centered * rstd[..., None]
    scaled = normed * gamma
    y = scaled + beta
    return y


def _dag_centered_add(x, residual, gamma, beta):
    h = x + residual
    mean = h.mean(axis=-1)
    centered = h + mean[..., None]
    sq = centered * centered
    var = sq.mean(axis=-1)
    var_eps = var + EPS
    sqrt_var = np.sqrt(var_eps)
    rstd = 1.0 / sqrt_var
    normed = centered * rstd[..., None]
    scaled = normed * gamma
    y = scaled + beta
    return y


# ---- 校验（gate_lib 反例驱动）----
def check():
    x, residual, gamma, beta = make_inputs()
    parts = Parts(
        x=x, residual=residual, gamma=gamma, beta=beta, dag=add_layer_norm_dag
    )
    gates = GateSet("add_layer_norm ir_after_dag", parts)

    @gates.gate(
        "GOLDEN",
        inputs=("dag",),
        covers=("GOLDEN",),
        must_catch=[
            ("丢掉残差连接", lambda p: p.mutate("dag", lambda _: _dag_no_residual))
        ],
    )
    def golden(p):
        errs = []
        # 多 dtype / shape 覆盖
        for dtype in (np.float16, np.float32, np.float64):
            for shape in [(2, 3, 4), (1, 5), (3, 1)]:
                x, r, g, b = make_inputs(shape, dtype)
                y = p.dag(x, r, g, b)
                gold = _golden(x, r, g, b)
                if not (
                    y.shape == x.shape and np.allclose(y, gold, rtol=1e-2, atol=1e-4)
                ):
                    errs.append((shape, dtype))
        # 病态输入：全零（eps 防除零）
        x0 = np.zeros((4, 8), dtype=np.float32)
        r0 = np.zeros((4, 8), dtype=np.float32)
        g0 = np.ones(8, dtype=np.float32)
        b0 = np.zeros(8, dtype=np.float32)
        y0 = p.dag(x0, r0, g0, b0)
        if not np.all(np.isfinite(y0)):
            errs.append(("病态全零",))
        return Verdict(bool(not errs), evidence={"errs": errs})

    @gates.gate(
        "INVARIANT",
        inputs=("x", "residual", "gamma", "beta", "dag"),
        covers=("INVARIANT",),
        must_catch=[
            (
                "centered 误加 mean",
                lambda p: p.mutate("dag", lambda _: _dag_centered_add),
            )
        ],
    )
    def invariant(p):
        y = p.dag(p.x, p.residual, p.gamma, p.beta)
        normed = (y - p.beta) / p.gamma
        ok = bool(
            np.abs(normed.mean(axis=-1)).max() < 1e-4
            and np.abs(normed.var(axis=-1) - 1).max() < 1e-2
        )
        return Verdict(
            ok, evidence={"mean_max": float(np.abs(normed.mean(axis=-1)).max())}
        )

    gates.require_coverage(
        ("GOLDEN", "INVARIANT"),
        authority=Path(__file__).resolve().parents[1] / "CHECK.md",
    )
    ok = gates.run(exit_on_finish=False)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(check())
