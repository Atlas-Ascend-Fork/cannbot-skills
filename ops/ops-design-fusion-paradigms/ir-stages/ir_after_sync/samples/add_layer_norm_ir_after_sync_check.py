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

"""add_layer_norm_ir_after_sync 算子特定校验（gate_lib 反例驱动）"""

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_COMMON = os.path.join(_HERE, "..", "..", "..", "common")
sys.path.insert(0, _COMMON)
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
from gate_lib import GateSet, Parts, Verdict

import numpy as np
import add_layer_norm_ir_after_sync as ir

globals().update({k: v for k, v in vars(ir).items() if not k.startswith("__")})


def make_inputs(shape=(4, 8), dtype=np.float32):
    rng = np.random.default_rng(0)
    x = rng.standard_normal(shape).astype(dtype)
    residual = rng.standard_normal(shape).astype(dtype)
    gamma = rng.standard_normal(shape[-1]).astype(dtype)
    beta = rng.standard_normal(shape[-1]).astype(dtype)
    return x, residual, gamma, beta


def _process_no_residual(gm_x, gm_residual, gm_gamma, gm_beta, td):
    ub_x, ub_res, ub_h, ub_centered, ub_sq, ub_gamma, ub_beta, ub_y = init_buffer(td)
    gm_y = np.empty(gm_x.shape, dtype=gm_x.dtype)
    ub_gamma[: td.h] = gm_gamma[: td.h]
    ub_beta[: td.h] = gm_beta[: td.h]
    alloc_mutex_id("ub_work")
    for block_idx in range(td.block_dim):
        length = td.base + 1 if block_idx < td.rem else td.base
        offset = block_idx * td.base + min(block_idx, td.rem)
        for local_i in range(length):
            row = offset + local_i
            mutex_lock("MTE2", MUTEX_IDS["ub_work"])
            ub_x[0, : td.h] = gm_x[row, : td.h]
            ub_res[0, : td.h] = gm_residual[row, : td.h]
            mutex_unlock("MTE2", MUTEX_IDS["ub_work"])
            mutex_lock("V", MUTEX_IDS["ub_work"])
            ub_h[: td.h] = ub_x[0, : td.h]
            mean = ub_h[: td.h].sum() / td.h
            ub_centered[: td.h] = ub_h[: td.h] - mean
            ub_sq[: td.h] = ub_centered[: td.h] * ub_centered[: td.h]
            var = ub_sq[: td.h].sum() / td.h
            rstd = 1.0 / np.sqrt(var + EPS)
            vf_norm_scale_bias(ub_y, ub_centered, ub_gamma, ub_beta, td.h, rstd)
            mutex_unlock("V", MUTEX_IDS["ub_work"])
            mutex_lock("MTE3", MUTEX_IDS["ub_work"])
            gm_y[row, : td.h] = ub_y[: td.h]
            mutex_unlock("MTE3", MUTEX_IDS["ub_work"])
    release_mutex_id(MUTEX_IDS["ub_work"])
    return gm_y


def check():
    x, residual, gamma, beta = make_inputs()
    pattern, merged_shape, stride, dtype = preprocess(x, residual, gamma, beta)
    td = compute_tiling(pattern, merged_shape, stride, dtype)
    parts = Parts(
        x=x, residual=residual, gamma=gamma, beta=beta, td=td, process=simulate_kernel
    )
    gates = GateSet("add_layer_norm sync", parts)

    @gates.gate(
        "GOLDEN",
        inputs=("x", "residual", "gamma", "beta", "td", "process"),
        covers=("GOLDEN",),
        must_catch=[
            (
                "丢掉残差连接",
                lambda p: p.mutate("process", lambda _: _process_no_residual),
            )
        ],
    )
    def golden(p):
        gm_y = p.process(p.x, p.residual, p.gamma, p.beta, p.td)
        g = add_layer_norm_dag(p.x, p.residual, p.gamma, p.beta)
        return Verdict(
            bool(np.allclose(gm_y, g, rtol=1e-2, atol=1e-4)),
            evidence={"max_abs_err": float(np.abs(gm_y - g).max())},
        )

    gates.require_coverage(("GOLDEN",))
    ok = gates.run(exit_on_finish=False)
    assert ok, "gate_lib 反例驱动校验未通过"


if __name__ == "__main__":
    check()
