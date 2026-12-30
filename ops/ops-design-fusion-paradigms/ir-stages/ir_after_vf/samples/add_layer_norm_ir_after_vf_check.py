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

"""add_layer_norm_ir_after_vf 算子特定校验（gate_lib 反例驱动）"""

import os
import sys
import hashlib
import json
from pathlib import Path

_HERE = os.path.dirname(os.path.abspath(__file__))
_COMMON = os.environ.get("GATE_LIB_DIR") or os.path.join(
    _HERE, "..", "..", "..", "common"
)
sys.path.insert(0, _COMMON)
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
from gate_lib import GateSet, Parts, Source, Verdict

import numpy as np
import add_layer_norm_ir_after_vf as ir

globals().update({k: v for k, v in vars(ir).items() if not k.startswith("__")})

# Agent编制的原生输入；来源变更后须重新核对语义并编制，不自动刷新版本。
_COUNT_FILE = Path(__file__).with_name("add_layer_norm_ir_after_vf_count.json")
_COUNT_RESULT_FILE = Path(__file__).with_name(
    "add_layer_norm_ir_after_vf_count_result.json"
)
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "common"))
from fusion_plugin import skill_root
from sample_checksums import load_sample_checksums

_CHECKSUMS = load_sample_checksums(__file__)
_COUNT_IR_SHA256 = _CHECKSUMS[
    Path(__file__).resolve().with_name("add_layer_norm_ir_after_vf.py")
]
_COUNT_INPUT_SHA256 = _CHECKSUMS[_COUNT_FILE.resolve()]

_tools_dir = os.environ.get("BUFFER_ANALYSIS_DIR")
_TOOLS = Path(_tools_dir) if _tools_dir else skill_root() / "references/buffer-analysis"
sys.path.insert(0, str(_TOOLS))
import physical_p


# 本样例任务明确给定tol=0；生产任务须读取自己的已确认来源。
_SAMPLE_TOLERANCE = 0
_P0_FILE = (
    Path(__file__).resolve().parents[2]
    / "ir_after_p0/samples/add_layer_norm_ir_after_p0.py"
)
_P0_INPUT_FILE = _P0_FILE.with_name("add_layer_norm_ir_after_p0_count.json")
_P0_RESULT_FILE = _P0_FILE.with_name("add_layer_norm_ir_after_p0_count_result.json")
_P0_IR_SHA256 = _CHECKSUMS[_P0_FILE]
_P0_INPUT_SHA256 = _CHECKSUMS[_P0_INPUT_FILE]
_P0_RESULT_SHA256 = _CHECKSUMS[_P0_RESULT_FILE]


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
    for block_idx in range(td.block_dim):
        length = td.base + 1 if block_idx < td.rem else td.base
        offset = block_idx * td.base + min(block_idx, td.rem)
        for local_i in range(length):
            row = offset + local_i
            ub_x[0, : td.h] = gm_x[row, : td.h]
            ub_res[0, : td.h] = gm_residual[row, : td.h]
            ub_h[: td.h] = ub_x[0, : td.h]
            mean = ub_h[: td.h].sum() / td.h
            ub_centered[: td.h] = ub_h[: td.h] - mean
            ub_sq[: td.h] = ub_centered[: td.h] * ub_centered[: td.h]
            var = ub_sq[: td.h].sum() / td.h
            rstd = 1.0 / np.sqrt(var + EPS)
            vf_norm_scale_bias(ub_y, ub_centered, ub_gamma, ub_beta, td.h, rstd)
            gm_y[row, : td.h] = ub_y[: td.h]
    return gm_y


def check():
    x, residual, gamma, beta = make_inputs()
    pattern, merged_shape, stride, dtype = preprocess(x, residual, gamma, beta)
    td = compute_tiling(pattern, merged_shape, stride, dtype)
    parts = Parts(
        x=x,
        residual=residual,
        gamma=gamma,
        beta=beta,
        td=td,
        process=simulate_kernel,
        count_ir=Source.from_path(ir.__file__),
        count_input=Source.from_path(_COUNT_FILE),
        count_result=Source.from_path(_COUNT_RESULT_FILE),
        p0_ir=Source.from_path(_P0_FILE),
        p0_input=Source.from_path(_P0_INPUT_FILE),
        p0_result=Source.from_path(_P0_RESULT_FILE),
    )
    gates = GateSet(
        "add_layer_norm vf",
        parts,
        artifact_parts=(
            "count_ir",
            "count_input",
            "count_result",
            "p0_ir",
            "p0_input",
            "p0_result",
        ),
    )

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

    @gates.derive
    def native_count(p):
        peak, point, trace, warnings, variants = physical_p.analyze(
            json.loads(p.count_input.text)
        )
        return {
            "P": peak,
            "peak_step": point,
            "trace": trace,
            "warnings": warnings,
            "variants": variants,
        }

    @gates.gate(
        "UB_COUNT",
        inputs=("count_ir", "count_input", "count_result"),
        kind="liveness",
        covers=("UB_COUNT",),
        must_catch=[
            (
                "遗漏声明DB成员",
                lambda p: p.mutate(
                    "count_input",
                    lambda s: s.with_text(
                        json.dumps(
                            {
                                **json.loads(s.text),
                                "pinned": json.loads(s.text)["pinned"][:-1],
                            },
                            ensure_ascii=False,
                        )
                    ),
                ),
            ),
            (
                "篡改机器峰值",
                lambda p: p.mutate(
                    "count_result",
                    lambda s: s.with_text(
                        json.dumps(
                            {**json.loads(s.text), "P": json.loads(s.text)["P"] + 1},
                            ensure_ascii=False,
                        )
                    ),
                ),
            ),
            (
                "旧IR版本",
                lambda p: p.mutate(
                    "count_ir", lambda s: s.with_text(s.text + "\n# stale source\n")
                ),
            ),
        ],
        must_not_catch=[
            (
                "结果JSON排版",
                lambda p: p.mutate(
                    "count_result",
                    lambda s: s.with_text(
                        json.dumps(json.loads(s.text), ensure_ascii=False)
                    ),
                ),
            )
        ],
    )
    def ub_count(p):
        ir_hash = hashlib.sha256(p.count_ir.text.encode()).hexdigest()
        input_hash = hashlib.sha256(p.count_input.text.encode()).hexdigest()
        if ir_hash != _COUNT_IR_SHA256 or input_hash != _COUNT_INPUT_SHA256:
            return Verdict(
                False, {"reason": "计数输入与已核IR版本不一致，须重新审核动作及范围"}
            )
        result = gates.get("native_count", p)
        saved = json.loads(p.count_result.text)
        matches = all(
            saved[key] == result[key] for key in ("P", "peak_step", "trace", "warnings")
        )
        return Verdict(
            matches and not result["warnings"] and result["P"] > 0, evidence=result
        )

    @gates.gate(
        "P1_BUDGET",
        inputs=("count_input", "p0_ir", "p0_input", "p0_result"),
        kind="liveness",
        covers=("P1_BUDGET",),
        must_catch=[
            (
                "超过冻结P0预算",
                lambda p: p.mutate(
                    "count_input",
                    lambda s: s.with_text(
                        json.dumps(
                            {
                                **json.loads(s.text),
                                "steps": json.loads(s.text)["steps"]
                                + [
                                    {
                                        "id": "PRESSURE",
                                        "op": "extra live UB outputs",
                                        "reads": [],
                                        "writes": [
                                            f"ub_pressure_{i}" for i in range(32)
                                        ],
                                    }
                                ],
                            },
                            ensure_ascii=False,
                        )
                    ),
                ),
            )
        ],
    )
    def budget(p):
        frozen = (
            (p.p0_ir, _P0_IR_SHA256),
            (p.p0_input, _P0_INPUT_SHA256),
            (p.p0_result, _P0_RESULT_SHA256),
        )
        if any(
            hashlib.sha256(s.text.encode()).hexdigest() != digest
            for s, digest in frozen
        ):
            return Verdict(False, {"reason": "冻结P0版本被替换"})
        baseline = json.loads(p.p0_result.text)
        current = gates.get("native_count", p)
        ok = (
            not baseline["warnings"]
            and current["P"] <= baseline["P"] + _SAMPLE_TOLERANCE
        )
        return Verdict(
            ok, {"P0": baseline["P"], "P1": current["P"], "tol": _SAMPLE_TOLERANCE}
        )

    gates.require_coverage(("GOLDEN", "UB_COUNT", "P1_BUDGET"))
    ok = gates.run(exit_on_finish=False)
    assert ok, "gate_lib 反例驱动校验未通过"
    print("P1 =", gates.get("native_count", gates.parts)["P"])


if __name__ == "__main__":
    check()
