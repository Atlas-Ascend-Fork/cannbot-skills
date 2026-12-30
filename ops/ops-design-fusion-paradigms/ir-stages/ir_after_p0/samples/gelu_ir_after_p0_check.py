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

"""gelu_ir_after_p0 算子特定校验（gate_lib 反例驱动）"""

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
import gelu_ir_after_p0 as ir

globals().update({k: v for k, v in vars(ir).items() if not k.startswith("__")})

# Agent编制的原生输入；来源变更后须重新核对语义并编制，不自动刷新版本。
_COUNT_FILE = Path(__file__).with_name("gelu_ir_after_p0_count.json")
_COUNT_RESULT_FILE = Path(__file__).with_name("gelu_ir_after_p0_count_result.json")
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "common"))
from fusion_plugin import skill_root
from sample_checksums import load_sample_checksums

_CHECKSUMS = load_sample_checksums(__file__)
_COUNT_IR_SHA256 = _CHECKSUMS[Path(__file__).resolve().with_name("gelu_ir_after_p0.py")]
_COUNT_INPUT_SHA256 = _CHECKSUMS[_COUNT_FILE.resolve()]

_tools_dir = os.environ.get("BUFFER_ANALYSIS_DIR")
_TOOLS = Path(_tools_dir) if _tools_dir else skill_root() / "references/buffer-analysis"
sys.path.insert(0, str(_TOOLS))
import physical_p


def make_inputs(shape=(4, 8), dtype=np.float32):
    rng = np.random.default_rng(0)
    x = rng.standard_normal(shape).astype(dtype)
    return (x,)


def _process_no_half(gm_x, td):
    (
        ub_x,
        ub_x3,
        ub_coeff,
        ub_inner,
        ub_tanh_arg,
        ub_tanh,
        ub_one_plus,
        ub_half_x,
        ub_y,
    ) = init_buffer(td)
    gm_y = np.empty(gm_x.shape, dtype=gm_x.dtype)
    for block_idx in range(td.block_dim):
        length = td.base + 1 if block_idx < td.rem else td.base
        offset = block_idx * td.base + min(block_idx, td.rem)
        for local_i in range(length):
            row = offset + local_i
            ub_x[0, : td.h] = gm_x[row, : td.h]
            ub_x3[: td.h] = ub_x[0, : td.h] * ub_x[0, : td.h]
            ub_x3[: td.h] = ub_x3[: td.h] * ub_x[0, : td.h]
            ub_coeff[: td.h] = COEFF * ub_x3[: td.h]
            ub_inner[: td.h] = ub_x[0, : td.h] + ub_coeff[: td.h]
            ub_tanh_arg[: td.h] = SQRT_2_OVER_PI * ub_inner[: td.h]
            ub_tanh[: td.h] = np.tanh(ub_tanh_arg[: td.h])
            ub_one_plus[: td.h] = 1.0 + ub_tanh[: td.h]
            ub_half_x[: td.h] = ub_x[0, : td.h]
            ub_y[: td.h] = ub_half_x[: td.h] * ub_one_plus[: td.h]
            gm_y[row, : td.h] = ub_y[: td.h]
    return gm_y


def check():
    (x,) = make_inputs()
    pattern, merged_shape, stride, dtype = preprocess(x)
    td = compute_tiling(pattern, merged_shape, stride, dtype)
    parts = Parts(
        x=x,
        td=td,
        process=simulate_kernel,
        count_ir=Source.from_path(ir.__file__),
        count_input=Source.from_path(_COUNT_FILE),
        count_result=Source.from_path(_COUNT_RESULT_FILE),
    )
    gates = GateSet(
        "gelu p0", parts, artifact_parts=("count_ir", "count_input", "count_result")
    )

    @gates.gate(
        "GOLDEN",
        inputs=("x", "td", "process"),
        covers=("GOLDEN",),
        must_catch=[
            ("去掉 0.5 系数", lambda p: p.mutate("process", lambda _: _process_no_half))
        ],
    )
    def golden(p):
        gm_y = p.process(p.x, p.td)
        g = gelu_dag(p.x)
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

    gates.require_coverage(("GOLDEN", "UB_COUNT"))
    ok = gates.run(exit_on_finish=False)
    assert ok, "gate_lib 反例驱动校验未通过"
    print("P0 =", gates.get("native_count", gates.parts)["P"])


if __name__ == "__main__":
    check()
