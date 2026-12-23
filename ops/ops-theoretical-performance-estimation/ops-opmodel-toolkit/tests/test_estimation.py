# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""完整调用随附脚本，检查理论下界、条件和详细排程不会混用。"""

import json
from pathlib import Path
import subprocess
import sys

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "assets/examples/lower-bound"


def estimate(kind, case, *args):
    cmd = [sys.executable, "-IB", ROOT / "scripts" / kind / "estimate.py", *args, "-"]
    result = subprocess.run(
        cmd, input=yaml.safe_dump(case), capture_output=True, text=True, timeout=90
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def test_bound_does_not_assume_event_order():
    case = yaml.safe_load((EXAMPLES / "copy.yaml").read_text())
    base = estimate("lower_bound", case)
    specific = estimate("candidate_timing", case)
    assert base["scope"] == "formula" and base["required_inputs"] == ["X"]
    assert base["lower_bound_cycles"] == specific["formula_lower_bound_cycles"] == 3
    assert specific["scope"] == "chosen_event_graph"
    assert specific["lower_bound_cycles"] == 149
    assert specific["finite"]["trapezoid"]["reference_cycles"] == 157
    del case["finite"]
    assert estimate("lower_bound", case) == base
    case["formula"] = "Y = X - X"
    assert estimate("lower_bound", case)["required_inputs"] == []


def test_conditional_schedule():
    case = yaml.safe_load((EXAMPLES / "row-reduce.yaml").read_text())
    result = estimate("candidate_timing", case, "--detailed")
    assert result["finite"]["status"] == "conditional_schedule"
    assert result["finite"]["commit_cycles"] == pytest.approx(255.0358125)
    assert result["finite"]["commit_cycles"] > result["lower_bound_cycles"]


def test_matmul_cube_is_explicit():
    case = yaml.safe_load((EXAMPLES / "matmul.yaml").read_text())
    result = estimate("candidate_timing", case, "--assume-cube")
    assert result["standard_cube"]["assumed"]
    assert result["lower_bound_cycles"] >= result["boundary_lower_bound_cycles"] > 0


def test_unknown_formula_preserves_output_but_not_unproven_reads():
    case = yaml.safe_load((EXAMPLES / "copy.yaml").read_text())
    del case["formula"]
    result = estimate("lower_bound", case)
    assert "Y" in result["unresolved_outputs"]
    assert result["required_inputs"] == [] and result["lower_bound_cycles"] > 0
    case["required_reads"] = ["X"]
    assert estimate("lower_bound", case)["required_inputs"] == ["X"]
