# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

"""``validate_task.py`` 对可选 ``{op}_dist.json`` 的校验接线。"""

import json
import os
import subprocess
import sys

import validate_task

_TASK_SOURCE = """
import torch
import torch.nn as nn

class Model(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return x

def get_init_inputs():
    return []

def get_inputs():
    return [torch.ones(4)]
"""

_VALID_DIST = {
    "world_size": 2,
    "backend": "hccl",
    "dtype": "bfloat16",
    "num_experts": 16,
    "top_k": 8,
    "max_kernel_launches": 1,
}


def _make_task(tmp_path, dist=None):
    task = tmp_path / "0_Op.py"
    task.write_text(_TASK_SOURCE, encoding="utf-8")
    if dist is not None:
        (tmp_path / "0_Op_dist.json").write_text(
            json.dumps(dist), encoding="utf-8"
        )
    return task


def test_no_dist_file_keeps_previous_behavior(tmp_path):
    task = _make_task(tmp_path)
    result = validate_task.check_dist_contract(str(task))
    assert result["present"] is False
    assert result["passed"] is True


def test_valid_dist_file_reports_contract_summary(tmp_path):
    task = _make_task(tmp_path, _VALID_DIST)
    result = validate_task.check_dist_contract(str(task))
    assert result["present"] is True
    assert result["passed"] is True
    assert result["summary"]["world_size"] == 2
    assert result["summary"]["delivery"]["mode"] == "fused"
    assert result["summary"]["test"]["perf"]["target_speedup"] == 1.0


def test_invalid_dist_file_reports_all_errors(tmp_path):
    bad = dict(_VALID_DIST, world_size=0, backend="nccl")
    task = _make_task(tmp_path, bad)
    result = validate_task.check_dist_contract(str(task))
    assert result["present"] is True
    assert result["passed"] is False
    text = "\n".join(result["errors"])
    assert "world_size" in text
    assert "backend" in text


def test_malformed_dist_json_is_a_failure(tmp_path):
    task = _make_task(tmp_path)
    (tmp_path / "0_Op_dist.json").write_text("{", encoding="utf-8")
    result = validate_task.check_dist_contract(str(task))
    assert result["passed"] is False
    assert "JSON" in result["errors"][0]


def test_cli_static_accepts_valid_dist(tmp_path):
    task = _make_task(tmp_path, _VALID_DIST)
    proc = subprocess.run(
        [sys.executable, "-I", os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__)),
        ), "validate_task.py"), str(task), "--static-only", "--json"],
        capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["valid"] is True
    assert payload["dist_check"]["summary"]["world_size"] == 2


def test_cli_rejects_invalid_dist_before_runtime(tmp_path):
    bad = dict(_VALID_DIST, top_k=17)
    task = _make_task(tmp_path, bad)
    proc = subprocess.run(
        [sys.executable, "-I", os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__)),
        ), "validate_task.py"), str(task), "--json"],
        capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 1
    payload = json.loads(proc.stdout)
    assert payload["valid"] is False
    assert "top_k" in json.dumps(payload["dist_check"])


def test_cli_without_dist_unchanged(tmp_path):
    task = _make_task(tmp_path)
    proc = subprocess.run(
        [sys.executable, "-I", os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__)),
        ), "validate_task.py"), str(task), "--static-only", "--json"],
        capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["dist_check"]["present"] is False
