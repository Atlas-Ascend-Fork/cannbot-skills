# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

import json
import subprocess
import sys
from pathlib import Path

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "check_launch_path.py"
SINGLE_PATH = "multi-kernel baseline -> fused epilogue -> single launch"


@pytest.mark.parametrize(
    ("single", "nested", "flag", "override", "drop_limit", "config", "passed"),
    [
        (False, True, None, {}, False, {}, True),
        (False, False, "false", {}, False, {}, True),
        (True, True, None, {}, False, {}, True),
        (True, False, "true", {}, False, {}, True),
        (False, True, "true", {}, False, {}, False),
        (True, True, "false", {}, False, {}, False),
        (False, True, None, {}, True, {}, False),
        (False, True, None, {"max_kernel_launches": 1}, False, {}, False),
        (False, True, None, {"delivery_path": ""}, False, {}, False),
        (True, True, None, {"max_kernel_launches": True}, False, {}, False),
        (False, True, None, {}, False, {"single_launch_required": True}, False),
    ],
)
def test_precheck(tmp_path, single, nested, flag, override, drop_limit, config, passed):
    op = tmp_path / "ops" / "sample"
    op.mkdir(parents=True)
    contract = dict(single_launch_required=single, max_kernel_launches=1 if single else None,
                    delivery_path=SINGLE_PATH if single else "multi_kernel_best",
                    golden_source="auto", golden_device="npu")
    contract.update(override)
    if drop_limit:
        del contract["max_kernel_launches"]
    (op / "precheck.json").write_text(json.dumps({"delivery_contract": contract} if nested else contract))
    (tmp_path / "triton_op_generator.config.json").write_text(json.dumps(config))
    args = [sys.executable, str(SCRIPT), "--op-dir", str(op), "--phase", "precheck"]
    if flag is not None:
        args.extend(["--single-launch-required", flag])
    result = subprocess.run(args, capture_output=True, text=True)
    assert result.returncode == (0 if passed else 1)
    record_path = op / "output/launch_path.json"
    if not record_path.is_file():
        # 方案 C：非法契约在写记录之前就由 resolve_delivery_contract 拒绝，
        # 此时没有任何 launch_path.json；仍应是一个非零退出 + 明确报错。
        assert not passed
        assert "invalid delivery" in result.stdout + result.stderr
        return
    record = json.loads(record_path.read_text())
    assert record["verdict"] == ("pass_precheck" if passed else "delivery_path_violation")
    if passed:
        assert record["single_launch_required"] is single


@pytest.mark.parametrize("phase", ["iteration", "fusion", "final"])
@pytest.mark.parametrize("single,flag,rc", [
    (True, "false", 1), (False, "true", 1), (False, None, 0), (False, "false", 0),
])
def test_post_precheck_mode(tmp_path, phase, single, flag, rc):
    op = tmp_path / "ops" / "sample"
    op.mkdir(parents=True)
    contract = dict(single_launch_required=single, max_kernel_launches=1 if single else None,
                    delivery_path=SINGLE_PATH if single else "multi_kernel_best",
                    golden_source="auto", golden_device="npu")
    (op / "precheck.json").write_text(json.dumps({"delivery_contract": contract}))
    args = [sys.executable, str(SCRIPT), "--op-dir", str(op), "--phase", phase]
    if flag is not None:
        args.extend(["--single-launch-required", flag])
    result = subprocess.run(args, capture_output=True, text=True)
    assert result.returncode == rc, result.stdout + result.stderr
    record_path = op / "output/launch_path.json"
    if not record_path.is_file():
        assert rc
        return
    record = json.loads(record_path.read_text())
    assert record["verdict"] == ("delivery_path_violation" if rc else "not_required")
    if rc:
        assert "single_launch_required" in record["reason"]
