# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

"""``check_launch_path.py`` 的 per-task delivery 契约解析与校验。"""

import json
import subprocess
import sys
from pathlib import Path

import pytest

import check_launch_path

SCRIPT = Path(check_launch_path.__file__).resolve()


def _write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def _precheck(single=True, max_launch=1, path=check_launch_path.DELIVERY_PATH,
              golden_source="user"):
    return {
        "delivery_contract": {
            "single_launch_required": single,
            "max_kernel_launches": max_launch,
            "delivery_path": path,
            "golden_device": "npu",
            "golden_source": golden_source,
        }
    }


def _nested_dist(mode="fused", single=True, max_launch=1):
    return {
        "world_size": 2,
        "delivery": {
            "single_launch_required": single,
            "max_kernel_launches": max_launch,
            "mode": mode,
        },
    }


def _flat_dist(max_launch):
    return {
        "world_size": 2,
        "max_kernel_launches": max_launch,
    }


def test_dist_fused_single_launch_wins(tmp_path):
    _write_json(tmp_path / "0_Op_dist.json", _nested_dist())
    resolved = check_launch_path.resolve_delivery_contract(tmp_path)
    assert resolved["source"] == "task"
    assert resolved["single_launch_required"] is True
    assert resolved["max_kernel_launches"] == 1
    assert resolved["delivery_path"] == check_launch_path.DELIVERY_PATH_FUSED
    assert resolved["mode"] == "fused"


def test_dist_host_orchestrated_maps_to_its_own_path(tmp_path):
    _write_json(
        tmp_path / "0_Op_dist.json",
        _nested_dist(mode="host_orchestrated", single=False, max_launch=None),
    )
    resolved = check_launch_path.resolve_delivery_contract(tmp_path)
    assert resolved["single_launch_required"] is False
    assert resolved["delivery_path"] == check_launch_path.DELIVERY_PATH_HOST_ORCHESTRATED


def test_dist_legacy_flat_multi_launch_maps_to_multi_kernel(tmp_path):
    _write_json(tmp_path / "0_Op_dist.json", _flat_dist(2))
    resolved = check_launch_path.resolve_delivery_contract(tmp_path)
    assert resolved["source"] == "task"
    assert resolved["single_launch_required"] is False
    assert resolved["delivery_path"] == check_launch_path.DELIVERY_PATH
    assert resolved["mode"] == "multi_kernel"


def test_dist_overrides_project_config(tmp_path):
    _write_json(
        tmp_path / "triton_op_generator.config.json",
        {"single_launch_required": True, "max_kernel_launches": 1,
         "delivery_path": check_launch_path.DELIVERY_PATH},
    )
    op_dir = tmp_path / "proj" / "work"
    _write_json(op_dir / "0_Op_dist.json", _flat_dist(2))
    resolved = check_launch_path.resolve_delivery_contract(op_dir)
    assert resolved["source"] == "task"
    assert resolved["single_launch_required"] is False
    assert resolved["max_kernel_launches"] == 2
    assert resolved["delivery_path"] == check_launch_path.DELIVERY_PATH


def test_explicit_cli_overrides_config_and_precheck(tmp_path):
    _write_json(
        tmp_path / "triton_op_generator.config.json",
        {"single_launch_required": True, "max_kernel_launches": 1},
    )
    op_dir = tmp_path / "work"
    _write_json(op_dir / "precheck.json", _precheck(single=False, max_launch=None))
    resolved = check_launch_path.resolve_delivery_contract(op_dir, "false")
    assert resolved["source"] == "cli"
    assert resolved["single_launch_required"] is False


def test_config_is_used_when_cli_is_omitted(tmp_path):
    _write_json(
        tmp_path / "triton_op_generator.config.json",
        {"single_launch_required": False, "max_kernel_launches": None},
    )
    resolved = check_launch_path.resolve_delivery_contract(tmp_path / "proj" / "work")
    assert resolved["source"] == "config"
    assert resolved["single_launch_required"] is False


def test_precheck_is_used_without_config(tmp_path):
    op_dir = tmp_path / "work"
    _write_json(op_dir / "precheck.json", _precheck(single=False, max_launch=None))
    resolved = check_launch_path.resolve_delivery_contract(op_dir)
    assert resolved["source"] == "precheck"
    assert resolved["single_launch_required"] is False


def test_default_is_single_launch_when_nothing_declared(tmp_path):
    resolved = check_launch_path.resolve_delivery_contract(tmp_path)
    assert resolved["source"] == "default"
    assert resolved["single_launch_required"] is True
    assert resolved["max_kernel_launches"] == 1
    assert resolved["delivery_path"] == check_launch_path.DELIVERY_PATH


@pytest.mark.parametrize("value", [0, -1, "1", 1.5])
def test_invalid_max_kernel_launches_in_config_is_rejected(tmp_path, value):
    _write_json(
        tmp_path / "triton_op_generator.config.json",
        {"single_launch_required": True, "max_kernel_launches": value},
    )
    with pytest.raises(ValueError, match="max_kernel_launches"):
        check_launch_path.resolve_delivery_contract(tmp_path / "proj" / "work")


def test_invalid_delivery_path_is_rejected(tmp_path):
    """_dist.json 声明了合法 mode -> 必得合法 delivery_path；非法取值要被拒。

    方案 C：来自 config / precheck 的 delivery_path 交给 validate_contract 判定
    （由 test_validate_contract_rejects_precheck_disagreeing_with_dist 覆盖），
    这里专测「任务自身声明」这条路径。
    """
    op_dir = tmp_path / "work"
    _write_json(op_dir / "0_Op_dist.json", {"world_size": 2, "delivery": {"mode": "single-shot"}})
    # 非法 mode 在 dist_contract 层就被拒绝，错误类型是 DistContractError。
    with pytest.raises(Exception, match="mode"):
        check_launch_path.resolve_delivery_contract(op_dir)


def test_multiple_dist_files_are_rejected(tmp_path):
    _write_json(tmp_path / "a_dist.json", _nested_dist())
    _write_json(tmp_path / "b_dist.json", _nested_dist())
    with pytest.raises(Exception, match="多个"):
        check_launch_path.resolve_delivery_contract(tmp_path)


def test_validate_contract_accepts_matching_dist(tmp_path):
    _write_json(tmp_path / "0_Op_dist.json", _nested_dist())
    _write_json(
        tmp_path / "precheck.json",
        _precheck(path=check_launch_path.DELIVERY_PATH_FUSED),
    )
    # 方案 C：_dist.json 声明的 delivery_path 作为「期望值」传给 validate_contract。
    check_launch_path.validate_contract(
        tmp_path, True, check_launch_path.DELIVERY_PATH_FUSED
    )


def test_validate_contract_rejects_precheck_disagreeing_with_dist(tmp_path):
    _write_json(tmp_path / "0_Op_dist.json", _nested_dist())
    _write_json(tmp_path / "precheck.json", _precheck())  # delivery_path 仍为三段式
    with pytest.raises(ValueError, match="delivery_path"):
        check_launch_path.validate_contract(
            tmp_path, True, check_launch_path.DELIVERY_PATH_FUSED
        )


def test_validate_contract_allows_config_to_be_overridden_by_dist(tmp_path):
    _write_json(
        tmp_path / "triton_op_generator.config.json",
        {"single_launch_required": True, "max_kernel_launches": 1,
         "delivery_path": check_launch_path.DELIVERY_PATH},
    )
    op_dir = tmp_path / "work"
    _write_json(op_dir / "0_Op_dist.json", _flat_dist(1))
    _write_json(
        op_dir / "precheck.json",
        _precheck(single=True, max_launch=1),
    )
    # _dist.json 只声明 max_kernel_launches（未声明 delivery），因此这里不传
    # delivery_path；precheck 自身的 single=True/max=1 即为权威。
    check_launch_path.validate_contract(op_dir, True)


def test_cli_without_dist_keeps_not_required_behavior(tmp_path):
    op_dir = tmp_path / "work"
    _write_json(op_dir / "precheck.json", _precheck(single=False, max_launch=None))
    proc = _run_cli(op_dir, "--single-launch-required", "false")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    record = json.loads((op_dir / "output" / "launch_path.json").read_text())
    assert record["verdict"] == "not_required"
    assert record["delivery_source"] == "cli"


def test_cli_reads_dist_and_records_evidence(tmp_path):
    op_dir = tmp_path / "work"
    _write_json(op_dir / "0_Op_dist.json", _nested_dist())
    _write_json(
        op_dir / "precheck.json",
        _precheck(path=check_launch_path.DELIVERY_PATH_FUSED),
    )
    proc = _run_cli(op_dir, "--phase", "precheck")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    record = json.loads((op_dir / "output" / "launch_path.json").read_text())
    assert record["verdict"] == "pass_precheck"
    assert record["single_launch_required"] is True
    assert record["delivery_source"] == "task"
    assert record["delivery_mode"] == "fused"
    assert record["delivery_contract"]["delivery_path"] == (
        check_launch_path.DELIVERY_PATH_FUSED
    )


def test_cli_rejects_precheck_conflict_with_dist(tmp_path):
    op_dir = tmp_path / "work"
    _write_json(op_dir / "0_Op_dist.json", _nested_dist())
    _write_json(op_dir / "precheck.json", _precheck())
    proc = _run_cli(op_dir, "--phase", "precheck")
    assert proc.returncode == 1
    record = json.loads((op_dir / "output" / "launch_path.json").read_text())
    assert record["verdict"] == "delivery_path_violation"
    assert "delivery_path" in record["reason"]


def test_cli_rejects_invalid_dist_file(tmp_path):
    op_dir = tmp_path / "work"
    _write_json(op_dir / "0_Op_dist.json", {"backend": "hccl"})  # 缺 world_size
    _write_json(op_dir / "precheck.json", _precheck())
    proc = _run_cli(op_dir, "--phase", "precheck")
    assert proc.returncode == 1
    # 损坏的 _dist.json 在写记录之前就被拒绝，因此没有 launch_path.json；
    # 报错里必须点明 world_size。
    assert "world_size" in proc.stdout + proc.stderr


def _run_cli(op_dir, *extra):
    return subprocess.run(
        [sys.executable, str(SCRIPT), "--op-dir", str(op_dir), *extra],
        capture_output=True, text=True, check=False,
    )


def test_locked_fused_task_keeps_its_delivery_path(tmp_path):
    """_dist.json 声明 delivery.mode=fused 时 lock 前后 precheck 都必须通过。"""
    op_dir = tmp_path / "work"
    op_dir.mkdir()
    (op_dir / "0_Op.py").write_text("# task", encoding="utf-8")
    _write_json(op_dir / "0_Op_dist.json", _nested_dist())
    _write_json(
        op_dir / "precheck.json",
        _precheck(path=check_launch_path.DELIVERY_PATH_FUSED, golden_source="auto"),
    )
    proc = _run_cli(op_dir, "--phase", "lock", "--golden-device", "npu")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    digest = proc.stdout.strip().splitlines()[-1]
    freeze = subprocess.run(
        [sys.executable, str(SCRIPT.parent / "freeze_baseline.py"),
         "--work_dir", str(op_dir), "--op_name", "0_Op", "--mode", "auto",
         "--launch-contract-sha256", digest],
        capture_output=True, text=True, check=False,
    )
    assert freeze.returncode == 0, freeze.stdout + freeze.stderr
    proc = _run_cli(op_dir, "--phase", "precheck", "--launch-contract-sha256", digest)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    record = json.loads((op_dir / "output" / "launch_path.json").read_text())
    assert record["verdict"] == "pass_precheck"
    assert record["delivery_contract"]["delivery_path"] == (
        check_launch_path.DELIVERY_PATH_FUSED
    )
    # 不主动 lock 的同一配置，连续两次 precheck 也应一致通过
    op_dir2 = tmp_path / "work2"
    op_dir2.mkdir()
    (op_dir2 / "0_Op.py").write_text("# task", encoding="utf-8")
    _write_json(op_dir2 / "0_Op_dist.json", _nested_dist())
    _write_json(op_dir2 / "precheck.json",
                _precheck(path=check_launch_path.DELIVERY_PATH_FUSED, golden_source="auto"))
    for _ in range(2):
        proc = _run_cli(op_dir2, "--phase", "precheck")
        assert proc.returncode == 0, proc.stdout + proc.stderr


def test_precheck_repeat_is_stable_without_lock(tmp_path):
    op_dir = tmp_path / "work"
    _write_json(op_dir / "0_Op_dist.json", _nested_dist())
    _write_json(
        op_dir / "precheck.json",
        _precheck(path=check_launch_path.DELIVERY_PATH_FUSED),
    )
    first = _run_cli(op_dir, "--phase", "precheck")
    second = _run_cli(op_dir, "--phase", "precheck")
    assert first.returncode == 0, first.stdout + first.stderr
    assert second.returncode == 0, second.stdout + second.stderr
    record = json.loads((op_dir / "output" / "launch_path.json").read_text())
    assert record["verdict"] == "pass_precheck"
