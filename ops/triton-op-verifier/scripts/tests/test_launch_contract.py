# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

"""Exercise real launch gate / freeze commands and the shared preflight gate."""
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from _baseline_integrity import BaselineGateError, _check_baseline_integrity, check_reference_copy, input_digest
from _launch_contract import DIGEST, LOCK
from check_launch_path import DELIVERY_PATH

CONFIG = "triton_op_generator.config.json"
SCRIPTS = Path(__file__).resolve().parents[1]


def write(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")


def configure(op, single):
    config = dict(single_launch_required=single, max_kernel_launches=1 if single else None)
    write(op.parent.parent / CONFIG, config)
    write(op / "precheck.json", dict(delivery_contract=dict(
        config, golden_device="npu", golden_source="auto",
        delivery_path=DELIVERY_PATH if single else "multi_kernel_best")))


def gate(op, phase, *extra, rc=0):
    run = subprocess.run([sys.executable, SCRIPTS / "check_launch_path.py", "--op-dir", op,
                          "--phase", phase, *extra], text=True, capture_output=True)
    assert run.returncode == rc, run.stdout + run.stderr
    return run.stdout.strip()


def init(tmp_path, single=True, name="op_tiny", device="npu"):
    op = tmp_path / "triton_ascend_output" / name
    op.mkdir(parents=True)
    configure(op, single)
    pre = json.loads((op / "precheck.json").read_text())
    pre["delivery_contract"]["golden_device"] = device
    write(op / "precheck.json", pre)
    (op / "tiny.py").write_text("# task")
    digest = gate(op, "lock", "--single-launch-required", str(single).lower(), "--golden-device", device)
    assert hashlib.sha256((op / LOCK).read_bytes()).hexdigest() == digest
    args = ["--launch-contract-sha256", digest]
    subprocess.run([sys.executable, SCRIPTS / "freeze_baseline.py", "--work_dir", op,
                    "--op_name", "tiny", "--mode", "auto", *args], check=True)
    assert json.loads((op / "output/.baseline_anchor.json").read_text())[DIGEST] == digest
    assert "pass_precheck" in gate(op, "precheck", *args)
    _check_baseline_integrity(op, "tiny")
    return op, args


@pytest.mark.parametrize("change", ["both", "deleted_config", "missing_keys", "deleted_pin",
                                    "bad_pin", "rewritten_pin", "missing_precheck"])
def test_drift_blocks_all_consumers(tmp_path, change):
    op, args = init(tmp_path)
    cfg = tmp_path / CONFIG
    if change in ("both", "deleted_config", "missing_keys", "rewritten_pin"):
        configure(op, False)
    if change == "deleted_config":
        cfg.unlink()
    elif change == "missing_keys":
        write(cfg, {})
    elif change == "deleted_pin":
        (op / LOCK).unlink()
    elif change == "bad_pin":
        write(op / LOCK, [])
    elif change == "rewritten_pin":
        write(op / LOCK, dict(task=op.name, managed=True, legacy=False,
                              single_launch_required=False, max_kernel_launches=None))
    elif change == "missing_precheck":
        (op / "precheck.json").unlink()
    with pytest.raises(BaselineGateError) as exc:
        _check_baseline_integrity(op / "output/iter_0/verify", "tiny")
    assert exc.value.exit_code == 4
    for phase in ("final", "precheck", "iteration", "fusion"):
        assert "delivery_path_violation" in gate(op, phase, *args, rc=1)


def test_host_digest_required_but_project_defaults_can_change(tmp_path):
    op, args = init(tmp_path)
    for phase in ("precheck", "final"):
        assert "launch-contract-sha256" in gate(op, phase, rc=1)
        assert "original launch contract" in gate(op, phase, args[0], "0" * 64, rc=1)
    (tmp_path / CONFIG).unlink()
    assert "pass_precheck" in gate(op, "precheck", *args)


def test_relaxation_needs_separate_task_and_new_receipt(tmp_path):
    old, first = init(tmp_path)
    receipt = (old / LOCK).read_bytes()
    configure(old, False)
    gate(old, "lock", "--single-launch-required", "false", rc=1)
    assert (old / LOCK).read_bytes() == receipt
    gate(old, "final", *first, rc=1)
    new, second = init(tmp_path, False, "op_revised")
    assert "not_required" in gate(new, "final", *second)
    gate(new, "final", *first, rc=1)
    assert "delivery_path_violation" in gate(old, "final", *first, rc=1)


def test_lock_precedes_freeze_and_cannot_be_replaced(tmp_path):
    op = tmp_path / "ops" / "tiny"
    op.mkdir(parents=True)
    configure(op, True)
    # 方案 C：lock 的首个请求可由 precheck / config / _dist.json 提供，因此
    # 不带显式 flag 也能 lock；本用例的核心仍是「lock 只能发生一次」与
    # 「lock 必须先于 freeze」。
    gate(op, "lock", "--single-launch-required", "true")
    assert (op / LOCK).exists()
    # 已存在冻结记录后，用不同选项再次 lock 必须被拒绝。
    configure(op, False)
    gate(op, "lock", "--single-launch-required", "false", rc=1)
    (op / "tiny.py").write_text("# task")
    p = subprocess.run([sys.executable, SCRIPTS / "freeze_baseline.py", "--work_dir", op,
                        "--op_name", "tiny", "--mode", "auto", "--launch-contract-sha256", "0" * 64])
    assert p.returncode == 3
    assert not (op / "output/.baseline_anchor.json").exists()


def test_legacy_first_precheck_pins_mode(tmp_path):
    op = tmp_path / "ops" / "tiny"
    op.mkdir(parents=True)
    configure(op, True)
    assert "pass_precheck" in gate(op, "precheck")
    configure(op, False)
    for phase in ("final", "precheck"):
        assert "frozen task" in gate(op, phase, rc=1)

    (op / LOCK).unlink()
    for _ in range(2):
        gate(op, "precheck", rc=1)


def test_two_tasks_share_project_but_keep_their_modes(tmp_path):
    normal, first = init(tmp_path, False)
    single, second = init(tmp_path, True, "other")
    _check_baseline_integrity(normal, "tiny")
    assert "not_required" in gate(normal, "final", *first)
    configure(normal, False)
    _check_baseline_integrity(single, "tiny")
    assert "pass_precheck" in gate(single, "precheck", *second)


def test_extractor_uses_owner_environment(tmp_path, monkeypatch):
    op = tmp_path / "ops" / "sample"
    op.mkdir(parents=True)
    configure(op, False)
    pre = json.loads((op / "precheck.json").read_text())
    pre["delivery_contract"]["golden_source"] = "user"
    write(op / "precheck.json", pre)
    sha = gate(op, "lock", "--single-launch-required", "false")
    monkeypatch.setenv("CANNBOT_LAUNCH_SHA256", sha)
    src = tmp_path / "tiny.py"
    src.write_bytes(b"# task")
    (op / src.name).write_bytes(src.read_bytes())
    subprocess.run([sys.executable, SCRIPTS / "freeze_baseline.py", "--work_dir", op,
                    "--op_name", "tiny", "--mode", "user", "--source_path", src], check=True)
    assert "pass_precheck" in gate(op, "precheck")
    assert "not_required" in gate(op, "final")
    gate(op, "final", "--launch-contract-sha256", "0" * 64, rc=1)
    (op / "output/launch_path.json").unlink()
    assert "missing Phase 2" in gate(op, "final", rc=1)


def test_lock_ignores_another_tasks_project_defaults(tmp_path):
    op = tmp_path / "ops" / "tiny"
    op.mkdir(parents=True)
    configure(op, False)
    before = (tmp_path / CONFIG).read_bytes()
    gate(op, "lock", "--single-launch-required", "true", "--golden-device", "cpu")
    assert (tmp_path / CONFIG).read_bytes() == before
    assert json.loads((op / LOCK).read_text())["golden_device"] == "cpu"


@pytest.mark.parametrize("device,changed", [("cpu", "npu"), ("npu", "cpu")])
def test_reference_device_cannot_drift(tmp_path, device, changed):
    op, args = init(tmp_path, False, device=device)
    task = _check_baseline_integrity(op, "tiny")
    assert task == {DIGEST: args[-1], "golden_device": device,
                    "input_sha256": hashlib.sha256((op / "tiny.py").read_bytes()).hexdigest()}
    pre = json.loads((op / "precheck.json").read_text())
    pre["delivery_contract"]["golden_device"] = changed
    write(op / "precheck.json", pre)
    with pytest.raises(BaselineGateError, match="golden_device"):
        _check_baseline_integrity(op, "tiny")
    for phase in ("precheck", "final"):
        assert "golden_device" in gate(op, phase, *args, rc=1)


def test_user_case_json_is_bound_to_original_and_working_copy(tmp_path):
    source = tmp_path / "user.py"
    op = tmp_path / "op"
    op.mkdir()
    source.write_bytes(b"# task")
    (op / "tiny.py").write_bytes(source.read_bytes())
    cases, copy = source.with_suffix(".json"), op / "tiny.json"
    cases.write_bytes(b"16\n32\n4096\n")
    cmd = [sys.executable, SCRIPTS / "freeze_baseline.py", "--work_dir", op, "--op_name", "tiny",
           "--mode", "user", "--source_path", source]
    assert subprocess.run(cmd).returncode == 5
    copy.write_bytes(b"16\n32\n64\n")
    assert subprocess.run(cmd).returncode == 5
    copy.write_bytes(cases.read_bytes())
    subprocess.run(cmd, check=True)
    frozen = _check_baseline_integrity(op, "tiny")["input_sha256"]
    for path in (cases, copy):
        raw = path.read_bytes()
        path.write_bytes(b"16\n32\n64\n")
        with pytest.raises(BaselineGateError, match="case file"):
            _check_baseline_integrity(op, "tiny")
        path.write_bytes(raw)
        assert _check_baseline_integrity(op, "tiny")["input_sha256"] == frozen


def test_execution_copies_checked_before_device_setup(tmp_path):
    folder = tmp_path / "output/iter_0/verify"
    folder.mkdir(parents=True)
    (tmp_path / "tiny.py").write_bytes(b"# task")
    (tmp_path / "tiny.json").write_bytes(b"16\n32\n4096\n")
    subprocess.run([sys.executable, SCRIPTS / "freeze_baseline.py", "--work_dir", tmp_path,
                    "--op_name", "tiny", "--mode", "auto"], check=True)
    ref, cases = folder / "tiny_torch.py", folder / "tiny.json"
    ref.write_bytes(b"# task")
    alias = ref.with_suffix(".json")
    for file, wrong in [(cases, b"16\n32\n64\n"), (alias, b"16\n32\n64\n"), (ref, b"# shortened")]:
        file.write_bytes(wrong)
        for script in ("verify.py", "benchmark.py"):
            cmd = [sys.executable, SCRIPTS / script, "--op_name", "tiny", "--verify_dir", folder]
            result = subprocess.run(cmd, capture_output=True)
            assert result.returncode == 4 and b"[reference_copy]" in result.stderr
            assert not (folder / "npu_preflight.json").exists()
        cases.write_bytes((tmp_path / "tiny.json").read_bytes())
        alias.write_bytes(cases.read_bytes())


def test_batch_json_alias_must_match_frozen_cases(tmp_path):
    ref = tmp_path / "tiny_torch.py"
    ref.write_bytes(b"# reference")
    cases = tmp_path / "tiny.json"
    cases.write_bytes(b"16\n32\n4096\n")
    source = hashlib.sha256(ref.read_bytes()).hexdigest()
    frozen = input_digest(source, cases)
    check_reference_copy(tmp_path, "tiny", frozen)
    alias = ref.with_suffix(".json")
    alias.write_bytes(cases.read_bytes())
    check_reference_copy(tmp_path, "tiny", frozen)
    alias.write_bytes(b"16\n32\n64\n")
    with pytest.raises(BaselineGateError, match="tiny_torch[.]json"):
        check_reference_copy(tmp_path, "tiny", frozen)
    cases.unlink()
    with pytest.raises(BaselineGateError, match="tiny_torch[.]json"):
        check_reference_copy(tmp_path, "tiny", source)


def test_device_override_is_distinct_from_tampering(tmp_path):
    op, _ = init(tmp_path, False, device="cpu")
    cmd = [sys.executable, SCRIPTS / "verify.py", "--op_name", "tiny", "--verify_dir", op]
    env = dict(os.environ, CANNBOT_VERIFY_GOLDEN_DEVICE="npu", PYTHONIOENCODING="utf-8")
    for extra in ([], ["--subprocess"]):
        result = subprocess.run(cmd + extra, env=env, capture_output=True)
        assert result.returncode == 4
        assert b"[golden_device_conflict]" in result.stderr
        assert b"CANNBOT_VERIFY_GOLDEN_DEVICE=npu" in result.stderr
        assert b"golden_device=cpu" in result.stderr
    (op / "tiny.py").write_text("# changed")
    result = subprocess.run(cmd, env=env, capture_output=True)
    assert result.returncode == 4 and result.stderr
    assert b"[golden_device_conflict]" not in result.stderr


def test_benchmark_rejects_wrong_task_and_stale_sources_before_device_setup(tmp_path, monkeypatch):
    import benchmark

    op, pin = init(tmp_path, False)
    folder = op / "output/iter_0/verify"
    folder.mkdir(parents=True)
    (folder / "tiny_torch.py").write_bytes((op / "tiny.py").read_bytes())
    entry = folder / "tiny_triton_ascend_impl.py"
    helper = folder / "helper.py"
    entry.write_bytes(b"import helper")
    helper.write_bytes(b"value = 1")
    sources = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in (entry, helper)}
    report = dict(total_cases=3, passed_cases=3, failures=[], implementation_sha256=sources[entry.name],
                  local_source_sha256=sources, launch_contract_sha256=pin[-1],
                  input_sha256=hashlib.sha256((op / "tiny.py").read_bytes()).hexdigest())
    write(folder / "verify_result.json", report)
    cmd = ["--op_name", "tiny", "--verify_dir", str(folder)]
    args = benchmark._build_argparser().parse_args(cmd)
    assert benchmark._check_gates(args, str(folder))[-1] == pin[-1]
    write(folder / "verify_result.json", dict(report, input_sha256="0" * 64))
    with pytest.raises(benchmark.VerifyGateError, match="frozen inputs"):
        benchmark._check_gates(args, str(folder))
    monkeypatch.setattr(benchmark, "_setup_frequency_monitor", lambda *_: pytest.fail("frequency"))
    monkeypatch.setattr(benchmark, "_run_preflight_gate", lambda *_: pytest.fail("preflight"))
    monkeypatch.setattr(sys, "argv", ["benchmark.py", *cmd])
    for stale in [None, helper, entry]:
        if stale:
            stale.write_bytes(b"value = 2")
        report[DIGEST] = pin[-1] if stale else "0" * 64
        write(folder / "verify_result.json", report)
        with pytest.raises(SystemExit) as error:
            benchmark.main()
        assert error.value.code == 2
        with pytest.raises(benchmark.VerifyGateError, match="verify_required"):
            benchmark._check_gates(args, str(folder))
        helper.write_bytes(b"value = 1")
