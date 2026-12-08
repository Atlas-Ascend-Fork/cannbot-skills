# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

"""Real files prove freshness, rollback, retries and transactional activation."""

import hashlib
import json
import sys
from copy import deepcopy
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from init_operator_project import initialize
from transition_workflow import TransitionError, transition_workflow
from validate_workflow import resume_context
from workflow_fixtures import binding_request, branch_state, formal, plan, project, task
from workflow_gates import check_event, update_task
from workflow_io import (
    artifact_digest,
    commit_files,
    read_json,
    receipt,
    recover_files,
    verify_receipt,
)


def test_resume_reads_only_the_bound_round_and_design(tmp_path):
    data = branch_state("implementation")
    node = data["templates"]["T01"]
    design = "docs/design/T01.md"
    record = "docs/validation/T01.md"
    for name in (design, record):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
    (tmp_path / design).write_text(
        "## S0\nold-stage\n## S1\nready-17\n```py\n# fake\n```\nrelease-29\n## S2\nfuture-stage",
        encoding="utf-8",
    )
    node["evidence"]["design_accepted"] = receipt(tmp_path, design)
    header = "### 04 快速精度验证\n| Stage | 结论 | 证据 |\n|---|---|---|\n"
    row = "| T01/S1 | 待执行：用例 ID=Q84，输入=S=65，边界=跨块 | run-A `设计#S1` |\n"
    (tmp_path / record).write_text(
        "## R1\n"
        + header
        + row.replace("run-A", "old-run")
        + "## R2\n"
        + header
        + "| T01/S0 | 通过 | archived-quick |\n" * 80
        + row,
        encoding="utf-8",
    )
    node["task"] = {
        "kind": "repair",
        "id": "fix",
        "record": record + "#R2",
        "retry": {"problem": "carry", "used": 1, "last_result": "failed"},
    }
    original = deepcopy(data)
    record_hash = hashlib.sha256((tmp_path / record).read_bytes()).hexdigest()
    view = resume_context(data, tmp_path, "T01")
    assert all(
        token in view
        for token in ("run-A", "ready-17", "release-29", "剩余自动修复重试 1 轮")
    )
    assert "用例 ID=Q84，输入=S=65，边界=跨块" in view
    assert all(
        token not in view
        for token in ("old-run", "archived-quick", "old-stage", "future-stage")
    )
    assert data == original
    assert artifact_digest(tmp_path, record) == record_hash
    (tmp_path / design).write_text("## S1\nchanged-design", encoding="utf-8")
    assert "设计绑定已变" in resume_context(data, tmp_path, "T01")
    node["task"]["record"] = record  # Two rounds, no binding to either one.
    assert "run-A" not in resume_context(data, tmp_path, "T01")
    node["task"]["retry"]["used"] = 2
    stopped = resume_context(data, tmp_path, "T01")
    assert "等待决定" in stopped and "failed" in stopped and "run-A" not in stopped
    data["stage"] = "design"
    with pytest.raises(ValueError, match="operator task"):
        resume_context(data, tmp_path, "T01")


def test_design_review_reads_the_whole_document_only_at_its_path(tmp_path):
    from stage_records import current_record

    data = branch_state("design")
    node = data["templates"]["T01"]
    name = current_record(data, "T01")
    path = tmp_path / name
    path.parent.mkdir(parents=True)
    text = "## Long\n" + "whole-review " * 250 + "\n## Fix\nrelease-29\n"
    path.write_text(text, encoding="utf-8")
    for entry_only in (False, True):
        view = resume_context(data, tmp_path, "T01", entry_only=entry_only)
        assert name in view and "whole-review" not in view and "release-29" not in view

    node["task"] = {"kind": "repair", "id": "fix", "record": name + "#Fix"}
    assert "release-29" not in resume_context(data, tmp_path, "T01", entry_only=True)
    view = resume_context(data, tmp_path, "T01")
    assert view.count("release-29") == 1 and "whole-review" not in view
    node["task"]["record"] = name + "#Long"
    assert "whole-review" not in resume_context(data, tmp_path, "T01")
    path.write_text(text + "## Fix\nother-version", encoding="utf-8")
    node["task"]["record"] = name + "#Fix"
    assert "标题不唯一" in resume_context(data, tmp_path, "T01")

    for tag in ("T01", "T02"):
        failure = f"docs/validation/{tag}/V01.md"
        raw = tmp_path / failure
        raw.parent.mkdir(parents=True)
        raw.write_text(
            "## Failure\n" + tag + "-samples\n## History\narchived-run",
            encoding="utf-8",
        )
        node["task"]["record"] = failure + "#Failure"
        view = resume_context(data, tmp_path, "T01")
        assert (tag + "-samples" in view) == (tag == "T01")
        assert "archived-run" not in view


def test_entry_routes_active_templates_and_respects_blocked_work(tmp_path):
    data = branch_state("design", count=3)
    first, second, third = data["templates"].values()
    first["task"] = {
        "kind": "repair",
        "id": "fix",
        "record": "docs/design/T01.md",
        "retry": {"used": 2, "problem": "sync", "last_result": "failed"},
    }
    second["task"] = {"kind": "stopped", "id": "pause", "record": "docs/design/T02.md"}
    third["active"] = False
    state = deepcopy(data)
    view = resume_context(data, tmp_path, "operator", entry_only=True)
    assert all(
        v in view
        for v in ("template_execution", "T01", "等待用户决定", "T02", "stopped")
    )
    assert "T03" not in view
    assert "failed" in resume_context(data, tmp_path, "T01", entry_only=True)
    assert state == data


def test_resume_uses_explicit_design_section(tmp_path):
    data = branch_state("design")
    name = "docs/design/T01.md"
    path = tmp_path / name
    path.parent.mkdir(parents=True)
    path.write_text("## First\nretired-body\n## Second\ncurrent-body", encoding="utf-8")
    task = {"id": "fix", "kind": "repair", "record": name + "#Second"}
    data["templates"]["T01"]["task"] = task
    view = resume_context(data, tmp_path, "T01")
    assert "current-body" in view and "retired-body" not in view
    task["record"] = name.replace("T01", "T02") + "#Second"
    path.with_name("T02.md").write_text("## Second\nother-template", encoding="utf-8")
    assert "other-template" not in resume_context(data, tmp_path, "T01")
    data["templates"]["T01"]["stage"] = "optimization"
    assert "other-template" not in resume_context(data, tmp_path, "T01")


def register(root):
    data = project(root, branch_state("optimization"))
    request = binding_request(root, formal(), name="docs/validation/baseline.md")
    return update_task(
        root, data, "T01", {**request, "baseline": True, "task": None}
    ), request


def decision_record(root):
    p = root / "docs/optimization/T01.md"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(
        "# T01 R01 C01\n## 复验与决策\n保留或拒绝，恢复闭合；证据 validation/T01.md\n",
        encoding="utf-8",
    )
    return p.relative_to(root).as_posix()


def test_initialization_preserves_files_and_requires_target(tmp_path):
    with pytest.raises(ValueError):
        initialize(tmp_path, "example", "pending")
    root = initialize(tmp_path, "example", "ascend950")
    marker = root / "docs/workflow.json"
    before = marker.read_bytes()
    policy = root / "reference/precision-policy.json"
    policy.write_text("user content", encoding="utf-8")
    initialize(tmp_path, "example", "ascend950")
    assert marker.read_bytes() == before and policy.read_text() == "user content"
    with pytest.raises(ValueError):
        initialize(tmp_path, "example", "atlas_a2_a3")
    assert not (tmp_path / "operators/other").exists()


def test_evidence_binds_actual_files_and_append_only_round(tmp_path):
    root = tmp_path
    project(root)
    p = root / "docs/history.md"
    p.write_text("# R1\nold\n", encoding="utf-8")
    proof = receipt(root, "docs/history.md#R1", ["src/kernel.cpp"])
    p.write_text("# R1\nold\n# R2\nnew\n", encoding="utf-8")
    assert not verify_receipt(root, proof)
    (root / "src/kernel.cpp").write_text("changed", encoding="utf-8")
    assert verify_receipt(root, proof)
    with pytest.raises(ValueError):
        receipt(root, "../outside.md")


def test_local_task_update_cannot_invent_optimization_history(tmp_path):
    with pytest.raises(ValueError, match="issuing event"):
        update_task(
            tmp_path,
            project(tmp_path, branch_state("implementation")),
            "T01",
            {"task": task()},
        )


def test_formal_results_keep_design_cases_and_targets(tmp_path):
    from workflow_io import load_tool

    data = project(tmp_path)
    request = binding_request(tmp_path)
    node = data["templates"]["T01"]
    target = tmp_path / "test/targets.json"
    target.write_text('{"T01":{"C01":10,"C02":8}}', encoding="utf-8")
    node["evidence"]["design_accepted"] = receipt(
        tmp_path, "docs/design/T01.md", ["test/cases.json", "test/targets.json"]
    )
    from stage_records import freeze_inputs

    changes = {}
    sidecar, fingerprint = freeze_inputs("T01", request["bindings"], changes)
    commit_files(tmp_path, changes)
    node["evidence"]["design_accepted"]["files"][sidecar] = fingerprint
    validator = load_tool("catlass-op-test", "validate_validation")
    with pytest.raises(ValueError, match="V2 missing frozen cases"):
        validator.case_coverage(tmp_path, data, "T01", request, formal(), ["V2"])
    target.write_text('{"T01":{"C01":10}}', encoding="utf-8")
    with pytest.raises(ValueError, match="retain the frozen design input"):
        validator.case_coverage(tmp_path, data, "T01", request, formal(), ["V2"])


def test_restore_shortcut_requires_exact_actual_baseline(tmp_path):
    data, request = register(tmp_path)
    data["templates"]["T01"].update(stage="implementation", task=task("revert"))
    assert check_event(tmp_path, data, "performance_review", "T01", request)[0]
    (tmp_path / "build/kernel.bin").write_text("new build", encoding="utf-8")
    with pytest.raises(TransitionError):
        check_event(tmp_path, data, "performance_review", "T01", request)


def test_candidate_adoption_requires_full_results_and_no_regression(tmp_path):
    data, request = register(tmp_path)
    data["templates"]["T01"]["task"] = task()
    record = decision_record(tmp_path)
    (tmp_path / "src/kernel.cpp").write_text("candidate source", encoding="utf-8")
    candidate = binding_request(tmp_path, formal(latency=13))
    request = {
        **candidate,
        "record": record,
        "validation_record": candidate["record"],
        "decision": "accepted",
        "task": None,
    }
    with pytest.raises(TransitionError):
        update_task(tmp_path, data, "T01", request)
    binding_request(tmp_path, formal(latency=11))
    result = update_task(tmp_path, data, "T01", request)
    assert result["templates"]["T01"]["task"] is None
    assert (
        result["templates"]["T01"]["evidence"]["baseline"]["record"]
        == candidate["record"]
    )


def test_rejection_without_changes_does_not_require_restore_stage(tmp_path):
    data, _ = register(tmp_path)
    data["templates"]["T01"]["task"] = task()
    request = {
        "record": decision_record(tmp_path),
        "decision": "rejected",
        "task": None,
    }
    result = update_task(tmp_path, data, "T01", request)
    assert result["templates"]["T01"]["stage"] == "optimization"
    (tmp_path / "src/kernel.cpp").write_text("candidate", encoding="utf-8")
    with pytest.raises(TransitionError):
        update_task(tmp_path, data, "T01", request)


def test_retry_limit_and_user_resume(tmp_path):
    data = project(tmp_path, branch_state("implementation"))
    pending = {
        "kind": "repair",
        "id": "compile",
        "record": "failure.md",
        "retry": {"problem": "compile-error", "used": 0, "last_result": "first.log"},
    }
    data["templates"]["T01"]["task"] = pending
    for n in (1, 2):
        pending = deepcopy(pending)
        pending["retry"]["used"] = n
        pending["retry"]["last_result"] = f"retry-{n}.log"
        data = update_task(
            tmp_path, data, "T01", {"task": pending, "retry_action": "retry"}
        )
    with pytest.raises(TransitionError):
        update_task(tmp_path, data, "T01", {"task": pending, "retry_action": "retry"})
    pending = deepcopy(pending)
    pending["retry"]["used"] = 0
    with pytest.raises(TransitionError):
        update_task(
            tmp_path, data, "T01", {"task": pending, "retry_action": "user_resume"}
        )
    data = update_task(
        tmp_path,
        data,
        "T01",
        {"task": pending, "retry_action": "user_resume", "confirmed": True},
    )
    assert data["templates"]["T01"]["task"]["retry"]["used"] == 0


def test_local_task_update_cannot_bypass_candidate_selection(tmp_path):
    data = project(tmp_path, branch_state("optimization"))
    with pytest.raises(TransitionError):
        update_task(tmp_path, data, "T01", {"task": task()})


def test_defective_baseline_can_be_repaired_without_pending_candidate(tmp_path):
    data, _ = register(tmp_path)
    failure = tmp_path / "failure.md"
    failure.write_text(
        "T01 版本 S0，失败原因：baseline 缺陷；证据：failed-run.json", encoding="utf-8"
    )
    pending = {
        "kind": "baseline_repair",
        "id": "repair-1",
        "record": "failure.md",
        "previous": None,
    }
    request = {"task": pending, "record": "failure.md", "invalid_baseline": True}
    assert (
        update_task(tmp_path, data, "T01", request)["templates"]["T01"]["task"]
        == pending
    )
    request.pop("invalid_baseline")
    with pytest.raises(TransitionError):
        update_task(tmp_path, data, "T01", request)


def test_repartition_baseline_registration_preserves_candidate(tmp_path):
    data = project(tmp_path, branch_state("optimization"))
    original = task()
    data["templates"]["T01"]["task"] = original
    request = binding_request(tmp_path, formal() + "\nR01 baseline D0 S0 B0 V1 V2\n")
    request.update(
        baseline=True,
        task=original,
        object={"role": "baseline", "design": "D0", "source": "S0", "build": "B0"},
    )
    updated = update_task(tmp_path, data, "T01", request)
    assert updated["templates"]["T01"]["task"] == original
    assert (
        updated["templates"]["T01"]["evidence"]["baseline"]["record"]
        == request["record"]
    )
    request["object"]["role"] = "candidate"
    with pytest.raises(TransitionError):
        update_task(tmp_path, data, "T01", request)


def test_stopped_task_never_completes_or_restarts_automatically(tmp_path):
    data = project(tmp_path, branch_state("optimization"))
    pending = {"kind": "stopped", "id": "no-candidate", "record": "stop.md"}
    with pytest.raises(TransitionError):
        update_task(tmp_path, data, "T01", {"task": pending})
    data = update_task(tmp_path, data, "T01", {"task": pending, "confirmed": True})
    with pytest.raises(TransitionError):
        update_task(tmp_path, data, "T01", {"task": None})
    assert (
        update_task(tmp_path, data, "T01", {"task": None, "confirmed": True})[
            "templates"
        ]["T01"]["task"]
        is None
    )


def test_plan_draft_activation_is_atomic_and_keeps_old_entry(tmp_path):
    data = project(tmp_path)
    old = (tmp_path / "docs/design.md").read_text(encoding="utf-8")
    data["stage"] = "design"
    data["task"] = {
        "kind": "repartition",
        "id": "split",
        "record": "split.md",
        "affected": {"T01": "design"},
        "resume": {"stage": "template_execution", "issue_type": None},
        "previous": None,
    }
    (tmp_path / "docs/design.pending.md").write_text(
        plan(("T01", "T02", "T03")), encoding="utf-8"
    )
    request = {
        "record": "docs/design.pending.md",
        # Old callers may still send this field when activating a revised plan.
        "confirmed": True,
        "templates": {
            "T01": {"from": ["T01"]},
            "T02": {"from": ["T02"], "unchanged": True},
            "T03": {"from": ["T01"]},
        },
    }
    proof, changes = check_event(
        tmp_path, data, "template_plan_accepted", None, request
    )
    assert (tmp_path / "docs/design.md").read_text(encoding="utf-8") == old
    result = transition_workflow(
        data, "template_plan_accepted", request=request, evidence=proof
    )
    changes["docs/workflow.json"] = json.dumps(result)
    commit_files(tmp_path, changes)
    assert not verify_receipt(tmp_path, result["plan"])
    assert list((tmp_path / "docs/design.history").glob("*.md"))
    assert "T03" in read_json(tmp_path / "docs/workflow.json")["templates"]


def test_transaction_resume_detects_unrelated_later_edits(tmp_path, monkeypatch):
    import workflow_io

    (tmp_path / "docs").mkdir()
    p = tmp_path / "docs/workflow.json"
    p.write_text("old")
    original = workflow_io.atomic_write
    monkeypatch.setattr(
        workflow_io,
        "atomic_write",
        lambda *args: (_ for _ in ()).throw(OSError("interrupted")),
    )
    with pytest.raises(OSError):
        commit_files(tmp_path, {"docs/workflow.json": "new"})
    monkeypatch.setattr(workflow_io, "atomic_write", original)
    p.write_text("user edit")
    with pytest.raises(ValueError):
        recover_files(tmp_path)
    assert p.read_text() == "user edit"
    p.write_text("old")
    recover_files(tmp_path)
    assert p.read_text() == "new"


def test_duplicate_json_keys_rejected(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text('{"stage":"complete","stage":"design"}')
    with pytest.raises(ValueError):
        read_json(path)


@pytest.mark.parametrize("history", [0, 24, 100])
def test_staged_resume_and_supplement_return(tmp_path, history):
    from stage_records import current_record
    from validate_workflow import resume_context

    root = initialize(tmp_path, "example", "atlas_a2_a3")
    data = branch_state("optimization", count=1)
    node = data["templates"]["T01"]
    node["task"] = {**task(), "round": "R07", "record": "docs/optimization/T01/R07.md"}
    source = root / current_record(data, "T01")
    source.parent.mkdir(parents=True)
    source.write_text("# R07 C01\n本轮缺 Q82", encoding="utf-8")
    for n in range(history):
        (source.parent / f"R{n + 10:02}.md").write_text("归档内容", encoding="utf-8")
    context = resume_context(data, root, "T01")
    assert "Q82" in context and "归档内容" not in context
    assert "R07" in context and len(context) < 750
    previous = deepcopy(data)
    node["stage"] = "validation"
    node["task"] = {
        "kind": "supplement",
        "round": "R07",
        "previous": previous["templates"]["T01"]["task"],
    }
    assert current_record(data, "T01") == "docs/validation/T01/current.md"
    node["stage"] = "optimization"
    node["task"] = node["task"]["previous"]
    assert current_record(data, "T01") == "docs/optimization/T01/current.md"
    assert source.read_text(encoding="utf-8").endswith("本轮缺 Q82")


def test_validation_batches_bind_versions_and_reject_conflicts(tmp_path):
    from workflow_io import load_tool

    validator = load_tool("catlass-op-test", "validate_validation")
    data = branch_state("validation", count=1)
    node = data["templates"]["T01"]
    previous = "docs/validation/T01/V01.md"
    current = "docs/validation/T01/current.md"
    project(tmp_path)
    complete = formal(latency=8)
    head, samples = complete.split("## V2 ", 1)
    request = binding_request(tmp_path, head, previous)
    paths = []
    for values in request["bindings"].values():
        paths.extend(values)
    node["evidence"]["performance_review"] = receipt(tmp_path, previous, paths)
    body = head.split("## V1 ", 1)[0] + "## V2 " + samples
    body += "\n## 复用正式批次\n- " + previous + "\n"
    binding_request(tmp_path, body, current)
    merged, refs = validator.effective_record(tmp_path, current, data, "T01", paths)
    assert refs == [previous]
    with pytest.raises(ValueError, match="bound"):
        validator.effective_record(tmp_path, current, data, "T01", paths[:-1])
    assert not validator.validate(
        merged, data, "validation_accepted", template_id="T01"
    )
    wrong_scope = body.replace(previous, "docs/validation/T02/V01.md")
    (tmp_path / current).write_text(wrong_scope, encoding="utf-8")
    with pytest.raises(ValueError, match="scope"):
        validator.effective_record(tmp_path, current, data, "T01", paths)
    (tmp_path / current).write_text(body.replace(previous, current), encoding="utf-8")
    with pytest.raises(ValueError, match="cyclic"):
        validator.effective_record(tmp_path, current, data, "T01", paths)
    (tmp_path / current).write_text(body, encoding="utf-8")
    (tmp_path / previous).write_text(formal(latency=9), encoding="utf-8")
    node["evidence"]["performance_review"] = receipt(tmp_path, previous, paths)
    with pytest.raises(ValueError, match="conflicting"):
        validator.effective_record(tmp_path, current, data, "T01", paths)
    (tmp_path / "build/kernel.bin").write_text("other build", encoding="utf-8")
    with pytest.raises(ValueError, match="bound"):
        validator.effective_record(tmp_path, current, data, "T01", paths)


@pytest.mark.parametrize("staged", [False, True])
def test_full_cli_workflow_with_independent_templates_and_optimization(
    tmp_path, staged
):
    """Use synthetic run records to exercise real gates, transactions and CLI parameters."""
    import subprocess

    from workflow_fixtures import measured_implementation, table
    from workflow_io import SKILLS_ROOT, load_tool

    sys.path.insert(0, str(SKILLS_ROOT / "catlass-op-design/tests"))
    from test_design_validator import valid_design

    root = initialize(tmp_path, "sample", "atlas_a2_a3")
    marker = root / "docs/workflow.json"
    script = SKILLS_ROOT / "catlass-op-interface/scripts/transition_workflow.py"
    if not staged:
        from validate_workflow import new_workflow

        marker.write_text(
            json.dumps(new_workflow("atlas_a2_a3", schema_version=2)), encoding="utf-8"
        )
    project(root, staged=staged)
    api = "docs/api.md"
    entry = "docs/design.md"
    reference = "docs/reference/reference.md" if staged else "docs/reference-run.md"
    (root / api).write_text(
        "## 接口签名\nscore(q,k)\n## 支持范围\nFP16, shape32\n"
        "## 边界行为\nempty supported, nonfinite rejected\n"
        "## 主 case\nB=1,H=8,S=32,D=16，来源：标杆自测形状，已由用户确认\n",
        encoding="utf-8",
    )
    source = root / "reference/reference.py"
    source.write_text("def reference(a, b):\n    return a + b\n", encoding="utf-8")
    (root / "reference/definition.template.json").write_text(
        json.dumps({"name": "sample", "inputs": [], "outputs": []}), encoding="utf-8"
    )
    load_tool("catlass-op-reference", "generate_definition").generate(
        source,
        root / "reference/definition.template.json",
        root / "reference/definition.json",
    )
    import shutil

    shutil.copyfile(
        SKILLS_ROOT / "catlass-op-reference/templates/precision-policy.json",
        root / "reference/precision-policy.json",
    )
    reference_record = "## 02 标杆运行\n" + table(
        ["版本", "用例与运行", "计算语义", "结论", "证据"],
        [
            (
                "reference-v1",
                "python CPU test; all cases",
                "addition; finite",
                "PASS",
                "reference-run.json",
            )
        ],
    )
    (root / reference).write_text(reference_record, encoding="utf-8")
    knowledge = root / "knowledge-fixture"
    rules = (
        knowledge / "knowledge/ops/catlass/guides/design/stage_design_atlas_a2_a3.md"
    )
    rules.parent.mkdir(parents=True)
    rules.write_text(
        "\n".join(f"### R{i:02} rule" for i in range(1, 11)), encoding="utf-8"
    )
    for key in ("T01", "T02"):
        (root / f"docs/design/{key}.md").write_text(
            valid_design().replace("Score T01", "Score " + key), encoding="utf-8"
        )

    def measured_batch(tid, text, name):
        request = binding_request(root, text, name)
        validator = load_tool("catlass-op-test", "validate_validation")
        state = read_json(marker)
        stamp = validator.sampling_check(root, state, tid, name, request, capture=True)
        pos = text.index("\n", text.index("## V1 "))
        (root / name).write_text(
            text[:pos] + "\n" + stamp + text[pos:], encoding="utf-8"
        )
        assert validator.sampling_check(
            root, state, tid, name, request, capture=False
        ).startswith("PASS")
        return request

    def cli(event, request, template=None, extra=()):
        req = root / "request.json"
        req.write_text(json.dumps(request), encoding="utf-8")
        command = [
            sys.executable,
            "-X",
            "utf8",
            str(script),
            "--workflow",
            str(marker),
            "--request",
            str(req),
        ]
        command += ["--update-task"] if event is None else ["--event", event]
        if template:
            command += ["--template-id", template]
        run = subprocess.run(
            [*command, *extra],
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        assert run.returncode == 0, run.stdout + run.stderr
        state = read_json(marker)
        assert state["schema_version"] == 2
        assert "current_record" not in state
        assert all("current_record" not in n for n in state["templates"].values())
        return state

    cli(
        "interface_accepted",
        {"record": api, "confirmed": True},
        extra=("--algorithm-family", "general"),
    )
    cli("reference_accepted", {"record": reference})
    cli(
        "template_plan_accepted",
        {
            "record": entry,
            "templates": {"T01": {"from": []}, "T02": {"from": []}},
        },
    )
    cli(
        "design_accepted",
        {
            "record": "docs/design/T01.md",
            "knowledge_root": str(knowledge),
            "bindings": {
                "cases": ["test/cases.json"],
                "targets": ["test/targets.json"],
            },
        },
        "T01",
    )
    cli(
        "implementation_language_selected",
        {"confirmed": True},
        "T01",
        ("--implementation-language", "catlass_cpp"),
    )
    first_impl = binding_request(
        root,
        measured_implementation(root, "T01", staged=staged),
        "docs/implementation/T01/current.md"
        if staged
        else "docs/validation/T01-baseline.md",
    )
    first_text = (root / first_impl["record"]).read_text(encoding="utf-8")
    state = cli(
        "implementation_accepted",
        {**first_impl, "knowledge_root": str(knowledge)},
        "T01",
    )
    if staged:
        proof = state["templates"]["T01"]["evidence"]["implementation_accepted"]
        assert proof["record"] == "docs/implementation/T01/I01.md"
        draft = root / first_impl["record"]
        original = draft.read_text(encoding="utf-8")
        draft.write_text("new unfinished work", encoding="utf-8")
        assert not verify_receipt(root, proof)
        assert (root / proof["record"]).read_text(encoding="utf-8") == first_text
        draft.write_text(original, encoding="utf-8")
    base = (
        measured_batch(
            "T01", formal(stage="validation"), "docs/validation/T01/current.md"
        )
        if staged
        else measured_batch(
            "T01",
            (root / first_impl["record"]).read_text(encoding="utf-8"),
            first_impl["record"],
        )
    )
    if staged:
        from workflow_gates import check_event

        with pytest.raises(ValueError, match="issuing stage"):
            check_event(
                root, read_json(marker), "performance_review", "T01", first_impl
            )
    state = cli("performance_review", base, "T01")
    if staged:
        base["record"] = state["templates"]["T01"]["evidence"]["performance_review"][
            "record"
        ]
        assert base["record"] == "docs/validation/T01/V01.md"
    cli(None, {**base, "baseline": True, "task": None}, "T01")
    round_record = (
        "docs/optimization/T01/current.md" if staged else "docs/optimization/T01.md"
    )
    opt = root / round_record
    opt.parent.mkdir(parents=True, exist_ok=True)
    opt.write_text(
        "# T01 R01 C01\n精度、确定性、bit、GM风险均无变化\n## 候选池\n"
        + table(
            ["ID", "状态", "资源代价与风险"],
            [("C01", "selected", "same resources; expected 4 us")],
        )
        + "\n## 复验与决策\n保留候选；证据 validation/T01.md\n",
        encoding="utf-8",
    )
    if staged:
        body, pool = opt.read_text(encoding="utf-8").split("## 候选池")
        pool, decision = pool.split("## 复验与决策")
        (opt.parent / "candidates.md").write_text("## 候选池" + pool, encoding="utf-8")
        opt.write_text(
            body
            + "## 复验与决策"
            + decision
            + "\n## 候选风险交接\n"
            + table(
                [
                    "候选 ID",
                    "风险项",
                    "GM 增量公式",
                    "相关 shape 与增量字节",
                    "告知凭据",
                ],
                [("C01", "无", "不适用", "不适用", "不适用")],
            )
            + "\n准出结论与下一阶段：C01 implementation_candidate\n",
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="recorded exit"):
            check_event(
                root,
                read_json(marker),
                "performance_candidate",
                "T01",
                {"record": round_record, "task": {**task(), "record": round_record}},
            )
    round_text = opt.read_text(encoding="utf-8")
    cli(
        "implementation_candidate",
        {"record": round_record, "task": {**task(), "record": round_record}},
        "T01",
    )
    next_impl = binding_request(
        root,
        measured_implementation(root, "T01", staged=staged, latency=8),
        "docs/implementation/T01/current.md" if staged else "docs/validation/T01.md",
    )
    cli(
        "implementation_accepted",
        {**next_impl, "knowledge_root": str(knowledge)},
        "T01",
    )
    candidate = (
        measured_batch(
            "T01",
            formal(latency=8, stage="validation"),
            "docs/validation/T01/current.md",
        )
        if staged
        else measured_batch(
            "T01",
            (root / next_impl["record"]).read_text(encoding="utf-8"),
            next_impl["record"],
        )
    )
    state = cli("performance_review", candidate, "T01")
    if staged:
        candidate["record"] = state["templates"]["T01"]["evidence"][
            "performance_review"
        ]["record"]
        assert candidate["record"] == "docs/validation/T01/V02.md"
    if staged:
        opt.write_text(round_text, encoding="utf-8")
    cli(
        None,
        {
            **candidate,
            "record": round_record,
            "validation_record": candidate["record"],
            "decision": "accepted",
            "task": None,
        },
        "T01",
    )
    if staged:
        opt.write_text(round_text, encoding="utf-8")
    data = cli(
        "validation_accepted",
        {**candidate, "record": round_record, "validation_record": candidate["record"]}
        if staged
        else candidate,
        "T01",
    )
    assert data["templates"]["T02"]["stage"] == "design"
    cli(
        "design_accepted",
        {
            "record": "docs/design/T02.md",
            "knowledge_root": str(knowledge),
            "bindings": {
                "cases": ["test/cases.json"],
                "targets": ["test/targets.json"],
            },
        },
        "T02",
    )
    second_impl = binding_request(
        root,
        measured_implementation(root, "T02", staged=staged, latency=8),
        "docs/implementation/T02/current.md" if staged else "docs/validation/T02.md",
    )
    cli(
        "implementation_accepted",
        {**second_impl, "knowledge_root": str(knowledge)},
        "T02",
    )
    second = (
        measured_batch(
            "T02",
            formal("T02", latency=8, stage="validation"),
            "docs/validation/T02/current.md",
        )
        if staged
        else measured_batch(
            "T02",
            (root / second_impl["record"]).read_text(encoding="utf-8"),
            second_impl["record"],
        )
    )
    cli("validation_accepted", second, "T02")
    cli("templates_completed", {"record": entry})
    whole = (
        formal(latency=8, stage="validation" if staged else None)
        .replace(
            "| PASS | precision.json |",
            "| PASS | precision.json |\n| 合法范围和边界 | shape=64 | C02 | T02/T02 | PASS | precision-2.json |",
        )
        .replace(
            "| C01 | 10 us | host + kernel | timing.json | PASS |",
            "| C01 | 10 us | host + kernel | timing.json | PASS |\n"
            "| C02 | 10 us | host + kernel | timing2.json | PASS |",
        )
        .replace(
            "| C01 | 8, 8, 8, 8, 8, 8 | 10 | stable: timing.json |",
            "| C01 | 8, 8, 8, 8, 8, 8 | 10 | stable: timing.json |\n"
            "| C02 | 8, 8, 8, 8, 8, 8 | 10 | stable: timing2.json |",
        )
        + "\nG1 unified build PASS\n## 整体验收准入\n"
        + table(
            ["模板 ID", "设计与依赖", "V1/V2", "完成证据"],
            [
                (key, "version-1", f"validation/{key}.md", "verified")
                for key in ("T01", "T02")
            ],
        )
    )
    request = (
        measured_batch(None, whole, "docs/validation/operator/current.md")
        if staged
        else measured_batch(None, whole, "docs/validation.md")
    )
    if staged:
        # Template receipts do not substitute for a hit through the unified delivery build.
        batch = root / request["record"]
        actual = batch.read_text(encoding="utf-8")
        batch.write_text(
            "\n".join(
                row for row in actual.splitlines() if "precision-2.json" not in row
            ),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="lacks a recorded hit for T02"):
            load_tool("catlass-op-test", "validate_validation").sampling_check(
                root, read_json(marker), None, request["record"], request, capture=False
            )
        # Only templates missing a frozen target in this build may reopen.
        slow = actual.replace("8, 8, 8, 8, 8, 8", "12, 12, 12, 12, 12, 12", 1)
        batch.write_text(
            slow.replace("| timing.json | PASS |", "| timing.json | 未达标 |"),
            encoding="utf-8",
        )
        state = read_json(marker)
        with pytest.raises(ValueError, match="affected"):
            check_event(
                root,
                state,
                "performance_review",
                None,
                {**request, "affected": ["T02"]},
            )
        proof, _ = check_event(
            root, state, "performance_review", None, {**request, "affected": ["T01"]}
        )
        assert proof["record"] == request["record"]
        batch.write_text(actual, encoding="utf-8")
    result = cli("validation_accepted", request)
    assert result["stage"] == "complete"
    assert result["schema_version"] == 2
    assert "current_record" not in result
    assert all("current_record" not in n for n in result["templates"].values())
    if staged:
        assert (root / "docs/api.md").is_file()
        assert (root / "docs/design.md").is_file()
        assert "[T02](design/T02.md)" in (root / entry).read_text(encoding="utf-8")
        assert (
            result["evidence"]["completion"]["record"]
            == "docs/validation/operator/V01.md"
        )


@pytest.mark.parametrize(
    "risk,formula,sizes,notice,allowed",
    [
        ("GM、bit", "2*S*D", "S=65,D=16 → 2080 B", "会话消息 42", True),
        ("GM", "待填写", "S=65 → 2080 B", "会话消息 42", False),
        ("GM", "2*S*D", "S=65 → 2080 B；S=129 → 待填写", "会话消息 42", False),
        ("GM", "2*S*D", "S=65 → 2080 B", "未告知", False),
        ("确定性", "不适用", "不适用", "已告知", False),
        ("精度", "不适用", "不适用", "会话消息 42", True),
        ("无", "2*S*D", "S=65 → 2080 B", "不适用", False),
        ("无", "不适用", "不适用", "不适用", True),
    ],
)
def test_candidate_risk_handoff(risk, formula, sizes, notice, allowed):
    from workflow_fixtures import table
    from workflow_io import load_tool

    tool = load_tool("catlass-op-perf-tune", "validate_optimization")
    record = "## 候选风险交接\n" + table(
        ["候选 ID", "风险项", "GM 增量公式", "相关 shape 与增量字节", "告知凭据"],
        [("C01", risk, formula, sizes, notice)],
    )
    assert (not tool.risk_errors(record, "C01")) == allowed
    assert tool.risk_errors(record, "C02")


@pytest.mark.parametrize(
    "peak,allowed", [("8192", True), ("8193", False), ("未知", False)]
)
def test_workspace_growth_respects_explicit_limit(tmp_path, peak, allowed):
    from workflow_fixtures import table
    from workflow_io import load_tool

    (tmp_path / "api.md").write_text(
        "## 支持范围\n用户 workspace 上限：8 KiB", encoding="utf-8"
    )
    record = "## 候选风险交接\n" + table(
        [
            "候选 ID",
            "风险项",
            "GM 增量公式",
            "相关 shape 与增量字节",
            "告知凭据",
            "峰值总量（B）",
        ],
        [("C01", "GM", "2*S", "S=32 → 64 B", "会话消息 42", peak)],
    )
    tool = load_tool("catlass-op-perf-tune", "validate_optimization")
    assert (not tool.workspace_check(tmp_path, "api.md", record, "C01")) == allowed


def test_existing_v2_initialization_and_resume_preserve_records(tmp_path):
    from validate_workflow import validate_workflow

    root = initialize(tmp_path, "example", "atlas_a2_a3")
    data = project(root, branch_state("validation", count=1))
    record = "docs/validation/T01.md"
    binding_request(root, formal(), record)
    data["templates"]["T01"]["evidence"]["implementation_accepted"] = receipt(
        root, record
    )
    marker = root / "docs/workflow.json"
    marker.write_text(json.dumps(data), encoding="utf-8")
    before = {
        path.relative_to(root): path.read_bytes()
        for path in root.rglob("*")
        if path.is_file()
    }

    initialize(tmp_path, "example", "atlas_a2_a3")
    view = resume_context(data, root, "T01", entry_only=True)

    assert record in view
    assert not validate_workflow(read_json(marker))
    assert before == {
        path.relative_to(root): path.read_bytes()
        for path in root.rglob("*")
        if path.is_file()
    }
    assert not (root / "docs/interface/api.md").exists()
    assert not (root / "docs/design/design.md").exists()


def test_existing_v2_receipt_accepts_archived_paths_without_new_fields(tmp_path):
    from validate_workflow import validate_workflow

    data = project(tmp_path, branch_state("validation", count=1))
    name = "docs/validation/T01/V01.md"
    binding_request(tmp_path, formal(), name)
    proof = receipt(tmp_path, name, ["src/kernel.cpp", "build/kernel.bin"])
    data["templates"]["T01"]["evidence"]["performance_review"] = proof
    assert set(proof) == {"record", "files"}
    assert not validate_workflow(data)
    assert not verify_receipt(tmp_path, proof)


@pytest.mark.parametrize("route", ["--enter", "--resume"])
def test_existing_v2_sampling_entry_uses_explicit_record(
    tmp_path, monkeypatch, capsys, route
):
    import validate_workflow
    from workflow_io import SKILLS_ROOT, load_tool

    data = project(tmp_path, branch_state("validation", count=1))
    name = "docs/validation/T01.md"
    text = formal()
    request = binding_request(tmp_path, text, name)
    validator = load_tool("catlass-op-test", "validate_validation")
    stamp = validator.sampling_check(tmp_path, data, "T01", name, request, capture=True)
    position = text.index("\n", text.index("## V1 "))
    (tmp_path / name).write_text(
        text[:position] + "\n" + stamp + text[position:], encoding="utf-8"
    )
    marker = tmp_path / "docs/workflow.json"
    marker.write_text(json.dumps(data), encoding="utf-8")
    request_path = tmp_path / "sampling.json"
    request_path.write_text(json.dumps(request), encoding="utf-8")
    original = marker.read_bytes()
    assert not (tmp_path / "docs/validation/T01/current.md").exists()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(SKILLS_ROOT / "catlass-op-interface/scripts/validate_workflow.py"),
            "--workflow",
            str(marker),
            route,
            "T01",
            "--sampling-request",
            str(request_path),
        ],
    )

    assert validate_workflow.main() == 0

    output = capsys.readouterr().out
    assert name in output and "执行正式 V2" in output
    assert marker.read_bytes() == original
    assert not (tmp_path / "docs/validation/T01/current.md").exists()


def test_archive_snapshots_preserve_old_receipts_and_other_templates(tmp_path):
    from stage_records import archive_records

    data = project(tmp_path, branch_state("validation"))
    old_name = "docs/validation/T01.md"
    binding_request(tmp_path, "old acceptance", old_name)
    old = receipt(tmp_path, old_name)
    data["templates"]["T01"]["evidence"]["baseline"] = old
    current = "docs/validation/T01/current.md"
    other = "docs/implementation/T02/current.md"
    binding_request(tmp_path, "first accepted batch", current)
    accepted_bytes = b"first accepted batch\r\nretained Windows line endings\r\n"
    (tmp_path / current).write_bytes(accepted_bytes)
    binding_request(tmp_path, "other unfinished template", other)
    data["templates"]["T02"].update(
        stage="implementation",
        task={"kind": "repair", "id": "pending-T02", "record": other},
    )
    first = deepcopy(data)
    first["templates"]["T01"]["evidence"]["performance_review"] = receipt(
        tmp_path, current
    )
    original = deepcopy(data)

    first, changes = archive_records(tmp_path, data, first, {"record": current}, {})

    assert data == original
    assert not (tmp_path / "docs/validation/T01/V01.md").exists()
    commit_files(tmp_path, changes)
    proof = first["templates"]["T01"]["evidence"]["performance_review"]
    assert proof["record"] == "docs/validation/T01/V01.md"
    assert first["templates"]["T01"]["evidence"]["baseline"] == old
    assert first["templates"]["T02"] == data["templates"]["T02"]
    assert not (tmp_path / "docs/implementation/T02/I01.md").exists()
    assert (tmp_path / other).read_text(encoding="utf-8") == "other unfinished template"

    binding_request(tmp_path, "second accepted batch", current)
    second = deepcopy(first)
    second["templates"]["T01"]["evidence"]["completion"] = receipt(tmp_path, current)
    second, changes = archive_records(tmp_path, first, second, {"record": current}, {})
    commit_files(tmp_path, changes)

    assert (
        second["templates"]["T01"]["evidence"]["completion"]["record"]
        == "docs/validation/T01/V02.md"
    )
    assert not verify_receipt(tmp_path, old)
    assert not verify_receipt(tmp_path, proof)
    assert (tmp_path / "docs/validation/T01/V01.md").read_bytes() == accepted_bytes


def test_invalid_handoff_and_archive_reuse_do_not_mutate_files(tmp_path):
    from stage_records import archive_records

    data = project(tmp_path, branch_state("implementation", count=1))
    data["templates"]["T01"]["task"] = task()
    name = "docs/implementation/T01/current.md"
    binding_request(tmp_path, "unfinished draft", name)
    archive = "docs/implementation/T01/I01.md"
    binding_request(
        tmp_path,
        "T01 C01 R01 版本 source-v1；失败原因：编译失败；证据 build.log",
        archive,
    )
    binding_request(
        tmp_path,
        "T02 C01 R01 版本 source-v1；失败原因：编译失败；证据 build.log",
        "docs/implementation/T02/current.md",
    )
    marker = tmp_path / "docs/workflow.json"
    marker.write_text(json.dumps(data), encoding="utf-8")
    before = {
        path.relative_to(tmp_path): path.read_bytes()
        for path in tmp_path.rglob("*")
        if path.is_file()
    }
    original = deepcopy(data)

    for record in (name, archive, "docs/implementation/T02/current.md"):
        with pytest.raises(ValueError):
            check_event(tmp_path, data, "candidate_failed", "T01", {"record": record})

    assert original == data
    assert before == {
        path.relative_to(tmp_path): path.read_bytes()
        for path in tmp_path.rglob("*")
        if path.is_file()
    }

    # A draft changed after its receipt was captured must not produce an archive.
    updated = deepcopy(data)
    updated["templates"]["T01"]["evidence"]["candidate_failed"] = receipt(
        tmp_path, name
    )
    binding_request(tmp_path, "later user edit", name)
    with pytest.raises(ValueError, match="changed"):
        archive_records(tmp_path, data, updated, {"record": name}, {})
    assert not (tmp_path / "docs/implementation/T01/I02.md").exists()
    assert marker.read_bytes() == before[Path("docs/workflow.json")]


@pytest.mark.parametrize("concurrent_target", ["draft", "snapshot", "workflow"])
def test_archive_commit_rejects_concurrent_edits_without_overwriting(
    tmp_path, concurrent_target
):
    from stage_records import archive_records

    data = project(tmp_path, branch_state("validation", count=1))
    current = "docs/validation/T01/current.md"
    binding_request(tmp_path, "accepted draft", current)
    marker = tmp_path / "docs/workflow.json"
    marker.write_text(json.dumps(data), encoding="utf-8")
    original_workflow = marker.read_bytes()
    expected = {"docs/workflow.json": artifact_digest(tmp_path, "docs/workflow.json")}
    updated = deepcopy(data)
    updated["templates"]["T01"]["evidence"]["completion"] = receipt(tmp_path, current)
    updated, changes = archive_records(
        tmp_path, data, updated, {"record": current}, {}, expected=expected
    )
    snapshot = updated["templates"]["T01"]["evidence"]["completion"]["record"]
    changes["docs/workflow.json"] = json.dumps(updated)
    edited = {"draft": current, "snapshot": snapshot, "workflow": "docs/workflow.json"}[
        concurrent_target
    ]
    (tmp_path / edited).write_text("concurrent user edit", encoding="utf-8")

    with pytest.raises(ValueError, match="changed"):
        commit_files(tmp_path, changes, expected)

    assert (tmp_path / edited).read_text(encoding="utf-8") == "concurrent user edit"
    if concurrent_target != "snapshot":
        assert not (tmp_path / snapshot).exists()
    if concurrent_target != "workflow":
        assert marker.read_bytes() == original_workflow
    if concurrent_target != "draft":
        assert (tmp_path / current).read_text(encoding="utf-8") == "accepted draft"
    assert not (tmp_path / "docs/.workflow-transaction.json").exists()


def test_archive_rejects_other_template_working_draft_dependency(tmp_path):
    from stage_records import archive_records

    data = project(tmp_path, branch_state("validation"))
    current = "docs/validation/T01/current.md"
    foreign = "docs/implementation/T02/current.md"
    binding_request(tmp_path, "T01 accepted batch", current)
    binding_request(tmp_path, "T02 unfinished work", foreign)
    updated = deepcopy(data)
    updated["templates"]["T01"]["evidence"]["performance_review"] = receipt(
        tmp_path, current, [foreign]
    )
    before = {
        path.relative_to(tmp_path): path.read_bytes()
        for path in tmp_path.rglob("*")
        if path.is_file()
    }

    with pytest.raises(ValueError, match="scope"):
        archive_records(tmp_path, data, updated, {"record": current}, {}, scope="T01")

    assert before == {
        path.relative_to(tmp_path): path.read_bytes()
        for path in tmp_path.rglob("*")
        if path.is_file()
    }


def test_archive_target_created_during_recovery_is_never_overwritten(
    tmp_path, monkeypatch
):
    import workflow_io

    snapshot = tmp_path / "docs/validation/T01/V01.md"
    snapshot.parent.mkdir(parents=True)
    marker = tmp_path / "docs/workflow.json"
    marker.write_text("original workflow", encoding="utf-8")
    original_link = workflow_io.os.link
    raced = False

    def create_competing_archive(source, target, *args, **kwargs):
        nonlocal raced
        if Path(target) == snapshot and not raced:
            raced = True
            snapshot.write_bytes(b"another writer's immutable snapshot")
        return original_link(source, target, *args, **kwargs)

    monkeypatch.setattr(workflow_io.os, "link", create_competing_archive)
    with pytest.raises(ValueError, match="another writer"):
        commit_files(
            tmp_path,
            {
                "docs/validation/T01/V01.md": "our snapshot",
                "docs/workflow.json": "updated workflow",
            },
        )

    assert raced
    assert snapshot.read_bytes() == b"another writer's immutable snapshot"
    assert marker.read_text(encoding="utf-8") == "original workflow"
    assert (tmp_path / "docs/.workflow-transaction.json").is_file()
    with pytest.raises(ValueError, match="conflicts"):
        recover_files(tmp_path)
    assert snapshot.read_bytes() == b"another writer's immutable snapshot"
