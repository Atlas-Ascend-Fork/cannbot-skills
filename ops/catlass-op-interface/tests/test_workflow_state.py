# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

"""Behavior checks for independent branches and non-redundant routing."""

import sys
from copy import deepcopy
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from transition_workflow import TransitionError
from transition_workflow import transition_workflow as move
from validate_workflow import new_workflow, validate_workflow
from workflow_fixtures import branch_state, task

PROOF = {"record": "evidence.md", "files": {"evidence.md": "0" * 64}}


def go(data, event, template=None, **request):
    return move(data, event, template_id=template, request=request, evidence=PROOF)


def test_startup_and_legacy_state():
    initial = new_workflow("ascend950")
    assert initial["schema_version"] == 2
    assert "current_record" not in initial
    assert not validate_workflow(initial)
    assert validate_workflow(new_workflow("pending"))
    assert validate_workflow({"stage": "design", "issue_type": None})
    with pytest.raises(TransitionError):
        go(new_workflow("ascend950"), "target_architecture_reset")


def test_v2_contract_rejects_version_and_persistent_record_extensions():
    data = branch_state("design")
    data["schema_version"] = 3
    assert validate_workflow(data)
    data["schema_version"] = 2
    data["current_record"] = "docs/design.md"
    assert validate_workflow(data)
    del data["current_record"]
    data["templates"]["T01"]["current_record"] = "docs/design/T01.md"
    assert validate_workflow(data)


@pytest.mark.parametrize(
    "event,stage",
    [
        ("validation_accepted", "optimization"),
        ("performance_review", "validation"),
        ("implementation_accepted", "implementation"),
        ("candidate_failed", "implementation"),
    ],
)
def test_handoff_cannot_clear_candidate_before_decision(event, stage):
    data = branch_state(stage)
    data["templates"]["T01"]["task"] = task()
    with pytest.raises(TransitionError):
        go(data, event, "T01", task=None)


def test_failure_handoff_cannot_invent_candidate():
    with pytest.raises(TransitionError):
        go(branch_state("implementation"), "candidate_failed", "T01", task=task())


@pytest.mark.parametrize(
    "field,value",
    [
        ("target_architecture", []),
        ("stage", {}),
        ("evidence", []),
        ("templates", []),
        ("task", {"kind": []}),
    ],
)
def test_bad_json_is_rejected_without_crashing(field, value):
    data = new_workflow("ascend950")
    data[field] = value
    assert validate_workflow(data)


def test_incomplete_shared_repair_cannot_be_resumed():
    data = new_workflow("ascend950")
    data["task"] = {"kind": "shared_repair", "id": "repair", "record": "failure.md"}
    assert validate_workflow(data)


def test_template_progress_and_final_collection():
    data = branch_state("design")
    before = deepcopy(data)
    data = go(data, "design_accepted", "T01")
    assert data["templates"]["T02"] == before["templates"]["T02"]
    data = go(data, "implementation_accepted", "T01")
    data = go(data, "validation_accepted", "T01")
    with pytest.raises(TransitionError):
        go(data, "templates_completed")
    data = go(data, "design_accepted", "T02")
    data = go(data, "implementation_accepted", "T02")
    data = go(data, "validation_accepted", "T02")
    data = go(data, "templates_completed")
    assert data["stage"] == "validation"
    data = go(data, "validation_accepted")
    assert data["stage"] == "complete"
    assert before["templates"]["T01"]["stage"] == "design"


def test_language_is_chosen_only_during_first_implementation():
    data = branch_state("design")
    data["implementation_language"] = "pending"
    with pytest.raises(TransitionError):
        move(
            data,
            "implementation_language_selected",
            implementation_language="catlass_cpp",
            template_id="T01",
            request={"confirmed": True},
        )
    data = go(data, "design_accepted", "T01")
    with pytest.raises(TransitionError):
        go(data, "implementation_accepted", "T01")
    data = move(
        data,
        "implementation_language_selected",
        implementation_language="catlass_cpp",
        template_id="T01",
        request={"confirmed": True},
    )
    assert data["implementation_language"] == "catlass_cpp"
    with pytest.raises(TransitionError):
        move(
            data,
            "implementation_language_selected",
            implementation_language="catlass_dsl",
            template_id="T01",
            request={"confirmed": True},
        )


def test_optimization_direct_routes_and_no_self_transition():
    data = branch_state("optimization")
    candidate = task()
    data = go(data, "implementation_candidate", "T01", task=candidate)
    assert data["templates"]["T01"]["stage"] == "implementation"
    with pytest.raises(TransitionError):
        go(data, "implementation_problem", "T01")
    data = go(data, "candidate_failed", "T01")
    assert data["templates"]["T01"]["task"] == candidate
    with pytest.raises(TransitionError):
        go(data, "validation_accepted", "T01")
    with pytest.raises(TransitionError):
        go(data, "optimization_revert", "T01", task=task("revert"), changed=False)
    data = go(data, "optimization_revert", "T01", task=task("revert"), changed=True)
    data = go(data, "performance_review", "T01")
    assert data["templates"]["T01"]["stage"] == "optimization"


def test_supplement_returns_original_task_and_round():
    data = branch_state("optimization")
    original = task()
    data["templates"]["T01"]["task"] = original
    supplement = {
        **task("supplement"),
        "object": {"role": "baseline", "design": "D0", "source": "S0", "build": "B0"},
        "missing": ["V1"],
        "previous": original,
    }
    data = go(data, "validation_required", "T01", task=supplement)
    data = go(data, "performance_review", "T01")
    assert data["templates"]["T01"]["task"] == original
    assert data["templates"]["T02"]["stage"] == "optimization"


def test_repartition_pause_cancel_and_preserve_unaffected_state():
    data = branch_state("implementation")
    data["templates"]["T01"]["task"] = task()
    old = deepcopy(data)
    data = go(
        data,
        "template_repartition_required",
        "T01",
        id="split",
        affected={"T01": "design"},
    )
    with pytest.raises(TransitionError):
        go(data, "implementation_accepted", "T02")
    assert go(data, "template_repartition_cancelled")["templates"] == old["templates"]
    split = go(
        data,
        "template_plan_accepted",
        confirmed=True,
        templates={
            "T01": {"from": ["T01"], "task": task()},
            "T02": {"from": ["T02"], "unchanged": True},
            "T03": {"from": ["T01"], "task": task()},
        },
    )
    assert split["templates"]["T02"] == old["templates"]["T02"]
    assert split["templates"]["T03"]["stage"] == "design"
    with pytest.raises(TransitionError):
        go(
            data,
            "template_plan_accepted",
            confirmed=True,
            templates={"T03": {"from": ["T01"], "task": task()}},
        )


@pytest.mark.parametrize("resume", ["design", "implementation", "validation"])
def test_shared_repair_returns_to_earliest_affected_stage(resume):
    data = branch_state("optimization")
    unaffected = deepcopy(data["templates"]["T02"])
    data = go(data, "reference_problem", "T01", id="golden", affected={"T01": resume})
    data = go(data, "reference_accepted", confirmed=True)
    assert data["templates"]["T01"]["stage"] == resume
    assert {k: v for k, v in data["templates"]["T02"].items() if k != "evidence"} == {
        k: v for k, v in unaffected.items() if k != "evidence"
    }
    assert data["templates"]["T02"]["evidence"]["shared_review"] == PROOF


def test_nested_interface_repair_does_not_leave_shared_task_in_design():
    data = branch_state("validation")
    data = go(
        data, "reference_problem", "T01", id="golden", affected={"T01": "validation"}
    )
    data = go(data, "interface_problem", id="interface", affected={"T01": "validation"})
    data = move(
        data,
        "interface_accepted",
        algorithm_family="general",
        request={"confirmed": True},
        evidence=PROOF,
    )
    data = go(data, "reference_accepted", confirmed=True)
    assert data["stage"] == "template_execution" and data["task"] is None


def test_reopen_completed_branch_directly_to_root_cause():
    data = branch_state("validation")
    for key in data["templates"]:
        data = go(data, "validation_accepted", key)
    data = go(go(data, "templates_completed"), "validation_accepted")
    data = go(data, "complete_evidence_invalid", "T01", root_cause="implementation")
    assert data["stage"] == "template_execution"
    assert data["templates"]["T01"]["stage"] == "implementation"
    assert data["templates"]["T02"]["stage"] == "complete"


def test_unconfirmed_interface_cannot_skip_to_reference():
    data = new_workflow("ascend950")
    with pytest.raises(TransitionError):
        go(data, "reference_problem", id="golden", affected={})
    data["stage"] = "reference"
    with pytest.raises(TransitionError, match="accept the interface"):
        go(data, "reference_accepted", confirmed=True)


def test_optimization_handoffs_preserve_the_pending_object():
    data = branch_state("implementation")
    with pytest.raises(TransitionError, match="existing optimization task"):
        go(data, "optimization_decision_required", "T01")
    data = branch_state("optimization")
    data["templates"]["T01"]["task"] = task()
    with pytest.raises(TransitionError, match="pending candidate"):
        go(
            data,
            "optimization_revert",
            "T01",
            changed=True,
            task={**task("revert"), "candidate": "C02"},
        )


def test_reference_repartition_can_be_cancelled():
    data = go(
        branch_state("validation"),
        "reference_problem",
        "T01",
        id="golden",
        affected={"T01": "implementation"},
    )
    data = go(data, "reference_accepted", confirmed=True, repartition=True)
    restored = go(data, "template_repartition_cancelled")
    assert restored["templates"]["T01"]["stage"] == "implementation"
    assert restored["stage"] == "template_execution" and restored["task"] is None


def test_retry_identity_survives_handoff():
    data = branch_state("optimization")
    original = {
        **task(),
        "retry": {"problem": "compile", "used": 2, "last_result": "failed.log"},
    }
    data["templates"]["T01"]["task"] = original
    with pytest.raises(TransitionError):
        go(data, "optimization_revert", "T01", task=task("revert"), changed=True)


def test_reopening_branch_keeps_pending_shared_priority():
    data = branch_state("validation")
    for key in data["templates"]:
        data = go(data, "validation_accepted", key)
    data = go(
        data,
        "complete_evidence_invalid",
        "T01",
        root_cause="reference",
        id="golden",
        affected={"T01": "validation"},
    )
    data = go(data, "complete_evidence_invalid", "T02", root_cause="implementation")
    assert data["stage"] == "reference"
    assert data["templates"]["T02"]["stage"] == "implementation"
