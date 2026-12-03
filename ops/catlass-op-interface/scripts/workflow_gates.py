# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

"""Artifact gates shared by transition CLI and integration tests.

The agent supplies reviewed task metadata and actual dependency files. This
module checks their identity and runs deterministic validators; it does not
claim to prove numerical correctness from prose.
"""

import hashlib
import re
from copy import deepcopy
from pathlib import Path

from stage_records import (
    DRAFT,
    api_record,
    current_record,
    formal_dependencies,
    freeze_inputs,
    legacy_record,
    plan_record,
    record_allowed,
    record_pattern,
)
from transition_workflow import require
from validate_workflow import (
    active_templates,
    selected_node,
    task_errors,
    validate_workflow,
)
from workflow_io import (
    artifact_digest,
    digest,
    load_tool,
    project_path,
    receipt,
    record_text,
    verify_receipt,
)

FORMAL_BINDINGS = {"source", "build", "environment", "cases", "targets", "dependencies"}
OPT_EVENTS = {
    "performance_candidate",
    "implementation_candidate",
    "optimization_revert",
    "validation_required",
}
REFERENCE_FILES = (
    "reference/reference.py",
    "reference/definition.json",
    "reference/precision-policy.json",
)


def _record(root, request):
    name = request.get("record")
    require(
        isinstance(name, str) and name,
        "request.record must select the evidence document/round",
    )
    return name, record_text(root, name)


def _dependencies(root, data, template_id, request, formal=False):
    paths = [api_record(data), *REFERENCE_FILES]
    if template_id:
        paths.append(f"docs/design/{template_id}.md")
    else:
        paths.extend(
            [
                plan_record(data),
                *(f"docs/design/{i}.md" for i in active_templates(data)),
            ]
        )
    bindings = request.get("bindings", {})
    require(isinstance(bindings, dict), "bindings must map dependency roles to files")
    if formal:
        require(
            set(bindings) == FORMAL_BINDINGS,
            "formal evidence needs source/build/environment/cases/targets/dependencies",
        )
    for key, names in bindings.items():
        require(
            isinstance(names, list) and (bool(names) or key == "dependencies"),
            f"bindings.{key} must list actual files",
        )
        paths.extend(names)
    return paths


def check_event(
    root: Path,
    data: dict,
    event: str,
    template_id: str | None,
    request: dict,
    *,
    formal_input=False,
):
    require(not validate_workflow(data), "; ".join(validate_workflow(data)))
    node = selected_node(data, template_id)
    changes = {}
    if event == "implementation_language_selected":
        return None, changes
    name, text = _record(root, request)
    api = api_record(data)
    plan_path = plan_record(data)
    draft = DRAFT
    handoff_record = None
    current = current_record(data, template_id)
    source_record = name.partition("#")[0]
    formal_exit = (node["stage"], event) in {
        ("implementation", "performance_review"),
        ("optimization", "validation_accepted"),
    }
    if (
        formal_exit
        and not formal_input
        and not (
            legacy_record(name, "validation", template_id)
            and not project_path(root, current).exists()
        )
    ):
        require(
            record_allowed(root, data, name, template_id),
            "handoff must use the issuing stage record",
        )
        handoff_record = name
        name, text = _record(root, {"record": request.get("validation_record")})
    if formal_input or formal_exit:
        formal_path = name.partition("#")[0]
        require(
            re.fullmatch(
                record_pattern("validation", template_id, include_current=True),
                formal_path,
            )
            or legacy_record(name, "validation", template_id),
            "formal evidence must belong to the selected template",
        )
    elif event == "templates_completed":
        require(
            source_record == plan_path,
            "template collection requires the effective plan",
        )
    elif node["stage"] == "complete":
        require(
            event == "complete_evidence_invalid"
            or name == node["evidence"]["completion"]["record"],
            "use the bound completion record",
        )
    else:
        require(
            record_allowed(root, data, name, template_id),
            "event must use the issuing stage work record",
        )
    validation = load_tool("catlass-op-test", "validate_validation")
    errors = []
    paths = []
    if event == "interface_accepted":
        errors += load_tool(
            "catlass-op-interface", "validate_interface"
        ).validate_interface(project_path(root, api).read_text(encoding="utf-8"))
        paths = [api]
    elif event == "reference_accepted":
        interface = data["evidence"].get("interface")
        require(interface, "accept the interface before the reference")
        errors += verify_receipt(root, interface)
        errors += load_tool("catlass-op-reference", "validate_reference").validate(
            root / "reference/reference.py", root / "reference/definition.json"
        )
        errors += load_tool(
            "catlass-op-reference", "validate_precision_policy"
        ).validate(root / "reference/precision-policy.json")
        errors += validation.validate(text, data, event)
        paths = [api_record(data), *REFERENCE_FILES]
    elif event == "template_plan_accepted":
        plan = load_tool("catlass-op-design", "validate_plan")
        proposed = request.get("templates", {})
        errors += plan.validate_plan(text, set(proposed), staged=False)
        require(
            name in {plan_path, draft},
            "plan must use the accepted entry or pending draft",
        )
        if data["plan"]:
            require(
                name == draft,
                "repartition must not overwrite the accepted entry before review",
            )
            require(
                artifact_digest(root, plan_path) == data["plan"]["files"][plan_path],
                "accepted entry changed before draft activation",
            )
            old_path = root / plan_path
            old_hash = digest(old_path)
            history = "docs/design.history"
            changes[f"{history}/{old_hash}.md"] = old_path.read_text(encoding="utf-8")
            changes[plan_path] = text
        paths = [api]
    elif event in {"design_accepted", "implementation_accepted"}:
        require(template_id is not None, "template ID is required")
        design = load_tool("catlass-op-design", "validate_design")
        interface = data["evidence"].get("interface")
        if interface:
            errors += verify_receipt(root, interface)
        knowledge = request.get("knowledge_root")
        require(
            knowledge,
            "knowledge_root is required to verify the full current chip rule set",
        )
        design_text = (root / f"docs/design/{template_id}.md").read_text(
            encoding="utf-8"
        )
        limit = load_tool("catlass-op-interface", "validate_interface").workspace_limit(
            record_text(root, api)
        )
        if limit is not None:
            sizes = [
                value
                for stage in design.sections(design_text)
                if stage.level == 3 and re.match(design.STAGE_HEADING, stage.title)
                for key, value in design.stage_expectations(stage).items()
                if key.endswith("/user_workspace_B")
            ]
            require(
                sizes and all(type(v) is int and 0 <= v <= limit for v in sizes),
                f"设计须以最坏合法输入核对用户 workspace，所有实测预期须在上限 {limit} B 内",
            )
        errors += design.validate_context(
            design_text,
            data,
            template_id,
            (root / plan_path).read_text(encoding="utf-8"),
            Path(knowledge),
        )
        paths = _dependencies(
            root, data, template_id, request, formal=event == "implementation_accepted"
        )
        if event == "design_accepted":
            require(
                {"cases", "targets"} <= request.get("bindings", {}).keys(),
                "freeze the template's cases and targets with its design",
            )
            for role in ("cases", "targets"):
                validation.frozen_cases(root, request, [template_id], role)
        if event == "implementation_accepted":
            implementation = load_tool("catlass-op-develop", "validate_implementation")
            paths.extend(
                implementation.check_stage_design(
                    root,
                    data,
                    template_id,
                    text,
                    sources=request["bindings"]["source"],
                    builds=request["bindings"]["build"],
                )
            )
            errors += validation.validate(text, data, event, template_id=template_id)
    elif event in {"performance_review", "validation_accepted"}:
        paths = _dependencies(root, data, template_id, request, formal=True)
        text, reused = validation.effective_record(root, name, data, template_id, paths)
        task = node["task"] or {}
        if node["stage"] == "validation" and not (
            event == "performance_review"
            and task.get("kind") == "supplement"
            and "V2" not in task["missing"]
        ):
            source = request.get("v1_record", name.partition("#")[0])
            validation.sampling_check(
                root, data, template_id, source, request, capture=False
            )
            if source != name:
                reused.append(source)
        errors += validation.validate(text, data, event, template_id=template_id)
        if not errors:
            parts = (
                task["missing"]
                if event == "performance_review" and task.get("kind") == "supplement"
                else ("V1", "V2")
            )
            slow = validation.case_coverage(
                root, data, template_id, request, text, parts
            )
            if event == "performance_review" and template_id is None:
                require(
                    slow and slow == set(request.get("affected", [])),
                    "affected must list exactly the templates missing their unified V2 targets",
                )
        if event == "validation_accepted" and template_id is None:
            for branch in active_templates(data).values():
                errors += verify_receipt(
                    root,
                    branch["evidence"]["completion"],
                    branch["evidence"].get("shared_review"),
                )
        if event == "performance_review" and node["stage"] == "implementation":
            baseline = node["evidence"].get("baseline")
            require(
                baseline is not None,
                "restoration shortcut requires registered baseline evidence",
            )
            errors += verify_receipt(root, baseline)
            require(
                set(paths) == set(formal_dependencies(baseline, template_id)),
                "restoration has extra or changed dependencies; use 05",
            )
    elif event == "templates_completed":
        for branch in active_templates(data).values():
            require(
                branch["stage"] == "complete" and "completion" in branch["evidence"],
                "all templates must be complete",
            )
            errors += verify_receipt(
                root,
                branch["evidence"]["completion"],
                branch["evidence"].get("shared_review"),
            )
        errors += verify_receipt(root, data["plan"], data["evidence"].get("reference"))
    elif (
        node["stage"] == "optimization"
        and event == "template_repartition_required"
        and not node["task"]
    ):
        opt = load_tool("catlass-op-perf-tune", "validate_optimization")
        pool_path = project_path(root, f"docs/optimization/{template_id}/candidates.md")
        if pool_path.is_file():
            for item in opt.candidate_rows(pool_path.read_text(encoding="utf-8")):
                if item["状态"] == "selected":
                    errors += opt.risk_errors(text, item["ID"])
                    limit = opt.workspace_check(root, api, text, item["ID"])
                    if limit:
                        errors.append(limit)
        errors += validation.validate(text, data, event, template_id=template_id)
    elif event in OPT_EVENTS:
        require(template_id, "optimization decisions are per template")
        opt = load_tool("catlass-op-perf-tune", "validate_optimization")
        pool = None
        if name.partition("#")[0] == current_record(data, template_id) and event in {
            "performance_candidate",
            "implementation_candidate",
        }:
            pool = record_text(root, f"docs/optimization/{template_id}/candidates.md")
        errors += opt.validate(
            text, data, template_id, event, request.get("task"), pool=pool
        )
        if event in {
            "performance_candidate",
            "implementation_candidate",
        } and request.get("task"):
            candidate = request["task"].get("candidate")
            if (
                pool is None
                and load_tool(
                    "catlass-op-interface", "validate_interface"
                ).workspace_limit(record_text(root, api))
                is not None
            ):
                errors += opt.risk_errors(text, candidate)
            limit = opt.workspace_check(root, api, text, candidate)
            if limit:
                errors.append(limit)
        baseline = node["evidence"].get("baseline")
        require(
            baseline is not None or event == "validation_required",
            "register the verified baseline before selecting a candidate",
        )
        # During rollback/supplement the current implementation may differ from baseline.
        # Its immutable result record must still identify the version to restore.
        if event in {"performance_candidate", "implementation_candidate"}:
            errors += verify_receipt(root, baseline)
        elif event == "optimization_revert":
            require(
                artifact_digest(root, baseline["record"])
                == baseline["files"][baseline["record"]],
                "baseline result record changed; resolve baseline identity first",
            )
    elif event == "template_repartition_cancelled":
        require(data["plan"] is not None, "cannot cancel an initial plan")
        errors += verify_receipt(root, data["plan"])
    else:
        require(event in validation.HANDOFF_EVENTS, "unregistered event")
        errors += validation.validate(text, data, event, template_id=template_id)
    require(not errors, "; ".join(errors))
    if event in {"performance_review", "validation_accepted"}:
        paths.extend(reused)
    if handoff_record:
        paths.append(handoff_record)
    proof = receipt(root, name, paths)
    if event == "design_accepted":
        metadata, fingerprint = freeze_inputs(template_id, request["bindings"], changes)
        metadata_path = project_path(root, metadata)
        require(
            not metadata_path.exists() or digest(metadata_path) == fingerprint,
            "frozen input archive exists with different content",
        )
        proof["files"][metadata] = fingerprint
    if event == "template_plan_accepted" and name == draft:
        proof = {
            "record": plan_path,
            "files": {
                plan_path if k == name else k: v for k, v in proof["files"].items()
            },
        }
        proof["files"][plan_path] = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return proof, changes


def _receipt_results(root, workflow, template_id, proof):
    validator = load_tool("catlass-op-test", "validate_validation")
    text = record_text(root, proof["record"])
    if not validator.referenced_batches(text):
        return validator.performance_results(text)
    # The baseline may no longer be the working copy. Use only the archived
    # measurements bound by this receipt when comparing two versions.
    bound = deepcopy(workflow)
    selected_node(bound, template_id)["evidence"] = {"formal": proof}
    text, _ = validator.effective_record(root, proof["record"], bound, template_id, ())
    return validator.performance_results(text)


def update_task(root: Path, data: dict, template_id: str | None, request: dict) -> dict:
    """Update local progress; stage changes still go through the event table."""
    require(not validate_workflow(data), "; ".join(validate_workflow(data)))
    require(
        not template_id or data["stage"] == "template_execution",
        "finish shared work before updating a template task",
    )
    result = deepcopy(data)
    node = selected_node(result, template_id)
    require(
        node["stage"] != "complete", "reopen completed evidence before changing tasks"
    )
    old, task = node["task"], request.get("task")
    require(not task_errors(task), "; ".join(task_errors(task)))
    routed = {"candidate", "revert", "supplement", "repartition", "shared_repair"}
    if task and task["kind"] in routed:
        require(
            old and task["kind"] == old["kind"] and task["id"] == old["id"],
            "create a routed task through its issuing event",
        )
    if old and old["kind"] in {"repartition", "shared_repair"}:
        require(
            task
            and {k: v for k, v in task.items() if k != "retry"}
            == {k: v for k, v in old.items() if k != "retry"},
            "finish or cancel shared work through its issuing event",
        )
    action, decision = request.get("retry_action"), request.get("decision")
    repairing = task and task["kind"] == "baseline_repair" and task != old
    if repairing:
        require(
            request.get("invalid_baseline") is True and task.get("previous") == old,
            "baseline repair must preserve the previous task and identify the invalid baseline",
        )
        _, text = _record(root, request)
        errors = load_tool("catlass-op-test", "validate_validation").validate(
            text, data, "implementation_problem", template_id=template_id
        )
        require(not errors, "; ".join(errors))
    if task and task != old and not old:
        require(
            task["kind"] in {"repair", "stopped"} or repairing,
            "register optimization and shared tasks through their gated stage events",
        )
    if old and old.get("retry") and task:
        require(
            task.get("retry") == old["retry"] or action,
            "handoffs and session resumes must preserve the retry counter",
        )
    if action:
        require(
            old and old.get("retry") and task and task.get("retry"),
            "retry needs an unresolved problem",
        )
        before, after = old["retry"], task["retry"]
        require(
            before["problem"] == after["problem"],
            "retry cannot change the unresolved problem",
        )
        require(old["id"] == task["id"], "retry must keep task identity")
        require(
            {k: v for k, v in old.items() if k != "retry"}
            == {k: v for k, v in task.items() if k != "retry"},
            "retry cannot replace the task, candidate or round",
        )
        if action == "retry":
            require(
                before["used"] < 2 and after["used"] == before["used"] + 1,
                "automatic repair retry limit reached",
            )
        elif action == "user_resume":
            require(
                request.get("confirmed") is True and after["used"] == 0,
                "retry extension needs a user decision",
            )
        else:
            raise ValueError("unsupported retry action")
    if old and old["kind"] == "stopped":
        require(
            request.get("confirmed") is True,
            "stopped optimization requires explicit user resumption",
        )
    if task and task["kind"] == "stopped":
        require(
            template_id
            and node["stage"] == "optimization"
            and request.get("confirmed") is True,
            "stopping optimization requires the user's decision",
        )
        require(
            old is None, "resolve the pending candidate or restoration before stopping"
        )
    if old and old["kind"] in {"candidate", "revert", "supplement", "baseline_repair"}:
        require(
            task == old or action or task is None and decision or repairing,
            "pending optimization tasks cannot be replaced by a local update",
        )
    if old and old.get("retry") and task is None and not decision:
        require(
            request.get("resolved") is True and request.get("record"),
            "clear retries only after recording resolution of the same problem",
        )
        record_text(root, request["record"])

    if decision:
        require(
            template_id and node["stage"] == "optimization" and old and task is None,
            "decisions close one pending template task in 06",
        )
        require(
            decision in {"accepted", "rejected", "restored", "baseline_repaired"},
            "unsupported decision",
        )
        name, text = _record(root, request)
        require(
            record_allowed(root, data, name, template_id),
            "decision must be written in the current optimization round",
        )
        errors = load_tool("catlass-op-perf-tune", "validate_optimization").validate(
            text, data, template_id, "decision", old
        )
        require(not errors, "; ".join(errors))
        baseline = node["evidence"].get("baseline")
        require(baseline is not None, "decision needs its registered baseline")
        if decision in {"rejected", "restored"}:
            require(
                decision != "restored" or old["kind"] == "revert",
                "restoration must close a rollback task",
            )
            require(
                not verify_receipt(root, baseline),
                "restore actual baseline and valid evidence before closing",
            )
        else:
            require(
                decision != "accepted" or old["kind"] == "candidate",
                "acceptance requires a candidate",
            )
            require(
                decision != "baseline_repaired" or old["kind"] == "baseline_repair",
                "baseline repair task required",
            )
            formal = {**request, "record": request.get("validation_record")}
            # Full V1/V2 is mandatory; performance can still be below the final target.
            proof, _ = check_event(
                root, data, "performance_review", template_id, formal, formal_input=True
            )
            if decision == "accepted":
                require(
                    artifact_digest(root, baseline["record"])
                    == baseline["files"][baseline["record"]],
                    "baseline result record changed",
                )
                comparable = [
                    api_record(data),
                    *REFERENCE_FILES,
                    *(
                        p
                        for role in ("cases", "targets", "environment")
                        for p in request["bindings"][role]
                    ),
                ]
                require(
                    all(
                        proof["files"].get(p) == baseline["files"].get(p)
                        for p in comparable
                    ),
                    "candidate and baseline require identical contract, cases, targets and environment",
                )
                before = _receipt_results(root, data, template_id, baseline)
                after = _receipt_results(root, data, template_id, proof)
                require(
                    before.keys() == after.keys(),
                    "compare all mandatory cases with the same scope",
                )
                require(
                    all(after[k] <= before[k] for k in before),
                    "candidate regresses a mandatory case",
                )
                require(
                    any(after[k] < before[k] for k in before),
                    "candidate has no measured gain",
                )
            node["evidence"]["baseline"] = proof
    elif request.get("baseline"):
        require(
            template_id and node["stage"] == "optimization",
            "baseline belongs to template optimization",
        )
        check_data = deepcopy(data)
        if old:
            require(
                old["kind"] == "candidate"
                and "baseline" not in node["evidence"]
                and task == old,
                "only a newly partitioned candidate may register its missing baseline without closing the task",
            )
            obj = request.get("object", {})
            require(
                obj.get("role") == "baseline",
                "register the explicit historical baseline, not current candidate",
            )
            selected_node(check_data, template_id)["task"] = {
                "kind": "supplement",
                "id": old["id"],
                "record": request["record"],
                "round": old["round"],
                "object": obj,
                "missing": ["V1", "V2"],
                "previous": old,
            }
        elif "baseline" in node["evidence"]:
            require(
                request.get("reason"),
                "a changed adopted version requires a recorded reason",
            )
        proof, _ = check_event(
            root,
            check_data,
            "performance_review",
            template_id,
            request,
            formal_input=True,
        )
        previous = node["evidence"].get("baseline")
        whole = node["evidence"].get("performance_review")
        if (
            not previous
            and whole
            and whole["record"].startswith("docs/validation/operator/")
        ):
            require(
                not verify_receipt(root, whole),
                "unified build changed; return to 05 for current evidence",
            )
            expected = formal_dependencies(whole, None)
            require(
                all(
                    expected.get(p) == h
                    for p, h in formal_dependencies(proof, template_id).items()
                ),
                "baseline must use the unified build's actual bindings",
            )
            unified = _receipt_results(root, data, None, whole)
            for key, duration in _receipt_results(
                root, data, template_id, proof
            ).items():
                local = key.removeprefix(template_id + "/")
                require(
                    unified.get(f"{template_id}/{local}", unified.get(local))
                    == duration,
                    f"{key}: baseline differs from the unified run",
                )
        if previous:
            same_version = formal_dependencies(
                previous, template_id
            ) == formal_dependencies(proof, template_id)
            require(
                not same_version
                or _receipt_results(root, data, template_id, previous)
                == _receipt_results(root, data, template_id, proof),
                "contradictory results for the same binding require investigation; do not overwrite baseline",
            )
        node["evidence"]["baseline"] = proof
    node["task"] = task
    if request.get("next_round"):
        require(
            template_id
            and node["stage"] == "optimization"
            and old is None
            and task is None
            and not decision,
            "start a new round only after closing the previous task",
        )
        current = current_record(data, template_id)
        content = (
            record_text(root, current) if project_path(root, current).is_file() else ""
        )
        content = re.sub(r"<!-- archived-work-record -->", "", content)
        content = re.sub(r"(?m)^Previous archive: .*\n?", "", content)
        require(content.strip(), "record the previous round first")
    require(not validate_workflow(result), "; ".join(validate_workflow(result)))
    return result
