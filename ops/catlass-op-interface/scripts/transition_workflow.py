# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

"""Apply one scoped workflow event, validating artifacts before committing state."""

from __future__ import annotations

import argparse
import json
import sys
from copy import deepcopy
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from validate_workflow import (
    ALGORITHM_FAMILIES,
    IMPLEMENTATION_LANGUAGES,
    TARGET_ARCHITECTURES,
    active_templates,
    new_template,
    selected_node,
    task_errors,
    validate_workflow,
)
from workflow_io import commit_files, digest, read_json, recover_files

# Stage-local repair/retry does not appear in this cross-stage table.
TEMPLATE_ROUTES = {
    "design_accepted": ({"design"}, ("implementation", None)),
    "implementation_accepted": ({"implementation"}, ("validation", None)),
    "performance_review": ({"validation", "implementation"}, ("optimization", None)),
    "performance_candidate": ({"optimization"}, ("design", "performance_optimize")),
    "implementation_candidate": ({"optimization"}, ("implementation", None)),
    "optimization_revert": ({"optimization"}, ("implementation", None)),
    "validation_required": ({"optimization"}, ("validation", None)),
    "candidate_failed": (
        {"design", "implementation", "validation"},
        ("optimization", None),
    ),
    "optimization_decision_required": (
        {"design", "implementation", "validation"},
        ("optimization", None),
    ),
    "design_problem": (
        {"implementation", "validation", "optimization"},
        ("design", "design_problem"),
    ),
    "implementation_problem": (
        {"validation", "optimization"},
        ("implementation", "implementation_problem"),
    ),
    "precision_problem": (
        {"validation", "optimization"},
        ("implementation", "precision_debug"),
    ),
    "validation_accepted": ({"validation", "optimization"}, ("complete", None)),
}
ROOT_CAUSES = {
    "design": ("design", "design_problem"),
    "implementation": ("implementation", "implementation_problem"),
    "precision": ("implementation", "precision_debug"),
    "validation": ("validation", None),
    "optimization": ("optimization", None),
}


class TransitionError(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise TransitionError(message)


def set_state(node, stage, issue=None):
    node["stage"], node["issue_type"] = stage, issue
    if stage != "complete":
        node["evidence"].pop("completion", None)


def _affected(data, request):
    affected = request.get("affected", {})
    require(
        isinstance(affected, dict),
        "affected must map active template IDs to their earliest required stage",
    )
    require(
        not (set(affected) - set(active_templates(data))),
        "affected contains an inactive template",
    )
    require(
        all(v in {"design", "implementation", "validation"} for v in affected.values()),
        "shared repair must resume at design, implementation or validation",
    )
    if active_templates(data):
        require(
            bool(affected),
            "explicit affected templates are required; use all when impact is unknown",
        )
    return affected


def _shared_problem(data, event, request, evidence):
    stage = event.removesuffix("_problem")
    require(
        data["stage"] != stage
        and not (data["stage"] == "interface" and stage == "reference"),
        "repair this problem in the current stage without a transition",
    )
    previous = deepcopy(data["task"])
    resume = {"stage": data["stage"], "issue_type": data["issue_type"]}
    affected = _affected(data, request)
    if previous and previous["kind"] == "shared_repair":
        # Escalating a reference defect to interface repair keeps the original return point.
        require(
            set(previous["affected"]) <= set(affected),
            "nested repair must retain affected templates",
        )
        resume = previous["resume"]
        previous = previous["previous"]
    data["task"] = {
        "kind": "shared_repair",
        "id": request["id"],
        "record": evidence["record"],
        "affected": affected,
        "resume": resume,
        "previous": previous,
    }
    if previous and previous.get("retry"):
        data["task"]["retry"] = previous["retry"]
    if request.get("retry"):
        data["task"]["retry"] = deepcopy(request["retry"])
    set_state(data, stage, event)


def _plan(data, request, evidence):
    require(
        data["stage"] == "design", "template plan acceptance requires operator design"
    )
    proposed = request.get("templates")
    require(
        isinstance(proposed, dict) and proposed,
        "templates must describe the accepted mapping",
    )
    old = active_templates(data)
    covered = set()
    new = {}
    for key, spec in proposed.items():
        require(isinstance(spec, dict), "each template mapping must be an object")
        origins = spec.get("from", [])
        require(
            key not in data["templates"] or key in old,
            "retired template IDs cannot be reused",
        )
        require(
            isinstance(origins, list) and not (set(origins) - set(old)),
            "invalid template origin",
        )
        covered.update(origins)
        unchanged = key in old and origins == [key] and spec.get("unchanged") is True
        require(
            not spec.get("unchanged") or unchanged,
            "unchanged must refer to the same active template",
        )
        node = deepcopy(old[key]) if unchanged else new_template()
        if not unchanged:
            previous_tasks = [old[i]["task"] for i in origins if old[i]["task"]]
            if previous_tasks:
                require(
                    "task" in spec,
                    "repartition must explicitly transfer or retire affected tasks",
                )
                require(
                    spec["task"] is not None or request.get("reason") == "functional",
                    "performance/revert repartition must retain pending task association",
                )
            node["task"] = deepcopy(spec.get("task"))
            for old_task in previous_tasks:
                if old_task.get("retry") and node["task"]:
                    require(
                        node["task"].get("retry") == old_task["retry"],
                        "repartition must preserve unresolved retry counts",
                    )
        new[key] = node
    require(
        covered == set(old), "repartition must map every formerly active input range"
    )
    for key, node in data["templates"].items():
        if key not in new:
            node["active"] = False
    data["templates"].update(new)
    data["plan"] = evidence
    data["task"] = None
    set_state(data, "template_execution")


def transition_workflow(
    data,
    event,
    target_architecture=None,
    algorithm_family=None,
    implementation_language=None,
    *,
    template_id=None,
    request=None,
    evidence=None,
    root=None,
):
    """Pure state update. CLI supplies evidence only after running the event gate."""
    errors = validate_workflow(data)
    require(not errors, "; ".join(errors))
    result, request = deepcopy(data), deepcopy(request or {})
    node = selected_node(result, template_id)
    source = node["stage"]
    if template_id:
        require(
            event == "complete_evidence_invalid"
            or result["stage"] == "template_execution"
            or result["stage"] in {"validation", "complete"}
            and event
            in {
                *ROOT_CAUSES,
                "complete_evidence_invalid",
                "performance_review",
                "design_problem",
                "implementation_problem",
                "precision_problem",
                "interface_problem",
                "reference_problem",
                "template_repartition_required",
            },
            "operator shared work must finish before template dispatch",
        )
    if event != "implementation_language_selected":
        require(
            evidence is not None,
            "transition requires validated artifact/evidence references",
        )
    if target_architecture is not None:
        require(
            target_architecture == result["target_architecture"],
            "changing target product requires a new workflow",
        )
    if algorithm_family is not None:
        require(
            event == "interface_accepted" and algorithm_family in ALGORITHM_FAMILIES,
            "family selection belongs to interface acceptance",
        )
        result["algorithm_family"] = algorithm_family
    if implementation_language is not None:
        require(
            event == "implementation_language_selected",
            "language selection belongs to implementation",
        )

    if event == "implementation_language_selected":
        require(
            template_id and source == "implementation",
            "select language in the first template implementation",
        )
        require(
            request.get("confirmed") is True,
            "explicit user language selection is required",
        )
        require(
            implementation_language in IMPLEMENTATION_LANGUAGES,
            "implementation_language is required",
        )
        current = result.get("implementation_language", "catlass_cpp")
        require(
            current in {"pending", implementation_language},
            "implementation language is already selected",
        )
        result["implementation_language"] = implementation_language
    elif event in {"interface_problem", "reference_problem"}:
        require(
            result["stage"] != "complete" and source != "complete",
            "reopen complete evidence with its root cause in one event",
        )
        if node["task"] and node["task"].get("retry"):
            request["retry"] = node["task"]["retry"]
        _shared_problem(result, event, request, evidence)
    elif event == "interface_accepted":
        require(
            template_id is None and source == "interface",
            "interface acceptance is operator scoped",
        )
        require(
            request.get("confirmed") is True and algorithm_family is not None,
            "interface and family require user confirmation",
        )
        result["evidence"]["interface"] = evidence
        set_state(result, "reference")
    elif event == "reference_accepted":
        require(
            template_id is None and source == "reference",
            "reference acceptance is operator scoped",
        )
        require(
            request.get("confirmed") is True,
            "golden semantics and precision policy require user confirmation",
        )
        require(
            result["evidence"].get("interface"),
            "accept the interface before the reference",
        )
        result["evidence"]["reference"] = evidence
        task = result["task"]
        if task and task["kind"] == "shared_repair":
            affected = request.get("affected", task["affected"])
            require(
                set(affected) == set(task["affected"]),
                "shared repair cannot silently drop affected templates",
            )
            for key, stage in affected.items():
                require(
                    stage in {"design", "implementation", "validation"},
                    "invalid shared repair return stage",
                )
                branch = result["templates"][key]
                order = {
                    "design": 0,
                    "implementation": 1,
                    "validation": 2,
                    "optimization": 3,
                    "complete": 4,
                }
                earliest = min((stage, branch["stage"]), key=order.get)
                set_state(branch, earliest)
                branch["task"] = None  # obsolete comparisons stay in Markdown history
                branch["evidence"].pop("baseline", None)
                branch["evidence"].pop("shared_review", None)
            for key, branch in active_templates(result).items():
                if key not in affected:
                    # Preserve the original run receipt; record the separately reviewed non-impact evidence.
                    branch["evidence"]["shared_review"] = evidence
            result["task"] = task.get("previous")
            if request.get("repartition") and result["plan"] and not result["task"]:
                result["task"] = {
                    "kind": "repartition",
                    "id": task["id"],
                    "record": evidence["record"],
                    "affected": affected,
                    "previous": None,
                    "resume": {"stage": "template_execution", "issue_type": None},
                }
            if task["resume"]["stage"] == "design" or request.get("repartition"):
                set_state(result, "design")
            else:
                result["task"] = None
                set_state(
                    result,
                    "template_execution" if active_templates(result) else "design",
                )
        else:
            set_state(result, "design")
    elif event == "template_repartition_required":
        require(
            result["plan"] is not None and result["stage"] != "design",
            "repartition requires an effective plan; edit an existing draft in place",
        )
        require(
            result["stage"] != "complete" and source != "complete",
            "reopen complete evidence with repartition as root cause",
        )
        result["task"] = {
            "kind": "repartition",
            "id": request["id"],
            "record": evidence["record"],
            "affected": _affected(result, request),
            "resume": {"stage": result["stage"], "issue_type": result["issue_type"]},
            "previous": deepcopy(result["task"]),
        }
        set_state(result, "design")
    elif event == "template_repartition_cancelled":
        task = result["task"]
        require(
            template_id is None
            and source == "design"
            and task
            and task["kind"] == "repartition",
            "only an unaccepted repartition can be cancelled",
        )
        result["task"] = task.get("previous")
        set_state(result, task["resume"]["stage"], task["resume"]["issue_type"])
        for key in request.get("decision_required", []):
            require(
                key in task["affected"], "cancellation can only reroute affected tasks"
            )
            set_state(result["templates"][key], "optimization")
            set_state(result, "template_execution")
        if request.get("root_cause") in {"interface", "reference"}:
            _shared_problem(
                result, request["root_cause"] + "_problem", request, evidence
            )
    elif event == "template_plan_accepted":
        require(
            template_id is None and request.get("confirmed") is True,
            "plan review confirmation required",
        )
        _plan(result, request, evidence)
    elif event == "templates_completed":
        require(
            template_id is None and source == "template_execution",
            "completion collection is operator scoped",
        )
        require(
            all(
                n["stage"] == "complete" and n["task"] is None
                for n in active_templates(result).values()
            ),
            "every active template must be complete",
        )
        require(result["task"] is None, "pending operator task prevents collection")
        set_state(result, "validation")
    elif event == "complete_evidence_invalid":
        require(
            source == "complete", "complete_evidence_invalid requires a completed scope"
        )
        cause = request.get("root_cause")
        require(
            cause in {*ROOT_CAUSES, "interface", "reference", "repartition"},
            "explicit root cause is required",
        )
        if cause in {"interface", "reference"}:
            _shared_problem(result, cause + "_problem", request, evidence)
        elif cause == "repartition":
            result["task"] = {
                "kind": "repartition",
                "id": request["id"],
                "record": evidence["record"],
                "affected": _affected(result, request),
                "previous": result["task"],
                "resume": {"stage": "template_execution", "issue_type": None},
            }
            set_state(result, "design")
        elif (
            template_id is None
            and cause == "validation"
            and not request.get("affected")
        ):
            set_state(result, "validation")
        else:
            targets = (
                [template_id] if template_id else list(request.get("affected", {}))
            )
            require(targets, "template root cause requires explicit affected templates")
            for key in targets:
                require(key in active_templates(result), "unknown affected template")
                set_state(result["templates"][key], *ROOT_CAUSES[cause])
            if not (
                result["stage"] in {"interface", "reference", "design"}
                and result["task"]
            ):
                set_state(result, "template_execution")
    elif event == "performance_review" and template_id is None:
        affected = request.get("affected")
        require(
            source == "validation"
            and isinstance(affected, list)
            and affected
            and set(affected) <= active_templates(result).keys(),
            "whole performance handoff needs the failed templates of the current unified build",
        )
        for key in affected:
            branch = result["templates"][key]
            branch["evidence"].pop("baseline", None)
            branch["evidence"]["performance_review"] = evidence
            set_state(branch, "optimization")
        set_state(result, "template_execution")
    elif event == "validation_accepted" and template_id is None:
        require(
            source == "validation" and result["task"] is None,
            "whole acceptance requires operator validation",
        )
        result["evidence"]["completion"] = evidence
        set_state(result, "complete")
    elif event in TEMPLATE_ROUTES:
        require(template_id is not None, "template event requires --template-id")
        sources, target = TEMPLATE_ROUTES[event]
        require(
            source in sources,
            f"{event} is not valid from template {source}",
        )
        task = deepcopy(request.get("task", node["task"]))
        require(not task_errors(task), "; ".join(task_errors(task)))
        require(
            not node["task"] or node["task"]["kind"] != "stopped",
            "resume stopped optimization explicitly before a stage transition",
        )
        if event not in {
            "performance_candidate",
            "implementation_candidate",
            "optimization_revert",
            "validation_required",
        }:
            require(
                task == node["task"]
                or node["task"] is None
                and task
                and task["kind"] == "repair"
                and event
                in {"design_problem", "implementation_problem", "precision_problem"},
                "handoff cannot replace or clear a pending task; resolve it through the task decision gate",
            )
        if node["task"] and node["task"].get("retry") and task:
            require(
                task.get("retry") == node["task"]["retry"],
                "handoff must preserve unresolved retry counts",
            )
        if event in {"performance_candidate", "implementation_candidate"}:
            require(
                node["task"] is None and task and task["kind"] == "candidate",
                "one new candidate requires no pending task",
            )
        if event == "optimization_decision_required":
            require(
                task
                and task["kind"]
                in {"candidate", "supplement", "revert", "baseline_repair"},
                "a decision requires an existing optimization task",
            )
        if event == "optimization_revert":
            pending = node["task"] or {}
            if pending.get("candidate"):
                require(
                    task
                    and all(
                        task.get(k) == pending.get(k) for k in ("round", "candidate")
                    ),
                    "rollback must preserve the pending candidate and round",
                )
            require(
                task and task["kind"] == "revert",
                "rollback requires its baseline and round task",
            )
            require(
                request.get("changed") is True,
                "unchanged baseline must not create a restore round trip",
            )
        if event == "validation_required":
            require(
                task and task["kind"] == "supplement",
                "supplement requires the specified object and return task",
            )
            require(
                task["previous"] == node["task"],
                "supplement must return to the original pending task",
            )
        if event == "candidate_failed":
            require(
                node["task"]
                and task
                and (task["kind"] == "candidate" or task.get("candidate")),
                "only a registered candidate can fail",
            )
        if event == "performance_review" and source == "implementation":
            require(
                task and task["kind"] == "revert",
                "04 to 06 is only for verified baseline restoration",
            )
        if event == "validation_accepted":
            require(
                node["task"] is None and task is None,
                "close candidate and rollback decisions before completing a template",
            )
        if event == "implementation_accepted":
            require(
                result.get("implementation_language", "catlass_cpp") != "pending",
                "select implementation language first",
            )
        if event == "performance_review" and task and task["kind"] == "supplement":
            task = task["previous"]
        if task and task["kind"] == "repair" and event == "implementation_accepted":
            task = None
        node["task"] = task
        node["evidence"]["completion" if event == "validation_accepted" else event] = (
            evidence
        )
        set_state(node, *target)
        set_state(result, "template_execution")
    else:
        raise TransitionError(f"unregistered event: {event}")
    errors = validate_workflow(result)
    require(not errors, "; ".join(errors))
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workflow", required=True, type=Path)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--event")
    action.add_argument("--recover", action="store_true")
    action.add_argument("--update-task", action="store_true")
    parser.add_argument("--template-id")
    parser.add_argument(
        "--request", type=Path, help="JSON event inputs, evidence record and bindings"
    )
    parser.add_argument("--target-architecture", choices=tuple(TARGET_ARCHITECTURES))
    parser.add_argument("--algorithm-family", choices=ALGORITHM_FAMILIES)
    parser.add_argument("--implementation-language", choices=IMPLEMENTATION_LANGUAGES)
    args = parser.parse_args()
    root = args.workflow.resolve().parent.parent
    try:
        if args.recover:
            recover_files(root)
            require(
                not validate_workflow(read_json(args.workflow)),
                "recovered state is invalid",
            )
            print("PASS: recovered transaction; resume from the read-back state")
            return 0
        require(
            not (root / "docs/.workflow-transaction.json").exists(),
            "unfinished transaction: use --recover",
        )
        original_hash = digest(args.workflow)
        data = read_json(args.workflow)
        request = read_json(args.request) if args.request else {}
        from workflow_gates import check_event, update_task

        if args.update_task:
            updated = update_task(root, data, args.template_id, request)
            changes = {}
        else:
            evidence, changes = check_event(
                root, data, args.event, args.template_id, request
            )
            updated = transition_workflow(
                data,
                args.event,
                args.target_architecture,
                args.algorithm_family,
                args.implementation_language,
                template_id=args.template_id,
                request=request,
                evidence=evidence,
                root=root,
            )
        from stage_records import archive_records, current_record

        expected = {args.workflow.resolve().relative_to(root).as_posix(): original_hash}
        if not args.update_task or any(
            request.get(key) for key in ("decision", "baseline", "next_round")
        ):
            archive_request = dict(request)
            if request.get("next_round"):
                archive_request["record"] = current_record(data, args.template_id)
            updated, changes = archive_records(
                root,
                data,
                updated,
                archive_request,
                changes,
                expected=expected,
                scope=args.template_id or "operator",
            )
        changes[args.workflow.resolve().relative_to(root).as_posix()] = (
            json.dumps(updated, ensure_ascii=False, indent=2) + "\n"
        )
        commit_files(
            root,
            changes,
            expected,
        )
        print("PASS: scoped workflow update committed")
        return 0
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"FAIL\n- {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
