# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

"""Single schema for operator scheduling and independent template progress.

Only routing, pending tasks and evidence references belong here. Designs,
candidate pools and experimental history stay in their Markdown records.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

ALGORITHM_FAMILIES = (
    "general",
    "linear_attention",
    "block_sparse_attention",
    "sparse_flash_mla",
    "block_sparse_attention_grad",
    "flash_attention_grad",
    "flash_attention",
)
TARGET_ARCHITECTURES = {
    "atlas_a2_a3": "Atlas A2系列产品、Atlas A3系列产品",
    "ascend950": "Ascend 950PR&950DT系列产品",
}
IMPLEMENTATION_LANGUAGES = ("catlass_cpp", "catlass_dsl")
AUTO_RETRY_LIMIT = 2
OPERATOR_STATES = {
    ("interface", None),
    ("interface", "interface_problem"),
    ("reference", None),
    ("reference", "reference_problem"),
    ("design", None),
    ("template_execution", None),
    ("validation", None),
    ("complete", None),
}
TEMPLATE_STATES = {
    ("design", None),
    ("design", "design_problem"),
    ("design", "performance_optimize"),
    ("implementation", None),
    ("implementation", "implementation_problem"),
    ("implementation", "precision_debug"),
    ("validation", None),
    ("optimization", None),
    ("complete", None),
}
TASK_KINDS = {
    "candidate",
    "revert",
    "supplement",
    "baseline_repair",
    "repair",
    "repartition",
    "shared_repair",
    "stopped",
}
NODE_FIELDS = {"stage", "issue_type", "task", "evidence"}
WORKFLOW_FIELDS = NODE_FIELDS | {
    "schema_version",
    "algorithm_family",
    "target_architecture",
    "implementation_language",
    "templates",
    "plan",
}
TEMPLATE_FIELDS = NODE_FIELDS | {"active"}
TASK_FIELDS = {
    "kind",
    "record",
    "id",
    "round",
    "candidate",
    "object",
    "missing",
    "affected",
    "resume",
    "previous",
    "retry",
    "reason",
}
TEMPLATE_ID = re.compile(r"T[0-9]{2,}")


def new_workflow(
    architecture: str, family: str = "general", *, schema_version: int = 2
) -> dict:
    return {
        "schema_version": schema_version,
        "algorithm_family": family,
        "target_architecture": architecture,
        "implementation_language": "pending",
        "stage": "interface",
        "issue_type": None,
        "task": None,
        "evidence": {},
        "plan": None,
        "templates": {},
    }


def new_template() -> dict:
    return {
        "active": True,
        "stage": "design",
        "issue_type": None,
        "task": None,
        "evidence": {},
    }


def active_templates(data: dict) -> dict:
    return {key: value for key, value in data["templates"].items() if value["active"]}


def selected_node(data: dict, template_id: str | None = None) -> dict:
    if template_id is None:
        return data
    if template_id not in active_templates(data):
        raise ValueError(f"unknown or retired template: {template_id}")
    return data["templates"][template_id]


def _state_errors(node: dict, states: set, label: str) -> list[str]:
    stage, issue = node.get("stage"), node.get("issue_type")
    if not isinstance(stage, str) or not (issue is None or isinstance(issue, str)):
        return [f"{label}: invalid stage/issue_type types"]
    return (
        []
        if (stage, issue) in states
        else [f"{label}: unregistered state {stage}/{issue}"]
    )


def task_errors(task: object, label: str = "task") -> list[str]:
    if task is None:
        return []
    if not isinstance(task, dict):
        return [f"{label}: must be an object or null"]
    errors = []
    if set(task) - TASK_FIELDS:
        errors.append(f"{label}: unsupported task fields")
    kind = task.get("kind")
    if not isinstance(kind, str) or kind not in TASK_KINDS:
        errors.append(f"{label}: unregistered task kind")
    for key in ("id", "record"):
        if not isinstance(task.get(key), str) or not task[key].strip():
            errors.append(f"{label}: {key} must be a non-empty string")
    if kind in ("candidate", "revert", "supplement") and (
        not isinstance(task.get("round"), str) or not task["round"]
    ):
        errors.append(f"{label}: optimization task requires its original round")
    if task.get("kind") == "candidate" and (
        not isinstance(task.get("candidate"), str) or not task["candidate"]
    ):
        errors.append(f"{label}: candidate task requires a candidate ID")
    if kind in ("shared_repair", "repartition"):
        affected, resume = task.get("affected"), task.get("resume")
        if not isinstance(affected, dict) or any(
            not TEMPLATE_ID.fullmatch(k)
            or v not in ("design", "implementation", "validation")
            for k, v in affected.items()
        ):
            errors.append(
                f"{label}: shared task requires affected template return stages"
            )
        if not isinstance(resume, dict) or set(resume) != {"stage", "issue_type"}:
            errors.append(f"{label}: shared task requires its original return state")
        else:
            errors.extend(_state_errors(resume, OPERATOR_STATES, label + ".resume"))
    if kind in ("shared_repair", "repartition", "baseline_repair"):
        if "previous" not in task:
            errors.append(f"{label}: preserve the previous task, including null")
        else:
            errors.extend(task_errors(task["previous"], label + ".previous"))
    if task.get("kind") == "supplement":
        obj = task.get("object")
        if not isinstance(obj, dict) or obj.get("role") not in (
            "baseline",
            "candidate",
            "restored",
        ):
            errors.append(f"{label}: supplement requires an explicit object role")
        elif not all(obj.get(key) for key in ("design", "source", "build")):
            errors.append(
                f"{label}: supplement requires design/source/build identities"
            )
        if (
            not isinstance(task.get("missing"), list)
            or not task["missing"]
            or any(item not in ("V1", "V2") for item in task["missing"])
        ):
            errors.append(f"{label}: supplement requires missing evidence items")
        if task.get("previous") is not None and not isinstance(task["previous"], dict):
            errors.append(f"{label}: supplement requires the original return task")
        elif "previous" not in task:
            errors.append(
                f"{label}: supplement must preserve the original return task, including null"
            )
        elif task.get("previous"):
            errors.extend(task_errors(task["previous"], label + ".previous"))
    retry = task.get("retry")
    if retry is not None:
        if not isinstance(retry, dict) or set(retry) != {
            "problem",
            "used",
            "last_result",
        }:
            errors.append(
                f"{label}: retry must identify problem, used rounds and last_result"
            )
        elif (
            not retry["problem"]
            or not retry["last_result"]
            or type(retry["used"]) is not int
            or not 0 <= retry["used"] <= AUTO_RETRY_LIMIT
        ):
            errors.append(f"{label}: retry permits at most two automatic repair rounds")
    return errors


def receipt_errors(receipt: object, label: str) -> list[str]:
    if not isinstance(receipt, dict) or set(receipt) != {
        "record",
        "files",
    }:
        return [f"{label}: evidence must contain record and file fingerprints"]
    files = receipt["files"]
    if (
        not isinstance(receipt["record"], str)
        or not isinstance(files, dict)
        or not files
        or receipt["record"] not in files
    ):
        return [f"{label}: evidence record must be among the bound files"]
    if any(
        not isinstance(p, str)
        or not isinstance(h, str)
        or not re.fullmatch(r"[0-9a-f]{64}", h)
        for p, h in files.items()
    ):
        return [f"{label}: invalid file fingerprint"]
    return []


def validate_workflow(data: object) -> list[str]:
    if not isinstance(data, dict):
        return ["workflow JSON must be an object"]
    errors = []
    required = WORKFLOW_FIELDS - {"implementation_language"}
    if required - data.keys():
        errors.append(
            "workflow v2 fields missing; migrate from verified artifacts, do not infer template progress"
        )
    if data.keys() - WORKFLOW_FIELDS:
        errors.append("workflow contains unsupported fields")
    if data.get("schema_version") != 2:
        errors.append(
            "schema_version must be 2; legacy single-stage state is not a template plan"
        )
    if data.get("algorithm_family") not in ALGORITHM_FAMILIES:
        errors.append("algorithm_family must be a registered CATLASS family")
    if data.get("target_architecture") not in tuple(TARGET_ARCHITECTURES):
        errors.append("a confirmed target_architecture is required at initialization")
    errors.extend(_state_errors(data, OPERATOR_STATES, "operator"))
    language = data.get("implementation_language", "catlass_cpp")
    if language not in ("pending", *IMPLEMENTATION_LANGUAGES):
        errors.append("unsupported implementation_language")
    if language == "catlass_dsl" and data.get("target_architecture") != "ascend950":
        errors.append("catlass_dsl only supports ascend950")
    templates = data.get("templates")
    if not isinstance(templates, dict):
        return errors + ["templates must be an object keyed by template ID"]
    for label, node in [("operator", data), *templates.items()]:
        if not isinstance(node, dict):
            errors.append(f"{label}: state must be an object")
            continue
        if label != "operator":
            if not isinstance(label, str) or not TEMPLATE_ID.fullmatch(label):
                errors.append(f"invalid template ID: {label}")
            if set(node) != TEMPLATE_FIELDS:
                errors.append(f"{label}: invalid template fields")
            if type(node.get("active")) is not bool:
                errors.append(f"{label}: active must be boolean")
            errors.extend(_state_errors(node, TEMPLATE_STATES, label))
            if isinstance(node.get("task"), dict) and node["task"].get("kind") in (
                "shared_repair",
                "repartition",
            ):
                errors.append(f"{label}: shared tasks belong to the operator scope")
            if (
                node.get("stage") in ("validation", "optimization", "complete")
                and language == "pending"
            ):
                errors.append(f"{label}: implementation_language must be selected")
        errors.extend(task_errors(node.get("task"), f"{label}.task"))
        evidence = node.get("evidence")
        if not isinstance(evidence, dict):
            errors.append(f"{label}: evidence must be an object")
        else:
            for key, receipt in evidence.items():
                errors.extend(receipt_errors(receipt, f"{label}.{key}"))
        if node.get("stage") == "complete" and (
            node.get("task")
            or not isinstance(evidence, dict)
            or not evidence.get("completion")
        ):
            errors.append(
                f"{label}: complete requires completion evidence and no pending task"
            )
    plan = data.get("plan")
    if plan is not None:
        errors.extend(receipt_errors(plan, "plan"))
    # fmt: off
    active = {
        k: v
        for k, v in templates.items()
        if isinstance(v, dict) and v.get("active")
    }
    # fmt: on
    if data.get("stage") in ("template_execution", "validation", "complete") and (
        not active or plan is None
    ):
        errors.append(
            "branch scheduling requires an accepted plan and active templates"
        )
    if data.get("stage") in ("validation", "complete") and (
        data.get("task")
        or any(n.get("stage") != "complete" or n.get("task") for n in active.values())
    ):
        errors.append(
            "operator acceptance requires every active template closed and no pending tasks"
        )
    return errors


def _resume_section(text: str, title: str) -> str:
    """Select an unambiguous heading from this snapshot, ignoring fenced examples."""
    # Mask examples so heading positions still index the original Markdown.
    outline = re.sub(
        r"(?ms)^ {0,3}(`{3,}|~{3,})[^\n]*\n.*?^ {0,3}\1[ \t]*\r?$",
        lambda m: " " * len(m[0]),
        text,
    )
    headers = list(re.finditer(r"(?m)^(#{1,6})[ \t]+(.+)$", outline))
    matches = [h for h in headers if h[2].strip() == title]
    if len(matches) != 1:
        raise ValueError(f"cannot locate a unique heading: {title}")
    start = matches[0]
    end = next(
        (
            h.start()
            for h in headers
            if h.start() > start.start() and len(h[1]) <= len(start[1])
        ),
        len(text),
    )
    content_start = start.end()
    return text[content_start:end].strip()


def design_anchors(cell: str) -> list[str]:
    return list(
        dict.fromkeys(m.strip() for m in re.findall(r"设计#([^`;；\n|]+)", cell))
    )


def _preview(text: str, limit: int = 2000) -> str:
    return (
        text if len(text) <= limit else text[:limit] + "\n仅显示开头，请补查所需原文。"
    )


def resume_context(
    workflow: dict, root: Path, template_id: str, *, entry_only: bool = False
) -> str:
    """Show the selected route. Only recovery expands its current evidence."""
    from workflow_io import project_path, tables, visible

    operator = template_id == "operator"
    node = selected_node(workflow, None if operator else template_id)
    from stage_records import current_record

    current = current_record(workflow, None if operator else template_id)
    if not operator and workflow["stage"] != "template_execution":
        raise ValueError("resume the operator task before scheduling a template")
    plan = [
        f"{template_id} {node['stage']} / {node['issue_type'] or 'null'}",
        (
            f"架构 {workflow['target_architecture']}，家族 {workflow['algorithm_family']}"
            f"，语言 {workflow.get('implementation_language', 'catlass_cpp')}。"
        ),
    ]
    if current:
        plan.append(current)
        if not project_path(root, current).is_file():
            plan.append(
                "当前工作记录缺失；仅按本作用域任务和证据中的显式引用核对旧记录，补齐工作稿后继续。"
            )
    if operator and node["stage"] == "template_execution":
        for key, branch in active_templates(workflow).items():
            task = branch["task"] or {}
            retry = task.get("retry") or {}
            status = task.get("kind", "")
            if retry.get("used") == AUTO_RETRY_LIMIT:
                status += " 等待用户决定"
            plan.append(
                f"{key} {branch['stage']} / {branch['issue_type'] or 'null'} {status}".rstrip()
            )
    task = node.get("task") or {}
    if task:
        plan.append(_preview(json.dumps(task, ensure_ascii=False)))
    retry = task.get("retry")
    if retry:
        remaining = AUTO_RETRY_LIMIT - retry["used"]
        plan.append(f"本问题剩余自动修复重试 {remaining} 轮。")
        if not remaining:
            return "\n".join(plan + ["向用户报告最后结果并等待决定。"])
    keys = {
        "reference": ("interface",),
        "design": ("reference",),
        "implementation": ("design_accepted",),
        "validation": ("implementation_accepted",),
        "optimization": ("candidate_failed", "performance_review", "baseline"),
        "complete": ("completion",),
    }.get(node["stage"], ())
    if operator and node["stage"] == "validation":
        for key, branch in active_templates(workflow).items():
            proof = branch["evidence"].get("completion")
            if proof:
                plan.append(f"{key}: {proof['record']}")
    from stage_records import legacy_record, record_pattern
    from workflow_io import artifact_digest, record_text

    task_record = task.get("record")
    task_path = (task_record or "").partition("#")[0]
    task_in_scope = task_path == current or any(
        re.fullmatch(
            record_pattern(stage, None if operator else template_id), task_path
        )
        or legacy_record(task_path, stage, None if operator else template_id)
        for stage in ("design", "implementation", "validation", "optimization")
    )
    refs = [task_record] if task_in_scope and node["stage"] != "implementation" else []
    if node["stage"] not in {"design", "implementation"}:
        refs.append(current)
    for key in keys:
        proof = node["evidence"].get(key)
        if not proof:
            continue
        ref = proof["record"]
        if key == "candidate_failed" and not task.get("candidate"):
            continue
        try:
            if artifact_digest(root, ref) != proof["files"][ref]:
                plan.append(f"{key}: {ref} 引用内容已变，请复核绑定。")
                continue
            if key == "candidate_failed":
                failure = record_text(root, ref)
                if not all(
                    v in failure for v in (task["candidate"], task.get("round", ""))
                ):
                    continue
        except (ValueError, OSError):
            plan.append(f"{key}: {ref} 无法定位，请核对原件。")
            continue
        plan.append(f"{key}: {ref}")
        if key in {
            "candidate_failed",
            "performance_review",
            "implementation_accepted",
        }:
            refs.append(ref)
    if entry_only:
        return "\n".join(plan)
    if node["stage"] == "design":
        # A whole-document review reads the current design once at its path.
        # A targeted repair can use a uniquely named section directly.
        path, _, title = (task.get("record") or "").partition("#")
        from stage_records import record_pattern

        if title and (
            path == current
            or any(
                re.fullmatch(
                    record_pattern(stage, None if operator else template_id), path
                )
                for stage in ("implementation", "validation", "optimization")
            )
        ):
            try:
                excerpt = _resume_section(
                    visible(project_path(root, path).read_text(encoding="utf-8")),
                    title,
                )
                if len(excerpt) <= 2000:
                    plan.append(excerpt)
                else:
                    plan.append("按任务引用读取完整小节。")
            except (OSError, ValueError):
                plan.append("小节缺失或标题不唯一，请核对任务引用。")
        return "\n".join(plan)
    for ref in dict.fromkeys(filter(None, refs)):
        try:
            if project_path(root, ref).is_file():
                text = record_text(root, ref)
                preview = _preview(text)
                if node["stage"] == "optimization" and ref == current and not task:
                    from workflow_io import load_tool

                    opt = load_tool("catlass-op-perf-tune", "validate_optimization")
                    hint = opt.selected_handoff(
                        root,
                        template_id,
                        text,
                        preview,
                        node["evidence"].get("baseline"),
                    )
                    if hint:
                        preview += "\n" + hint
                plan.append(ref + "\n" + preview)
        except (ValueError, OSError):
            plan.append(f"{ref} 无法唯一定位，请核对原件。")
    if node["stage"] != "implementation" or operator:
        return "\n".join(plan)
    if workflow["stage"] != "template_execution":
        raise ValueError("resume the operator task before scheduling a template")
    node = selected_node(workflow, template_id)
    if node["stage"] not in {"design", "implementation"}:
        raise ValueError("--resume applies to template design and implementation")
    task = node["task"] or {}
    fields = (
        "kind",
        "id",
        "round",
        "candidate",
        "retry",
        "record",
        "reason",
        "object",
        "missing",
    )
    identity = {key: task[key] for key in fields if key in task}
    lines = plan or [
        f"{template_id} {node['stage']} / {node['issue_type'] or 'null'}",
        _preview(json.dumps(identity, ensure_ascii=False)),
    ]
    if not plan and (retry := task.get("retry")):
        remaining = AUTO_RETRY_LIMIT - retry["used"]
        lines.append(f"本问题剩余自动修复重试 {remaining} 轮。")
        if not remaining:
            return "\n".join(lines + ["现在向用户报告最后结果并等待决定。"])
    if node["stage"] == "design":
        record, _, anchor = task.get("record", "").partition("#")
        if anchor and record in {
            f"docs/{folder}/{template_id}.md"
            for folder in ("design", "optimization", "validation")
        }:
            try:
                text = visible(project_path(root, record).read_text(encoding="utf-8"))
                excerpt = _resume_section(text, anchor)
                lines.extend([task["record"], _preview(excerpt)])
            except (OSError, ValueError):
                lines.append("引用缺失或章节无法唯一定位，请按任务和版本核对原记录。")
        return "\n".join(lines)
    record = current
    if not project_path(root, record).is_file():
        explicit = [
            task.get("record"),
            *(proof["record"] for proof in node["evidence"].values()),
        ]
        legacy = next(
            (
                name
                for name in explicit
                if name
                and legacy_record(name, "implementation", template_id)
                and project_path(root, name).is_file()
            ),
            None,
        )
        if legacy:
            record = legacy
    bound = task.get("record", "").split("#", 1)
    if bound[0] == record and len(bound) == 2:
        record = task["record"]
    design = f"docs/design/{template_id}.md"
    try:
        text = visible(project_path(root, record).read_text(encoding="utf-8"))
        _, _, bound_heading = record.partition("#")
        if bound_heading:
            text = _resume_section(text, bound_heading)
        heading = "04 快速精度验证"
        table = text if bound_heading == heading else _resume_section(text, heading)
        pending = []
        for headers, rows in tables(table):
            if not {"Stage", "结论", "证据"} <= set(headers):
                continue
            for row in rows:
                if len(row) == len(headers) and row[headers.index("结论")].startswith(
                    "待执行："
                ):
                    pending.append(dict(zip(headers, row)))
        if len(pending) != 1:
            return "\n".join(
                lines + [record, _preview(table), "按原记录核对当前切片和实际版本。"]
            )
        active = pending[0]
        lines.extend(
            [
                record,
                f"{active['Stage']} 下一动作（保留原用例 ID 和输入）：{_preview(active['结论'].removeprefix('待执行：'), 350)}",
                " | ".join(
                    f"{key}={_preview(value, 350)}"
                    for key, value in active.items()
                    if key not in {"Stage", "结论"}
                ),
            ]
        )
        anchors = design_anchors(active["证据"])
        if not anchors:
            return "\n".join(lines + [f"按当前切片查阅 {design} 的设计和直接依赖。"])
        expected = (
            node["evidence"].get("design_accepted", {}).get("files", {}).get(design)
        )
        source = project_path(root, design).read_bytes()
        if hashlib.sha256(source).hexdigest() != expected:
            return "\n".join(lines + ["设计绑定已变或缺失，请按影响范围复核。"])
        design_text = visible(source.decode("utf-8"))
        lines.append(
            "按当前切片的设计预期修改。下游尚未接入时，在局部链路的导出或归还处结束；接入时保留已验上游，仅替换原末端。以下为已绑定设计原文。"
        )
        stage_id = active["Stage"].split("/")[-1]
        stage_heading = re.search(
            rf"(?m)^### ({re.escape(stage_id)}\b[^\n]*)$", design_text
        )
        if stage_heading:
            body = _resume_section(design_text, stage_heading[1].strip())
            frozen = re.search(r"(?m)^切片核对[：:].+$", body)
            if frozen and stage_heading[1].strip() not in anchors[:5]:
                lines.append(frozen[0])
        for anchor in anchors[:5]:
            try:
                excerpt = _resume_section(design_text, anchor)
            except ValueError:
                lines.append(f"需到设计原文定位：{anchor}")
                continue
            lines.extend([design + "#" + anchor, _preview(excerpt, 1200)])
        if len(anchors) > 5:
            lines.append("其余设计引用见原记录。")
        if "设计预期" in active:
            from workflow_io import filled, load_tool

            report = active.get("实测记录", "")
            if filled(report) and project_path(root, report).is_file():
                try:
                    load_tool(
                        "catlass-op-develop", "validate_implementation"
                    ).check_stage_design(
                        root,
                        workflow,
                        template_id,
                        f"## {heading}\n{table}",
                        stage=active["Stage"],
                    )
                except (OSError, ValueError) as exc:
                    lines.append(f"当前切片设计核对未通过：{exc}")
                else:
                    lines.append(
                        "当前切片设计核对通过。该输入已符合已验收预期；快速精度通过后继续本行待办。"
                    )
            else:
                lines.append(
                    f"实测到齐后运行 04 校验命令 --stage {active['Stage']} 核对当前切片。"
                )
    except (ValueError, OSError):
        lines.append(f"请在 {record} 按任务和绑定定位本轮记录，缺失时核对工程原文。")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workflow", required=True, type=Path)
    route = parser.add_mutually_exclusive_group()
    route.add_argument(
        "--enter",
        metavar="SCOPE",
        help="show stage, task and evidence paths for operator or template ID",
    )
    route.add_argument(
        "--resume",
        metavar="SCOPE",
        help="show the current work record and evidence for a template or operator",
    )
    parser.add_argument(
        "--sampling-request",
        type=Path,
        help="check actual V1 bindings when entering/resuming 05 performance sampling",
    )
    args = parser.parse_args()
    try:
        from workflow_io import read_json

        workflow = read_json(args.workflow)
        errors = validate_workflow(workflow)
        scope = args.enter or args.resume
        if args.sampling_request and not scope:
            raise ValueError(
                "--sampling-request requires a selected --enter or --resume scope"
            )
        if scope and not errors:
            print(
                resume_context(
                    workflow,
                    args.workflow.resolve().parent.parent,
                    scope,
                    entry_only=bool(args.enter or args.sampling_request),
                )
            )
            if args.sampling_request:
                from workflow_io import load_tool

                validator = load_tool("catlass-op-test", "validate_validation")
                template_id = None if scope == "operator" else scope
                selected_node(workflow, template_id)
                from stage_records import current_record

                current = current_record(workflow, template_id)
                request = read_json(args.sampling_request)
                record = request.get("v1_record") or (
                    current
                    if current
                    and (args.workflow.resolve().parent.parent / current).is_file()
                    else request.get("record") or current
                )
                if not record:
                    raise ValueError("select the source V1 batch")
                try:
                    validator.sampling_check(
                        args.workflow.resolve().parent.parent,
                        workflow,
                        template_id,
                        record,
                        request,
                        capture=False,
                    )
                except validator.V1Required as exc:
                    print(
                        f"采样前校验：{exc}。暂停 V2。下一动作：对 {scope} 的当前构建运行正式 V1，结果写入 {current or record}。"
                    )
                    return 1
                print(
                    f"采样前校验：{record} 中的正式 V1 与实际绑定一致。下一动作：对 {scope} 的当前构建执行正式 V2。"
                )
            return 0
    except (OSError, ValueError) as exc:
        errors = [str(exc)]
    print(
        "FAIL\n- " + "\n- ".join(errors) if errors else "PASS: workflow state is valid"
    )
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
