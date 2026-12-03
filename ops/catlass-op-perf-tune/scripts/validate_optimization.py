# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

"""Check optimization handoff identity and candidate decisions without duplicating 05."""

import re
import sys
from pathlib import Path

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "catlass-op-interface/scripts")
)
from validate_workflow import selected_node, task_errors
from workflow_io import (
    evidence_table,
    filled,
    load_tool,
    project_path,
    section,
    tables,
    verify_receipt,
)

STATES = {"active", "deferred", "selected", "accepted", "rejected"}


def risk_rows(text, candidate):
    headers, rows, ix = evidence_table(
        section(text, "候选风险交接"),
        (
            r"^候选 ID$",
            r"^风险项$",
            r"^GM 增量公式$",
            r"^相关 shape 与增量字节$",
            r"^告知凭据$",
        ),
    )
    return [
        [row[i] for i in ix]
        for row in rows
        if len(row) == len(headers) and row[ix[0]] == candidate
    ]


def risk_errors(text, candidate):
    selected = risk_rows(text, candidate)
    if len(selected) != 1:
        return ["risk handoff must identify exactly one row for this candidate"]
    _, flags, formula, sizes, notice = selected[0]
    if flags == "无":
        return (
            []
            if all(v in {"无", "不适用", "0 B", "—"} for v in (formula, sizes, notice))
            else ["no-risk row contradicts its other fields"]
        )
    risks = set(re.split(r"[、,，/\s]+", flags.strip()))
    errors = []
    if not risks or risks - {"精度", "确定性", "bit", "GM"}:
        errors.append("name each applicable risk: 精度、确定性、bit、GM")
    if (
        not filled(notice)
        or re.search(r"尚未|未告知|待告知|待发送|未发送|未通知|无需告知", notice)
        or re.fullmatch(
            r"(?:已|已经)?(?:向用户)?(?:告知|通知|发送|说明|沟通)(?:用户)?[。！]?",
            notice,
        )
        or notice in {"无", "不适用", "已告知", "已通知", "是", "—", "N/A"}
    ):
        errors.append("notify the user before handoff and cite that communication")
    if "GM" in risks:
        if not filled(formula) or not re.search(
            r"(?:[\w)]+\s*[*×+/−-]\s*[\w(]+|\d+\s*(?:B|字节))", formula
        ):
            errors.append("GM growth needs its increment formula")
        cases = re.split(r"[；;]", sizes)
        for case in cases:
            shape, sep, size = case.rpartition("→")
            if not (
                sep
                and re.search(r"\d", shape)
                and re.fullmatch(r"\s*[1-9]\d*\s*(?:B|字节)\s*", size)
            ):
                errors.append(
                    "give each affected shape and its positive GM increase in bytes"
                )
                break
    elif formula not in {"无", "不适用", "—", "0 B"} or sizes not in {
        "无",
        "不适用",
        "—",
        "0 B",
    }:
        errors.append("GM growth must be declared when an increase is recorded")
    return errors


def workspace_check(root, api, record, candidate):
    """A notification covers the risk, never an increase beyond the interface limit."""
    rows = risk_rows(record, candidate)
    if not rows or "GM" not in rows[0][1]:
        return ""
    cap = load_tool("catlass-op-interface", "validate_interface").workspace_limit(
        project_path(root, api).read_text(encoding="utf-8")
    )
    if cap is None:
        return ""
    for headers, entries in tables(section(record, "候选风险交接")):
        if "候选 ID" in headers and "峰值总量（B）" in headers:
            for row in entries:
                if (
                    len(row) == len(headers)
                    and row[headers.index("候选 ID")] == candidate
                ):
                    value = row[headers.index("峰值总量（B）")]
                    if re.fullmatch(r"\d+", value):
                        total = int(value)
                        if total <= cap:
                            return ""
                        return f"峰值 {total} B 超过用户上限 {cap} B，当前候选不可执行。有上限内的方案则直接改选；若这是最后一个可行方向，下一动作是询问用户是否调整上限，等待答复。"
    return f"补录受影响输入范围的 workspace 峰值总量（B），与已确认上限 {cap} B 比较后交接。"


def candidate_rows(pool):
    rows = []
    for headers, candidates in tables(section(pool, "候选池")):
        if all(h in headers for h in ("ID", "状态", "资源代价与风险")):
            rows.extend(
                dict(zip(headers, row))
                for row in candidates
                if len(row) == len(headers)
            )
    return rows


CANDIDATE_ROUTES = (
    "performance_candidate",
    "implementation_candidate",
    "template_repartition_required",
)


def recorded_handoff(text, candidate):
    """Read the selected candidate's exit from this round when already decided."""
    prefix = rf"(?m)^准出结论与下一阶段[：:]\s*{re.escape(candidate)}[ \t]+"
    return re.findall(prefix + r"(\w+)[ \t]*$", text)


def selected_handoff(root, template_id, record, preview, baseline):
    """Return only the current selection, the applicable rule and its possible exits."""
    risk = section(record, "候选风险交接").strip()
    pool = project_path(root, f"docs/optimization/{template_id}/candidates.md")
    if not pool.is_file():
        return "核对当前模板候选池。" if risk else ""
    rows = [
        row
        for row in candidate_rows(pool.read_text(encoding="utf-8"))
        if row["状态"] == "selected"
    ]
    if len(rows) != 1:
        return "按当前候选池核对唯一选定项。" if risk else ""
    item = rows[0]
    lines = [
        f"候选池 selected：{item['ID']}，{item.get('优化方案', '')} {item['资源代价与风险']}"
    ]
    if risk not in preview:
        lines.extend(" | ".join(row)[:800] for row in risk_rows(record, item["ID"])[:1])
    if not baseline or verify_receipt(root, baseline):
        lines.append("核对 baseline 及实际绑定后再交接。")
        return "\n".join(lines)
    lines.append("baseline 记录和实际依赖已核对。")
    limit_error = workspace_check(root, "docs/api.md", record, item["ID"])
    if limit_error:
        return "\n".join(lines + [limit_error])
    errors = risk_errors(record, item["ID"])
    skill = Path(__file__).resolve().parents[1]
    if errors:
        lines.extend(errors)
        lines.append(
            section(
                (skill / "references/optimization_guide.md").read_text(
                    encoding="utf-8"
                ),
                "候选交接",
            )
        )
    else:
        _, risk_flags, _, _, notice = risk_rows(record, item["ID"])[0]
        if risk_flags == "无":
            lines.append(f"{item['ID']} 无风险告知项。")
        else:
            lines.append(
                f"{item['ID']} 的 {risk_flags} 风险已告知用户，凭据：{notice}。复用该消息。"
            )
        lines.append(
            "下一动作：用下表对应的转移事件（--event）交接本候选。若用户对该方案另有审批要求，先核对审批。"
        )
        routes = section((skill / "SKILL.md").read_text(encoding="utf-8"), "准出路由")
        saved = recorded_handoff(record, item["ID"])
        if not saved or len(saved) == 1 and saved[0] in CANDIDATE_ROUTES:
            events = saved or CANDIDATE_ROUTES
            lines.extend(
                row
                for row in routes.splitlines()
                if any(f"`{event}`" in row for event in events)
            )
        else:
            lines.append("本轮候选的准出记录不唯一或事件无效，请先核对原记录。")
    return "\n".join(lines)


def validate(text, workflow, template_id, event, task=None, *, pool=None):
    errors = task_errors(task)
    node = selected_node(workflow, template_id)
    if node["stage"] != "optimization":
        errors.append("candidate decisions belong to template optimization")
    if template_id not in text:
        errors.append("optimization record must identify the current template")
    if not task:
        return errors + ["handoff/decision requires its original task"]
    for key in ("round", "candidate"):
        if task.get(key) and str(task[key]) not in text:
            errors.append(f"optimization record missing task {key}")
    if event in {"performance_candidate", "implementation_candidate"}:
        rows = candidate_rows(text if pool is None else pool)
        if not rows:
            return errors + ["candidate pool is missing"]
        if any(r["状态"] not in STATES for r in rows):
            errors.append("unregistered candidate status")
        selected = [r for r in rows if r["状态"] == "selected"]
        if len(selected) != 1 or selected[0]["ID"] != task.get("candidate"):
            errors.append("select exactly the candidate registered for this round")
        elif not all(filled(v) for v in selected[0].values()):
            errors.append("selected candidate requires gain basis, cost and risk")
        if pool is not None:
            candidate = task.get("candidate")
            if isinstance(candidate, str):
                saved = recorded_handoff(text, candidate)
                if saved and saved != [event]:
                    errors.append(
                        "requested handoff differs from the selected candidate's recorded exit"
                    )
                errors.extend(risk_errors(text, candidate))
        elif not re.search(r"精度.*确定性.*bit.*GM", text):
            errors.append("handoff must identify numerical/determinism/bit/GM risks")
    elif event == "validation_required":
        for key in ("role", "design", "source", "build"):
            if str(task.get("object", {}).get(key, "")) not in text:
                errors.append("supplement must name the specified object and version")
    elif event == "optimization_revert":
        if not re.search(r"baseline", text, re.IGNORECASE) or not re.search(
            r"差异|恢复", text
        ):
            errors.append("rollback requires baseline identity and actual changes")
    elif event == "decision":
        body = section(text, "复验与决策")
        if not body or not re.search(r"保留|拒绝|延期|恢复|闭合", body):
            errors.append("record the decision and restoration/closure result")
        if not re.search(r"证据|validation/", body):
            errors.append(
                "decision must reference formal results or candidate failure evidence"
            )
    return errors
