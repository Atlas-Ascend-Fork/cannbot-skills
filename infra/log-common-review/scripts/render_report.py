# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 CANN-Tools contributors
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Render changed-log review comments and machine-readable artifacts."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import quote

import log_spec


def _location(file, line, repo_root):
    fallback = f"{file}:{line}"
    if repo_root is None or Path(file).is_absolute():
        return fallback
    try:
        root = Path(repo_root).resolve()
        target = (root / file).resolve()
        target.relative_to(root)
        return (
            "vscode://file/"
            + quote(target.as_posix().lstrip("/"), safe="/:")
            + f":{line}"
        )
    except (OSError, ValueError, RuntimeError):
        return fallback


def _compatible_record(row, repo_root):
    return {
        "rule_group": "CANN日志规范",
        "rule_item": row["rule"],
        "rule_type": row["category"],
        "rule_name": row["rule"],
        "snippet": row["code"],
        "description": row["reason"],
        "rule_level": row["severity"],
        "file_name": row["file"],
        "line_number": str(row["line"]),
        "location": _location(row["file"], row["line"], repo_root),
        "suggestion": row["suggestion"],
    }


def render_report(meta, findings):
    lines = [
        "# CANN 提交日志评审",
        "",
        f"检查本次 diff 中的变更日志。已识别 {meta.get('log_statements', 0)} 条日志，"
        f"发现 {len(findings)} 条意见。规则来源为 `references/log-rules.md`。",
    ]
    if not meta.get("complete", True):
        lines.extend(["", "**评审未完成**，以下结果仅覆盖已完成的检查。", ""])
        for failure in meta.get("failures", []):
            lines.append(
                f"- `{failure['file']}` {failure['stage']}，{failure['error']}"
            )
    elif not findings:
        lines.extend(["", "未发现日志规范问题。"])
    for row in findings:
        lines.extend(
            [
                "",
                f"### {row['severity']} · {row['rule']} · "
                f"`{row['file']}:{row['line']}`",
                "",
            ]
        )
        if row.get("rule_id") is not None:
            lines.extend(
                [f"规则 {row['rule_id']} · {row['category']} · {row['clause']}", ""]
            )
        lines.extend([row["reason"], "", f"建议：{row['suggestion']}"])
        if row.get("code"):
            lines.append("")
            lines.extend("    " + line for line in row["code"].splitlines())
    return "\n".join(lines) + "\n"


def write_artifacts(out, name, meta, logs, findings, repo_root=None):
    if not name or Path(name).name != name or name in {".", ".."}:
        raise ValueError("报告名称必须是单个文件名")
    sensitive = set()
    sensitive_ids = set()
    for row in findings:
        if row["rule_id"] == 5:
            sensitive.add((row["file"], row["line"]))
            if row.get("log_id"):
                sensitive_ids.add((row["file"], row["log_id"]))
    unchecked_files = {
        failure["file"]
        for failure in meta.get("failures", [])
        if failure["stage"] in ("extraction", "rule_review")
    }
    public_findings = []
    for finding in findings:
        row = dict(finding)
        if (
            row["file"] in unchecked_files
            or (row["file"], row["line"]) in sensitive
            or (row["file"], row.get("log_id")) in sensitive_ids
        ):
            row["code"] = "[REDACTED]"
            row.pop("log_id", None)
            if row["rule_id"] == 5:
                row.update(
                    reason="日志输出真实敏感值 [REDACTED]。",
                    suggestion="移除敏感值或在输出前脱敏。",
                )
            else:
                row.update(
                    reason=f"该日志命中规则“{row['rule']}”。",
                    suggestion=log_spec.rule_spec(row["rule"]),
                )
        public_findings.append(row)
    severity_order = log_spec.sev_order()
    public_findings.sort(
        key=lambda row: (
            severity_order[row["severity"]],
            row["file"],
            row["line"],
            row["rule_id"],
        )
    )

    log_fields = (
        "id",
        "log_id",
        "unit_id",
        "file",
        "line",
        "start",
        "end",
        "code",
        "source_type",
    )
    public_logs = []
    for log in logs:
        row = {key: log[key] for key in log_fields if key in log}
        if row["file"] in unchecked_files or any(
            file == row["file"] and row.get("start", row["line"]) <= line <= row["end"]
            for file, line in sensitive
        ):
            row["code"] = "[REDACTED]"
            for field in ("id", "log_id", "unit_id"):
                row.pop(field, None)
        public_logs.append(row)

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as directory:
        staging = Path(directory)
        for suffix, records in (
            ("_logs.jsonl", public_logs),
            ("_findings.jsonl", public_findings),
        ):
            with (staging / (name + suffix)).open("w", encoding="utf-8") as handle:
                for record in records:
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        (staging / (name + ".md")).write_text(
            render_report(meta, public_findings), encoding="utf-8"
        )
        compatible = [_compatible_record(row, repo_root) for row in public_findings]
        for suffix, value in (("-check-result.json", compatible), ("_meta.json", meta)):
            (staging / (name + suffix)).write_text(
                json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
        for path in staging.iterdir():
            path.replace(out / path.name)
