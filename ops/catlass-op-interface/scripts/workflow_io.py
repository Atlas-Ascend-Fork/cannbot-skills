# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

"""Shared file, Markdown and transaction helpers for the six stage tools."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import sys
import tempfile
from pathlib import Path

SKILLS_ROOT = Path(__file__).resolve().parents[2]


def load_tool(skill: str, name: str):
    key = f"catlass_{skill.replace('-', '_')}_{name}"
    if key not in sys.modules:
        path = SKILLS_ROOT / skill / "scripts" / f"{name}.py"
        spec = importlib.util.spec_from_file_location(key, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[key] = module
        spec.loader.exec_module(module)
    return sys.modules[key]


def read_json(path: Path):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate JSON key: {key}")
            result[key] = value
        return result

    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique)


def project_path(root: Path, name: str) -> Path:
    path = (root / name.split("#")[0]).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("artifact must be inside the operator project")
    return path


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def receipt(root: Path, record: str, paths=()) -> dict:
    names = [record, *paths]
    files = {}
    for name in names:
        path = project_path(root, name)
        canonical = path.relative_to(root.resolve()).as_posix()
        anchor = name.partition("#")[2]
        if anchor:
            canonical += "#" + anchor
        files[canonical] = artifact_digest(root, canonical)
    return {"record": next(iter(files)), "files": files}


def verify_receipt(
    root: Path, value: dict, shared_review: dict | None = None
) -> list[str]:
    errors = []
    reviewed = {}
    if shared_review and not verify_receipt(root, shared_review):
        reviewed = {
            p: h
            for p, h in shared_review["files"].items()
            if p
            in {
                "docs/api.md",
                "docs/interface/api.md",
                "reference/reference.py",
                "reference/definition.json",
                "reference/precision-policy.json",
            }
        }
    for name, expected in value["files"].items():
        path = project_path(root, name)
        if (not path.is_file() or artifact_digest(root, name) != expected) and (
            name not in reviewed
            or not path.is_file()
            or artifact_digest(root, name) != reviewed[name]
        ):
            errors.append(f"evidence binding changed or missing: {name}")
    return errors


def record_text(root: Path, name: str) -> str:
    path, _, anchor = name.partition("#")
    text = project_path(root, path).read_text(encoding="utf-8")
    if not anchor:
        return text
    # Each immutable round can be selected independently within an append-only record.
    matches = list(re.finditer(rf"(?m)^(#+) +{re.escape(anchor)}\s*$", text))
    if len(matches) != 1:
        raise ValueError(f"record section missing or ambiguous: {name}")
    match = matches[0]
    offset = match.end()
    rest = text[offset:]
    end = re.search(rf"(?m)^#{{1,{len(match[1])}}} ", rest)
    return rest[: end.start()] if end else rest


def artifact_digest(root: Path, name: str) -> str:
    if "#" in name:
        return hashlib.sha256(record_text(root, name).encode("utf-8")).hexdigest()
    return digest(project_path(root, name))


def visible(text: str) -> str:
    return re.sub(r"<!--.*?-->", "", text, flags=re.DOTALL)


def section(text: str, prefix: str) -> str:
    text = visible(text)
    match = re.search(rf"(?m)^## +{re.escape(prefix)}[^\n]*\n", text)
    if not match:
        return ""
    offset = match.end()
    rest = text[offset:]
    end = re.search(r"(?m)^## ", rest)
    return rest[: end.start()] if end else rest


def tables(text: str):
    def cells(s):
        return [
            c.strip().strip("`*").strip()
            for c in re.split(r"(?<!\\)\|", s.strip().strip("|"))
        ]

    lines = re.sub(r"```.*?```", "", visible(text), flags=re.DOTALL).splitlines()
    for i, line in enumerate(lines[:-1]):
        if "|" not in line:
            continue
        headers = cells(line)
        if not all(re.fullmatch(r":?-{3,}:?", c) for c in cells(lines[i + 1])):
            continue
        rows = []
        body_start = i + 2
        for row in lines[body_start:]:
            if not row.strip().startswith("|"):
                break
            rows.append(cells(row))
        yield headers, rows


def filled(value: str) -> bool:
    return bool(value.strip()) and not re.search(
        r"待填写|待执行|待确认|待核对|待复验|TODO|TBD|\{[a-z_]+\}", value
    )


def passed(value: str) -> bool:
    return bool(
        re.search(r"通过|达标|\bPASS(?:ED)?\b", value, re.IGNORECASE)
    ) and not re.search(r"未通过|不通过|未达标|失败|FAIL", value, re.IGNORECASE)


def evidence_table(body, required):
    for headers, rows in tables(body):
        indexes = []
        for pattern in required:
            index = next(
                (i for i, h in enumerate(headers) if re.search(pattern, h)), None
            )
            if index is None:
                break
            indexes.append(index)
        if len(indexes) == len(required):
            return headers, rows, indexes
    return [], [], []


def evidence_rows(body, required, pass_columns=()):
    headers, rows, indexes = evidence_table(body, required)
    if not rows:
        return ["required evidence table has no result rows"]
    errors = []
    for row in rows:
        if len(row) != len(headers):
            errors.append("evidence table column count mismatch")
            continue
        if any(not filled(row[i]) for i in indexes):
            errors.append("evidence table contains unfinished fields")
        for column in pass_columns:
            if not passed(row[indexes[column]]):
                errors.append("required execution/precision result did not pass")
        proof = row[indexes[-1]]
        if re.fullmatch(r"PASS|通过|达标|无|不适用", proof, re.IGNORECASE):
            errors.append("evidence must identify a run/log, not just a conclusion")
    return errors


def evidence_bindings(text):
    body = section(text, "本轮范围与证据绑定") or section(
        text, "本轮统一交付与证据绑定"
    )
    required = (
        r"接口.*标杆.*definition.*精度策略",
        r"设计.*源码.*构建|设计.*源码",
        r"公共|交付构建",
        r"架构.*语言.*环境",
        r"用例.*配置",
        r"目标.*采样",
    )
    headers, rows, indexes = evidence_table(
        body, (r"绑定项", r"版本.*指纹|版本.*条件", r"证据")
    )
    errors = []
    if not rows:
        return ["evidence bindings are missing"]
    for pattern in required:
        matches = [
            row
            for row in rows
            if len(row) == len(headers) and re.search(pattern, row[indexes[0]])
        ]
        if not matches or any(not filled(row[i]) for row in matches for i in indexes):
            errors.append(f"missing evidence binding: {pattern}")
    return errors


def atomic_write(path: Path, text: str):
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write(text)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def commit_files(root: Path, changes: dict[str, str], expected: dict | None = None):
    """Journal a plan+state update; interrupted writes are detectable and resumable."""
    journal = root / "docs/.workflow-transaction.json"
    if journal.exists():
        raise ValueError("unfinished transaction: run --recover before another change")
    entries = []
    for name, text in changes.items():
        path = project_path(root, name)
        entries.append(
            {
                "path": name,
                "before": digest(path) if path.exists() else None,
                "after": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                "text": text,
            }
        )
    with journal.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(entries, ensure_ascii=False, indent=2) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    if any(
        item["before"] is None and project_path(root, item["path"]).exists()
        for item in entries
    ) or (
        expected
        and any(
            (
                digest(project_path(root, name))
                if project_path(root, name).exists()
                else None
            )
            != value
            for name, value in expected.items()
        )
    ):
        journal.unlink()
        raise ValueError(
            "workflow changed during validation; reload before applying the event"
        )
    recover_files(root)


def recover_files(root: Path):
    journal = root / "docs/.workflow-transaction.json"
    if not journal.is_file():
        return
    entries = read_json(journal)
    for item in entries:
        path = project_path(root, item["path"])
        current = digest(path) if path.exists() else None
        if current not in (item["before"], item["after"]):
            raise ValueError(f"transaction conflicts with a later edit: {item['path']}")
        if hashlib.sha256(item["text"].encode("utf-8")).hexdigest() != item["after"]:
            raise ValueError("invalid transaction contents")
    for item in entries:
        path = project_path(root, item["path"])
        if not path.exists() or digest(path) != item["after"]:
            path.parent.mkdir(parents=True, exist_ok=True)
            if item["before"] is None:
                temporary = None
                try:
                    with tempfile.NamedTemporaryFile(
                        mode="w",
                        encoding="utf-8",
                        newline="\n",
                        dir=path.parent,
                        prefix=f".{path.name}.",
                        suffix=".tmp",
                        delete=False,
                    ) as stream:
                        temporary = Path(stream.name)
                        stream.write(item["text"])
                        stream.flush()
                        os.fsync(stream.fileno())
                    try:
                        os.link(temporary, path)
                    except FileExistsError:
                        if digest(path) != item["after"]:
                            raise ValueError(
                                f"transaction target was created by another writer: {item['path']}"
                            ) from None
                finally:
                    if temporary is not None:
                        temporary.unlink(missing_ok=True)
            else:
                atomic_write(path, item["text"])
    journal.unlink()
