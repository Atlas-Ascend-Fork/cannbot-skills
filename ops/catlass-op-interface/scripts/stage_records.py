# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

"""Stage paths and immutable archives independent of the workflow schema."""

import hashlib
import json
import re

from workflow_io import artifact_digest, project_path

API = "docs/api.md"
PLAN = "docs/design.md"
DRAFT = "docs/design.pending.md"
REFERENCE = "docs/reference/reference.md"
PREFIXES = {"implementation": "I", "validation": "V", "optimization": "R"}


def api_record(data):
    return API


def plan_record(data):
    return PLAN


def current_record(data, template_id=None):
    node = data["templates"][template_id] if template_id else data
    if not node.get("active", True):
        return None
    stage = node["stage"]
    if stage == "interface":
        return API
    if stage == "reference":
        return REFERENCE
    if stage == "design":
        return (
            f"docs/design/{template_id}.md"
            if template_id
            else (DRAFT if data["plan"] else PLAN)
        )
    if stage in PREFIXES:
        return f"docs/{stage}/{template_id or 'operator'}/current.md"
    return None


def record_pattern(stage, template=None, *, include_current=False):
    if stage == "interface":
        return re.escape(API)
    if stage == "reference":
        return re.escape(REFERENCE)
    if stage == "design":
        return (
            re.escape(f"docs/design/{template}.md")
            if template
            else r"docs/design(?:\.pending)?\.md"
        )
    if stage in PREFIXES:
        leaf = PREFIXES[stage] + r"[0-9]+"
        if include_current:
            leaf = "(?:" + leaf + "|current)"
        return rf"docs/{stage}/{template or 'operator'}/{leaf}\.md"
    return None


def legacy_record(name, stage, template=None):
    """Accept explicit v2 flat documents, while rejecting another template's name."""
    path = name.partition("#")[0]
    if stage == "reference" and re.fullmatch(r"docs/reference(?:[-.][^/]+)?\.md", path):
        return True
    folder = "optimization" if stage == "optimization" else "validation"
    if stage not in (*PREFIXES, "reference"):
        return False
    if not template:
        return path == f"docs/{folder}.md"
    match = re.fullmatch(rf"docs/{folder}/([^/]+)\.md", path)
    if not match:
        return False
    owner = re.match(r"T[0-9]+", match[1])
    return not owner or owner[0] == template


def record_allowed(root, data, name, template_id=None):
    current = current_record(data, template_id)
    node = data["templates"][template_id] if template_id else data
    path = name.partition("#")[0]
    return path == current or (
        current is not None
        and not project_path(root, current).exists()
        and legacy_record(name, node["stage"], template_id)
    )


def formal_dependencies(proof, template_id):
    """Keep measured inputs, excluding records and provenance metadata."""

    def is_record(name):
        path = name.partition("#")[0]
        return any(
            re.fullmatch(record_pattern(stage, template_id, include_current=True), path)
            or legacy_record(path, stage, template_id)
            for stage in PREFIXES
        ) or bool(
            re.fullmatch(r"docs/design/T[0-9]+\.inputs\.[0-9a-f]{64}\.json", path)
        )

    return {
        name: digest
        for name, digest in proof["files"].items()
        if name != proof["record"] and not is_record(name)
    }


def freeze_inputs(template_id, bindings, changes):
    content = (
        json.dumps(
            {role: bindings[role] for role in ("cases", "targets")},
            ensure_ascii=False,
            sort_keys=True,
            indent=2,
        )
        + "\n"
    )
    digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
    name = f"docs/design/{template_id}.inputs.{digest}.json"
    changes[name] = content
    return name, digest


def frozen_inputs(root, proof):
    names = [
        name
        for name in proof.get("files", {})
        if re.fullmatch(r"docs/design/T[0-9]+\.inputs\.[0-9a-f]{64}\.json", name)
    ]
    if not names:
        return {}
    if len(names) != 1:
        raise ValueError("ambiguous frozen input metadata")
    name = names[0]
    if artifact_digest(root, name) != proof["files"][name]:
        raise ValueError("frozen input metadata changed")
    value = json.loads(project_path(root, name).read_text(encoding="utf-8"))
    if set(value) != {"cases", "targets"} or any(
        not isinstance(paths, list)
        or not paths
        or any(not isinstance(p, str) or p not in proof["files"] for p in paths)
        for paths in value.values()
    ):
        raise ValueError("frozen inputs must identify bound case and target files")
    return value


def next_snapshot(root, name, changes=None):
    match = re.fullmatch(
        r"docs/(implementation|validation|optimization)/(T[0-9]+|operator)/current\.md",
        name.partition("#")[0],
    )
    if not match:
        return None
    stage, owner = match.groups()
    prefix = PREFIXES[stage]
    folder = f"docs/{stage}/{owner}"
    names = [p.name for p in project_path(root, folder).glob(f"{prefix}*.md")]
    names += [
        p.rsplit("/", 1)[-1] for p in (changes or {}) if p.startswith(folder + "/")
    ]
    numbers = [
        int(m[1])
        for name in names
        if (m := re.fullmatch(prefix + r"([0-9]+)\.md", name))
    ]
    return f"{folder}/{prefix}{max(numbers, default=0) + 1:02}.md"


def archive_records(
    root, before, updated, request, changes, *, expected=None, scope=None
):
    """Prepare snapshots and rewrite only record references; the caller commits all files."""
    selected = set()

    def collect(previous, value):
        if previous == value:
            return
        if isinstance(value, dict):
            old = previous if isinstance(previous, dict) else {}
            for key, item in value.items():
                if old.get(key) == item:
                    continue
                if key == "record" and isinstance(item, str):
                    selected.add(item.partition("#")[0])
                elif key == "files" and isinstance(item, dict):
                    selected.update(name.partition("#")[0] for name in item)
                else:
                    collect(old.get(key), item)
        elif isinstance(value, list):
            old = previous if isinstance(previous, list) else []
            for index, item in enumerate(value):
                collect(old[index] if index < len(old) else None, item)

    collect(before, updated)
    selected.update(
        request[key].partition("#")[0]
        for key in ("record", "validation_record")
        if isinstance(request.get(key), str)
    )
    working_pattern = r"docs/(?:implementation|validation|optimization)/(T[0-9]+|operator)/current\.md"
    if scope is None:
        owners = {
            match[1]
            for key in ("record", "validation_record")
            if isinstance(request.get(key), str)
            and (match := re.fullmatch(working_pattern, request[key].partition("#")[0]))
        }
        if len(owners) > 1:
            raise ValueError("archive records must belong to the issuing scope")
        if owners:
            scope = owners.pop()
        else:
            changed = [
                key
                for key, node in updated.get("templates", {}).items()
                if node != before.get("templates", {}).get(key)
            ]
            scope = changed[0] if len(changed) == 1 else "operator"
    if any(
        match[1] != scope
        for name in selected
        if (match := re.fullmatch(working_pattern, name))
    ):
        raise ValueError("cannot archive another scope's unfinished work record")
    working = {name for name in selected if re.fullmatch(working_pattern, name)}

    def references_working(value):
        if isinstance(value, dict):
            return any(
                (
                    key == "record"
                    and isinstance(item, str)
                    and item.partition("#")[0] in working
                )
                or (
                    key == "files"
                    and isinstance(item, dict)
                    and any(name.partition("#")[0] in working for name in item)
                )
                or references_working(item)
                for key, item in value.items()
            )
        return isinstance(value, list) and any(
            references_working(item) for item in value
        )

    for owner, node in updated.get("templates", {}).items():
        if (
            owner != scope
            and node == before.get("templates", {}).get(owner)
            and references_working(node)
        ):
            raise ValueError(
                "another scope has an unchanged reference to this work record; resolve its evidence first"
            )
    mapping = {}
    for name in sorted(selected):
        target = next_snapshot(root, name, changes)
        if target is None:
            continue
        if project_path(root, target).exists() or target in changes:
            raise ValueError(
                "archive already exists; reload before allocating a snapshot"
            )
        content = project_path(root, name).read_bytes().decode("utf-8")
        changes[target] = content
        if expected is not None:
            expected[name] = hashlib.sha256(content.encode("utf-8")).hexdigest()
            expected[target] = None
        mapping[name] = target

    def remap(name):
        path, separator, anchor = name.partition("#")
        return mapping.get(path, path) + separator + anchor

    def rewrite(value):
        if isinstance(value, dict):
            for key, item in list(value.items()):
                if key == "record" and isinstance(item, str):
                    value[key] = remap(item)
                elif key == "files" and isinstance(item, dict):
                    for name, bound_digest in item.items():
                        if (
                            name.partition("#")[0] in mapping
                            and artifact_digest(root, name) != bound_digest
                        ):
                            raise ValueError(
                                "working record changed after its evidence was bound"
                            )
                    value[key] = {remap(name): digest for name, digest in item.items()}
                else:
                    rewrite(item)
        elif isinstance(value, list):
            for item in value:
                rewrite(item)

    rewrite(updated)
    for name, target in mapping.items():
        changes[name] = (
            f"<!-- archived-work-record -->\n\nPrevious archive: [{target}]({target.rsplit(chr(47), 1)[-1]}).\n"
        )
    return updated, changes
