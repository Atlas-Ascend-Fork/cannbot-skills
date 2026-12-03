# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

"""Validate only the evidence needed by the requested exit; never decide candidates."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import statistics
import sys
from pathlib import Path

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "catlass-op-interface/scripts")
)
from validate_workflow import (
    AUTO_RETRY_LIMIT,
    active_templates,
    selected_node,
    validate_workflow,
)
from workflow_io import (
    evidence_bindings as _bindings,
)
from workflow_io import (
    evidence_rows as _evidence_rows,
)
from workflow_io import (
    evidence_table as _table,
)
from workflow_io import (
    filled,
    load_tool,
    passed,
    read_json,
    record_text,
    section,
    tables,
    verify_receipt,
    visible,
)

HANDOFF_EVENTS = {
    "interface_problem",
    "reference_problem",
    "design_problem",
    "implementation_problem",
    "precision_problem",
    "candidate_failed",
    "optimization_decision_required",
    "template_repartition_required",
    "complete_evidence_invalid",
}
NUMBER = re.compile(r"(?<![A-Za-z0-9_])[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")


def _target_us(cell):
    durations = re.findall(r"(" + NUMBER.pattern + r")\s*(?:us|µs|μs|微秒)\b", cell)
    if len(durations) == 1:
        return float(durations[0])
    if NUMBER.fullmatch(cell.strip()):
        return float(cell)
    return float("nan")


def _performance(text, require_pass):
    body = section(text, "V2 ")
    headers, rows, ix = _table(
        body, (r"用例|输入", r"冻结目标", r"完整调用", r"采样证据", r"达标结论")
    )
    if not rows:
        return ["V2 requires frozen per-case targets, call scope and sampling evidence"]
    errors, expected = [], {}
    for row in rows:
        if len(row) != len(headers) or any(not filled(row[i]) for i in ix):
            errors.append("V2 coverage contains missing results")
            continue
        key = row[ix[0]]
        if key in expected:
            errors.append(f"duplicate performance case: {key}")
        expected[key] = (row[ix[-1]], _target_us(row[ix[1]]))
    headers, samples, ix = _table(
        body, (r"用例", r"5.*中位数", r"^目标", r"波动.*证据")
    )
    if not samples:
        return errors + ["V2 requires five raw samples and a median per case"]
    observed = set()
    for row in samples:
        if len(row) != len(headers):
            errors.append("invalid V2 sample row")
            continue
        key = row[ix[0]]
        if key in observed:
            errors.append(f"duplicate V2 sample row: {key}")
        observed.add(key)
        try:
            values = [float(n) for n in NUMBER.findall(row[ix[1]])]
            target = _target_us(row[ix[2]])
            valid = len(values) == 6 and all(math.isfinite(v) and v > 0 for v in values)
            valid = valid and math.isfinite(target) and target > 0
            if not valid or not math.isclose(
                statistics.median(values[:5]), values[5], rel_tol=1e-6, abs_tol=1e-9
            ):
                errors.append(
                    f"{key}: need exactly five positive samples and their actual median (us)"
                )
                continue
            met = values[5] <= target
            if key not in expected or passed(expected[key][0]) != met:
                errors.append(
                    f"{key}: recorded target conclusion differs from measured median"
                )
            if key not in expected or expected[key][1] != target:
                errors.append(
                    f"{key}: sample target differs from the frozen target (us)"
                )
            if require_pass and not met:
                errors.append(f"{key}: performance target not met")
            if not filled(row[ix[3]]):
                errors.append(f"{key}: sampling evidence missing")
        except (ValueError, IndexError):
            errors.append(f"{key}: invalid V2 samples")
    if observed != set(expected):
        errors.append("V2 sample cases must exactly match all frozen required cases")
    return errors


def performance_results(text):
    """Read validated per-case medians for candidate/baseline comparison."""
    _, rows, ix = _table(
        section(text, "V2 "), (r"用例", r"5.*中位数", r"^目标", r"波动.*证据")
    )
    return {row[ix[0]]: float(NUMBER.findall(row[ix[1]])[-1]) for row in rows}


def referenced_batches(text):
    """References are project-relative, one bullet per immutable source batch."""
    block = section(text, "复用正式批次")
    return [
        line.removeprefix("- ").strip().strip("`")
        for line in block.splitlines()
        if line.strip() and line.startswith("- ")
    ]


def effective_record(root, name, workflow, template_id, bindings):
    """Resolve only cited, already-bound batches; preserve the original documents."""
    original = record_text(root, name)
    sources = referenced_batches(original)
    if not sources:
        return original, []
    from stage_records import formal_dependencies, legacy_record, record_pattern
    from workflow_io import artifact_digest

    node = selected_node(workflow, template_id)
    formal_path = record_pattern("validation", template_id)

    def formal_source(ref):
        path = ref.partition("#")[0]
        return bool(re.fullmatch(formal_path, path)) or legacy_record(
            path, "validation", template_id
        )

    evidence = node["evidence"].values()
    proofs = [proof for proof in evidence if formal_source(proof["record"])]
    expected = {p: artifact_digest(root, p) for p in bindings}
    included = set()
    records = []

    def include(ref, ancestors):
        if ref in ancestors:
            raise ValueError(f"cyclic validation evidence: {ref}")
        if ref in included:
            return
        if not formal_source(ref):
            raise ValueError(f"validation evidence belongs to another scope: {ref}")
        fingerprint = artifact_digest(root, ref)
        for proof in proofs:
            if proof["files"].get(ref) == fingerprint and (
                not expected or formal_dependencies(proof, template_id) == expected
            ):
                break
        else:
            raise ValueError(
                f"validation batch missing or no longer bound to this version: {ref}"
            )
        data = record_text(root, ref)
        for child in referenced_batches(data):
            include(child, ancestors | {ref})
        included.add(ref)
        records.append(data)

    for ref in sources:
        include(ref, {name})

    # Reconstitute the coverage and sample tables consumed by the same validators
    # used for a standalone batch. Equal rows may recur; conflicting rows may not.
    output = [original]
    for label in ("V1 ", "V2 "):
        headers_to_rows = {}
        for document in [*records, original]:
            for headers, rows in tables(section(document, label)):
                if not rows:
                    continue
                header = tuple(headers)
                indexed = headers_to_rows.setdefault(header, {})
                key_columns = [
                    i
                    for i, value in enumerate(headers)
                    if re.search("用例|输入", value)
                ]
                if not key_columns:
                    raise ValueError("reused validation tables need a case ID")
                for row in rows:
                    if len(row) != len(headers):
                        raise ValueError("malformed validation row")
                    case = tuple(row[i] for i in key_columns)
                    if case in indexed and indexed[case] != row:
                        raise ValueError(f"conflicting validation samples: {case}")
                    indexed[case] = row
        if headers_to_rows:
            lines = ["## " + label + "正式批次"]
            for headers, rows in headers_to_rows.items():
                for cells in [headers, ["---"] * len(headers), *rows.values()]:
                    lines.append(
                        "| " + " | ".join(v.replace("|", r"\|") for v in cells) + " |"
                    )
                lines.append("")
            output.insert(0, "\n".join(lines))
    return "\n\n".join(output), sorted(included)


V1_COLUMNS = (r"覆盖项", r"输入", r"用例", r"命中", r"功能.*精度", r"证据")


def v1_rows(text):
    return _evidence_rows(
        section(text, "V1 "),
        V1_COLUMNS,
        pass_columns=(4,),
    )


def frozen_cases(root, request, owners, role):
    """Read the scoped case index from the files already bound for this run."""
    from workflow_io import project_path

    result = {}
    for filename in request["bindings"][role]:
        path = project_path(root, filename)
        if path.suffix.lower() != ".json":
            continue
        data = read_json(path)
        if not isinstance(data, dict):
            continue
        if role == "cases" and "frozen_v1_cases" in data:
            data = {data.get("template"): data["frozen_v1_cases"]}
        elif role == "cases":
            data = data.get("frozen_cases", data)
        for owner in owners:
            if owner not in data:
                continue
            entries = data[owner]
            if role == "cases":
                entries = [entries] if isinstance(entries, str) else entries
                if not isinstance(entries, list):
                    raise ValueError(f"{owner}: frozen cases must list case IDs")
                pairs = [
                    (item.get("id") if isinstance(item, dict) else item, None)
                    for item in entries
                ]
            else:
                if not isinstance(entries, dict):
                    raise ValueError(
                        f"{owner}: frozen targets must map case IDs to microseconds"
                    )
                pairs = [
                    (key, value.get("limit_us") if isinstance(value, dict) else value)
                    for key, value in entries.items()
                    if not isinstance(value, dict) or value.get("required", True)
                ]
            for key, target in pairs:
                if not isinstance(key, str) or not key.strip():
                    raise ValueError(f"{owner}: missing frozen case ID")
                if role == "targets" and (
                    type(target) not in (float, int)
                    or not math.isfinite(target)
                    or target <= 0
                ):
                    raise ValueError(f"{owner}/{key}: invalid frozen target in us")
                if (owner, key) in result and result[owner, key] != target:
                    raise ValueError(f"{owner}/{key}: conflicting frozen targets")
                result[owner, key] = target
    for owner in owners:
        if not any(candidate == owner for candidate, _ in result):
            raise ValueError(f"{owner}: identify the frozen {role} in bindings.{role}")
    return result


def case_coverage(root, workflow, template_id, request, text, parts):
    """Compare reported IDs with the independent input/target lists; return slow templates."""
    owners = [template_id] if template_id else active_templates(workflow)
    from stage_records import frozen_inputs
    from workflow_io import artifact_digest

    for owner in owners:
        approved = workflow["templates"][owner]["evidence"].get("design_accepted", {})
        for role, paths in frozen_inputs(root, approved).items():
            for path in paths:
                if (
                    path not in request["bindings"][role]
                    or artifact_digest(root, path) != approved["files"][path]
                ):
                    raise ValueError(
                        f"{owner}: formal validation must retain the frozen design input {path}"
                    )
    slow = set()
    if "V1" in parts:
        required = frozen_cases(root, request, owners, "cases")
        seen = set()
        _, rows, ix = _table(section(text, "V1 "), V1_COLUMNS)
        for row in rows:
            hits = re.findall(r"(?<!\w)T[0-9]{2,}(?!\w)", row[ix[3]])
            case = row[ix[2]]
            if hits:
                seen.add((hits[-1], case.removeprefix(hits[-1] + "/")))
            elif re.search(r"拒绝|reject|非法", row[ix[3]], re.IGNORECASE):
                owner, _, local = case.partition("/")
                if template_id or owner in owners:
                    seen.add((template_id or owner, local or case))
        if missing := required.keys() - seen:
            raise ValueError(f"V1 missing frozen cases: {sorted(missing)}")
    if "V2" in parts:
        required = frozen_cases(root, request, owners, "targets")
        seen = set()
        _, rows, ix = _table(
            section(text, "V2 "),
            (r"用例|输入", r"冻结目标", r"完整调用", r"采样证据", r"达标结论"),
        )
        for row in rows:
            case = row[ix[0]]
            matches = [pair for pair in required if case in {pair[1], "/".join(pair)}]
            if len(matches) != 1:
                raise ValueError(
                    f"{case}: identify the frozen performance case (use Txx/ID if ambiguous)"
                )
            key = matches[0]
            if key in seen or required[key] != _target_us(row[ix[1]]):
                raise ValueError(
                    f"{case}: duplicate result or target differs from frozen limit"
                )
            seen.add(key)
            if not passed(row[ix[-1]]):
                slow.add(key[0])
        if missing := required.keys() - seen:
            raise ValueError(f"V2 missing frozen cases: {sorted(missing)}")
    return slow


class V1Required(ValueError):
    """The selected target has no reusable passing V1."""


def sampling_check(root, workflow, template_id, record, request, *, capture):
    """Bind the inputs at the V1 run; re-hash the actual files before timing."""
    from stage_records import (
        current_record,
        formal_dependencies,
        legacy_record,
        record_pattern,
    )
    from workflow_gates import _dependencies
    from workflow_io import artifact_digest, project_path

    node = selected_node(workflow, template_id)
    if node["stage"] != "validation" or (
        template_id and workflow["stage"] != "template_execution"
    ):
        raise ValueError("sampling checks require the active 05 scope")
    task = node.get("task") or {}
    if (
        task.get("kind") == "stopped"
        or (task.get("retry") or {}).get("used") == AUTO_RETRY_LIMIT
    ):
        raise ValueError("sampling is paused pending the user's decision")
    if not capture and task.get("kind") == "supplement" and "V2" not in task["missing"]:
        raise ValueError("the supplement requests V1 only")
    if not isinstance(record, str) or not record:
        raise ValueError("choose a V1 batch")
    path = project_path(root, record).relative_to(root.resolve()).as_posix()
    if "#" in record:
        raise ValueError("select the V1 batch file, without a heading")
    current = current_record(workflow, template_id)
    legacy = legacy_record(path, "validation", template_id)
    if (
        path != current
        and not legacy
        and not re.fullmatch(record_pattern("validation", template_id), path)
    ):
        raise ValueError("V1 batch belongs to another stage or scope")
    paths = _dependencies(root, workflow, template_id, request, formal=True)
    files = {name: artifact_digest(root, name) for name in paths}
    identity = [
        template_id,
        workflow["target_architecture"],
        workflow.get("implementation_language", "catlass_cpp"),
        {role: sorted(set(names)) for role, names in request["bindings"].items()},
        files,
    ]
    stamp = hashlib.sha256(
        json.dumps(identity, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()
    if capture:
        if path != current and (not legacy or project_path(root, current).exists()):
            raise ValueError("record new V1 in the current 05 batch")
        return "V1 输入指纹：" + stamp

    if not project_path(root, path).is_file():
        raise V1Required("missing formal V1 batch")
    text = record_text(root, path)
    if template_id and template_id not in visible(text):
        raise V1Required("V1 record template identity mismatch")
    # Already accepted, including older unstamped batches, can be reused at identical bindings.
    bound = any(
        proof["record"] == path
        and proof["files"].get(path) == artifact_digest(root, path)
        and formal_dependencies(proof, template_id) == files
        and not verify_receipt(root, proof)
        for proof in node["evidence"].values()
    )
    if (
        not bound
        and path != current
        and (not legacy or project_path(root, current).exists())
    ):
        raise V1Required("unbound historical batch; run V1 on the target build")
    recorded = re.findall(
        r"(?m)^V1 输入指纹[：:][ \t]*(\S+)[ \t]*$", section(text, "V1 ")
    )
    if (recorded or not bound) and recorded != [stamp]:
        raise V1Required("V1 binding missing or changed; run V1 before V2")
    if bound:
        text, _ = effective_record(root, path, workflow, template_id, paths)
    body = visible(text)
    errors = v1_rows(body)
    if not errors and template_id is None:
        _, rows, indexes = _table(section(body, "V1 "), V1_COLUMNS)
        hits = {
            template
            for row in rows
            for template in re.findall(
                r"(?<![A-Za-z0-9_])T[0-9]{2,}(?![A-Za-z0-9_])", row[indexes[3]]
            )[-1:]
        }
        if missing := set(active_templates(workflow)) - hits:
            errors.append(
                "unified V1 lacks a recorded hit for " + ", ".join(sorted(missing))
            )
    if not errors:
        try:
            case_coverage(root, workflow, template_id, request, body, ["V1"])
        except ValueError as exc:
            errors.append(str(exc))
    if errors:
        raise V1Required("run V1 before V2: " + "; ".join(errors))
    return "PASS: V1 matches the current inputs; V2 may start"


def validate(text, workflow, event=None, *, template_id=None):
    errors = validate_workflow(workflow)
    if errors:
        return errors
    try:
        node = selected_node(workflow, template_id)
    except ValueError as exc:
        return [str(exc)]
    stage = node["stage"]
    text = visible(text)
    if event in HANDOFF_EVENTS:
        for pattern in (r"原因|失败|缺陷", r"版本|身份", r"证据"):
            if not re.search(pattern, text):
                errors.append(
                    "handoff requires reason, actual identity and failure evidence"
                )
        if template_id and template_id not in text:
            errors.append("handoff must identify the affected template")
        if event == "candidate_failed":
            task = node["task"] or {}
            if not task.get("candidate") or task["candidate"] not in text:
                errors.append(
                    "candidate failure must identify the registered candidate"
                )
        return errors
    if stage == "reference" or event == "reference_accepted":
        return errors + load_tool(
            "catlass-op-reference", "validate_reference"
        ).validate_record(text)
    if template_id and template_id not in text:
        errors.append("validation record template identity mismatch")
    errors.extend(_bindings(text))
    if (
        event == "implementation_accepted"
        or stage == "implementation"
        and event is None
    ):
        return errors + load_tool(
            "catlass-op-develop", "validate_implementation"
        ).validate_quick_rows(text)
    if stage not in {"validation", "optimization", "complete", "implementation"}:
        return errors + ["formal evidence is only accepted by 04 restoration, 05 or 06"]
    task = node["task"] or {}
    if event == "performance_review" and task.get("kind") == "supplement":
        for item in (
            task["round"],
            task["object"]["role"],
            *task["object"].values(),
            *task["missing"],
        ):
            if str(item) not in text:
                errors.append(
                    "supplement result must match the specified object, original round and missing items"
                )
        # A supplement can contain only its requested portion; it never closes a template.
        wanted = task["missing"]
    else:
        wanted = ["V1", "V2"]
    completion = event == "validation_accepted" or event is None and stage == "complete"
    if "V1" in wanted or completion:
        errors.extend(v1_rows(text))
    if "V2" in wanted or completion:
        errors.extend(_performance(text, completion))
    if completion:
        if node["task"]:
            errors.append(
                "completion requires no pending candidate, revert, supplement or stopped task"
            )
        if not template_id:
            if any(
                n["stage"] != "complete" or n["task"]
                for n in active_templates(workflow).values()
            ):
                errors.append(
                    "operator completion requires every active template closed"
                )
            if not re.search(r"G1.*(?:通过|成功|PASS)", text):
                errors.append(
                    "operator completion requires the actual unified build result"
                )
            body = section(text, "整体验收准入")
            headers, rows, ix = _table(
                body, (r"模板 ID", r"设计.*依赖", r"V1/V2", r"完成证据")
            )
            ids = {r[ix[0]] for r in rows if ix and len(r) == len(headers)}
            if ids != set(active_templates(workflow)):
                errors.append(
                    "whole acceptance must cover exactly the active template set"
                )
            if not rows or any(
                not filled(row[i])
                for row in rows
                if len(row) == len(headers)
                for i in ix
            ):
                errors.append("whole acceptance contains incomplete template evidence")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--validation",
        required=True,
        help="Project-relative record or absolute path, optionally #round-heading",
    )
    parser.add_argument("--workflow", required=True, type=Path)
    parser.add_argument("--template-id")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--event")
    mode.add_argument(
        "--v1-binding",
        action="store_true",
        help="capture the actual inputs before the V1 run",
    )
    mode.add_argument(
        "--before-v2",
        action="store_true",
        help="require a passing V1 from these exact inputs",
    )
    parser.add_argument(
        "--request",
        type=Path,
        help="event inputs with bindings when combining formal batches",
    )
    args = parser.parse_args()
    try:
        data = read_json(args.workflow)
        root = args.workflow.resolve().parent.parent
        if args.v1_binding or args.before_v2:
            errors = validate_workflow(data)
            if errors or args.request is None:
                raise ValueError(
                    "; ".join(errors)
                    or "sampling checks require --request with actual bindings"
                )
            print(
                sampling_check(
                    root,
                    data,
                    args.template_id,
                    args.validation,
                    read_json(args.request),
                    capture=args.v1_binding,
                )
            )
            return 0
        text = record_text(root, args.validation)
        if referenced_batches(text):
            if args.request is None:
                raise ValueError(
                    "reused formal batches require --request with actual bindings"
                )
            from workflow_gates import _dependencies
            from workflow_io import project_path

            current = project_path(root, args.validation).relative_to(root).as_posix()
            if "#" in args.validation:
                current += "#" + args.validation.split("#", 1)[1]
            paths = _dependencies(
                root, data, args.template_id, read_json(args.request), formal=True
            )
            text, _ = effective_record(root, current, data, args.template_id, paths)
        errors = validate(
            text,
            data,
            args.event,
            template_id=args.template_id,
        )
        if not validate_workflow(data):
            node = selected_node(data, args.template_id)
            req = read_json(args.request) if args.request else {}
            if (
                not errors
                and req.get("bindings")
                and args.event in (None, "validation_accepted", "performance_review")
                and node["stage"] in ("validation", "optimization", "complete")
            ):
                parts = (node.get("task") or {}).get("missing", ("V1", "V2"))
                case_coverage(root, data, args.template_id, req, text, parts)
            if (
                node["stage"] == "implementation"
                and args.event in (None, "implementation_accepted")
                and not errors
            ):
                load_tool(
                    "catlass-op-develop", "validate_implementation"
                ).check_stage_design(
                    root,
                    data,
                    args.template_id,
                    text,
                    sources=req.get("bindings", {}).get("source"),
                    builds=req.get("bindings", {}).get("build"),
                )
            if node["stage"] == "complete":
                errors += verify_receipt(
                    root,
                    node["evidence"]["completion"],
                    node["evidence"].get("shared_review"),
                )
    except (OSError, ValueError) as exc:
        errors = [str(exc)]
    print(
        "FAIL\n- " + "\n- ".join(errors)
        if errors
        else "PASS: requested evidence gate passed"
    )
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
