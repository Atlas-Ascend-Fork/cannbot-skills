# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

"""Validate one template's accepted design and actual quick implementation evidence."""

import argparse
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "catlass-op-interface/scripts")
)
from validate_workflow import (
    _resume_section,
    design_anchors,
    selected_node,
    validate_workflow,
)
from workflow_io import (
    digest,
    evidence_bindings,
    evidence_rows,
    evidence_table,
    filled,
    load_tool,
    project_path,
    read_json,
    section,
    verify_receipt,
    visible,
)

QUICK_COLUMNS = (
    r"^Stage$",
    r"设计一致性.*映射",
    r"构建/运行",
    r"快速精度",
    r"结论",
    r"证据",
)


def validate_quick_rows(text):
    return evidence_rows(
        section(text, "04 快速精度验证"), QUICK_COLUMNS, pass_columns=(2, 3, 4)
    )


# Preserve line numbers when looking up build-bound C++ source ranges.
CPP_NONCODE = re.compile(
    r"""//[^\n]*|/\*[\s\S]*?\*/|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'"""
)
MUTEX_CALL = re.compile(
    r"\bMutex\s*::\s*(Lock|Unlock)\s*<\s*(\w+)\s*>\s*\(([^;]+?)\)\s*;"
)
# CrossCore notifications and same-pipe barriers are separate mechanisms.
LOCAL_EVENT = re.compile(
    r"\b(?:SetFlag|WaitFlag)\s*<\s*(?:[\w:]+::)?(?P<event>(?:MTE[123]|V|M|FIX)_(?:MTE[123]|V|M|FIX))\s*>"
    r"|\b(?:set_flag|wait_flag)\s*\(\s*PIPE_(?P<src>MTE[123]|V|M|FIX)\s*,\s*PIPE_(?P<dst>MTE[123]|V|M|FIX)\s*,"
)


def check_a5_sync(root, report, source, symbol):
    """Check the active slice's source evidence for its identified shared buffers."""
    review = report.get("a5_sync", {"buffers": {}})
    if (
        not isinstance(review, dict)
        or not review
        or not isinstance(review.get("buffers"), dict)
    ):
        raise ValueError("A5 C++ 切片需核对 a5_sync，注明源码范围及核内共享缓冲")
    sites = review.get("sites", [f"{source}#{symbol}"])
    if not isinstance(sites, list) or not sites:
        raise ValueError("a5_sync.sites 需定位当前切片实际执行的源码")

    control_events = review.get("control_events", {})
    if not isinstance(control_events, dict) or not all(
        isinstance(reason, str) and filled(reason) for reason in control_events.values()
    ):
        raise ValueError("control_events 需按事件源码行注明控制依赖")
    required = {}
    for mutex_id, users in review["buffers"].items():
        if not mutex_id.strip() or not isinstance(users, dict) or len(users) < 2:
            raise ValueError(
                "每个共享缓冲须给出 MutexID、参与的流水及各自访问的缓冲符号"
            )
        for pipe, buffer in users.items():
            if (
                not re.fullmatch(r"PIPE_\w+", pipe)
                or not isinstance(buffer, str)
                or not re.fullmatch(r"[A-Za-z_]\w*", buffer)
            ):
                raise ValueError("按实际流水和缓冲符号填写 a5_sync.buffers")
            required[pipe, re.sub(r"\s+", "", mutex_id)] = buffer

    seen = set()
    excerpts = []
    participants = {}
    for i, site in enumerate(sites):
        match = isinstance(site, str) and re.fullmatch(
            r"([^#]+)#([^#\n]+?)(?::(\d+)-(\d+))?", site
        )
        if not match:
            raise ValueError("a5_sync.sites 使用 工程相对路径#符号:起行-止行")
        file, owner, first, last = match.groups()
        if file not in report["files"] or file == report["build"]:
            raise ValueError(f"同步源码未绑定到当前切片构建：{file}")
        if not i and (file, owner) != (source, symbol):
            raise ValueError("首个同步源码范围须对应当前切片的实现映射")
        body = project_path(root, file).read_text(encoding="utf-8")
        clean = CPP_NONCODE.sub(
            lambda m: " " + "\n" * m[0].count("\n"), body
        ).splitlines()
        first, last = (int(first), int(last)) if first else (1, len(clean))
        if not 1 <= first <= last <= len(clean):
            raise ValueError(f"同步源码行号越界：{site}")
        first_index = first - 1
        code = "\n".join(clean[first_index:last])
        token = rf"(?<!\w){re.escape(owner)}(?!\w)"
        if (
            not re.search(token, code)
            or i
            and not any(re.search(token, part) for part in excerpts)
        ):
            raise ValueError(f"同步证据须定位切片或由它实际引用的组件符号：{site}")
        # A line containing just a declaration or a convenient piece of the body is not a reviewed scope.
        definitions = list(re.finditer(token + r"[^;{}]*\{", code))
        if len(definitions) != 1:
            raise ValueError(f"a5_sync.sites 需用起止行定位 {owner} 的唯一实现：{site}")
        defined = definitions[0]
        definition_start, body_start = defined.span()
        depth = 1
        for brace in re.finditer(r"[{}]", code[body_start:]):
            depth += 1 if brace[0] == "{" else -1
            if not depth:
                break
        if depth:
            raise ValueError(f"同步范围截断了 {owner} 的实现：{site}")
        start_line = first + code.count("\n", 0, defined.start())
        body_end = body_start + brace.end()
        body = code[body_start:body_end]
        code = code[definition_start:body_start] + body
        excerpts.append(code)
        for event in LOCAL_EVENT.finditer(code):
            src, dst = (
                event["event"].split("_")
                if event["event"]
                else (event["src"], event["dst"])
            )
            line = start_line + code.count("\n", 0, event.start())
            location = f"{file}:{line}"
            if src != dst and not filled(control_events.get(location, "")):
                raise ValueError(
                    f"{location}: {src}→{dst} 核内事件。共享缓冲应使用 MutexID；纯控制依赖须核实并注明用途"
                )
        if "a5_sync" not in report:
            # Pure arithmetic and cross-core signals do not need additional review data.
            calls = re.findall(r"\b(\w+)\s*(?:<[^;{}]*?>\s*)?\(", body)
            if set(calls) - {
                "CrossCoreSetFlag",
                "CrossCoreWaitFlag",
                "if",
                "for",
                "while",
                "return",
                "sizeof",
            }:
                raise ValueError(
                    f"{site}: 核对切片的 a5_sync.buffers；封装同步时定位实际组件"
                )
        opened = {}
        for call in MUTEX_CALL.finditer(code):
            action, pipe, arg = call.groups()
            key = pipe, re.sub(r"\s+", "", arg)
            participants.setdefault(key[1], set()).add(pipe)
            if key not in required:
                continue
            if action == "Lock" and key not in opened:
                opened[key] = call.end()
            elif action == "Unlock" and key in opened:
                lock_end, unlock_start = opened.pop(key), call.start()
                use = code[lock_end:unlock_start]
                if re.search(rf"\b{re.escape(required[key])}\b", use):
                    seen.add(key)
            else:
                raise ValueError(f"{site}: {pipe} 对 {arg} 的 Mutex Lock/Unlock 未成对")
        if opened:
            raise ValueError(
                f"{site}: MutexID {next(iter(opened))[1]} 未找到对应的 Mutex::Unlock"
            )
    for mutex_id, pipes in participants.items():
        if len(pipes) > 1 and any((pipe, mutex_id) not in required for pipe in pipes):
            raise ValueError(f"补齐 MutexID {mutex_id} 对应各流水的实际缓冲符号")
    if missing := required.keys() - seen:
        pipe, mutex_id = min(missing)
        raise ValueError(
            f"{pipe} 访问 {required[pipe, mutex_id]} 需由同一 MutexID {mutex_id} 的 Lock/Unlock 保护"
        )


def compare_run(root, name, source, result, targets, builds, *, a5_symbol=None):
    report = read_json(project_path(root, result))
    if not isinstance(report, dict) or report.get("stage") != name:
        raise ValueError(f"{name}: observations belong to another Stage")
    files = report.get("files")
    build = report.get("build")
    if (
        not isinstance(files, dict)
        or not isinstance(build, str)
        or not filled(build)
        or build not in files
        or source not in files
    ):
        raise ValueError(f"{name}: the run must bind its source and tested build")
    stale = verify_receipt(root, report)
    if stale:
        raise ValueError(f"{name}: {'; '.join(stale)}")
    observations = report.get("observed")
    if builds is not None and build not in builds:
        raise ValueError(
            f"{name}: tested build is outside the declared build bindings: {build}"
        )
    if (
        not isinstance(observations, dict)
        or not isinstance(targets, dict)
        or not targets
    ):
        raise ValueError(
            f"{name}: provide observable design expectations and run measurements"
        )
    for key, wanted in targets.items():
        case, sep, metric = key.rpartition("/")
        if not sep or not filled(case) or not filled(metric) or wanted is None:
            raise ValueError(
                f"{name}: identify the input and observable as input/metric: {key}"
            )
        if isinstance(wanted, str) and (
            not filled(wanted)
            or wanted.casefold() in {"pass", "passed", "通过", "一致"}
        ):
            raise ValueError(
                f"{name}: use the observable value for {key}, not a pass verdict"
            )
        if key not in observations:
            raise ValueError(f"{name}: {key}: 缺少本次实测值，留在 04 补测该输入。")
        if json.dumps(wanted, sort_keys=True, allow_nan=False) != json.dumps(
            observations[key], sort_keys=True, allow_nan=False
        ):
            raise ValueError(
                f"{name}: {key}: expected {wanted!r}, observed {observations[key]!r}。"
                "当前切片留在 04，核对观测口径、修正与已验收设计不符的实现，再复测。"
            )
    if a5_symbol is not None:
        check_a5_sync(root, report, source, a5_symbol)
    return [result, *files]


def check_stage_design(
    root, workflow, template_id, text, *, stage=None, sources=None, builds=None
):
    """Compare current run observations with the design-derived expectations in each slice."""
    design = f"docs/design/{template_id}.md"
    node = selected_node(workflow, template_id)
    accepted = node["evidence"].get("design_accepted", {}).get("files", {})
    if digest(root / design) != accepted.get(design):
        raise ValueError("04 requires the current accepted template design")
    document = visible((root / design).read_text(encoding="utf-8"))
    design_tool = load_tool("catlass-op-design", "validate_design")
    sections = design_tool.sections(document)
    chapter = next(
        (s for s in sections if s.level == 2 and s.title == "Stage 详细设计"), None
    )
    planned = {
        f"{template_id}/S{m[1]}": design_tool.stage_expectations(s)
        for s in sections
        if chapter
        and chapter.line < s.line < chapter.end
        and s.level == 3
        and (m := re.match(design_tool.STAGE_HEADING, s.title))
    }
    if stage and stage not in planned:
        raise ValueError(f"Stage is outside the accepted design: {stage}")
    headers, rows, ix = evidence_table(section(text, "04 快速精度验证"), QUICK_COLUMNS)
    if not rows or not {"设计预期", "实测记录"} <= set(headers):
        raise ValueError("04 needs 设计预期 and 实测记录 in the Stage's quick test row")
    expected_col, report_col = headers.index("设计预期"), headers.index("实测记录")
    checked = {name: set() for name in planned}
    paths = set()
    partial = False
    for row in rows:
        if len(row) != len(headers):
            raise ValueError("invalid Stage check row")
        name, mapping, links = row[ix[0]], row[ix[1]], row[ix[-1]]
        expected, result = row[expected_col], row[report_col]
        if stage and name != stage:
            continue
        if name not in planned:
            raise ValueError(f"unplanned Stage: {name}")
        anchors = design_anchors(links)
        if not anchors:
            raise ValueError(
                f"{name}: cite the accepted design section using 设计#标题"
            )
        for title in anchors:
            if not _resume_section(document, title):
                raise ValueError(f"{name}: empty design section: {title}")
        source, sep, symbol = (
            mapping.split("；", 1)[0].strip().strip("`").partition("#")
        )
        if not sep or not symbol or sources is not None and source not in sources:
            raise ValueError(f"{name}: map a bound source file and its symbol")
        source_path = project_path(root, source)
        if not source_path.is_file() or not re.search(
            rf"(?<!\w){re.escape(symbol)}(?!\w)",
            source_path.read_text(encoding="utf-8"),
        ):
            raise ValueError(f"{name}: source mapping not found: {source}#{symbol}")
        targets = json.loads(expected)
        if not isinstance(targets, dict) or not targets:
            raise ValueError(f"{name}: 设计预期必须按输入和观测项填写")
        for key in targets.keys() & planned[name].keys():
            if json.dumps(targets[key], sort_keys=True) != json.dumps(
                planned[name][key], sort_keys=True
            ):
                raise ValueError(f"{name}: {key} 的预期与已验收设计不符")
        if stage and row[ix[4]].startswith("待执行："):
            partial = True
        a5_cpp = (
            workflow["target_architecture"] == "ascend950"
            and workflow.get("implementation_language", "catlass_cpp") == "catlass_cpp"
        )
        paths.update(
            compare_run(
                root,
                name,
                source,
                result,
                targets,
                builds,
                a5_symbol=symbol if a5_cpp else None,
            )
        )
        checked[name].update(targets)
    for name in [stage] if stage else planned:
        if partial and checked[name] & planned[name].keys():
            continue
        if missing := planned[name].keys() - checked[name]:
            raise ValueError(
                f"{name}: missing Stage design checks: {', '.join(sorted(missing))}"
            )
    return sorted(paths)


def validate(
    design_path,
    workflow_path,
    validation_path,
    *,
    template_id,
    entry_path,
    knowledge_root,
    stage=None,
    request=None,
):
    try:
        workflow = read_json(workflow_path)
        errors = validate_workflow(workflow)
        node = selected_node(workflow, template_id)
        if (
            workflow["stage"] != "template_execution"
            or node["stage"] != "implementation"
        ):
            errors.append(
                "implementation gate requires the selected template in implementation"
            )
        if workflow.get("implementation_language", "catlass_cpp") == "pending":
            errors.append(
                "select implementation_language before implementation acceptance"
            )
        root = workflow_path.resolve().parent.parent
        if design_path.resolve() != (root / f"docs/design/{template_id}.md").resolve():
            raise ValueError("use the selected template's design")
        from stage_records import current_record, legacy_record

        current = current_record(workflow, template_id)
        if current is None:
            return errors or ["no active implementation record"]
        supplied = validation_path.resolve().relative_to(root).as_posix()
        if supplied != current and (
            project_path(root, current).exists()
            or not legacy_record(supplied, "implementation", template_id)
        ):
            raise ValueError("use the current implementation record")
        text = validation_path.read_text(encoding="utf-8")
        bindings = (request or {}).get("bindings", {})
        if stage:
            if not errors:
                check_stage_design(
                    root,
                    workflow,
                    template_id,
                    text,
                    stage=stage,
                    sources=bindings.get("source"),
                    builds=bindings.get("build"),
                )
            return errors
        errors += load_tool("catlass-op-design", "validate_design").validate_context(
            design_path.read_text(encoding="utf-8"),
            workflow,
            template_id,
            entry_path.read_text(encoding="utf-8"),
            knowledge_root,
        )
        if template_id not in text:
            errors.append("implementation record must identify the current template")
        errors += evidence_bindings(text) + validate_quick_rows(text)
        if not errors:
            check_stage_design(
                root,
                workflow,
                template_id,
                text,
                sources=bindings.get("source"),
                builds=bindings.get("build"),
            )
        return errors
    except (OSError, ValueError, KeyError) as exc:
        return [str(exc)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("design", "workflow", "validation", "entry"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--template-id", required=True)
    parser.add_argument(
        "--request",
        type=Path,
        help="use the same source/build bindings as the exit event",
    )
    parser.add_argument(
        "--stage", help="check only this Stage against its accepted design, e.g. T01/S0"
    )
    parser.add_argument(
        "--knowledge-root", type=Path, default=os.environ.get("CANNBOT_KNOWLEDGE_ROOT")
    )
    args = parser.parse_args()
    errors = (
        ["provide --knowledge-root or CANNBOT_KNOWLEDGE_ROOT"]
        if args.knowledge_root is None and not args.stage
        else validate(
            args.design,
            args.workflow,
            args.validation,
            template_id=args.template_id,
            entry_path=args.entry,
            knowledge_root=args.knowledge_root,
            stage=args.stage,
            request=read_json(args.request) if args.request else None,
        )
    )
    print(
        "FAIL\n- " + "\n- ".join(errors)
        if errors
        else "PASS: 当前切片设计核对通过，快速精度通过后继续 04 待办。"
        if args.stage
        else "PASS: template implementation evidence is valid"
    )
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
