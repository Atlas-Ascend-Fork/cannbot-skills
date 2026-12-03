# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

"""A template implementation must match its own design and actual quick run."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "catlass-op-design/tests"))
sys.path.insert(0, str(ROOT / "catlass-op-interface/tests"))
from test_design_validator import valid_design
from workflow_fixtures import (
    binding_request,
    branch_state,
    measured_implementation,
    project,
)
from workflow_io import load_tool, receipt

validator = load_tool("catlass-op-develop", "validate_implementation")


@pytest.fixture
def inputs(tmp_path):
    data = project(tmp_path, branch_state("implementation"))
    (tmp_path / "docs/design/T01.md").write_text(valid_design(), encoding="utf-8")
    data["templates"]["T01"]["evidence"]["design_accepted"] = receipt(
        tmp_path, "docs/design/T01.md"
    )
    (tmp_path / "docs/workflow.json").write_text(json.dumps(data), encoding="utf-8")
    binding_request(tmp_path, measured_implementation(tmp_path, "T01", staged=False))
    knowledge = tmp_path / "knowledge_repo"
    rules = (
        knowledge / "knowledge/ops/catlass/guides/design/stage_design_atlas_a2_a3.md"
    )
    rules.parent.mkdir(parents=True)
    rules.write_text(
        "\n".join(f"### R{i:02} rule" for i in range(1, 11)), encoding="utf-8"
    )
    return tmp_path, knowledge


def check(inputs):
    root, knowledge = inputs
    return validator.validate(
        root / "docs/design/T01.md",
        root / "docs/workflow.json",
        root / "docs/validation/T01.md",
        template_id="T01",
        entry_path=root / "docs/design.md",
        knowledge_root=knowledge,
    )


def test_actual_template_implementation_passes(inputs):
    assert not check(inputs)


def test_partial_slice_keeps_remaining_checks_for_stage_exit(inputs):
    root, _ = inputs
    data = json.loads((root / "docs/workflow.json").read_text(encoding="utf-8"))
    record = (root / "docs/validation/T01.md").read_text(encoding="utf-8")
    partial = record.replace(', "S=129/user_workspace_B": 8192', "").replace(
        "| PASS | PASS | PASS |", "| PASS | PASS | 待执行：验证本切片 |"
    )
    assert validator.check_stage_design(root, data, "T01", partial, stage="T01/S0")
    with pytest.raises(ValueError, match="missing Stage design checks"):
        validator.check_stage_design(root, data, "T01", partial)
    with pytest.raises(ValueError, match="outside the declared"):
        validator.check_stage_design(root, data, "T01", record, builds=["other.bin"])


@pytest.mark.parametrize(
    "case, error",
    [
        ("mutex", None),
        ("cross_core", None),
        ("component", None),
        ("other_function", None),
        ("local_flags", "MutexID"),
        ("no_review", "a5_sync"),
        ("wrong_id", "MutexID"),
        ("missing_unlock", "Unlock"),
        ("wrong_buffer", "MutexID"),
        ("unbound_component", "未绑定"),
        ("disconnected_component", "引用"),
        ("cut_range", "截断"),
        ("a2_flags", None),
        ("dsl", None),
        ("cross_only", None),
        ("host", None),
        ("no_sites", None),
        ("different_ids", "MutexID"),
        ("control", None),
        ("dma_out_flag", "MutexID"),
    ],
)
def test_a5_buffer_sync_at_stage_check(inputs, case, error):
    from workflow_io import digest

    root, _ = inputs
    workflow = json.loads((root / "docs/workflow.json").read_text(encoding="utf-8"))
    if case != "a2_flags":
        workflow["target_architecture"] = "ascend950"
    if case == "dsl":
        workflow["implementation_language"] = "catlass_dsl"
    source = "src/kernel.cpp"
    valid = [
        "AscendC::Mutex::Lock<PIPE_MTE2>(id);",
        "DataCopy(panel, gm, n);",
        "AscendC::Mutex::Unlock<PIPE_MTE2>(id);",
        "AscendC::Mutex::Lock<PIPE_V>(id);",
        "Compute(panel);",
        "AscendC::Mutex::Unlock<PIPE_V>(id);",
    ]
    flags = [
        "DataCopy(panel, gm, n);",
        "AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);",
        "AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);",
        "Compute(panel);",
    ]
    body = list(valid)
    buffers = {"id": {"PIPE_MTE2": "panel", "PIPE_V": "panel"}}
    extra = {}
    if case == "wrong_id":
        body[-1] = body[-1].replace("(id)", "(other)")
    elif case == "missing_unlock":
        body.pop()
    elif case == "wrong_buffer":
        body[4] = "Compute(another); // panel"
    elif case in {"local_flags", "a2_flags", "dsl"}:
        body, buffers = flags, {}
    elif case == "different_ids":
        body = [
            line.replace("(id)", "(other)") if "PIPE_V" in line else line
            for line in body
        ]
    elif case == "host":
        body = ["return 2 * 4096;"]
    elif case in {"control", "dma_out_flag"}:
        body, buffers = (
            ["SetFlag<HardEvent::V_MTE3>(0);", "WaitFlag<HardEvent::V_MTE3>(0);"],
            {},
        )
    elif case in {"cross_core", "cross_only"}:
        body, buffers = (
            ["CrossCoreSetFlag<4,PIPE_FIX>(2);", "CrossCoreWaitFlag<4,PIPE_MTE2>(2);"],
            {},
        )
    elif "component" in case:
        body = (
            ["Transfer(panel);"]
            if case != "disconnected_component"
            else ["CopyInput(panel);"]
        )
        extra["src/tile.hpp"] = ["void Transfer(float *panel) {", *valid, "}"]
    lines = ["void GetWorkspaceSize() {", *body, "}"]
    sites = [f"{source}#GetWorkspaceSize:1-{len(lines) - (case == 'cut_range')}"]
    if case == "other_function":
        lines += ["void Diagnostic() {", *flags, "}"]
    (root / source).write_text("\n".join(lines), encoding="utf-8")
    run = root / "test/T01-stage.json"
    report = json.loads(run.read_text(encoding="utf-8"))
    report["files"][source] = digest(root / source)
    for file, component in extra.items():
        (root / file).write_text("\n".join(component), encoding="utf-8")
        sites.append(f"{file}#Transfer:1-{len(component)}")
        if case != "unbound_component":
            report["files"][file] = digest(root / file)
    if case not in {"no_review", "a2_flags", "dsl", "cross_only", "host"}:
        report["a5_sync"] = {"buffers": buffers}
        if case != "no_sites":
            report["a5_sync"]["sites"] = sites
        if case == "control":
            reason = "确认指令流已排空，没有交接片上缓冲"
            events = {f"{source}:{n}": reason for n in (2, 3)}
            report["a5_sync"]["control_events"] = events
    run.write_text(json.dumps(report), encoding="utf-8")
    record = (root / "docs/validation/T01.md").read_text(encoding="utf-8")
    for stage in ("T01/S0", None):
        if error:
            with pytest.raises(ValueError, match=error):
                validator.check_stage_design(root, workflow, "T01", record, stage=stage)
        else:
            assert validator.check_stage_design(
                root, workflow, "T01", record, stage=stage
            )


def test_failed_quick_precision_blocks_acceptance(inputs):
    root, _ = inputs
    p = root / "docs/validation/T01.md"
    p.write_text(
        measured_implementation(root, "T01", staged=False).replace(
            "| PASS | PASS | PASS |", "| PASS | FAIL | FAIL |"
        ),
        encoding="utf-8",
    )
    assert check(inputs)


def test_design_is_language_neutral_and_template_identity_matches(inputs):
    root, _ = inputs
    p = root / "docs/design/T01.md"
    p.write_text(valid_design() + "\nCatlass::Gemm<DispatchPolicy>\n", encoding="utf-8")
    assert any("implementation-language" in e for e in check(inputs))
    p.write_text(valid_design().replace("Score T01", "Score T02"), encoding="utf-8")
    assert any("selected template" in e for e in check(inputs))


def test_added_chip_rule_cannot_silently_be_ignored(inputs):
    _, knowledge = inputs
    p = knowledge / "knowledge/ops/catlass/guides/design/stage_design_atlas_a2_a3.md"
    p.write_text(p.read_text() + "\n### R11 new rule\n", encoding="utf-8")
    assert any("R11" in e for e in check(inputs))


def test_missing_language_blocks_implementation(inputs):
    root, _ = inputs
    p = root / "docs/workflow.json"
    data = json.loads(p.read_text())
    data["implementation_language"] = "pending"
    p.write_text(json.dumps(data), encoding="utf-8")
    assert any("language" in e for e in check(inputs))


@pytest.mark.parametrize(
    "reuse_slots", [True, False], ids=["two-slots", "one-slot-per-block"]
)
def test_workspace_discriminates_precision_passing_implementations(inputs, reuse_slots):
    """Run both host implementations and exercise the slice, full and transition gates."""
    import subprocess

    from stage_records import current_record
    from validate_workflow import resume_context
    from workflow_io import digest

    root, knowledge = inputs
    data = branch_state("implementation", count=1)
    project(root, data, staged=True)
    design = "docs/design/T01.md"
    (root / design).write_text(valid_design(), encoding="utf-8")
    data["templates"]["T01"]["evidence"]["design_accepted"] = receipt(root, design)
    marker = root / "docs/workflow.json"
    marker.write_text(json.dumps(data), encoding="utf-8")
    batch = current_record(data, "T01")
    source, build = "src/tiling.py", "build/stage.py"
    expression = "2" if reuse_slots else "(length + 63) // 64"
    code = f"""import json
def workspace_slots(length):
    return {expression}

def run(length):
    slots = workspace_slots(length)
    area = bytearray(slots * 4096)
    buf = memoryview(area).cast("i")
    actual = []
    for block, start in enumerate(range(0, length, 64)):
        offset = (block % slots) * 1024
        count = min(64, length - start)
        for i in range(count):
            buf[offset+i] = (start+i)*2
        actual.extend(buf[offset:offset+count])
    assert actual == [i*2 for i in range(length)]
    return len(area)
print(json.dumps({{f"S={{s}}/user_workspace_B":run(s) for s in (65,129)}}))
"""
    for name in (source, build):
        (root / name).write_text(code, encoding="utf-8")
    measured = json.loads(
        subprocess.check_output([sys.executable, "-I", str(root / build)])
    )
    record = measured_implementation(root, "T01").replace(
        "src/kernel.cpp#GetWorkspaceSize", source + "#workspace_slots"
    )
    request = binding_request(root, record, batch)
    request["bindings"].update(source=[source], build=[build])
    request["knowledge_root"] = str(knowledge)
    result = root / "test/T01-stage.json"
    report = {
        "stage": "T01/S0",
        "build": build,
        "files": {p: digest(root / p) for p in (source, build)},
        "observed": measured,
    }
    result.write_text(json.dumps(report), encoding="utf-8")
    pending = record.replace(
        "| PASS | PASS | PASS |", "| PASS | PASS | 待执行：核对资源行为 |"
    )
    (root / batch).write_text(pending, encoding="utf-8")
    view = resume_context(data, root, "T01")
    assert (
        "当前切片设计核对通过" if reuse_slots else "expected 8192, observed 12288"
    ) in view
    (root / batch).write_text(record, encoding="utf-8")
    args = {
        "template_id": "T01",
        "entry_path": root / "docs/design.md",
        "knowledge_root": knowledge,
    }
    for scope in ({"stage": "T01/S0"}, {}):
        errors = validator.validate(
            root / design, marker, root / batch, **args, **scope
        )
        if reuse_slots:
            assert not errors
        else:
            assert "S=129/user_workspace_B: expected 8192, observed 12288" in str(
                errors
            )
    request_path = root / "request.json"
    request_path.write_text(json.dumps(request), encoding="utf-8")
    transition = subprocess.run(
        [
            sys.executable,
            "-X",
            "utf8",
            str(ROOT / "catlass-op-interface/scripts/transition_workflow.py"),
            "--workflow",
            str(marker),
            "--template-id",
            "T01",
            "--request",
            str(request_path),
            "--event",
            "implementation_accepted",
        ],
        check=False,
        capture_output=True,
        encoding="utf-8",
    )
    after = json.loads(marker.read_text(encoding="utf-8"))
    if reuse_slots:
        assert transition.returncode == 0, transition.stdout + transition.stderr
        node = after["templates"]["T01"]
        assert node["stage"] == "validation"
        assert (
            "test/T01-stage.json"
            in node["evidence"]["implementation_accepted"]["files"]
        )
    else:
        assert transition.returncode != 0 and "observed 12288" in transition.stdout
        assert after == data


@pytest.mark.parametrize(
    "change,reason",
    [
        ("symbol", "source mapping not found"),
        ("file", "source mapping not found"),
        ("anchor", "unique heading"),
        ("build", "binding changed"),
        ("source", "binding changed"),
        ("no-output", "缺少本次实测值"),
        ("wrong-stage", "another Stage"),
        ("verdict", "预期与已验收设计不符"),
        ("copied", "预期与已验收设计不符"),
        ("omitted", "missing Stage design checks"),
        ("missing-stage", "missing Stage design checks"),
    ],
)
def test_incomplete_or_stale_stage_checks_fail(inputs, change, reason):
    root, _ = inputs
    record = root / "docs/validation/T01.md"
    run = root / "test/T01-stage.json"
    if change in {"symbol", "file", "anchor"}:
        old, new = {
            "symbol": ("GetWorkspaceSize", "DoesNotExist"),
            "file": ("src/kernel.cpp#", "src/absent.cpp#"),
            "anchor": ("设计#5. 用户额外 workspace", "设计#未验收条款"),
        }[change]
        record.write_text(
            record.read_text(encoding="utf-8").replace(old, new), encoding="utf-8"
        )
    elif change in {"source", "build"}:
        path = root / ("build/kernel.bin" if change == "build" else "src/kernel.cpp")
        path.write_bytes(path.read_bytes() + b"\n")
    elif change in {"copied", "omitted"}:
        old = '"S=129/user_workspace_B": 8192'
        if change == "copied":
            run.write_text(
                run.read_text(encoding="utf-8").replace(
                    old, old.replace("8192", "12288")
                ),
                encoding="utf-8",
            )
        before = record.read_text(encoding="utf-8")
        record.write_text(
            before.replace(old, old.replace("8192", "12288"))
            if change == "copied"
            else before.replace(", " + old, ""),
            encoding="utf-8",
        )
    elif change == "verdict":
        text = record.read_text(encoding="utf-8").replace(
            '"S=129/user_workspace_B": 8192', '"S=129/user_workspace_B": "PASS"'
        )
        record.write_text(text, encoding="utf-8")
    elif change == "missing-stage":
        design = root / "docs/design/T01.md"
        original = design.read_text(encoding="utf-8")
        start = original.index("### S0 ")
        end = original.index("## 5.")
        design.write_text(
            original[:end]
            + original[start:end].replace("### S0 ", "### S1 ")
            + original[end:],
            encoding="utf-8",
        )
        data = json.loads((root / "docs/workflow.json").read_text(encoding="utf-8"))
        data["templates"]["T01"]["evidence"]["design_accepted"] = receipt(
            root, "docs/design/T01.md"
        )
        validator.check_stage_design(
            root, data, "T01", record.read_text(encoding="utf-8"), stage="T01/S0"
        )
        with pytest.raises(ValueError, match=reason):
            validator.check_stage_design(
                root, data, "T01", record.read_text(encoding="utf-8")
            )
        return
    else:
        r = json.loads(run.read_text(encoding="utf-8"))
        if change == "no-output":
            r["observed"].pop("S=129/user_workspace_B")
        else:
            r["stage"] = "T02/S0"
        run.write_text(json.dumps(r), encoding="utf-8")
    assert reason in str(check(inputs))
