# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

"""Exit-specific evidence gates: handoffs are not completion."""

import sys
from pathlib import Path

import pytest

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "catlass-op-interface/tests")
)
from workflow_fixtures import branch_state, formal, table, task
from workflow_io import load_tool

validate = load_tool("catlass-op-test", "validate_validation").validate


def test_undertarget_result_can_reach_optimization_but_not_complete():
    data = branch_state()
    assert not validate(formal(), data, "performance_review", template_id="T01")
    assert any(
        "not met" in e
        for e in validate(formal(), data, "validation_accepted", template_id="T01")
    )


def test_failed_candidate_needs_failure_identity_not_fake_v1_v2():
    data = branch_state("implementation")
    data["templates"]["T01"]["task"] = task()
    record = "# T01 C01\n版本 source-v2；失败原因：编译错误；证据：build.log"
    assert not validate(record, data, "candidate_failed", template_id="T01")
    assert validate(
        record.replace("C01", "C02"), data, "candidate_failed", template_id="T01"
    )


@pytest.mark.parametrize(
    "old,new",
    [
        ("12, 12, 12, 12, 12, 12", "12, 12, 12, 12, 12, 11"),
        ("12, 12, 12, 12, 12, 12", "NaN, 12, 12, 12, 12, 12"),
        ("12, 12, 12, 12, 12, 12", "12, 12, 12, 12, 12"),
        ("| 10 | stable:", "| 20 | stable:"),
        ("| 未达标 |", "| PASS |"),
        ("| PASS | precision.json", "| FAIL | precision.json"),
        ("| T01/T01 |", "| 待执行 |"),
    ],
)
def test_invalid_measurement_or_precision_cannot_be_accepted(old, new):
    assert validate(
        formal().replace(old, new),
        branch_state(),
        "performance_review",
        template_id="T01",
    )


def test_exact_case_coverage():
    record = formal().replace("| C01 | 12,", "| C02 | 12,")
    assert validate(record, branch_state(), "performance_review", template_id="T01")


def test_target_duration_can_include_source_version():
    record = formal().replace("10 us", "10 us (target-v2, revision 3)")
    assert not validate(record, branch_state(), "performance_review", template_id="T01")
    assert validate(
        record.replace("10 us", "10 ms"),
        branch_state(),
        "performance_review",
        template_id="T01",
    )


def test_pending_decision_cannot_complete_even_when_target_is_met():
    data = branch_state("optimization")
    data["templates"]["T01"]["task"] = task()
    assert validate(formal(latency=8), data, "validation_accepted", template_id="T01")


def test_supplement_checks_requested_object_only_and_returns_to_06():
    data = branch_state()
    data["templates"]["T01"]["task"] = {
        **task("supplement"),
        "object": {"role": "baseline", "design": "D0", "source": "S0", "build": "B0"},
        "missing": ["V1"],
        "previous": task(),
    }
    record = formal().split("## V2")[0] + "\nR01 baseline D0 S0 B0 V1\n"
    assert not validate(record, data, "performance_review", template_id="T01")
    assert validate(
        record.replace("S0", "S1"), data, "performance_review", template_id="T01"
    )
    assert validate(record, data, "validation_accepted", template_id="T01")


def test_whole_acceptance_requires_unified_build_and_all_active_templates():
    data = branch_state("complete")
    proof = {"record": "done.md", "files": {"done.md": "0" * 64}}
    for node in data["templates"].values():
        node["evidence"]["completion"] = proof
    data["stage"] = "validation"
    record = (
        formal(latency=8)
        + "\nG1 unified build PASS\n## 整体验收准入\n"
        + table(
            ["模板 ID", "设计与依赖", "V1/V2", "完成证据"],
            [
                (i, "v1", "validation/" + i + ".md", "receipt verified")
                for i in data["templates"]
            ],
        )
    )
    assert not validate(record, data, "validation_accepted")
    assert validate(
        record.replace("G1 unified build PASS", "G1 failed"),
        data,
        "validation_accepted",
    )
    assert validate(record.replace("| T02 |", "| T03 |"), data, "validation_accepted")


def test_sampling_requires_v1_for_the_actual_build(tmp_path):
    from stage_records import current_record
    from workflow_fixtures import binding_request, project
    from workflow_gates import _dependencies
    from workflow_io import receipt

    data = branch_state("validation", count=1)
    project(tmp_path, data, staged=True)
    node = data["templates"]["T01"]
    name = current_record(data, "T01")
    request = binding_request(tmp_path, formal(stage="validation"), name)
    check = load_tool("catlass-op-test", "validate_validation").sampling_check

    for other in ("docs/validation/T02/current.md", "docs/implementation/T01/I01.md"):
        with pytest.raises(ValueError, match="another stage or scope"):
            check(tmp_path, data, "T01", other, request, capture=True)
    with pytest.raises(ValueError, match="current 05 batch"):
        check(
            tmp_path, data, "T01", "docs/validation/T01/V99.md", request, capture=True
        )
    with pytest.raises(ValueError, match="current 05 batch"):
        check(tmp_path, data, "T01", "docs/validation/T01.md", request, capture=True)

    def sample(capture=False):
        return check(tmp_path, data, "T01", name, request, capture=capture)

    import json
    import subprocess

    from workflow_io import SKILLS_ROOT

    marker = tmp_path / "docs/workflow.json"
    marker.write_text(json.dumps(data), encoding="utf-8")
    args = tmp_path / "test/sampling-request.json"
    args.write_text(json.dumps(request), encoding="utf-8")

    def resume():
        return subprocess.run(
            [
                sys.executable,
                "-X",
                "utf8",
                str(SKILLS_ROOT / "catlass-op-interface/scripts/validate_workflow.py"),
                "--workflow",
                str(marker),
                "--resume",
                "T01",
                "--sampling-request",
                str(args),
            ],
            check=False,
            capture_output=True,
            encoding="utf-8",
        )

    stamp = sample(True)
    with pytest.raises(ValueError, match="binding"):
        sample()
    path = tmp_path / name
    original = path.read_text(encoding="utf-8").replace(
        "## V1 全量验收\n", "## V1 全量验收\n" + stamp + "\n"
    )
    path.write_text(original, encoding="utf-8")
    assert sample().startswith("PASS")
    ok = resume()
    assert ok.returncode == 0 and "执行正式 V2" in ok.stdout
    path.write_text(
        original.replace("| PASS | precision.json", "| FAIL | precision.json"),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="did not pass"):
        sample()
    path.write_text(original, encoding="utf-8")
    (tmp_path / "build/kernel.bin").write_text("new build", encoding="utf-8")
    with pytest.raises(ValueError, match="binding"):
        sample()
    blocked = resume()
    assert blocked.returncode == 1 and "暂停 V2" in blocked.stdout
    assert json.loads(marker.read_text(encoding="utf-8")) == data
    # An already accepted batch can be reused without a new stamp only for its bound version.
    path.write_text(formal(stage="validation"), encoding="utf-8")
    name = "docs/validation/T01/V01.md"
    (tmp_path / name).write_bytes(path.read_bytes())
    node["evidence"]["performance_review"] = receipt(
        tmp_path, name, _dependencies(tmp_path, data, "T01", request, formal=True)
    )
    path.write_text("new unfinished work", encoding="utf-8")
    assert sample().startswith("PASS")
    (tmp_path / "src/kernel.cpp").write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="historical"):
        sample()
