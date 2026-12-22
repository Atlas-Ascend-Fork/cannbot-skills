# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""从用户目录重放细流水、跨形状分派、布局与物理评价。"""

import json
from pathlib import Path
import re
import subprocess
import sys

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "assets/examples"
MODEL = ROOT / "scripts/model_opt"
GRAPH = ("-m", "accel_model.app.cli.graph_search")


def run(*args, ok=True):
    proc = subprocess.run(
        [sys.executable, "-IB", *args], capture_output=True, text=True, timeout=300
    )
    assert (proc.returncode == 0) == ok, proc.stdout[-1500:] + proc.stderr
    return proc.stdout if ok else proc.stderr


def load(file):
    return json.loads(Path(file).read_text())


def test_fine_pipeline_and_replay(tmp_path):
    exp = EXAMPLES / "pipeline-search/experiment.yaml"
    run(*GRAPH, "--experiment", exp, "--output", "pipeline")
    out = tmp_path / "pipeline/row_sum"
    result = load(out / "search.json")
    coverage = result["coverage"]
    assert 1 < coverage["attempted"] <= yaml.safe_load(exp.read_text())["budget"]
    assert coverage["attempted"] < coverage["space"] and not coverage["exhaustive"]
    replay = json.loads(run(*GRAPH, "--replay-pipeline", out / "plan.json"))
    assert replay["numeric"]["executed"] > 0
    assert (
        0 < replay["cycles"] == result["replay_cycles"] <= result["best_whole_cycles"]
    )


@pytest.mark.parametrize("mode", ["knapsack", "z3"])
def test_documented_pipeline_schedule(tmp_path, copy_example, mode):
    # 直接读取文档配置，防止示例的分片宽度与实际语义图脱节。
    guide = (ROOT / "references/framework/fine-pipeline-search.md").read_text()
    blocks = [
        yaml.safe_load(block)
        for block in re.findall(r"^```yaml\n(.*?)^```", guide, re.M | re.S)
    ]
    experiment = (
        copy_example(EXAMPLES / "pipeline-search", tmp_path / "model")
        / "experiment.yaml"
    )
    spec = yaml.safe_load(experiment.read_text())
    assert spec in blocks
    (override,) = [
        block
        for block in blocks
        if isinstance(block, dict) and block.get("schedule", {}).get("mode") == mode
    ]
    spec.update(override)
    experiment.write_text(yaml.safe_dump(spec, allow_unicode=True, sort_keys=False))
    run(*GRAPH, "--experiment", experiment, "--output", "result")
    case = tmp_path / "result/row_sum"
    search = load(case / "search.json")
    assert search["mode"] == mode and 0 < search["model_calls"] <= spec["budget"]
    replay = json.loads(run(*GRAPH, "--replay-pipeline", case / "plan.json"))
    assert replay["resources_released"] and replay["event_times_equal"]
    assert replay["numeric"]["executed"] > 0 and replay["cycles"] == search["best"]


def test_template_policy_and_holdout(tmp_path, copy_example):
    copy_example(EXAMPLES / "algorithm-search", "family")
    run(*GRAPH, "--experiment", "family/experiment.yaml", "--output", "results")
    result = load("results/report.json")
    assert result["passed"] and all(d["passed"] for d in result["dispatch_checks"])
    assert {row["family"] for row in result["ranking"] if row["passed"]} == {
        "rows",
        "partials",
    }
    (holdout,) = [d for d in result["dispatch_checks"] if d["role"] == "holdout"]
    policy = (
        *GRAPH,
        "--apply-domain-policy",
        "results/policy.json",
        "--input",
        "family/input.yaml",
    )
    run(*policy, "--output", "checked")
    actual = load("checked/replay.json")
    for key in ("params", "cycles", "source_signature", "recipe"):
        assert actual[key] == holdout[key]
    assert actual["resources_released"] and actual["event_times_equal"]
    # 改变运行成本后必须重新冻结，不能沿用已保存的策略。
    costs = Path("family/costs.yaml")
    spec = yaml.safe_load(costs.read_text())
    spec["call_cycles"] += 1
    costs.write_text(yaml.safe_dump(spec, allow_unicode=True))
    failure = run(*policy, "--output", "stale", ok=False)
    assert "differ" in failure or "changed" in failure


def test_static_layout_windows(tmp_path):
    run(
        "-m",
        "accel_model.app.cli.buffer_layout",
        "--manifest",
        EXAMPLES / "bank-layout.yaml",
        "--output",
        "layout.json",
    )
    record = load("layout.json")
    assert record["search"]["states"] > 1
    assert (
        record["search"]["proven_for_windows"]
        and not record["search"]["proven_for_case"]
    )
    assert record["slots"][0]["views"][0]["pitch"] in (224, 256)


def use_shared_service():
    # 单独的合成实验，原示例的独立带宽假设保持不变。
    op = Path("model/definition/operator.yaml")
    config = yaml.safe_load(op.read_text())
    config["physical_execution"]["execution"]["memory_service"] = "shared"
    op.write_text(yaml.safe_dump(config, sort_keys=False))


def test_physical_partition_and_evidence(tmp_path, copy_example):
    copy_example(EXAMPLES / "physical", "model")
    bad = run(
        MODEL / "auto_partition.py",
        "model",
        "--mode",
        "evaluate",
        "--output-dir",
        "independent",
        ok=False,
    )
    assert "shared" in bad
    use_shared_service()
    run(
        MODEL / "auto_partition.py",
        "model",
        "--mode",
        "tune",
        "--output-dir",
        "physical",
    )
    summary = load("physical/summary.json")
    assert (
        summary["scope"] == "all_physical_engines" and summary["status"] == "completed"
    )
    checked = json.loads(
        run(MODEL / "check_evidence.py", "physical/record.json", "--root", "physical")
    )
    assert checked["record_status"] == "consistent"
    assert checked["cycles"] == summary["selected_cycles"] > 0


def test_physical_cache_validates_model_and_saved_artifacts(tmp_path, copy_example):
    copy_example(EXAMPLES / "physical", "model")
    use_shared_service()
    command = (
        MODEL / "auto_partition.py",
        "model",
        "--mode",
        "evaluate",
        "--cache-dir",
        "cache",
        "--output-dir",
    )
    run(*command, "original")
    original = load("original/summary.json")
    assert original["reuse"]["stores"] == original["budget"]["confirmed_calls"] == 1
    (entry,) = Path("cache").glob("*/entry.json")
    Path("model/README.md").write_text("仅修改展示，不影响模型。")
    run(*command, "repeat")
    repeat = load("repeat/summary.json")
    assert repeat["reuse"]["hits"] == 1 and repeat["budget"]["confirmed_calls"] == 0
    assert repeat["selected_cycles"] == original["selected_cycles"]
    assert not load("repeat/result.json")["backend_attempted"]
    checked = run(MODEL / "check_evidence.py", "repeat/record.json", "--root", "repeat")
    assert json.loads(checked)["record_status"] == "consistent"

    # 破坏一份工件后必须明确拒绝，不能覆盖原条目。
    artifact = entry.parent / "record.json"
    artifact.write_text("{}")
    run(*command, "damaged", ok=False)
    assert load("damaged/summary.json")["status"] == "invalid_cache"
    assert artifact.read_text() == "{}"

    # 修改成本来源后使用独立身份，不再访问损坏的旧条目。
    path = Path("model/definition/costs.yaml")
    path.write_text(path.read_text().replace("value: 240", "value: 246"))
    run(*command, "repriced")
    updated = load("repriced/summary.json")
    assert updated["reuse"]["hits"] == 0 and updated["budget"]["confirmed_calls"] == 1
    assert len(list(Path("cache").glob("*/entry.json"))) == 2
