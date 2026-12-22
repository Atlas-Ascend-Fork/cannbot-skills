# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""脱离设备检查计时口径、数据流违例和配对判定。"""

import json
from pathlib import Path
import subprocess
import sys

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
METRICS = "diagnostics/mfu_mbu.py"
GAPS = "diagnostics/pipe_gaps.py"


def run(script, *args, ok=True):
    proc = subprocess.run(
        [sys.executable, "-IB", SCRIPTS / script, *args],
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert (proc.returncode == 0) == ok, proc.stdout + proc.stderr
    return proc.stdout + proc.stderr


def test_utilization_and_csv(tmp_path, copy_example):
    op = tmp_path / "sample"
    copy_example(ROOT / "assets/examples/matmul", op)
    run(METRICS, op, "--shape-yaml", op / "case.yaml", "--json")
    path = tmp_path / "mfu_mbu.json"
    original = path.read_bytes()
    record = json.loads(original)["cases"]
    assert record["time_source"].startswith("run_native_case")
    cycles = record["T_cycles"]
    assert cycles > 0 and record["flops"] == 2 * 256 * 256 * 128
    assert record["bytes_in"] == record["bytes_out"] == 131072
    hbm = record["hbm"]
    expected = (
        131072 / hbm["read_bytes_per_cycle"] + 131072 / hbm["write_bytes_per_cycle"]
    ) / cycles
    assert record["MBU"] == pytest.approx(expected)
    assert not (op / "output").exists()
    csv = tmp_path / "batch.csv"
    csv.write_text(f"M,N,K,T\n256,256,128,{cycles}\n256,256,128,{cycles * 2}\n")
    run(METRICS, op, "--csv", csv, "--t-column", "T", "--json", "batch.json")
    a, b = json.loads(Path("batch.json").read_text())["cases"]
    assert a["MFU"] == record["MFU"] == 2 * b["MFU"]
    assert a["MBU"] == record["MBU"] == 2 * b["MBU"]
    run(METRICS, op, "--csv", csv, "--t-column", "T", "--json", ok=False)
    assert path.read_bytes() == original


def test_no_cube_and_invalid_duration(tmp_path, copy_example):
    op = tmp_path / "vec"
    copy_example(ROOT / "assets/examples/matmul", op)
    (op / "metrics.py").write_text(
        "def flops(shape, hw): return 0\n"
        "def bytes_in(shape, hw): return 32\n"
        "def bytes_out(shape, hw): return 16\n"
    )
    args = [op, "--shape-yaml", op / "case.yaml", "--t-cycles"]
    run(METRICS, *args, "100", "--json")
    record = json.loads(Path("mfu_mbu.json").read_text())["cases"]
    assert record["MFU"] is None and record["mfu_reason"] and record["MBU"] > 0
    run(METRICS, *args, "0", ok=False)
    run(METRICS, *args, "100", "--json", "../escape.json", ok=False)


def test_merge_overlaps_and_preserve_engine_scope(tmp_path):
    trace = tmp_path / "graph.json"
    events = [
        dict(
            ph="X",
            pid="graph",
            tid=1,
            cat="M",
            ts=start / 1000,
            dur=(end - start) / 1000,
            args=dict(engine=engine, start_cycle=start, end_cycle=end),
        )
        for engine, start, end in (("A", 1, 5), ("A", 4, 7), ("B", 0, 10))
    ]
    trace.write_text(json.dumps(dict(timestamp_unit="us", traceEvents=events)))
    assert "--engine" in run(GAPS, trace, "--total", "10", ok=False)
    report = run(GAPS, trace, "--engine", "A", "--total", "10")
    assert "busy 6 =" in report and "idle 4 =" in report
    assert "busy 10 =" in run(GAPS, trace, "--engine", "B", "--total", "10")
    del events[0]["args"]["end_cycle"]
    trace.write_text(json.dumps(dict(timestamp_unit="us", traceEvents=events)))
    assert "end_cycle" in run(GAPS, trace, "--engine", "A", ok=False)


def test_completion_edge_violation(tmp_path):
    definition = tmp_path / "definition"
    definition.mkdir()
    flow = [{"from": "a", "output": "signal", "to": "b", "input": "ready"}]
    kernels = dict(
        a=dict(signals=dict(signal="$emit"), body=[dict(vec=dict(id="emit"))]),
        b=dict(body=[dict(vec=dict(id="read", after=["ready"]))]),
    )
    (definition / "operator.yaml").write_text(
        yaml.safe_dump(dict(pipeline=dict(dataflow=flow)))
    )
    (definition / "dag.yaml").write_text(
        yaml.safe_dump(dict(task_graph={}, kernels=kernels))
    )
    params = tmp_path / "params.json"
    params.write_text(
        json.dumps(dict(critical_core_params=dict(num_tasks=1, num_groups=1)))
    )
    trace = tmp_path / "trace.json"
    events = [
        dict(ph="X", ts=t, dur=2, args=dict(stage=stage, group=0, ptid=0, dag_id=label))
        for stage, label, t in (("a", "emit", 1), ("b", "read", 3))
    ]
    args = [
        "new_operator/check_deps.py",
        tmp_path,
        "--params",
        params,
        "--trace",
        trace,
    ]
    trace.write_text(json.dumps(dict(traceEvents=events)))
    assert "PASS：" in run(*args)
    events[1]["ts"] = 2
    trace.write_text(json.dumps(dict(traceEvents=events)))
    assert "producer_end=3 consumer_ts=2" in run(*args, ok=False)


def test_paired_samples_need_independent_sessions(tmp_path):
    csv = tmp_path / "samples.csv"
    args = ["model_opt/paired_timings.py", csv, "--target-case", "main"]
    rows = ["case,layout,session,pair,baseline_us,candidate_us"]
    for session, expected in (("one", "inconclusive"), ("two", "pass")):
        rows.extend(f"main,layout,{session},{n},10,9" for n in range(8))
        csv.write_text("\n".join(rows) + "\n")
        assert json.loads(run(*args))["decisions"]["layout"]["timing"] == expected
    csv.write_text("\n".join(rows + [rows[-1]]) + "\n")
    assert "重复配对" in run(*args, ok=False)
