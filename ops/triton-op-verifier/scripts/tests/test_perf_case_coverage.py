# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

import check_launch_path as gate


@pytest.mark.parametrize(
    ("ids", "total", "expected_code"),
    [
        ([2, 1], 2, 0),
        ([1], 2, 1),
        ([1], 1, 1),
        ([1, 1], 2, 1),
        ([1, 3], 2, 1),
        ([True, 2], 2, 1),
        ([1, 2, 3], 3, 1),
    ],
)
def test_fusion_checks_performance_against_verified_cases(
    tmp_path, ids, total, expected_code
):
    contract = dict(
        single_launch_required=True,
        max_kernel_launches=1,
        delivery_path=gate.DELIVERY_PATH,
        golden_source="auto",
        golden_device="npu",
    )
    (tmp_path / "precheck.json").write_text(json.dumps(contract))
    (tmp_path / "dev").mkdir()
    baseline = tmp_path / "dev/baseline.py"
    baseline.write_text("@jit\ndef first(): pass\n@jit\ndef second(): pass\n")
    sha = hashlib.sha256(baseline.read_bytes()).hexdigest()
    verify = dict(total_cases=2, passed_cases=2, failures=[], implementation_sha256=sha)
    (tmp_path / "verify.json").write_text(json.dumps(verify))
    output = tmp_path / "output/iter_0"
    output.mkdir(parents=True)
    rows = [dict(case_idx=i, speedup_vs_torch=1.1, status="pass") for i in ids]
    (output / "perf_result.json").write_text(
        json.dumps(dict(total_cases=total, per_shape_results=rows, implementation_sha256=sha))
    )
    result = subprocess.run(
        [
            sys.executable,
            str(Path(gate.__file__)),
            "--op-dir",
            str(tmp_path),
            "--phase",
            "fusion",
            "--baseline",
            "dev/baseline.py",
            "--baseline-verify",
            "verify.json",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == expected_code, result.stdout + result.stderr
    if expected_code:
        assert "expected" in result.stderr + result.stdout


@pytest.mark.parametrize("counts", [
    {"passed_cases": 0, "failed_cases": 1}, {"passed_cases": True}, {"failed_cases": False}
])
def test_fusion_rejects_conflicting_summary(tmp_path, counts):
    out = tmp_path / "output/iter_0"
    out.mkdir(parents=True)
    row = dict(case_idx=1, speedup_vs_torch=1.1, status="pass")
    (out / "perf_result.json").write_text(json.dumps(
        dict(total_cases=1, per_shape_results=[row], implementation_sha256='abc', **counts)
    ))
    with pytest.raises(ValueError, match="expected"):
        gate.check_multikernel_perf_floor(tmp_path, "fusion", 1.0, verification={
            "path": "verify.json", "total_cases": 1, "executed_baseline_sha256": "abc",
        })


@pytest.mark.parametrize(("ids", "passes"), [
    ([3, 1, 2], True), ([2, 1], False), ([1], False), ([1, 2, 4], False), ([1, 1, 3], False),
])
def test_verified_iteration_full_coverage(tmp_path, ids, passes):
    current = tmp_path / "output/iter_1"
    later = tmp_path / "output/iter_2"
    for folder, scores, rows in ((current, 1.1, ids), (later, 2.0, [1, 2, 3])):
        folder.mkdir(parents=True)
        (folder / "perf_result.json").write_text(json.dumps({
            "implementation_sha256": "abc", "total_cases": len(rows), "per_shape_results": [
                {"case_idx": i, "speedup_vs_torch": scores} for i in rows],
        }))
    verify = {"path": "output/iter_1/verify/verify_result.json", "total_cases": 3,
              "executed_baseline_sha256": "abc"}

    def run():
        return gate.check_multikernel_perf_floor(tmp_path, "fusion", 1, verification=verify)

    if passes:
        result = run()
        assert result["iter"] == "iter_1"
        perf = current / "perf_result.json"
        report = json.loads(perf.read_text())
        report["per_shape_results"][0]["speedup_vs_torch"] = 0.8
        perf.write_text(json.dumps(report))
        with pytest.raises(ValueError, match="below per-case floor"):
            run()
        report["implementation_sha256"] = "different"
        perf.write_text(json.dumps(report))
        with pytest.raises(ValueError, match="different baseline"):
            run()
        perf.unlink()
        with pytest.raises(ValueError, match="missing baseline performance"):
            run()
    else:
        with pytest.raises(ValueError):
            run()


def test_fusion_rejects_changed_or_unbound_reference_inputs(tmp_path):
    out = tmp_path / "output/iter_0"
    out.mkdir(parents=True)
    (out.parent / ".baseline_anchor.json").write_text(json.dumps({"input_sha256": "a" * 64}))
    report = dict(implementation_sha256="abc", total_cases=1, passed_cases=1, failures=[])
    vf = out / "verify_result.json"
    vf.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="frozen inputs"):
        gate.check_baseline_verify(tmp_path, str(vf), [{"sha256": "abc"}])
    vf.write_text(json.dumps(dict(report, input_sha256="a" * 64)))
    verified = gate.check_baseline_verify(tmp_path, str(vf), [{"sha256": "abc"}])
    (out / "perf_result.json").write_text(json.dumps(dict(report, input_sha256="b" * 64)))
    with pytest.raises(ValueError, match="different inputs"):
        gate.check_multikernel_perf_floor(tmp_path, "fusion", 1, verification=verified)


@pytest.mark.parametrize("detached", [False, True])
@pytest.mark.parametrize("digest", [None, "wrong", "matching"])
def test_performance_hash_required_for_all_report_layouts(tmp_path, detached, digest):
    out = tmp_path / "output/iter_0"
    out.mkdir(parents=True)
    report = {"total_cases": 1, "per_shape_results": [{"case_idx": 1, "speedup_vs_torch": 1.1}]}
    if digest is not None:
        report["implementation_sha256"] = digest
    (out / "perf_result.json").write_text(json.dumps(report))
    verification = {"path": "verify.json" if detached else "output/iter_0/verify/verify_result.json",
                    "total_cases": 1, "executed_baseline_sha256": "matching"}
    if digest == "matching":
        assert gate.check_multikernel_perf_floor(tmp_path, "fusion", 1, verification=verification)["iter"] == "iter_0"
    else:
        with pytest.raises(ValueError, match="SHA-256|different baseline"):
            gate.check_multikernel_perf_floor(tmp_path, "fusion", 1, verification=verification)
