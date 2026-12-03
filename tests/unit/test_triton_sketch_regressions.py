# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------
"""Regression tests for sketch model, TTIR trips, and audit identity gates."""

import contextlib
import io
import json
import pathlib
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock


SCRIPTS = (
    pathlib.Path(__file__).resolve().parents[2]
    / "ops/triton-simulator-optimizer/scripts"
)
sys.path.insert(0, str(SCRIPTS))

import sketch_ops  # noqa: E402


EXPECTED_MD5 = "abcdef0123456789abcdef0123456789"
MD5_PREFIX = EXPECTED_MD5[:10]


class PipeTimeModelRegressionTest(unittest.TestCase):
    CHIP = {
        "cube_peak_tflops_fp16_bf16_dense": 1.0,
        "vector_tflops_fp32": 1.0,
        "pipe_view": {"MTE2(C)": {"aggregate_tbs": 1.0}},
    }

    def run_model(self, sketch, chip=None):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            (root / "task.py").write_text(
                "def get_input_groups():\n    return [[]]\n", encoding="utf-8"
            )
            (root / "sketch.json").write_text(json.dumps(sketch), encoding="utf-8")
            output = root / "out.json"
            argv = [
                "profiling.py",
                "--task",
                str(root / "task.py"),
                "--cases",
                "1",
                "--sketch",
                str(root / "sketch.json"),
                "--json",
                str(output),
            ]
            fake_torch = types.SimpleNamespace(manual_seed=lambda _seed: None)
            with (
                mock.patch.dict(sys.modules, {"torch": fake_torch}),
                mock.patch.object(
                    sketch_ops, "load_theory", return_value=chip or self.CHIP
                ),
                mock.patch.object(sys, "argv", argv),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                sketch_ops.pipe_time_model_main()
            return json.loads(output.read_text(encoding="utf-8"))

    def test_alias_failure_is_rejected_with_reason(self):
        result = self.run_model(
            {
                "aliases": {"BAD": "missing_symbol"},
                "kernels": {"k": {"exprs": {"gm_in": "BAD"}}},
            }
        )
        self.assertTrue(result["_meta"]["sketch_verdict"].startswith("rejected:"))
        self.assertNotEqual(result["_meta"]["sketch_verdict"], "accepted")
        self.assertIn("missing_symbol", result["_meta"]["sketch_error"])

    def test_negative_workload_is_rejected(self):
        result = self.run_model({"kernels": {"k": {"exprs": {"gm_in": "-1"}}}})
        self.assertTrue(result["_meta"]["sketch_verdict"].startswith("rejected:"))
        self.assertIn("工作量", result["_meta"]["sketch_error"])

    def test_nonpositive_compute_rate_is_rejected(self):
        chip = dict(self.CHIP, cube_peak_tflops_fp16_bf16_dense=0.0)
        result = self.run_model(
            {"kernels": {"k": {"exprs": {"c_flop": "1"}}}}, chip=chip
        )
        self.assertTrue(result["_meta"]["sketch_verdict"].startswith("rejected:"))
        self.assertIn("理论速率", result["_meta"]["sketch_error"])

    def test_zero_workload_remains_a_valid_model(self):
        self.assertEqual(sketch_ops.validated_model_time(0, 100, "empty.pipe"), 0.0)

    def test_board_option_is_explicitly_rejected_before_task_import(self):
        argv = ["profiling.py", "--task", "does-not-exist.py", "--board", "board.json"]
        stderr = io.StringIO()
        with (
            mock.patch.object(sys, "argv", argv),
            contextlib.redirect_stderr(stderr),
            self.assertRaises(SystemExit) as raised,
        ):
            sketch_ops.pipe_time_model_main()
        self.assertEqual(raised.exception.code, 2)
        self.assertIn("--board", stderr.getvalue())
        self.assertIn("尚未实现", stderr.getvalue())


class TTIRTripRegressionTest(unittest.TestCase):
    def test_zero_trip_loop_counts_zero(self):
        text = """tt.func @k(%arg0: !tt.ptr<f32>) {
  %c0_i32 = arith.constant 0 : i32
  %c1_i32 = arith.constant 1 : i32
  scf.for %i = %c0_i32 to %c0_i32 step %c1_i32 {
    %v = tt.load %arg0 : !tt.ptr<f32>
  }
  tt.return
}"""
        lines = sketch_ops.split_functions(text)["k"]
        rows, unresolved = sketch_ops.account_ttir(lines, {})
        self.assertEqual(unresolved, 0)
        self.assertEqual(rows[0]["count"], 0.0)
        self.assertEqual(rows[0]["volume_mb"], 0.0)

    def test_dynamic_inner_step_is_pending_without_symbol(self):
        text = """tt.func @k(%arg0: !tt.ptr<f32>, %step: index) {
  %c0_i32 = arith.constant 0 : i32
  %c1_i32 = arith.constant 1 : i32
  %c8_i32 = arith.constant 8 : i32
  scf.for %task = %c0_i32 to %c1_i32 step %c1_i32 {
    scf.for %i = %c0_i32 to %c8_i32 step %step {
      %v = tt.load %arg0 : !tt.ptr<f32>
    }
  }
  tt.return
}"""
        lines = sketch_ops.split_functions(text)["k"]
        rows, _ = sketch_ops.account_ttir(lines, {})
        self.assertIsNone(rows[0]["count"])
        self.assertIn("step", rows[0]["trip_symbols"])

    def test_dynamic_inner_step_is_resolved_not_multiplied_as_trip(self):
        text = """tt.func @k(%arg0: !tt.ptr<f32>, %step: index) {
  %c0_i32 = arith.constant 0 : i32
  %c1_i32 = arith.constant 1 : i32
  %c8_i32 = arith.constant 8 : i32
  scf.for %task = %c0_i32 to %c1_i32 step %c1_i32 {
    scf.for %i = %c0_i32 to %c8_i32 step %step {
      %v = tt.load %arg0 : !tt.ptr<f32>
    }
  }
  tt.return
}"""
        lines = sketch_ops.split_functions(text)["k"]
        rows, _ = sketch_ops.account_ttir(lines, {"step": 2})
        self.assertEqual(rows[0]["count"], 4.0)
        self.assertEqual(rows[0]["trip_symbols"], [])


class PeakGapAuditIdentityTest(unittest.TestCase):
    SPEC = {
        "soc": "Ascend950",
        "cube_core_cnt": 1,
        "vector_core_cnt": 1,
        "cube_peak_tflops_fp16_bf16_dense": 1.0,
        "vector_tflops_fp32": 1.0,
        "pipe_view": {
            "MTE3(V)": {"per_core_gbs": 100.0, "aggregate_tbs": 0.1, "hbm_shared": True}
        },
    }

    def run_peak(
        self, audit, case="c1", expect_md5=EXPECTED_MD5, sketch_fingerprint=MD5_PREFIX
    ):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            sketch = {"kernels": {"target": {"exprs": {"gm_out": "1024"}}}}
            if sketch_fingerprint is not None:
                sketch["code_md5_prefix"] = sketch_fingerprint
            values = {
                "spec.json": self.SPEC,
                "sketch.json": sketch,
                "audit.json": audit,
            }
            for name, value in values.items():
                (root / name).write_text(json.dumps(value), encoding="utf-8")
            output = root / "out.json"
            argv = [
                "profiling.py",
                "--spec",
                str(root / "spec.json"),
                "--sketch",
                str(root / "sketch.json"),
                "--kernel",
                "target",
                "--audit-json",
                str(root / "audit.json"),
                "--json",
                str(output),
            ]
            if case is not None:
                argv += ["--case", case]
            if expect_md5 is not None:
                argv += ["--expect-md5", expect_md5]
            with (
                mock.patch.object(sys, "argv", argv),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                sketch_ops.peak_gap_table_main()
            result = json.loads(output.read_text(encoding="utf-8"))
            row = next(item for item in result["rows"] if item["pipe"] == "MTE3(V)")
            return result, row

    @staticmethod
    def valid_audit():
        return {
            "kernel": "target",
            "case": "c1",
            "code_md5_prefix": MD5_PREFIX,
            "speed": [["UB→GM", "50 GB/s"]],
        }

    def test_matching_identity_allows_audit_rate(self):
        result, row = self.run_peak(self.valid_audit())
        self.assertEqual(row["measured_rate"], 50e9)
        self.assertEqual(row["measured_source"], "resource_audit MFU")
        self.assertTrue(result["audit_identity"]["accepted"])

    def test_sketch_fingerprint_is_the_safe_default_expected_md5(self):
        result, row = self.run_peak(self.valid_audit(), expect_md5=None)
        self.assertEqual(row["measured_rate"], 50e9)
        self.assertTrue(result["audit_identity"]["accepted"])
        self.assertEqual(result["audit_identity"]["expected_code_md5"], MD5_PREFIX)

    def test_legacy_audit_without_identity_fails_closed_with_reason(self):
        result, row = self.run_peak(
            {"speed": [["UB→GM", "50 GB/s"]]},
            case=None,
            expect_md5=None,
            sketch_fingerprint=None,
        )
        self.assertIsNone(row["measured_rate"])
        self.assertIn("audit_rejected_reason", row)
        self.assertIn("旧格式", row["measured_note"])
        self.assertFalse(result["audit_identity"]["accepted"])
        self.assertIsNone(row["gap_pct"])

    def test_missing_case_option_fails_closed_even_with_matching_audit(self):
        result, row = self.run_peak(self.valid_audit(), case=None)
        self.assertIsNone(row["measured_rate"])
        self.assertIn("--case", row["audit_rejected_reason"])
        self.assertFalse(result["audit_identity"]["accepted"])

    def test_kernel_case_and_fingerprint_mismatches_fail_closed(self):
        variants = []
        for field, value in (
            ("kernel", "other"),
            ("case", "other"),
            ("code_md5_prefix", "ffffffffffffffff"),
        ):
            audit = self.valid_audit()
            audit[field] = value
            variants.append((field, audit))
        for field, audit in variants:
            with self.subTest(field=field):
                result, row = self.run_peak(audit)
                self.assertIsNone(row["measured_rate"])
                self.assertIn("audit_rejected_reason", row)
                self.assertFalse(result["audit_identity"]["accepted"])


class ResourceAuditFingerprintTest(unittest.TestCase):
    def test_explicit_code_md5_is_emitted_for_peak_gap(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            (root / "OpBasicInfo.csv").write_text("Op Name\ntarget\n", encoding="utf-8")
            (root / "Memory.csv").write_text(
                "sub_block_id\nvector0\n", encoding="utf-8"
            )
            (root / "PipeUtilization.csv").write_text(
                "sub_block_id\nvector0\n", encoding="utf-8"
            )
            (root / "ArithmeticUtilization.csv").write_text(
                "sub_block_id,aiv_vec_fops\nvector0,100\n", encoding="utf-8"
            )
            output = root / "audit.json"
            argv = [
                "profiling.py",
                "--csv-dir",
                str(root),
                "--kernel",
                "target",
                "--case",
                "c1",
                "--code-md5",
                EXPECTED_MD5,
                "--json",
                str(output),
            ]
            chip = {"pipe_bandwidth_gbs": {}}
            completed = subprocess.CompletedProcess(
                [], 0, stdout=json.dumps(chip), stderr=""
            )
            with (
                mock.patch.object(sys, "argv", argv),
                mock.patch.object(sketch_ops.subprocess, "run", return_value=completed),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                self.assertEqual(sketch_ops.resource_audit_main(), 0)
            result = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(result["kernel"], "target")
            self.assertEqual(result["case"], "c1")
            self.assertEqual(result["code_md5_prefix"], EXPECTED_MD5)


if __name__ == "__main__":
    unittest.main()
