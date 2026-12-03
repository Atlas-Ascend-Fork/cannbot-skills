# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------
import contextlib
import io
import json
import pathlib
import subprocess
import sys
import tempfile
import unittest
from unittest import mock


ROOT = pathlib.Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "ops/triton-simulator-optimizer/scripts"
sys.path.insert(0, str(SCRIPTS))

import sketch_ops  # noqa: E402

peak_gap_table = sketch_ops


class PipeTimeTrafficTest(unittest.TestCase):
    def test_ir_traffic_uses_nested_loop_accounting(self):
        module = sketch_ops
        text = """tt.func public @kernel(%state: !tt.ptr<f32>, %beta: !tt.ptr<f32>) {
  %c0_i32 = arith.constant 0 : i32
  %c2_i32 = arith.constant 2 : i32
  %c8_i32 = arith.constant 8 : i32
  %c1_i32 = arith.constant 1 : i32
  scf.for %task = %c0_i32 to %c2_i32 step %c1_i32 {
    %s = tt.load %state : !tt.ptr<f32>
    scf.for %t = %c0_i32 to %c8_i32 step %c1_i32 {
      %b = tt.load %beta : !tt.ptr<f32>
    }
  }
}"""
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "kernel.mlir"
            path.write_text(text, encoding="utf-8")
            result = module.ir_traffic(str(path), {})
        self.assertTrue(result["complete"])
        self.assertEqual(result["outer_loop_tt_load"], 4)
        self.assertEqual(result["nested_loop_tt_load"], 4)
        self.assertEqual(result["tt_load_bytes"], 72)  # 2*4 + 2*8*4


class ResourceAuditHintsTest(unittest.TestCase):
    def test_legacy_field_unit_kb_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            hints = root / "hints.json"
            hints.write_text(json.dumps({"field_unit_kb": 1e-6}), encoding="utf-8")
            argv = [
                "resource_audit.py",
                "--csv-dir",
                str(root),
                "--kernel",
                "k_main",
                "--case",
                "c1",
                "--hints",
                str(hints),
            ]
            with (
                mock.patch.object(sys, "argv", argv),
                self.assertRaises(SystemExit) as raised,
            ):
                sketch_ops.resource_audit_main()
            self.assertIn("field_unit_kb", str(raised.exception))
            self.assertIn("未识别", str(raised.exception))

    def test_field_unit_mb_changes_channel_volume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            (root / "OpBasicInfo.csv").write_text("op_name\nk_main\n", encoding="utf-8")
            (root / "Memory.csv").write_text(
                "sub_block_id,GM_to_UB_datas(KB),UB_to_GM_datas(KB),write_main_memory_datas(KB)\n"
                "vector0,6.125,NA,2.75\nvector0,6.125,NA,2.75\n",
                encoding="utf-8",
            )
            (root / "PipeUtilization.csv").write_text(
                "sub_block_id\nvector0\nvector0\n", encoding="utf-8"
            )
            (root / "ArithmeticUtilization.csv").write_text(
                "sub_block_id,aiv_vec_fops\nvector0,100\nvector0,100\n",
                encoding="utf-8",
            )
            hints = root / "hints.json"
            hints.write_text(json.dumps({"field_unit_mb": 1e-6}), encoding="utf-8")
            output = root / "audit.json"
            argv = [
                "resource_audit.py",
                "--csv-dir",
                str(root),
                "--kernel",
                "k_main",
                "--case",
                "c1",
                "--hints",
                str(hints),
                "--json",
                str(output),
            ]
            chip = {"pipe_bandwidth_gbs": {}}
            with (
                mock.patch.object(sys, "argv", argv),
                mock.patch.object(
                    sketch_ops.subprocess,
                    "run",
                    return_value=subprocess.CompletedProcess(
                        [], 0, stdout=json.dumps(chip), stderr=""
                    ),
                ),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                self.assertEqual(sketch_ops.resource_audit_main(), 0)
            result = json.loads(output.read_text(encoding="utf-8"))
            self.assertAlmostEqual(result["movement_mb"]["GM→UB"], 0.00001225)
            self.assertAlmostEqual(result["movement_mb"]["UB→GM"], 0.0000055)


class PeakGapTest(unittest.TestCase):
    def test_board_per_core_rate_is_not_compared_with_chip_aggregate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            spec = {
                "soc": "Ascend950DT_9582",
                "cube_core_cnt": 32,
                "vector_core_cnt": 64,
                "cube_peak_tflops_fp16_bf16_dense": 32.0,
                "vector_tflops_fp32": 6.4,
                "pipe_view": {
                    "MTE2(V)": {
                        "per_core_gbs": 100.0,
                        "aggregate_tbs": 6.4,
                        "hbm_shared": True,
                    }
                },
            }
            sketch = {
                "kernels": {
                    "k": {"exprs": {"c_flop": "0", "v_flop": "0", "gm_in": "1024"}}
                }
            }
            board = {
                "kernels": [
                    {"op_name": "k", "vec": {"aiv_mte2_active_bw(GB/s)": {"mean": 2.5}}}
                ]
            }
            for name, value in (
                ("spec.json", spec),
                ("sketch.json", sketch),
                ("board.json", board),
            ):
                (root / name).write_text(json.dumps(value), encoding="utf-8")
            output = root / "out.json"
            argv = [
                "peak_gap_table.py",
                "--spec",
                str(root / "spec.json"),
                "--sketch",
                str(root / "sketch.json"),
                "--kernel",
                "k",
                "--board-json",
                str(root / "board.json"),
                "--json",
                str(output),
            ]
            with (
                mock.patch.object(sys, "argv", argv),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                peak_gap_table.peak_gap_table_main()
            rows = {
                row["pipe"]: row
                for row in json.loads(output.read_text(encoding="utf-8"))["rows"]
            }
            row = rows["MTE2(V)"]
            self.assertEqual(row["theoretical_rate"], 100e9)
            self.assertEqual(row["measured_rate"], 2.5e9)
            self.assertEqual(row["achieved_pct"], 2.5)
            self.assertEqual(row["gap_pct"], 97.5)
            self.assertEqual(row["rate_scope"], "per_core")
            self.assertIsNone(rows["MTE2(C+V)"]["measured_rate"])
            self.assertIsNone(rows["MTE2(C+V)"]["achieved_pct"])
            self.assertIsNone(rows["MTE2(C+V)"]["gap_pct"])

    def test_csv_audit_supplies_missing_busy_rate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            spec = {
                "soc": "Ascend950DT_9582",
                "cube_core_cnt": 32,
                "vector_core_cnt": 64,
                "cube_peak_tflops_fp16_bf16_dense": 32.0,
                "vector_tflops_fp32": 6.4,
                "pipe_view": {
                    "MTE3(V)": {
                        "per_core_gbs": 66.0,
                        "aggregate_tbs": 4.22,
                        "hbm_shared": True,
                    }
                },
            }
            sketch = {
                "code_md5_prefix": "abcdef0123",
                "kernels": {
                    "k": {"exprs": {"c_flop": "0", "v_flop": "0", "gm_out": "3840"}}
                },
            }
            audit = {
                "kernel": "k",
                "case": "c1",
                "code_md5_prefix": "abcdef0123",
                "speed": [["UB→GM", "1.2 GB/s"]],
            }
            for name, value in (
                ("spec.json", spec),
                ("sketch.json", sketch),
                ("audit.json", audit),
            ):
                (root / name).write_text(json.dumps(value), encoding="utf-8")
            output = root / "out.json"
            argv = [
                "peak_gap_table.py",
                "--spec",
                str(root / "spec.json"),
                "--sketch",
                str(root / "sketch.json"),
                "--kernel",
                "k",
                "--case",
                "c1",
                "--expect-md5",
                "abcdef0123456789abcdef0123456789",
                "--audit-json",
                str(root / "audit.json"),
                "--json",
                str(output),
            ]
            with (
                mock.patch.object(sys, "argv", argv),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                peak_gap_table.peak_gap_table_main()
            rows = {
                row["pipe"]: row
                for row in json.loads(output.read_text(encoding="utf-8"))["rows"]
            }
            row = rows["MTE3(V)"]
            self.assertEqual(row["measured_rate"], 1.2e9)
            self.assertEqual(row["measured_source"], "resource_audit MFU")
            self.assertEqual(row["achieved_pct"], 1.82)
            self.assertEqual(row["gap_pct"], 98.18)


class PeakGapVerdictTest(unittest.TestCase):
    def test_gap_at_threshold_is_peak(self):
        achieved, gap, verdict = peak_gap_table.gap_verdict(100.0, 90.0, 10.0)
        self.assertEqual(gap, 10.0)
        self.assertIn("达峰", verdict)

    def test_gap_above_threshold_needs_attribution(self):
        _, gap, verdict = peak_gap_table.gap_verdict(100.0, 80.0, 10.0)
        self.assertEqual(gap, 20.0)
        self.assertIn("需归因", verdict)

    def test_measured_above_theory_is_anomaly_not_peak(self):
        achieved, gap, verdict = peak_gap_table.gap_verdict(100.0, 120.0, 10.0)
        self.assertEqual(achieved, 120.0)
        self.assertLess(gap, 0)
        self.assertIn("口径异常", verdict)
        self.assertFalse(verdict.startswith("达峰"))

    def test_incomplete_pair_is_not_judged(self):
        achieved, gap, verdict = peak_gap_table.gap_verdict(None, 80.0, 10.0)
        self.assertIsNone(achieved)
        self.assertIn("不判定", verdict)

    def test_zero_workload_theoretical_time_is_zero_not_missing(self):
        self.assertEqual(peak_gap_table.theoretical_time(0, 1e12), 0.0)
        self.assertIsNone(peak_gap_table.theoretical_time(None, 1e12))
        self.assertIsNone(peak_gap_table.theoretical_time(100, None))


if __name__ == "__main__":
    unittest.main()
