# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------
import json
import pathlib
import subprocess
import sys
import tempfile
import unittest


SCRIPTS = (
    pathlib.Path(__file__).resolve().parents[2]
    / "ops/triton-simulator-optimizer/scripts"
)
sys.path.insert(0, str(SCRIPTS))

from board_ops import DEFAULT_TH, check_kernel  # noqa: E402
from sketch_ops import split_funcs  # noqa: E402
from sketch_ops import account_ttir, loop_traffic, split_functions  # noqa: E402


class TTIRTrafficTest(unittest.TestCase):
    def test_tensor_scalar_named_root_and_nested_trip(self):
        text = """tt.func public @kernel(%data: !tt.ptr<bf16>, %beta: !tt.ptr<f32>, %out: !tt.ptr<f32>) {
  %c0 = arith.constant 0 : index
  %c2 = arith.constant 2 : index
  %c8 = arith.constant 8 : index
  %c1 = arith.constant 1 : index
  %p = tt.addptr %data, %c1 : !tt.ptr<bf16>
  scf.for %task = %c0 to %c2 step %c1 {
    tt.store %out, %c1 : !tt.ptr<f32>
    scf.for %t = %c0 to %c8 step %c1 {
      %v = tt.load %p : !tt.ptr<bf16>
      %b = tt.load %beta : !tt.ptr<f32>
    }
  }
  tt.return
}
"""
        functions = split_functions(text)
        rows, unresolved = account_ttir(functions["kernel"], {})
        self.assertEqual(unresolved, 0)
        self.assertEqual(len(rows), 3)
        by_direction = {(row["root"], row["direction"]): row for row in rows}
        self.assertEqual(by_direction[("%data", "读")]["bytes"], 2)
        self.assertEqual(by_direction[("%data", "读")]["count"], 16)
        self.assertEqual(by_direction[("%beta", "读")]["bytes"], 4)
        self.assertEqual(by_direction[("%beta", "读")]["count"], 16)
        self.assertEqual(by_direction[("%out", "写")]["count"], 2)

    def test_loop_regions_separate_outer_and_nested_loads(self):
        lines = """tt.func public @kernel(%state: !tt.ptr<f32>, %beta: !tt.ptr<f32>) {
  %c0 = arith.constant 0 : index
  %c8 = arith.constant 8 : index
  %c1 = arith.constant 1 : index
  scf.for %task = %c0 to %c8 step %c1 {
    %s = tt.load %state : !tt.ptr<f32>
    scf.for %t = %c0 to %c8 step %c1 {
      %b = tt.load %beta : !tt.ptr<f32>
    }
  }
}""".splitlines()
        traffic = loop_traffic(lines)
        self.assertEqual(traffic["outer_loop_tt_load"], 4)
        self.assertEqual(traffic["nested_loop_tt_load"], 4)
        self.assertEqual(traffic["pre_loop_tt_load"], 0)

    def test_split_funcs_accepts_tt_and_llvm_and_empty_fallback(self):
        self.assertEqual(list(split_funcs("tt.func public @k() {\n}")), ["k"])
        self.assertEqual(list(split_funcs("llvm.func @k() {\n}")), ["k"])
        self.assertEqual(split_funcs(""), {})
        self.assertIn("kernel", split_funcs("not a function"))


class BoardSideIssueTest(unittest.TestCase):
    def test_vector_only_kernel_does_not_report_inactive_cube(self):
        kernel = {
            "op_name": "vector_kernel",
            "block_dim": 2,
            "n_cube_active": 0,
            "n_vec_active": 2,
            "cube": {},
            "vec": {"aiv_vec_ratio": {"mean": 0.6}},
            "vec_time_us": {"mean": 10.0, "max": 10.0},
        }
        issues = check_kernel(kernel, DEFAULT_TH)
        self.assertFalse(
            any(
                item["type"] == "活跃核不足" and item.get("side") == "cube"
                for item in issues
            )
        )

    def test_partially_active_side_is_still_reported(self):
        kernel = {
            "op_name": "mix_kernel",
            "block_dim": 4,
            "n_cube_active": 2,
            "n_vec_active": 4,
            "cube": {"aic_cube_ratio": {"mean": 0.5}},
            "vec": {},
        }
        issues = check_kernel(kernel, DEFAULT_TH)
        self.assertTrue(
            any(
                item["type"] == "活跃核不足" and item.get("side") == "cube"
                for item in issues
            )
        )


class VariableTrafficRedundancyTest(unittest.TestCase):
    """IR 逻辑字节只与语义必需量比较，不依赖 trace 或 CSV 审计。"""

    CLI = SCRIPTS / "profiling.py"
    MLIR = """tt.func @k(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>) {
  %c0 = arith.constant 0 : f32
  %v = tt.load %arg0 : !tt.ptr<f32>
  tt.store %arg1, %c0 : !tt.ptr<f32>
  tt.return
}
"""

    def _run(self, mlir_text=MLIR, hints=None, symbols="{}"):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            mlir = root / "k.ttir.mlir"
            mlir.write_text(mlir_text, encoding="utf-8")
            hints_path = root / "hints.json"
            hints_path.write_text(json.dumps(hints or {}), encoding="utf-8")
            out = root / "out.json"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(self.CLI),
                    "sketch",
                    "traffic",
                    "--mlir",
                    str(mlir),
                    "--symbols",
                    symbols,
                    "--hints",
                    str(hints_path),
                    "--json",
                    str(out),
                ],
                capture_output=True,
                encoding="utf-8",
                errors="replace",
            )
            data = json.loads(out.read_text(encoding="utf-8")) if out.exists() else None
            return proc, data

    def test_equal_ir_and_semantic_volume_has_no_redundancy(self):
        proc, data = self._run(
            hints={"semantic_read_mb": 4e-6, "semantic_write_mb": 4e-6}
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr + proc.stdout)
        self.assertEqual(data["summary"]["读"]["verdict"], "无冗余")
        self.assertEqual(data["summary"]["写"]["verdict"], "无冗余")
        self.assertFalse(data["has_redundancy"])

    def test_ir_above_semantic_volume_reports_redundancy(self):
        proc, data = self._run(
            hints={"semantic_read_mb": 2e-6, "semantic_write_mb": 4e-6}
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr + proc.stdout)
        self.assertEqual(data["summary"]["读"]["verdict"], "存在冗余")
        self.assertEqual(data["summary"]["读"]["冗余bytes"], 2.0)
        self.assertTrue(data["has_redundancy"])

    def test_ir_below_semantic_volume_is_accounting_anomaly(self):
        proc, data = self._run(
            hints={"semantic_read_mb": 8e-6, "semantic_write_mb": 4e-6}
        )
        self.assertEqual(proc.returncode, 3)
        self.assertIn("口径异常", data["summary"]["读"]["verdict"])

    def test_missing_semantic_volume_is_pending(self):
        proc, data = self._run(hints={"semantic_write_mb": 4e-6})
        self.assertEqual(proc.returncode, 3)
        self.assertEqual(data["summary"]["读"]["verdict"], "待确认")

    def test_missing_loop_symbol_is_pending(self):
        mlir = """tt.func @k(%arg0: !tt.ptr<f32>, %n: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  scf.for %i = %c0 to %n step %c1 {
    %v = tt.load %arg0 : !tt.ptr<f32>
  }
  tt.return
}
"""
        proc, data = self._run(mlir, {"semantic_read_mb": 4e-6, "semantic_write_mb": 0})
        self.assertEqual(proc.returncode, 3)
        self.assertEqual(data["summary"]["读"]["verdict"], "待确认")
        self.assertIsNone(data["summary"]["读"]["IRbytes"])

    def test_conditional_site_is_only_an_upper_bound(self):
        mlir = """tt.func @k(%arg0: !tt.ptr<f32>, %cond: i1) {
  scf.if %cond {
    %v = tt.load %arg0 : !tt.ptr<f32>
  }
  tt.return
}
"""
        proc, data = self._run(mlir, {"semantic_read_mb": 2e-6, "semantic_write_mb": 0})
        self.assertEqual(proc.returncode, 3)
        self.assertEqual(data["summary"]["读"]["verdict"], "待确认")
        self.assertTrue(data["summary"]["读"]["upper_bound"])
        self.assertFalse(data["has_redundancy"])


if __name__ == "__main__":
    unittest.main()
