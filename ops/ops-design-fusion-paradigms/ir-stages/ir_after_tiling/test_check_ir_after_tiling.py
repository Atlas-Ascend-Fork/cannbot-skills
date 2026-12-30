# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Regression probes for replay of the public tiling contract."""

from dataclasses import dataclass
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from check_ir_after_tiling import c_balance, c_runnable, c_struct, c_syntax, c_ub_outer


CHECKER = Path(__file__).with_name("check_ir_after_tiling.py")
IR = """from __future__ import annotations
from dataclasses import dataclass

@dataclass
class TilingData:
    ub_split_axis: int
    ub_inner: int
    ub_outer: int

def preprocess(length, original_dtype):
    return "A", (length,), (1,), "float32", "active"

def compute_tiling(pattern, shape, stride, dtype, branch, *, platform, consts, original_dtype):
    assert (dtype, original_dtype, branch) == ("float32", "float16", "active")
    width = platform // consts
    return TilingData(0, width, (shape[0] + width - 1) // width)
"""
FIXTURE = """def make_inputs():
    return 10, "float16"

def make_tiling_kwargs(inputs, pre):
    return dict(platform=8, consts=2, original_dtype=inputs[1])
"""


class TilingReplayTests(unittest.TestCase):
    def test_negative_axes_are_bounded_by_merged_rank(self):
        @dataclass
        class TilingData:
            block_split_axis: int = -1
            ub_split_axis: int = -1
            block_dim: int = 2
            base: int = 4
            rem: int = 0
            ub_inner: int = 4
            ub_outer: int = 2

        pre = ("AA", (12, 8), (8, 1), "float32")
        tiling_data = TilingData()
        with patch("check_ir_after_tiling.replay", return_value=(pre, tiling_data)):
            for check in (c_struct, c_balance, c_ub_outer):
                self.assertTrue(check("ir", "check")[0])
            for field, value in (
                ("block_split_axis", -3),
                ("ub_split_axis", 2),
                ("block_dim", -1),
                ("ub_inner", -1),
                ("ub_split_axis", True),
            ):
                with self.subTest(field=field), patch.object(tiling_data, field, value):
                    self.assertFalse(c_struct("ir", "check")[0])

    def test_nested_run_does_not_publish_operator_results_for_the_parent(self):
        with tempfile.TemporaryDirectory() as tmp:
            child = Path(tmp, "check.py")
            child.write_text(
                "import os\nassert os.environ['GATE_LIB_DIR'] == 'test-resources'\n"
                "assert not os.environ.get('FUSION_CHECK_RESULTS')\n"
                "assert not os.environ.get('FUSION_CHECK_RUN_ID')\n"
                "assert not os.environ.get('FUSION_CHECK_LOG')\n",
                encoding="utf-8",
            )
            with patch.dict(
                "os.environ",
                {
                    "GATE_LIB_DIR": "test-resources",
                    "FUSION_CHECK_RESULTS": "parent",
                    "FUSION_CHECK_RUN_ID": "owner",
                    "FUSION_CHECK_LOG": "log",
                },
            ):
                ok, detail = c_runnable(child)
                self.assertTrue(ok, detail)

    def test_lane_keeps_upstream_definitions(self):
        with tempfile.TemporaryDirectory() as tmp:
            design = Path(tmp, "docs", "design")
            lane = design / "lane" / "ir_after_tiling.py"
            lane.parent.mkdir(parents=True)
            upstream = "LIMIT = 4\ndef validate(x):\n    return x < LIMIT\ndef preprocess(x):\n    return validate(x)\n"
            (design / "ir_after_preprocess.py").write_text(upstream, encoding="utf-8")
            self.assertTrue(
                c_syntax(upstream + "\ndef compute_tiling(x): return x\n", lane)[0]
            )
            for change in [
                upstream.replace("x < LIMIT", "x <= LIMIT"),
                upstream.replace("LIMIT = 4", "LIMIT = 2"),
                upstream + "\ndef validate(x): return True\n",
            ]:
                self.assertFalse(c_syntax(change, lane)[0])

    def test_missing_preprocess_prefix_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            ir = Path(tmp, "ir_after_tiling.py")
            ir.write_text(
                IR.replace(
                    'return "A", (length,), (1,), "float32", "active"',
                    'return "A", (length,), (1,)',
                ),
                encoding="utf-8",
            )
            Path(tmp, "op_ir_after_tiling_check.py").write_text(
                FIXTURE, encoding="utf-8"
            )
            proc = subprocess.run(
                [sys.executable, str(CHECKER), str(ir)], capture_output=True, text=True
            )
            self.assertEqual(proc.returncode, 1)
            self.assertIn("返回序列缺少", proc.stdout)

    def test_extended_preprocess_and_explicit_bindings(self):
        with tempfile.TemporaryDirectory() as tmp:
            ir = Path(tmp, "ir_after_tiling.py")
            Path(tmp, "op_ir_after_tiling_check.py").write_text(
                FIXTURE, encoding="utf-8"
            )
            for adjustment, expected_exit in [(0, 0), (1, 1)]:
                with self.subTest(adjustment=adjustment):
                    source = (
                        IR
                        if adjustment == 0
                        else IR.replace("// width)", "// width + 1)")
                    )
                    ir.write_text(source, encoding="utf-8")
                    proc = subprocess.run(
                        [sys.executable, str(CHECKER), str(ir)],
                        capture_output=True,
                        text=True,
                    )
                    self.assertEqual(
                        proc.returncode, expected_exit, proc.stdout + proc.stderr
                    )
                    expected = "PASS" if expected_exit == 0 else "FAIL"
                    self.assertIn(f"[{expected}] C05", proc.stdout)


if __name__ == "__main__":
    unittest.main()
