#!/usr/bin/env python3
# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------
"""Regressions for subcore bound selection and invalid trace steady windows."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


SCRIPT = (
    Path(__file__).resolve().parents[2]
    / "ops/triton-simulator-optimizer/scripts/profiling.py"
)
SUBCORE = "core0.veccore0"


class TraceRegressionTests(unittest.TestCase):
    def analyze(self, events, *, merged=True, bound_basis="queue", sections="ratio"):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            trace = root / "trace.json" if merged else root / SUBCORE / "trace.json"
            trace.parent.mkdir(parents=True, exist_ok=True)
            trace.write_text(
                json.dumps({"displayTimeUnit": "us", "traceEvents": events}),
                encoding="utf-8",
            )
            output = root / "analysis.json"
            result = subprocess.run(
                [
                    sys.executable,
                    "-X",
                    "utf8",
                    "-B",
                    str(SCRIPT),
                    "trace",
                    "analyze",
                    "--dir",
                    str(root),
                    "--soc",
                    "Ascend950",
                    "--sections",
                    sections,
                    "--bound-basis",
                    bound_basis,
                    "--json",
                    str(output),
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=30,
            )
            analysis = (
                json.loads(output.read_text(encoding="utf-8"))
                if output.exists()
                else None
            )
            return result, analysis

    @staticmethod
    def subcore_events():
        events = []
        for pid, pipe in enumerate(("MTE2", "VECTOR"), start=1):
            events.append(
                {
                    "ph": "M",
                    "pid": pid,
                    "name": "process_name",
                    "args": {"name": pipe},
                }
            )
        events.extend(
            [
                {
                    "ph": "X",
                    "pid": 1,
                    "tid": "MTE2",
                    "ts": 0,
                    "dur": 100,
                    "name": "WAIT_FLAG",
                },
                {
                    "ph": "X",
                    "pid": 2,
                    "tid": "VECTOR",
                    "ts": 0,
                    "dur": 40,
                    "name": "VADD",
                },
            ]
        )
        return events

    def test_subcore_ratio_obeys_opposing_bound_basis(self):
        expected = {"queue": ("MTE2", 100.0), "active": ("VECTOR", 40.0)}
        for basis, (bound_pipe, bound_pct) in expected.items():
            with self.subTest(bound_basis=basis):
                result, analysis = self.analyze(
                    self.subcore_events(),
                    merged=False,
                    bound_basis=basis,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                subcore = analysis["ratio"]["subcores"][SUBCORE]
                self.assertEqual(subcore["pipes"]["MTE2"]["queue_pct"], 100.0)
                self.assertEqual(subcore["pipes"]["MTE2"]["active_pct"], 0.0)
                self.assertEqual(subcore["pipes"]["VECTOR"]["active_pct"], 40.0)
                self.assertEqual(subcore["bound_pipe"], bound_pipe)
                self.assertEqual(subcore["bound_pct"], bound_pct)

    def test_zero_steady_window_ratio_is_structured_error(self):
        result, analysis = self.analyze(
            [
                {
                    "ph": "X",
                    "pid": SUBCORE,
                    "tid": "VECTOR",
                    "ts": 10,
                    "dur": 0,
                    "name": "VADD",
                }
            ]
        )
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertNotIn("ZeroDivisionError", result.stderr)
        ratio = analysis["ratio"]
        self.assertIn("非法稳态窗口", ratio["error"])
        self.assertIsNone(ratio["bound_pipe"])
        self.assertIn("非法稳态窗口", ratio["bound_null_reason"])
        self.assertIsNone(ratio["sides"])
        self.assertIn("非法稳态窗口", ratio["sides_null_reason"])

    def test_invalid_steady_window_selected_sections_emit_no_bound(self):
        for duration in (0, -20):
            with self.subTest(duration=duration):
                result, analysis = self.analyze(
                    [
                        {
                            "ph": "X",
                            "pid": SUBCORE,
                            "tid": "VECTOR",
                            "ts": 10,
                            "dur": duration,
                            "name": "VADD",
                        }
                    ],
                    sections="ratio,bubble",
                )
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertNotIn("ZeroDivisionError", result.stderr)
                for section in ("ratio", "bubble_gap"):
                    self.assertIn("非法稳态窗口", analysis[section]["error"])
                self.assertIsNone(analysis["ratio"]["bound_pipe"])
                self.assertIn(
                    "非法稳态窗口",
                    analysis["ratio"]["bound_null_reason"],
                )
                self.assertIsNone(analysis["bubble_gap"]["sides"])
                self.assertIn(
                    "非法稳态窗口",
                    analysis["bubble_gap"]["sides_null_reason"],
                )

    def test_unmerged_invalid_windows_are_structured_errors(self):
        cases = (
            ("zero", 0),
            ("negative", -20),
            ("nan", float("nan")),
            ("infinity", float("inf")),
        )
        for label, duration in cases:
            with self.subTest(window=label):
                result, analysis = self.analyze(
                    [
                        {
                            "ph": "X",
                            "pid": 1,
                            "tid": "VECTOR",
                            "ts": 10,
                            "dur": duration,
                            "name": "VADD",
                        }
                    ],
                    merged=False,
                )
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertNotIn("ZeroDivisionError", result.stderr)
                ratio = analysis["ratio"]
                self.assertIn("非法稳态窗口", ratio["error"])
                self.assertIsNone(ratio["bound_pipe"])
                self.assertIn("非法稳态窗口", ratio["bound_null_reason"])
                self.assertIsNone(ratio["sides"])
                subcore = ratio["subcores"][SUBCORE]
                self.assertIn("非法稳态窗口", subcore["error"])
                self.assertIsNone(subcore["bound_pipe"])
                self.assertIn("非法稳态窗口", subcore["bound_null_reason"])
                self.assertIsNone(subcore["pipes"])


if __name__ == "__main__":
    unittest.main()
