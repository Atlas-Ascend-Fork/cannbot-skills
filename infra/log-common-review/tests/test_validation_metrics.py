# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 CANN-Tools contributors
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "validation_metrics.py"


class ValidationMetricsTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.cases = self.root / "cases.json"
        self.cases.write_text(
            json.dumps([{"id": "01", "added": 4}, {"id": "02", "added": 6}])
        )
        tokens = {"prompt_tokens": 8, "completion_tokens": 4, "total_tokens": 12}
        attempt = {
            "response_model": "glm-5.3-flash",
            "ok": True,
            "elapsed_seconds": 1,
            "usage": tokens.copy(),
        }
        self.meta = {
            "complete": True,
            "failures": [],
            "model": "glm-5.3-flash",
            "reviewed_added_lines": 4,
            "log_statements": 1,
            "findings": 0,
            "elapsed_seconds": 2,
            "api_attempts": [attempt],
            "usage": tokens,
        }
        for ident, lines in (("01", 4), ("02", 6)):
            path = self.root / ident
            path.mkdir()
            (path / "review_meta.json").write_text(
                json.dumps(dict(self.meta, reviewed_added_lines=lines))
            )

    def run_metrics(self):
        return subprocess.run(
            [
                sys.executable,
                str(SCRIPT),
                "--cases",
                str(self.cases),
                "--results",
                str(self.root),
            ],
            capture_output=True,
            text=True,
        )

    def test_uses_totals_for_weighted_metrics(self):
        second = {"prompt_tokens": 4, "completion_tokens": 1, "total_tokens": 5}
        attempts = self.meta["api_attempts"] + [
            dict(self.meta["api_attempts"][0], usage=second)
        ]
        total_usage = {"prompt_tokens": 12, "completion_tokens": 5, "total_tokens": 17}
        (self.root / "01" / "review_meta.json").write_text(
            json.dumps(dict(self.meta, api_attempts=attempts, usage=total_usage))
        )
        run = self.run_metrics()
        self.assertEqual(run.returncode, 0, run.stderr)
        report = json.loads(run.stdout)
        self.assertEqual(report["cases"], 2)
        self.assertEqual(report["reviewed_added_lines"], 10)
        self.assertEqual(report["total_tokens"], 29)
        self.assertEqual(
            report["per_1000_added_lines"],
            {
                "requests": 300,
                "elapsed_seconds": 400,
                "prompt_tokens": 2000,
                "completion_tokens": 900,
                "total_tokens": 2900,
                "log_statements": 200,
                "findings": 0,
            },
        )

    def test_rejects_incomplete_or_mismatched_measurements(self):
        attempt = self.meta["api_attempts"][0]
        for changed in (
            {"model": "wrong"},
            {"api_attempts": [dict(attempt, response_model="wrong")]},
            {"complete": False},
            {"reviewed_added_lines": 3},
            {"reviewed_added_lines": 0},
            {"usage": dict(self.meta["usage"], total_tokens=0)},
            {"api_attempts": []},
            {"api_attempts": [dict(attempt, usage={})]},
            {"elapsed_seconds": None},
        ):
            with self.subTest(changed=changed):
                (self.root / "01" / "review_meta.json").write_text(
                    json.dumps(dict(self.meta, **changed))
                )
                run = self.run_metrics()
                self.assertNotEqual(run.returncode, 0)
                self.assertEqual(run.stdout, "")
                self.assertIn("01", run.stderr)

    def test_serial_schedule_validates_independent_case_intervals(self):
        cases = json.loads(self.cases.read_text())
        schedule = []
        for i, case in enumerate(cases):
            case["sha256"] = "sha-" + case["id"]
            meta = dict(
                self.meta,
                reviewed_added_lines=case["added"],
                reasoning_effort="low",
                do_sample=False,
            )
            (self.root / case["id"] / "review_meta.json").write_text(json.dumps(meta))
            schedule.append(
                dict(
                    id=case["id"],
                    input_sha256=case["sha256"],
                    exit_code=0,
                    start_monotonic_ns=i * 100 + 1,
                    end_monotonic_ns=i * 100 + 51,
                )
            )
        self.cases.write_text(json.dumps(cases))
        path = self.root / "run.json"
        path.write_text(json.dumps(dict(concurrent_cases=1, cases=schedule)))
        self.assertEqual(
            json.loads(self.run_metrics().stdout)["process_elapsed_ns"], 100
        )
        schedule[1]["start_monotonic_ns"] = 50
        path.write_text(json.dumps(dict(concurrent_cases=1, cases=schedule)))
        self.assertNotEqual(self.run_metrics().returncode, 0)
