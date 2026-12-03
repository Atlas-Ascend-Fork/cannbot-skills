# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 CANN-Tools contributors
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import review_diff


class CliTest(unittest.TestCase):
    def test_cli_rejects_other_model_even_for_empty_diff(self):
        for env_model, args in [
            ("other-model", []),
            ("glm-5.3-flash", ["--model", "other-model"]),
        ]:
            with (
                self.subTest(env_model=env_model, args=args),
                patch.dict(os.environ, {"LLM_MODEL": env_model}, clear=True),
                patch.object(sys, "stdin", io.StringIO("")),
                tempfile.TemporaryDirectory() as tmp,
                redirect_stderr(io.StringIO()),
            ):
                with self.assertRaises(SystemExit) as failure:
                    review_diff.main(["--diff", "-", "--out", tmp, *args])
                self.assertEqual(failure.exception.code, 2)
                self.assertEqual(list(Path(tmp).iterdir()), [])

    def check_review(self, message, *responses):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        repo = Path(temp.name)
        diff = repo / "change.diff"
        diff.write_text(
            "--- a/src/main.cpp\n+++ b/src/main.cpp\n@@ -0,0 +1 @@\n"
            f'+LOGE("{message}");\n',
            encoding="utf-8",
        )
        out = repo / "out"
        with (
            patch.dict(os.environ, {"LLM_API_BASE": "mock", "LLM_API_KEY": "mock"}),
            patch.object(review_diff, "ModelClient") as constructor,
            redirect_stdout(io.StringIO()),
        ):
            constructor.return_value.side_effect = responses
            status = review_diff.main(
                [
                    "--diff",
                    str(diff),
                    "--out",
                    str(out),
                    "--name",
                    "commit",
                    "--repo-root",
                    str(repo),
                ]
            )
        self.assertEqual(
            {p.name for p in out.iterdir()},
            {
                "commit.md",
                "commit-check-result.json",
                "commit_findings.jsonl",
                "commit_logs.jsonl",
                "commit_meta.json",
            },
        )
        return status, {p.name: p.read_text(encoding="utf-8") for p in out.iterdir()}

    @staticmethod
    def extracted(message):
        return {
            "logs": [
                {
                    "id": "L1",
                    "line": 1,
                    "end": 1,
                    "outputs": [{"line": 1, "text": message}],
                }
            ]
        }

    def test_complete_reports_include_source_clause(self):
        status, reports = self.check_review(
            "失败", self.extracted("失败"), {"issues": []}
        )
        self.assertEqual(status, 0)
        self.assertIn("3.1.9", reports["commit.md"])
        self.assertEqual(
            json.loads(reports["commit_findings.jsonl"])["clause"], "3.1.9"
        )
        self.assertEqual(
            json.loads(reports["commit-check-result.json"])[0]["line_number"], "1"
        )

    def test_clean_review_writes_empty_findings(self):
        status, reports = self.check_review(
            "Ready", self.extracted("Ready"), {"issues": []}
        )
        self.assertEqual(status, 0)
        self.assertEqual(json.loads(reports["commit-check-result.json"]), [])
        self.assertEqual(json.loads(reports["commit_meta.json"])["log_statements"], 1)

    def test_partial_review_preserves_location_and_redacts_unchecked_source(self):
        message = "失败 secretCanaryCli"
        status, reports = self.check_review(
            message, self.extracted(message), RuntimeError("规则审查超时")
        )
        self.assertEqual(status, 1)
        self.assertFalse(json.loads(reports["commit_meta.json"])["complete"])
        self.assertEqual(json.loads(reports["commit_findings.jsonl"])["line"], 1)
        self.assertEqual(json.loads(reports["commit_logs.jsonl"])["code"], "[REDACTED]")
        for name, content in reports.items():
            self.assertNotIn("secretCanaryCli", content, name)
