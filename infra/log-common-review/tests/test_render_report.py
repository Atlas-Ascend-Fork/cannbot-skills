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
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import render_report


class ReportTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.repo = Path(folder.name).resolve()
        self.out = self.repo / "output"
        self.meta = dict(
            scope="diff_changes",
            complete=True,
            log_statements=1,
            findings=1,
            failures=[],
        )
        self.finding = dict(
            file="src/a file.cpp",
            line=18,
            end=18,
            rule_id=1,
            rule="禁止中文",
            category="可读性",
            severity="严重",
            reason="输出中文",
            suggestion="将消息改成英文",
            clause="3.1.9",
            code='LOGI("完成");',
        )

    def write(self, findings, logs=()):
        render_report.write_artifacts(
            self.out, "review", self.meta, logs, findings, self.repo
        )

    def read(self, suffix):
        return (self.out / ("review" + suffix)).read_text(encoding="utf-8")

    def test_compatible_record_and_markdown_locate_the_added_line(self):
        self.write([self.finding])
        (record,) = json.loads(self.read("-check-result.json"))
        self.assertEqual(
            set(record),
            {
                "rule_group",
                "rule_item",
                "rule_type",
                "rule_name",
                "snippet",
                "description",
                "rule_level",
                "file_name",
                "line_number",
                "location",
                "suggestion",
            },
        )
        self.assertEqual(record["file_name"], "src/a file.cpp")
        self.assertEqual(record["line_number"], "18")
        self.assertTrue(record["location"].startswith("vscode://file/"))
        self.assertTrue(record["location"].endswith("/src/a%20file.cpp:18"))
        self.assertEqual(record["snippet"], 'LOGI("完成");')
        self.assertIn("src/a file.cpp:18", self.read(".md"))
        self.assertIn("将消息改成英文", self.read(".md"))

    def test_rerun_replaces_prior_results_and_distinguishes_partial_run(self):
        self.write([self.finding], [self.finding])
        self.meta.update(
            log_statements=0,
            findings=0,
            complete=False,
            failures=[dict(file="a.cpp", stage="识别", error="timeout")],
        )
        self.write([])
        self.assertEqual(json.loads(self.read("-check-result.json")), [])
        self.assertEqual(self.read("_logs.jsonl"), "")
        self.assertEqual(self.read("_findings.jsonl"), "")
        self.assertFalse(json.loads(self.read("_meta.json"))["complete"])
        self.assertIn("timeout", self.read(".md"))
        self.assertNotIn("未发现日志规范问题", self.read(".md"))

    def test_outside_symlink_is_never_an_editor_link(self):
        (self.repo / "elsewhere").symlink_to(self.repo.parent, target_is_directory=True)
        self.write([dict(self.finding, file="elsewhere/out.cpp")])
        (row,) = json.loads(self.read("-check-result.json"))
        self.assertEqual(row["location"], "elsewhere/out.cpp:18")

    def test_sensitive_finding_masks_raw_log_and_model_comment(self):
        finding = dict(
            self.finding,
            rule_id=5,
            rule="敏感信息",
            severity="致命",
            category="安全合规",
            code="[REDACTED]",
            reason="sampleSecret",
            suggestion="sampleSecret",
        )
        sibling = dict(
            self.finding,
            log_id="L1",
            line=17,
            end=18,
            reason="中文标点 sampleSecret",
            code='LOGI("sampleSecret");',
        )
        self.write(
            [dict(finding, log_id="L1"), sibling],
            [
                dict(
                    file=finding["file"],
                    line=17,
                    end=18,
                    code='printf("sampleSecret");',
                    context="sampleSecret",
                )
            ],
        )
        for path in self.out.iterdir():
            self.assertNotIn("sampleSecret", path.read_text(encoding="utf-8"))
        self.assertEqual(
            json.loads(self.read("-check-result.json"))[0]["snippet"], "[REDACTED]"
        )
