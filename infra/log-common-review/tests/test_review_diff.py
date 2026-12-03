# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 CANN-Tools contributors
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from review_diff import review_diff


PATCH = """--- a/src/a.cpp
+++ b/src/a.cpp
@@ -8,4 +8,4 @@
 LOGI("context");
 LOGE(
-    "old");
+    "读取失败");
 done();
"""


def extracted(start=9, end=10):
    return {
        "logs": [
            {
                "id": "L1",
                "line": start,
                "end": end,
                "outputs": [{"line": 10, "text": "读取失败"}],
            }
        ]
    }


def scripted(*responses):
    replies = iter(responses)
    return lambda prompt: next(replies)


class ReviewDiffTest(unittest.TestCase):
    def test_multiline_log_anchored_to_changed_message(self):
        result = review_diff(PATCH, scripted(extracted(), {"issues": []}))
        self.assertTrue(result.meta["complete"])
        self.assertEqual(result.logs[0]["code"], 'LOGE(\n    "读取失败");')
        self.assertEqual(
            [(f["file"], f["line"], f["rule"], f["severity"]) for f in result.findings],
            [("src/a.cpp", 10, "禁止中文", "严重")],
        )

    def test_changed_argument_does_not_reopen_unchanged_message(self):
        patch = (
            PATCH.replace("LOGE(", 'LOGE("旧文案 %d",')
            .replace('"old");', "old);")
            .replace('"读取失败");', "new_value);")
        )
        logs = {"logs": [{"id": "L1", "line": 9, "end": 10, "outputs": []}]}
        result = review_diff(patch, scripted(logs, {"issues": []}))
        self.assertTrue(result.meta["complete"])
        self.assertEqual(result.findings, [])

    def test_context_only_or_nonexistent_ranges_invalidate_extraction(self):
        for start, end in [(8, 8), (9, 21)]:
            with self.subTest(start=start, end=end):
                result = review_diff(PATCH, scripted(extracted(start, end)))
                self.assertFalse(result.meta["complete"])
                self.assertEqual(result.logs, [])

    def test_invalid_rule_response_keeps_local_result_and_marks_partial(self):
        base = {
            "log_id": "L1",
            "rule": "拼写错误",
            "severity": "一般",
            "line": 10,
            "reason": "文案含拼写错误",
            "suggestion": "修正输出文案",
        }
        for change in [
            {"log_id": "missing"},
            {"line": 8},
            {"severity": "严重"},
            {"rule": "未知规则"},
            {"suggestion": ""},
        ]:
            with self.subTest(change=change):
                result = review_diff(
                    PATCH, scripted(extracted(), {"issues": [dict(base, **change)]})
                )
                self.assertFalse(result.meta["complete"])
                self.assertEqual([f["rule"] for f in result.findings], ["禁止中文"])

    def test_valid_semantic_finding_uses_source_anchor_and_rule_metadata(self):
        patch = PATCH.replace("读取失败", "Requset timed out")
        logs = {"logs": [{"id": "L1", "line": 9, "end": 10, "outputs": []}]}
        issue = {
            "log_id": "L1",
            "rule": "拼写错误",
            "severity": "一般",
            "line": 10,
            "reason": "Requset 拼写错误",
            "suggestion": "将 Requset 改为 Request",
        }
        result = review_diff(patch, scripted(logs, {"issues": [issue]}))
        self.assertTrue(result.meta["complete"])
        self.assertEqual(
            (result.findings[0]["rule_id"], result.findings[0]["category"]),
            (2, "可读性"),
        )

    def test_skipped_file_never_sent_to_model(self):
        result = review_diff(PATCH.replace("src/", "LLT/"), scripted())
        self.assertEqual(result.logs, [])
        self.assertTrue(result.meta["complete"])
        self.assertEqual(result.meta["reviewed_added_lines"], 0)
        self.assertEqual(result.meta["usage"]["total_tokens"], 0)

    def test_meta_counts_scanned_additions_and_only_this_diff_api_attempts(self):
        from model_client import ModelClient
        from test_model_client import completion, model_server

        usage = {"prompt_tokens": 9, "completion_tokens": 3, "total_tokens": 12}
        with model_server(
            completion('{"logs":[]}', usage=usage),
            completion('{"logs":[]}', usage={"prompt_tokens": 0}),
            (503, "unavailable"),
            completion('{"logs":[]}', usage=usage),
        ) as (url, _):
            client = ModelClient(url, "local-key", "glm-5.3-flash", retries=1)
            first = review_diff(PATCH + PATCH.replace("src/", "LLT/"), client)
            partial_usage = review_diff(PATCH, client)
            retried = review_diff(PATCH, client)
        self.assertEqual(first.meta["reviewed_added_lines"], 1)
        self.assertEqual(first.meta["usage"], usage)
        self.assertEqual(
            first.meta["api_attempts"][0]["response_model"], "glm-5.3-flash"
        )
        self.assertGreaterEqual(
            first.meta["elapsed_seconds"],
            first.meta["api_attempts"][0]["elapsed_seconds"],
        )
        self.assertEqual(
            partial_usage.meta["usage"],
            {"prompt_tokens": 0, "completion_tokens": None, "total_tokens": None},
        )
        self.assertEqual(len(retried.meta["api_attempts"]), 2)
        self.assertTrue(retried.meta["complete"])
        self.assertIsNone(retried.meta["usage"]["total_tokens"])

    def test_same_file_logs_do_not_trigger_repository_comparison(self):
        patch = PATCH.replace(
            '    "读取失败");', '    "读取失败");\n+LOGI("ready");'
        ).replace("+8,4", "+8,5")
        logs = extracted()
        logs["logs"].append({"id": "L2", "line": 11, "end": 11, "outputs": []})
        self.assertTrue(
            review_diff(patch, scripted(logs, {"issues": []})).meta["complete"]
        )

    def test_identical_messages_in_two_files_only_receive_per_file_review(self):
        patch = "".join(
            f"--- /dev/null\n+++ b/{name}.cpp\n@@ -0,0 +1,2 @@\n"
            '+LOGE("Inner Error");\n+LOGE("Inner Error");\n'
            for name in ("a", "b")
        )
        logs = {
            "logs": [
                {
                    "id": f"L{i}",
                    "line": i,
                    "end": i,
                    "outputs": [{"line": i, "text": "Inner Error"}],
                }
                for i in (1, 2)
            ]
        }
        respond = scripted(logs, {"issues": []}, logs, {"issues": []})

        def model(prompt):
            self.assertNotIn("相同日志文案重复", prompt)
            self.assertNotIn("冗余日志", prompt)
            self.assertNotIn("内部敏感词", prompt)
            return respond(prompt)

        result = review_diff(patch, model)
        self.assertTrue(result.meta["complete"])
        self.assertEqual(len(result.logs), 4)
        self.assertEqual(result.findings, [])

    def test_macro_chain_in_another_file_is_available_to_both_stages(self):
        header = """--- /dev/null
+++ b/log.h
@@ -0,0 +1,2 @@
+#define RECORD(s) WRITE(s)
+#define WRITE(s) LOGI(s)
"""
        patch = header + PATCH.replace("LOGE(", "RECORD(")
        prompts = []
        respond = scripted({"logs": []}, extracted(), {"issues": []})

        def model(prompt):
            prompts.append(prompt)
            return respond(prompt)

        result = review_diff(patch, model)
        self.assertTrue(result.meta["complete"])
        for prompt in prompts[1:]:
            self.assertIn("#define WRITE(s) LOGI(s)", prompt)


if __name__ == "__main__":
    unittest.main()
