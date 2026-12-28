#!/usr/bin/env python3
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""pr_review_filter.py 的单元测试。

执行：python3 -m unittest scripts.test_pr_review_filter（或在本目录内 python3 -m unittest test_pr_review_filter）
"""

import json
import os
import sys
import tempfile
import unittest
import urllib.error
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pr_review_filter as prf  # noqa: E402


def issue(file, line, item="punctuation-check", level="一般"):
    """模拟 aggregate.js 输出契约：file_name 为裸文件名，location 为 绝对路径:行号。"""
    name = file.rsplit("/", 1)[-1]
    loc = f"{file}:{line}" if line else file
    return {
        "rule_group": "通用规则",
        "rule_item": item,
        "rule_type": "",
        "rule_name": "",
        "snippet": "",
        "description": "d",
        "rule_level": level,
        "file_name": name,
        "line_number": line,
        "location": loc,
        "suggestion": "s",
    }


DIFF = """diff --git a/docs/README.md b/docs/README.md
index 1111111..2222222 100644
--- a/docs/README.md
+++ b/docs/README.md
@@ -10,5 +10,6 @@
 line10
 line11
+added12
 line13
 line14
+line15
diff --git "a/docs/\\346\\226\\260\\345\\242\\236\\346\\226\\207\\346\\241\\243.md" \\
        "b/docs/\\346\\226\\260\\345\\242\\236\\346\\226\\207\\346\\241\\243.md"
new file mode 100644
index 0000000..3333333
--- /dev/null
+++ b/"docs/\\346\\226\\260\\345\\242\\236\\346\\226\\207\\346\\241\\243.md"
@@ -0,0 +1,4 @@
+l1
+l2
+l3
+l4
diff --git a/docs/gone.md b/docs/gone.md
deleted file mode 100644
index 4444444..0000000
--- a/docs/gone.md
+++ /dev/null
@@ -1,3 +0,0 @@
-a
-b
-c
diff --git a/docs/no-count.md b/docs/no-count.md
index 5555555..6666666 100644
--- a/docs/no-count.md
+++ b/docs/no-count.md
@@ -7 +7 @@
-old
+new
"""


class UnquotePathTest(unittest.TestCase):
    def test_plain(self):
        self.assertEqual(prf.unquote_path("docs/README.md"), "docs/README.md")

    def test_quoted_utf8_bytes(self):
        self.assertEqual(
            prf.unquote_path(
                '"docs/\\346\\226\\260\\345\\242\\236\\346\\226\\207\\346\\241\\243.md"'
            ),
            "docs/新增文档.md",
        )

    def test_quoted_ascii_escapes(self):
        self.assertEqual(prf.unquote_path('"a\\"b\\\\c"'), 'a"b\\c')


class ParseDiffTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fd, cls.path = tempfile.mkstemp(suffix=".diff")
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(DIFF)
        cls.ranges = prf.parse_diff(cls.path)

    @classmethod
    def tearDownClass(cls):
        os.remove(cls.path)

    def test_files(self):
        self.assertEqual(
            set(self.ranges), {"docs/README.md", "docs/新增文档.md", "docs/no-count.md"}
        )

    def test_hunk_ranges(self):
        self.assertEqual(self.ranges["docs/README.md"], [[10, 15]])
        self.assertEqual(self.ranges["docs/新增文档.md"], [[1, 4]])
        self.assertEqual(self.ranges["docs/no-count.md"], [[7, 7]])

    def test_deleted_file_skipped(self):
        self.assertNotIn("docs/gone.md", self.ranges)


class FileMatchesTest(unittest.TestCase):
    def test_exact_and_suffix(self):
        self.assertTrue(prf.file_matches("docs/README.md", "docs/README.md"))
        self.assertTrue(
            prf.file_matches("/repo/worktree/docs/README.md", "docs/README.md")
        )

    def test_path_normalize(self):
        self.assertTrue(
            prf.file_matches(".\\repo\\docs\\README.md", "./docs/README.md")
        )

    def test_mismatch(self):
        self.assertFalse(prf.file_matches("docs/other/README.md", "docs/README.md"))
        self.assertFalse(prf.file_matches("docs", "docs/README.md"))


class IssuePathTest(unittest.TestCase):
    def test_location_preferred(self):
        i = {"file_name": "README.md", "location": "/w/repo/docs/README.md:12"}
        self.assertEqual(prf.issue_path(i), "/w/repo/docs/README.md")

    def test_location_without_line(self):
        i = {"file_name": "README.md", "location": "/w/repo/docs/README.md"}
        self.assertEqual(prf.issue_path(i), "/w/repo/docs/README.md")

    def test_fallback_file_name(self):
        self.assertEqual(
            prf.issue_path({"file_name": "README.md", "location": ""}), "README.md"
        )
        self.assertEqual(prf.issue_path({}), "")

    def test_location_line_only_edge(self):
        self.assertEqual(
            prf.issue_path({"file_name": "a.md", "location": "12"}), "a.md"
        )


class IssueKeptTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ranges = {"docs/README.md": [[10, 15]]}

    def test_in_hunk(self):
        ok, path = prf.issue_kept(issue("/w/docs/README.md", 12), self.ranges, 3)
        self.assertTrue(ok)
        self.assertEqual(path, "docs/README.md")

    def test_context_edge_inclusive(self):
        self.assertTrue(
            prf.issue_kept(issue("/w/docs/README.md", 18), self.ranges, 3)[0]
        )
        self.assertTrue(
            prf.issue_kept(issue("/w/docs/README.md", 7), self.ranges, 3)[0]
        )

    def test_beyond_context_dropped(self):
        self.assertFalse(
            prf.issue_kept(issue("/w/docs/README.md", 19), self.ranges, 3)[0]
        )
        self.assertFalse(
            prf.issue_kept(issue("/w/docs/README.md", 6), self.ranges, 3)[0]
        )

    def test_file_level_kept_when_changed(self):
        self.assertTrue(
            prf.issue_kept(issue("/w/docs/README.md", ""), self.ranges, 3)[0]
        )

    def test_unknown_file_dropped(self):
        self.assertFalse(
            prf.issue_kept(issue("/w/docs/other.md", 12), self.ranges, 3)[0]
        )

    def test_context_zero_strict(self):
        self.assertTrue(
            prf.issue_kept(issue("/w/docs/README.md", 15), self.ranges, 0)[0]
        )
        self.assertFalse(
            prf.issue_kept(issue("/w/docs/README.md", 16), self.ranges, 0)[0]
        )


class RenderBodyTest(unittest.TestCase):
    def test_inline_no_location(self):
        body = prf.render_body(
            issue("docs/README.md", "12", item="标点符号", level="严重"),
            "docs/README.md",
            12,
            True,
        )
        self.assertEqual(
            body, "[严重] [通用规则] [标点符号]\n\n**问题**：d\n\n**建议**：s"
        )
        self.assertNotIn("README.md", body)

    def test_with_rule_name(self):
        i = issue("docs/README.md", "12")
        i["rule_name"] = "中英文符号混用"
        body = prf.render_body(i, "docs/README.md", 12, True)
        self.assertTrue(
            body.startswith("[一般] [通用规则] [punctuation-check] [中英文符号混用]\n")
        )

    def test_rule_name_empty_omitted(self):
        i = issue("docs/README.md", "12")
        i["rule_name"] = "  "
        self.assertTrue(
            prf.render_body(i, "docs/README.md", 12, True).startswith(
                "[一般] [通用规则] [punctuation-check]\n"
            )
        )

    def test_group_empty_omitted(self):
        i = issue("docs/README.md", "12")
        i["rule_group"] = ""
        i["rule_name"] = "中英文符号混用"
        self.assertTrue(
            prf.render_body(i, "docs/README.md", 12, True).startswith(
                "[一般] [punctuation-check] [中英文符号混用]\n"
            )
        )

    def test_plain_keeps_location(self):
        body = prf.render_body(
            issue("docs/README.md", "12"), "docs/README.md", 12, False
        )
        self.assertTrue(
            body.startswith("[一般] [通用规则] [punctuation-check] docs/README.md:12\n")
        )

    def test_file_level_no_line(self):
        body = prf.render_body(
            issue("docs/README.md", "", item="filename-check"),
            "docs/README.md",
            None,
            False,
        )
        self.assertEqual(
            body.split("\n")[0], "[一般] [通用规则] [filename-check] docs/README.md"
        )

    def test_multiline_collapsed(self):
        i = issue("docs/README.md", "3")
        i["description"] = "第一行\n第二行"
        body = prf.render_body(i, "docs/README.md", 3, True)
        self.assertIn("第一行 第二行", body)
        self.assertNotIn("第一行\n第二行", body)


class SubmitOneTest(unittest.TestCase):
    """submit_one 的 400 处理：回查防重发 + 重试 + 降级补文件行号。"""

    ENTRY = {
        "file": "docs/README.md",
        "line": 63,
        "inline": True,
        "body": "[严重] [通用规则] [AICheck] [重复字/单词检查]\n\n**问题**：x\n\n**建议**：y",
        "rule_item": "AICheck",
        "rule_name": "重复字/单词检查",
    }

    @staticmethod
    def _http_error_400():
        return urllib.error.HTTPError(
            "https://example.com", 400, "Bad Request", None, None
        )

    def test_400_but_server_created_adopts_existing(self):
        """假报错：POST 400 但服务端已创建——回查命中直接采用，不重发、不降级。"""
        posts = []

        def fake_api(method, url, token, payload=None, timeout=30):
            if method == "POST":
                posts.append(payload)
                raise self._http_error_400()
            raise AssertionError("回查命中后不应发生其他请求")

        created = [{"id": 999, "body": self.ENTRY["body"]}]
        with (
            mock.patch.object(prf, "api_request", side_effect=fake_api),
            mock.patch.object(prf, "get_existing_comments", return_value=created),
        ):
            status, note_id, _ = prf.submit_one(
                "https://example.com", "o/r", 1, "t", dict(self.ENTRY)
            )
        self.assertEqual(status, "ok")
        self.assertEqual(note_id, 999)
        self.assertEqual(len(posts), 1)

    def test_400_retry_then_fallback_plain_has_location(self):
        """真不可锚定：两次 400 且确认未创建——降级普通评论，正文首行补文件行号。"""
        calls = []

        def fake_api(method, url, token, payload=None, timeout=30):
            calls.append((method, payload))
            if len(calls) <= 2:
                raise self._http_error_400()
            return {"id": "plain-1"}

        with (
            mock.patch.object(prf, "api_request", side_effect=fake_api),
            mock.patch.object(prf, "get_existing_comments", return_value=[]),
        ):
            status, note_id, _ = prf.submit_one(
                "https://example.com", "o/r", 1, "t", dict(self.ENTRY)
            )
        self.assertEqual(status, "fallback")
        self.assertEqual(note_id, "plain-1")
        self.assertEqual(len(calls), 3)
        self.assertEqual(calls[0][0], "POST")
        self.assertEqual(calls[1][0], "POST")
        self.assertEqual(calls[2][0], "POST")
        self.assertNotIn("path", calls[2][1])
        self.assertTrue(
            calls[2][1]["body"].startswith(
                "[严重] [通用规则] [AICheck] [重复字/单词检查] docs/README.md:63\n"
            )
        )

    def test_transient_400_retry_succeeds(self):
        """瞬态 400（diff 未就绪）：确认未创建后重试一次即成功，落点验证通过。"""
        seq = []

        def fake_api(method, url, token, payload=None, timeout=30):
            seq.append(method)
            if len(seq) == 1:
                raise self._http_error_400()
            if method == "GET":
                return {"position": {"new_line": 63}}
            return {"id": "inline-1"}

        with (
            mock.patch.object(prf, "api_request", side_effect=fake_api),
            mock.patch.object(prf, "get_existing_comments", return_value=[]),
        ):
            status, note_id, _ = prf.submit_one(
                "https://example.com", "o/r", 1, "t", dict(self.ENTRY)
            )
        self.assertEqual(status, "ok")
        self.assertEqual(note_id, "inline-1")
        self.assertEqual(seq, ["POST", "POST", "GET"])

    def test_400_confirm_failed_no_blind_fallback(self):
        """400 且回查失败：不降级、不重发，报 failed 交由人工核查（防双发）。"""
        posts = []

        def fake_api(method, url, token, payload=None, timeout=30):
            if method == "POST":
                posts.append(payload)
                raise self._http_error_400()
            raise AssertionError("回查失败后不应发生其他请求")

        with (
            mock.patch.object(prf, "api_request", side_effect=fake_api),
            mock.patch.object(prf, "get_existing_comments", return_value=None),
        ):
            status, note_id, detail = prf.submit_one(
                "https://example.com", "o/r", 1, "t", dict(self.ENTRY)
            )
        self.assertEqual(status, "failed")
        self.assertIsNone(note_id)
        self.assertEqual(len(posts), 1)
        self.assertIn("人工核查", detail)


class ResolveTokenTest(unittest.TestCase):
    def test_config_file(self):
        with tempfile.NamedTemporaryFile(
            "w", suffix=".json", delete=False, encoding="utf-8"
        ) as fh:
            json.dump({"token": "t-abc", "baseUrl": "https://example.com/api"}, fh)
            path = fh.name
        try:
            args = prf.build_parser().parse_args(
                [
                    "submit",
                    "--comments",
                    "x.json",
                    "--repo",
                    "o/r",
                    "--pr",
                    "1",
                    "--config",
                    path,
                ]
            )
            token, base = prf.resolve_token(args)
            self.assertEqual(token, "t-abc")
            self.assertEqual(base, "https://example.com/api")
        finally:
            os.remove(path)

    def test_config_default_base_url(self):
        with tempfile.NamedTemporaryFile(
            "w", suffix=".json", delete=False, encoding="utf-8"
        ) as fh:
            json.dump({"token": "t-abc"}, fh)
            path = fh.name
        try:
            args = prf.build_parser().parse_args(
                [
                    "submit",
                    "--comments",
                    "x.json",
                    "--repo",
                    "o/r",
                    "--pr",
                    "1",
                    "--config",
                    path,
                ]
            )
            token, base = prf.resolve_token(args)
            self.assertEqual(token, "t-abc")
            self.assertEqual(base, prf.DEFAULT_BASE_URL)
        finally:
            os.remove(path)

    def test_env_fallback(self):
        args = prf.build_parser().parse_args(
            [
                "submit",
                "--comments",
                "x.json",
                "--repo",
                "o/r",
                "--pr",
                "1",
                "--config",
                "/nonexistent/config.json",
            ]
        )
        old = os.environ.get("GITCODE_TOKEN")
        os.environ["GITCODE_TOKEN"] = "t-env"
        try:
            token, base = prf.resolve_token(args)
            self.assertEqual(token, "t-env")
            self.assertEqual(base, prf.DEFAULT_BASE_URL)
        finally:
            if old is None:
                os.environ.pop("GITCODE_TOKEN", None)
            else:
                os.environ["GITCODE_TOKEN"] = old

    def test_missing_token_exits(self):
        args = prf.build_parser().parse_args(
            [
                "submit",
                "--comments",
                "x.json",
                "--repo",
                "o/r",
                "--pr",
                "1",
                "--config",
                "/nonexistent/config.json",
            ]
        )
        old = os.environ.pop("GITCODE_TOKEN", None)
        try:
            with self.assertRaises(SystemExit) as ctx:
                prf.resolve_token(args)
            self.assertEqual(ctx.exception.code, 2)
        finally:
            if old is not None:
                os.environ["GITCODE_TOKEN"] = old


class DedupTest(unittest.TestCase):
    def test_dedup_issues_full_fields(self):
        a = issue("/w/docs/README.md", "12")
        b = issue("/w/docs/README.md", "12")
        c = issue("/w/docs/README.md", "12", item="aicheck")
        kept, dup = prf.dedup_issues([a, b, c])
        self.assertEqual(dup, 1)
        self.assertEqual(len(kept), 2)

    def test_dedup_comments_same_body(self):
        c1 = {"file": "a.md", "line": 3, "body": "x"}
        c2 = {"file": "a.md", "line": 3, "body": "x"}
        c3 = {"file": "a.md", "line": 5, "body": "x"}
        self.assertEqual(len(prf.dedup_comments([c1, c2, c3])), 2)

    def test_dedup_against_existing_file_line(self):
        """file+line 判重须正文指纹相同或规则标识命中——同锚定行不同意见放行。

        合成锚定行（新增文件首行/文件级首个变更行）可承载多条不同意见，
        仅按位置判重会误杀（PR #2238 评审意见）。
        """
        existing = [
            {
                "path": "a.md",
                "position": {"new_line": 3},
                "body": "[一般] [通用规则] [punctuation-check] 旧评论",
            }
        ]
        entries = [
            {
                "file": "a.md",
                "line": 3,
                "body": "新评论",
                "rule_item": "punctuation-check",
                "rule_name": "缺少空格",
            },
            {
                "file": "a.md",
                "line": 3,
                "body": "另一条",
                "rule_item": "codespell-check",
                "rule_name": "拼写错误",
            },
        ]
        kept, skipped = prf.dedup_against_existing(entries, existing)
        self.assertEqual(len(skipped), 1)
        self.assertEqual(skipped[0]["rule_name"], "缺少空格")
        self.assertIn("规则标识相同", skipped[0]["skip_reason"])
        self.assertEqual(len(kept), 1)
        self.assertEqual(kept[0]["rule_name"], "拼写错误")

    def test_dedup_against_existing_body(self):
        existing = [
            {"path": "old.md", "position": {"new_line": 1}, "body": "第 1 行  问题：x"}
        ]
        entries = [{"file": "a.md", "line": 9, "body": "第1行问题：x"}]
        kept, _ = prf.dedup_against_existing(entries, existing)
        self.assertEqual(len(kept), 0)

    def test_dedup_against_existing_none(self):
        entries = [{"file": "a.md", "line": 9, "body": "x"}]
        kept, skipped = prf.dedup_against_existing(entries, None)
        self.assertEqual((len(kept), len(skipped)), (1, 0))

    def test_dedup_against_existing_proximity_same_rule(self):
        existing = [
            {
                "path": "a.md",
                "position": {"new_line": 3},
                "body": "[一般] [通用规则] [punctuation-check] [中英文符号混用] 正文",
            }
        ]
        entries = [
            {
                "file": "a.md",
                "line": 6,
                "body": "新评论",
                "rule_item": "punctuation-check",
                "rule_name": "中英文符号混用",
            },
            {
                "file": "a.md",
                "line": 6,
                "body": "新评论",
                "rule_item": "codespell-check",
                "rule_name": "拼写错误",
            },
            {
                "file": "a.md",
                "line": 20,
                "body": "远处",
                "rule_item": "punctuation-check",
                "rule_name": "中英文符号混用",
            },
            {
                "file": "b.md",
                "line": 4,
                "body": "他文件",
                "rule_item": "punctuation-check",
                "rule_name": "中英文符号混用",
            },
        ]
        kept, skipped = prf.dedup_against_existing(entries, existing)
        self.assertEqual(len(skipped), 1)
        self.assertEqual(skipped[0]["body"], "新评论")
        self.assertIn("疑似同一问题", skipped[0]["skip_reason"])
        self.assertEqual(len(kept), 3)

    def test_entry_rule_tags_from_body(self):
        entry = {"body": "[严重] [通用规则] [punctuation-check] [中英文符号混用] 正文"}
        tags = prf.entry_rule_tags(entry)
        self.assertIn("punctuation-check", tags)
        self.assertIn("中英文符号混用", tags)
        self.assertNotIn(prf.GENERIC_RULE_GROUP, tags)

    def test_dedup_against_existing_proximity_disabled(self):
        existing = [
            {"path": "a.md", "position": {"new_line": 3}, "body": "x punctuation-check"}
        ]
        entries = [
            {"file": "a.md", "line": 5, "body": "y", "rule_item": "punctuation-check"}
        ]
        kept, _ = prf.dedup_against_existing(entries, existing, proximity=0)
        self.assertEqual(len(kept), 1)

    def test_load_record_missing(self):
        self.assertEqual(prf.load_record("/nonexistent/path/record.json"), [])


class FirstHeadLineTest(unittest.TestCase):
    """first_head_line：合成锚定行须取 head 侧非空区间起始行（PR #2238 评审意见）。"""

    def test_skips_pure_deletion_range(self):
        self.assertEqual(prf.first_head_line([[1, 0], [5, 6]]), 5)

    def test_all_invalid_returns_none(self):
        self.assertIsNone(prf.first_head_line([[1, 0]]))
        self.assertIsNone(prf.first_head_line([]))
        self.assertIsNone(prf.first_head_line(None))

    def test_normal_range(self):
        self.assertEqual(prf.first_head_line([[10, 15]]), 10)


class FilterEndToEndTest(unittest.TestCase):
    def test_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            diff_path = os.path.join(tmp, "p.diff")
            result_path = os.path.join(tmp, "r.json")
            out_path = os.path.join(tmp, "o.json")
            with open(diff_path, "w", encoding="utf-8") as fh:
                fh.write(DIFF)
            issues = [
                issue("/w/docs/README.md", "12"),
                issue("/w/docs/README.md", "12"),
                issue("/w/docs/README.md", "17", item="aicheck", level="提示"),
                issue("/w/docs/README.md", ""),
                issue(
                    "/w/docs/新增文档.md", "3", item="compliance-check", level="严重"
                ),
                issue("/w/docs/gone.md", "2"),
                issue("/w/docs/README.md", "25"),
                issue(
                    "/w/docs/other/zzz.md", "2", item="codespell-check", level="提示"
                ),
            ]
            with open(result_path, "w", encoding="utf-8") as fh:
                json.dump(
                    {"summary": {"mode": "full"}, "issues": issues},
                    fh,
                    ensure_ascii=False,
                )
            args = prf.build_parser().parse_args(
                [
                    "filter",
                    "--diff",
                    diff_path,
                    "--result",
                    result_path,
                    "--output",
                    out_path,
                    "--comments",
                    os.path.join(tmp, "c.json"),
                ]
            )
            prf.cmd_filter(args)
            with open(out_path, encoding="utf-8") as fh:
                out = json.load(fh)
            with open(os.path.join(tmp, "c.json"), encoding="utf-8") as fh:
                comments = json.load(fh)
        self.assertEqual(
            out["stats"],
            {
                "total": 8,
                "kept": 4,
                "dedup_removed": 1,
                "dropped_existing": 3,
                "cross_file_kept": 0,
                "report_only": 1,
                "files_in_diff": 3,
            },
        )
        kept_keys = [(i["file_name"], i["line_number"]) for i in out["issues"]]
        self.assertIn(("README.md", "12"), kept_keys)
        self.assertIn(("README.md", ""), kept_keys)
        self.assertIn(("新增文档.md", "3"), kept_keys)
        self.assertNotIn(("README.md", "25"), kept_keys)
        # 评论清单仅含行级：hunk 内 12、文件级锚定首个变更行、新增文档 3；
        # ±3 保留但 hunk 外的 17 仅入报告（report_only），不进评论清单
        self.assertEqual(len(comments), 3)
        self.assertTrue(all(c["inline"] for c in comments))
        self.assertEqual(comments[0]["file"], "docs/README.md")
        self.assertEqual(comments[0]["line"], 12)
        self.assertEqual(comments[1]["file"], "docs/README.md")
        self.assertEqual(comments[1]["line"], 10)
        self.assertIn("docs/README.md", comments[1]["body"].splitlines()[0])
        self.assertEqual(comments[2]["file"], "docs/新增文档.md")
        self.assertEqual(comments[2]["line"], 3)

    def test_file_level_anchor_skips_pure_deletion_first_hunk(self):
        """文件级锚定：首个 hunk 为纯删除时取下一非空区间；全无效时 report_only。"""
        with tempfile.TemporaryDirectory() as tmp:
            diff_path = os.path.join(tmp, "p.diff")
            result_path = os.path.join(tmp, "r.json")
            out_path = os.path.join(tmp, "o.json")
            comments_path = os.path.join(tmp, "c.json")
            with open(diff_path, "w", encoding="utf-8") as fh:
                fh.write(
                    """diff --git a/docs/mix.md b/docs/mix.md
index 1111111..2222222 100644
--- a/docs/mix.md
+++ b/docs/mix.md
@@ -1,3 +0,0 @@
-gone1
-gone2
-gone3
@@ -8,4 +5,3 @@
+kept8
+kept9
+kept10
diff --git a/docs/only_del.md b/docs/only_del.md
index 3333333..4444444 100644
--- a/docs/only_del.md
+++ b/docs/only_del.md
@@ -1,2 +0,0 @@
-old1
-old2
"""
                )
            issues = [
                issue("/w/docs/mix.md", "", item="filename-check"),
                issue("/w/docs/only_del.md", "", item="filename-check"),
            ]
            with open(result_path, "w", encoding="utf-8") as fh:
                json.dump({"issues": issues}, fh, ensure_ascii=False)
            args = prf.build_parser().parse_args(
                [
                    "filter",
                    "--diff",
                    diff_path,
                    "--result",
                    result_path,
                    "--output",
                    out_path,
                    "--comments",
                    comments_path,
                ]
            )
            prf.cmd_filter(args)
            with open(out_path, encoding="utf-8") as fh:
                out = json.load(fh)
            with open(comments_path, encoding="utf-8") as fh:
                comments = json.load(fh)
        self.assertEqual(out["stats"]["kept"], 2)
        self.assertEqual(out["stats"]["report_only"], 1)
        # mix.md：首个 hunk 纯删除 → 锚定下一非空区间起始行 5（不产出非法行号）
        self.assertEqual(len(comments), 1)
        self.assertTrue(comments[0]["inline"])
        self.assertEqual(comments[0]["file"], "docs/mix.md")
        self.assertEqual(comments[0]["line"], 5)
        self.assertIn("docs/mix.md", comments[0]["body"].splitlines()[0])

    def test_end_to_end_bare_array_result(self):
        """docs-api-review 契约：--result 为裸 issue 数组，location 为 vscode:// URI。

        验证三点：裸数组可直接消费；vscode://file/ 绝对路径与 diff 内仓库相对
        路径的后缀匹配有效；评论首行四中括号取 11 字段契约。
        """
        with tempfile.TemporaryDirectory() as tmp:
            diff_path = os.path.join(tmp, "p.diff")
            result_path = os.path.join(tmp, "r.json")
            out_path = os.path.join(tmp, "o.json")
            comments_path = os.path.join(tmp, "c.json")
            with open(diff_path, "w", encoding="utf-8") as fh:
                fh.write(DIFF)
            hit = issue("/w/docs/README.md", "12", item="函数原型代码块规范", level="严重")
            hit["rule_group"] = "通用API模板规则"
            hit["rule_name"] = "函数原型代码块未设置语言类型"
            hit["location"] = "vscode://file/D:\\w\\docs\\README.md:12"
            existing = issue("/w/docs/README.md", "30", item="产品支持情况列表形式")
            existing["rule_group"] = "通用API模板规则"
            existing["location"] = "vscode://file/D:\\w\\docs\\README.md:30"
            with open(result_path, "w", encoding="utf-8") as fh:
                json.dump([hit, existing], fh, ensure_ascii=False)
            args = prf.build_parser().parse_args(
                [
                    "filter",
                    "--diff",
                    diff_path,
                    "--result",
                    result_path,
                    "--output",
                    out_path,
                    "--comments",
                    comments_path,
                ]
            )
            prf.cmd_filter(args)
            with open(out_path, encoding="utf-8") as fh:
                out = json.load(fh)
            with open(comments_path, encoding="utf-8") as fh:
                comments = json.load(fh)
        self.assertEqual(
            out["stats"],
            {
                "total": 2,
                "kept": 1,
                "dedup_removed": 0,
                "dropped_existing": 1,
                "cross_file_kept": 0,
                "report_only": 0,
                "files_in_diff": 3,
            },
        )
        self.assertEqual(len(comments), 1)
        self.assertTrue(comments[0]["inline"])
        self.assertEqual(comments[0]["file"], "docs/README.md")
        self.assertEqual(comments[0]["line"], 12)
        self.assertTrue(
            comments[0]["body"].startswith(
                "[严重] [通用API模板规则] [函数原型代码块规范] "
                "[函数原型代码块未设置语言类型]\n"
            )
        )


class SubmitOneAnchorTest(unittest.TestCase):
    """submit_one 锚定形态：LEFT（删除文件）payload 与非数字 id 处理。"""

    _http_error_400 = staticmethod(
        lambda: urllib.error.HTTPError(
            "https://example.com", 400, "Bad Request", None, None
        )
    )

    ENTRY = {
        "file": "docs/README.md",
        "line": 63,
        "inline": True,
        "body": "[严重] [通用规则] [AICheck] [重复字/单词检查]\n\n**问题**：x\n\n**建议**：y",
        "rule_item": "AICheck",
        "rule_name": "重复字/单词检查",
    }

    def test_left_side_payload_and_readback(self):
        """LEFT 锚定（删除文件）：payload 用 old_line+side=LEFT，回读 position.old_line。"""
        posts = []

        def fake_api(method, url, token=None, payload=None, timeout=30):
            if method == "POST":
                posts.append(payload)
                return {"id": 321}
            return {"position": {"old_line": 1}}

        entry = dict(self.ENTRY, file="docs/gone.md", line=1, side="LEFT")
        with mock.patch.object(prf, "api_request", side_effect=fake_api):
            status, note_id, _ = prf.submit_one(
                "https://example.com", "o/r", 1, "t", entry
            )
        self.assertEqual(status, "ok")
        self.assertEqual(note_id, 321)
        self.assertEqual(posts[0]["old_line"], 1)
        self.assertEqual(posts[0]["side"], "LEFT")
        self.assertNotIn("position", posts[0])

    def test_hex_id_adopts_created_comment(self):
        """响应 id 为不可回读的十六进制串：按正文回查命中则采用数字 note_id。"""

        def fake_api(method, url, token=None, payload=None, timeout=30):
            if method == "POST":
                return {"id": "b050f974hex"}
            raise self._http_error_400()

        existing = [{"id": 888, "body": self.ENTRY["body"], "path": "docs/README.md"}]
        with (
            mock.patch.object(prf, "api_request", side_effect=fake_api),
            mock.patch.object(prf, "get_existing_comments", return_value=existing),
        ):
            status, note_id, detail = prf.submit_one(
                "https://example.com", "o/r", 1, "t", dict(self.ENTRY)
            )
        self.assertEqual(status, "ok")
        self.assertEqual(note_id, 888)
        self.assertIn("回查", detail)

    def test_hex_id_miss_trusts_2xx(self):
        """非数字 id 且正文回查未命中：按 2xx 响应视为提交成功（不重发防双发）。"""

        def fake_api(method, url, token=None, payload=None, timeout=30):
            if method == "POST":
                return {"id": "b050f974hex"}
            raise self._http_error_400()

        with (
            mock.patch.object(prf, "api_request", side_effect=fake_api),
            mock.patch.object(prf, "get_existing_comments", return_value=[]),
        ):
            status, note_id, detail = prf.submit_one(
                "https://example.com", "o/r", 1, "t", dict(self.ENTRY)
            )
        self.assertEqual(status, "ok")
        self.assertEqual(note_id, "b050f974hex")
        self.assertIn("视为提交成功", detail)


if __name__ == "__main__":
    unittest.main()


class ParseDiffStatusTest(unittest.TestCase):
    """parse_diff_statuses：新增/删除文件状态识别。"""

    @classmethod
    def setUpClass(cls):
        fd, cls.path = tempfile.mkstemp(suffix=".diff")
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(DIFF)
        cls.statuses = prf.parse_diff_statuses(cls.path)

    @classmethod
    def tearDownClass(cls):
        os.remove(cls.path)

    def test_added_file(self):
        self.assertEqual(self.statuses.get("docs/新增文档.md"), "added")

    def test_deleted_file(self):
        self.assertEqual(self.statuses.get("docs/gone.md"), "deleted")

    def test_modified_file_not_listed(self):
        self.assertNotIn("docs/README.md", self.statuses)
        self.assertNotIn("docs/no-count.md", self.statuses)


class CrossFileSyncKeepTest(unittest.TestCase):
    """索引文件同步检查跨文件锚定：引用 diff 新增/删除文件的问题视为 PR 引入保留。

    该类问题的锚定行在索引文件（应补/应删条目处），通常不在变更 hunk 内，
    原红线规则会误判为存量剔除——修复后按引用文件归属判定。
    """

    @classmethod
    def setUpClass(cls):
        fd, cls.path = tempfile.mkstemp(suffix=".diff")
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(DIFF)
        cls.ranges = prf.parse_diff(cls.path)
        cls.statuses = prf.parse_diff_statuses(cls.path)

    @classmethod
    def tearDownClass(cls):
        os.remove(cls.path)

    def sync_issue(self, file, line, desc):
        it = issue(file, line, item="compliance-check", level="严重")
        it["rule_name"] = "索引文件同步检查"
        it["description"] = desc
        return it

    def test_line_outside_hunk_normally_dropped(self):
        it = self.sync_issue(
            "/w/docs/README.md", 2, "新增文件 docs/新增文档.md 未被任何产品索引文件链接"
        )
        self.assertFalse(prf.issue_kept(it, self.ranges, 3)[0])

    def test_sync_ref_in_diff_hit(self):
        it = self.sync_issue(
            "/w/docs/README.md", 2, "新增文件 docs/新增文档.md 未被任何产品索引文件链接"
        )
        self.assertEqual(
            prf.sync_ref_in_diff(it, self.statuses), ("docs/新增文档.md", "added")
        )

    def test_sync_ref_deleted_file(self):
        it = self.sync_issue(
            "/w/docs/README.md", 2, "删除文件 docs/gone.md 后索引仍链接该文件"
        )
        self.assertEqual(
            prf.sync_ref_in_diff(it, self.statuses), ("docs/gone.md", "deleted")
        )

    def test_sync_ref_not_in_diff(self):
        it = self.sync_issue(
            "/w/docs/README.md", 2, "新增文件 docs/other.md 未被任何产品索引文件链接"
        )
        self.assertEqual(prf.sync_ref_in_diff(it, self.statuses), (None, None))

    def test_other_rule_name_not_rescued(self):
        it = issue("/w/docs/README.md", 2, item="compliance-check")
        it["rule_name"] = "产品型号命名合规检查"
        it["description"] = "新增文件 docs/新增文档.md 相关的存量问题"
        self.assertFalse(prf.issue_kept(it, self.ranges, 3)[0])
        # 非 索引文件同步检查 规则不进入跨文件保留（cmd_filter 侧按 rule_name 门控）

    def test_cmd_filter_keeps_cross_file_sync_issue(self):
        """引用新增文件：保留并渲染为行级评论，锚定新增文件首个变更行。"""
        result = {
            "issues": [
                self.sync_issue(
                    "/w/docs/README.md",
                    2,
                    "新增文件 docs/新增文档.md 所在目录下的文档属于产品文档范围，"
                    "但该文件未被任何产品索引文件链接，索引未同步修改",
                ),
                issue("/w/docs/README.md", 2, item="punctuation-check"),
            ]
        }
        with tempfile.TemporaryDirectory() as td:
            rp = os.path.join(td, "r.json")
            op = os.path.join(td, "o.json")
            cp = os.path.join(td, "c.json")
            with open(rp, "w", encoding="utf-8") as fh:
                json.dump(result, fh, ensure_ascii=False)
            args = mock.Mock(
                diff=self.path, result=rp, output=op, comments=cp, context=3
            )
            prf.cmd_filter(args)
            with open(op, encoding="utf-8") as fh:
                out = json.load(fh)
            with open(cp, encoding="utf-8") as fh:
                comments = json.load(fh)
        self.assertEqual(out["stats"]["kept"], 1)
        self.assertEqual(out["stats"]["dropped_existing"], 1)
        self.assertEqual(out["stats"]["cross_file_kept"], 1)
        self.assertEqual(out["issues"][0]["rule_name"], "索引文件同步检查")
        # 行级评论锚定新增文件首个变更行（docs/新增文档.md 的 hunk 从第 1 行起）
        self.assertTrue(comments[0]["inline"])
        self.assertEqual(comments[0]["file"], "docs/新增文档.md")
        self.assertEqual(comments[0]["line"], 1)
        # 正文首行保留问题的索引锚定位置（修复位置与锚定位置不同）
        self.assertIn("docs/README.md:2", comments[0]["body"].splitlines()[0])

    def test_cmd_filter_deleted_ref_inline_left(self):
        """引用删除文件：行级评论锚定删除文件自身（side=LEFT，旧侧行 1）。"""
        result = {
            "issues": [
                self.sync_issue(
                    "/w/docs/README.md",
                    2,
                    "删除文件 docs/gone.md 后产品索引文件仍链接该文件，索引未同步修改",
                )
            ]
        }
        with tempfile.TemporaryDirectory() as td:
            rp = os.path.join(td, "r.json")
            op = os.path.join(td, "o.json")
            cp = os.path.join(td, "c.json")
            with open(rp, "w", encoding="utf-8") as fh:
                json.dump(result, fh, ensure_ascii=False)
            args = mock.Mock(
                diff=self.path, result=rp, output=op, comments=cp, context=3
            )
            prf.cmd_filter(args)
            with open(op, encoding="utf-8") as fh:
                out = json.load(fh)
            with open(cp, encoding="utf-8") as fh:
                comments = json.load(fh)
        self.assertEqual(out["stats"]["kept"], 1)
        self.assertEqual(out["stats"]["cross_file_kept"], 1)
        self.assertEqual(out["stats"]["report_only"], 0)
        self.assertEqual(len(comments), 1)
        self.assertTrue(comments[0]["inline"])
        self.assertEqual(comments[0]["side"], "LEFT")
        self.assertEqual(comments[0]["file"], "docs/gone.md")
        self.assertEqual(comments[0]["line"], 1)
        # 正文首行保留问题的索引锚定位置（修复位置与锚定位置不同）
        self.assertIn("docs/README.md:2", comments[0]["body"].splitlines()[0])
