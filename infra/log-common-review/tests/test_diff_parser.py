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

from diff_parser import added_review_units, parse_unified_diff


class DiffParserTest(unittest.TestCase):
    def test_parser_tracks_added_lines_and_new_file_numbers(self):
        doc = parse_unified_diff("""diff --git a/a.cpp b/a.cpp
@@ -3,2 +3,4 @@
 old();
+LOGE(\"bad\");
+next();
 tail();
""")
        unit = added_review_units(doc)[0]
        self.assertEqual(unit.file, "a.cpp")
        self.assertEqual([line.new_line for line in unit.added_lines], [4, 5])
        self.assertEqual(unit.lines[0].new_line, 3)

    def test_parser_excludes_deletions_and_tracks_multiple_hunks(self):
        doc = parse_unified_diff("""diff --git a/a.cpp b/a.cpp
--- a/a.cpp
+++ b/a.cpp
@@ -1,2 +1,2 @@
-old();
+new();
 keep();
@@ -9,1 +9,2 @@
 tail();
+LOGI(\"added\");
""")
        file = doc.files[0]
        self.assertEqual(file.status, "modified")
        self.assertEqual(len(file.hunks), 2)
        self.assertEqual([line.new_line for line in file.added_lines], [1, 10])
        unit = added_review_units(doc)[0]
        self.assertEqual(
            [line.text for line in unit.added_lines], ["new();", 'LOGI("added");']
        )

    def test_new_file_starts_at_line_one(self):
        doc = parse_unified_diff("""diff --git /dev/null b/new.py
new file mode 100644
--- /dev/null
+++ b/new.py
@@ -0,0 +1,2 @@
+print(\"one\")
+print(\"two\")
""")
        file = doc.files[0]
        self.assertEqual(file.status, "added")
        self.assertEqual(file.file, "new.py")
        self.assertEqual([line.new_line for line in file.added_lines], [1, 2])

    def test_binary_and_deleted_files_are_not_review_units(self):
        doc = parse_unified_diff("""diff --git a/image.png b/image.png
deleted file mode 100644
Binary files a/image.png and /dev/null differ
diff --git a/old.cpp b/old.cpp
deleted file mode 100644
--- a/old.cpp
+++ /dev/null
@@ -1,1 +0,0 @@
-LOGE(\"gone\");
""")
        self.assertTrue(doc.files[0].is_binary)
        self.assertEqual(doc.files[1].status, "deleted")
        self.assertEqual(added_review_units(doc), [])

    def test_rename_paths_and_quoted_paths_are_preserved(self):
        doc = parse_unified_diff("""diff --git "a/src/old file.cpp" "b/src/new file.cpp"
similarity index 95%
rename from src/old file.cpp
rename to src/new file.cpp
--- "a/src/old file.cpp"
+++ "b/src/new file.cpp"
@@ -1,1 +1,2 @@
 keep();
+LOGI("new");
""")
        file = doc.files[0]
        self.assertEqual(file.status, "renamed")
        self.assertEqual(file.old_file, "src/old file.cpp")
        self.assertEqual(file.new_file, "src/new file.cpp")
        self.assertEqual(file.file, "src/new file.cpp")

    def test_malformed_hunk_count_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "行数与头部不一致"):
            parse_unified_diff("""diff --git a/a.cpp b/a.cpp
@@ -1,2 +1,2 @@
+only one line
""")

    def test_context_and_deleted_line_numbers_are_distinct(self):
        doc = parse_unified_diff("""diff --git a/a.cpp b/a.cpp
@@ -4,3 +4,3 @@
 before();
-old();
+new();
 after();
""")
        lines = doc.files[0].hunks[0].lines
        self.assertEqual(
            [(line.old_line, line.new_line) for line in lines],
            [(4, 4), (5, None), (None, 5), (6, 6)],
        )

    def test_unquoted_spaces_in_git_paths(self):
        doc = parse_unified_diff("""diff --git a/src/a b.cpp b/src/a b.cpp
--- a/src/a b.cpp\t
+++ b/src/a b.cpp\t
@@ -1 +1 @@
-old();
+new();
""")
        self.assertEqual(added_review_units(doc)[0].file, "src/a b.cpp")

    def test_git_quoted_octal_paths_are_decoded_as_utf8(self):
        doc = parse_unified_diff(r"""diff --git "a/\344\270\255.cpp" "b/\344\270\255.cpp"
--- "a/\344\270\255.cpp"
+++ "b/\344\270\255.cpp"
@@ -1 +1 @@
-old();
+new();
""")
        self.assertEqual(added_review_units(doc)[0].file, "中.cpp")

    def test_hunk_body_that_resembles_file_headers(self):
        doc = parse_unified_diff(r"""diff --git a/a.cpp b/a.cpp
--- a/a.cpp
+++ b/a.cpp
@@ -1 +1 @@
--- old();
\ No newline at end of file
+++ new();
\ No newline at end of file
""")
        unit = added_review_units(doc)[0]
        self.assertEqual(unit.file, "a.cpp")
        self.assertEqual(unit.added_lines[0].text, "++ new();")

    def test_standalone_unified_diff_can_contain_multiple_files(self):
        doc = parse_unified_diff("""--- a/first.cpp	2025-01-01
+++ b/first.cpp	2025-01-02
@@ -1 +1 @@
-old();
+new();
--- a/second.cpp	2025-01-01
+++ b/second.cpp	2025-01-02
@@ -1 +1 @@
-old();
+new();
""")
        self.assertEqual(
            [unit.file for unit in added_review_units(doc)], ["first.cpp", "second.cpp"]
        )

    def test_unicode_line_separator_is_preserved_in_source(self):
        doc = parse_unified_diff(
            "diff --git a/a.cpp b/a.cpp\n@@ -1 +1 @@\n-old\n+new\u2028line\n"
        )
        self.assertEqual(
            added_review_units(doc)[0].added_lines[0].text, "new\u2028line"
        )

    def test_blank_context_without_prefix_keeps_line_numbers(self):
        doc = parse_unified_diff(
            "diff --git a/a.cpp b/a.cpp\n"
            "@@ -1,3 +1,3 @@\n keep();\n\n-old();\n+new();\n"
        )
        unit = added_review_units(doc)[0]
        self.assertEqual(
            [(line.kind, line.new_line, line.text) for line in unit.lines],
            [
                ("context", 1, "keep();"),
                ("context", 2, ""),
                ("delete", None, "old();"),
                ("add", 3, "new();"),
            ],
        )

    def test_extra_hunk_lines_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "行数与头部不一致"):
            parse_unified_diff(
                "diff --git a/a.cpp b/a.cpp\n@@ -1 +1 @@\n-old\n+new\n+extra\n"
            )

    def test_zero_is_not_a_valid_line_number_for_a_nonempty_range(self):
        with self.assertRaisesRegex(ValueError, "起始行号"):
            parse_unified_diff("diff --git a/a.cpp b/a.cpp\n@@ -1 +0 @@\n-old\n+new\n")

    def test_nonempty_input_without_a_patch_is_rejected(self):
        for payload in ("garbage", " a.cpp | 2 +-\n 1 file changed\n"):
            with (
                self.subTest(payload=payload),
                self.assertRaisesRegex(ValueError, "unified diff"),
            ):
                parse_unified_diff(payload)

    def test_combined_diff_gets_a_unified_diff_error(self):
        for header in ("diff --cc file.cpp", "diff --combined file.cpp"):
            with (
                self.subTest(header=header),
                self.assertRaisesRegex(ValueError, "重新生成 unified diff"),
            ):
                parse_unified_diff(header + "\n")

    def test_standalone_file_header_requires_a_new_path(self):
        with self.assertRaisesRegex(ValueError, r"缺少 \+\+\+"):
            parse_unified_diff("--- old.cpp\n")

    def test_git_no_prefix_keeps_real_a_and_b_directory_names(self):
        for path in ("a/file.cpp", "b/file.cpp", "a/space b/file.cpp"):
            with self.subTest(path=path):
                diff = (
                    f"diff --git {path} {path}\n--- {path}\n+++ {path}\n"
                    "@@ -1 +1 @@\n-old();\n+new();\n"
                )
                unit = added_review_units(parse_unified_diff(diff))[0]
                self.assertEqual(
                    (unit.old_file, unit.new_file, unit.file), (path, path, path)
                )

    def test_git_no_prefix_keeps_the_new_files_b_directory(self):
        doc = parse_unified_diff(
            "diff --git b/new.cpp b/new.cpp\nnew file mode 100644\n"
            "--- /dev/null\n+++ b/new.cpp\n@@ -0,0 +1 @@\n+new();\n"
        )
        self.assertEqual(added_review_units(doc)[0].file, "b/new.cpp")

    def test_git_no_prefix_rename_metadata_identifies_real_paths(self):
        doc = parse_unified_diff(
            "diff --git a/file.cpp b/file.cpp\n"
            "similarity index 80%\nrename from a/file.cpp\n"
            "rename to b/file.cpp\n--- a/file.cpp\n+++ b/file.cpp\n"
            "@@ -1 +1 @@\n-old();\n+new();\n"
        )
        unit = added_review_units(doc)[0]
        self.assertEqual((unit.old_file, unit.new_file), ("a/file.cpp", "b/file.cpp"))

    def test_blank_and_metadata_only_diffs_are_valid(self):
        self.assertEqual(parse_unified_diff(" \n\t\n").files, [])
        doc = parse_unified_diff(
            "diff --git a/old.cpp b/new.cpp\n"
            "similarity index 100%\nrename from old.cpp\nrename to new.cpp\n"
        )
        self.assertEqual(doc.files[0].file, "new.cpp")
        self.assertEqual(added_review_units(doc), [])

    def test_git_format_patch_allows_commit_text_before_diff(self):
        doc = parse_unified_diff(
            "From 0123456 Mon Sep 17 00:00:00 2001\n"
            "Subject: [PATCH] change logging\n\n"
            "--- text in commit message\n\n---\n a.cpp | 2 + -\n\n"
            "diff --git a/a.cpp b/a.cpp\n--- a/a.cpp\n+++ b/a.cpp\n"
            "@@ -1 +1 @@\n-old();\n+new();\n-- \n2.50.1\n"
        )
        self.assertEqual([file.file for file in doc.files], ["a.cpp"])
