# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Regression tests for comment/literal handling in scan_cv_ratio.py."""

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import scan_cv_ratio  # noqa: E402


def scan_text(text: str):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "kernel.h"
        path.write_text(text, encoding="utf-8")
        return scan_cv_ratio.scan_file(path)


def kinds(hits, name: str):
    return [kind for _, hit_name, kind, _ in hits if hit_name == name]


class ScanCvRatioCommentTest(unittest.TestCase):
    def test_string_with_line_comment_marker_is_not_comment(self):
        hits = scan_text(
            'const char* url = "http://example/x"; '
            "KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);\n"
        )
        self.assertIn("decl", kinds(hits, "kernel_type_12"))

    def test_string_with_block_comment_marker_does_not_swallow_lines(self):
        hits = scan_text(
            'const char* s = "/*";\n'
            "KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_1);\n"
        )
        self.assertIn("decl", kinds(hits, "kernel_type_11"))

    def test_char_literal_with_slash_is_not_comment(self):
        hits = scan_text(
            "char c = '/'; KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);\n"
        )
        self.assertIn("decl", kinds(hits, "kernel_type_12"))

    def test_multiline_block_comment(self):
        hits = scan_text(
            "/*\n"
            "KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);\n"
            "*/\n"
            "KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_1);\n"
        )
        self.assertEqual(kinds(hits, "kernel_type_12"), ["comment"])
        self.assertEqual(kinds(hits, "kernel_type_11"), ["decl"])

    def test_trailing_comment_signal_is_comment(self):
        hits = scan_text("int x; // ASCENDC_TPL_MIX_AIC_1_1\n")
        self.assertEqual(kinds(hits, "kernel_type_11"), ["comment"])

    def test_define_with_block_comment_signal_is_comment(self):
        hits = scan_text("#define X /* ASCENDC_TPL_MIX_AIC_1_1 */\n")
        self.assertEqual(kinds(hits, "kernel_type_11"), ["comment"])

    def test_decl_after_leading_block_comment(self):
        hits = scan_text(
            "/* note */ KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);\n"
        )
        self.assertIn("decl", kinds(hits, "kernel_type_12"))

    def test_arch_guard_and_real_a310_guard(self):
        hits = scan_text("#if (__CCE_AICORE__ == 310)\n#if (__NPU_ARCH__ == 3003)\n")
        self.assertEqual(kinds(hits, "arch_guard"), ["preproc"])
        self.assertEqual(kinds(hits, "a310_guard"), ["other_arch"])


if __name__ == "__main__":
    unittest.main()
