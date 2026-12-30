# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import unittest

from check_ir_after_sync import c_mutex_pairs, c_sync_naming


class AnnotationTests(unittest.TestCase):
    def test_only_new_annotation_comments_fail(self):
        from check_ir_after_sync import c_no_leak

        original = "x = 1  # [API:Cast]\n"
        self.assertTrue(c_no_leak(original, original)[0])
        self.assertFalse(c_no_leak(original + "# [Buffer:tmp]\n", original)[0])
        self.assertFalse(c_no_leak(original * 2, original)[0])
        self.assertTrue(c_no_leak('x = "# [API:Cast]"')[0])


class ZeroSlotTests(unittest.TestCase):
    def test_frozen_empty_layout_and_legacy_marker(self):
        for source in ("UB_BUFFERS = []", "DEGENERATE = True"):
            with self.subTest(source=source):
                self.assertIsNone(c_sync_naming(source)[0])
                self.assertIsNone(c_mutex_pairs(source)[0])

    def test_missing_or_ambiguous_layout_does_not_skip_mutex_checks(self):
        for source in (
            "",
            "UB_BUFFERS = ['slot']\nDEGENERATE = True",
            "UB_BUFFERS = []\nUB_BUFFERS = []",
            "UB_BUFFERS = list()",
            "def process():\n    UB_BUFFERS = []",
        ):
            with self.subTest(source=source):
                self.assertIs(c_sync_naming(source)[0], False)
                self.assertIs(c_mutex_pairs(source)[0], False)

    def test_empty_layout_still_checks_present_mutex_calls(self):
        source = "UB_BUFFERS = []\nmutex_unlock('MTE2', 0)"
        self.assertIs(c_mutex_pairs(source)[0], False)


class MutexExitTests(unittest.TestCase):
    def test_exit_must_release_locks(self):
        for action in ("return", "break", "continue"):
            src = f"""def work():
    for item in inputs:
        mutex_lock("V", 1)
        if item:
            {action}
        mutex_unlock("V", 1)
"""
            with self.subTest(action=action):
                self.assertFalse(c_mutex_pairs(src)[0])
                released = src.replace(
                    action, 'mutex_unlock("V", 1)\n            ' + action
                )
                self.assertTrue(c_mutex_pairs(released)[0])

    def test_inner_loop_can_exit_with_outer_lock(self):
        src = """def work():
    mutex_lock("V", 1)
    for item in inputs:
        if item:
            continue
        break
    mutex_unlock("V", 1)
"""
        self.assertTrue(c_mutex_pairs(src)[0])
        self.assertFalse(c_mutex_pairs(src.replace("continue", "return"))[0])

    def test_finally_releases_lock_on_return(self):
        src = """def work():
    mutex_lock("V", 1)
    try:
        if flag:
            return
    finally:
        mutex_unlock("V", 1)
"""
        self.assertTrue(c_mutex_pairs(src)[0])
        self.assertFalse(
            c_mutex_pairs(src.replace("finally:", "finally: pass\n    if flag:"))[0]
        )
