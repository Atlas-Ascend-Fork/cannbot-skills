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


class LogSpecTest(unittest.TestCase):
    def test_rules_use_fixed_metadata_from_reference(self):
        import log_spec

        self.assertEqual(log_spec.rule_id("禁止中文"), 1)
        self.assertEqual(log_spec.rule_category("禁止中文"), "可读性")
        self.assertEqual(log_spec.rule_severity("敏感信息"), "致命")

    def test_retired_rules_are_removed(self):
        import log_spec

        self.assertEqual([rule["id"] for rule in log_spec.RULES], list(range(1, 25)))
        self.assertTrue(
            {"冗余日志", "内部敏感词", "相同日志文案重复"}.isdisjoint(
                log_spec.rule_names()
            )
        )
        self.assertEqual(log_spec.rule_id("敏感信息"), 5)
        self.assertEqual(log_spec.rule_id("重试循环重复打印底层错误"), 22)
