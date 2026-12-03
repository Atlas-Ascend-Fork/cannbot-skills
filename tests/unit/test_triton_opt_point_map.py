#!/usr/bin/env python3
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""症状→编号映射与 latency-optimizer Index.md 的漂移校验。

Index 一旦改号或改名，本测试立即失败，提示同步 optimization-point-map.md——
否则会把过期编号交给上游（旧映射表正是因为改号而失效：解耦曾编号 19，现为 18）。
"""

import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MAP = ROOT / "ops/triton-simulator-optimizer/references/optimization-point-map.md"
INDEX = ROOT / "ops/triton-latency-optimizer/references/Index.md"


def parse_index():
    rows = {}
    for line in INDEX.read_text(encoding="utf-8").splitlines():
        m = re.match(r"\|\s*(\d{1,2})\s*\|\s*([^|]+?)\s*\|", line)
        if m:
            rows[int(m.group(1))] = m.group(2).strip()
    return rows


def parse_primary_pairs():
    """抽取映射表里加粗的主编号 (编号, 名称)；备选编号为叙述文本，不做漂移校验。"""
    pairs = []
    for m in re.finditer(
        r"\*\*(\d{1,2})\s+([^*|]+?)\*\*", MAP.read_text(encoding="utf-8")
    ):
        pairs.append((int(m.group(1)), m.group(2).strip()))
    return pairs


@unittest.skipUnless(MAP.is_file() and INDEX.is_file(), "映射表或 Index 缺失")
class OptimizationPointMapDriftTests(unittest.TestCase):
    def test_primary_numbers_match_index_names(self):
        index = parse_index()
        self.assertEqual(len(index), 33, f"Index.md 优化点数量变化：{len(index)}")
        pairs = parse_primary_pairs()
        self.assertTrue(pairs, "映射表未解析到任何主编号")
        for num, name in pairs:
            with self.subTest(num=num, name=name):
                self.assertIn(num, index, f"Index.md 已无编号 {num}")
                self.assertEqual(
                    name,
                    index[num],
                    f"编号 {num} 名称漂移：映射表={name!r} Index={index[num]!r}",
                )

    def test_map_covers_main_symptoms_with_primary_number(self):
        text = MAP.read_text(encoding="utf-8")
        symptom_rows = [
            line
            for line in text.splitlines()
            if line.startswith("|") and "--------" not in line and "**" in line
        ]
        self.assertGreaterEqual(len(symptom_rows), 10, "症状行过少，映射覆盖不足")
        for row in symptom_rows:
            self.assertRegex(row, r"\*\*\d{1,2} ", f"缺少主编号: {row[:60]}")


if __name__ == "__main__":
    unittest.main()
