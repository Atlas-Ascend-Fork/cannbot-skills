#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

import ast
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CURRENT_GUIDES = [
    "ops/cannbot-dsl-best-practice/references/patterns/channel-buffer.md",
    "ops/cannbot-dsl-best-practice/references/patterns/layout-tail.md",
    "ops/cannbot-dsl-best-practice/references/patterns/memory_optimization.md",
    "ops/cannbot-dsl-best-practice/references/patterns/synchronization.md",
    "ops/cannbot-dsl-best-practice/references/patterns/vf.md",
    "ops/cannbot-dsl-best-practice/references/patterns/workspace.md",
    "ops/cannbot-dsl-op-design/references/pipeline-design.md",
    "ops/cannbot-dsl-op-design/templates/design/API.md.templ",
    "ops/cannbot-dsl-op-design/templates/design/Kernel.md.templ",
    "ops/ops-design-paradigms/references/paradigms/contraction/adapters/dsl/capability-mapping.md",
    "ops/ops-design-paradigms/references/paradigms/scatterupdate/adapters/dsl/example/"
    "tensor_scatter_nd_update_dsl/tsnu_sort/sort_dsl.py",
    "ops/ops-design-paradigms/references/paradigms/sortselect/adapters/dsl/example/sort/radix.py",
    "ops/ops-design-paradigms/references/paradigms/sortselect/adapters/dsl/example/sort/sort_radix_more_core.py",
    "ops/ops-design-paradigms/references/paradigms/sortselect/adapters/dsl/example/sort/sort_radix_one_core.py",
    "ops/ops-design-paradigms/references/paradigms/sortselect/adapters/dsl/example/sort/sort_small_axis_insertion.py",
    "ops/ops-design-paradigms/references/paradigms/sortselect/adapters/dsl/example/sort/sort_transpose.py",
]
LEGACY_GATES = [
    "ops/ascendc-performance-best-practices/SKILL.md",
    "ops/ascendc-performance-best-practices/references/common/arch35/cannbotdsl/index.md",
    "ops/ascendc-performance-best-practices/references/flash_attention/arch35/cannbot-dsl/index.md",
    "ops/ascendc-performance-best-practices/references/flash_attention/arch35/cannbot-dsl/assemble/glue-idioms.md",
]
REMOVED_NAMES = {"Channel", "reinterpret", "strided_slice", "make_channel", "make_copy_engine"}
REMOVED_ATTRIBUTES = {"produce", "consume", "reinterpret", "vmerge", "vstore_unalign_begin"}


def python_units(path):
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".py":
        yield 1, text
        return
    active = False
    start = 0
    lines = []
    for line_number, line in enumerate(text.splitlines(), 1):
        if line.startswith("```"):
            if active:
                yield start, "\n".join(lines)
                lines = []
            active = not active and line.strip() == "```python"
            start = line_number + 1
        elif active:
            lines.append(line)


def call_name(call):
    if isinstance(call.func, ast.Name):
        return call.func.id
    if isinstance(call.func, ast.Attribute):
        return call.func.attr
    return None


class DslApiDriftTests(unittest.TestCase):
    def test_current_examples_avoid_removed_interfaces(self):
        for relative in CURRENT_GUIDES:
            path = ROOT / relative
            units = list(python_units(path))
            with self.subTest(file=relative, check="python_coverage"):
                self.assertTrue(units, "current guide must contain a Python example")
            for base_line, source in units:
                with self.subTest(file=relative, line=base_line):
                    tree = ast.parse(source, filename=str(path))
                    for node in ast.walk(tree):
                        if not isinstance(node, ast.Call):
                            continue
                        name = call_name(node)
                        if name is None:
                            continue
                        self.assertNotIn(name, REMOVED_NAMES)
                        self.assertNotIn(name, REMOVED_ATTRIBUTES)
                        keywords = {keyword.arg for keyword in node.keywords}
                        if name == "vsqueeze_and_storeunalign_init":
                            self.assertNotIn("mask", keywords)
                        if name == "vsqueeze_and_storeunalign":
                            self.assertIn("mask", keywords)
                        if name == "mem_copy":
                            self.assertTrue({"engine", "transpose"}.isdisjoint(keywords))

    def test_fa_07_examples_are_isolated_from_current_generation(self):
        for relative in LEGACY_GATES:
            text = (ROOT / relative).read_text(encoding="utf-8")
            with self.subTest(file=relative):
                self.assertIn("0.7.0", text)
                self.assertIn("0.8", text)
                self.assertIn("cannbot-dsl-best-practice", text)
                self.assertTrue("禁止" in text or "不得复制" in text)

    def test_core_review_distinguishes_algorithm_constants(self):
        text = (ROOT / "ops/cannbot-dsl-code-reviewer/references/execution-rules.md").read_text(
            encoding="utf-8"
        )
        self.assertIn("算法常量", text)
        self.assertIn("实际承担设备核数语义", text)


if __name__ == "__main__":
    unittest.main()
