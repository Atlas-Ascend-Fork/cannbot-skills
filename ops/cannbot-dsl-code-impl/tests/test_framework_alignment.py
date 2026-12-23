# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

"""Keep the implementation template and reference routes aligned with current DSL."""

import ast
import unittest
from pathlib import Path


SKILL = Path(__file__).resolve().parents[1]
TEMPLATE = SKILL / "assets/operator_kernel_template.py"


class FrameworkAlignment(unittest.TestCase):
    def test_matmul_result_is_threaded_through_accumulation(self):
        tree = ast.parse(TEMPLATE.read_text(encoding="utf-8"))
        assignments = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Assign)
            and isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Name)
            and node.value.func.id == "matmul"
        ]
        self.assertEqual(len(assignments), 1)
        self.assertEqual(
            ast.dump(assignments[0].targets[0]),
            ast.dump(ast.Name(id="acc", ctx=ast.Store())),
        )

    def test_compiled_program_is_scoped_by_context_manager(self):
        tree = ast.parse(TEMPLATE.read_text(encoding="utf-8"))
        compile_calls = [
            item.context_expr
            for node in ast.walk(tree)
            if isinstance(node, ast.With)
            for item in node.items
            if isinstance(item.context_expr, ast.Call)
            and isinstance(item.context_expr.func, ast.Attribute)
            and item.context_expr.func.attr == "compile"
        ]
        self.assertEqual(len(compile_calls), 1)

    def test_reference_routes_do_not_use_removed_document_tree(self):
        paths = [
            TEMPLATE,
            SKILL / "references/steps/接入实现输入.md",
            SKILL / "references/tuning/流水采集与瓶颈诊断.md",
        ]
        for path in paths:
            with self.subTest(path=path.name):
                content = path.read_text(encoding="utf-8")
                self.assertNotIn("docs/zh", content)
                self.assertNotIn("samples/README.md", content)
        self.assertIn(
            "docs/usage/HOST_KERNEL_JIT.md", paths[1].read_text(encoding="utf-8")
        )
        self.assertIn("docs/usage/RING_BUFFER.md", paths[1].read_text(encoding="utf-8"))
        self.assertIn(
            "docs/vf_raw_register_api.md", paths[2].read_text(encoding="utf-8")
        )
        self.assertIn("docs/usage/LOOPS.md", paths[2].read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
