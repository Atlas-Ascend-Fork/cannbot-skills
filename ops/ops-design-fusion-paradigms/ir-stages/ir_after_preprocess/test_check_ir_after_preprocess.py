# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Regression coverage for the public checker's dynamic module loading."""

import os
import py_compile
import sys
from pathlib import Path
import tempfile
import types
import unittest

from check_ir_after_preprocess import c_struct, load_module

sys.path.append(str(Path(__file__).resolve().parents[2] / "validation"))
from integration_support import require_skill


class LoadModuleTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.addCleanup(setattr, sys, "path", sys.path[:])
        self.name = "_preprocess_loader_test"
        missing = object()
        previous = sys.modules.get(self.name, missing)

        def restore():
            if previous is missing:
                sys.modules.pop(self.name, None)
            else:
                sys.modules[self.name] = previous

        self.addCleanup(restore)

    def source(self, filename, text):
        path = Path(self.directory.name) / filename
        path.write_text(text, encoding="utf-8")
        return str(path)

    def test_dataclass_with_postponed_annotations(self):
        path = self.source(
            "metadata.py",
            """from __future__ import annotations
from dataclasses import dataclass

@dataclass
class Metadata:
    value: int
""",
        )
        module = load_module(self.name, path)
        self.assertIs(sys.modules[self.name], module)
        self.assertEqual(module.Metadata(3).value, 3)

    def test_failed_first_load_leaves_no_partial_module(self):
        sys.modules.pop(self.name, None)
        path = self.source(
            "broken.py", "raise RuntimeError('module initialization failed')\n"
        )
        with self.assertRaisesRegex(RuntimeError, "module initialization failed"):
            load_module(self.name, path)
        self.assertNotIn(self.name, sys.modules)

    def test_failed_replacement_restores_previous_entry(self):
        path = self.source("broken.py", "raise SystemExit(7)\n")
        for previous in (types.ModuleType(self.name), None):
            with self.subTest(previous=previous):
                sys.modules[self.name] = previous
                with self.assertRaises(SystemExit) as error:
                    load_module(self.name, path)
                self.assertEqual(error.exception.code, 7)
                self.assertIs(sys.modules[self.name], previous)

    def test_public_structure_checks_canonical_dtype_names(self):
        require_skill()
        check = self.source("fixture.py", "def make_inputs(): return ()")
        for name, ok in [
            ("float4_e1m2", True),
            ("float8_e8m0", True),
            ("f4", False),
            ("float8_unknown", False),
        ]:
            with self.subTest(name=name):
                ir = self.source(
                    "ir.py", f"def preprocess(): return ('A', (4,), (1,), {name!r})"
                )
                self.assertEqual(c_struct(ir, check)[0], ok)

    def test_same_size_rewrite_ignores_timestamp_cache(self):
        path = self.source("rewrite.py", "value = 1\n")
        timestamp = os.stat(path).st_mtime_ns
        py_compile.compile(
            path,
            doraise=True,
            invalidation_mode=py_compile.PycInvalidationMode.TIMESTAMP,
        )
        self.source("rewrite.py", "value = 2\n")
        os.utime(path, ns=(timestamp, timestamp))
        self.assertEqual(load_module(self.name, path).value, 2)

    def test_same_name_loads_current_requested_path(self):
        first = load_module(self.name, self.source("first.py", "value = 1\n"))
        second = load_module(self.name, self.source("second.py", "value = 2\n"))
        self.assertEqual(first.value, 1)
        self.assertEqual(second.value, 2)
        self.assertIs(sys.modules[self.name], second)


if __name__ == "__main__":
    unittest.main()
