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
"""gen_singleop_json.py 离线单元测试（无 CANN/NPU 依赖）。"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "gen_singleop_json.py"
SPEC = importlib.util.spec_from_file_location("gen_singleop_json", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


class ParseTensorAndAttrTest(unittest.TestCase):
    def test_parse_tensor_with_explicit_and_default_name(self) -> None:
        named = MODULE.parse_tensor("x1:16,32:float16", "x0", "ND")
        self.assertEqual(
            named,
            {"format": "ND", "type": "float16", "name": "x1", "shape": [16, 32]},
        )
        unnamed = MODULE.parse_tensor("8,8:int32", "y0", "NCHW")
        self.assertEqual(
            unnamed,
            {"format": "NCHW", "type": "int32", "name": "y0", "shape": [8, 8]},
        )

    def test_parse_tensor_rejects_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            MODULE.parse_tensor("bad_spec", "x0", "ND")
        with self.assertRaises(ValueError):
            MODULE.parse_tensor("x:16,a:float16", "x0", "ND")
        with self.assertRaises(ValueError):
            MODULE.parse_tensor("x::float16", "x0", "ND")
        with self.assertRaises(ValueError):
            MODULE.parse_tensor("x:16:unknown_dt", "x0", "ND")
        with self.assertRaises(ValueError):
            MODULE.parse_tensor("x:16:float16", "x0", "UNKNOWN_FMT")

    def test_parse_attr_scalar_and_list(self) -> None:
        self.assertEqual(
            MODULE.parse_attr("strides:list_int:1,2,3,4"),
            {"name": "strides", "type": "list_int", "value": [1, 2, 3, 4]},
        )
        self.assertEqual(
            MODULE.parse_attr("transpose_a:bool:true"),
            {"name": "transpose_a", "type": "bool", "value": True},
        )
        self.assertEqual(
            MODULE.parse_attr("alpha:float:-0.5"),
            {"name": "alpha", "type": "float", "value": -0.5},
        )
        with self.assertRaises(ValueError):
            MODULE.parse_attr("missing_value:int")


class CliTest(unittest.TestCase):
    def test_cli_generates_valid_top_level_array_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "op.json"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT),
                    "--op",
                    "Add",
                    "--name",
                    "my_add",
                    "--input",
                    "x1:16,16:float32",
                    "--input",
                    "16,16:float32",
                    "--output",
                    "y:16,16:float32",
                    "--attr",
                    "alpha:float:1.0",
                    "-o",
                    str(out_path),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            data = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertIsInstance(data, list)
            self.assertEqual(len(data), 1)
            item = data[0]
            self.assertEqual(item["op"], "Add")
            self.assertEqual(item["name"], "my_add")
            self.assertEqual(item["input_desc"][1]["name"], "x1")
            self.assertIsInstance(item["input_desc"][0]["type"], str)
            self.assertIsInstance(item["input_desc"][0]["format"], str)
            self.assertEqual(
                item["attr"], [{"name": "alpha", "type": "float", "value": 1.0}]
            )

    def test_cli_exits_2_when_missing_input_or_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "op.json"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT),
                    "--op",
                    "Add",
                    "--input",
                    "x1:4:float16",
                    "-o",
                    str(out_path),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 2)
            self.assertFalse(out_path.exists())


if __name__ == "__main__":
    unittest.main()
