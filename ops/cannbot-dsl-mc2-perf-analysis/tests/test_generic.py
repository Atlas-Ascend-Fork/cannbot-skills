# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from compute_flow import prepare
from correlation import correlate
from decode import decode
from instrument import transform
from scoped import generate
from graph import inspect_source


SOURCE = """
import cannbotdsl as lang
from cannbotdsl.ops.matmul import matmul as reduce_op
class Work:
    @lang.jit
    def inner(self, a, b, c):
        for u in range(3):
            reduce_op(c, a, b, init=u==0)
    @lang.kernel
    def dispatch(self, a, b, c):
        for i in range(lang.get_block_idx(), self.tiles, lang.get_block_num()):
            self.inner(a,b,c)
    @lang.host
    def launch(self, a, b, c):
        self.dispatch[2](a,b,c)
def entry(a,b,c):
    w=Work()
    w.launch(a,b,c)
"""


class Analyze(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "operator.py"
        self.path.write_text(SOURCE)

    def test_prepare(self):
        out = self.path.parent / "plan"
        plan = prepare(self.path, out, "k", 2, 3)
        self.assertEqual(self.path.read_text(), SOURCE)
        text = (out / "operator.py").read_text()
        self.assertIn("cf_trace_runtime.invoke", text)
        self.assertEqual(plan["sites"][0]["coords"], ["u"])
        self.assertEqual(plan["shape"], [2, 20])
        with self.assertRaises(ValueError):
            transform(out / "operator.py")

    def test_select(self):
        self.path.write_text(
            SOURCE.replace(
                "reduce_op(c, a, b, init=u==0)",
                "reduce_op(c,a,b)\n            reduce_op(c,a,b)",
            )
        )
        with self.assertRaises(ValueError):
            transform(self.path, "k")
        mm = [v for v in inspect_source(self.path)["nodes"] if v["op"] == "matmul"]
        for v in mm:
            plan = transform(self.path, "k", selected=v["id"])[1]
            self.assertEqual(plan["sites"][0]["node"], v["id"])
        with self.assertRaises(ValueError):
            transform(self.path, "k", selected="stale")

    def test_shadowed_function(self):
        self.path.write_text(SOURCE + "\ndef reduce_op(*args):pass\n")
        self.assertFalse(
            any(v["op"] == "matmul" for v in inspect_source(self.path)["nodes"])
        )
        with self.assertRaises(ValueError):
            transform(self.path, "k")

    def test_duplicate_launch(self):
        self.path.write_text(SOURCE + "    w.launch(a,b,c)\n")
        with self.assertRaises(ValueError):
            prepare(self.path, self.path.parent / "p", "tile", 1, 1)

    def test_incomplete(self):
        _, plan = transform(self.path, "k", 1, 3)
        z = [0, 0, 0, 3, 43, 0, -1, -1, 4, 5, 0, -1, 6, 7, 1, -1, 10, 15, 2, -1]
        result = decode(plan, [z], "a", tiles=1)
        self.assertEqual(len(result["dependencies"]), 2)
        for index, value in [(0, 1), (7, 1), (10, -1), (13, 60), (3, 5)]:
            a = z.copy()
            a[index] = value
            with self.assertRaises(ValueError):
                decode(plan, [a], "a", tiles=1)
        with self.assertRaises(ValueError):
            decode(plan, [[-1] * 20], "a", tiles=1)
        with self.assertRaises(ValueError):
            decode(plan, [z[:12] + [-1] * 4 + z[16:]], "a", tiles=1)

    def test_budget(self):
        with self.assertRaises(ValueError):
            transform(self.path, "k", 1048576, 1024)

    def test_no_false_identity(self):
        with self.assertRaises(ValueError):
            generate("import cannbotdsl as d\ncf_trace=0", {})

    def test_ambiguity(self):
        ev = [dict(name="MMAD", pid="p", ts=1, dur=2, offset=7)]

        def run(table, expected="a"):
            return correlate(ev, table, "a", expected, 1, "replay")[0]

        self.assertEqual(run({0: [(7, "x")]})["status"], "unique")
        self.assertEqual(run({0: [(7, "x")], 1: [(7, "y")]})["status"], "ambiguous")
        self.assertIsNone(run({0: [(7, "x"), (7, "y")]})["duration"])
        with self.assertRaises(ValueError):
            run({0: [(7, "x")]}, "other")
        with self.assertRaises(ValueError):
            run({0: [(8, "x")]})
