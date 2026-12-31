# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------
import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "assets"))
from extensions.megamoe import match_routes
from semantic import analyze, read, call_index, stage_index
from dataset import file_hash, load, save
from semantic_example import build


class Analysis(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "fixture"
        build(self.root)

    def run_check(self):
        return analyze(
            self.root, self.root, self.root / "stages.json", self.root / "instances"
        )

    def change(self, name, edit):
        path = self.root / name
        data = read(path)
        edit(data)
        path.write_text(json.dumps(data))

    def test_static(self):
        data = analyze(self.root, self.root)
        self.assertEqual(data["unbound"], ["ffn"])
        self.assertNotIn("candidates", data)
        self.assertEqual(len(data["bindings"]), 2)

    def test_runtime(self):
        report = self.run_check()
        self.assertEqual(report["candidates"], {"i0": ["up"]})
        self.assertEqual(report["placements"]["up"]['[0,0,"AIC",7]'], ["i0"])

    def test_ambiguous(self):
        self.change("bindings.json", lambda d: d["sites"][1].update(stage="GMM1"))
        self.assertEqual(self.run_check()["candidates"]["i0"], ["down", "up"])

    def test_source(self):
        (self.root / "layer.py").write_text("raise AssertionError")
        with self.assertRaisesRegex(ValueError, "source changed"):
            self.run_check()

    def test_domain(self):
        (self.root / "domain.md").write_text("changed")
        with self.assertRaisesRegex(ValueError, "domain changed"):
            self.run_check()

    def test_cycle(self):
        self.change("semantic_graph.json", lambda d: d["nodes"][0].update(parent="up"))
        with self.assertRaisesRegex(ValueError, "cycle"):
            self.run_check()

    def test_wrong_path(self):
        self.change("bindings.json", lambda d: d["sites"][0]["path"].reverse())
        with self.assertRaisesRegex(ValueError, "unresolved"):
            self.run_check()

    def test_wrong_call(self):
        self.change("stages.json", lambda d: d.update(call="different"))
        with self.assertRaises(ValueError):
            self.run_check()

    def test_nested(self):
        file = self.root / "layer.py"
        file.write_text("def f():\n    def inner():\n        unused()\n")
        self.assertEqual(call_index(file, "layer")["layer.f"], {})

    def test_synthetic(self):
        report = load(self.root / "instances")
        report["meta"]["synthetic"] = False
        save(report, self.root / "real")
        with self.assertRaisesRegex(ValueError, "synthetic mismatch"):
            analyze(self.root, self.root, self.root / "stages.json", self.root / "real")

    def test_stage_binding(self):
        spec = dict(
            files={"a.py": "h"},
            stages=[dict(semantic="up", stage="GMM", source="a.py:1")],
        )
        data = dict(
            manifest=dict(sources={"a.py": "h"}),
            tasks=[dict(id="a", source="a.py:1", name="GMM")],
        )
        self.assertEqual(stage_index(spec, {"up"}, data), {"a": ["up"]})
        spec["files"]["a.py"] = "bad"
        with self.assertRaisesRegex(ValueError, "unverified"):
            stage_index(spec, {"up"}, data)

    def test_helper(self):
        source = self.root / "math_ops.py"
        source.write_text(source.read_text().replace("@d.jit", ""))
        self.change(
            "bindings.json",
            lambda d: d["files"].update({source.name: file_hash(source)}),
        )
        with self.assertRaisesRegex(ValueError, "expected one"):
            analyze(self.root, self.root)
        self.change(
            "bindings.json", lambda d: d.update(helpers={"math_ops.py": ["product"]})
        )
        self.assertEqual(len(analyze(self.root, self.root)["bindings"]), 2)

    def test_region(self):
        marker = dict(
            semantic="up",
            file="layer.py",
            path=["layer.first", "math_ops.product"],
            line=3,
            role="tile",
            region="region",
        )
        self.change("bindings.json", lambda d: d["sites"].append(marker))
        self.assertEqual(
            analyze(self.root, self.root)["bindings"][-1]["operation"]["id"], "region"
        )
        self.change("bindings.json", lambda d: d["sites"][-1].update(line=2))
        with self.assertRaisesRegex(ValueError, "ambiguous region"):
            self.run_check()

    def test_unmatched(self):
        self.change("bindings.json", lambda d: d["sites"][0].update(stage="unknown"))
        result = self.run_check()
        self.assertTrue(result["synthetic"])
        self.assertEqual(result["unmatched"], 1)
        self.assertEqual(result["placements"], {})


class Routes(unittest.TestCase):
    def setUp(self):
        self.scope = dict(
            capture="run", call="iteration", group="ep", protocol="pull", sequence=1
        )
        self.routes = []
        self.sent = []
        self.received = []
        for slot, dest in enumerate((1, 2, 1)):
            route = dict(
                self.scope, source=0, token=6, slot=slot, destination=dest, expert=slot
            )
            self.routes.append(route)
            self.sent.append(dict(route, rank=0, payload="x"))
            self.received.append(dict(route, rank=dest, row=0, payload="x"))

    def match(self):
        return match_routes(self.scope, self.routes, self.sent, self.received)

    def test_fanout(self):
        self.received.reverse()
        self.assertEqual(len(self.match()), 3)

    def test_reject(self):
        for change in (
            dict(sequence=0),
            dict(call="other"),
            dict(rank=3),
            dict(payload="wrong"),
            dict(expert=9),
            dict(row=-1),
        ):
            original = self.received[0]
            self.received[0] = dict(original, **change)
            with self.assertRaises(ValueError):
                self.match()
            self.received[0] = original
        self.sent.pop()
        with self.assertRaisesRegex(ValueError, "coverage"):
            self.match()

    def test_conflict(self):
        for records in (self.routes, self.sent, self.received):
            records[2]["expert"] = 0
        with self.assertRaisesRegex(ValueError, "row collision"):
            self.match()

    def test_retry(self):
        for table in (self.routes, self.sent, self.received):
            for index, row in enumerate(table):
                row.update(ticket=index, slot=0)
        self.assertEqual(len(self.match()), 3)
        self.received[0]["ticket"] = 9
        with self.assertRaises(ValueError):
            self.match()
        with self.assertRaises(ValueError):
            match_routes(
                self.scope,
                [dict(self.scope, source=0, token=1, slot=0)],
                [],
                [],
                require_ticket=True,
            )

    def test_types(self):
        for edit in (dict(rank=False), dict(payload=[]), dict(sequence=True)):
            old = self.sent[0]
            self.sent[0] = dict(old, **edit)
            with self.assertRaises(ValueError):
                self.match()
            self.sent[0] = old
