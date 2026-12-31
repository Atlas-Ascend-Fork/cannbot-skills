# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------
import copy
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import dataset as ds
from dependency import calibrate, gap, transfer


class Evidence(unittest.TestCase):
    def setUp(self):
        self.r = ds.new(
            "capture",
            1,
            dict(nodes=[dict(id="x")]),
            protocol="ub",
            sequence=2,
            group="pair",
        )
        self.x = ds.instance(self.r, "x", 0, 0, 7, 1, 1, 0, 10)
        self.y = ds.instance(self.r, "x", 1, 0, 7, 1, 1, 0, 10)
        self.m = dict(
            capture="capture",
            call="1",
            group="pair",
            sequence=2,
            source=0,
            destination=1,
            tile=7,
            generation=2,
            slot=0,
            payload="aa",
            protocol="ub",
        )

    def test_transfer(self):
        for k, v in dict(
            sequence=0,
            generation=0,
            capture="other",
            group="other",
            source=1,
            payload="",
            slot=1,
        ).items():
            with self.subTest(k=k), self.assertRaises(ValueError):
                transfer(self.r, self.x, self.y, self.m, dict(self.m, **{k: v}))
        transfer(self.r, self.x, self.y, self.m, self.m)
        ds.validate(self.r)
        with self.assertRaises(ValueError):
            transfer(self.r, self.x, self.y, self.m, self.m)
        self.r["dependencies"][0]["to"] = "bad"
        with self.assertRaises((ValueError, KeyError)):
            ds.validate(self.r)

    def test_clock(self):
        a = calibrate(
            [
                [(0, 4, 5, 5, 1), (4, 8, 9, 9, 2)],
                [(40, 44, 45, 45, 3), (44, 48, 49, 49, 4)],
            ],
            "run",
        )
        self.assertEqual(gap(a, "run", 0, 9, 12)["order"], "ambiguous")
        self.assertEqual(gap(a, "run", 0, 9, 16)["order"], "consistent")
        self.assertEqual(gap(a, "wrong", 0, 9, 16)["order"], "unknown")
        self.assertEqual(gap(a, "run", 0, 9, 100)["order"], "unknown")

    def test_bad_reference(self):
        self.x["node"] = "other"
        with self.assertRaises(ValueError):
            ds.validate(self.r)

    def test_integrity(self):
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp) / "v2"
            ds.save(self.r, p)
            self.assertEqual(ds.load(p)["instances"], self.r["instances"])
            (p / "instances.jsonl").write_text("")
            with self.assertRaises(ValueError):
                ds.load(p)


class Pairing(unittest.TestCase):
    setUp = Evidence.setUp

    def test_join(self):
        from exchange import join

        x = dict(instance=self.x["id"], role="publish", message=self.m)
        y = dict(instance=self.y["id"], role="observe", message=self.m)
        self.assertEqual(len(join(copy.deepcopy(self.r), [y])["meta"]["unmatched"]), 1)
        self.assertEqual(len(join(copy.deepcopy(self.r), [y, x])["dependencies"]), 1)
        for events in [
            [x, x],
            [x, dict(y, message=dict(self.m, payload="conflict"))],
            [dict(y, message=dict(self.m, generation=0))],
        ]:
            with self.assertRaises(ValueError):
                join(copy.deepcopy(self.r), events)

    def test_timing_scope(self):
        from exchange import join

        model = calibrate(
            [
                [(0, 4, 5, 5, 1), (4, 8, 9, 9, 2)],
                [(40, 44, 45, 45, 3), (44, 48, 49, 49, 4)],
            ],
            "capture",
        )
        for source, destination, kind, end, order in [
            (0, 1, "publication", 16, "consistent"),
            (1, 0, "publication", 16, "consistent"),
            (0, 1, "publication", 13, "ambiguous"),
            (0, 2, "publication", 16, "unknown"),
            (2, 0, "publication", 16, "unknown"),
            (0, 1, "device_marker", 16, "unknown"),
            (0, 1, "publication", 100, "unknown"),
        ]:
            r = copy.deepcopy(self.r)
            x, y = r["instances"]
            x.update(rank=source, start=9, end=9, time_semantics=kind)
            y.update(rank=destination, start=end, end=end, time_semantics="observation")
            msg = dict(self.m, source=source, destination=destination)
            events = [
                dict(instance=row["id"], role=role, message=msg)
                for row, role in [(x, "publish"), (y, "observe")]
            ]
            with self.assertRaises(ValueError):
                join(copy.deepcopy(r), events, dict(model, run="other"))
            edge = join(r, events, model)["dependencies"][0]
            self.assertEqual(edge["timing"]["order"], order)
            if order == "unknown":
                self.assertEqual(edge["timing"], {"order": "unknown"})
                edge["timing"] = gap(model, "capture", 0, 9, 16)
                with self.assertRaises(ValueError):
                    ds.validate(r)

    def test_derived_package(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            evidence = base / "evidence"
            evidence.mkdir()
            raw, plan = evidence / "call.raw", evidence / "plan.json"
            raw.write_text("raw")
            plan.write_text("{}")
            self.r["meta"].update(
                raw_hash=ds.file_hash(raw), plan_hash=ds.file_hash(plan)
            )
            source = base / "call"
            ds.save(self.r, source)
            joined = base / "joined"
            ds.save(ds.load(source), joined, source=source)
            moved = base / "other" / "moved"
            moved.parent.mkdir()
            joined.rename(moved)
            ds.load(moved)
            ds.save(ds.load(moved), joined, source=moved / "compute-flow.json")
            (moved / "evidence" / "plan.json").write_text("tampered")
            with self.assertRaises(ValueError):
                ds.load(moved)
            (joined / "evidence" / "capture.raw").unlink()
            with self.assertRaises(FileNotFoundError):
                ds.load(joined)
