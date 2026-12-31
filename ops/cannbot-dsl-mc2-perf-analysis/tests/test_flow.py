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
from flow import audit, render, resolve, validate
from extensions.megamoe import decode


def sample():
    path = Path(__file__).resolve().parents[1] / "assets/events.json"
    return json.loads(path.read_text(encoding="utf-8"))


class TestFlow(unittest.TestCase):
    def test_role_groups(self):
        d = sample()
        t = d["tasks"][1]
        t["role_group"] = "计算"
        d["tasks"].append(dict(t, id="c", lane="AIV1", role_group="通信"))
        validate(d)
        d = sample()
        t = d["tasks"][1]
        t["role_group"] = "计算"
        d["tasks"].append(dict(t, id="c", role_group="其他"))
        with self.assertRaisesRegex(ValueError, "Conflicting role_group"):
            validate(d)

    def test_resolve(self):
        d = validate(sample())
        s = {
            k: d[k]
            for k in ["version", "capture", "call", "identity", "time_unit", "clock"]
        }
        s.update(interval=[10, 11], rank=0, core=None, tasks=["b"], edges=["e0"])
        self.assertEqual(len(resolve(d, s)["tasks"]), 2)
        s.update(interval=[8.1, 8.9], tasks=[], edges=[])
        self.assertEqual(resolve(d, s)["tasks"], [])
        with self.assertRaises(ValueError):
            resolve(d, dict(s, call="another"))
        d["tasks"][0]["start"] = 1
        with self.assertRaises(ValueError):
            resolve(d, s)

    def test_reject(self):
        for change in [
            dict(rank=1),
            dict(clock="host"),
            dict(start=30),
            dict(id="a"),
            dict(evidence="unknown"),
        ]:
            d = sample()
            d["tasks"][1].update(change)
            with self.assertRaises(ValueError):
                validate(d)
        with self.assertRaises(ValueError):
            audit({"bad": [1]}, "x")

    def test_offline(self):
        with TemporaryDirectory() as tmp:
            d = sample()
            d["operator"] = "</script><script>alert(1)</script>"
            render(d, tmp)
            html = (Path(tmp) / "compute-flow.html").read_text(encoding="utf-8")
            self.assertNotIn(d["operator"], html)
            self.assertEqual(
                json.loads(html.split('id="data">')[1].split("</script>")[0]), d
            )

    def test_roles(self):
        for op in ("ep8", "v4"):
            ticks = [[0] * 4096 for i in range(3)]
            ticks[2][:6] = [1, 10, 50, 0, 0, 0]
            ticks[0][:6] = [2, 31, 91, 0, 0, 0]
            stages = [
                "Dispatch",
                "路由专家 GMM1",
                "Combine",
                "URMA 排空",
                "Combine 检查",
            ]
            if op == "v4":
                ticks[2][6:24] = [
                    3,
                    61,
                    71,
                    -1,
                    -1,
                    0,
                    4,
                    81,
                    101,
                    -1,
                    -1,
                    0,
                    5,
                    102,
                    110,
                    -1,
                    -1,
                    0,
                ]
            raw = dict(
                manifest=dict(
                    operator=op,
                    sites=[dict(source="waves.py", stage=x) for x in stages],
                ),
                rank=1,
                ticks=ticks,
                cycles_per_us=10,
                transport="UB" if op == "ep8" else "URMA",
                capture="sample",
                clock="device",
                call=1,
            )
            d = validate(decode(raw))
            self.assertTrue(any(e["kind"] == "data" for e in d["edges"]))
            self.assertTrue(any(t["evidence"] == "unknown" for t in d["tasks"]))
            if op == "v4":
                (comm,) = [t for t in d["tasks"] if t["lane"] == "AIV-URMA"]
                self.assertEqual(comm["evidence"], "inferred")
                self.assertEqual(comm["end"], 9.1)
            ticks[0][3066] = 1
            with self.assertRaises(ValueError):
                decode(raw)


class TestCapture(unittest.TestCase):
    @staticmethod
    def rank(rank):
        rows = [[0] * 4096 for _ in range(3)]
        rows[0][:6] = [1, 100 + rank, 110 + rank, 0, 0, 0]
        return dict(
            rank=rank,
            manifest=dict(
                operator="ep8", sites=[dict(stage="路由专家 GMM1", source="x")]
            ),
            clock="cycles",
            cycles_per_us=10,
            capture="eager",
            call="0",
            transport="UB",
            ticks=rows,
        )

    def test_merge(self):
        from flow import read_capture

        with TemporaryDirectory() as root:
            p = Path(root)
            for i in range(2):
                (p / f"rank{i}.json").write_text(json.dumps(self.rank(i)))
            d = validate(read_capture(p))
            self.assertEqual(d["origins"], {"0": 100, "1": 101})
            self.assertEqual([t["end"] for t in d["tasks"]], [1, 1])
            with self.assertRaises(ValueError):
                read_capture(p, 2)
            (p / "rank1.json").write_text(json.dumps(dict(self.rank(1), call="x")))
            with self.assertRaises(ValueError):
                read_capture(p)

    def test_gap(self):
        d = sample()
        d["tasks"][0]["lane"] = "AIC"
        d = validate(d)
        s = {
            k: d[k]
            for k in ["version", "capture", "call", "identity", "time_unit", "clock"]
        }
        s.update(rank=0, core=0, interval=[8.2, 8.9], lane="AIC", tasks=[], edges=[])
        self.assertEqual([t["id"] for t in resolve(d, s)["neighbors"]], ["a", "b"])
        with self.assertRaises(ValueError):
            resolve(d, dict(s, resources=["AIC"]))


class TestBusinessRanges(unittest.TestCase):
    def units(self, name, starts, counts):
        from extensions.megamoe import describe_ranges

        tasks = [
            dict(
                unit=f"E{e} +{row}",
                rank=0,
                core=0,
                name=name,
                lane="AIC",
                start=i,
                reason="测试",
            )
            for i, (e, row) in enumerate(starts)
        ]
        describe_ranges(tasks, counts)
        return [t["unit"] for t in tasks]

    def test_slice_and_wave(self):
        self.assertEqual(
            self.units("路由专家 GMM1", [(0, 0), (0, 256)], [384]),
            ["专家0 [0,256)", "专家0 [256,384)"],
        )
        for name in ("Dispatch", "路由专家 GMM2", "Combine"):
            self.assertEqual(self.units(name, [(0, 0)], [144] * 3), ["专家0–2"])
        self.assertEqual(
            self.units("Dispatch", [(0, 0), (1, 64)], [144, 128]),
            ["专家0 [0,144)、专家1 [0,64)", "专家1 [64,128)"],
        )

    def test_incomplete_and_empty(self):
        self.assertEqual(
            self.units("路由专家 GMM1", [(0, 0)], [144, 144]), ["从专家0 第0行起"]
        )
        self.assertEqual(
            self.units("Dispatch", [(1, 256)], None), ["从专家1 第256行起"]
        )
        self.assertEqual(
            self.units("Combine", [(0, 0)], [10, 0, 10]), ["专家0 [0,10)、专家2 [0,10)"]
        )

    def test_count_provenance(self):
        from extensions.megamoe import confirmed_counts

        with TemporaryDirectory() as tmp:
            src = Path(tmp) / "rank0.json"
            raw = dict(rank=0, call="3", manifest={"operator": "ep8"})
            side = src.parent / "dense" / src.name
            side.parent.mkdir()
            self.assertIsNone(confirmed_counts(src, raw))
            row = dict(
                rank=0,
                diagnostic_only=True,
                execution_completed=True,
                phase="complete",
                final_expert_counts_exact=True,
                input_generation={"local_expert_counts": [144] * 3},
            )
            side.write_text(json.dumps(row))
            self.assertEqual(confirmed_counts(src, raw), [144] * 3)
            for changes in (
                dict(rank=1),
                dict(final_expert_counts_exact=False),
                dict(input_generation={"local_expert_counts": [-1]}),
            ):
                side.write_text(json.dumps(dict(row, **changes)))
                self.assertIsNone(confirmed_counts(src, raw))


class MeasurementTest(unittest.TestCase):
    def test_partial_and_duplicate_anchors(self):
        from measurement import inspect_capture

        d = validate(sample())
        ref = dict(identity=d["identity"], anchor="路由专家 GMM1")

        def rank():
            return inspect_capture(d, ref)["ranks"]["0"]

        self.assertEqual(rank()["anchor_us"], 21)
        d["expected"] = 2
        self.assertIsNone(rank()["anchor_us"])
        d["expected"] = 1
        d["tasks"].append(d["tasks"][1])
        self.assertIsNone(rank()["anchor_us"])

    def test_independent_benchmark(self):
        from measurement import inspect_capture

        d = validate(sample())
        b = dict(
            us=90,
            case="ep8",
            revision="a",
            binary="b",
            protocol="AB",
            instrumented=False,
            evidence="receipt",
        )
        ref = dict(identity=d["identity"], benchmark=b)
        self.assertEqual(inspect_capture(d, ref)["benchmark"]["us"], 90)
        for bad in (
            dict(identity="x"),
            dict(benchmark=dict(b, instrumented=True)),
            dict(expected_ranks=0),
            dict(benchmark=dict(b, us=float("nan"))),
        ):
            with self.assertRaises(ValueError):
                inspect_capture(d, dict(ref, **bad))


class ReportIntegrity(unittest.TestCase):
    def test_signed_invalid(self):
        from flow import digest

        for change in ("bounds", "duplicate", "missing"):
            d = validate(sample())
            d.pop("identity")
            if change == "bounds":
                d["tasks"][0]["end"] = -1
            elif change == "duplicate":
                d["tasks"][1]["id"] = "a"
            else:
                d["edges"][0]["from"] = "absent"
            d["identity"] = digest(d)
            with self.assertRaises(ValueError):
                validate(d)
            with self.assertRaises(ValueError):
                resolve(d, {})

    def test_link_idempotence(self):
        d = sample()
        d["edges"] = []
        for task, role in zip(d["tasks"], ["produce", "consume"]):
            task.update(link="x", io=role)
        identity = validate(d)["identity"]
        self.assertEqual(validate(d)["identity"], identity)
        self.assertEqual(len(d["edges"]), 1)
