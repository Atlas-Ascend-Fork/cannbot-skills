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
import dataset
import fusion


def example():
    stage = json.loads(
        (Path(__file__).resolve().parents[1] / "assets/events.json").read_text(
            encoding="utf-8"
        )
    )
    stage.update(origins={"0": 100}, cycles_per_us=10)
    stage["tasks"][1]["physical_core"] = 7
    fusion.flow.validate(stage)
    report = dataset.new(
        "example",
        0,
        dict(nodes=[dict(id="op", op="</script>")]),
        unit="rank-local ticks",
        origins={"0": 100},
        image="device",
        binary="demo",
        stage_identity=stage["identity"],
    )
    root = dataset.instance(
        report, "op", 0, 0, "T", 0, 7, 190, 300, stage="b", engine="AIC"
    )
    dataset.instance(
        report,
        "op",
        0,
        0,
        "T",
        0,
        7,
        200,
        210,
        stage="b",
        engine="AIC",
        parent=root["id"],
        k=0,
    )
    return stage, report


class TestFusion(unittest.TestCase):
    def test_offline(self):
        stage, report = example()
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            dataset.save(report, path / "instances")
            (path / "stage.json").write_text(json.dumps(stage))
            target = path / "out.html"
            fusion.fuse(path / "stage.json", path / "instances", None, target)
            self.assertIn(r"\u003c/script>", target.read_text(encoding="utf-8"))
            self.assertRaises(
                FileExistsError,
                fusion.fuse,
                path / "stage.json",
                path / "instances",
                None,
                target,
            )
            result = fusion.selected(
                stage,
                ["a", "b"],
                path / "instances",
                identity=dataset.digest([dataset.load(path / "instances"), None]),
            )
            self.assertEqual(result["unmapped"], ["a"])
            self.assertEqual(len(result["instances"]), 2)

    def test_reject_foreign(self):
        for key, value in [
            ("stage", "a"),
            ("core", 1),
            ("block", 2),
            ("start", 189),
            ("engine", "AIV0"),
        ]:
            stage, report = example()
            report["instances"][0][key] = value
            self.assertRaises(ValueError, fusion.bind, stage, report)
        stage, report = example()
        report["meta"]["stage_identity"] = "foreign"
        self.assertRaises(ValueError, fusion.bind, stage, report)

    def test_separate_samples(self):
        stage, report = example()
        rows = fusion.bind(stage, report)
        sample = dict(
            kind="Pipe",
            channel="core0",
            capture="other",
            call="0",
            image="device",
            binary="demo",
            rank=0,
            source="trace",
            events=[["MTE", 1, 2, "move", None]],
        )
        hardware = dict(samples=[sample])
        self.assertEqual(fusion.tracks(report["meta"], hardware, rows), [sample])
        for key, value in [
            ("image", "foreign"),
            ("call", "209"),
            ("rank", 1),
            ("events", [["MTE", 1, -1, "move", None]]),
        ]:
            self.assertRaises(
                ValueError,
                fusion.tracks,
                report["meta"],
                dict(samples=[dict(sample, **{key: value})]),
                rows,
            )

    def test_pickup_scope(self):
        stage, report = example()
        root, child = report["instances"]
        root["ticket"] = 0
        child["ticket"] = 16
        for validate in (dataset.validate, lambda r: fusion.bind(stage, r)):
            with self.assertRaises(ValueError):
                validate(report)
        child["ticket"] = 0
        dataset.validate(report)
        self.assertNotEqual(
            dataset.tile_group(root), dataset.tile_group(dict(root, ticket=16))
        )

    def test_selection_binding(self):
        stage, report = example()
        with TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "a", Path(tmp) / "b"
            dataset.save(report, a)
            report["instances"][1]["k"] = 77
            dataset.save(report, b)
            token = dataset.digest([dataset.load(a), None])
            for directory, key in (
                (a, None),
                (b, token),
                (a, dataset.digest([dataset.load(a), {"samples": []}])),
            ):
                with self.assertRaises(ValueError):
                    fusion.selected(stage, ["b"], directory, identity=key)

    def test_public_pair(self):
        import subprocess
        import os
        from correlation import correlate
        from exchange import join

        with TemporaryDirectory() as tmp:
            root = Path(__file__).resolve().parents[1]
            out = Path(tmp) / "pair"
            subprocess.run(
                [sys.executable, "-B", "-S", "assets/pair.py", str(out)],
                cwd=root,
                env=dict(os.environ, PYTHONPATH="scripts"),
                check=True,
            )
            r = dataset.load(out / "instances")
            a, b = r["correlations"]
            self.assertEqual((a["status"], a["candidates"]), ("unique", ["i1"]))
            self.assertEqual(
                (b["status"], b["duration"], len(b["candidates"])),
                ("ambiguous", None, 3),
            )
            self.assertEqual(r["dependencies"][-1]["timing"], {"order": "unknown"})
            endpoint = json.loads(
                (out / "endpoints.jsonl").read_text(encoding="utf-8").splitlines()[0]
            )
            single = join(dataset.load(out / "local"), [endpoint])
            self.assertEqual(len(single["meta"]["unmatched"]), 1)
            self.assertEqual(len(single["dependencies"]), 2)
            events = [dict(pid=0, ts=t, dur=1, offset=12, name="MMAD") for t in (9, 15)]
            degraded = correlate(
                events,
                {0: [(12, k) for k in ("i1", "i2", "i4", "i5")]},
                "mock",
                "mock",
                10,
                "same_capture",
            )
            self.assertTrue(all(e["status"] == "ambiguous" for e in degraded))

    def test_selection_cli_roundtrip(self):
        import subprocess

        root = Path(__file__).resolve().parents[1]
        stage, report = example()
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            stage_file = base / "stage.json"
            stage_file.write_text(json.dumps(stage))
            instances = base / "original"
            dataset.save(report, instances)
            page = base / "review.html"
            fusion.fuse(stage_file, instances, None, page)
            detail = json.loads(
                page.read_text(encoding="utf-8")
                .split('id="detailData">')[1]
                .split("</script>")[0]
            )
            selection = {
                k: stage[k]
                for k in (
                    "capture",
                    "call",
                    "version",
                    "identity",
                    "clock",
                    "time_unit",
                )
            }
            selection.update(
                rank=0,
                core=None,
                interval=[10, 11],
                tasks=["b"],
                edges=["e0"],
                fusion=detail["identity"],
            )
            context = base / "selection.json"
            context.write_text(json.dumps(selection))
            command = [
                sys.executable,
                "-B",
                "-S",
                str(root / "scripts/flow.py"),
                str(stage_file),
                "--context",
                str(context),
            ]
            result = json.loads(
                subprocess.check_output(command + ["--instances", str(instances)])
            )
            self.assertEqual(result["instances"][1]["k"], 0)
            report["instances"][1]["k"] = 77
            changed = base / "changed"
            dataset.save(report, changed)
            for extra in ([], ["--instances", str(changed)]):
                failed = subprocess.run(command + extra, capture_output=True)
                self.assertNotEqual(failed.returncode, 0)
                self.assertIn(b"fusion", failed.stderr)
