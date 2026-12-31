# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------
"""Synthetic single-call hardware observations with known causality."""

import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
import dataset as ds
from diagnosis import diagnose
from exchange import join


def collective(path, gather):
    report = ds.new(
        "run",
        1,
        dict(nodes=[dict(id="chunk")]),
        unit="us",
        protocol="fixture",
        sequence=1,
        group="P3",
    )
    labels = {}

    def add(rank, start, end, lane, kind):
        row = ds.instance(report, "chunk", rank, 0, 4, 0, 0, start, end)
        row["time_semantics"] = "hardware"
        labels[row["id"]] = dict(kind=kind, source="trace#" + row["id"], lane=lane)
        return row

    send = add(0, 0, 12, "send", "transfer")
    add(0, 0, 7, "cube", "compute")
    first = add(1, 0, 10, "cube", "compute")
    wait = add(1, 10, 12, "cube", "wait")
    consume = add(1, 12, 17, "cube", "compute")
    pairs = [(send, consume)]
    if gather:
        pairs.append((send, add(2, 12, 17, "cube", "compute")))
    else:
        pairs.append((add(2, 0, 12, "send", "transfer"), consume))
    ends = []
    for src, dst in pairs:
        msg = dict(
            capture="run",
            call="1",
            source=src["rank"],
            destination=dst["rank"],
            group="P3",
            protocol="fixture",
            sequence=1,
            tile=4,
            payload="chunk",
            generation=1,
        )
        ends.extend(
            [
                dict(instance=src["id"], role="publish", message=msg),
                dict(instance=dst["id"], role="observe", message=msg),
            ]
        )
    join(report, ends[::-1])
    ds.save(report, path)
    return dict(
        identity=dict(
            case_id="toy",
            capture="run",
            call="1",
            input="chunk",
            program="build-A",
            iteration=0,
        ),
        fingerprint=diagnose(path)["fingerprint"],
        ranks=3,
        labels=labels,
        common_clock="calibrated",
        offsets_us={"0": 0, "1": 0, "2": 0},
        coverage_evidence="coverage",
        alignment_evidence="calibration",
        complete=True,
        span_us=17,
        suspected_lane="send",
        publication_evidence={
            e["id"]: "completion#" + e["id"] for e in report["dependencies"]
        },
        polls={
            e["id"]: dict(count=1, audit="probe", group="chunk")
            for e in report["dependencies"]
        },
        gaps=[
            dict(
                previous=first["id"],
                next=consume["id"],
                waits=[wait["id"]],
                group="cube",
                issue_us=12,
                audit="trace",
            )
        ],
        candidates=[
            dict(
                id="early",
                mechanism="prefetch",
                falsifier="no movement",
                bound_evidence="fixture",
                savings_us={"i0": [4, 4]},
                cost_us=[0, 0],
            )
        ],
    )


class TestDiagnosis(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "report"

    def test_all_gather_matmul(self):
        spec = collective(self.path, True)
        out = diagnose(self.path, spec, program="build-A")
        self.assertEqual(out["missing"], [])
        self.assertEqual(out["overlap"][0]["simultaneous_us"], 7)
        self.assertEqual(out["waits"]["groups"][0]["median_us"]["wait_in_gap_us"], 2)
        self.assertEqual(out["publications"]["first_check"], 2)
        self.assertEqual(out["model"]["candidates"][0]["gross_us"], [2, 2])
        self.assertEqual(out["model"]["candidates"][0]["limiting_path"], ["i2", "i4"])
        ds.read_call(self.path, 3)
        with self.assertRaisesRegex(ValueError, "ranks"):
            ds.read_call(self.path, 4)

    def test_matmul_reduce_scatter_join(self):
        spec = collective(self.path, False)
        result = diagnose(self.path, spec)
        self.assertEqual(len(result["wait_sources"]["i4"]), 2)
        self.assertEqual(result["model"]["candidates"][0]["gross_us"], [0, 0])
        spec.pop("candidates")
        file = self.path.parent / "evidence.json"
        file.write_text(json.dumps(spec))
        output = subprocess.check_output(
            [
                sys.executable,
                "-B",
                "-S",
                SCRIPTS / "diagnosis.py",
                self.path,
                "--evidence",
                file,
                "--program",
                "build-A",
            ]
        )
        self.assertEqual(json.loads(output)["model"]["span_us"], 17)

    def test_incomplete_or_stale(self):
        spec = collective(self.path, False)
        for field in (
            "common_clock",
            "alignment_evidence",
            "complete",
            "coverage_evidence",
            "span_us",
            "publication_evidence",
        ):
            partial = copy.deepcopy(spec)
            partial.pop(field)
            out = diagnose(self.path, partial)
            self.assertIsNone(out["model"]["critical_path"])
            self.assertTrue(out["overlap"])
        with self.assertRaisesRegex(ValueError, "stale"):
            diagnose(self.path, spec, program="build-B")
        with self.assertRaisesRegex(ValueError, "foreign"):
            diagnose(self.path, dict(spec, fingerprint="stale"))
        spec["polls"].pop("d1")
        self.assertIn(
            "unverified_coverage", diagnose(self.path, spec)["publications"]["missing"]
        )

    def test_marker_not_transfer(self):
        spec = collective(self.path, True)
        report = ds.load(self.path)
        report["instances"][0]["time_semantics"] = "device_marker"
        other = self.path.parent / "marked"
        ds.save(report, other)
        spec["fingerprint"] = diagnose(other)["fingerprint"]
        with self.assertRaisesRegex(ValueError, "marker"):
            diagnose(other, spec)

    def test_duplicate_and_dangling_messages(self):
        collective(self.path, True)
        report = ds.load(self.path)
        messages = report["instances"][0]["publish"]
        messages.append(dict(messages[0], destination=9))
        with self.assertRaisesRegex(ValueError, "orphan"):
            ds.validate(report)
        messages[-1] = messages[0]
        with self.assertRaisesRegex(ValueError, "conflicting"):
            ds.validate(report)

    def test_rank_ticks_and_invalid_clock(self):
        spec = collective(self.path, True)
        report = ds.load(self.path)
        report["meta"].update(
            unit="rank-local ticks", origins={"0": 100, "1": 200, "2": 300}
        )
        for item in report["instances"]:
            for key in ("start", "end"):
                item[key] = item[key] * 1000 + 100 * (item["rank"] + 1)
        other = self.path.parent / "ticks"
        ds.save(report, other)
        spec.update(
            fingerprint=diagnose(other)["fingerprint"],
            cycles_per_us=1000,
            frequency_evidence="audit",
        )
        self.assertEqual(diagnose(other, spec)["model"]["span_us"], 17)
        with self.assertRaisesRegex(ValueError, "calibration"):
            diagnose(other, dict(spec, cycles_per_us=0))

    def test_unique_same_capture_only(self):
        import attribution

        report = dict(
            meta={},
            correlations=[
                dict(
                    id="x",
                    status="unique",
                    mode="same_capture",
                    candidates=["tile"],
                    time_unit="us",
                    trace_hash="hash",
                    ts=2,
                    duration=3,
                )
            ],
        )
        rows = {"tile": dict(rank=0)}
        tag = dict(correlation="x", kind="compute", source="hardware", lane="cube")
        spec = dict(labels={"tile": tag})
        self.assertEqual(
            attribution.intervals(report, rows, spec)["tile"]["duration_us"], 3
        )
        tag["kind"] = "transfer"
        with self.assertRaisesRegex(ValueError, "transfer completion"):
            attribution.intervals(report, rows, spec)
        report["correlations"][0]["mode"] = "replay"
        with self.assertRaisesRegex(ValueError, "correlation"):
            attribution.intervals(report, rows, spec)

    def test_static_communication_extension(self):
        src = self.path.parent / "op.py"
        src.write_text(
            "import cannbotdsl as d\nfrom proto import send\n@d.kernel\ndef run(a):\n    send(a)\n"
        )
        roles = src.with_suffix(".json")
        roles.write_text(json.dumps({"proto.send": "submit"}))
        subprocess.run(
            [
                sys.executable,
                "-B",
                "-S",
                SCRIPTS / "compute_flow.py",
                "inspect",
                "--source",
                src,
                "--operations",
                roles,
                "--out",
                self.path,
            ],
            check=True,
            capture_output=True,
        )
        graph = json.loads((self.path / "graph.json").read_text())
        self.assertEqual(graph["nodes"][0]["op"], "submit")
        self.assertEqual(graph["edges"], [])
