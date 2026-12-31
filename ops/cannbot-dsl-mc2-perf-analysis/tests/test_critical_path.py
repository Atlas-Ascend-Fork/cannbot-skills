# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Small graphs with analytically known critical path changes."""

import runpy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

analyze = runpy.run_path(str(Path(__file__).parents[1] / "scripts/critical_path.py"))[
    "analyze"
]


def fixture():
    identity = {
        "case_id": "c",
        "input": "route",
        "program": "binary",
        "iteration": 0,
        "capture": "a",
        "clock": "aligned",
    }
    token = {"resource": "rank0/slot2", "event": "release", "generation": 7}
    producer = {
        "id": "send",
        "rank": 0,
        "lane": "worker",
        "start_us": 0,
        "duration_us": 12,
        "source": "producer:1",
        "valid": True,
        "kind": "transfer",
        "after": [],
        "signals": [token],
    }
    competing = dict(
        producer, id="compute", rank=1, duration_us=10, kind="compute", signals=[]
    )
    edge = {
        "id": "send",
        "kind": "publish",
        "source": "consumer:9",
        "token": dict(token),
        "wait_us": [10, 12],
    }
    join = dict(competing, id="consume", start_us=12, duration_us=5, after=[edge])
    change = {
        "id": "early",
        "mechanism": "prefetch",
        "falsifier": "late data",
        "savings_us": {"send": [4, 9]},
        "cost_us": [1, 3],
        "bound_evidence": "measured",
    }
    return {
        "identity": identity,
        "span_us": 17,
        "activities": [producer, competing, join],
        "ranks": 2,
        "alignment_evidence": "aligned",
        "complete": True,
        "coverage_evidence": "full",
        "candidates": [change],
    }


class TestPaths(unittest.TestCase):
    def test_other_rank_takes_over(self):
        result = analyze(fixture())
        self.assertEqual(result["critical_path"], ["send", "consume"])
        self.assertEqual(result["slack_us"], {"send": 0, "compute": 2, "consume": 0})
        (row,) = result["candidates"]
        self.assertEqual(row["limiting_path"], ["compute", "consume"])
        self.assertEqual(row["gross_us"], [2, 2])
        self.assertEqual(row["net_us"], [-1, 1])

    def test_tied_paths(self):
        doc = fixture()
        doc["activities"][1]["duration_us"] = 12
        result = analyze(doc)
        self.assertFalse(any(result["slack_us"].values()))
        self.assertEqual(result["candidates"][0]["gross_us"], [0, 0])

    def test_hidden_and_joint(self):
        doc = fixture()
        c = doc["candidates"][0]
        c["savings_us"] = {"compute": [4, 4]}
        self.assertEqual(analyze(doc)["candidates"][0]["gross_us"], [0, 0])
        c["savings_us"]["send"] = [4, 4]
        self.assertEqual(analyze(doc)["candidates"][0]["gross_us"], [4, 4])

    def test_missing_evidence(self):
        for key in ("complete", "alignment_evidence", "coverage_evidence"):
            self.assertIsNone(analyze(dict(fixture(), **{key: None}))["critical_path"])
        for key in ("cost_us", "bound_evidence"):
            doc = fixture()
            doc["candidates"][0].pop(key)
            self.assertIsNone(analyze(doc)["candidates"][0]["net_us"])
        doc = fixture()
        doc["activities"][0]["valid"] = False
        self.assertIsNone(analyze(doc)["candidates"][0]["net_us"])
        self.assertIsNone(analyze(dict(fixture(), ranks=3))["critical_path"])
        doc = fixture()
        doc["activities"][-1]["start_us"] = 13
        self.assertIn("unexplained_release", analyze(doc)["missing"])

    def test_mismatch(self):
        for key, value in (
            ("identity", {}),
            ("duration_us", float("nan")),
            ("kind", "wait"),
            ("start_us", 9),
            ("rank", 2),
            ("id", "send"),
        ):
            doc = fixture()
            doc["activities"][-1][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                analyze(doc)
        doc = fixture()
        doc["activities"][-1]["after"][0]["token"]["generation"] = 6
        with self.assertRaisesRegex(ValueError, "event instance"):
            analyze(doc)
        for pair in ([0, 15], [5, 2], [-1, 1], [1, float("inf")]):
            doc = fixture()
            doc["candidates"][0]["savings_us"]["send"] = pair
            with self.assertRaises(ValueError):
                analyze(doc)


class TestEvidence(unittest.TestCase):
    def test_ambiguous_generation(self):
        doc = fixture()
        doc["activities"][1]["signals"] = doc["activities"][0]["signals"]
        with self.assertRaises(ValueError):
            analyze(doc)

    def test_unknown_clocks_do_not_compare_timestamps(self):
        doc = fixture()
        doc["activities"][2]["start_us"] = 10
        doc["alignment_evidence"] = " "
        self.assertEqual(analyze(doc)["missing"], ["unverified_clock_alignment"])

    def test_decimal_boundaries(self):
        for a, b, c in ((0.1, 0.2, 0.3), (0.3, 0.6, 0.9)):
            doc = fixture()
            task = doc["activities"][1]
            doc.update(
                ranks=1,
                span_us=c + 1,
                activities=[
                    dict(task, rank=0, id=k, start_us=start, duration_us=duration)
                    for k, start, duration in (
                        ("send", 0, a),
                        ("mid", a, b),
                        ("end", c, 1),
                    )
                ],
            )
            doc["candidates"][0].update(
                savings_us={"send": [0.01, 0.02]}, cost_us=[0, 0]
            )
            result = analyze(doc)
            self.assertEqual(result["missing"], [])
            self.assertEqual(result["candidates"][0]["net_us"], [0.01, 0.02])
            doc["activities"][-1]["start_us"] = c - 0.00001
            with self.assertRaisesRegex(ValueError, "overlapping"):
                analyze(doc)
            doc["activities"][-1]["start_us"] = c + 0.00001
            self.assertIn("unexplained_release", analyze(doc)["missing"])

    def test_wait_union(self):
        measure = runpy.run_path(
            str(Path(__file__).parents[1] / "scripts/wait_evidence.py")
        )["measure"]
        identity = fixture()["identity"]
        row = {
            "identity": identity,
            "rank": 0,
            "lane": "0",
            "group": "small",
            "instance": "1",
            "clock": "a",
            "valid": True,
            "audit": "trace",
            "gap_us": [1, 10],
            "issue_us": 8,
            "waits_us": [[0, 4], [2, 6]],
        }
        doc = {
            "identity": identity,
            "observations": [row, dict(row, valid=False, instance="2")],
        }
        report = measure(doc)
        self.assertEqual(len(report["excluded"]), 1)
        self.assertEqual(
            report["groups"][0]["median_us"],
            {
                "gap_us": 9,
                "wait_us": 6,
                "wait_in_gap_us": 5,
                "other_pre_issue_us": 2,
                "post_issue_us": 2,
            },
        )
        for change in ({"clock": "b"}, {"identity": {}}, {"issue_us": 1}):
            doc["observations"][1] = dict(row, instance="2", **change)
            with self.assertRaises(ValueError):
                measure(doc)

        unknown = dict(row, instance="missing")
        del unknown["issue_us"]
        doc["observations"] = [
            row,
            unknown,
            dict(row, instance="null", issue_us=None),
            dict(row, instance="empty", waits_us=[], gap_us=[8, 8]),
            dict(row, instance="none", waits_us=None),
        ]
        group = measure(doc)["groups"][0]
        self.assertEqual(group["count"], 5)
        self.assertEqual(group["valid_count"]["other_pre_issue_us"], 2)
        self.assertEqual(group["missing_count"]["post_issue_us"], 2)
        self.assertEqual(group["samples"][1]["gap_us"], 9)
        self.assertEqual(group["samples"][1]["wait_in_gap_us"], 5)
        self.assertIsNone(group["samples"][2]["post_issue_us"])
        self.assertEqual(group["samples"][3]["wait_us"], 0)
        self.assertEqual(group["samples"][3]["gap_us"], 0)
        self.assertIsNone(group["samples"][4]["wait_us"])
        doc["observations"] = [unknown]
        self.assertIsNone(measure(doc)["groups"][0]["median_us"]["post_issue_us"])
