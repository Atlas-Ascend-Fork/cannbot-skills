# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
import runpy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

assess = runpy.run_path(str(Path(__file__).parents[1] / "scripts/probe_evidence.py"))[
    "assess"
]


def sample():
    identity = {
        "case_id": "sample",
        "capture": "trace",
        "input": "fixed",
        "program": "elf",
        "iteration": 4,
    }
    observation = {"identity": identity, "valid": True}
    lanes = [
        dict(observation, rank="r", lane=str(i), clock="local", finish=v)
        for i, v in enumerate((3, 5, 5))
    ]
    published = [
        dict(
            observation,
            resource="s",
            generation=str(i),
            rank="r",
            lane="0",
            destination="t",
        )
        for i in range(3)
    ]
    consumed = [
        dict(observation, rank="t", resource="s", generation=str(i), polls=v, group="g")
        for i, v in enumerate((1, 1, 2))
    ]
    return {
        "identity": identity,
        "lanes": lanes,
        "producers": published,
        "consumers": consumed,
        "complete": True,
        "coverage_evidence": "audit",
        "suspected_lane": "0",
    }


class TestProbes(unittest.TestCase):
    def test_group_and_lane(self):
        result = assess(sample())
        self.assertEqual(result["first_check"], 2)
        self.assertEqual(result["all_first_check"], 0)
        self.assertEqual(result["last_by_rank"]["r"], ["1", "2"])
        self.assertEqual(result["counterexamples"]["suspected_always_last"], 1)

    def test_incomplete(self):
        doc = sample()
        doc["consumers"].pop()
        self.assertNotIn("counterexamples", assess(doc))
        doc = sample()
        doc["lanes"][1]["valid"] = False
        self.assertNotIn("last_by_rank", assess(doc))

    def test_mismatch(self):
        for table, key, value in [
            ("lanes", "clock", "other"),
            ("consumers", "generation", "2"),
            ("producers", "destination", "x"),
            ("consumers", "identity", {}),
        ]:
            doc = sample()
            doc[table][0][key] = value
            with self.assertRaises(ValueError):
                assess(doc)
