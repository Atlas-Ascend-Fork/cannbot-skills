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

module = runpy.run_path(str(Path(__file__).parents[1] / "scripts/overlap.py"))


class TestOverlap(unittest.TestCase):
    def test_stage_union_and_clock(self):
        data = {
            "case_id": "ep8",
            "rank": 0,
            "iteration": 1,
            "clock_id": "d0",
            "source": "test",
            "intervals": [
                {"kind": k, "start_us": t, "duration_us": d}
                for k, t, d in [
                    ("compute", 0, 4),
                    ("compute", 1, 5),
                    ("communication", 4, 4),
                ]
            ],
        }
        result = module["stages"](data)
        self.assertEqual(result["compute_us"], 6)
        self.assertEqual(result["communication_overlap_fraction"], 0.5)
        self.assertIsNone(result["observed_wait_us"])
        for key, value in (
            ("rank", 2),
            ("iteration", 3),
            ("clock_id", "d1"),
            ("duration_us", -1),
        ):
            with self.assertRaises(ValueError):
                module["stages"](
                    dict(
                        data,
                        intervals=data["intervals"]
                        + [dict(data["intervals"][0], **{key: value})],
                    )
                )

    def test_pipe_scope(self):
        events = [
            {"ph": "X", "name": k, "ts": t, "dur": 4, "pid": i}
            for i, (k, t) in enumerate([("CUBE", 0), ("CUBE", 1), ("MTE2", 3)])
        ]
        result = module["pipe"](events, "CUBE", "MTE2")
        self.assertIsNone(result["communication_overlap"])
        self.assertEqual(result["simultaneous"], 2)
        with self.assertRaises(ValueError):
            module["pipe"](events, "CUBE", "missing")

    def test_pipe_track_not_marker(self):
        events = [
            dict(ph="X", pid=1, name="instruction", tid=tid, ts=0, dur=3)
            for tid in ("CUBE", "MTE2")
        ]
        events.append(dict(events[0], name="MarkStamp1", dur=10))
        result = module["pipe"](events, "CUBE", "MTE2")
        self.assertEqual(result["active_union"]["CUBE"], 3)
