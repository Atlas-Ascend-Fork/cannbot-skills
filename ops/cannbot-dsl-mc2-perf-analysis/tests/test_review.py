# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------
"""Independent checks for ambiguous inputs and evidence consistency."""

import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "assets/claim"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from compute_flow import prepare, collect
from instrument import transform
from verify_session import verify
from decode import decode
from claims import analyze
from test_generic import SOURCE

ROOT = Path(__file__).resolve().parents[1]


class Review(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.src = self.root / "work.py"
        self.src.write_text(SOURCE)
        self.plan = self.root / "plan"
        self.out = self.root / "out"

    def test_shared_slot(self):
        for code in [
            "for j in range(2): self.inner(a,b,c)",
            "self.inner(a,b,c); self.inner(a,b,c)",
        ]:
            self.src.write_text(SOURCE.replace("self.inner(a,b,c)", code))
            with self.assertRaises(ValueError):
                transform(self.src, "k")

    def test_duplicate_kernel(self):
        self.src.write_text(
            SOURCE.replace(
                "self.dispatch[2](a,b,c)", "for j in range(2): self.dispatch[2](a,b,c)"
            )
        )
        with self.assertRaises(ValueError):
            transform(self.src)

    def test_shadowed_axis(self):
        self.src.write_text(
            SOURCE.replace(
                "for u in range(3):",
                "for u in range(3):\n            for u in range(1):",
            ).replace("            reduce_op", "                reduce_op")
        )
        with self.assertRaises(ValueError):
            transform(self.src, "k")

    def test_stale_capacity(self):
        plan = prepare(self.src, self.plan, "k", 2, 3)
        plan["capacity"] += 1
        (self.plan / "plan.json").write_text(json.dumps(plan))
        with self.assertRaisesRegex(ValueError, "plan changed"):
            collect(self.plan, self.out, [sys.executable, "-c", "pass"])
        self.assertFalse(self.out.exists())

    def test_failed_receipt(self):
        prepare(self.src, self.plan, "tile", 1, 1)
        row = dict(
            rank=0,
            launch="mock",
            device="synthetic",
            tiles=1,
            rows=[[0, 1, 2, 3, 4, 0, -1, -1]],
        )
        command = (
            "from pathlib import Path; Path('mock.raw').write_text("
            + repr(json.dumps(row))
            + ")"
        )
        collect(self.plan, self.out, [sys.executable, "-c", command])
        self.assertEqual(verify(self.out), 1)
        f = self.out / "provenance/receipt.json"
        receipt = json.loads(f.read_text())
        receipt["returncode"] = 1
        f.write_text(json.dumps(receipt))
        with self.assertRaisesRegex(ValueError, "receipt"):
            verify(self.out)

    def test_missing_mix_partition(self):
        plan = transform(self.src, "tile", 1, 1)[1]
        plan["shape"] = [3, 8]
        plan["sites"].append(dict(plan["sites"][0], side="vec"))
        rows = [[0, 1, 2, 3, 4, 0, -1, -1], [0, 1, 2, 4, 5, 0, -1, -1], [-1] * 8]
        with self.assertRaisesRegex(ValueError, "vector coverage"):
            decode(plan, rows, "mock", tiles=1)

    def test_queue_constraints(self):
        for tile, length in [(16, 1), (0, 0), (0, 257), (-1, 2), (0, True)]:
            rows = [[tile, 0, 0, 1, 2, i, length] for i in range(32)]
            with self.assertRaises(ValueError):
                analyze(
                    rows,
                    [[tile, length]] * 32,
                    "mock",
                    ROOT / "assets/claim/claim_kernel.py",
                )

    def test_mixed_sampling_identity(self):
        from dataset import validate

        plan = transform(self.src, "tile", 1, 1)[1]
        report = decode(plan, [[0, 1, 2, 3, 4, 0, -1, -1]], "synthetic", tiles=1)
        report["meta"].update(mode="replay", image="example")
        event = dict(
            id="s",
            status="unique",
            mode="replay",
            image="example",
            basis="mock",
            begin=["i0"],
            end=["i0"],
            candidates=["i0"],
            duration=1,
        )
        report["correlations"] = [event]
        validate(report)
        for field, value in [
            ("mode", "same_capture"),
            ("end", ["i1"]),
            ("image", "other"),
        ]:
            report["correlations"] = [dict(event, **{field: value})]
            with self.assertRaises(ValueError):
                validate(report)
