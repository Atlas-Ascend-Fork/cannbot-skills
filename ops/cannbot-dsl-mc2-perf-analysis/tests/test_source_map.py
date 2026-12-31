# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------
import hashlib
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from source_map import attach, index_files
from flow import validate


class SourceMapTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.code = "def launch():\n    run()\n\ndef run():\n    return 1\n"
        source = self.code.encode("utf-8")
        (self.root / "op.py").write_bytes(source)
        self.manifest = dict(
            sources={"op.py": hashlib.sha256(source).hexdigest()},
            sites=[dict(source="op.py:2", function="run")],
        )
        self.report = dict(
            operator="ep8",
            capture="one",
            clock="cycle",
            call="3",
            manifest=self.manifest,
            tasks=[
                dict(
                    id="x",
                    lane="AIC",
                    rank=0,
                    core=0,
                    start=0,
                    end=1,
                    name="stage",
                    unit="one",
                    evidence="measured",
                    reason="probe",
                    source="op.py:2",
                )
            ],
        )

    def test_mapping(self):
        validate(self.report)
        result = validate(attach(self.report, self.root))
        site, impl = result["source_map"]["op.py:2"]["stage"]
        self.assertEqual(site["focus"], [2])
        self.assertEqual(impl["start"], 4)
        self.assertNotIn(str(self.root), str(result))

    def test_missing_or_ambiguous(self):
        self.manifest["sites"] *= 2
        self.assertFalse(attach(self.report, self.root)["source_map"])
        self.manifest["sites"].pop()
        (self.root / "op.py").unlink()
        self.assertFalse(
            attach(self.report, self.root)["source_map"]["op.py:2"]["stage"]
        )

    def test_mismatch(self):
        (self.root / "op.py").write_text("run(2)")
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            attach(self.report, self.root)
        with self.assertRaises(ValueError):
            index_files(self.root, {"../other.py": "x"})

    def test_wrong_build(self):
        with self.assertRaisesRegex(ValueError, "sources differ"):
            attach(self.report, self.root, dict(sources={}))
