# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

"""Contracts for the frozen case driver, independent of the accelerator runtime."""

import importlib.util
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch, MagicMock


path = Path(__file__).resolve().parents[1] / "scripts/benchmark_cases.py"
spec = importlib.util.spec_from_file_location("benchmark_cases", path)
driver = importlib.util.module_from_spec(spec)
spec.loader.exec_module(driver)


class CaseDriver(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="run with spaces ")
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)
        self.test = self.work / "test"
        self.test.mkdir()
        self.row = {"case_id": "p1", "inputs_json": '{"x":1}', "seed": "23"}
        self.runner = SimpleNamespace(
            _rows=lambda sheet, cid: [self.row],
            case_calls=lambda inputs, seed, _: (1, False, [{"seed": seed}]),
        )
        self.entry = {"module": "impl.add.add", "entry": "run"}
        self.before = self.work / "a.py"
        self.after = self.work / "impl/add"
        self.after.mkdir(parents=True)
        self.before.write_text("def run(x): return x + 1")
        (self.after / "add.py").write_text("def run(x): return x + 2")

    def test_entry_resolution(self):
        out = self.test / "testcase_output"
        out.mkdir()
        (out / "verification.json").write_text(json.dumps(self.entry))
        self.assertEqual(driver.resolve_entry(self.work, "add", None), "run")
        (self.work / "console_runner.json").write_text(
            json.dumps({**self.entry, "entry": "custom"})
        )
        self.assertEqual(driver.resolve_entry(self.work, "add", None), "custom")
        with self.assertRaises(ValueError):
            driver.resolve_entry(self.work, "other", None)
        self.assertEqual(driver.resolve_entry(self.work, "add", "override"), "override")

    def test_unique_active_inputs(self):
        result = driver.select(self.runner, ["p1"])
        self.assertEqual(result["p1"][1]["seed"], 23)
        for selection in ([], ["excluded"], ["p1", "p1"]):
            with self.assertRaises(ValueError):
                driver.select(self.runner, selection)

    def test_sequences_and_destinations_are_never_silently_shortened(self):
        for changes in ({"note": "dst_args"}, {"output_json": '{"out": {}}'}):
            self.runner._rows = lambda *_: [{**self.row, **changes}]
            with self.assertRaisesRegex(ValueError, "destination"):
                driver.select(self.runner, ["p1"])
        self.runner._rows = lambda *_: [self.row]
        for control in ((2, False, [{}]), (1, False, [{}, {}])):
            self.runner.case_calls = lambda *_: control
            with self.assertRaisesRegex(ValueError, "sequence"):
                driver.select(self.runner, ["p1"])

    def test_versions_stay_distinct_with_relative_imports(self):
        (self.after / "helper.py").write_text("inc = 3")
        (self.after / "add.py").write_text(
            "from .helper import inc\ndef run(x): return x + inc"
        )
        with patch.dict(sys.modules):
            left, a = driver.implementation(self.before, "add", "run", "base")
            right, b = driver.implementation(self.after, "add", "run", "candidate")
            self.assertEqual((left(1), right(1)), (2, 4))
            self.assertIn("helper.py", b["sources"])
            self.assertNotEqual(a["sources"], b["sources"])
            with self.assertRaises(ValueError):
                driver.implementation(self.before, "add", "wrong", "candidate")

    def test_driver_from_frozen_case_to_metadata(self):
        (self.work / "req-specs").mkdir()
        (self.work / "req-specs/spec.yaml").write_text("op: {name: add}")
        (self.test / "testcase.csv").write_text("frozen")
        (self.test / "test_add.py").write_text("""
OP_NAME = "add"
def _rows(sheet, cid):
    assert (sheet, cid) == ("performance", None)
    return [{"case_id": "p1", "inputs_json": "{}"}]
def case_calls(*a): return 1, False, [{}]
def _golden(): return None
def _to_device(kwargs, device): return kwargs
class CaseCache:
    def __init__(self, test, golden): pass
    def get(self, row, call, index): return {"key": "case-hash", "inputs": {"x": 1}}
""")
        torch = MagicMock()
        torch.__version__ = "mock"
        torch.npu.current_device.return_value = 3
        torch.npu.get_device_name.return_value = "test-device"
        replay = MagicMock()
        replay.Direct.side_effect = lambda fn, kernels: fn()
        replay.profile_pairs.return_value = ("csv", {"p1": ([3], [2])})
        args = SimpleNamespace(
            work_dir=self.work,
            before=self.before,
            after=None,
            entry="run",
            cases=["p1"],
            mode="direct",
            kernels=(1, 1),
            repeats=3,
            rounds=2,
            output_dir=None,
        )
        with (
            patch.dict(
                sys.modules,
                torch=torch,
                torch_npu=SimpleNamespace(__version__="mock"),
                npu_replay=replay,
            ),
            patch.dict(os.environ),
            patch.object(sys, "path", sys.path[:]),
            patch.object(sys, "dont_write_bytecode", True),
        ):
            driver.benchmark(args)
        call = replay.profile_pairs.call_args
        self.assertEqual(call.args[0], {"p1": (2, 3)})
        meta = call.kwargs["metadata"]
        self.assertEqual(meta["device"], {"name": "test-device", "index": 3})
        self.assertEqual(meta["case_cache_keys"], {"p1": "case-hash"})
        self.assertEqual(meta["frozen"]["test/testcase.csv"], driver.digest(b"frozen"))
        self.assertNotEqual(meta["before"], meta["after"])
        self.assertEqual(call.kwargs["rounds"], 2)


if __name__ == "__main__":
    unittest.main()
