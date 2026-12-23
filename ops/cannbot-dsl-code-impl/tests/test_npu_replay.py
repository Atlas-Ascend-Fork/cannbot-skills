# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

"""CPU contracts for NPU pair scheduling, raw timing attribution and reporting."""

import csv
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch


class PairedTiming(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.torch = MagicMock()
        self.torch.testing.assert_close = MagicMock()
        self.torch.npu.NPUGraph.side_effect = MagicMock
        self.profiler = MagicMock()
        path = Path(__file__).resolve().parents[1] / "scripts/npu_replay.py"
        spec = importlib.util.spec_from_file_location("npu_replay", path)
        self.api = importlib.util.module_from_spec(spec)
        with patch.dict(
            sys.modules,
            torch=self.torch,
            torch_npu=SimpleNamespace(profiler=self.profiler),
        ):
            spec.loader.exec_module(self.api)
        self.calls = []
        self.rows = []
        self.profiler.tensorboard_trace_handler.side_effect = Path
        self.session = self.profiler.profile.return_value.__enter__.return_value
        self.session.step.side_effect = self.step

    def step(self):
        if self.session.step.call_count == 1:
            self.calls.clear()
        else:
            path = (
                self.profiler.profile.call_args.kwargs["on_trace_ready"]
                / "kernel_details.csv"
            )
            for name, duration in self.calls:
                self.row(name, duration)
            self.write_csv(path)

    def row(self, name="op", duration=2):
        self.rows.append(
            {
                "Device_id": "0",
                "Stream ID": "8",
                "Name": name,
                "Start Time(us)": f"1797515488{len(self.rows) * 10:06}.125",
                "Duration(us)": duration,
            }
        )

    def write_csv(self, path):
        with path.open("w", newline="", encoding="utf-8-sig") as out:
            writer = csv.DictWriter(out, fieldnames=list(self.rows[0]))
            writer.writeheader()
            writer.writerows(reversed(self.rows))

    def test_direct_one_capture_multiple_cases_and_rounds(self):
        def direct(duration):
            return self.api.Direct(lambda: self.calls.append(("same", duration)))

        pairs = {"one": (direct(8), direct(6)), "two": (direct(4), direct(5))}
        path, samples = self.api.profile_pairs(pairs, self.root, repeats=3, rounds=2)
        self.profiler.profile.assert_called_once()
        self.assertEqual(samples["one"], ([8] * 12, [6] * 12))
        self.assertEqual(samples["two"], ([4] * 12, [5] * 12))
        summary = json.loads((path.parent / "paired_timing.json").read_text())
        self.assertEqual([x["reduction_pct"] for x in summary["cases"]], [25, -25])
        self.assertEqual(summary["cases"][0]["before"]["mad_us"], 0)
        self.assertEqual(summary["rounds"], 2)
        self.assertEqual(summary["csv"], path.name)

    def test_legacy_graph_defaults(self):
        def graph():
            obj = self.api.Replay(lambda: 1)
            obj._graph.replay.side_effect = lambda: self.calls.append(("graph", 4))
            return obj

        _, samples = self.api.profile_pairs({"x": (graph(), graph())}, self.root)
        self.assertEqual(self.torch.testing.assert_close.call_count, 2)
        self.assertEqual(samples["x"], ([4] * 24, [4] * 24))

    def test_graphs_have_stable_individual_device_streams(self):
        a, b = self.api.Replay(lambda: 1), self.api.Replay(lambda: 1)
        order = [("a", i, (a, b)[i]) for i in (0, 1, 1, 0)]
        path = self.root / "graph.csv"
        for _, i, _ in order:
            self.row()
            self.rows[-1]["Stream ID"] = str(70 + i)
        self.write_csv(path)
        self.assertEqual(self.api._read_samples(path, order, 1)["a"], ([2, 2], [2, 2]))
        self.rows[-1]["Stream ID"] = "71"
        self.write_csv(path)
        with self.assertRaises(ValueError):
            self.api._read_samples(path, order, 1)

    def test_spans_and_different_kernel_counts(self):
        a = self.api.Direct(
            lambda: self.calls.extend([("A", 3), ("B", 3.5)]), kernels=2
        )
        b = self.api.Direct(lambda: self.calls.append(("B", 2)))
        _, samples = self.api.profile_pairs({1: (a, b)}, self.root, repeats=1)
        self.assertEqual(samples[1], ([13.5, 13.5], [2, 2]))

    def test_bad_arguments_and_unmatched_streams(self):
        direct = self.api.Direct(lambda: None)
        pair = {1: (direct, direct)}
        for invalid in (True, 0, -1, 1.5):
            with self.assertRaises(ValueError):
                self.api.Direct(lambda: None, kernels=invalid)
            for key in ("rounds", "repeats"):
                with self.assertRaises(ValueError):
                    self.api.profile_pairs(pair, self.root, **{key: invalid})
        with self.assertRaises(ValueError):
            self.api.profile_pairs(
                {1: (direct, self.api.Replay(lambda: None))}, self.root
            )
        self.torch.npu.current_stream.return_value = object()
        with self.assertRaises(RuntimeError):
            self.api.profile_pairs(pair, self.root)
        self.profiler.profile.assert_not_called()

    def test_reject_unattributable_or_corrupt_data(self):
        order = [("a", v, SimpleNamespace(kernels=1)) for v in (0, 1, 1, 0)]
        for key, value in [
            ("Device_id", "1"),
            ("Name", "other"),
            ("Stream ID", "2"),
            ("Start Time(us)", "NaN"),
            ("Duration(us)", "-1"),
            ("Name", ""),
            ("Duration(us)", "NaN"),
            ("Duration(us)", "bad"),
            ("Duration(us)", "Inf"),
            ("Duration(us)", "0"),
            (None, None),
        ]:
            with self.subTest(key=key, value=value):
                self.rows.clear()
                for _ in range(4):
                    self.row()
                if key:
                    self.rows[1][key] = value
                else:
                    self.rows.pop()
                path = self.root / "broken.csv"
                self.write_csv(path)
                with self.assertRaises(ValueError):
                    self.api._read_samples(path, order, 1)

    def test_no_summary_on_missing_profile(self):
        self.session.step.side_effect = None
        a = self.api.Direct(lambda: None)
        with self.assertRaises(RuntimeError):
            self.api.profile_pairs({"a": (a, a)}, self.root)
        self.assertEqual(list(self.root.rglob("paired_timing.json")), [])

    def test_mad_and_sampling_noise(self):
        self.assertEqual(
            self.api._stats([1, 3, 4, 12]), {"n": 4, "median_us": 3.5, "mad_us": 1.5}
        )


if __name__ == "__main__":
    unittest.main()
