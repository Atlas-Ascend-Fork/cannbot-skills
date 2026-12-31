# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------
"""Minimal public examples for read-only inspection and independent hardware runs."""

import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from dataset import file_hash
from hardware import ingest


class AgentTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_read_only(self):
        source = self.root / "example.py"
        source.write_text("raise RuntimeError('never execute')\n")
        out = self.root / "static"
        cmd = [
            sys.executable,
            "-B",
            str(ROOT / "scripts/compute_flow.py"),
            "inspect",
            "--source",
            str(source),
            "--out",
            str(out),
        ]
        for scope in ("tile", "k"):
            self.assertEqual(
                subprocess.run(
                    cmd + ["--scope", scope], capture_output=True
                ).returncode,
                2,
            )
            self.assertFalse(out.exists())
        subprocess.run(cmd, check=True, capture_output=True)
        self.assertEqual(list(out.iterdir()), [out / "graph.json"])

    def manifest(self):
        runs = []
        for kind in ("Pipe", "Instr"):
            hashes = []
            for device in (3, 1):
                directory = self.root / kind / f"device{device}"
                directory.mkdir(parents=True)
                (directory / "op_basic_info.txt").write_text(
                    f"Device Id={device}\nOp Name=demo\nBlock Dim=4\n"
                )
                obj = directory / "aicore_binary.o"
                obj.write_bytes(b"fixture")
                trace = directory / "trace.json"
                event = dict(
                    ph="X", pid="core0.cubecore", tid="CUBE", name="op", ts=1, dur=2
                )
                if kind == "Instr":
                    event["args"] = dict(pc_addr="0x120")
                    (directory / "pc_start_addr.txt").write_text("0x100")
                trace.write_text(
                    json.dumps(dict(traceEvents=[event, dict(event, ts=5)]))
                )
                hashes.append(file_hash(trace))
            runs.append(
                dict(
                    kind=kind,
                    capture=kind,
                    directory=kind,
                    devices=[3, 1],
                    traces=hashes,
                    binary="fixture",
                )
            )
        return dict(
            image=file_hash(obj),
            unit="us",
            call="0",
            kernel="demo",
            blocks=4,
            ranks=2,
            runs=runs,
        )

    def load(self, m):
        path = self.root / "index.json"
        path.write_text(json.dumps(m))
        return ingest(path)["samples"]

    def test_rank_order_and_repeated_pc(self):
        samples = self.load(self.manifest())
        self.assertEqual(
            [(s["rank"], s["device"]) for s in samples], [(0, 3), (1, 1)] * 2
        )
        self.assertEqual(
            [x[-1] for x in samples[-1]["events"]], ["PC 0x120 (+0x20)"] * 2
        )
        self.assertIsNone(samples[0]["events"][0][-1])

    def test_reject_wrong_identity(self):
        m = self.manifest()
        for key, val in [
            ("image", "other"),
            ("blocks", 7),
            ("ranks", 1),
            ("unit", "ns"),
        ]:
            self.assertRaises(ValueError, self.load, dict(m, **{key: val}))
        for key, val in [
            ("devices", [3, 3]),
            ("traces", ["", ""]),
            ("capture", "Pipe"),
            ("kind", "Pipe"),
        ]:
            a, b = m["runs"]
            self.assertRaises(
                ValueError, self.load, dict(m, runs=[a, dict(b, **{key: val})])
            )
        (self.root / "Pipe/device1/op_basic_info.txt").write_text("Device Id=4")
        self.assertRaises(ValueError, self.load, m)

    def test_audit_index_is_not_a_manifest(self):
        index = dict(
            metric="PipeTimeline", ranks=[dict(rank=0, device=5)], raw_checked=False
        )
        with self.assertRaisesRegex(ValueError, "flow-manifest.json"):
            self.load(index)

    def test_samples_cli_rejects_audit_before_writing(self):
        path = self.root / "index.json"
        path.write_text(json.dumps(dict(metric="InstrTimeline", ranks=[])))
        out = self.root / "samples.json"
        result = subprocess.run(
            [
                sys.executable,
                "-B",
                str(ROOT / "scripts/compute_flow.py"),
                "samples",
                str(path),
                "--out",
                str(out),
            ],
            capture_output=True,
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn(b"flow-manifest.json", result.stderr)
        self.assertNotIn(b"Traceback", result.stderr)
        self.assertFalse(out.exists())

    def test_missing_evidence(self):
        m = self.manifest()
        del m["runs"][0]["traces"]
        with self.assertRaisesRegex(ValueError, "traces"):
            self.load(m)
        with self.assertRaisesRegex(ValueError, "unit"):
            self.load({k: v for k, v in m.items() if k != "unit"})

    def test_trace_needs_name_and_valid_pc(self):
        m = self.manifest()
        for run, key, value in [(0, "name", None), (1, "args", {"pc_addr": 32})]:
            with self.subTest(key=key):
                entry = m["runs"][run]
                trace = self.root / entry["directory"] / "device3/trace.json"
                data = json.loads(trace.read_text())
                event = data["traceEvents"][0]
                if value is None:
                    del event[key]
                else:
                    event[key] = value
                before = trace.read_bytes()
                trace.write_text(json.dumps(data))
                entry["traces"][0] = file_hash(trace)
                with self.assertRaisesRegex(ValueError, "name|PC"):
                    self.load(m)
                trace.write_bytes(before)
                entry["traces"][0] = file_hash(trace)

    def test_reject_missing_image(self):
        m = self.manifest()
        (self.root / "Pipe/device3/aicore_binary.o").unlink()
        with self.assertRaisesRegex(ValueError, "aicore_binary.o"):
            self.load(m)
