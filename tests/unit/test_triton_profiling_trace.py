#!/usr/bin/env python3
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Exercise effective activity through the public trace analysis CLI without an NPU."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


SCRIPT = (
    Path(__file__).resolve().parents[2]
    / "ops/triton-simulator-optimizer/scripts/profiling.py"
)
SUBCORE = "core0.veccore0"


class TraceActivityTests(unittest.TestCase):
    def analyze(self, events, merged=True, expected_returncode=0):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            trace = root / "trace.json" if merged else root / SUBCORE / "trace.json"
            trace.parent.mkdir(parents=True, exist_ok=True)
            trace.write_text(
                json.dumps({"displayTimeUnit": "us", "traceEvents": events}),
                encoding="utf-8",
            )
            output = root / "analysis.json"
            result = subprocess.run(
                [
                    sys.executable,
                    "-X",
                    "utf8",
                    "-B",
                    str(SCRIPT),
                    "trace",
                    "analyze",
                    "--dir",
                    str(root),
                    "--soc",
                    "Ascend950",
                    "--json",
                    str(output),
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=30,
            )
            self.assertEqual(result.returncode, expected_returncode, result.stderr)
            return json.loads(output.read_text(encoding="utf-8"))

    def events(self, merged=True):
        lanes = [
            ("VECTOR", "VADD"),
            ("MTE1", "WAIT_FLAG"),
            ("MTE2", "WAIT_FLAG_DEVI"),
            ("MTE3", "WAIT_FLAG_DEV"),
            ("SCALAR", "BAR"),
        ]
        events = []
        for pid, (pipe, name) in enumerate(lanes):
            if not merged:
                events.append(
                    {
                        "ph": "M",
                        "pid": pid,
                        "name": "process_name",
                        "args": {"name": pipe},
                    }
                )
            events.append(
                {
                    "ph": "X",
                    "pid": SUBCORE if merged else pid,
                    "tid": pipe,
                    "ts": 0,
                    "dur": 100,
                    "name": name,
                }
            )
        return events

    def assert_sync_activity(self, pipes):
        self.assertEqual(pipes["VECTOR"]["active_pct"], 100.0)
        for pipe in ("MTE1", "MTE2", "MTE3", "SCALAR"):
            with self.subTest(pipe=pipe):
                self.assertEqual(pipes[pipe]["queue_pct"], 100.0)
                self.assertEqual(pipes[pipe]["active_pct"], 0.0)

    def test_merged_wait_and_barrier_only_lanes_are_not_active(self):
        analysis = self.analyze(self.events())
        self.assert_sync_activity(analysis["ratio"]["sides"]["V"]["pipes"])
        self.assert_sync_activity(analysis["ratio"]["subcores"][SUBCORE]["pipes"])
        for pipe in ("MTE1", "MTE2", "MTE3", "SCALAR"):
            self.assertEqual(
                analysis["overlap"]["subcores"][SUBCORE][pipe]["eff_pct"], 0.0
            )

    def test_per_subcore_wait_and_barrier_only_lanes_are_not_active(self):
        analysis = self.analyze(self.events(merged=False), merged=False)
        self.assert_sync_activity(analysis["ratio"]["subcores"][SUBCORE]["pipes"])

    def test_all_sync_trace_has_no_effective_window(self):
        events = [event for event in self.events() if event["tid"] != "VECTOR"]
        analysis = self.analyze(events, expected_returncode=2)
        self.assertIn("error", analysis["ratio"])
        self.assertIn("error", analysis["busy"])
        for pipe in analysis["overlap"]["subcores"][SUBCORE].values():
            self.assertEqual(pipe["eff_pct"], 0.0)

    def test_overall_overlap_remains_descriptive_for_imbalanced_sides(self):
        events = [
            {
                "ph": "X",
                "pid": "core0.cubecore0",
                "tid": "CUBE",
                "ts": 0,
                "dur": 100,
                "name": "MMAD",
            },
            {
                "ph": "X",
                "pid": SUBCORE,
                "tid": "VECTOR",
                "ts": 0,
                "dur": 1,
                "name": "VADD",
            },
        ]
        overlap = self.analyze(events)["overlap"]["cv_union"]
        self.assertEqual(overlap["inter"], 1)
        self.assertEqual(overlap["union"], 100)
        self.assertEqual(overlap["overlap_pct"], 1.0)
        self.assertNotIn("ok", overlap)
        self.assertNotIn("verdict", overlap)

    def test_busy_output_is_single_gate_not_overall_convergence(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "trace.json").write_text(
                json.dumps({"displayTimeUnit": "us", "traceEvents": self.events()}),
                encoding="utf-8",
            )
            result = subprocess.run(
                [
                    sys.executable,
                    "-X",
                    "utf8",
                    "-B",
                    str(SCRIPT),
                    "trace",
                    "analyze",
                    "--dir",
                    str(root),
                    "--soc",
                    "Ascend950",
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=30,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("busy 单维闸：通过", result.stdout)
            self.assertIn("不代表整体收敛", result.stdout)
            self.assertNotIn("busy 收敛判定", result.stdout)

    def test_a5_alias_merge_preserves_work_before_later_wait(self):
        events = [
            {
                "ph": "X",
                "pid": SUBCORE,
                "tid": "VRF0",
                "ts": 0,
                "dur": 40,
                "name": "VADD",
            },
            {
                "ph": "X",
                "pid": SUBCORE,
                "tid": "VRF0",
                "ts": 40,
                "dur": 60,
                "name": "WAIT_FLAG",
            },
            {
                "ph": "X",
                "pid": SUBCORE,
                "tid": "RVEC1",
                "ts": 0,
                "dur": 100,
                "name": "WAIT_FLAG_DEVI",
            },
        ]
        analysis = self.analyze(events)
        vector = analysis["ratio"]["sides"]["V"]["pipes"]["VECTOR"]
        self.assertEqual(vector["queue_pct"], 100.0)
        self.assertEqual(vector["active_pct"], 40.0)


class SidePipelineTests(unittest.TestCase):
    def run_pipeline(self, include_transfers):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for subcore, compute in (("cubecore0", "CUBE"), ("veccore0", "VECTOR")):
                lanes = [(compute, 0, 100 if compute == "CUBE" else 1)]
                if include_transfers:
                    lanes.append(
                        ("MTE1", 0, 100) if compute == "CUBE" else ("MTE2", 2, 2)
                    )
                events = []
                for pid, (pipe, start, duration) in enumerate(lanes, 1):
                    events.extend(
                        [
                            {
                                "ph": "M",
                                "pid": pid,
                                "name": "process_name",
                                "args": {"name": pipe},
                            },
                            {
                                "ph": "X",
                                "pid": pid,
                                "tid": 0,
                                "ts": start,
                                "dur": duration,
                                "name": "MMAD" if pipe == "CUBE" else "WORK",
                            },
                        ]
                    )
                trace = root / f"core0.{subcore}" / "trace.json"
                trace.parent.mkdir()
                trace.write_text(json.dumps({"traceEvents": events}), encoding="utf-8")
            output = root / "pipeline.json"
            result = subprocess.run(
                [
                    sys.executable,
                    "-X",
                    "utf8",
                    "-B",
                    str(SCRIPT),
                    "trace",
                    "dual-pipeline",
                    "--dir",
                    str(root),
                    "--json",
                    str(output),
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=30,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            return result.stdout, json.loads(output.read_text(encoding="utf-8"))

    def test_compute_overlap_alone_does_not_create_pipeline_verdict(self):
        stdout, result = self.run_pipeline(include_transfers=False)
        self.assertEqual(result["trace"]["pairs"], {})
        self.assertEqual(result["verdict"], {"level": "无数据", "dims": {}})
        self.assertEqual(result["combined"], "")
        self.assertNotIn("重叠率=", stdout)

    def test_transfer_compute_pairs_still_report_each_side(self):
        stdout, result = self.run_pipeline(include_transfers=True)
        self.assertEqual(
            result["trace"]["pairs"], {"C_MTE1_MAC": 100.0, "V_MTE2_VEC": 0.0}
        )
        self.assertEqual(
            result["verdict"]["dims"],
            {
                "c": {"overlap": 100.0, "ok": True},
                "v": {"overlap": 0.0, "ok": False},
            },
        )
        self.assertEqual(
            result["combined"], "C 侧重叠率=100.0%（达成），V 侧重叠率=0.0%（未达成）"
        )
        self.assertIn("侧内掩盖: " + result["combined"], stdout)


IDU_SCRIPT = (
    Path(__file__).resolve().parents[2]
    / "ops/triton-simulator-optimizer/scripts/profiling.py"
)


class RvecIduAnatomyTests(unittest.TestCase):
    """RVec IDU_BLOCK 归因脚本：合成 dump 的解析与分类判定。"""

    def run_idu(self, files, *extra):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dump = root / "dump"
            dump.mkdir()
            for name, lines in files.items():
                (dump / name).write_text("\n".join(lines) + "\n", encoding="utf-8")
            output = root / "idu.json"
            result = subprocess.run(
                [
                    sys.executable,
                    "-X",
                    "utf8",
                    "-B",
                    str(IDU_SCRIPT),
                    "trace",
                    "rvec-idu",
                    str(dump),
                    "--json",
                    str(output),
                    *extra,
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=30,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            return json.loads(output.read_text(encoding="utf-8"))

    def test_reason_classification_and_dominant_verdict(self):
        analysis = self.run_idu(
            {
                "core0.veccore0.rvec.IDU.dump": [
                    "[1] PERF IDU_BLOCK: OOO no avail phy vreg",
                    "[2] PERF IDU_BLOCK: OOO no avail phy vreg",
                    "[3] PERF IDU_BLOCK: VEC dispatch number reached",
                    "[4] core0 veccore0 instr blocked",
                    "[5] core0 veccore0 instr issued VECADD",
                ],
            }
        )
        self.assertEqual(analysis["idu_block_total"], 3)
        self.assertEqual(analysis["instr_blocked_total"], 1)
        self.assertEqual(analysis["class_counts"]["寄存器压力"], 2)
        self.assertEqual(analysis["class_counts"]["发射压力"], 1)
        self.assertIn("寄存器压力主导", analysis["verdict"])

    def test_unclassified_reasons_are_kept_verbatim(self):
        analysis = self.run_idu(
            {
                "core0.veccore1.rvec.IDU.dump": [
                    "[1] PERF IDU_BLOCK: some unknown block reason xyz",
                    "[2] PERF IDU_BLOCK: some unknown block reason xyz",
                ],
            }
        )
        self.assertEqual(analysis["class_counts"]["未分类"], 2)
        self.assertIn(["some unknown block reason xyz", 2], analysis["top_reasons"])

    def test_no_idu_records_verdict(self):
        analysis = self.run_idu(
            {
                "core0.veccore0.rvec.IDU.dump": [
                    "[1] core0 veccore0 instr issued VADD"
                ],
            }
        )
        self.assertEqual(analysis["idu_block_total"], 0)
        self.assertIn("无 IDU_BLOCK 记录", analysis["verdict"])


ROOFLINE_SCRIPT = (
    Path(__file__).resolve().parents[2]
    / "ops/triton-simulator-optimizer/scripts/profiling.py"
)


class BoardRooflineTests(unittest.TestCase):
    """Roofline 两级 bound 判定：合成上板 CSV 的两级路径。"""

    def _write_kernel(
        self, kdir, dur="100.0", vec_ratio="30.0", fops="1000000", mem_kb="1024"
    ):
        kdir.mkdir(parents=True, exist_ok=True)
        (kdir / "OpBasicInfo.csv").write_text(
            "Op Name,Op Type,Task Duration(us),Block Dim,Current Freq,Rated Freq\n"
            f"K,VECTOR,{dur},1,1650,1650\n",
            encoding="utf-8",
        )
        (kdir / "PipeUtilization.csv").write_text(
            "block_id,sub_block_id,aiv_time(us),aiv_vec_ratio,aiv_mte2_ratio\n"
            f"0,vector0,50.0,{vec_ratio},25.0\n",
            encoding="utf-8",
        )
        (kdir / "ArithmeticUtilization.csv").write_text(
            f"block_id,sub_block_id,aic_cube_fops,aiv_vec_fops\n0,vector0,0,{fops}\n",
            encoding="utf-8",
        )
        (kdir / "Memory.csv").write_text(
            "block_id,sub_block_id,read_main_memory_datas(KB),"
            f"write_main_memory_datas(KB)\n0,vector0,{mem_kb},{mem_kb}\n",
            encoding="utf-8",
        )

    def run_roofline(self, chip=None, **kw):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self._write_kernel(root / "OPPROF_t" / "K" / "0", **kw)
            cmd = [
                sys.executable,
                "-X",
                "utf8",
                "-B",
                str(ROOFLINE_SCRIPT),
                "collect",
                "roofline",
                str(root),
            ]
            if chip:
                spec = root / "chip.json"
                spec.write_text(json.dumps(chip), encoding="utf-8")
                cmd += ["--chip-spec", str(spec)]
            output = root / "out.json"
            cmd += ["--json", str(output)]
            result = subprocess.run(
                cmd, capture_output=True, text=True, encoding="utf-8", timeout=30
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            data = json.loads(output.read_text(encoding="utf-8"))
            return data["kernels"][0]

    CHIP = {
        "cube_peak_tflops_fp16_bf16_dense": 800.0,
        "vector_tflops_fp32": 20.0,
        "pipe_view": {"MTE2(V)": {"aggregate_tbs": 3.0, "hbm_shared": True}},
    }

    def test_l2_pipeline_caused_when_pipe_below_80(self):
        rec = self.run_roofline(chip=self.CHIP)
        self.assertEqual(rec["verdict"], "latency bound: pipeline caused")
        self.assertEqual(rec["verdict_level"], "L2")

    def test_l2_memory_caused_when_mte_pipe_saturated(self):
        # MTE2 占比 90%（≥80）且为最大 pipe → latency bound: memory caused
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            kdir = root / "OPPROF_t" / "K" / "0"
            kdir.mkdir(parents=True)
            (kdir / "OpBasicInfo.csv").write_text(
                "Op Name,Op Type,Task Duration(us),Block Dim\nK,VECTOR,100.0,1\n",
                encoding="utf-8",
            )
            (kdir / "PipeUtilization.csv").write_text(
                "block_id,sub_block_id,aiv_time(us),aiv_vec_ratio,aiv_mte2_ratio\n"
                "0,vector0,50.0,30.0,90.0\n",
                encoding="utf-8",
            )
            output = root / "out.json"
            result = subprocess.run(
                [
                    sys.executable,
                    "-X",
                    "utf8",
                    "-B",
                    str(ROOFLINE_SCRIPT),
                    "collect",
                    "roofline",
                    str(root),
                    "--json",
                    str(output),
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=30,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            rec = json.loads(output.read_text(encoding="utf-8"))["kernels"][0]
            self.assertEqual(rec["verdict"], "latency bound: memory caused")
            self.assertEqual(rec["l2_pipe"]["max_pipe"], "MTE2")

    def test_l1_unavailable_falls_back_to_l2_with_note(self):
        rec = self.run_roofline(chip=self.CHIP)
        self.assertEqual(rec["verdict_level"], "L2")
        self.assertEqual(rec["l1_roofline"]["status"], "data_unavailable")
        self.assertIn("dataVolume", rec["l1_roofline"]["reason"])
        self.assertIsNotNone(rec["l2_pipe"])


class OccupancyOutlierTests(unittest.TestCase):
    """z-score+sigmoid 核间离群（官方 occupancy.cpp 口径）。"""

    @staticmethod
    def _fn():
        sys.path.insert(
            0,
            str(
                Path(__file__).resolve().parents[2]
                / "ops/triton-simulator-optimizer/scripts"
            ),
        )
        from board_ops import occupancy_outliers

        return occupancy_outliers

    def test_outlier_core_is_named(self):
        fn = self._fn()
        items = [
            {"core": f"0.vector{i}", "time_us": t}
            for i, t in enumerate([50.0, 52.0, 49.0, 51.0, 200.0])
        ]
        hits = fn(items, "time_us", th=0.6)
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0][0], "0.vector4")

    def test_inverted_flags_low_hit_rate(self):
        fn = self._fn()
        items = [
            {"core": f"0.vector{i}", "hit_rate": h}
            for i, h in enumerate([95.0, 94.0, 96.0, 95.5, 30.0])
        ]
        hits = fn(items, "hit_rate", invert=True, th=0.6)
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0][0], "0.vector4")

    def test_uniform_values_no_outlier(self):
        fn = self._fn()
        items = [{"core": f"c{i}", "time_us": 50.0} for i in range(8)]
        self.assertEqual(fn(items, "time_us"), [])


if __name__ == "__main__":
    unittest.main()
