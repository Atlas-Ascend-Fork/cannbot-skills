# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Unit tests for 3510-to-2201 stability gates:
- scan_a2_perf_antipatterns.py
- diagnose_profile.py
- prepare_perf_handoff.py
- check_cases.py mode-symmetry coverage
- check_performance.py structural health, stagnation-pivot, and det/nondet symmetry
"""

from decimal import Decimal
import csv
import hashlib
import json
import sys
import tempfile
import textwrap
import unittest
from unittest import mock
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "ops/ascendc-cross-gen-migration/routes/3510-to-2201/scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import check_cases
import check_performance
import diagnose_profile
import prepare_perf_handoff
import scan_a2_perf_antipatterns as perf_lint
import scan_a5_only


def write_csv(path: Path, rows: list[dict]) -> Path:
    cols = [
        "Op Name",
        "OP Type",
        "Task Type",
        "Task Duration(us)",
        "Block Num",
        "Mix Block Num",
        "aicore_time(us)",
        "aiv_time(us)",
        "aic_mac_ratio",
        "aic_fixpipe_ratio",
        "aic_mte1_ratio",
        "aic_mte2_ratio",
        "aic_scalar_ratio",
        "aiv_vec_ratio",
        "aiv_mte2_ratio",
        "aiv_mte3_ratio",
        "aiv_scalar_ratio",
    ]
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "0") for c in cols})
    return path


class StaticAntiPatternTests(unittest.TestCase):
    def test_catches_all_high_and_medium_rules(self):
        bad_code = """
        // PipeBarrier<PIPE_M>() inside a comment must NOT trigger!
        void helper() {
            SetFlag<HardEvent::MTE1_M>(e1);
            WaitFlag<HardEvent::MTE1_M>(e1);
            PipeBarrier<PIPE_M>();
            Mmad(l0c, l0a, l0b, mp);
            SetFlag<HardEvent::M_MTE1>(e2);
            WaitFlag<HardEvent::M_MTE1>(e2);
        }
        void run(int n) {
            op.enableOptimizedScatter = 0u;
            for (int i = 0; i < n; ++i) {
                mm.SetSingleShape(128, 128, 128);
                mm.IterateAll<true>();
                mm.End();
                SetAtomicAdd<float>();
                Fixpipe<float, float, CFG_ROW_MAJOR>(dst, l0c, fp);
                SetAtomicNone();
                SyncAll();
                ReduceSum<float>(out, in, work, 128);
                for (int j = 0; j < 4; ++j) {
                    PipeBarrier<PIPE_V>();
                }
            }
        }
        """
        with tempfile.TemporaryDirectory() as td:
            f = Path(td) / "bad_kernel.h"
            f.write_text(bad_code, encoding="utf-8")
            out_json = Path(td) / "report.json"
            rc = perf_lint.main(
                [
                    "--root",
                    td,
                    "--fail-on",
                    "high",
                    "--format",
                    "json",
                    "--out",
                    str(out_json),
                ]
            )
            self.assertEqual(rc, 1)
            rep = json.loads(out_json.read_text(encoding="utf-8"))
            rules = {x["rule"] for x in rep["findings"]}
            self.assertEqual(
                rules,
                {
                    "A2-PERF-01",
                    "A2-PERF-02",
                    "A2-PERF-03",
                    "A2-PERF-04",
                    "A2-PERF-05",
                    "A2-PERF-06",
                    "A2-PERF-07",
                },
            )
            self.assertGreaterEqual(rep["counts"]["high"], 4)
            self.assertIn(
                "references/patterns/cube_l0_serial_and_atomic.md",
                rep["routed_pattern_cards"],
            )

    def test_clean_pipelined_kernel_and_waivers(self):
        good_code = """
        // Clean L0 ping-pong + on-chip L0C accumulation + hoisted barriers
        void run(int n) {
            for (int o = 0; o < n; ++o) {
                WaitFlag<HardEvent::FIX_M>(eFixM[o & 1]);
                for (int c = 0; c < 8; ++c) {
                    WaitFlag<HardEvent::M_MTE1>(eMM1[c & 1]);
                    LoadData(l0a, l1a, la);
                    SetFlag<HardEvent::MTE1_M>(eM1M[c & 1]);
                    WaitFlag<HardEvent::MTE1_M>(eM1M[c & 1]);
                    Mmad(l0c, l0a, l0b, mp);
                    SetFlag<HardEvent::M_MTE1>(eMM1[c & 1]);
                }
                SetFlag<HardEvent::M_FIX>(eMFix[o & 1]);
                WaitFlag<HardEvent::M_FIX>(eMFix[o & 1]);
                Fixpipe<float, float, CFG_ROW_MAJOR>(outGm, l0c, fp);
                SetFlag<HardEvent::FIX_M>(eFixM[o & 1]);
            }
            PipeBarrier<PIPE_FIX>();
        }
        """
        with tempfile.TemporaryDirectory() as td:
            (Path(td) / "clean.h").write_text(good_code, encoding="utf-8")
            rc = perf_lint.main(
                [
                    "--root",
                    td,
                    "--fail-on",
                    "medium",
                    "--format",
                    "json",
                    "--out",
                    str(Path(td) / "r.json"),
                ]
            )
            self.assertEqual(rc, 0)
            rep = json.loads((Path(td) / "r.json").read_text(encoding="utf-8"))
            self.assertEqual(rep["findings"], [])

            # Verify waiver silences a legitimate finding
            (Path(td) / "waived.h").write_text(
                "void f() { for (int i=0;i<2;++i){ SyncAll(); } }", encoding="utf-8"
            )
            waiver = Path(td) / "waivers.json"
            waiver.write_text(
                json.dumps(
                    [
                        {
                            "rule": "A2-PERF-04",
                            "file": "waived.h",
                            "reason": "outer batch boundary",
                        }
                    ]
                ),
                encoding="utf-8",
            )
            rc2 = perf_lint.main(
                [
                    "--root",
                    td,
                    "--waivers",
                    str(waiver),
                    "--fail-on",
                    "high",
                    "--out",
                    str(Path(td) / "r2.json"),
                ]
            )
            self.assertEqual(rc2, 0)


class ProfileDiagnosisTests(unittest.TestCase):
    def test_healthy_mix_kernel_not_false_flagged_by_wait_scalar(self):
        # Modeled on real healthy 910B MIX kernel: high wait-inclusive scalar_ratio alongside strong work pipes
        row = {
            "Op Name": "FastMixOp",
            "OP Type": "FastMixOp",
            "Task Type": "MIX_AIC",
            "Task Duration(us)": "1924.5",
            "Block Num": "20",
            "Mix Block Num": "40",
            "aic_mac_ratio": "0.249",
            "aic_fixpipe_ratio": "0.377",
            "aic_mte1_ratio": "0.203",
            "aic_mte2_ratio": "0.266",
            "aic_scalar_ratio": "0.577",
            "aiv_vec_ratio": "0.364",
            "aiv_mte2_ratio": "0.134",
            "aiv_mte3_ratio": "0.145",
            "aiv_scalar_ratio": "0.613",
        }
        with tempfile.TemporaryDirectory() as td:
            csv_p = write_csv(Path(td) / "op_summary_healthy.csv", [row, row, row])
            metrics = diagnose_profile.load_steady_metrics(csv_p)
            diag = diagnose_profile.diagnose_metrics(
                metrics, workspace_bytes=16 * 1024 * 1024
            )
            self.assertEqual(diag["p0_symptoms"], [])
            self.assertEqual(diag["health_status"], "HEALTHY")
            codes = [s["code"] for s in diag["symptoms"]]
            self.assertIn("SCALAR_INCLUDES_WAIT_NOTE", codes)

    def test_broken_fixpipe_scalar_l2_and_det_asymmetry_routed_accurately(self):
        bad_row = {
            "Op Name": "SlowMixOp",
            "OP Type": "SlowMixOp",
            "Task Type": "MIX_AIC",
            "Task Duration(us)": "74000.0",
            "Block Num": "20",
            "Mix Block Num": "40",
            "aic_mac_ratio": "0.060",
            "aic_fixpipe_ratio": "0.380",
            "aic_mte1_ratio": "0.050",
            "aic_mte2_ratio": "0.100",
            "aic_scalar_ratio": "0.310",
            "aiv_vec_ratio": "0.085",
            "aiv_mte2_ratio": "0.120",
            "aiv_mte3_ratio": "0.140",
            "aiv_scalar_ratio": "0.387",
        }
        with tempfile.TemporaryDirectory() as td:
            csv_p = write_csv(
                Path(td) / "op_summary_bad.csv", [bad_row, bad_row, bad_row]
            )
            metrics = diagnose_profile.load_steady_metrics(csv_p)
            diag = diagnose_profile.diagnose_metrics(
                metrics,
                workspace_bytes=214 * 1024 * 1024,
                det_us=38000.0,
                nondet_us=5200.0,
            )
            self.assertEqual(diag["health_status"], "STRUCTURAL_GAP")
            self.assertIn("FIXPIPE_DOMINATED_LOW_MAC", diag["p0_symptoms"])
            self.assertIn("AIV_SCALAR_DOMINATED", diag["p0_symptoms"])
            self.assertIn("L2_WORKSPACE_OVERFLOW", diag["p0_symptoms"])
            self.assertIn("DET_MODE_ASYMMETRY", diag["p0_symptoms"])
            self.assertIn(
                "references/patterns/cube_l0_serial_and_atomic.md",
                diag["routed_pattern_cards"],
            )
            self.assertIn(
                "references/patterns/aiv_scalar_and_reduction.md",
                diag["routed_pattern_cards"],
            )
            self.assertIn(
                "references/patterns/deterministic_and_mode_symmetry.md",
                diag["routed_pattern_cards"],
            )
            self.assertIn(
                "references/patterns/sparse_dma_and_l2_budget.md",
                diag["routed_pattern_cards"],
            )

    def test_prepare_perf_handoff_generates_compact_json(self):
        row = {
            "Op Name": "TestOp",
            "OP Type": "TestOp",
            "Task Type": "MIX_AIC",
            "Task Duration(us)": "5000.0",
            "Block Num": "8",
            "Mix Block Num": "16",
            "aic_mac_ratio": "0.04",
            "aic_fixpipe_ratio": "0.35",
            "aic_scalar_ratio": "0.45",
            "aiv_vec_ratio": "0.05",
            "aiv_scalar_ratio": "0.50",
        }
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            run_dir = td_p / "run"
            k_dir = td_p / "arch22"
            run_dir.mkdir()
            k_dir.mkdir()
            (run_dir / "installed.json").write_text(
                json.dumps({"package_sha256": "a" * 64}), encoding="utf-8"
            )
            (k_dir / "k.h").write_text(
                "void f(){ for(int i=0;i<4;++i){ SyncAll(); } }", encoding="utf-8"
            )
            csv_p = write_csv(td_p / "op_summary_test.csv", [row, row, row])
            rc = prepare_perf_handoff.main(
                [
                    "--run-dir",
                    str(run_dir),
                    "--kernel-dir",
                    str(k_dir),
                    "--profile",
                    str(csv_p),
                    "--build-cmd",
                    "bash build.sh",
                    "--fast-ab-cmd",
                    "python3 bench.py",
                ]
            )
            self.assertEqual(rc, 0)
            handoff = json.loads(
                (run_dir / "perf_handoff.json").read_text(encoding="utf-8")
            )
            self.assertEqual(handoff["static_lint"]["high"], 1)
            self.assertIn(
                "UNDERUTILIZED_CORES", handoff["profile_diagnosis"]["p0_symptoms"]
            )
            self.assertIn(
                "references/patterns/cv_multislot_pipeline.md",
                handoff["routed_pattern_cards"],
            )

    def test_scan_a5_only_recommends_rewrite_vs_adapt(self):
        with tempfile.TemporaryDirectory() as td:
            # Multi-module A5 skeleton with sibling basic_modules/ + L0C->UB + PIPE_BARRIER(PIPE_M)
            root_complex = Path(td) / "complex_op"
            (root_complex / "op_kernel").mkdir(parents=True)
            (root_complex / "basic_modules").mkdir(parents=True)
            (root_complex / "op_kernel" / "entry.cpp").write_text(
                "// entry\n", encoding="utf-8"
            )
            for i in range(4):
                (root_complex / "basic_modules" / f"m{i}.h").write_text(
                    "void f(){ PIPE_BARRIER(PIPE_M); Mmad(c, a, b, p); bool x = isToUB; }\n",
                    encoding="utf-8",
                )
            res = scan_a5_only.scan(str(root_complex), [])
            strat, reasons = res.arch_strategy()
            self.assertEqual(strat, "REWRITE_A2_NATIVE")
            self.assertGreaterEqual(res.device_module_files, 5)
            self.assertGreaterEqual(res.serialized_pipe_m_hits, 1)
            self.assertTrue(reasons)

            # Simple single-file D1 op -> ADAPT_IN_PLACE
            root_simple = Path(td) / "simple_op"
            (root_simple / "op_kernel").mkdir(parents=True)
            (root_simple / "op_kernel" / "k.cpp").write_text(
                "void k() { /* ascend950 */ }\n", encoding="utf-8"
            )
            res2 = scan_a5_only.scan(str(root_simple), [])
            strat2, _ = res2.arch_strategy()
            self.assertEqual(strat2, "ADAPT_IN_PLACE")

    def test_diagnose_profile_catches_high_aiv_scalar_with_moderate_mte2(self):
        # Modeled on real AIV scalar-bound trace where aiv_mte2=0.292 (>0.25) previously masked aiv_scalar=0.648
        row = {
            "Op Name": "ScalarHeavyOp",
            "OP Type": "ScalarHeavyOp",
            "Task Type": "MIX_AIC",
            "Task Duration(us)": "10832.8",
            "Block Num": "20",
            "Mix Block Num": "40",
            "aic_mac_ratio": "0.051",
            "aic_fixpipe_ratio": "0.071",
            "aic_mte1_ratio": "0.108",
            "aic_mte2_ratio": "0.110",
            "aic_scalar_ratio": "0.338",
            "aiv_vec_ratio": "0.050",
            "aiv_mte2_ratio": "0.292",
            "aiv_mte3_ratio": "0.075",
            "aiv_scalar_ratio": "0.648",
        }
        with tempfile.TemporaryDirectory() as td:
            csv_p = write_csv(Path(td) / "op_summary_scalar.csv", [row, row, row])
            metrics = diagnose_profile.load_steady_metrics(csv_p)
            diag = diagnose_profile.diagnose_metrics(metrics)
            self.assertEqual(diag["health_status"], "STRUCTURAL_GAP")
            self.assertIn("AIV_SCALAR_DOMINATED", diag["p0_symptoms"])
            self.assertIn(
                "references/patterns/aiv_scalar_and_reduction.md",
                diag["routed_pattern_cards"],
            )


class CasesAndPerformanceGateTests(unittest.TestCase):
    def _base_plan(self, include_det_perf: bool) -> dict:
        cases = [
            {
                "id": f"m_{i}",
                "groups": ["smoke", "matrix"] if i == 0 else ["matrix"],
                "inputs": {"s1": 128 + i, "deterministic": bool(i % 2)},
                "seed": i + 1,
                "outputs": ["y"],
            }
            for i in range(30)
        ]
        cases.append(
            {
                "id": "p_short_nd",
                "groups": ["performance"],
                "inputs": {"s1": 2048, "deterministic": False},
                "seed": 100,
                "outputs": ["y"],
            }
        )
        cases.append(
            {
                "id": "p_long_nd",
                "groups": ["performance"],
                "inputs": {"s1": 32768, "deterministic": False},
                "seed": 101,
                "outputs": ["y"],
            }
        )
        if include_det_perf:
            cases.append(
                {
                    "id": "p_short_det",
                    "groups": ["performance"],
                    "inputs": {"s1": 2048, "deterministic": True},
                    "seed": 100,
                    "outputs": ["y"],
                }
            )
        return {
            "mode": "full",
            "performance": True,
            "outputs": ["y"],
            "coverage": [],
            "no_split_reason": "single axis test",
            "no_crossing_reason": "single axis test",
            "scale_coverage": {"axes": ["s1"]},
            "benchmark": {"mode": "torch"},
            "cases": cases,
        }

    def test_check_cases_enforces_deterministic_perf_coverage(self):
        with self.assertRaises(ValueError) as ctx:
            check_cases.validate(self._base_plan(include_det_perf=False))
        self.assertIn("deterministic=False and deterministic=True", str(ctx.exception))
        # Passes once det=True perf case is included
        check_cases.validate(self._base_plan(include_det_perf=True))

    def _file_ref(self, root: Path, name: str, content: str) -> dict:
        p = root / name
        p.write_text(content, encoding="utf-8")
        return {"file": name, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}

    def _paired_file(
        self, root: Path, name: str, ref_sha: str, inp_sha: str, mig_us: float
    ) -> dict:
        samples = []
        for g in range(10):
            if g % 2 == 0:
                samples.append({"group": g, "role": "torch", "us": 10000.0})
                samples.append({"group": g, "role": "migrated", "us": mig_us})
            else:
                samples.append({"group": g, "role": "migrated", "us": mig_us})
                samples.append({"group": g, "role": "torch", "us": 10000.0})
        rec = {
            "input_sha256": inp_sha,
            "device": "Ascend910B3",
            "reference_sha256": ref_sha,
            "ops": ["aten.mm", "aten.relu"],
            "torch": "2.6.0",
            "torch_npu": "2.6.0",
            "samples": samples,
        }
        return self._file_ref(root, name, json.dumps(rec))

    def test_check_performance_stagnation_pivot_and_det_symmetry(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ev = self._file_ref(root, "spec_ev.txt", "ini")
            spec = self._file_ref(
                root,
                "target.json",
                json.dumps(
                    {
                        "arch": 2201,
                        "kind": "theoretical",
                        "soc": "Ascend910B3",
                        "scope": "chip",
                        "source": "ini",
                        "evidence": ev,
                        "rates": {
                            "cube:fp16": 294912000000000,
                            "hbm:read": 1600000000000,
                        },
                    }
                ),
            )
            irev = self._file_ref(root, "irev.txt", "ok")
            ref_py = self._file_ref(root, "ref.py", "pass")
            cost = self._file_ref(root, "cost.txt", "ok")
            eff_ev = self._file_ref(root, "eff.txt", "probe")
            # Stagnant optimization evidence: 3 micro rounds <15% gain, NO structural_pivot!
            opt_bad = self._file_ref(
                root,
                "opt_bad.json",
                json.dumps(
                    {
                        "rounds": [
                            {
                                "name": "r1",
                                "tier": "tier2_micro",
                                "before_us": 100.0,
                                "after_us": 95.0,
                                "gain_pct": 5.0,
                                "decision": "kept",
                            },
                            {
                                "name": "r2",
                                "tier": "tier2_micro",
                                "before_us": 95.0,
                                "after_us": 89.1,
                                "gain_pct": 6.2,
                                "decision": "kept",
                            },
                            {
                                "name": "r3",
                                "tier": "tier2_micro",
                                "before_us": 89.1,
                                "after_us": 84.8,
                                "gain_pct": 4.8,
                                "decision": "kept",
                            },
                        ]
                    }
                ),
            )
            opt_ok = self._file_ref(
                root,
                "opt_ok.json",
                json.dumps(
                    {
                        "rounds": [
                            {
                                "name": "r1",
                                "tier": "tier2_micro",
                                "before_us": 100.0,
                                "after_us": 95.0,
                                "gain_pct": 5.0,
                                "decision": "kept",
                            },
                            {
                                "name": "r2",
                                "tier": "structural_pivot",
                                "before_us": 95.0,
                                "after_us": 55.1,
                                "gain_pct": 42.0,
                                "decision": "kept",
                            },
                            {
                                "name": "r3",
                                "tier": "tier2_micro",
                                "before_us": 55.1,
                                "after_us": 51.8,
                                "gain_pct": 6.0,
                                "decision": "kept",
                            },
                        ]
                    }
                ),
            )
            healthy_row = {
                "Op Name": "Op",
                "OP Type": "Op",
                "Task Type": "MIX_AIC",
                "Task Duration(us)": "1000",
                "Block Num": "20",
                "Mix Block Num": "40",
                "aic_mac_ratio": "0.35",
                "aic_fixpipe_ratio": "0.25",
                "aiv_vec_ratio": "0.35",
            }
            prof_ok = write_csv(
                root / "prof_ok.csv", [healthy_row, healthy_row, healthy_row]
            )
            prof_ref = {
                "file": "prof_ok.csv",
                "sha256": hashlib.sha256(prof_ok.read_bytes()).hexdigest(),
            }

            inp_a = hashlib.sha256(b"inp_a").hexdigest()
            inp_b = hashlib.sha256(b"inp_b").hexdigest()
            inp_c = hashlib.sha256(b"inp_c").hexdigest()
            plan = {
                "mode": "full",
                "performance": True,
                "cases": [
                    {
                        "id": "p_short_nd",
                        "groups": ["performance"],
                        "seed": 1,
                        "inputs": {"s1": 2048, "deterministic": False},
                    },
                    {
                        "id": "p_short_det",
                        "groups": ["performance"],
                        "seed": 1,
                        "inputs": {"s1": 2048, "deterministic": True},
                    },
                    {
                        "id": "p_long_nd",
                        "groups": ["performance"],
                        "seed": 2,
                        "inputs": {"s1": 32768, "deterministic": False},
                    },
                ],
                "benchmark": {
                    "mode": "torch",
                    "operator": "DemoOp",
                    "target": spec,
                    "interface_review": irev,
                    "reference": ref_py,
                    "torch": "2.6.0",
                    "torch_npu": "2.6.0",
                    "cases": {
                        "p_short_nd": {
                            "input_sha256": inp_a,
                            "ops": ["aten.mm", "aten.relu"],
                            "cost_evidence": cost,
                            "scale_regime": "short",
                            "useful_flops": 294912000000,
                            "engine": "cube:fp16",
                            "hbm_bytes": 1600000,
                            "bandwidth": "hbm:read",
                            "min_efficiency": Decimal("0.5"),
                        },
                        "p_short_det": {
                            "input_sha256": inp_b,
                            "ops": ["aten.mm", "aten.relu"],
                            "cost_evidence": cost,
                            "scale_regime": "short",
                            "useful_flops": 294912000000,
                            "engine": "cube:fp16",
                            "hbm_bytes": 1600000,
                            "bandwidth": "hbm:read",
                            "min_efficiency": Decimal("0.2"),
                            "efficiency_basis": "test",
                            "efficiency_evidence": eff_ev,
                            "optimization_evidence": opt_bad,
                        },
                        "p_long_nd": {
                            "input_sha256": inp_c,
                            "ops": ["aten.mm", "aten.relu"],
                            "cost_evidence": cost,
                            "scale_regime": "long",
                            "useful_flops": 294912000000,
                            "engine": "cube:fp16",
                            "hbm_bytes": 1600000,
                            "bandwidth": "hbm:read",
                            "min_efficiency": Decimal("0.8"),
                        },
                    },
                },
            }
            p_nd = self._paired_file(root, "p_nd.json", ref_py["sha256"], inp_a, 1200.0)
            p_det_slow = self._paired_file(
                root, "p_det_slow.json", ref_py["sha256"], inp_b, 4800.0
            )  # 4x slower!
            p_long = self._paired_file(
                root, "p_long.json", ref_py["sha256"], inp_c, 1100.0
            )
            plan_sha = hashlib.sha256(b"plan_sha").hexdigest()
            pkg_sha = hashlib.sha256(b"pkg_sha").hexdigest()
            report = {
                "mode": "torch",
                "operator": "DemoOp",
                "plan_sha256": plan_sha,
                "package_sha256": pkg_sha,
                "soc": "Ascend910B3",
                "cann": "9.3.0",
                "driver": "25.0",
                "functional_gaps": [],
                "unresolved_failures": [],
                "cases": {
                    "p_short_nd": {
                        "reference_correct": True,
                        "candidate_correct": True,
                        "input_sha256": inp_a,
                        "reference_input_sha256": inp_a,
                        "profile": prof_ref,
                        "paired": p_nd,
                    },
                    "p_short_det": {
                        "reference_correct": True,
                        "candidate_correct": True,
                        "input_sha256": inp_b,
                        "reference_input_sha256": inp_b,
                        "profile": prof_ref,
                        "paired": p_det_slow,
                    },
                    "p_long_nd": {
                        "reference_correct": True,
                        "candidate_correct": True,
                        "input_sha256": inp_c,
                        "reference_input_sha256": inp_c,
                        "profile": prof_ref,
                        "paired": p_long,
                    },
                },
            }
            # 1) Stagnation without pivot must fail
            with self.assertRaises(ValueError) as ctx:
                check_performance.evaluate(root, plan, plan_sha, pkg_sha, report)
            self.assertIn("stagnation detected", str(ctx.exception))

            # 2) Fix pivot evidence -> now 4x det asymmetry must mark target='not-met'
            plan["benchmark"]["cases"]["p_short_det"]["optimization_evidence"] = opt_ok
            res_asym = check_performance.evaluate(root, plan, plan_sha, pkg_sha, report)
            self.assertEqual(res_asym["target"], "not-met")
            self.assertEqual(res_asym["mode_symmetry"][0]["passed"], False)
            self.assertAlmostEqual(
                res_asym["mode_symmetry"][0]["det_to_nondet_ratio"], 4.0
            )

            # 3) Fast det (1.1x) -> target='met'
            p_det_fast = self._paired_file(
                root, "p_det_fast.json", ref_py["sha256"], inp_b, 1320.0
            )
            report["cases"]["p_short_det"]["paired"] = p_det_fast
            res_sym = check_performance.evaluate(root, plan, plan_sha, pkg_sha, report)
            self.assertEqual(res_sym["target"], "met")
            self.assertEqual(res_sym["mode_symmetry"][0]["passed"], True)

            # 4) Regression: Decimal float field inside plan inputs must serialize cleanly in mode_symmetry
            for c in plan["cases"]:
                c["inputs"]["scale"] = Decimal("0.044194173824159216")
            res_dec = check_performance.evaluate(root, plan, plan_sha, pkg_sha, report)
            self.assertEqual(res_dec["target"], "met")
            self.assertEqual(len(res_dec["mode_symmetry"]), 1)
            self.assertIn("mode_symmetry", json.dumps(res_dec, allow_nan=False))

    def test_check_cases_blocks_degenerate_perf_index_style(self):
        plan = self._base_plan(include_det_perf=True)
        for c in plan["cases"]:
            if "performance" in c["groups"]:
                c["inputs"]["index_style"] = "identity"
        with self.assertRaises(ValueError) as ctx:
            check_cases.validate(plan)
        self.assertIn("degenerate", str(ctx.exception))

        # Switching one perf case to non-degenerate scattered distribution passes
        for c in plan["cases"]:
            if "performance" in c["groups"]:
                c["inputs"]["index_style"] = "sorted_random"
                break
        check_cases.validate(plan)

    def test_scanner_catches_perf_08_09_10(self):
        bad = textwrap.dedent("""\
            __aicore__ inline void bad_kernel(
                __gm__ uint8_t* workspace, LocalTensor<half>& l1, GlobalTensor<half>& g,
                LocalTensor<float>& l0c, GlobalTensor<float>& dst) {
                PipeBarrier<PIPE_S>();
                for (uint32_t t = 0; t < 64; ++t) {
                    Nd2NzParams p{};
                    p.nValue = 1;
                    DataCopy(l1[t * 16], g[t * 512], p);
                }
                FixpipeParamsV220 fp{};
                Fixpipe<float, float, CFG_ROW_MAJOR>(dst, l0c, fp);
            }
        """)
        good = textwrap.dedent("""\
            __aicore__ inline void good_kernel(
                __gm__ uint8_t* workspace, LocalTensor<half>& l1, GlobalTensor<half>& g,
                LocalTensor<float>& l0c, GlobalTensor<float>& dst) {
                uintptr_t wsAligned = (reinterpret_cast<uintptr_t>(workspace) + 511ULL)
                    & ~static_cast<uintptr_t>(511ULL);
                (void)wsAligned;
                DataCopyParams p{32, 1, 0, 127};
                for (uint32_t t = 0; t < 64; ++t) {
                    DataCopy(l1[t * 16], g[t * 512], p);
                }
                FixpipeParamsV220 fp{};
                Fixpipe<float, float, CFG_ROW_MAJOR>(dst, l0c, fp);
            }
        """)
        with tempfile.TemporaryDirectory() as td:
            p_bad = Path(td) / "bad.h"
            p_good = Path(td) / "good.h"
            p_bad.write_text(bad, encoding="utf-8")
            p_good.write_text(good, encoding="utf-8")
            bad_rules = {f["rule"] for f in perf_lint.scan_file(p_bad, "bad.h")}
            good_rules = {f["rule"] for f in perf_lint.scan_file(p_good, "good.h")}
            self.assertTrue(
                {"A2-PERF-08", "A2-PERF-09", "A2-PERF-10"}.issubset(bad_rules),
                bad_rules,
            )
            self.assertEqual(good_rules, set())

    def test_diagnose_profile_catches_icache_thrashing(self):
        metrics = {
            "op_type": "DemoOp",
            "task_type": "MIX_AIC",
            "sample_count": 3,
            "total_rows_seen": 4,
            "duration_us": 4200.0,
            "block_num": 20,
            "mix_block_num": 40,
            "aic_mac_ratio": 0.14,
            "aic_fixpipe_ratio": 0.22,
            "aic_mte1_ratio": 0.40,
            "aic_mte2_ratio": 0.52,
            "aic_scalar_ratio": 0.75,
            "aiv_vec_ratio": 0.16,
            "aiv_mte2_ratio": 0.40,
            "aiv_mte3_ratio": 0.20,
            "aiv_scalar_ratio": 0.60,
            "aic_work_max": 0.52,
            "aiv_work_max": 0.40,
            "work_max_pipe": 0.52,
            "aiv_dma_sum": 0.60,
            "fixpipe_to_mac_ratio": 1.57,
            "aiv_scalar_to_work_ratio": 1.5,
            "aic_scalar_to_work_ratio": 1.44,
            "aic_icache_miss_rate": 0.0,
            "aiv_icache_miss_rate": 0.028,
        }
        diag = diagnose_profile.diagnose_metrics(metrics)
        codes = {s["code"]: s["severity"] for s in diag["symptoms"]}
        self.assertEqual(codes.get("ICACHE_THRASHING"), "P0")
        self.assertIn(
            "references/patterns/cv_multislot_pipeline.md", diag["routed_pattern_cards"]
        )

    def test_check_cases_allow_nondeterministic_requires_det_false(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            run = root / "run"
            run.mkdir()
            pkg = root / "pkg.run"
            pkg.write_bytes(b"pkg")
            inst = root / "inst"
            lib_dir = inst / "op_api/lib"
            lib_dir.mkdir(parents=True)
            lib = lib_dir / "libcust_opapi.so"
            lib.write_bytes(b"so")
            obj = root / "a.o"
            obj.write_bytes(b"o")
            plan = self._base_plan(include_det_perf=True)
            for c in plan["cases"]:
                if c["inputs"].get("deterministic") is False:
                    c["allow_nondeterministic"] = True
            (run / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
            plan_sha = check_cases.digest(run / "plan.json")
            (run / "plan.sha256").write_text(plan_sha + "\n", encoding="utf-8")
            build = {
                "roots": [],
                "source": {},
                "package": str(pkg),
                "sha256": check_cases.digest(pkg),
                "objects": {str(obj): check_cases.digest(obj)},
            }
            (run / "build.json").write_text(json.dumps(build), encoding="utf-8")
            installed = {
                "package_sha256": build["sha256"],
                "installed": str(inst),
                "objects": build["objects"],
                "libraries": {"libcust_opapi.so": check_cases.digest(lib)},
            }
            (run / "installed.json").write_text(json.dumps(installed), encoding="utf-8")
            stamp = check_cases.digest(run / "installed.json")
            rows = []
            for c in plan["cases"]:
                for r in range(3):
                    h = f"{r:064x}" if c.get("allow_nondeterministic") else ("a" * 64)
                    rows.append(
                        {
                            "id": c["id"],
                            "repeat": r,
                            "plan_sha256": plan_sha,
                            "installed_sha256": stamp,
                            "library": str(lib),
                            "seed": c["seed"],
                            "inputs": c["inputs"],
                            "outputs": {k: True for k in c["outputs"]},
                            "fingerprints": {k: h for k in c["outputs"]},
                        }
                    )
            (run / "observations.jsonl").write_text(
                "\n".join(json.dumps(x) for x in rows) + "\n", encoding="utf-8"
            )
            p_build = mock.patch.object(
                check_cases, "check_build", return_value=build["objects"]
            )
            p_payload = mock.patch.object(
                check_cases, "payload", return_value=installed["libraries"]
            )
            with p_build, p_payload:
                res = check_cases.audit(run, smoke=False)
                self.assertEqual(res["observations"], len(plan["cases"]) * 3)
                # Marking a det=True case as allow_nondeterministic must be rejected
                for c in plan["cases"]:
                    if c["inputs"].get("deterministic") is True:
                        c["allow_nondeterministic"] = True
                        break
                (run / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
                plan_sha2 = check_cases.digest(run / "plan.json")
                (run / "plan.sha256").write_text(plan_sha2 + "\n", encoding="utf-8")
                for x in rows:
                    x["plan_sha256"] = plan_sha2
                (run / "observations.jsonl").write_text(
                    "\n".join(json.dumps(x) for x in rows) + "\n", encoding="utf-8"
                )
                with self.assertRaises(ValueError) as ctx:
                    check_cases.audit(run, smoke=False)
                self.assertIn(
                    "allow_nondeterministic requires inputs.deterministic=false",
                    str(ctx.exception),
                )

    def test_perf_09_10_high_nonwaivable_08_and_multifile_512b_align(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bad = root / "kernel.h"
            bad.write_text(
                textwrap.dedent("""\
                void run(__gm__ uint8_t* workspace, int n) {
                    PipeBarrier<PIPE_S>();
                    Nd2NzParams p;
                    for (int i = 0; i < n; ++i) {
                        p.nValue = 1;
                        DataCopy(dst, src, p);
                    }
                    Fixpipe<float, float, CFG_ROW_MAJOR>(dstGm, l0c, fp);
                }
            """),
                encoding="utf-8",
            )
            waiver = root / "waivers.json"
            waiver.write_text(
                json.dumps(
                    [
                        {
                            "rule": "A2-PERF-08",
                            "reason": "trying to waive illegal instruction",
                        },
                        {"rule": "A2-PERF-09", "reason": "waived"},
                        {"rule": "A2-PERF-10", "reason": "waived"},
                    ]
                ),
                encoding="utf-8",
            )
            out_json = root / "rep.json"
            rc = perf_lint.main(
                [
                    "--root",
                    str(bad),
                    "--waivers",
                    str(waiver),
                    "--fail-on",
                    "high",
                    "--format",
                    "json",
                    "--out",
                    str(out_json),
                ]
            )
            self.assertEqual(rc, 1)
            rep = json.loads(out_json.read_text(encoding="utf-8"))
            by_rule = {f["rule"]: f for f in rep["findings"]}
            self.assertEqual(by_rule["A2-PERF-09"]["severity"], "high")
            self.assertEqual(by_rule["A2-PERF-10"]["severity"], "high")
            self.assertFalse(by_rule["A2-PERF-08"]["waived"])

            mroot = root / "multi"
            mroot.mkdir()
            (mroot / "entry.cpp").write_text(
                "void entry(__gm__ uint8_t* workspace) {\n"
                "  uintptr_t a = (reinterpret_cast<uintptr_t>(workspace) + 511ULL) & ~511ULL;\n"
                "}\n",
                encoding="utf-8",
            )
            (mroot / "kernel.h").write_text(
                "void k(__gm__ uint8_t* workspace) { Fixpipe<float, float, CFG_ROW_MAJOR>(dst, l0c, fp); }\n",
                encoding="utf-8",
            )
            mout = root / "mrep.json"
            rc2 = perf_lint.main(
                [
                    "--root",
                    str(mroot),
                    "--fail-on",
                    "high",
                    "--format",
                    "json",
                    "--out",
                    str(mout),
                ]
            )
            self.assertEqual(rc2, 0)
            mrep = json.loads(mout.read_text(encoding="utf-8"))
            self.assertNotIn("A2-PERF-10", {f["rule"] for f in mrep["findings"]})

    def test_rewrite_a2_native_blocks_legacy_serial_shell_and_unprobed_waivers(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            legacy = root / "legacy_mod"
            common = root / "common"
            arch22 = root / "arch22"
            for d in (legacy, common, arch22):
                d.mkdir()
            (legacy / "serial_cube.h").write_text(
                textwrap.dedent("""\
                void mm_step() {
                    PipeBarrier<PIPE_M>();
                    Mmad(l0c, l0a, l0b, mp);
                }
            """),
                encoding="utf-8",
            )
            (common / "defs.h").write_text(
                "struct Tiling { int m; };\n", encoding="utf-8"
            )
            (arch22 / "wrapper.h").write_text(
                textwrap.dedent("""\
                #include "../common/defs.h"
                #include "../legacy_mod/serial_cube.h"
                void run() { mm_step(); }
            """),
                encoding="utf-8",
            )
            waiver = root / "w.json"
            waiver.write_text(
                json.dumps(
                    [
                        {"rule": "A2-PERF-11", "reason": "attempting to waive shell"},
                        {"rule": "A2-PERF-01", "reason": "no probe evidence"},
                    ]
                ),
                encoding="utf-8",
            )
            out_json = root / "rep.json"
            rc = perf_lint.main(
                [
                    "--root",
                    str(arch22),
                    "--arch-strategy",
                    "REWRITE_A2_NATIVE",
                    "--waivers",
                    str(waiver),
                    "--fail-on",
                    "high",
                    "--format",
                    "json",
                    "--out",
                    str(out_json),
                ]
            )
            self.assertEqual(rc, 1)
            rep = json.loads(out_json.read_text(encoding="utf-8"))
            rules = {f["rule"] for f in rep["findings"] if not f["waived"]}
            self.assertIn("A2-PERF-11", rules)

            (arch22 / "wrapper.h").write_text(
                '#include "../common/defs.h"\nvoid run() {}\n', encoding="utf-8"
            )
            out_ok = root / "rep_ok.json"
            rc_ok = perf_lint.main(
                [
                    "--root",
                    str(arch22),
                    "--arch-strategy",
                    "REWRITE_A2_NATIVE",
                    "--fail-on",
                    "high",
                    "--format",
                    "json",
                    "--out",
                    str(out_ok),
                ]
            )
            self.assertEqual(rc_ok, 0)

            (arch22 / "local_serial.h").write_text(
                "void f() { PipeBarrier<PIPE_M>(); Mmad(c, a, b, p); }\n",
                encoding="utf-8",
            )
            rc_nop = perf_lint.main(
                [
                    "--root",
                    str(arch22),
                    "--arch-strategy",
                    "REWRITE_A2_NATIVE",
                    "--waivers",
                    str(waiver),
                    "--fail-on",
                    "high",
                    "--format",
                    "json",
                    "--out",
                    str(root / "nop.json"),
                ]
            )
            self.assertEqual(rc_nop, 1)
            waiver_ok = root / "w_ok.json"
            waiver_ok.write_text(
                json.dumps(
                    [
                        {
                            "rule": "A2-PERF-01",
                            "reason": "verified small-tile hazard",
                            "probe_evidence": "probe_l0c.asc: +0.5%",
                        },
                    ]
                ),
                encoding="utf-8",
            )
            rc_wp = perf_lint.main(
                [
                    "--root",
                    str(arch22),
                    "--arch-strategy",
                    "REWRITE_A2_NATIVE",
                    "--waivers",
                    str(waiver_ok),
                    "--fail-on",
                    "high",
                    "--format",
                    "json",
                    "--out",
                    str(root / "wp.json"),
                ]
            )
            self.assertEqual(rc_wp, 0)

    def test_diagnose_profile_catches_low_mac_fixpipe_and_crushed_compute_bound(self):
        metrics = {
            "op_type": "TestOp",
            "task_type": "MIX_AIC",
            "sample_count": 3,
            "total_rows_seen": 4,
            "duration_us": 24000.0,
            "block_num": 20,
            "mix_block_num": 40,
            "aic_mac_ratio": 0.040,
            "aic_fixpipe_ratio": 0.171,
            "aic_mte1_ratio": 0.08,
            "aic_mte2_ratio": 0.12,
            "aic_scalar_ratio": 0.65,
            "aiv_vec_ratio": 0.14,
            "aiv_mte2_ratio": 0.327,
            "aiv_mte3_ratio": 0.193,
            "aiv_scalar_ratio": 0.445,
            "aic_work_max": 0.171,
            "aiv_work_max": 0.327,
            "work_max_pipe": 0.327,
            "aiv_dma_sum": 0.520,
            "fixpipe_to_mac_ratio": 4.26,
            "aiv_scalar_to_work_ratio": 1.36,
            "aic_scalar_to_work_ratio": 3.80,
            "aic_icache_miss_rate": 0.0,
            "aiv_icache_miss_rate": 0.0,
        }
        diag_c = diagnose_profile.diagnose_metrics(metrics, bound="compute")
        self.assertIn("FIXPIPE_DOMINATED_LOW_MAC", diag_c["p0_symptoms"])
        self.assertIn("CRUSHED_COMPUTE_UTILIZATION", diag_c["p0_symptoms"])
        self.assertIn("AIV_DMA_BOUND", diag_c["p1_symptoms"])
        self.assertEqual(diag_c["health_status"], "STRUCTURAL_GAP")

        mem_metrics = dict(
            metrics,
            aic_mac_ratio=0.09,
            aic_fixpipe_ratio=0.05,
            fixpipe_to_mac_ratio=0.55,
        )
        diag_m = diagnose_profile.diagnose_metrics(mem_metrics, bound="memory")
        self.assertNotIn("CRUSHED_COMPUTE_UTILIZATION", diag_m["p0_symptoms"])

    def test_prepare_perf_handoff_v2_propagates_strategy_bound_and_prompt(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            run = root / "run"
            run.mkdir()
            (run / "installed.json").write_text(
                json.dumps({"package_sha256": "f" * 64}), encoding="utf-8"
            )
            arch22 = root / "arch22"
            arch22.mkdir()
            (arch22 / "k.h").write_text(
                "void k(__gm__ uint8_t* workspace) { Fixpipe<float,float,CFG_ROW_MAJOR>(d,c,p); }\n",
                encoding="utf-8",
            )
            prof = write_csv(
                root / "op_summary.csv",
                [
                    {
                        "Op Name": "Op",
                        "OP Type": "Op",
                        "Task Type": "MIX_AIC",
                        "Task Duration(us)": "5000",
                        "Block Num": "20",
                        "Mix Block Num": "40",
                        "aic_mac_ratio": "0.08",
                        "aic_fixpipe_ratio": "0.10",
                        "aic_mte2_ratio": "0.35",
                        "aiv_vec_ratio": "0.20",
                        "aiv_mte2_ratio": "0.20",
                    },
                ],
            )
            rc = prepare_perf_handoff.main(
                [
                    "--run-dir",
                    str(run),
                    "--kernel-dir",
                    str(arch22),
                    "--profile",
                    str(prof),
                    "--arch-strategy",
                    "REWRITE_A2_NATIVE",
                    "--bound",
                    "compute",
                    "--build-cmd",
                    "bash build.sh",
                    "--fast-ab-cmd",
                    "python3 ab.py",
                ]
            )
            self.assertEqual(rc, 0)
            ho = json.loads((run / "perf_handoff.json").read_text(encoding="utf-8"))
            self.assertEqual(ho["schema_version"], 2)
            self.assertEqual(ho["arch_strategy"], "REWRITE_A2_NATIVE")
            self.assertEqual(ho["bound"], "compute")
            self.assertEqual(ho["static_lint"]["high"], 1)
            self.assertIn(
                "CRUSHED_COMPUTE_UTILIZATION", ho["profile_diagnosis"]["p0_symptoms"]
            )
            self.assertIn("run_in_background=false", ho["subagent_handoff_prompt"])

    def test_check_performance_static_lint_lock_and_stage5_closure(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)

            def save_f(name, obj):
                fp = root / name
                fp.write_text(json.dumps(obj), encoding="utf-8")
                return {
                    "file": name,
                    "sha256": hashlib.sha256(fp.read_bytes()).hexdigest(),
                }

            ev = save_f("spec_ev.txt", "spec")
            spec = save_f(
                "spec.json",
                {
                    "kind": "theoretical",
                    "arch": 2201,
                    "scope": "device",
                    "soc": "Ascend910B3",
                    "source": "test",
                    "evidence": ev,
                    "rates": {"cube:fp16": 10**12, "hbm:read": 10**11},
                },
            )
            iface = save_f("iface.json", "ok")
            ref_f = save_f("ref.py", "pass")
            cost_f = save_f("cost.json", "ok")
            eff_ev = save_f("eff.json", {"bound": 0.42})
            prof_ok = write_csv(
                root / "prof.csv",
                [
                    {
                        "Op Name": "Op",
                        "OP Type": "Op",
                        "Task Type": "MIX_AIC",
                        "Task Duration(us)": "5000",
                        "Block Num": "20",
                        "Mix Block Num": "40",
                        "aic_mac_ratio": "0.35",
                        "aic_fixpipe_ratio": "0.25",
                        "aic_mte2_ratio": "0.55",
                        "aiv_vec_ratio": "0.40",
                        "aiv_mte2_ratio": "0.20",
                    },
                ],
            )
            prof_ref = {
                "file": prof_ok.name,
                "sha256": hashlib.sha256(prof_ok.read_bytes()).hexdigest(),
            }

            def make_paired(fname, ih, mig_us):
                samples = [
                    {
                        "group": i // 2,
                        "role": ("torch", "migrated")[((i // 2) + i) % 2],
                        "us": 100.0
                        if ("torch", "migrated")[((i // 2) + i) % 2] == "torch"
                        else mig_us,
                    }
                    for i in range(20)
                ]
                return save_f(
                    fname,
                    {
                        "input_sha256": ih,
                        "device": "Ascend910B3",
                        "reference_sha256": ref_f["sha256"],
                        "ops": ["aten.mm.default", "aten.add.Tensor"],
                        "torch": "2.7",
                        "torch_npu": "2.7",
                        "samples": samples,
                    },
                )

            ih_s = hashlib.sha256(b"s").hexdigest()
            ih_l = hashlib.sha256(b"l").hexdigest()
            plan_hash = hashlib.sha256(b"plan").hexdigest()
            pkg_hash = hashlib.sha256(b"pkg").hexdigest()
            plan = {
                "mode": "full",
                "performance": True,
                "cases": [
                    {
                        "id": "p_s",
                        "groups": ["performance"],
                        "seed": 1,
                        "inputs": {"S1": 1024},
                    },
                    {
                        "id": "p_l",
                        "groups": ["performance"],
                        "seed": 2,
                        "inputs": {"S1": 16384},
                    },
                ],
                "benchmark": {
                    "mode": "torch",
                    "operator": "Op",
                    "target": spec,
                    "interface_review": iface,
                    "reference": ref_f,
                    "torch": "2.7",
                    "torch_npu": "2.7",
                    "cases": {
                        "p_s": {
                            "input_sha256": ih_s,
                            "ops": ["aten.mm.default", "aten.add.Tensor"],
                            "cost_evidence": cost_f,
                            "scale_regime": "short",
                            "useful_flops": 4 * 10**6,
                            "engine": "cube:fp16",
                            "hbm_bytes": 10**5,
                            "bandwidth": "hbm:read",
                            "min_efficiency": Decimal("0.40"),
                            "efficiency_basis": "test",
                            "efficiency_evidence": eff_ev,
                        },
                        "p_l": {
                            "input_sha256": ih_l,
                            "ops": ["aten.mm.default", "aten.add.Tensor"],
                            "cost_evidence": cost_f,
                            "scale_regime": "long",
                            "useful_flops": 5 * 10**6,
                            "engine": "cube:fp16",
                            "hbm_bytes": 10**5,
                            "bandwidth": "hbm:read",
                            "min_efficiency": Decimal("0.45"),
                            "efficiency_basis": "test",
                            "efficiency_evidence": eff_ev,
                        },
                    },
                },
            }
            report = {
                "mode": "torch",
                "operator": "Op",
                "soc": "Ascend910B3",
                "cann": "9.3",
                "driver": "26.1",
                "plan_sha256": plan_hash,
                "package_sha256": pkg_hash,
                "functional_gaps": [],
                "unresolved_failures": [],
                "cases": {
                    "p_s": {
                        "input_sha256": ih_s,
                        "reference_input_sha256": ih_s,
                        "reference_correct": True,
                        "candidate_correct": True,
                        "profile": prof_ref,
                        "paired": make_paired("ps.json", ih_s, 10.0),
                    },
                    "p_l": {
                        "input_sha256": ih_l,
                        "reference_input_sha256": ih_l,
                        "reference_correct": True,
                        "candidate_correct": True,
                        "profile": prof_ref,
                        "paired": make_paired("pl.json", ih_l, 10.0),
                    },
                },
            }
            (root / "perf_handoff.json").write_text(
                json.dumps(
                    {
                        "static_lint": {
                            "high": 1,
                            "findings": [
                                {
                                    "rule": "A2-PERF-10",
                                    "severity": "high",
                                    "waived": False,
                                }
                            ],
                        },
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(
                ValueError, "unwaived high static anti-patterns"
            ):
                check_performance.evaluate(root, plan, plan_hash, pkg_hash, report)

            (root / "perf_handoff.json").unlink()
            plan["benchmark"]["cases"]["p_l"]["min_efficiency"] = Decimal("0.80")
            res_open = check_performance.evaluate(
                root, plan, plan_hash, pkg_hash, report
            )
            self.assertEqual(res_open["target"], "not-met")
            self.assertEqual(
                res_open["stage5_closure"]["status"], "OPEN_OPTIMIZATION_REQUIRED"
            )
            self.assertIn(
                "run_in_background=false", res_open["stage5_closure"]["action_required"]
            )

            (root / "perf_handoff.json").write_text(
                json.dumps({"static_lint": {"high": 0, "findings": []}}),
                encoding="utf-8",
            )
            # Paper-only / read-only review subagent with after_us=None MUST NOT close Stage 5
            (root / "optimization_evidence.json").write_text(
                json.dumps(
                    {
                        "subagent_handoff_executed": True,
                        "rounds": [
                            {
                                "tier": "structural_pivot",
                                "before_us": {"p_l": 100.0},
                                "after_us": None,
                            },
                            {
                                "tier": "structural_pivot",
                                "before_us": 100.0,
                                "after_us": 70.0,
                                "decision": "proposed",
                            },
                        ],
                    }
                ),
                encoding="utf-8",
            )
            res_paper = check_performance.evaluate(
                root, plan, plan_hash, pkg_hash, report
            )
            self.assertEqual(
                res_paper["stage5_closure"]["status"], "OPEN_OPTIMIZATION_REQUIRED"
            )
            self.assertEqual(res_paper["stage5_closure"]["optimization_rounds"], 0)
            self.assertEqual(res_paper["stage5_closure"]["proposed_only_rounds"], 2)

            # Real measured code-editing round closes Stage 5
            (root / "optimization_evidence.json").write_text(
                json.dumps(
                    {
                        "subagent_handoff_executed": True,
                        "rounds": [
                            {
                                "tier": "structural_pivot",
                                "before_us": 100.0,
                                "after_us": 75.0,
                                "gain_pct": 25.0,
                                "decision": "kept",
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            res_closed = check_performance.evaluate(
                root, plan, plan_hash, pkg_hash, report
            )
            self.assertEqual(res_closed["target"], "not-met")
            self.assertEqual(res_closed["stage5_closure"]["status"], "CLOSED")
            self.assertEqual(res_closed["stage5_closure"]["optimization_rounds"], 1)
            self.assertEqual(res_closed["stage5_closure"]["proposed_only_rounds"], 0)

    def test_check_cases_enforces_nonaligned_tail_coverage(self):
        plan = self._base_plan(include_det_perf=False)
        for c in plan["cases"]:
            c["inputs"].pop("deterministic", None)
            c["inputs"]["K"] = 256
        plan["coverage"] = [{"axis": "K", "period": 128, "cuts": [128]}]
        for k_val in range(1, 130):
            if k_val not in {c["inputs"]["K"] for c in plan["cases"]}:
                plan["cases"].append(
                    {
                        "id": f"m_k{k_val}",
                        "groups": ["matrix"],
                        "seed": 1,
                        "inputs": {"S1": 64, "S2": 64, "K": k_val},
                        "outputs": list(plan["outputs"]),
                    }
                )
        perf_specs = [
            ("p_s1", 2048, 4096, 128),
            ("p_s2", 4096, 8192, 256),
            ("p_l1", 8192, 32768, 128),
            ("p_l2", 8192, 65536, 256),
        ]
        plan["cases"] = [c for c in plan["cases"] if "performance" not in c["groups"]]
        for pid, s1, s2, kv in perf_specs:
            plan["cases"].append(
                {
                    "id": pid,
                    "groups": ["performance"],
                    "seed": 1,
                    "inputs": {"S1": s1, "S2": s2, "K": kv},
                    "outputs": list(plan["outputs"]),
                }
            )
        plan["scale_coverage"] = {
            "axes": ["S1", "S2"],
            "short_max": 8192,
            "long_min": 8192,
            "long_max": 262144,
            "min_short_cases": 2,
            "min_long_cases": 2,
            "groups": ["performance"],
        }
        with self.assertRaisesRegex(ValueError, "non-aligned tail case"):
            check_cases.validate(plan)
        plan["cases"][-1]["inputs"]["K"] = 260
        check_cases.validate(plan)
        plan["scale_coverage"]["tail_alignment"] = {"axis": "S1", "align": 128}
        with self.assertRaisesRegex(ValueError, "non-aligned tail case"):
            check_cases.validate(plan)
        plan["scale_coverage"]["no_nonaligned_tail_reason"] = (
            "contract requires S1 % 128 == 0"
        )
        check_cases.validate(plan)

    def test_scanner_catches_helper_pipe_m_serial_mte2_mte1_bfs_and_relocated_legacy(
        self,
    ):
        with tempfile.TemporaryDirectory() as td:
            op_k = Path(td) / "op_kernel"
            arch22 = op_k / "arch22"
            basic = arch22 / "basic_modules"
            basic.mkdir(parents=True)
            # Helper-wrapped PipeBarrier<PIPE_M> far from Mmad + back-to-back MTE2_MTE1 / M_FIX serialization
            filler = "\n".join([f"// pad line {i}" for i in range(90)])
            reloc_hdr = basic / "legacy_matmul.h"
            reloc_hdr.write_text(
                "__aicore__ inline void WaitAcc() { PipeBarrier<PIPE_M>(); }\n"
                + filler
                + "\n__aicore__ inline void RunMm() {\n"
                + "  SetFlag<HardEvent::MTE2_MTE1>(ev0);\n"
                + "  WaitFlag<HardEvent::MTE2_MTE1>(ev0);\n"
                + "  LoadData(l0a, l1a, pa);\n"
                + "  Mmad(l0c, l0a, l0b, mp);\n"
                + "  SetFlag<HardEvent::M_FIX>(ev1);\n"
                + "  WaitFlag<HardEvent::M_FIX>(ev1);\n"
                + "  Fixpipe<float, float>(gm, l0c, fp);\n"
                + "}\n",
                encoding="utf-8",
            )
            _, findings = perf_lint.scan_directory(
                arch22, arch_strategy="REWRITE_A2_NATIVE"
            )
            rules = [f["rule"] for f in findings]
            self.assertGreaterEqual(rules.count("A2-PERF-01"), 2)
            self.assertIn("A2-PERF-11", rules)
            # A2-PERF-11 remains non-waivable even with probe_evidence
            waivers = [
                {
                    "rule": "A2-PERF-11",
                    "file": "",
                    "reason": "attempt",
                    "probe_evidence": "p.asc",
                }
            ]
            _, f_w = perf_lint.scan_directory(
                arch22, waivers=waivers, arch_strategy="REWRITE_A2_NATIVE"
            )
            self.assertTrue(
                any(f["rule"] == "A2-PERF-11" and not f["waived"] for f in f_w)
            )

            # Clean pipelined kernel (producer SetFlag<MTE2_MTE1> separated from WaitFlag<MTE2_MTE1>,
            # MTE1_M pair before Mmad, M_FIX separated from WaitFlag) has ZERO A2-PERF-01 / A2-PERF-11 false positives
            clean_dir = Path(td) / "clean_op" / "op_kernel" / "arch22"
            clean_dir.mkdir(parents=True)
            (clean_dir / "fast_a2.h").write_text(
                "__aicore__ inline void Prefetch(int s) {\n"
                "  DataCopy(l1[s], gm, p); SetFlag<HardEvent::MTE2_MTE1>(ev[s]);\n"
                "}\n"
                "__aicore__ inline void Compute(int s) {\n"
                "  WaitFlag<HardEvent::MTE2_MTE1>(ev[s]);\n"
                "  for (int ks = 0; ks < 4; ++ks) {\n"
                "    LoadData(l0a, l1[s], pa);\n"
                "    SetFlag<HardEvent::MTE1_M>(em[ks&1]);\n"
                "    WaitFlag<HardEvent::MTE1_M>(em[ks&1]);\n"
                "    Mmad(l0c, l0a, l0b, mp);\n"
                "    if (ks == 3) { SetFlag<HardEvent::M_FIX>(ef); }\n"
                "  }\n"
                "  WaitFlag<HardEvent::M_FIX>(ef);\n"
                "  Fixpipe<half, float>(dst, l0c, fp);\n"
                "}\n",
                encoding="utf-8",
            )
            _, clean_f = perf_lint.scan_directory(
                clean_dir, arch_strategy="REWRITE_A2_NATIVE"
            )
            self.assertFalse(
                any(f["rule"] in ("A2-PERF-01", "A2-PERF-11") for f in clean_f)
            )

            # Multi-hop BFS (3 hops) parent include catches A2-PERF-11
            hop_root = Path(td) / "hop_op" / "op_kernel"
            (hop_root / "arch22").mkdir(parents=True)
            (hop_root / "shared" / "sub").mkdir(parents=True)
            (hop_root / "shared" / "sub" / "leaf.h").write_text(
                "void mm() { PipeBarrier<PIPE_M>(); Mmad(c, a, b, p); }\n",
                encoding="utf-8",
            )
            (hop_root / "shared" / "mid.h").write_text(
                '#include "sub/leaf.h"\n', encoding="utf-8"
            )
            (hop_root / "shared" / "entry.h").write_text(
                '#include "mid.h"\n', encoding="utf-8"
            )
            (hop_root / "arch22" / "wrapper.h").write_text(
                '#include "../shared/entry.h"\n', encoding="utf-8"
            )
            _, hop_f = perf_lint.scan_directory(
                hop_root / "arch22", arch_strategy="REWRITE_A2_NATIVE"
            )
            self.assertTrue(any(f["rule"] == "A2-PERF-11" for f in hop_f))

    def test_check_cases_blocks_shared_row_index_and_coarse_granularity_overfitting(
        self,
    ):
        plan = self._base_plan(include_det_perf=False)
        for c in plan["cases"]:
            c["inputs"].pop("deterministic", None)
            c["inputs"]["sparse_block_size"] = 1
            c["inputs"]["index_style"] = "per_row_random"
        for c in plan["cases"]:
            if "performance" in c["groups"]:
                c["inputs"]["index_style"] = "random_batch"
                c["inputs"]["sparse_block_size"] = 128
        with self.assertRaisesRegex(ValueError, "degenerate/shared-row index_style"):
            check_cases.validate(plan)

        # Fixing index_style to per_row_random still catches coarse-only sparse_block_size=128 when matrix supports 1
        for c in plan["cases"]:
            if "performance" in c["groups"]:
                c["inputs"]["index_style"] = "per_row_random"
        with self.assertRaisesRegex(ValueError, "coarse sparse_block_size"):
            check_cases.validate(plan)

        # Including >= 1 fine-granularity (sparse_block_size=1) perf case passes
        perf_only = [c for c in plan["cases"] if "performance" in c["groups"]]
        perf_only[0]["inputs"]["sparse_block_size"] = 1
        check_cases.validate(plan)

    def test_check_cases_tail_alignment_cuts_and_default_mod64_fallback(self):
        plan = self._base_plan(include_det_perf=False)
        for c in plan["cases"]:
            c["inputs"].pop("deterministic", None)
            c["inputs"].setdefault("S2", 64)
        for idx, s2v in enumerate((63, 64, 65)):
            plan["cases"].append(
                {
                    "id": f"m_s2_{idx}",
                    "groups": ["matrix"],
                    "seed": 1,
                    "inputs": {"S1": 64, "S2": s2v},
                    "outputs": list(plan["outputs"]),
                }
            )
        plan["cases"] = [c for c in plan["cases"] if "performance" not in c["groups"]]
        for pid, s1, s2 in [
            ("p_s1", 512, 2048),
            ("p_s2", 1024, 4096),
            ("p_l1", 8192, 8192),
            ("p_l2", 8192, 32768),
        ]:
            plan["cases"].append(
                {
                    "id": pid,
                    "groups": ["performance"],
                    "seed": 1,
                    "inputs": {"S1": s1, "S2": s2},
                    "outputs": list(plan["outputs"]),
                }
            )
        plan["scale_coverage"] = {
            "axes": ["S1", "S2"],
            "short_max": 8192,
            "long_min": 8192,
            "long_max": 262144,
            "min_short_cases": 2,
            "min_long_cases": 2,
            "groups": ["performance"],
        }
        # 1) cuts=[64] without period must still block all-aligned perf cases
        plan["coverage"] = [{"axis": "S2", "cuts": [64]}]
        with self.assertRaisesRegex(ValueError, "non-aligned tail case"):
            check_cases.validate(plan)
        # 2) Even with empty coverage, default mod-64 fallback blocks all-power-of-two perf suite
        plan["coverage"] = []
        with self.assertRaisesRegex(ValueError, "aligned to 64"):
            check_cases.validate(plan)
        # 3) Making one perf case non-aligned passes
        plan["cases"][-1]["inputs"]["S2"] = 32769
        check_cases.validate(plan)

    def test_incremental_cache_probe_resolves_scripts_dir(self):
        probe_sh = SCRIPTS.parent / "references/probes/incremental_cache_probe.sh"
        probe_text = probe_sh.read_text(encoding="utf-8")
        self.assertIn("$SCRIPT_DIR/../../scripts", probe_text)
        self.assertTrue(
            (probe_sh.parent / "../../scripts/build_target.sh").resolve().is_file()
        )

    def test_scanner_handles_cpp14_digit_separators_and_u8_char_literals(self):
        with tempfile.TemporaryDirectory() as td:
            kdir = Path(td)
            (kdir / "digit_sep.h").write_text(
                """
                #include "kernel_operator.h"
                constexpr int kTile = 1'024;
                constexpr uint32_t kMask = 0xdead'beef;
                constexpr char c = u8'a';
                void Run() {
                    for (int i = 0; i < kTile; ++i) {
                        AscendC::PipeBarrier<PIPE_S>();
                    }
                }
                """,
                encoding="utf-8",
            )
            findings = perf_lint.scan_file(kdir / "digit_sep.h", "digit_sep.h")
            rules = {f["rule"] for f in findings}
            self.assertIn("A2-PERF-08", rules)

    def test_diagnose_profile_skips_pipe_rules_without_pmu_cols_and_accepts_decimal_ws(
        self,
    ):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "op_summary_0.csv"
            p.write_text(
                "Op Name,OP Type,Task Type,Task Duration(us),Block Num\n"
                "MyOp,MyOp,MIX_AIC,250.0,20\n"
                "MyOp,MyOp,MIX_AIC,248.0,20\n"
                "MyOp,MyOp,MIX_AIC,249.0,20\n",
                encoding="utf-8",
            )
            m = diagnose_profile.load_steady_metrics(p)
            self.assertFalse(m["has_pipe_metrics"])
            d = diagnose_profile.diagnose_metrics(
                m, workspace_bytes=Decimal("2.56E+8"), bound="compute"
            )
            self.assertFalse(d["has_pipe_metrics"])
            self.assertNotIn("SEVERE_PIPELINE_BUBBLE", d["p0_symptoms"])
            self.assertNotIn("CRUSHED_COMPUTE_UTILIZATION", d["p0_symptoms"])
            self.assertIn("L2_WORKSPACE_OVERFLOW", d["p0_symptoms"])
            info_codes = [s["code"] for s in d["symptoms"] if s["severity"] == "INFO"]
            self.assertIn("MISSING_PIPE_UTILIZATION_METRICS", info_codes)

    def test_diagnose_profile_partial_na_pipe_cols_no_false_p0(self):
        # MIX_AIC CSV with aic_mac_ratio=N/A alongside populated aic_fixpipe_ratio and aiv_vec_ratio
        # must NOT fall back aic_mac_ratio to 0.0 and false-flag FIXPIPE_DOMINATED_LOW_MAC / CRUSHED_COMPUTE
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "op_summary_partial_na.csv"
            p.write_text(
                "Op Name,OP Type,Task Type,Task Duration(us),Block Num,"
                "aic_mac_ratio,aic_fixpipe_ratio,aiv_vec_ratio\n"
                "MyOp,MyOp,MIX_AIC,250.0,20,N/A,0.30,0.45\n"
                "MyOp,MyOp,MIX_AIC,248.0,20,N/A,0.30,0.45\n"
                "MyOp,MyOp,MIX_AIC,249.0,20,N/A,0.30,0.45\n",
                encoding="utf-8",
            )
            m = diagnose_profile.load_steady_metrics(p)
            self.assertTrue(m["has_pipe_metrics"])
            self.assertNotIn("aic_mac_ratio", m["present_pipe_keys"])
            self.assertIn("aic_fixpipe_ratio", m["present_pipe_keys"])
            self.assertIn("aiv_vec_ratio", m["present_pipe_keys"])
            d = diagnose_profile.diagnose_metrics(m, bound="compute")
            self.assertEqual(d["p0_symptoms"], [])
            self.assertEqual(d["health_status"], "HEALTHY")
            info_codes = [s["code"] for s in d["symptoms"] if s["severity"] == "INFO"]
            self.assertIn("PARTIAL_PIPE_UTILIZATION_METRICS", info_codes)


if __name__ == "__main__":
    unittest.main()
