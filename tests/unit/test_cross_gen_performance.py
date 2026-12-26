# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


import csv
from decimal import Decimal
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

ROUTE = (
    Path(__file__).resolve().parents[2]
    / "ops/ascendc-cross-gen-migration/routes/3510-to-2201"
)
sys.path.insert(0, str(ROUTE / "scripts"))
try:
    import check_performance as perf
    import check_artifacts
    import cycle
    import torch_reference
finally:
    sys.path.pop(0)


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


class PerformanceTests(unittest.TestCase):
    """Synthetic capacities and durations only. No device specifications are implied."""

    def save(self, name, value):
        path = self.root / name
        path.write_text(json.dumps(value))
        return {"file": name, "sha256": check_artifacts.digest(path)}

    def spec(self, arch):
        return self.save(
            f"spec-{arch}.json",
            dict(
                kind="theoretical",
                arch=arch,
                scope="device",
                soc="Ascend910B3" if arch == 2201 else "test-3510",
                source="fixture",
                evidence=self.save(f"source-{arch}.json", arch),
                rates={
                    "cube:fp16": 10**12 if arch == 2201 else 4 * 10**12,
                    "hbm:read": 10**11 if arch == 2201 else 2 * 10**11,
                },
            ),
        )

    def trace(self, name, us):
        path = self.root / f"{name}.csv"
        with path.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "Stream ID",
                    "Op Name",
                    "Device_id",
                    "Task Start Time(us)",
                    "Task Duration(us)",
                ]
            )
            for i in range(20):
                writer.writerow([2, name, 0, 200 * (i + 1), us if i % 2 else 90])
        return dict(
            file=path.name, sha256=check_artifacts.digest(path), op=name, device=0
        )

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.package = digest("package")
        self.stamp = digest("plan")
        self.case = dict(input_sha256=digest("inputs"))
        self.cfg = dict(
            mode="a5",
            operator="test",
            target=self.spec(2201),
            cases={"x": self.case},
            interface_review=self.save("interface.json", "coverage"),
            source=self.spec(3510),
            source_sha256=digest("code"),
            a5_package_sha256=digest("source"),
        )
        self.plan = dict(
            mode="full",
            performance=True,
            benchmark=self.cfg,
            cases=[dict(id="x", groups=["performance"])],
        )
        self.case.update(
            analysis=self.save("analysis.json", "path"),
            a5_task="source",
            migrated_task="target",
            phases=[dict(bound="hbm:read", start_us=0, end_us=5, basis="trace")],
        )
        self.e = dict(
            input_sha256=digest("inputs"),
            reference_input_sha256=digest("inputs"),
            candidate_correct=True,
            reference_correct=True,
            profile=self.save("trace.json", "profile"),
            a5=self.trace("source", 5),
            migrated=self.trace("target", 10),
        )
        self.report = dict(
            mode="a5",
            soc="Ascend910B3",
            a5_soc="test-3510",
            driver="test",
            cann="test",
            operator="test",
            a5_driver="test",
            a5_cann="test",
            source_sha256=digest("code"),
            a5_package_sha256=digest("source"),
            plan_sha256=self.stamp,
            package_sha256=self.package,
            cases={"x": self.e},
            unresolved_failures=[],
            functional_gaps=[],
        )

    def result(self):
        return perf.evaluate(
            self.root, self.plan, self.stamp, self.package, self.report
        )

    def _paired(self, name, input_hash, ops, base_us=12, mig_us=10):
        samples = [
            dict(group=i // 2, role=role, us=base_us if role == "torch" else mig_us)
            for i, role in enumerate(["torch", "migrated", "migrated", "torch"] * 5)
        ]
        rec = dict(
            samples=samples,
            device="Ascend910B3",
            torch="test",
            torch_npu="test",
            ops=ops,
            input_sha256=input_hash,
            reference_sha256=self.cfg["reference"]["sha256"],
        )
        return rec, self.save(name, rec)

    def torch_mode(self):
        ops = ["aten.mm.default", "aten.add.Tensor"]
        self.cfg.update(
            mode="torch",
            torch="test",
            torch_npu="test",
            reference=self.save("reference.py", "test"),
        )
        self.case.update(
            scale_regime="short",
            engine="cube:fp16",
            useful_flops=5 * 10**6,
            bandwidth="hbm:read",
            hbm_bytes=2 * 10**5,
            cost_evidence=self.save("cost-short.json", "short model"),
            ops=ops,
        )
        long_hash = digest("inputs-long")
        self.long_case = dict(
            input_sha256=long_hash,
            scale_regime="long",
            engine="cube:fp16",
            useful_flops=8 * 10**6,
            bandwidth="hbm:read",
            hbm_bytes=4 * 10**5,
            cost_evidence=self.save("cost-long.json", "long model"),
            ops=ops,
        )
        self.cfg["cases"] = {"x": self.case, "y": self.long_case}
        self.plan["cases"] = [
            dict(id="x", groups=["performance"]),
            dict(id="y", groups=["performance"]),
        ]
        self.report["mode"] = "torch"
        self.rec, self.e["paired"] = self._paired(
            "paired-short.json", digest("inputs"), ops
        )
        self.long_rec, long_paired = self._paired("paired-long.json", long_hash, ops)
        self.long_e = dict(
            input_sha256=long_hash,
            reference_input_sha256=long_hash,
            candidate_correct=True,
            reference_correct=True,
            profile=self.save("trace-long.json", "profile-long"),
            paired=long_paired,
        )
        self.report["cases"] = {"x": self.e, "y": self.long_e}

    def test_resource_specific_and_boundary(self):
        self.assertEqual(self.result()["target"], "met")
        self.e["migrated"] = self.trace("target", "10.000000000000000001")
        self.assertEqual(self.result()["target"], "not-met")
        self.case["phases"][0]["bound"] = "cube:fp16"
        self.assertEqual(self.result()["cases"][0]["minimum"], 0.25)
        self.assertEqual(self.result()["target"], "met")

    def test_critical_path(self):
        self.case["phases"].append(
            dict(start_us=5, end_us=10, bound="cube:fp16", basis="other")
        )
        self.assertAlmostEqual(self.result()["cases"][0]["minimum"], 1 / 3)
        for start in (0, 4, 6):
            self.case["phases"][1]["start_us"] = start
            with self.assertRaisesRegex(ValueError, "gap or overlap"):
                self.result()
        self.case["phases"][1].update(start_us=5, bound="control:wait")
        with self.assertRaisesRegex(ValueError, "unresolved"):
            self.result()

    def test_torch_unified_roofline_thresholds_and_speedup_reference(self):
        self.torch_mode()
        res = self.result()
        self.assertEqual(res["target"], "met")
        by_id = {c["id"]: c for c in res["cases"]}
        self.assertEqual(by_id["x"]["bound"], "compute")
        self.assertAlmostEqual(by_id["x"]["efficiency"], 0.50)
        self.assertAlmostEqual(by_id["x"]["min_efficiency"], 0.50)
        self.assertAlmostEqual(by_id["y"]["efficiency"], 0.80)
        self.assertAlmostEqual(by_id["y"]["min_efficiency"], 0.80)
        self.assertAlmostEqual(by_id["y"]["speedup"], 1.20)
        # Inclusive boundary on long (80%) and short (50%)
        self.long_case["useful_flops"] -= 1
        self.assertEqual(self.result()["target"], "not-met")
        self.long_case["useful_flops"] += 1
        self.case["useful_flops"] -= 1
        self.assertEqual(self.result()["target"], "not-met")
        self.case["useful_flops"] += 1
        # Speedup is reference-only and does NOT gate pass/fail even if < 1.0
        _, self.e["paired"] = self._paired(
            "paired-short-slowref.json",
            digest("inputs"),
            self.case["ops"],
            base_us=5,
            mig_us=10,
        )
        res = self.result()
        self.assertEqual(res["target"], "met")
        self.assertAlmostEqual({c["id"]: c for c in res["cases"]}["x"]["speedup"], 0.50)

    def test_torch_memory_bound_zero_flops_and_physical_guards(self):
        self.torch_mode()
        # Zero-FLOP pure memory-bound long case: default floor is 0.70 (910B3 STREAM ~77.8%)
        self.long_case.pop("engine")
        self.long_case.update(useful_flops=0, hbm_bytes=7 * 10**5)
        res = self.result()
        self.assertEqual(res["target"], "met")
        long_v = {c["id"]: c for c in res["cases"]}["y"]
        self.assertEqual(long_v["bound"], "memory")
        self.assertAlmostEqual(long_v["default_min_efficiency"], 0.70)
        self.assertAlmostEqual(long_v["efficiency"], 0.70)
        self.assertNotIn("mfu", long_v)
        # Inclusive boundary on memory-bound long default (70%)
        self.long_case["hbm_bytes"] = 699_999
        self.assertEqual(self.result()["target"], "not-met")
        self.long_case["hbm_bytes"] = 8 * 10**5
        # Low-FLOP memory-bound case: T_compute=1us < T_memory=8us -> bound="memory", eff=0.80 -> met
        self.long_case.update(
            engine="cube:fp16", useful_flops=10**6, hbm_bytes=8 * 10**5
        )
        res = self.result()
        self.assertEqual(res["target"], "met")
        long_v = {c["id"]: c for c in res["cases"]}["y"]
        self.assertEqual(long_v["bound"], "memory")
        self.assertAlmostEqual(long_v["mfu"], 0.10)
        self.assertAlmostEqual(long_v["efficiency"], 0.80)
        # L2-resident inflation / inflated hbm_bytes -> blocked
        self.long_case["hbm_bytes"] = 1_100_000
        with self.assertRaisesRegex(ValueError, "exceeds theoretical peak"):
            self.result()
        self.long_case["hbm_bytes"] = 4 * 10**5
        # MFU > 1 -> blocked
        self.long_case["useful_flops"] = 11 * 10**6
        with self.assertRaisesRegex(ValueError, "MFU exceeds 1"):
            self.result()

    def test_reject_bad_measurements(self):
        for field, bad in (
            ("soc", "unknown"),
            ("mode", "torch"),
            ("plan_sha256", digest("x")),
            ("functional_gaps", ["uncovered"]),
            ("unresolved_failures", ["intermittent"]),
            ("source_sha256", digest("old")),
            ("cases", {}),
        ):
            with (
                self.subTest(field=field),
                patch.dict(self.report, {field: bad}),
                self.assertRaises(ValueError),
            ):
                self.result()
        with (
            patch.dict(self.e, {"reference_input_sha256": digest("changed")}),
            self.assertRaises(ValueError),
        ):
            self.result()
        with patch.dict(self.e["a5"], {"op": "wrong"}), self.assertRaises(ValueError):
            self.result()
        (self.root / "target.csv").write_text("tamper")
        with self.assertRaisesRegex(ValueError, "changed evidence"):
            self.result()

    def test_torch_rejects_wrong_hardware_even_with_2201_in_spec(self):
        self.torch_mode()
        for sku in (
            "Ascend950PR",
            "Ascend910_93",
            "Ascend910B",
            "Ascend910B3-other",
            "test-2201",
        ):
            spec = perf.read(self.root / "spec-2201.json")
            spec["soc"] = self.report["soc"] = self.rec["device"] = self.long_rec[
                "device"
            ] = sku
            self.cfg["target"] = self.save("spec-2201.json", spec)
            self.e["paired"] = self.save("paired-short.json", self.rec)
            self.long_e["paired"] = self.save("paired-long.json", self.long_rec)
            with self.subTest(sku=sku), self.assertRaisesRegex(ValueError, "910B SKU"):
                self.result()

    def test_torch_precheck_looks_at_physical_device(self):
        npu = Mock()
        npu.current_device.return_value = 0
        npu.device_count.return_value = 1
        npu.get_device_name.return_value = "Ascend910B3"
        with (
            patch.dict("os.environ", {"ASCEND_RT_VISIBLE_DEVICES": "2"}),
            patch.object(torch_reference.subprocess, "check_output") as query,
        ):
            query.return_value = "| 2    910B3      | OK |"
            self.assertEqual(torch_reference.verify_device(npu), "Ascend910B3")
            for wrong in (
                "| 2  910B2  OK |",
                "| 2  950PR  OK |",
                "| 3  910B3  OK |",
                "| 2  910B3  Alarm |",
            ):
                query.return_value = wrong
                with self.assertRaises(ValueError):
                    torch_reference.verify_device(npu)
            npu.get_device_name.return_value = "Ascend950PR"
            query.reset_mock()
            with self.assertRaises(ValueError):
                torch_reference.verify_device(npu)
            query.assert_not_called()

    def test_torch_frozen_reference_and_samples(self):
        self.torch_mode()
        for field, wrong in (
            ("reference_sha256", digest("old")),
            ("device", "test-3510"),
            ("torch", "other"),
            ("ops", ["aten.relu.default"]),
            ("samples", self.rec["samples"][:-1]),
            ("samples", self.rec["samples"][::-1][1:] + self.rec["samples"][:1]),
        ):
            self.e["paired"] = self.save(
                "paired.json", dict(self.rec, **{field: wrong})
            )
            with self.assertRaises(ValueError):
                self.result()

    def test_guarded_command_and_stale_measurement(self):
        self.save("installed.json", dict(package_sha256=self.package))
        self.save("build.json", dict(sha256=self.package))
        self.report["plan_sha256"] = self.save("plan.json", self.plan)["sha256"]
        audit = {"plan_sha256": self.report["plan_sha256"]}
        command = ["check_performance.py", str(self.root)]

        def _save_meas(*a, **kw):
            return self.save("measurements.json", self.report)

        p_run = patch.object(cycle.subprocess, "run", side_effect=_save_meas)
        p_time = patch.object(cycle.time, "time_ns", return_value=1)
        with (
            patch.object(cycle, "protect", return_value=audit),
            patch.object(sys, "argv", command),
            patch("builtins.print"),
        ):
            with p_run, p_time:
                cycle.timed(self.root, ["collect"], 2)
            self.assertEqual(perf.main(), 0)
            self.save("measurements.json", dict(self.report, driver="other"))
            self.assertEqual(perf.main(), 2)

    def test_missing_and_invalid_data(self):
        for item in (True, 0, -1, Decimal("NaN"), Decimal("Infinity"), "2"):
            with self.assertRaises(ValueError):
                perf.positive(item)
        self.assertEqual(perf.positive(Decimal("0.1")), Fraction(1, 10))
        (self.root / "duplicate.json").write_text('{"x":1,"x":2}')
        with self.assertRaises(ValueError):
            perf.read(self.root / "duplicate.json")

    def test_torch_mandatory_short_and_long_coverage(self):
        self.torch_mode()
        # Only short cases (missing long) -> blocked
        self.long_case["scale_regime"] = "short"
        with self.assertRaisesRegex(ValueError, "missing long-sequence"):
            self.result()
        # tiny_or_decode cannot substitute for long
        self.long_case["scale_regime"] = "tiny_or_decode"
        with self.assertRaisesRegex(ValueError, "missing long-sequence"):
            self.result()
        # tiny_or_decode cannot substitute for short either
        self.long_case["scale_regime"] = "long"
        self.case["scale_regime"] = "tiny_or_decode"
        with self.assertRaisesRegex(ValueError, "missing short-sequence"):
            self.result()
        # Documented reason unblocks when contract genuinely omits a regime
        self.cfg["no_short_sequence_reason"] = "fixture documents contract restriction"
        self.assertEqual(self.result()["target"], "met")
        self.cfg.pop("no_short_sequence_reason")
        # Invalid scale_regime -> blocked
        self.case["scale_regime"] = "huge"
        with self.assertRaisesRegex(ValueError, "scale_regime"):
            self.result()

    def test_torch_evidence_based_efficiency_adjustment(self):
        self.torch_mode()
        # Lower long efficiency from 0.80 to 0.65 (useful_flops=6.5e6 -> eff=0.65)
        self.long_case.update(useful_flops=6_500_000, min_efficiency=Decimal("0.65"))
        # Blocked without efficiency_basis
        with self.assertRaisesRegex(ValueError, "missing efficiency_basis"):
            self.result()
        # Blocked without efficiency_evidence file reference
        self.long_case["efficiency_basis"] = (
            "msprof shows 22% non-overlapping vector/HBM STREAM ceiling"
        )
        with self.assertRaisesRegex(ValueError, "missing efficiency_evidence"):
            self.result()
        # Passes when both basis and verified evidence file are provided
        self.long_case["efficiency_evidence"] = self.save(
            "eff-evidence.json", {"stream_ratio": 0.778}
        )
        res = self.result()
        self.assertEqual(res["target"], "met")
        long_v = {c["id"]: c for c in res["cases"]}["y"]
        self.assertAlmostEqual(long_v["min_efficiency"], 0.65)
        self.assertAlmostEqual(long_v["default_min_efficiency"], 0.80)
        self.assertIn("efficiency_basis", long_v)
        # Below adjusted floor -> not-met
        self.long_case["useful_flops"] = 6_499_999
        self.assertEqual(self.result()["target"], "not-met")
        self.long_case["useful_flops"] = 6_500_000
        # Tampering efficiency_evidence file -> blocked
        (self.root / "eff-evidence.json").write_text("tampered")
        with self.assertRaisesRegex(ValueError, "changed evidence"):
            self.result()
        # Raising min_efficiency above default (0.85 > 0.80) requires no downward justification
        self.long_case.pop("efficiency_basis")
        self.long_case.pop("efficiency_evidence")
        self.long_case.update(useful_flops=8_500_000, min_efficiency=Decimal("0.85"))
        self.assertEqual(self.result()["target"], "met")

    def _measured_opt_rounds(self, count=3):
        return [
            {
                "name": f"r{i + 1}",
                "tier": "structural_pivot" if i == 0 else "tier1_structural",
                "before_us": 100.0 - i * 10.0,
                "after_us": 80.0 - i * 10.0,
                "gain_pct": 20.0,
                "decision": "kept",
            }
            for i in range(count)
        ]

    def test_torch_deep_efficiency_adjustment_requires_optimization_evidence(self):
        self.torch_mode()
        # Lower compute-bound long efficiency below half of default (0.80 / 2 = 0.40 -> 0.35)
        self.long_case.update(
            useful_flops=3_500_000,
            hbm_bytes=10**5,
            min_efficiency=Decimal("0.35"),
            efficiency_basis="Fixpipe staging ceiling measured at 0.59",
            efficiency_evidence=self.save("eff-ev.json", {"fixpipe_gbs": 137.4}),
        )
        with self.assertRaisesRegex(ValueError, "missing optimization_evidence"):
            self.result()
        # Non-JSON file, missing rounds, integer placeholder, and paper-only rounds must all be rejected
        self.long_case["optimization_evidence"] = self.save("opt-ab.md", "# notes")
        with self.assertRaisesRegex(ValueError, "must be a .json file"):
            self.result()
        for bad_name, bad_payload in (
            ("opt-empty.json", {}),
            ("opt-int.json", {"rounds": 3}),
            ("opt-str.json", {"rounds": ["r1", "r2", "r3"]}),
            (
                "opt-paper.json",
                {
                    "rounds": [
                        {
                            "name": "r1",
                            "before_us": 100,
                            "after_us": None,
                            "decision": "proposed",
                        },
                        {
                            "name": "r2",
                            "before_us": 100,
                            "after_us": None,
                            "decision": "proposed",
                        },
                        {
                            "name": "r3",
                            "before_us": 100,
                            "after_us": None,
                            "decision": "proposed",
                        },
                    ]
                },
            ),
        ):
            self.long_case["optimization_evidence"] = self.save(bad_name, bad_payload)
            with self.assertRaises(ValueError):
                self.result()
        self.long_case["optimization_evidence"] = self.save(
            "opt-ab.json", {"rounds": self._measured_opt_rounds(3)}
        )
        res = self.result()
        self.assertEqual(res["target"], "met")
        # Tampering optimization_evidence -> blocked
        (self.root / "opt-ab.json").write_text("tampered")
        with self.assertRaisesRegex(ValueError, "changed evidence"):
            self.result()

    def test_unchanged_payload_cannot_lower_min_efficiency_after_not_met(self):
        self.torch_mode()
        build_dir = self.root / ".migration-build"
        run1 = build_dir / "run1"
        run2 = build_dir / "run2"
        run1.mkdir(parents=True)
        run2.mkdir(parents=True)

        def stage_run(rdir, pkg_hash, long_floor, long_flops):
            self.root = rdir
            self.package = pkg_hash
            self.cfg["target"] = self.spec(2201)
            self.cfg["interface_review"] = self.save("interface.json", "coverage")
            self.e["profile"] = self.save("trace.json", "profile")
            self.torch_mode()
            self.long_case["useful_flops"] = long_flops
            if long_floor < Decimal("0.80"):
                self.long_case["min_efficiency"] = float(long_floor)
                self.long_case["efficiency_basis"] = "measured hardware staging bound"
                self.long_case["efficiency_evidence"] = self.save(
                    "eff.json", {"bound": 0.59}
                )
                if long_floor < Decimal("0.40"):
                    self.long_case["optimization_evidence"] = self.save(
                        "opt.json", {"rounds": self._measured_opt_rounds(3)}
                    )
            self.save(
                "installed.json",
                dict(
                    package_sha256=pkg_hash,
                    objects={"op": {"k.o": pkg_hash}},
                    libraries={"libcust.so": pkg_hash},
                ),
            )
            self.save("build.json", dict(sha256=pkg_hash))
            plan_sha = self.save("plan.json", self.plan)["sha256"]
            self.report["plan_sha256"] = plan_sha
            self.report["package_sha256"] = pkg_hash
            audit = {"plan_sha256": plan_sha}

            def _save_meas(*a, **kw):
                return self.save("measurements.json", self.report)

            p_run = patch.object(cycle.subprocess, "run", side_effect=_save_meas)
            p_time = patch.object(cycle.time, "time_ns", return_value=1)
            with (
                patch.object(cycle, "protect", return_value=audit),
                patch("builtins.print"),
            ):
                with p_run, p_time:
                    cycle.timed(rdir, ["collect"], 2)
                with patch.object(sys, "argv", ["check_performance.py", str(rdir)]):
                    return perf.main()

        # Run 1: long efficiency 0.50 < floor 0.60 -> not-met (rc=1) and recorded in ledger
        rc1 = stage_run(run1, digest("pkg_v1"), Decimal("0.60"), 5_000_000)
        self.assertEqual(rc1, 1)
        # Run 2: SAME unchanged package, lower floor to 0.45 to fake met -> blocked (rc=2)
        rc2 = stage_run(run2, digest("pkg_v1"), Decimal("0.45"), 5_000_000)
        self.assertEqual(rc2, 2)
        # Run 3: NEW rebuilt package after optimization, floor 0.45 -> clean slate -> met (rc=0)
        run3 = build_dir / "run3"
        run3.mkdir(parents=True)
        rc3 = stage_run(run3, digest("pkg_v2_rebuilt"), Decimal("0.45"), 5_000_000)
        self.assertEqual(rc3, 0)

    def test_torch_probe_efficiency_blocks_aggressive_discounting(self):
        self.torch_mode()
        # Probe ceiling 0.01 -> 0.05x discount (0.0005) must be rejected for long (<0.65x) and short (<0.45x)
        self.long_case.update(
            min_efficiency=Decimal("0.0005"),
            probe_efficiency=Decimal("0.01"),
            efficiency_basis="over-discounted probe",
            efficiency_evidence=self.save("probe-ev.json", {"probe_efficiency": 0.01}),
            optimization_evidence=self.save(
                "opt-ev.json", {"rounds": self._measured_opt_rounds(3)}
            ),
        )
        with self.assertRaisesRegex(ValueError, "discounts probe_efficiency"):
            self.result()
        # Long >= 0.65 * probe_efficiency (0.0065) passes guard; check rounds < 3 is also rejected
        self.long_case["min_efficiency"] = Decimal("0.0065")
        self.long_case["optimization_evidence"] = self.save(
            "opt-two.json", {"rounds": self._measured_opt_rounds(2)}
        )
        with self.assertRaisesRegex(
            ValueError, "at least 3 structural optimization rounds"
        ):
            self.result()
        # With >= 3 executed measured rounds, guard passes
        self.long_case["optimization_evidence"] = self.save(
            "opt-three.json", {"rounds": self._measured_opt_rounds(3)}
        )
        res = self.result()
        self.assertEqual(res["target"], "met")
        by_id = {c["id"]: c for c in res["cases"]}
        self.assertAlmostEqual(by_id["y"]["probe_efficiency"], 0.01)
        # Short regime rejects < 0.45 * probe_efficiency and accepts >= 0.45 * probe_efficiency
        self.case.update(
            min_efficiency=Decimal("0.04"),
            probe_efficiency=Decimal("0.10"),
            efficiency_basis="over-discounted short probe",
            efficiency_evidence=self.save(
                "probe-short.json", {"probe_efficiency": 0.10}
            ),
            optimization_evidence=self.save(
                "opt-short.json", {"rounds": self._measured_opt_rounds(3)}
            ),
        )
        with self.assertRaisesRegex(ValueError, "discounts probe_efficiency"):
            self.result()
        self.case["min_efficiency"] = Decimal("0.045")
        self.assertEqual(self.result()["target"], "met")

    def test_missing_pmu_csv_decimal_workspace_and_strict_errors(self):
        self.torch_mode()
        # 1) CSV with --task-time=on only (no PipeUtilization cols) must NOT trigger pipe P0 false positives
        csv_text = (
            "Op Name,OP Type,Task Type,Task Duration(us),Block Num\n"
            "MyOp,MyOp,MIX_AIC,250.0,20\n"
            "MyOp,MyOp,MIX_AIC,248.0,20\n"
            "MyOp,MyOp,MIX_AIC,249.0,20\n"
        )
        (self.root / "task-time-only.csv").write_bytes(csv_text.encode("utf-8"))
        no_pmu = {"file": "task-time-only.csv", "sha256": digest(csv_text)}
        self.long_e["profile"] = no_pmu
        res = self.result()
        self.assertEqual(res["target"], "met")
        long_v = {c["id"]: c for c in res["cases"]}["y"]
        self.assertFalse(long_v["structural_health"]["has_pipe_metrics"])
        self.assertEqual(long_v["structural_health"]["p0_symptoms"], [])
        # 2) Scientific-notation Decimal workspace_bytes must NOT crash with TypeError
        self.long_case["workspace_bytes"] = Decimal("2.56E+8")
        res_ws = self.result()
        long_ws = {c["id"]: c for c in res_ws["cases"]}["y"]
        self.assertIn(
            "L2_WORKSPACE_OVERFLOW", long_ws["structural_health"]["p0_symptoms"]
        )
        self.long_case.pop("workspace_bytes")
        # 3) Explicit wrong msprof_op_name must raise ValueError instead of silently skipping P0 check
        self.long_e["msprof_op_name"] = "NonExistentKernel"
        with self.assertRaisesRegex(ValueError, "no matching"):
            self.result()
        self.long_e.pop("msprof_op_name")
        # 4) Corrupt perf_handoff.json must fail closed instead of silently zeroing unwaived_lint_high
        (self.root / "perf_handoff.json").write_text("{broken json", encoding="utf-8")
        with self.assertRaises(ValueError):
            self.result()
        (self.root / "perf_handoff.json").unlink()

    def test_floor_ledger_blocks_renamed_case_and_does_not_pollute_on_blocked(self):
        build_dir = self.root / ".migration-build"
        run0 = build_dir / "r0"
        run1 = build_dir / "r1"
        run2 = build_dir / "r2"
        for d in (run0, run1, run2):
            d.mkdir(parents=True)
        pkg_hash = digest("pkg_rename_test")

        def make_two_long_run(
            rdir, second_id, second_floor, second_flops, closure_fail=False
        ):
            self.root = rdir
            self.package = pkg_hash
            self.cfg["target"] = self.spec(2201)
            self.cfg["interface_review"] = self.save("interface.json", "coverage")
            self.e["profile"] = self.save("trace.json", "profile")
            self.torch_mode()
            # Keep first long case "y" passing at 0.80; add second long case
            second_hash = digest(f"inputs-{second_id}")
            extra_case = dict(
                self.long_case,
                input_sha256=second_hash,
                useful_flops=second_flops,
                hbm_bytes=10**5,
                min_efficiency=float(second_floor),
            )
            if second_floor < Decimal("0.80"):
                extra_case["efficiency_basis"] = "attempted bypass"
                extra_case["efficiency_evidence"] = self.save("eff2.json", {"b": 0.5})
                if second_floor < Decimal("0.40"):
                    extra_case["optimization_evidence"] = self.save(
                        "opt2.json", {"rounds": self._measured_opt_rounds(3)}
                    )
            self.plan["cases"] = [
                {"id": "x", "groups": ["performance"]},
                {"id": "y", "groups": ["performance"]},
                {"id": second_id, "groups": ["performance"]},
            ]
            self.cfg["cases"] = {
                "x": self.case,
                "y": self.long_case,
                second_id: extra_case,
            }
            _, paired2 = self._paired(
                f"paired-{second_id}.json",
                second_hash,
                extra_case["ops"],
                base_us=13,
                mig_us=10,
            )
            self.report["cases"] = {
                "x": self.e,
                "y": self.long_e,
                second_id: dict(
                    self.long_e,
                    input_sha256=second_hash,
                    reference_input_sha256=second_hash,
                    profile=self.save(
                        f"trace-{second_id}.json", f"profile-{second_id}"
                    ),
                    paired=paired2,
                ),
            }
            self.save(
                "installed.json",
                dict(
                    package_sha256=pkg_hash,
                    objects={"op": {"k.o": pkg_hash}},
                    libraries={"libcust.so": pkg_hash},
                ),
            )
            self.save("build.json", dict(sha256=pkg_hash))
            plan_sha = self.save("plan.json", self.plan)["sha256"]
            self.report["plan_sha256"] = plan_sha
            self.report["package_sha256"] = pkg_hash
            audit = {"plan_sha256": plan_sha}

            def _save_meas(*a, **kw):
                return self.save("measurements.json", self.report)

            argv = ["check_performance.py", str(rdir)]
            if closure_fail:
                argv.append("--require-stage5-closure")
            p_run = patch.object(cycle.subprocess, "run", side_effect=_save_meas)
            p_time = patch.object(cycle.time, "time_ns", return_value=1)
            with (
                patch.object(cycle, "protect", return_value=audit),
                patch("builtins.print"),
            ):
                with p_run, p_time:
                    cycle.timed(rdir, ["collect"], 2)
                with patch.object(sys, "argv", argv):
                    return perf.main()

        # First: blocked run (--require-stage5-closure) must NOT write ledger
        rc_blk = make_two_long_run(
            run0, "y2", Decimal("0.80"), 5_000_000, closure_fail=True
        )
        self.assertEqual(rc_blk, 2)
        ledger = perf.floor_ledger_path(run0, pkg_hash)
        self.assertFalse(ledger.exists())
        # Second: normal not-met run records floor 0.80 in ledger
        rc1 = make_two_long_run(run1, "y2", Decimal("0.80"), 5_000_000)
        self.assertEqual(rc1, 1)
        self.assertTrue(ledger.exists())
        # Third: renaming failing case y2 -> y2_renamed and lowering to 0.25 while keeping y=0.80 must be BLOCKED
        rc2 = make_two_long_run(run2, "y2_renamed", Decimal("0.25"), 5_000_000)
        self.assertEqual(rc2, 2)


if __name__ == "__main__":
    unittest.main()
