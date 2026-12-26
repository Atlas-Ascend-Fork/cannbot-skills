# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


import copy
import csv
import hashlib
import itertools
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROUTE = (
    Path(__file__).resolve().parents[2]
    / "ops/ascendc-cross-gen-migration/routes/3510-to-2201"
)
sys.path.insert(0, str(ROUTE / "scripts"))
sys.path.insert(0, str(ROUTE / "references"))
try:
    import check_artifacts as artifacts
    import check_cases as cases
    import cycle
    import local_capacity
    import preflight_env as env
    import profile_probe as profile
    import workspace_probe as workspace
    from probes import review as probes
finally:
    sys.path.pop(0)
    sys.path.pop(0)


def plan():
    return {
        "mode": "full",
        "outputs": ["out", "extra"],
        "performance": True,
        "coverage": [{"axis": "n", "period": 4, "cuts": [8], "when": {"layout": "ND"}}],
        "cases": [
            {
                "id": str(n),
                "inputs": {"n": n, "layout": "ND"},
                "seed": 5,
                "groups": ["matrix", "smoke", "performance"] if n == 1 else ["matrix"],
                "outputs": ["out", "extra"] if n == 1 else ["out"],
            }
            for n in range(1, 31)
        ],
    }


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.run = Path(tmp.name).resolve()

    def test_rules_are_scoped_and_require_positive_residues(self):
        cases.validate(plan())
        for excluded in ({8}, {9}, set(range(2, 31, 4))):
            data = plan()
            for case in data["cases"]:
                if case["inputs"]["n"] in excluded:
                    case["inputs"]["layout"] = "other"
            with self.assertRaises(ValueError):
                cases.validate(data)
        data = plan()
        data["coverage"][0]["period"] = 30
        data["cases"][-1]["inputs"]["n"] = 0
        with self.assertRaisesRegex(ValueError, "residues"):
            cases.validate(data)

    def test_plan_cannot_pad_with_seeds_or_drop_outputs(self):
        data = plan()
        data["cases"][-1].update(inputs=data["cases"][0]["inputs"], seed=6)
        with self.assertRaisesRegex(ValueError, "distinct"):
            cases.validate(data)
        data = plan()
        data["cases"][0]["outputs"].pop()
        with self.assertRaisesRegex(ValueError, "output"):
            cases.validate(data)
        data = plan()
        data["cases"][0]["groups"].pop()
        with self.assertRaisesRegex(ValueError, "performance"):
            cases.validate(data)

    def test_output_switch_controls_the_per_case_contract(self):
        data = plan()
        data["output_when"] = {"extra": {"return_extra": True}}
        for i, case in enumerate(data["cases"]):
            case["inputs"]["return_extra"] = i == 0
        cases.validate(data)
        data["cases"][2]["inputs"]["return_extra"] = True
        with self.assertRaisesRegex(ValueError, "output switch"):
            cases.validate(data)
        del data["cases"][2]["inputs"]["return_extra"]
        with self.assertRaisesRegex(ValueError, "missing output switch"):
            cases.validate(data)

    def test_pairs_hold_seed_and_remaining_fields_fixed(self):
        p = plan()
        p["pairs"] = [{"axis": "enabled", "values": [True, False], "when": {"n": 1}}]
        for c in p["cases"]:
            c["inputs"]["enabled"] = False
        other = copy.deepcopy(p["cases"][0])
        other["inputs"]["enabled"] = True
        other["id"] = "pair"
        p["cases"].append(other)
        cases.validate(p)
        other["seed"] += 1
        with self.assertRaisesRegex(ValueError, "same-input"):
            cases.validate(p)
        other["seed"] -= 1
        other["inputs"]["n"] = 2
        with self.assertRaisesRegex(ValueError, "same-input"):
            cases.validate(p)

    def test_schedule_changes_neighbours_and_preserves_all_inputs(self):
        p = plan()
        p["cases"][8]["groups"].append("regression")
        orders = [[c for i, c in cycle.schedule(p) if i == r] for r in range(3)]
        self.assertEqual([c["id"] for c in orders[0][:2]], ["1", "9"])
        self.assertEqual(orders[1], orders[0][::-1])
        self.assertNotEqual(orders[0], orders[2])
        for order in orders:
            self.assertCountEqual(order, p["cases"])

    def test_worker_stops_at_first_failure(self):
        adapter = self.run / "adapter.py"
        adapter.write_text(
            f"plan={plan()!r}\ndef invoke(case): return None, {{'out': False}}, {{}}\n"
        )
        with (
            patch.object(sys, "path", list(sys.path)),
            self.assertRaisesRegex(ValueError, "comparison failed"),
        ):
            cycle.work(self.run, adapter)
        self.assertEqual(
            artifacts.read(self.run / "active.json"), {"id": "1", "repeat": 0}
        )
        self.assertFalse((self.run / "case-check.json").exists())
        self.assertEqual((self.run / "observations.jsonl").read_bytes(), b"")

    def test_logical_capacity_checks_use_bytes_per_view(self):
        src = """
        pipe->InitBuffer(scratch, 384U);
        local = scratch.Get<float>();
        Duplicate<float>(local, 0.f, width);
        // Duplicate(local, 0.f, 500);
        AscendC::Add(local, x, y, 96U);
        """
        rows = list(local_capacity.scan(src, {}))
        self.assertEqual([r["state"] for r in rows], ["review", "fits"])
        self.assertEqual(rows[0]["limit"], 96)
        row = next(local_capacity.scan(src, {"width": 97}))
        self.assertEqual((row["state"], row["required_bytes"]), ("overflow", 388))
        with self.assertRaises(ValueError):
            list(local_capacity.scan(src, {"width": -1}))

    def test_quick_cannot_claim_full(self):
        artifacts.write(self.run / "plan.json", dict(plan(), mode="quick"))
        with self.assertRaisesRegex(ValueError, "quick"):
            cases.audit(self.run)

    def test_audit_live_files_and_repeats(self):
        run = self.run
        package = run / "target.run"
        package.write_bytes(b"example package")
        lib = run / "op_api/lib/test.so"
        lib.parent.mkdir(parents=True)
        lib.write_bytes(b"library")
        obj = run / "op_impl/ai_core/tbe/kernel/soc/op/x.o"
        obj.parent.mkdir(parents=True)
        obj.write_bytes(b"object")
        data = plan()
        objects = {"op": {"x.o": artifacts.digest(obj)}}
        artifacts.write(run / "plan.json", data)
        stamp = artifacts.digest(run / "plan.json")
        (run / "plan.sha256").write_text(stamp)
        artifacts.write(
            run / "build.json",
            {
                "sha256": artifacts.digest(package),
                "package": str(package),
                "objects": objects,
                "soc": "soc",
            },
        )
        artifacts.write(
            run / "installed.json",
            {
                "installed": str(run),
                "objects": objects,
                "package_sha256": artifacts.digest(package),
                "libraries": {lib.name: artifacts.digest(lib)},
            },
        )
        rows = []
        for case in data["cases"]:
            for i in range(3):
                rows.append(
                    dict(
                        case,
                        repeat=i,
                        outputs={k: True for k in case["outputs"]},
                        fingerprints={k: "a" * 64 for k in case["outputs"]},
                        plan_sha256=stamp,
                        installed_sha256=artifacts.digest(run / "installed.json"),
                        library=str(lib),
                    )
                )

        def save(records):
            (run / "observations.jsonl").write_text(
                "".join(json.dumps(r) + "\n" for r in records)
            )

        with patch.object(cases, "check_build", return_value=objects):
            save(rows[:1])
            self.assertEqual(cases.audit(run, smoke=True)["observations"], 1)
            save(rows)
            self.assertEqual(cases.audit(run)["observations"], 90)
            marker = run / "case-check.json"
            artifacts.write(marker, dict(cases.audit(run), scope="smoke"))
            with self.assertRaisesRegex(ValueError, "full precision"):
                cycle.protect(run)
            artifacts.write(marker, dict(cases.audit(run), scope="full"))
            self.assertEqual(cycle.protect(run)["cases"], 30)
            with patch.object(
                cycle.subprocess, "run", side_effect=lambda *a, **k: save(rows[:-1])
            ):
                with self.assertRaisesRegex(ValueError, "missing"):
                    cycle.timed(run, ["fake_command"], 3)
            self.assertFalse(list(run.glob("perf-*.json")))
            save(rows)
            with patch.object(cycle.subprocess, "run") as cmd:
                cycle.timed(run, ["fake_command"], 3)
                cmd.assert_called_once()
            self.assertEqual(len(list(run.glob("perf-*.json"))), 1)
            for mutate in (
                lambda r: r.pop(),
                lambda r: r.append(r[0]),
                lambda r: r[0]["outputs"].pop("extra"),
                lambda r: r[0]["outputs"].update(extra=False),
                lambda r: r[0].update(seed=7),
                lambda r: r[2]["fingerprints"].update(out="b" * 64),
                lambda r: r[0].update(installed_sha256="invalid"),
            ):
                bad = copy.deepcopy(rows)
                mutate(bad)
                save(bad)
                with self.assertRaises(ValueError):
                    cases.audit(run)
            save(rows)
            for path in (obj, lib, package, run / "plan.json"):
                original = path.read_bytes()
                path.write_bytes(original + b" ")
                with self.assertRaises(ValueError):
                    cases.audit(run)
                path.write_bytes(original)

    def test_crossed_boundary_has_all_corners(self):
        data = plan()
        data["benchmark"] = {"mode": "torch"}
        with self.assertRaisesRegex(ValueError, "multi-axis"):
            cases.validate(data)
        data["no_crossing_reason"] = "single cut in the original fixture"
        # Performance benchmark also requires scale_coverage or no_scale_coverage_reason
        with self.assertRaisesRegex(ValueError, "scale_coverage"):
            cases.validate(data)
        data["no_scale_coverage_reason"] = "synthetic single-axis non-sequence fixture"
        cases.validate(data)
        data.pop("no_crossing_reason")
        data["crossings"] = [{"axes": {"n": 8, "width": 12}, "when": {"layout": "ND"}}]
        for c in data["cases"]:
            c["inputs"]["width"] = 12
        for n in (8, 9):
            other = copy.deepcopy(data["cases"][n - 1])
            other["inputs"]["width"] += 1
            other["id"] += "_wide"
            data["cases"].append(other)
        cases.validate(data)
        data["cases"][-1]["seed"] += 1
        with self.assertRaisesRegex(ValueError, "missing crossing"):
            cases.validate(data)
        data["cases"].pop()
        with self.assertRaisesRegex(ValueError, "missing crossing"):
            cases.validate(data)

    def test_repeat_in_a_new_run_cannot_erase_a_failed_comparison(self):
        adapter = self.run / "adapter.py"
        adapter.write_text(
            f"plan={plan()!r}\ndef invoke(case): return None, {{'out': False, 'extra': True}}, {{}}\n"
        )
        second = self.run / "next"
        second.mkdir()
        for run in (self.run, second):
            artifacts.write(
                run / "installed.json",
                {
                    "objects": {"op": {"x.o": "sha"}},
                    "libraries": {"test": "api"},
                    "package_sha256": run.name,
                },
            )
        with (
            patch.object(Path, "cwd", return_value=self.run),
            patch.object(sys, "path", list(sys.path)),
        ):
            with self.assertRaisesRegex(ValueError, "comparison failed"):
                cycle.work(self.run, adapter)
            self.assertEqual(
                artifacts.read(self.run / "comparison-failure.json")["id"], "1"
            )
            cycle.freeze(second, plan())
            with self.assertRaisesRegex(ValueError, "unresolved comparison failure"):
                cases.audit(second)
            artifacts.write(
                second / "installed.json",
                {"objects": {"op": {"x.o": "new"}}, "libraries": {"test": "api"}},
            )
            self.assertFalse(cases.failure_dir(second).exists())

    def test_runner_dependencies_and_opp_reset(self):
        root = str(self.run)
        with (
            patch.dict(
                os.environ,
                ASCEND_HOME_PATH=root,
                ASCEND_OPP_PATH=root,
                ASCEND_CUSTOM_OPP_PATH="",
            ),
            patch.object(env, "_module", side_effect=lambda m: m == "numpy"),
            patch.object(env, "_cmd", return_value="tool"),
        ):
            self.assertFalse(env.check(workdir=root, expected_opp=root)["blocking"])
            self.assertEqual(list(self.run.iterdir()), [])
            self.assertTrue(env.check(runner="pytest")["blocking"])
            self.assertTrue(env.check(installed=True)["blocking"])
            self.assertTrue(env.check(modules=["ml_dtypes"])["blocking"])
            self.assertTrue(env.check(expected_opp=self.run / "other")["blocking"])

    def test_workspace_lifetimes(self):
        failures = []
        for n in range(1, 25):
            self.assertEqual(workspace.check(workspace.demo(n, False)), n)
            try:
                workspace.check(workspace.demo(n, True))
            except ValueError:
                failures.append(n)
        self.assertEqual(failures, [n for n in range(1, 25) if n % 8 in range(2, 7)])
        for mutate in (
            lambda t: t["writes"].pop(),
            lambda t: t["reads"][0].update(offset=512),
            lambda t: t["writes"][1].update(offset=0),
        ):
            trace = workspace.demo(8, False)
            mutate(trace)
            with self.assertRaises(ValueError):
                workspace.check(trace)

    def test_profile_rejects_mixed_and_truncated_traces(self):
        path = self.run / "trace.csv"
        sample = {"op": "probe", "skip": 1, "samples": 2, "order": ["group"]}
        rows = [
            {
                "Device_id": "1",
                "Stream ID": "4",
                "Op Name": "probe",
                "Task Start Time(us)": i,
                "Task Duration(us)": t,
                "Input Shapes": "N/A",
                "Output Shapes": "N/A",
                "Input Data Types": "N/A",
                "Block Num": 1,
            }
            for i, t in enumerate([55, 2, 4])
        ]

        def measure(data):
            with path.open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(data)
            return profile.summarize(path, sample)

        self.assertEqual(measure(rows)["results"]["group"]["median_us"], 3)
        with self.assertRaises(ValueError):
            measure(rows[:2])
        for name, val in (
            ("Stream ID", 7),
            ("Device_id", 0),
            ("Task Duration(us)", "NaN"),
            ("Task Start Time(us)", -1),
            ("Block Num", 2),
            ("Op Name", "other"),
        ):
            with self.assertRaises(ValueError):
                measure([*rows[:2], dict(rows[-1], **{name: val})])

    def test_offset_results_and_host_records(self):
        doc = ROUTE / "references/branch-probes.md"
        outputs = probes.table(doc, "输出位置")
        ids = [12, 0, 8, 4, 12, 8, 0, 4]
        self.assertEqual(
            [int(x) for x in outputs[0][1].split(",")], [100 + k // 4 for k in ids]
        )
        self.assertEqual(
            [int(x) for x in outputs[1][1].split(",")], [100 + k for k in ids]
        )
        self.assertEqual(outputs[2][1], outputs[4][1])
        self.assertEqual(outputs[2][1], "100…112、118…130")
        self.assertEqual(outputs[-1][:2], ["48–63、77–83、97–127", "全为 −99"])
        positions = []
        for ranges, *_ in outputs:
            for span in ranges.split("、"):
                start, end = map(int, span.split("–"))
                positions.extend(range(start, end + 1))
        self.assertEqual(sorted(positions), list(range(128)))
        topk = probes.table(doc, "内轴 | 元素字节")
        self.assertEqual(len(topk), 4)
        expected_pairs = set(itertools.product(("64", "256"), ("2", "4")))
        self.assertEqual({(r[0], r[1]) for r in topk}, expected_pairs)
        for fields in topk:
            n, size, inner, repeat, generated, supplied = map(int, fields)
            self.assertEqual(generated - supplied, 4 * n)
            self.assertTrue(all(x > 0 for x in (size, inner, repeat, supplied)))

    def test_documented_probe_results(self):
        refs = ROUTE / "references"
        doc = (refs / "branch-probes.md").read_text(encoding="utf-8")
        source = (
            (ROUTE / "references/probes/ub_path.asc")
            .read_bytes()
            .replace(b"\r\n", b"\n")
        )
        self.assertIn(hashlib.sha256(source).hexdigest(), doc)
        with patch("builtins.print"):
            probes.review_docs(refs)

    def test_reference_directory_is_markdown_only(self):
        """Outside references/probes/ (reproducible probes indexed by probes/README.md), keep Markdown only."""
        refs = ROUTE / "references"
        probe_dir = refs / "probes"
        unexpected = [
            p.relative_to(refs)
            for p in refs.rglob("*")
            if p.is_file() and p.suffix != ".md" and probe_dir not in p.parents
        ]
        self.assertEqual(unexpected, [])
        probe_index = probe_dir / "README.md"
        self.assertTrue(probe_index.is_file())
        index_text = probe_index.read_text(encoding="utf-8")
        for p in sorted(probe_dir.iterdir()):
            if p.is_file() and p.name != "README.md":
                self.assertIn(f"`{p.name}`", index_text)
        for path in refs.rglob("*.md"):
            self.assertNotRegex(
                path.read_text(encoding="utf-8"), r"\]\((?:\./)?data/|references/data/"
            )

    def test_timing_tables_reject_missing_rows_and_corrupt_samples(self):
        doc = self.run / "timings.md"
        header = "| mode | us | median |\n|---|---|---|\n"
        good = "| A | 1 / 2 / 4 | 2 |\n"
        doc.write_text(header + good, encoding="utf-8")
        self.assertEqual(len(probes.timings(doc, "mode", {("A",)}, 3)), 1)
        for bad in (
            "",
            good * 2,
            good.replace(" | 2 |", " | 3 |"),
            good.replace("4", "NaN"),
            good.replace(" / 4", ""),
            good.replace("A", "B"),
        ):
            doc.write_text(header + bad, encoding="utf-8")
            with self.assertRaises(ValueError):
                probes.timings(doc, "mode", {("A",)}, 3)

    def test_scale_coverage_enforces_short_and_long_regimes(self):
        p = plan()
        # Add S1, S2 to performance case (short only initially)
        p["cases"][0]["inputs"].update(S1=2048, S2=4096)
        p["scale_coverage"] = {
            "axes": ["S1", "S2"],
            "short_max": 8192,
            "long_min": 8192,
            "long_max": 262144,
            "groups": ["performance"],
        }
        with self.assertRaisesRegex(ValueError, "long cases"):
            cases.validate(p)
        # Documenting no_long_reason unblocks when contract genuinely caps length
        p["scale_coverage"]["no_long_reason"] = "operator contract caps sequence length"
        cases.validate(p)
        p["scale_coverage"].pop("no_long_reason")
        # Add a long performance case in [8K, 256K]
        long_case = copy.deepcopy(p["cases"][0])
        long_case["id"] = "perf_long"
        long_case["groups"] = ["performance"]
        long_case["inputs"].update(S1=16384, S2=65536)
        p["cases"].append(long_case)
        cases.validate(p)
        # Asymmetric Decode (S1=1, S2=65536) fails long_match="all";
        # long_match="any" requires explicit long_match_reason
        long_case["inputs"]["S1"] = 1
        with self.assertRaisesRegex(ValueError, "long cases"):
            cases.validate(p)
        p["scale_coverage"]["long_match"] = "any"
        with self.assertRaisesRegex(ValueError, "long_match_reason"):
            cases.validate(p)
        p["scale_coverage"]["long_match_reason"] = (
            "single-step autoregressive decode has S1=1"
        )
        cases.validate(p)
        # short_min prevents ultra-tiny cases from satisfying short coverage
        p["scale_coverage"]["short_min"] = 1024
        cases.validate(p)
        p["cases"][0]["inputs"]["S1"] = 64
        with self.assertRaisesRegex(ValueError, "short cases"):
            cases.validate(p)
        p["cases"][0]["inputs"]["S1"] = 2048
        # Exceeding long_max fails long coverage
        long_case["inputs"]["S2"] = 524288
        with self.assertRaisesRegex(ValueError, "long cases"):
            cases.validate(p)

    def test_scale_coverage_blocks_8k_clustering_duplicate_long_and_dim_shrinkage(self):
        p = plan()
        p["cases"][0]["inputs"].update(S1=2048, S2=4096, N1=64)
        long1 = copy.deepcopy(p["cases"][0])
        long1["id"] = "perf_long_1"
        long1["groups"] = ["performance"]
        long1["inputs"].update(S1=8192, S2=8192, N1=64)
        long2 = copy.deepcopy(long1)
        long2["id"] = "perf_long_2"
        long2["inputs"].update(S1=8192, S2=8192, N1=64)
        p["cases"].extend([long1, long2])
        p["scale_coverage"] = {
            "axes": ["S1", "S2"],
            "short_max": 8192,
            "long_min": 8192,
            "long_max": 262144,
            "min_long_cases": 2,
            "min_dim_floors": {"N1": 16},
            "groups": ["performance"],
        }
        # Both long cases cluster below 32768 -> rejected
        with self.assertRaisesRegex(ValueError, "cluster below 32768"):
            cases.validate(p)
        # Documenting no_long_high_reason unblocks span check, then duplicate long shape is caught
        p["scale_coverage"]["no_long_high_reason"] = "fixture caps length at 8K"
        with self.assertRaisesRegex(ValueError, "distinct long axis shapes"):
            cases.validate(p)
        p["scale_coverage"].pop("no_long_high_reason")
        # Raising long2 S2 to 65536 satisfies both >=32768 span and >=2 distinct long shapes
        long2["inputs"]["S2"] = 65536
        cases.validate(p)
        # Shrinking non-sequence representative dim N1 below min_dim_floors -> rejected
        long2["inputs"]["N1"] = 2
        with self.assertRaisesRegex(ValueError, "min_dim_floors"):
            cases.validate(p)
        long2["inputs"]["N1"] = 64
        cases.validate(p)

    def test_scale_coverage_blocks_zero_counts_null_high_min_and_8k_overlap(self):
        # Single (8192, 8192) boundary case must NOT satisfy both short and long
        p = plan()
        p["cases"][0]["inputs"].update(S1=8192, S2=8192)
        p["scale_coverage"] = {
            "axes": ["S1", "S2"],
            "short_max": 8192,
            "long_min": 8192,
            "long_max": 262144,
            "groups": ["performance"],
        }
        with self.assertRaisesRegex(ValueError, "short cases"):
            cases.validate(p)
        # Setting min_short_cases=0 without no_short_reason must be rejected
        p["scale_coverage"]["min_short_cases"] = 0
        with self.assertRaisesRegex(ValueError, "no_short_reason"):
            cases.validate(p)
        p["scale_coverage"]["no_short_reason"] = "fixture tests long only"
        # Setting long_high_min=None without no_long_high_reason must be rejected
        p["scale_coverage"]["long_high_min"] = None
        with self.assertRaisesRegex(ValueError, "no_long_high_reason"):
            cases.validate(p)
        p["scale_coverage"]["no_long_high_reason"] = "fixture caps at 8K"
        cases.validate(p)
        # Setting min_long_cases=0 without no_long_reason must be rejected
        p["scale_coverage"]["min_long_cases"] = 0
        with self.assertRaisesRegex(ValueError, "no_long_reason"):
            cases.validate(p)

    def test_cycle_worker_allow_nondeterministic_and_non_bool_failure_ledger(self):
        # 1) cycle.work() must honor allow_nondeterministic=True (when deterministic=False)
        p_nd = plan()
        for c in p_nd["cases"]:
            c["inputs"]["deterministic"] = False
            c["allow_nondeterministic"] = True
        run_nd = self.run / "run_nd"
        run_nd.mkdir()
        lib = run_nd / "libtest.so"
        lib.write_bytes(b"lib")
        adapter_nd = run_nd / "adapter_nd.py"
        adapter_nd.write_text(
            f"plan={p_nd!r}\n"
            "cnt = 0\n"
            "def invoke(case):\n"
            "    global cnt\n"
            "    cnt += 1\n"
            "    checks = {k: True for k in case['outputs']}\n"
            "    bufs = {k: f'val-{cnt}-{k}'.encode() for k in case['outputs']}\n"
            f"    return {str(lib)!r}, checks, bufs\n",
            encoding="utf-8",
        )

        def fake_observe(run, case, repeat, outputs, library, buffers):
            import hashlib

            return {
                "id": case["id"],
                "inputs": case["inputs"],
                "seed": case["seed"],
                "repeat": repeat,
                "outputs": outputs,
                "library": str(library),
                "fingerprints": {
                    k: hashlib.sha256(v).hexdigest() for k, v in buffers.items()
                },
                "installed_sha256": "a" * 64,
                "plan_sha256": "b" * 64,
            }

        with (
            patch.object(sys, "path", list(sys.path)),
            patch.object(cycle, "observe", side_effect=fake_observe),
            patch("builtins.print"),
        ):
            cycle.work(run_nd, adapter_nd)
        self.assertFalse((run_nd / "active.json").exists())

        # 2) Non-bool falsy check value (like numpy.bool_(False)) must still write comparison-failures
        run_fail = self.run / "run_np_false"
        run_fail.mkdir()
        artifacts.write(
            run_fail / "installed.json",
            {
                "installed": str(run_fail),
                "objects": {"op": {"k.o": "1" * 64}},
                "libraries": {"lib.so": "2" * 64},
                "package_sha256": "3" * 64,
            },
        )
        adapter_np = run_fail / "adapter_np.py"
        adapter_np.write_text(
            f"plan={plan()!r}\n"
            "class FakeNpBool:\n"
            "    def __bool__(self): return False\n"
            "def invoke(case):\n"
            "    return None, {k: FakeNpBool() for k in case['outputs']}, {}\n",
            encoding="utf-8",
        )
        old_cwd = os.getcwd()
        try:
            os.chdir(self.run)
            with (
                patch.object(sys, "path", list(sys.path)),
                self.assertRaisesRegex(ValueError, "comparison failed"),
            ):
                cycle.work(run_fail, adapter_np)
            self.assertTrue((run_fail / "comparison-failure.json").exists())
            self.assertTrue(cases.failure_dir(run_fail).exists())
        finally:
            os.chdir(old_cwd)


if __name__ == "__main__":
    unittest.main()
