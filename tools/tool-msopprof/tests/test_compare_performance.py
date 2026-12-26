# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "compare_performance.py"
HEADER = "Op Name,Task Duration(us),Device Id,Pid,Current Freq,Rated Freq\n"


class ComparePerformanceTests(unittest.TestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.root = Path(workspace.name)

    def run_plan(self, plan, *options, env=None, status=0):
        path = self.root / "plan.json"
        path.write_text(json.dumps(plan))
        result = subprocess.run(
            [
                sys.executable,
                str(SCRIPT),
                "--plan",
                str(path),
                "--out",
                str(self.root / "out"),
                *options,
            ],
            capture_output=True,
            text=True,
            env=env,
            timeout=20,
        )
        self.assertEqual(result.returncode, status, result.stderr)
        return json.loads((self.root / "out" / "performance.json").read_text())

    def sample(self, name, kernels, times, device=0):
        directory = self.root / name
        directory.mkdir()
        for index, (kernel, time) in enumerate(zip(kernels, times)):
            launch = directory / str(index)
            launch.mkdir()
            (launch / "OpBasicInfo.csv").write_text(
                HEADER + f"{kernel},{time},{device},42,1600,1650\n"
            )
        return name

    def test_sums_launches_before_comparing_medians(self):
        original = [
            self.sample(f"original-{n}", ["a", "a"], pair)
            for n, pair in enumerate(((3, 17), (20, 10), (1, 39)))
        ]
        candidate = [
            self.sample(f"candidate-{n}", ["fused"], [t])
            for n, t in enumerate((15, 20, 10))
        ]
        # A summary may duplicate the individual launch records.
        (self.root / original[0] / "summary.csv").write_text(
            HEADER + "a,3,0,42,1600,1650\na,17,0,42,1600,1650\n"
        )
        result = self.run_plan(
            {
                "device_id": 0,
                "repeat": 3,
                "cases": [
                    {
                        "id": "test",
                        "baseline": {"kernels": ["a", "a"], "samples": original},
                        "candidate": {"kernels": ["fused"], "samples": candidate},
                    }
                ],
            },
            "--offline",
        )
        case = result["per_case"][0]
        self.assertEqual(case["baseline"]["median_us"], 30)
        self.assertEqual(case["candidate"]["median_us"], 15)
        self.assertEqual(case["speedup"], 2)
        self.assertEqual(result["summary"]["geomean_speedup"], 2)
        self.assertEqual(case["baseline"]["samples"][0]["launches"][1]["line"], 2)

    def test_wrong_device_and_missing_launch_are_not_scored(self):
        original = self.sample("original", ["a"], [10], device=1)
        candidate = self.sample("candidate", ["fused"], [5])
        result = self.run_plan(
            {
                "device_id": 0,
                "repeat": 1,
                "cases": [
                    {
                        "id": "test",
                        "baseline": {"kernels": ["a"], "samples": [original]},
                        "candidate": {
                            "kernels": ["fused", "fused"],
                            "samples": [candidate],
                        },
                    }
                ],
            },
            "--offline",
            status=2,
        )
        case = result["per_case"][0]
        self.assertNotIn("speedup", case)
        self.assertIn("设备", case["baseline"]["samples"][0]["error"])
        self.assertIn("次数", case["candidate"]["samples"][0]["error"])

    def test_offline_without_repeat_keeps_all_existing_samples(self):
        original = [self.sample(f"original-{n}", ["a"], [10]) for n in range(10)]
        candidate = [self.sample(f"candidate-{n}", ["b"], [5]) for n in range(10)]
        result = self.run_plan(
            {
                "device_id": 0,
                "cases": [
                    {
                        "id": "test",
                        "baseline": {"kernels": ["a"], "samples": original},
                        "candidate": {"kernels": ["b"], "samples": candidate},
                    }
                ],
            },
            "--offline",
        )
        self.assertEqual(result["measurement"]["repeat"], 10)
        self.assertIsNone(result["measurement"]["warm_up"])
        self.assertEqual(result["per_case"][0]["speedup"], 2)

    def test_batch_keeps_completed_reports_when_another_plan_fails(self):
        for index, device in enumerate((0, 1)):
            original = self.sample(f"original-{index}", ["a"], [10], device=device)
            candidate = self.sample(f"candidate-{index}", ["b"], [5], device=device)
            (self.root / f"plan-{index}.json").write_text(
                json.dumps(
                    {
                        "device_id": 0,
                        "repeat": 1,
                        "cases": [
                            {
                                "id": "test",
                                "baseline": {"kernels": ["a"], "samples": [original]},
                                "candidate": {"kernels": ["b"], "samples": [candidate]},
                            }
                        ],
                    }
                )
            )
        plans = self.root / "plans.json"
        plans.write_text(json.dumps(["plan-0.json", "plan-1.json"]))
        output = self.root / "batch"
        run = subprocess.run(
            [
                sys.executable,
                str(SCRIPT.with_name("batch_compare.py")),
                "--plans",
                str(plans),
                "--offline",
                "--out",
                str(output),
                "--jobs",
                "2",
            ],
            capture_output=True,
            text=True,
            timeout=20,
        )
        self.assertEqual(run.returncode, 2, run.stderr)
        summary = json.loads((output / "batch_summary.json").read_text())
        self.assertEqual(summary["completed"], 1)
        self.assertEqual([row["return_code"] for row in summary["results"]], [0, 2])
        self.assertTrue((output / "plan-001" / "perf_report.md").is_file())
        self.assertTrue((output / "plan-002" / "performance.log").is_file())

    def test_live_entry_captures_ten_samples_in_one_process_per_variant(self):
        fake = self.root / "msopprof"
        fake.write_text(f"""#!{sys.executable}
import os
import sys
from pathlib import Path
args = sys.argv[1:]
name, count = args[-2:]
assert count == '10'
assert '--aic-metrics=BasicInfo' in args
assert ('--launch-count=31' if name == 'orig' else '--launch-count=11') in args
assert '--warm-up=5' in args
filter_arg, = [arg for arg in args if arg.startswith('--kernel-name=')]
assert filter_arg == ('--kernel-name=part_a|part_b' if name == 'orig' else '--kernel-name=fused')
prefixes = tuple(filter_arg.split('=', 1)[1].split('|'))
root = Path(next(s.split('=', 1)[1] for s in args if s.startswith('--output=')))
profile = root / 'OPPROF_fake'
with (root.parents[2] / 'invocation-order').open('a') as order:
    order.write(name + '\\n')
if name == 'orig':
    times = {{'part_a': range(1, 21), 'part_b': range(10, 101, 10)}}
else:
    times = {{'fused': range(5, 51, 5)}}
for kernel, durations in {{'runner_init': [999], **times}}.items():
    if not kernel.startswith(prefixes):
        continue
    for occurrence, time in reversed(list(enumerate(durations))):
        folder = profile / kernel / str(occurrence)
        folder.mkdir(parents=True)
        (folder / 'OpBasicInfo_20261216130907000.csv').write_text(
            {HEADER!r} + f'{{kernel}},{{time}},0,{{os.getpid()}},1600,1650\\n'
        )
""")
        fake.chmod(0o755)
        env = {**os.environ, "PATH": str(self.root) + os.pathsep + os.environ["PATH"]}
        result = self.run_plan(
            {
                "device_id": 0,
                "cases": [
                    {
                        "id": "test",
                        "baseline": {
                            "kernels": ["part_a", "part_b", "part_a"],
                            "argv": ["./runner", "orig", "{samples}"],
                        },
                        "candidate": {
                            "kernels": ["fused"],
                            "argv": ["./runner", "new", "{samples}"],
                        },
                    }
                ],
            },
            env=env,
        )
        self.assertEqual(result["measurement"]["repeat"], 10)
        self.assertEqual(result["measurement"]["warm_up"], 5)
        self.assertEqual(result["measurement"]["sample_mode"], "in_process")
        self.assertEqual(
            (self.root / "out" / "invocation-order").read_text().splitlines(),
            ["orig", "new"],
        )
        case = result["per_case"][0]
        self.assertEqual(
            [sample["total_us"] for sample in case["baseline"]["samples"]],
            list(range(13, 140, 14)),
        )
        self.assertEqual(
            [sample["total_us"] for sample in case["candidate"]["samples"]],
            list(range(5, 51, 5)),
        )
        self.assertAlmostEqual(case["speedup"], 76 / 27.5)
        capture = case["baseline"]["capture"]
        self.assertTrue(Path(capture["stdout"]).is_file())
        self.assertEqual(capture["return_code"], 0)

    def test_live_reports_prefix_collisions_and_missing_exact_names(self):
        fake = self.root / "msprof"
        fake.write_text(f"""#!{sys.executable}
import sys
from pathlib import Path
mode, *args = sys.argv[1:]
assert mode == 'op'
assert '--kernel-name=target' in args
root = Path(next(arg.split('=', 1)[1] for arg in args if arg.startswith('--output=')))
kernels = ['target_init', 'target'] if args[-1] == 'baseline' else ['target_init']
for kernel in kernels:
    folder = root / 'OPPROF_fake' / kernel / '0'
    folder.mkdir(parents=True)
    (folder / 'OpBasicInfo.csv').write_text({HEADER!r} + f'{{kernel}},5,0,42,1600,1650\\n')
""")
        fake.chmod(0o755)
        env = {**os.environ, "PATH": str(self.root) + os.pathsep + os.environ["PATH"]}
        case = {"id": "test"}
        for side in ("baseline", "candidate"):
            case[side] = {"kernels": ["target"], "argv": ["./runner", side]}
        result = self.run_plan(
            {"device_id": 0, "repeat": 1, "cases": [case]},
            "--profiler",
            "msprof-op",
            env=env,
            status=2,
        )
        row = result["per_case"][0]
        self.assertNotIn("speedup", row)
        for side in ("baseline", "candidate"):
            capture = row[side]["capture"]
            self.assertEqual(capture["return_code"], 0)
            self.assertIn("目标 Kernel 或次数不符", capture["error"])
            self.assertIn("target_init", capture["error"])

    def test_offline_groups_by_numeric_launch_index_and_rejects_gaps(self):
        original = self.sample("original", ["a"] * 12, list(range(1, 13)))
        candidate = self.sample("candidate", ["b"] * 12, [1] * 12)
        # Same record count, but a missing index makes sample mapping unreliable.
        (self.root / candidate / "2").rename(self.root / candidate / "12")
        result = self.run_plan(
            {
                "device_id": 0,
                "repeat": 3,
                "cases": [
                    {
                        "id": "test",
                        "baseline": {"kernels": ["a"] * 4, "capture": original},
                        "candidate": {"kernels": ["b"] * 4, "capture": candidate},
                    }
                ],
            },
            "--offline",
            status=2,
        )
        case = result["per_case"][0]
        self.assertEqual(
            [sample["total_us"] for sample in case["baseline"]["samples"]], [10, 26, 42]
        )
        self.assertIn("编号不连续", case["candidate"]["capture"]["error"])
        self.assertNotIn("speedup", case)


if __name__ == "__main__":
    unittest.main()
