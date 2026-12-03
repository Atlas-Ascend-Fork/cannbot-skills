# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------
"""归档、C0、频率与 IR locate 的纯本地回归；不依赖 NPU/msprof。"""

import contextlib
import copy
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock


ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "ops/triton-simulator-optimizer/scripts"
PROFILING = SCRIPTS / "profiling.py"
sys.path.insert(0, str(SCRIPTS))

import archive_ops  # noqa: E402
import board_ops  # noqa: E402
import ir_ops  # noqa: E402


class ArchiveContractTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.iter_dir = self.root / "output/opt_iter_1"
        self.profiling = self.iter_dir / "profiling"
        self.collection = self.profiling / "collections/board"
        self.collection.mkdir(parents=True)
        (self.collection / "board.json").write_text("{}\n", encoding="utf-8")
        self.code = self.iter_dir / "code.py"
        self.code.write_text("print('v1')\n", encoding="utf-8")
        self.code_md5 = archive_ops.md5(str(self.code))
        (self.iter_dir / "log.md").write_text(
            f"代码指纹：{self.code_md5}\n", encoding="utf-8"
        )
        verify = self.iter_dir / "verify"
        verify.mkdir()
        (verify / "verify_result.json").write_text("{}\n", encoding="utf-8")
        (verify / "perf_result.json").write_text("{}\n", encoding="utf-8")
        self.target = {"case": "c1", "kernel": "k"}
        (self.iter_dir / "analysis_target.json").write_text(
            json.dumps(self.target), encoding="utf-8"
        )
        main = (
            "\n\n".join(
                [
                    archive_ops.MAIN_SECS[0],
                    archive_ops.MAIN_SECS[1],
                    archive_ops.MAIN_SECS[2] + "\n仅供参考",
                    *archive_ops.MAIN_SECS[3:],
                ]
            )
            + "\n"
        )
        reports = {
            "final_report.md": main,
            "dual_pipeline_report.md": (
                "## 一、收敛判定\n已确认\n## 二、未掩盖根因\n无\n## 三、不可实现项\n无\n"
            ),
            "sketch_analysis_report.md": (
                "## 一、搬运冗余\n| 变量 |\n|---|\n| x |\n"
                "## 二、计算冗余\n| 变量 |\n|---|\n| x |\n"
                "## 三、流水线汇总\n| 流水线 |\n## 四、峰值缺口对拍\n| 流水线 |\n"
            ),
        }
        entries = []
        for filename, text in reports.items():
            (self.profiling / filename).write_text(text, encoding="utf-8")
            entries.append(
                {
                    "file": f"profiling/{filename}",
                    "kind": archive_ops.report_kind(filename),
                    "code_state_md5": self.code_md5,
                }
            )
        self.manifest = {
            "iter": 1,
            "code": {"file": "code.py", "md5": self.code_md5},
            "verify": {"result": "verify/verify_result.json"},
            "benchmark": {"result": "verify/perf_result.json"},
            "geomean": 1.0,
            "verdict": "optimizable",
            "profiling_flow": True,
            "analysis_target": {
                "case": "c1",
                "kernel": "k",
                "path": "analysis_target.json",
            },
            "profiling_reports": entries,
            "collections": [{"kind": "board", "path": "profiling/collections/board"}],
        }
        self.write_manifest()

    def tearDown(self):
        self.temporary.cleanup()

    def write_manifest(self, manifest=None):
        (self.iter_dir / "manifest.json").write_text(
            json.dumps(
                self.manifest if manifest is None else manifest, ensure_ascii=False
            ),
            encoding="utf-8",
        )

    def check(self, realpath=None):
        argv = ["archive check", str(self.root)]
        stdout = io.StringIO()
        with mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(stdout):
            if realpath is None:
                rc = archive_ops.check_archive_main()
            else:
                with mock.patch.object(
                    archive_ops.os.path, "realpath", side_effect=realpath
                ):
                    rc = archive_ops.check_archive_main()
        return rc, stdout.getvalue()

    def test_valid_profiling_archive_passes(self):
        rc, output = self.check()
        self.assertEqual(rc, 0, output)
        self.assertIn("PASS", output)

    def test_profiling_manifest_requires_every_contract_field(self):
        for field in archive_ops.PROFILING_REQUIRED_FIELDS:
            with self.subTest(field=field):
                manifest = copy.deepcopy(self.manifest)
                manifest.pop(field)
                self.write_manifest(manifest)
                rc, output = self.check()
                self.assertEqual(rc, 1)
                self.assertIn(field, output)
        manifest = copy.deepcopy(self.manifest)
        manifest["verdict"] = None
        self.write_manifest(manifest)
        rc, output = self.check()
        self.assertEqual(rc, 1)
        self.assertIn("不得为 null", output)

    def test_empty_profiling_archive_cannot_pass(self):
        for report in self.profiling.glob("*_report.md"):
            report.unlink()
        self.manifest["profiling_reports"] = []
        self.manifest["collections"] = []
        self.write_manifest()
        rc, output = self.check()
        self.assertEqual(rc, 1)
        self.assertIn("一主两子报告缺失", output)
        self.assertIn("collections 不能为空", output)

    def test_analysis_target_file_must_exist_and_match(self):
        self.manifest["analysis_target"]["path"] = "../analysis_target.json"
        self.write_manifest()
        rc, output = self.check()
        self.assertEqual(rc, 1)
        self.assertIn("analysis_target", output)
        self.manifest = copy.deepcopy(self.manifest)
        self.manifest["analysis_target"]["path"] = "analysis_target.json"
        (self.iter_dir / "analysis_target.json").write_text(
            json.dumps({"case": "other", "kernel": "k"}), encoding="utf-8"
        )
        self.write_manifest()
        rc, output = self.check()
        self.assertEqual(rc, 1)
        self.assertIn("case 与 manifest 不一致", output)

    def test_explicit_non_profiling_round_remains_compatible(self):
        # 老合法非 profiling 轮次没有 profiling 专用字段，也不应被要求补一主两子报告。
        self.write_manifest(
            {"iter": 1, "code": {"md5": self.code_md5}, "profiling_flow": False}
        )
        rc, output = self.check()
        self.assertEqual(rc, 0, output)
        self.assertIn("PASS", output)

    def test_report_registration_is_bidirectional(self):
        manifest = copy.deepcopy(self.manifest)
        manifest["profiling_reports"] = [
            entry
            for entry in manifest["profiling_reports"]
            if entry["kind"] != "dual_pipeline"
        ]
        self.write_manifest(manifest)
        rc, output = self.check()
        self.assertEqual(rc, 1)
        self.assertIn("未登记", output)

        manifest = copy.deepcopy(self.manifest)
        manifest["profiling_reports"].append(
            {
                "file": "profiling/missing_report.md",
                "kind": "main",
                "code_state_md5": self.code_md5,
            }
        )
        self.write_manifest(manifest)
        rc, output = self.check()
        self.assertEqual(rc, 1)
        self.assertIn("报告不存在", output)

    def test_report_path_rejects_parent_and_realpath_escape(self):
        manifest = copy.deepcopy(self.manifest)
        manifest["profiling_reports"][0]["file"] = "../outside_report.md"
        self.write_manifest(manifest)
        rc, output = self.check()
        self.assertEqual(rc, 1)
        self.assertIn("路径越界", output)

        self.write_manifest()
        original_realpath = os.path.realpath
        final_report = self.profiling / "final_report.md"

        def escaped(path):
            if os.path.abspath(path) == str(final_report):
                return str(self.root / "outside_report.md")
            return original_realpath(path)

        rc, output = self.check(realpath=escaped)
        self.assertEqual(rc, 1)
        self.assertIn("路径越界", output)

    def test_report_kind_and_current_code_fingerprint_are_checked(self):
        for field, value, expected in (
            ("kind", "sketch_analysis", "kind"),
            ("code_state_md5", "0" * 10, "code_state_md5"),
        ):
            with self.subTest(field=field):
                manifest = copy.deepcopy(self.manifest)
                manifest["profiling_reports"][0][field] = value
                self.write_manifest(manifest)
                rc, output = self.check()
                self.assertEqual(rc, 1)
                self.assertIn(expected, output)


class CaptureFailClosedTests(unittest.TestCase):
    def test_negative_and_contradictory_fields_override_complete(self):
        capture = {
            "verdict": "complete",
            "mode": "full",
            "partial": False,
            "artifacts_complete": True,
            "execution_complete": True,
            "done_seen": True,
            "window_interrupted": False,
            "failure_reason": "",
            "per_side_csv": {"cube": {"complete": True}, "vector": {"complete": True}},
        }
        self.assertTrue(archive_ops._capture_complete(capture))
        mutations = (
            {"done_seen": False},
            {"window_interrupted": True},
            {"hard_cap_hit": True},
            {"execution_complete": True, "done_seen": False},
            {
                "per_side_csv": {
                    "cube": {"complete": False},
                    "vector": {"complete": True},
                }
            },
            {"partial": 1},
            {"failure_reason": "timeout"},
        )
        for mutation in mutations:
            with self.subTest(mutation=mutation):
                self.assertFalse(archive_ops._capture_complete({**capture, **mutation}))
        self.assertTrue(
            archive_ops._capture_complete({"mode": "full", "verdict": "complete"})
        )
        self.assertFalse(
            archive_ops._capture_complete(
                {"mode": "full", "verdict": "complete", "done_seen": False}
            )
        )


class CurrentCodeVerdictTests(unittest.TestCase):
    def run_target(self, fingerprint="missing", recorded="same"):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            code = root / "code.py"
            code.write_text("print('current')\n", encoding="utf-8")
            current = hashlib.md5(code.read_bytes(), usedforsecurity=False).hexdigest()
            recorded_md5 = current[:10] if recorded == "same" else "0" * 10
            board = root / "board.json"
            board.write_text(
                json.dumps(
                    {
                        "total_us": 15,
                        "kernels": [
                            {"op_name": "a", "task_duration_us": 10, "valid": True},
                            {"op_name": "b", "task_duration_us": 5, "valid": True},
                        ],
                    }
                ),
                encoding="utf-8",
            )
            verdicts = root / "verdicts.json"
            verdicts.write_text(
                json.dumps(
                    {
                        "a": {
                            "status": "exhausted",
                            "code_md5": recorded_md5,
                            "round": "opt_iter_0",
                        }
                    }
                ),
                encoding="utf-8",
            )
            out = root / "target.json"
            argv = [
                "collect target",
                "--board-json",
                str(board),
                "--case",
                "c1",
                "--verdicts",
                str(verdicts),
                "--out",
                str(out),
            ]
            if fingerprint == "file":
                argv += ["--code-file", str(code)]
            elif fingerprint == "same":
                argv += ["--code-md5", current]
            elif fingerprint == "different":
                argv += ["--code-md5", "1" * 10]
            elif fingerprint == "invalid":
                argv += ["--code-md5", "not-a-md5"]
            with (
                mock.patch.object(sys, "argv", argv),
                contextlib.redirect_stdout(io.StringIO()),
                self.assertRaises(SystemExit) as raised,
            ):
                board_ops.select_analysis_target_main()
            if fingerprint == "invalid":
                return raised.exception.code, None
            return raised.exception.code, json.loads(out.read_text(encoding="utf-8"))

    def test_exhausted_skips_only_with_same_current_code(self):
        rc, result = self.run_target(fingerprint="file")
        self.assertEqual(rc, 0)
        self.assertEqual(result["kernel"], "b")
        self.assertEqual(result["skipped"][0]["kernel"], "a")
        self.assertFalse(result["exhausted_ignored"])

    def test_changed_code_does_not_inherit_exhausted(self):
        rc, result = self.run_target(fingerprint="different", recorded="same")
        self.assertEqual(rc, 0)
        self.assertEqual(result["kernel"], "a")
        self.assertIn("不一致", result["exhausted_ignored"][0]["reason"])

    def test_missing_current_fingerprint_does_not_skip(self):
        rc, result = self.run_target(fingerprint="missing")
        self.assertEqual(rc, 0)
        self.assertEqual(result["kernel"], "a")
        self.assertIn("未提供当前代码指纹", result["exhausted_ignored"][0]["reason"])

    def test_invalid_explicit_fingerprint_is_rejected(self):
        rc, result = self.run_target(fingerprint="invalid")
        self.assertNotEqual(rc, 0)
        self.assertIsNone(result)


class FrequencyAndRooflineTests(unittest.TestCase):
    def test_rated_frequency_is_parsed_and_downclocking_is_detected(self):
        with tempfile.TemporaryDirectory() as tmp:
            kernel_dir = Path(tmp) / "OPPROF_t/k/0"
            kernel_dir.mkdir(parents=True)
            (kernel_dir / "OpBasicInfo.csv").write_text(
                "Op Name,Task Duration(us),Current Freq,Rated Freq\nk,10,1200,1800\n",
                encoding="utf-8",
            )
            record = board_ops.parse_kernel(str(kernel_dir))
        self.assertEqual(record["freq"], 1200)
        self.assertEqual(record["rated_freq"], 1800)
        issues = board_ops.check_kernel(record, board_ops.DEFAULT_TH)
        self.assertTrue(any(issue["type"] == "降频" for issue in issues))

    def test_missing_rated_frequency_is_explicitly_not_covered(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            board = root / "board.json"
            board.write_text(
                json.dumps(
                    {
                        "kernels": [
                            {"op_name": "k", "valid": True, "freq": 1200},
                        ]
                    }
                ),
                encoding="utf-8",
            )
            output = root / "issues.json"
            argv = ["side-issues", "--board-json", str(board), "--json", str(output)]
            stdout = io.StringIO()
            with (
                mock.patch.object(sys, "argv", argv),
                contextlib.redirect_stdout(stdout),
                self.assertRaises(SystemExit) as raised,
            ):
                board_ops.board_side_issues_main()
            self.assertEqual(raised.exception.code, 0)
            result = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(result["issues"], [])
            self.assertEqual(result["frequency_checks"][0]["status"], "not_covered")
            self.assertIn("未覆盖", stdout.getvalue())
            self.assertNotIn("四阈值均通过", stdout.getvalue())

    def test_roofline_raw_advice_is_not_mislabelled_as_workflow_bound(self):
        with tempfile.TemporaryDirectory() as tmp:
            kernel_dir = Path(tmp) / "OPPROF_t/k/0"
            kernel_dir.mkdir(parents=True)
            (kernel_dir / "OpBasicInfo.csv").write_text(
                "Op Name,Task Duration(us)\nk,10\n", encoding="utf-8"
            )
            (kernel_dir / "PipeUtilization.csv").write_text(
                "sub_block_id,aiv_time(us),aiv_vec_ratio\nvector0,5,30\n",
                encoding="utf-8",
            )
            result = board_ops.analyze_kernel(str(kernel_dir), None)
        self.assertEqual(
            result["raw_roofline_advice"], "latency bound: pipeline caused"
        )
        self.assertEqual(result["verdict"], result["raw_roofline_advice"])
        self.assertIn("非 board_bound/仿真 bound", result["verdict_semantics"])


class IrLocateJsonTests(unittest.TestCase):
    def test_cli_json_stdout_and_legacy_text_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "kernel.py"
            source.write_text("x = 1\n", encoding="utf-8")
            mlir = root / "kernel.mlir"
            mlir.write_text(
                f'#loc1 = loc("{source.as_posix()}":1:2)\n'
                "%0 = tt.load %arg0 : !tt.ptr<f32> loc(#loc1)\n",
                encoding="utf-8",
            )
            argv = ["ir locate", str(mlir)]
            text = io.StringIO()
            with mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(text):
                ir_ops.ir_loc_resolver_main()
            self.assertIn("## loc 统计", text.getvalue())
            self.assertIn("tt.load", text.getvalue())

            process = subprocess.run(
                [
                    sys.executable,
                    "-X",
                    "utf8",
                    "-B",
                    str(PROFILING),
                    "ir",
                    "locate",
                    str(mlir),
                    "--json",
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=30,
            )
            self.assertEqual(process.returncode, 0, process.stderr)
            result = json.loads(process.stdout)
            self.assertEqual(result["loc_stats"]["definitions"], 1)
            self.assertEqual(result["rows"][0]["op"], "tt.load")
            self.assertEqual(result["rows"][0]["source"]["statement"], "x = 1")

            output = root / "locate.json"
            text = io.StringIO()
            with (
                mock.patch.object(
                    sys, "argv", ["ir locate", str(mlir), "--json", str(output)]
                ),
                contextlib.redirect_stdout(text),
            ):
                ir_ops.ir_loc_resolver_main()
            self.assertIn("## loc 统计", text.getvalue())
            self.assertEqual(
                json.loads(output.read_text(encoding="utf-8"))["rows"][0]["lid"], 1
            )


if __name__ == "__main__":
    unittest.main()
