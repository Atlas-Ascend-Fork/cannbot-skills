# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------
"""Simulator → Profiling 整轮交接契约；全部使用微小伪产物，不依赖 NPU。"""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
SIM_SCRIPTS = ROOT / "ops/triton-simulator-optimizer/scripts"
PROFILING = ROOT / "ops/triton-simulator-optimizer/scripts/profiling.py"
BUILD_INDEX = SIM_SCRIPTS / "build_sim_index.py"


def file_hash(path, algorithm="sha256"):
    return hashlib.new(algorithm, path.read_bytes()).hexdigest()


class ArtifactHandoffTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.round_dir = self.root / "simulator/rounds1"
        self.out_dir = self.round_dir / "round1__k"
        self.iter_dir = self.root / "output/opt_iter_1"
        self.code = self.iter_dir / "code.py"
        self.iter_dir.mkdir(parents=True)
        self.code.write_text('print("implementation-v1")\n', encoding="utf-8")
        self.impl_sha256 = file_hash(self.code)
        self.code_md5 = file_hash(self.code, "md5")[:10]
        for side in ("cubecore0", "veccore0"):
            core = self.out_dir / f"OPPROF_test/simulator/core0.{side}"
            core.mkdir(parents=True)
            (core / "core0_instr_exe.csv").write_text(
                "pc,count\n0x0,1\n", encoding="utf-8"
            )
            (core / "core0_code_exe.csv").write_text(
                "line,count\n1,1\n", encoding="utf-8"
            )
            (core / "trace.json").write_text('{"traceEvents": []}\n', encoding="utf-8")
            (core / "visualize_data.bin").write_bytes(b"visualize")
        (self.out_dir / "collection_meta.json").write_text(
            json.dumps(
                {
                    "kernel": "k",
                    "sim_mode": "real",
                    "source_workload": {"case_idx": 1},
                }
            ),
            encoding="utf-8",
        )
        self.capture_path = self.out_dir / "capture_status.json"
        self.capture_path.write_text(
            json.dumps(
                {
                    "mode": "full",
                    "strategy": "windowed",
                    "partial": False,
                    "window_interrupted": False,
                    "done_seen": True,
                    "artifacts_complete": True,
                    "execution_complete": True,
                    "per_side_csv": {
                        "cube": {"complete": True},
                        "vector": {"complete": True},
                    },
                    "verdict": "complete",
                    "failure_reason": "",
                    "timeout_sec": 180,
                    "cann_version": "test-cann",
                }
            ),
            encoding="utf-8",
        )
        (self.round_dir / "log").mkdir()
        (self.round_dir / "log/round1__k.log").write_text(
            "capture complete\n", encoding="utf-8"
        )
        selection = {
            "op": "demo",
            "impl": str(self.code),
            "task": "task.py",
            "impl_sha256": self.impl_sha256,
            "task_sha256": "0" * 64,
            "kernels": {
                "k": {
                    "status": "ready",
                    "source": {"case_idx": 1, "workload": {"total_numel": 1}},
                    "dispatch_path": ["k"],
                    "active_driver": "real",
                    "shrunk": None,
                    "driver": "sim_case__k.py",
                    "driver_shrunk": None,
                }
            },
        }
        (self.round_dir / "sim_selection.json").write_text(
            json.dumps(selection), encoding="utf-8"
        )
        (self.round_dir / "sim_dispatch_matrix.json").write_text(
            '{"op": "demo"}\n', encoding="utf-8"
        )
        self.manifest_path = self.iter_dir / "manifest.json"
        self.write_manifest()
        (self.iter_dir / "log.md").write_text(
            f"代码指纹：{self.code_md5}\n", encoding="utf-8"
        )
        board = self.iter_dir / "profiling/collections/board"
        board.mkdir(parents=True)
        (board / "placeholder.json").write_text("{}\n", encoding="utf-8")
        self.build_index()

    def tearDown(self):
        self.temporary.cleanup()

    def write_manifest(self):
        manifest = {
            "iter": 1,
            "code": {"file": "code.py", "md5": self.code_md5},
            "profiling_flow": False,
            "profiling_reports": [],
            "collections": [{"kind": "board", "path": "profiling/collections/board"}],
        }
        self.manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    def build_index(self, *extra, expected=0):
        result = subprocess.run(
            [
                sys.executable,
                "-B",
                str(BUILD_INDEX),
                "--workdir",
                str(self.round_dir),
                *extra,
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=30,
        )
        self.assertEqual(result.returncode, expected, result.stderr or result.stdout)
        return result

    def import_round(self, copy=True, expected=0):
        command = [
            sys.executable,
            "-B",
            str(PROFILING),
            "archive",
            "import-simulator",
            str(self.root),
            "output/opt_iter_1",
            "--round",
            "round1",
        ]
        if copy:
            command.append("--copy")
        result = subprocess.run(
            command, capture_output=True, text=True, encoding="utf-8", timeout=30
        )
        self.assertEqual(result.returncode, expected, result.stderr or result.stdout)
        return result

    def check_archive(self, expected=0):
        result = subprocess.run(
            [sys.executable, "-B", str(PROFILING), "archive", "check", str(self.root)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=30,
        )
        self.assertEqual(result.returncode, expected, result.stdout + result.stderr)
        return result

    def manifest(self):
        return json.loads(self.manifest_path.read_text(encoding="utf-8"))

    def simulator_entry(self):
        return next(
            c for c in self.manifest()["collections"] if c.get("kind") == "simulator"
        )

    def source_index(self):
        return json.loads(
            (self.round_dir / "sim_index.json").read_text(encoding="utf-8")
        )

    def test_copy_import_is_complete_idempotent_and_preserves_other_entries(self):
        result = self.import_round()
        self.assertEqual(json.loads(result.stdout)["link_mode"], "copy")
        entry = self.simulator_entry()
        self.assertEqual(entry["path"], "profiling/collections/simulator/rounds1")
        self.assertEqual(entry["source_path"], "simulator/rounds1")
        self.assertEqual(entry["impl_sha256"], self.impl_sha256)
        self.assertEqual(entry["code_state_md5"], self.code_md5)
        self.assertIn(
            {"kind": "board", "path": "profiling/collections/board"},
            self.manifest()["collections"],
        )
        collection = self.source_index()["rounds"]["round1"]["collections"][0]
        self.assertEqual(collection["status"], "collected")
        self.assertEqual(collection["artifacts"]["log"], "log/round1__k.log")
        self.assertTrue(collection["artifacts"]["trace_json"].endswith("trace.json"))
        self.assertTrue(
            collection["artifacts"]["visualize_data"].endswith("visualize_data.bin")
        )
        self.check_archive()
        self.import_round()
        self.assertEqual(len(self.manifest()["collections"]), 2)
        self.check_archive()

    def test_copy_archive_is_self_contained(self):
        self.import_round()
        self.round_dir.rename(self.root / "simulator/source-removed")
        self.check_archive()

    def test_link_import_records_link_mode(self):
        if os.name == "nt":
            self.skipTest("Windows 创建目录软链需要额外权限；copy 路径已覆盖")
        self.import_round(copy=False)
        destination = self.iter_dir / self.simulator_entry()["path"]
        self.assertTrue(destination.is_symlink())
        self.check_archive()

    def test_missing_trace_marks_collection_failed_and_blocks_import(self):
        for trace in self.out_dir.rglob("trace.json"):
            trace.unlink()
        self.build_index()
        collection = self.source_index()["rounds"]["round1"]["collections"][0]
        self.assertEqual(collection["status"], "failed")
        result = self.import_round(expected=1)
        self.assertIn("status=failed", result.stdout + result.stderr)

    def test_missing_cube_csv_marks_collection_failed_and_blocks_import(self):
        cube_instr = next(
            path
            for path in self.out_dir.rglob("*_instr_exe.csv")
            if "cubecore" in str(path)
        )
        cube_instr.unlink()
        self.build_index()
        collection = self.source_index()["rounds"]["round1"]["collections"][0]
        self.assertEqual(collection["status"], "failed")
        self.assertFalse(collection["artifacts"]["per_side_csv"]["cube"]["complete"])
        result = self.import_round(expected=1)
        self.assertIn("status=failed", result.stdout + result.stderr)

    def test_capture_verdict_is_part_of_collected_gate(self):
        self.capture_path.write_text(
            '{"mode": "partial", "verdict": "fail"}\n', encoding="utf-8"
        )
        self.build_index()
        collection = self.source_index()["rounds"]["round1"]["collections"][0]
        self.assertEqual(collection["status"], "failed")
        self.import_round(expected=1)

    def test_legacy_partial_complete_is_rejected(self):
        self.capture_path.write_text(
            '{"mode": "partial", "verdict": "complete"}\n', encoding="utf-8"
        )
        self.build_index()
        collection = self.source_index()["rounds"]["round1"]["collections"][0]
        self.assertEqual(collection["status"], "failed")
        self.import_round(expected=1)

    def test_legacy_full_complete_remains_compatible(self):
        self.capture_path.write_text(
            '{"mode": "full", "verdict": "complete"}\n', encoding="utf-8"
        )
        self.build_index()
        collection = self.source_index()["rounds"]["round1"]["collections"][0]
        self.assertEqual(collection["status"], "collected")
        self.import_round()
        self.check_archive()

    def test_partial_flag_rejected_even_with_new_complete_fields(self):
        capture = json.loads(self.capture_path.read_text(encoding="utf-8"))
        capture["mode"] = "partial"
        capture["partial"] = True
        self.capture_path.write_text(json.dumps(capture), encoding="utf-8")
        self.build_index()
        collection = self.source_index()["rounds"]["round1"]["collections"][0]
        self.assertEqual(collection["status"], "failed")
        self.import_round(expected=1)

    def test_execution_incomplete_is_rejected_despite_complete_artifacts(self):
        capture = json.loads(self.capture_path.read_text(encoding="utf-8"))
        capture["execution_complete"] = False
        capture["done_seen"] = False
        self.capture_path.write_text(json.dumps(capture), encoding="utf-8")
        self.build_index()
        collection = self.source_index()["rounds"]["round1"]["collections"][0]
        self.assertEqual(collection["status"], "failed")
        self.import_round(expected=1)

    def test_sim_index_capture_is_checked_independently(self):
        index_path = self.round_dir / "sim_index.json"
        index = self.source_index()
        index["rounds"]["round1"]["collections"][0]["capture"]["execution_complete"] = (
            False
        )
        index_path.write_text(json.dumps(index), encoding="utf-8")
        result = self.import_round(expected=1)
        self.assertIn(
            "capture 未同时证明产物完整与执行完整", result.stdout + result.stderr
        )

    def test_disk_capture_is_checked_independently_after_import(self):
        self.import_round()
        imported = self.iter_dir / self.simulator_entry()["path"]
        capture_path = imported / "round1__k/capture_status.json"
        capture = json.loads(capture_path.read_text(encoding="utf-8"))
        capture["execution_complete"] = False
        capture_path.write_text(json.dumps(capture), encoding="utf-8")
        result = self.check_archive(expected=1)
        self.assertIn(
            "磁盘 capture_status.json 未同时证明产物完整与执行完整", result.stdout
        )

    def test_failed_and_pending_rounds_cannot_be_imported(self):
        index_path = self.round_dir / "sim_index.json"
        for status in ("failed", "pending"):
            with self.subTest(status=status):
                index = self.source_index()
                index["rounds"]["round1"]["collections"][0]["status"] = status
                index_path.write_text(json.dumps(index), encoding="utf-8")
                result = self.import_round(expected=1)
                self.assertIn(f"status={status}", result.stdout + result.stderr)

    @unittest.skipIf(os.name == "nt", "requires POSIX bash/msprof process semantics")
    def test_round_tag_mismatch_is_rejected(self):
        result = self.build_index("--tag", "round2", expected=2)
        self.assertIn("不一致", result.stderr)
        case = self.round_dir / "case.py"
        case.write_text("#!/usr/bin/env python3\n", encoding="utf-8")
        result = subprocess.run(
            [
                "bash",
                str(SIM_SCRIPTS / "collect.sh"),
                "--case",
                str(case),
                "--kernel",
                "k",
                "--tag",
                "round2",
            ],
            cwd=self.round_dir,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=30,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("不一致", result.stdout + result.stderr)

    def test_code_sha256_mismatch_blocks_import(self):
        self.code.write_text('print("implementation-v2")\n', encoding="utf-8")
        self.code_md5 = file_hash(self.code, "md5")[:10]
        self.write_manifest()
        result = self.import_round(expected=1)
        self.assertIn("SHA-256", result.stdout + result.stderr)

    def test_broken_link_is_an_archive_error(self):
        if os.name == "nt":
            self.skipTest("Windows 创建目录软链需要额外权限；copy 路径已覆盖")
        self.import_round(copy=False)
        destination = self.iter_dir / self.simulator_entry()["path"]
        destination.unlink()
        destination.symlink_to("missing-round", target_is_directory=True)
        result = self.check_archive(expected=1)
        self.assertIn("软链断裂", result.stdout)

    def test_collection_path_escape_is_an_archive_error(self):
        self.import_round()
        manifest = self.manifest()
        entry = next(c for c in manifest["collections"] if c.get("kind") == "simulator")
        entry["path"] = "../../outside"
        self.manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        result = self.check_archive(expected=1)
        self.assertIn("path", result.stdout)

    def test_unregistered_existing_destination_is_not_overwritten(self):
        destination = self.iter_dir / "profiling/collections/simulator/rounds1"
        destination.mkdir(parents=True)
        (destination / "keep.txt").write_text("keep\n", encoding="utf-8")
        result = self.import_round(expected=1)
        self.assertIn("禁止自动覆盖", result.stderr)
        self.assertEqual(
            (destination / "keep.txt").read_text(encoding="utf-8"), "keep\n"
        )

    def test_deleted_imported_artifact_is_an_archive_error(self):
        self.import_round()
        imported = self.iter_dir / self.simulator_entry()["path"]
        imported_index = json.loads(
            (imported / "sim_index.json").read_text(encoding="utf-8")
        )
        visualize_relative = imported_index["rounds"]["round1"]["collections"][0][
            "artifacts"
        ]["visualize_data"]
        visualize = imported / visualize_relative
        self.assertTrue(visualize.is_file())
        visualize.unlink()
        result = self.check_archive(expected=1)
        self.assertIn("visualize_data", result.stdout)

    def test_driver_templates_emit_standalone_done_line(self):
        sources = [
            (SIM_SCRIPTS / "select_sim_case.py").read_text(encoding="utf-8"),
            (
                ROOT
                / "ops/triton-simulator-optimizer/references/examples/sim_case_simbudget_template.py"
            ).read_text(encoding="utf-8"),
        ]
        for source in sources:
            with self.subTest(source=source[:40]):
                self.assertRegex(source, r'print\("DONE"(?:,\s*flush=True)?\)')
                self.assertNotIn('print("DONE", tuple', source)

    @unittest.skipIf(os.name == "nt", "requires POSIX bash/msprof process semantics")
    def test_collect_all_runs_inside_requested_round_directory(self):
        workdir = self.root / "simulator/rounds2"
        workdir.mkdir(parents=True)
        case = workdir / "case.py"
        case.write_text("#!/usr/bin/env python3\nprint('DONE')\n", encoding="utf-8")
        fake_bin = self.root / "bin"
        fake_bin.mkdir()
        fake_msprof = fake_bin / "msprof"
        fake_msprof.write_text(
            """#!/usr/bin/env bash
out=""
while [ $# -gt 0 ]; do
  case "$1" in
    --output=*) out="${1#*=}" ;;
  esac
  shift
done
for side in cubecore0 veccore0; do
  core="$out/OPPROF_fake/core0.$side"
  mkdir -p "$core"
  printf 'pc,count\\n0,1\\n' > "$core/k_instr_exe.csv"
  printf 'line,count\\n1,1\\n' > "$core/k_code_exe.csv"
  printf '{\"traceEvents\":[]}\\n' > "$core/trace.json"
  printf 'bin\\n' > "$core/visualize_data.bin"
done
printf 'DONE\\n'
""",
            encoding="utf-8",
        )
        fake_msprof.chmod(0o755)
        env = dict(
            os.environ,
            PATH=f"{fake_bin}{os.pathsep}{os.environ.get('PATH', '')}",
            SOC_VERSION="fake-soc",
        )
        command = [
            "bash",
            str(SIM_SCRIPTS / "collect_all.sh"),
            "--kernels",
            "k",
            "--case-template",
            "case.py",
            "--workdir",
            "simulator/rounds2",
            "--jobs",
            "1",
            "--timeout",
            "0",
            "--skip-env",
        ]
        result = subprocess.run(
            command,
            cwd=self.root,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        capture_path = workdir / "round2__k/capture_status.json"
        self.assertTrue(capture_path.is_file())
        capture = json.loads(capture_path.read_text(encoding="utf-8"))
        self.assertEqual(capture["mode"], "full")
        self.assertFalse(capture["partial"])
        self.assertTrue((workdir / "log/round2__k.log").is_file())
        self.assertFalse((self.root / "round2__k").exists())

        stale = workdir / "round2__k/stale.txt"
        stale.write_text("must be removed before recollection\n", encoding="utf-8")
        result = subprocess.run(
            command,
            cwd=self.root,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertFalse(stale.exists())
        self.assertTrue(capture_path.is_file())

    @unittest.skipIf(os.name == "nt", "requires POSIX bash/msprof process semantics")
    def test_collect_without_done_fails_and_records_status(self):
        workdir = self.root / "simulator/rounds2"
        workdir.mkdir(parents=True)
        (workdir / "case.py").write_text(
            "#!/usr/bin/env python3\nprint('DONE')\n", encoding="utf-8"
        )
        fake_bin = self.root / "bin"
        fake_bin.mkdir()
        fake_msprof = fake_bin / "msprof"
        fake_msprof.write_text(
            """#!/usr/bin/env bash
out=""
while [ $# -gt 0 ]; do
  case "$1" in
    --output=*) out="${1#*=}" ;;
  esac
  shift
done
for side in cubecore0 veccore0; do
  core="$out/OPPROF_fake/core0.$side"
  mkdir -p "$core"
  printf 'pc,count\\n0,1\\n' > "$core/k_instr_exe.csv"
  printf 'line,count\\n1,1\\n' > "$core/k_code_exe.csv"
  printf '{\"traceEvents\":[]}\\n' > "$core/trace.json"
  printf 'bin\\n' > "$core/visualize_data.bin"
done
""",
            encoding="utf-8",
        )
        fake_msprof.chmod(0o755)
        env = dict(
            os.environ,
            PATH=f"{fake_bin}{os.pathsep}{os.environ.get('PATH', '')}",
            SOC_VERSION="fake-soc",
        )
        result = subprocess.run(
            [
                "bash",
                str(SIM_SCRIPTS / "collect_all.sh"),
                "--kernels",
                "k",
                "--case-template",
                "case.py",
                "--workdir",
                "simulator/rounds2",
                "--jobs",
                "1",
                "--timeout",
                "0",
                "--skip-env",
            ],
            cwd=self.root,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=30,
        )
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        capture_path = workdir / "round2__k/capture_status.json"
        self.assertTrue(capture_path.is_file())
        capture = json.loads(capture_path.read_text(encoding="utf-8"))
        self.assertEqual(capture["verdict"], "fail")
        self.assertEqual(capture["failure_reason"], "missing_done")
        self.assertTrue(capture["artifacts_complete"])
        self.assertFalse(capture["execution_complete"])

    @unittest.skipIf(os.name == "nt", "requires POSIX bash/msprof process semantics")
    def test_collect_all_rejects_kernel_path_traversal(self):
        workdir = self.root / "simulator/rounds2"
        workdir.mkdir(parents=True)
        (workdir / "case.py").write_text("#!/usr/bin/env python3\n", encoding="utf-8")
        outside = self.root / "simulator/escape"
        outside.mkdir()
        keep = outside / "keep.txt"
        keep.write_text("keep\n", encoding="utf-8")
        result = subprocess.run(
            [
                "bash",
                str(SIM_SCRIPTS / "collect_all.sh"),
                "--kernels",
                "../../../escape",
                "--case-template",
                "case.py",
                "--workdir",
                "simulator/rounds2",
                "--skip-env",
            ],
            cwd=self.root,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=30,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("非法 kernel 名称", result.stdout + result.stderr)
        self.assertEqual(keep.read_text(encoding="utf-8"), "keep\n")


if __name__ == "__main__":
    unittest.main()
