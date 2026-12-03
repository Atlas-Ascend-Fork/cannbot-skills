# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""triton-simulator-optimizer 采集/复用门禁回归；fake msprof 不访问 NPU。"""

import importlib.util
import copy
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import types
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "ops/triton-simulator-optimizer/scripts"
BASH = shutil.which("bash")
if BASH is None and os.name == "nt":
    git_bash = Path("C:/Program Files/Git/bin/bash.exe")
    if git_bash.is_file():
        BASH = str(git_bash)


def shell_path(path):
    """Git Bash 接受 C:/...；POSIX 原样返回。"""
    return str(path).replace("\\", "/")


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# 纯函数门禁测试不应要求安装 torch；仅在当前 UT 环境缺失时注入导入期 stub。
_torch_stub = None
if importlib.util.find_spec("torch") is None:
    _torch_stub = types.ModuleType("torch")
    _torch_stub.Tensor = type("Tensor", (), {})
    _torch_stub.manual_seed = lambda _seed: None
    _torch_stub.npu = types.SimpleNamespace(manual_seed=lambda _seed: None)
with mock.patch.dict(sys.modules, {"torch": _torch_stub} if _torch_stub else {}):
    probe = load_module("simulator_regression_probe", SCRIPTS / "dispatch_probe.py")
    select = load_module("simulator_regression_select", SCRIPTS / "select_sim_case.py")
build = load_module("simulator_regression_build", SCRIPTS / "build_sim_index.py")
archive = load_module(
    "simulator_regression_archive",
    ROOT / "ops/triton-simulator-optimizer/scripts/archive_ops.py",
)


class DispatchReuseTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.impl = self.root / "impl.py"
        self.task = self.root / "task.py"
        self.task_json = self.root / "task.json"
        self.impl.write_text("# impl\n", encoding="utf-8")
        self.task.write_text(
            "def get_input_groups():\n    return []\n", encoding="utf-8"
        )
        self.task_json.write_text('{"shape": 1}\n', encoding="utf-8")
        self.original_detect = probe.detect_probe_env

        def known_env(impl_path, task_path):
            env = self.original_detect(impl_path, task_path)
            env.update(
                device_name="fake-device", cann_version="fake-cann", probed_at="fixed"
            )
            return env

        self.known_env = known_env
        self.env = known_env(str(self.impl), str(self.task))

    def tearDown(self):
        self.temporary.cleanup()

    def matrix(self, env=None):
        return {
            "probe_env": env or self.env,
            "total_cases": 1,
            "probed_cases": 1,
            "cases": [
                {
                    "case_idx": 1,
                    "ok": True,
                    "kernels": {"k": {"launch_count": 1}},
                    "dispatch_path": ["k"],
                }
            ],
        }

    def reuse(self, matrix):
        previous = self.root / "previous.json"
        output = self.root / "output.json"
        previous.write_text(json.dumps(matrix), encoding="utf-8")
        with mock.patch.object(probe, "detect_probe_env", self.known_env):
            reused = probe.try_reuse_matrix(
                str(previous), str(output), str(self.impl), str(self.task)
            )
        return reused, output

    def test_complete_matrix_with_stable_json_can_be_reused(self):
        reused, output = self.reuse(self.matrix())
        self.assertTrue(reused)
        self.assertEqual(
            json.loads(output.read_text(encoding="utf-8"))["cases"][0]["case_idx"], 1
        )

    def test_changed_companion_json_blocks_reuse(self):
        previous = self.matrix()
        self.task_json.write_text('{"shape": 999}\n', encoding="utf-8")
        reused, output = self.reuse(previous)
        self.assertFalse(reused)
        self.assertFalse(output.exists())

    def test_missing_companion_json_blocks_reuse(self):
        previous = self.matrix()
        self.task_json.unlink()
        reused, output = self.reuse(previous)
        self.assertFalse(reused)
        self.assertFalse(output.exists())

    def test_old_fingerprint_without_json_hash_blocks_reuse(self):
        previous = self.matrix()
        del previous["probe_env"]["task_json_sha256"]
        reused, _ = self.reuse(previous)
        self.assertFalse(reused)

    def test_partial_matrix_blocks_reuse(self):
        previous = self.matrix()
        previous.update(total_cases=2, probed_cases=1)
        reused, _ = self.reuse(previous)
        self.assertFalse(reused)

    def test_failed_case_blocks_reuse(self):
        previous = self.matrix()
        previous["cases"][0]["ok"] = False
        reused, _ = self.reuse(previous)
        self.assertFalse(reused)

    def test_single_case_without_json_has_explicit_fingerprint(self):
        self.task.write_text("def get_inputs():\n    return []\n", encoding="utf-8")
        self.task_json.unlink()
        env = self.known_env(str(self.impl), str(self.task))
        self.assertEqual(env["task_json_sha256"], "not-applicable")


class SelectionTests(unittest.TestCase):
    def test_pinned_case_must_trigger_target_kernel(self):
        matrix = {
            "cases": [
                {
                    "case_idx": 1,
                    "ok": True,
                    "kernels": {"k": {"launch_count": 1}},
                    "dispatch_path": ["k"],
                    "workload": {"total_numel": 10},
                },
                {
                    "case_idx": 2,
                    "ok": True,
                    "kernels": {"other": {"launch_count": 1}},
                    "dispatch_path": ["other"],
                    "workload": {"total_numel": 20},
                },
            ]
        }
        with self.assertRaisesRegex(ValueError, "未成功触发目标 kernel k"):
            select.build_selection(matrix, ["k"], pinned_case=2)


class ArtifactIndexTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.round = Path(self.temporary.name) / "rounds1"
        self.out = self.round / "round1__k"
        (self.round / "log").mkdir(parents=True)
        (self.round / "log/round1__k.log").write_text("DONE\n", encoding="utf-8")
        self.selection = {
            "impl_sha256": "a" * 64,
            "task_sha256": "b" * 64,
            "kernels": {
                "k": {
                    "status": "ready",
                    "source": {"case_idx": 1, "workload": {"total_numel": 1}},
                    "dispatch_path": ["k"],
                    "active_driver": "real",
                    "shrunk": None,
                }
            },
        }

    def tearDown(self):
        self.temporary.cleanup()

    def write_side(self, side):
        core_name = "cubecore" if side == "cube" else "veccore"
        core = self.out / f"OPPROF_fake/simulator/core0.{core_name}0"
        core.mkdir(parents=True, exist_ok=True)
        (core / f"core0.{core_name}0_instr_exe.csv").write_text(
            "pc,count\n0,1\n", encoding="utf-8"
        )
        (core / f"core0.{core_name}0_code_exe.csv").write_text(
            "line,count\n1,1\n", encoding="utf-8"
        )
        (core / "trace.json").write_text("{}\n", encoding="utf-8")
        (core / "visualize_data.bin").write_bytes(b"visualize")

    def write_capture(self, per_side=None):
        capture = {
            "mode": "full",
            "verdict": "complete",
            "partial": False,
            "artifacts_complete": True,
            "execution_complete": True,
        }
        capture["soc_version"] = "Ascend950DT_9582"
        if per_side is not None:
            capture["per_side_csv"] = per_side
        self.out.mkdir(parents=True, exist_ok=True)
        (self.out / "capture_status.json").write_text(
            json.dumps(capture), encoding="utf-8"
        )

    def build_one(self):
        result = build.build_round(
            str(self.round), "round1", {}, self.selection, "fake"
        )
        return result["collections"][0]

    def test_dual_side_artifacts_are_collected_and_recorded(self):
        self.write_side("cube")
        self.write_side("vector")
        self.write_capture()
        collection = self.build_one()
        self.assertEqual(collection["status"], "collected")
        self.assertEqual(collection["capture"]["soc_version"], "Ascend950DT_9582")
        self.assertTrue(collection["artifacts"]["csv_ok"])
        for side in ("cube", "vector"):
            side_data = collection["artifacts"]["per_side_csv"][side]
            self.assertTrue(side_data["complete"])
            self.assertIn(
                f".{'cubecore' if side == 'cube' else 'veccore'}",
                side_data["instr_csv"],
            )

    def test_single_side_kernel_without_opposite_dirs_is_collected(self):
        # 纯 Cube / 纯 Vector 算子只有一侧核目录，另一侧 absent 不算缺失
        self.write_side("cube")
        self.write_capture()
        collection = self.build_one()
        self.assertEqual(collection["status"], "collected")
        self.assertFalse(collection["artifacts"]["per_side_csv"]["vector"]["present"])
        self.assertFalse(collection["artifacts"]["per_side_csv"]["vector"]["complete"])

    def test_present_side_with_missing_csv_is_failed(self):
        self.write_side("cube")
        self.write_side("vector")
        (
            self.out
            / "OPPROF_fake/simulator/core0.veccore0"
            / "core0.veccore0_instr_exe.csv"
        ).unlink()
        self.write_capture()
        collection = self.build_one()
        self.assertEqual(collection["status"], "failed")
        self.assertFalse(collection["artifacts"]["per_side_csv"]["vector"]["complete"])

    def test_capture_declaring_missing_side_is_failed_closed(self):
        self.write_side("cube")
        self.write_side("vector")
        self.write_capture(
            {
                "cube": {"complete": True},
                "vector": {"complete": False},
            }
        )
        self.assertEqual(self.build_one()["status"], "failed")

    def test_round_env_propagates_json_cann_and_soc_fingerprints(self):
        self.write_side("cube")
        self.write_side("vector")
        self.write_capture()
        matrix = {
            "probe_env": {
                "impl_sha256": "1" * 64,
                "task_sha256": "2" * 64,
                "task_json_sha256": "3" * 64,
                "cann_version": "matrix-cann",
            }
        }
        result = build.build_round(
            str(self.round), "round1", matrix, self.selection, "fake-soc"
        )
        self.assertEqual(result["env"]["task_json_sha256"], "3" * 64)
        self.assertEqual(result["env"]["cann_version"], "matrix-cann")
        self.assertEqual(result["env"]["soc_version"], "fake-soc")

    def test_contradictory_complete_capture_fields_are_rejected(self):
        capture = {
            "mode": "full",
            "verdict": "complete",
            "partial": False,
            "done_seen": True,
            "window_interrupted": False,
            "hard_cap_hit": False,
            "failure_reason": "",
            "artifacts_complete": True,
            "execution_complete": True,
        }
        self.assertTrue(build.capture_complete(capture))
        for mutation in (
            {"done_seen": False},
            {"window_interrupted": True},
            {"failure_reason": "timeout"},
            {"hard_cap_hit": True},
            {"partial": 1},
            {"done_seen": None},
            {"window_interrupted": None},
            {"hard_cap_hit": None},
        ):
            with self.subTest(mutation=mutation):
                self.assertFalse(build.capture_complete({**capture, **mutation}))
        self.assertTrue(build.capture_complete({"mode": "full", "verdict": "complete"}))

    def test_hard_cap_capture_is_rejected_even_with_contradictory_complete_flags(self):
        self.write_side("cube")
        self.write_side("vector")
        self.write_capture()
        capture_path = self.out / "capture_status.json"
        capture = json.loads(capture_path.read_text(encoding="utf-8"))
        capture["hard_cap_hit"] = True
        capture_path.write_text(json.dumps(capture), encoding="utf-8")
        self.assertEqual(self.build_one()["status"], "failed")

    def test_disk_only_restores_meta_provenance(self):
        self.write_side("cube")
        self.write_side("vector")
        self.write_capture()
        (self.out / "collection_meta.json").write_text(
            json.dumps(
                {
                    "sim_mode": "real",
                    "source_case_idx": 7,
                    "source_workload": {"total_numel": 7, "input_desc": []},
                    "dispatch_path": ["pre", "k"],
                }
            ),
            encoding="utf-8",
        )
        result = build.build_round(
            str(self.round), "round1", {}, {"kernels": {}}, "fake"
        )
        collection = result["collections"][0]
        self.assertEqual(collection["status"], "collected")
        self.assertEqual(collection["source_workload"]["case_idx"], 7)
        self.assertEqual(collection["source_workload"]["workload"]["total_numel"], 7)
        self.assertEqual(collection["dispatch_path"], ["pre", "k"])

    def test_disk_only_without_valid_provenance_cannot_be_collected(self):
        self.write_side("cube")
        self.write_side("vector")
        self.write_capture()
        (self.out / "collection_meta.json").write_text(
            json.dumps(
                {
                    "sim_mode": "real",
                    "source_workload": {"case_idx": 1},
                    "dispatch_path": [],
                }
            ),
            encoding="utf-8",
        )
        result = build.build_round(
            str(self.round), "round1", {}, {"kernels": {}}, "fake"
        )
        collection = result["collections"][0]
        self.assertEqual(collection["status"], "failed")
        self.assertTrue(collection["provenance_errors"])


class ComparabilityTests(unittest.TestCase):
    @staticmethod
    def index():
        env = {
            "impl_sha256": "a" * 64,
            "task_sha256": "b" * 64,
            "task_json_sha256": "c" * 64,
            "cann_version": "cann-metadata-v1:" + "d" * 64,
            "soc_version": "soc-test",
        }
        collection = {
            "kernel": "k",
            "status": "collected",
            "shrink_spec_hash": None,
            "sim_workload": {"mode": "real", "verified": None, "workload": None},
        }
        return {
            "rounds": {
                "round1": {"env": dict(env), "collections": [dict(collection)]},
                "round2": {"env": dict(env), "collections": [dict(collection)]},
            }
        }

    def test_real_rounds_with_complete_matching_env_are_comparable(self):
        result = build.compute_comparability(self.index())
        self.assertTrue(result["k"]["comparable"], result["k"]["reasons"])

    def test_missing_or_unknown_required_env_is_never_comparable(self):
        for field in (
            "impl_sha256",
            "task_sha256",
            "task_json_sha256",
            "cann_version",
            "soc_version",
        ):
            with self.subTest(field=field):
                index = self.index()
                for round_data in index["rounds"].values():
                    round_data["env"][field] = (
                        "unknown" if field in {"cann_version", "soc_version"} else None
                    )
                result = build.compute_comparability(index)
                self.assertFalse(result["k"]["comparable"])

    def test_changed_json_fingerprint_is_not_comparable(self):
        index = self.index()
        index["rounds"]["round2"]["env"]["task_json_sha256"] = "d" * 64
        result = build.compute_comparability(index)
        self.assertFalse(result["k"]["comparable"])
        self.assertTrue(
            any("task_json_sha256 不一致" in r for r in result["k"]["reasons"])
        )

    def test_shrunk_rounds_require_spec_hash(self):
        index = self.index()
        for round_data in index["rounds"].values():
            round_data["collections"][0]["sim_workload"]["mode"] = "shrunk"
        result = build.compute_comparability(index)
        self.assertFalse(result["k"]["comparable"])


@unittest.skipIf(BASH is None, "shell fake-msprof tests require bash utilities")
class ShellCollectionTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.round = self.root / "rounds1"
        self.round.mkdir()
        self.bin = self.root / "bin"
        self.bin.mkdir()
        self.case = self.round / "case.py"
        self.case.write_text("#!/usr/bin/env python3\n", encoding="utf-8")
        self.env = dict(
            os.environ,
            PATH=f"{self.bin}{os.pathsep}{os.environ.get('PATH', '')}",
            SOC_VERSION="fake-soc",
            PYTHONIOENCODING="utf-8",
        )
        if os.name == "nt":
            # Git Bash 通常只有 python（没有 python3）；用 BASH_ENV 显式映射到当前 UT 解释器，
            # 让 collect.sh / collect_all.sh 的 heredoc 和 fake 驱动在纯本地也可复现。
            bash_env = self.root / "bash_env.sh"
            bash_env.write_text(
                f'python3() {{ "{shell_path(Path(sys.executable))}" "$@"; }}\n',
                encoding="utf-8",
            )
            self.env["BASH_ENV"] = shell_path(bash_env)

    def tearDown(self):
        self.temporary.cleanup()

    def write_fake_msprof(self, body):
        path = self.bin / "msprof"
        path.write_text("#!/usr/bin/env bash\n" + body, encoding="utf-8")
        path.chmod(0o755)

    @staticmethod
    def artifact_shell():
        return r"""
while [ $# -gt 0 ]; do
  case "$1" in --output=*) out="${1#*=}" ;; esac
  shift
done
for side in cubecore veccore; do
  core="$out/OPPROF_fake/simulator/core0.${side}0"
  mkdir -p "$core"
  printf 'pc,count\n0,1\n' > "$core/core0.${side}0_instr_exe.csv"
  printf 'line,count\n1,1\n' > "$core/core0.${side}0_code_exe.csv"
  printf '{}\n' > "$core/trace.json"
  printf 'bin\n' > "$core/visualize_data.bin"
done
"""

    def run_collect(self, timeout, extra_env=None):
        env = dict(self.env, PARSE_WAIT_SEC="1", COLLECT_KILL_WAIT_SEC="1")
        env.update(extra_env or {})
        return subprocess.run(
            [
                BASH,
                shell_path(SCRIPTS / "collect.sh"),
                "--case",
                shell_path(self.case),
                "--kernel",
                "k",
                "--timeout",
                str(timeout),
                "--skip-env",
            ],
            cwd=self.round,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=25,
        )

    def capture(self):
        return json.loads(
            (self.round / "round1__k/capture_status.json").read_text(encoding="utf-8")
        )

    def test_capture_status_records_soc_version(self):
        self.write_fake_msprof(
            self.artifact_shell()
            + r"""
printf 'DONE\n'
"""
        )
        result = self.run_collect(0)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.capture()["soc_version"], "fake-soc")

    def test_capture_and_python_share_cann_metadata_fingerprint(self):
        home = self.root / "weekly install/cann"
        (home / "compiler").mkdir(parents=True)
        (home / "compiler/version.info").write_text(
            "Version=9.3.0\ntimestamp=20261203\n", encoding="utf-8"
        )
        self.write_fake_msprof(self.artifact_shell() + "printf 'DONE\\n'\n")
        result = self.run_collect(0, {"ASCEND_HOME_PATH": shell_path(home)})
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        with mock.patch.dict(os.environ, {"ASCEND_HOME_PATH": str(home)}):
            expected = build.detect_cann_version()
        self.assertTrue(expected.startswith("cann-metadata-v1:"))
        self.assertEqual(self.capture()["cann_version"], expected)

    def test_invalid_cann_home_stays_unknown_when_skipping_env_setup(self):
        self.write_fake_msprof(self.artifact_shell() + "printf 'DONE\\n'\n")
        missing = self.root / "missing/cann-99.0.0"
        result = self.run_collect(0, {"ASCEND_HOME_PATH": shell_path(missing)})
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(self.capture()["cann_version"], "unknown")

    def test_strategy_a_timeout_is_wall_window_and_is_recorded(self):
        self.write_fake_msprof(
            self.artifact_shell()
            + r"""
printf 'Start profiling on kernel: k\n'
trap 'exit 0' INT
while :; do sleep 1; done
"""
        )
        started = time.monotonic()
        result = self.run_collect(2)
        self.assertLess(time.monotonic() - started, 20, result.stdout + result.stderr)
        capture = self.capture()
        self.assertEqual(capture["window_trigger"], "timeout_no_app")
        self.assertGreaterEqual(capture["window_elapsed_seconds"], 2)
        self.assertLess(capture["window_elapsed_seconds"], 10)
        self.assertEqual(capture["verdict"], "fail")

    def test_timeout_waits_when_parse_already_started(self):
        # app 已退出、msprof 正在 parse 时不得硬杀（否则丢落盘产物）
        self.write_fake_msprof(
            self.artifact_shell()
            + r"""
printf 'Start profiling on kernel: k\n'
printf 'Start parse dump file\n'
sleep 3
printf 'DONE\n'
"""
        )
        result = self.run_collect(1)
        self.assertEqual(result.returncode, 0, result.stderr)
        capture = self.capture()
        self.assertEqual(capture["window_trigger"], "timeout_app_exited")
        self.assertFalse(capture["hard_cap_hit"])

    def test_done_normalizes_signal_flag_and_matches_archive_complete_gate(self):
        # 伪造 pgrep 使 watchdog 留下 SIGINT 记录；fake msprof 随后自然 DONE。
        pgrep = self.bin / "pgrep"
        pgrep.write_text("#!/usr/bin/env bash\nprintf '999999\\n'\n", encoding="utf-8")
        pgrep.chmod(0o755)
        self.write_fake_msprof(
            self.artifact_shell()
            + r"""
sleep 2
printf 'DONE\n'
"""
        )
        result = self.run_collect(1)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        capture = self.capture()
        self.assertEqual(capture["window_trigger"], "timeout")
        self.assertTrue(capture["done_seen"])
        self.assertFalse(capture["window_interrupted"])
        self.assertEqual(capture["verdict"], "complete")
        self.assertTrue(archive._capture_complete(capture))

    def test_strategy_c_kills_msprof_without_app_and_never_accepts_cap_output(self):
        self.write_fake_msprof(
            self.artifact_shell()
            + r"""
printf 'DONE\n'
trap '' INT
while :; do sleep 1; done
"""
        )
        started = time.monotonic()
        result = self.run_collect(
            0, {"STRATEGY_C_CAP_SEC": "1", "STRATEGY_C_GRACE_SEC": "1"}
        )
        self.assertLess(time.monotonic() - started, 20, result.stdout + result.stderr)
        capture = self.capture()
        self.assertTrue(capture["hard_cap_hit"])
        self.assertEqual(capture["failure_reason"], "hard_cap")
        self.assertEqual(capture["verdict"], "fail")
        self.assertNotIn("全量采集自然结束", result.stdout)
        self.assertFalse(archive._capture_complete(capture))

    def test_collect_all_refreshes_meta_on_real_to_shrunk_transition(self):
        self.write_fake_msprof(self.artifact_shell() + "printf 'DONE\\n'\n")
        selection = self.round / "sim_selection.json"
        record = {
            "status": "ready",
            "source": {"case_idx": 1, "workload": {"total_numel": 1}},
            "dispatch_path": ["k"],
            "active_driver": "real",
            "driver": "case.py",
            "driver_shrunk": "shrunk.py",
            "shrunk": None,
        }
        (self.round / "shrunk.py").write_text(
            "#!/usr/bin/env python3\n", encoding="utf-8"
        )
        selection.write_text(json.dumps({"kernels": {"k": record}}), encoding="utf-8")
        command = [
            BASH,
            shell_path(SCRIPTS / "collect_all.sh"),
            "--selection",
            shell_path(selection),
            "--workdir",
            shell_path(self.round),
            "--jobs",
            "1",
            "--timeout",
            "0",
            "--skip-env",
        ]
        first = subprocess.run(
            command,
            env=self.env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=25,
        )
        self.assertEqual(first.returncode, 0, first.stdout + first.stderr)
        meta_path = self.round / "meta__k.json"
        self.assertEqual(
            json.loads(meta_path.read_text(encoding="utf-8"))["sim_mode"], "real"
        )

        record["active_driver"] = "shrunk"
        record["shrunk"] = {
            "case_idx": 1,
            "verified": True,
            "workload": {"total_numel": 1},
            "spec": {"case_idx": 1, "overrides": []},
            "spec_hash": "new-spec",
        }
        selection.write_text(json.dumps({"kernels": {"k": record}}), encoding="utf-8")
        second = subprocess.run(
            command,
            env=self.env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=25,
        )
        self.assertEqual(second.returncode, 0, second.stdout + second.stderr)
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self.assertEqual(meta["sim_mode"], "shrunk")
        self.assertEqual(meta["shrunk_spec_hash"], "new-spec")


if __name__ == "__main__":
    unittest.main()
