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
"""check_kirin_env.sh 离线回归测试（基于临时 mock CANN 目录，无真实 NPU/设备依赖）。"""

from __future__ import annotations

import os
import platform
import stat
import subprocess
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "check_kirin_env.sh"
ARCH_DIR_NAME = f"{platform.machine()}-linux"


def _make_executable(path: Path, content: str = "#!/bin/sh\nexit 0\n") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def _create_mock_cann(
    root: Path,
    *,
    with_atc: bool = True,
    opp_subdirs: tuple[str, ...] = ("op_graph", "op_impl", "framework"),
    with_sim: bool = True,
    with_sim_acl_shell: bool = True,
) -> Path:
    arch = root / ARCH_DIR_NAME
    (arch / "bin").mkdir(parents=True, exist_ok=True)
    (arch / "lib64").mkdir(parents=True, exist_ok=True)
    (arch / "ccec_compiler").mkdir(parents=True, exist_ok=True)
    (arch / "ascend_toolkit_install.info").write_text(
        "version=mock\n", encoding="utf-8"
    )

    if with_atc:
        _make_executable(arch / "bin" / "atc")

    for sub in opp_subdirs:
        (arch / "opp" / "built-in" / sub).mkdir(parents=True, exist_ok=True)

    if with_sim:
        sim_lib = arch / "simulator" / "KirinMock" / "lib"
        sim_lib.mkdir(parents=True, exist_ok=True)
        (sim_lib / "libruntime_camodel.so").write_bytes(b"mock")
        if with_sim_acl_shell:
            (sim_lib / "libascendcl.so").write_bytes(b"mock")
    return root


def _run_script(
    env_overrides: dict[str, str | None], *extra_args: str
) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env.pop("ASCEND_OPP_PATH", None)
    for k, v in env_overrides.items():
        if v is None:
            env.pop(k, None)
        else:
            env[k] = v
    return subprocess.run(
        ["bash", str(SCRIPT), *extra_args],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


class CheckKirinEnvTest(unittest.TestCase):
    def test_complete_single_cann_passes_both_capabilities(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cann = _create_mock_cann(Path(tmp) / "cann")
            proc = _run_script({"ASCEND_HOME_PATH": str(cann)}, "--skip-device")
            self.assertEqual(proc.returncode, 0, msg=proc.stdout + proc.stderr)
            self.assertIn("[基础就绪]", proc.stdout)
            self.assertIn("atc→omc=✓", proc.stdout)
            self.assertIn("camodel sim=✓", proc.stdout)

    def test_missing_opp_subdir_fails_with_e20002(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cann = _create_mock_cann(
                Path(tmp) / "cann", opp_subdirs=("op_graph", "op_impl")
            )
            proc = _run_script({"ASCEND_HOME_PATH": str(cann)}, "--skip-device")
            self.assertEqual(proc.returncode, 1, msg=proc.stdout + proc.stderr)
            self.assertIn("E20002", proc.stdout)
            self.assertIn("atc→omc=✗", proc.stdout)
            self.assertIn("camodel sim=✓", proc.stdout)

    def test_missing_camodel_acl_shell_reports_500000(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cann = _create_mock_cann(Path(tmp) / "cann", with_sim_acl_shell=False)
            proc = _run_script({"ASCEND_HOME_PATH": str(cann)}, "--skip-device")
            self.assertEqual(proc.returncode, 0, msg=proc.stdout + proc.stderr)
            self.assertIn("aclInit 500000", proc.stdout)
            self.assertIn("atc→omc=✓", proc.stdout)
            self.assertIn("camodel sim=✗", proc.stdout)

    def test_arch_subdir_ascend_home_path_is_normalized_to_root(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "cann"
            arch = root / ARCH_DIR_NAME
            (arch / "bin").mkdir(parents=True, exist_ok=True)
            (arch / "lib64").mkdir(parents=True, exist_ok=True)
            (arch / "ccec_compiler").mkdir(parents=True, exist_ok=True)
            _make_executable(arch / "bin" / "atc")
            (root / "ascend_toolkit_install.info").write_text(
                "version=mock\n", encoding="utf-8"
            )
            for sub in ("op_graph", "op_impl", "framework"):
                (root / "opp" / "built-in" / sub).mkdir(parents=True, exist_ok=True)
            sim_lib = arch / "simulator" / "KirinMock" / "lib"
            sim_lib.mkdir(parents=True, exist_ok=True)
            (sim_lib / "libruntime_camodel.so").write_bytes(b"mock")
            (sim_lib / "libascendcl.so").write_bytes(b"mock")

            for env_val in (str(arch), f"{arch}/"):
                proc = _run_script({"ASCEND_HOME_PATH": env_val}, "--skip-device")
                self.assertEqual(proc.returncode, 0, msg=proc.stdout + proc.stderr)
                self.assertIn("已归一化至包根", proc.stdout)
                self.assertIn("atc→omc=✓", proc.stdout)
                self.assertIn("camodel sim=✓", proc.stdout)

    def test_cross_source_ascend_opp_path_warns(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cann = _create_mock_cann(Path(tmp) / "cann_a")
            other_opp = Path(tmp) / "cann_b" / "opp"
            other_opp.mkdir(parents=True)
            proc = _run_script(
                {"ASCEND_HOME_PATH": str(cann), "ASCEND_OPP_PATH": str(other_opp)},
                "--skip-device",
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stdout + proc.stderr)
            self.assertIn("ASCEND_OPP_PATH=", proc.stdout)
            self.assertIn("E20002", proc.stdout)
            self.assertIn("atc→omc=✓", proc.stdout)

    def test_unset_ascend_home_path_exits_1(self) -> None:
        proc = _run_script({"ASCEND_HOME_PATH": None}, "--skip-device")
        self.assertEqual(proc.returncode, 1, msg=proc.stdout + proc.stderr)
        self.assertIn("ASCEND_HOME_PATH 未设置", proc.stdout)

    def test_unknown_flag_exits_2(self) -> None:
        proc = _run_script({}, "--bad-flag")
        self.assertEqual(proc.returncode, 2)


if __name__ == "__main__":
    unittest.main()
