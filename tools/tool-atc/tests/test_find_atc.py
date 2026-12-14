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
"""find_atc.sh 离线回归测试（基于临时 mock CANN 目录，无真实 NPU/CANN 依赖）。"""

from __future__ import annotations

import os
import platform
import stat
import subprocess
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "find_atc.sh"
ARCH_DIR_NAME = f"{platform.machine()}-linux"
MOCK_ATC_BODY = "#!/bin/sh\necho 'usage: atc --soc_version=<soc>'\nexit 0\n"


def _make_executable(path: Path, content: str = MOCK_ATC_BODY) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def _create_mock_cann(
    root: Path,
    *,
    version: str = "9.2.0",
    opp_subdirs: tuple[str, ...] | None = ("op_graph", "op_impl", "framework"),
    arch_layout: bool = True,
) -> Path:
    bin_dir = root / ARCH_DIR_NAME / "bin" if arch_layout else root / "bin"
    _make_executable(bin_dir / "atc")

    comp_dir = root / "compiler"
    comp_dir.mkdir(parents=True, exist_ok=True)
    (comp_dir / "version.info").write_text(f"Version={version}\n", encoding="utf-8")

    if opp_subdirs is not None:
        opp_built_in = root / "opp" / "built-in"
        opp_built_in.mkdir(parents=True, exist_ok=True)
        for sub in opp_subdirs:
            (opp_built_in / sub).mkdir(parents=True, exist_ok=True)
    return root


def _run_script(
    env_overrides: dict[str, str | None], *extra_args: str
) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    for key in ("ASCEND_HOME_PATH", "ASCEND_TOOLKIT_HOME", "ASCEND_OPP_PATH"):
        env.pop(key, None)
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


class FindAtcTest(unittest.TestCase):
    def test_same_source_arch_layout_passes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cann = _create_mock_cann(Path(tmp) / "cann_a")
            path_env = f"{cann / ARCH_DIR_NAME / 'bin'}:/usr/bin:/bin"
            proc = _run_script(
                {
                    "PATH": path_env,
                    "ASCEND_HOME_PATH": str(cann),
                    "ASCEND_OPP_PATH": str(cann / "opp"),
                }
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stdout + proc.stderr)
            self.assertIn("CANN 版本: 9.2.0", proc.stdout)
            self.assertIn("OPP 完整", proc.stdout)
            self.assertNotIn("不一致", proc.stdout)

    def test_incomplete_same_source_opp_fails_even_when_env_opp_complete(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cann_a = _create_mock_cann(
                Path(tmp) / "cann_a", opp_subdirs=("op_graph", "op_impl")
            )
            cann_b = _create_mock_cann(
                Path(tmp) / "cann_b", opp_subdirs=("op_graph", "op_impl", "framework")
            )
            path_env = f"{cann_a / ARCH_DIR_NAME / 'bin'}:/usr/bin:/bin"
            proc = _run_script(
                {
                    "PATH": path_env,
                    "ASCEND_OPP_PATH": str(cann_b / "opp"),
                }
            )
            self.assertEqual(proc.returncode, 1, msg=proc.stdout + proc.stderr)
            self.assertIn("不一致", proc.stdout)
            self.assertIn("E20002", proc.stderr)
            self.assertIn("framework", proc.stderr)

    def test_missing_same_source_opp_rejects_cross_source_env_opp(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cann_a = _create_mock_cann(Path(tmp) / "cann_a", opp_subdirs=None)
            cann_b = _create_mock_cann(
                Path(tmp) / "cann_b", opp_subdirs=("op_graph", "op_impl", "framework")
            )
            path_env = f"{cann_a / ARCH_DIR_NAME / 'bin'}:/usr/bin:/bin"
            proc = _run_script(
                {
                    "PATH": path_env,
                    "ASCEND_OPP_PATH": str(cann_b / "opp"),
                }
            )
            self.assertEqual(proc.returncode, 1, msg=proc.stdout + proc.stderr)
            self.assertIn("混合环境", proc.stderr)

    def test_cross_source_env_opp_warns_when_same_source_complete(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cann_a = _create_mock_cann(Path(tmp) / "cann_a")
            cann_b = _create_mock_cann(Path(tmp) / "cann_b")
            path_env = f"{cann_a / ARCH_DIR_NAME / 'bin'}:/usr/bin:/bin"
            proc = _run_script(
                {
                    "PATH": path_env,
                    "ASCEND_OPP_PATH": str(cann_b / "opp"),
                }
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stdout + proc.stderr)
            self.assertIn("⚠ ASCEND_OPP_PATH=", proc.stdout)
            self.assertIn(str(cann_a / "opp"), proc.stdout)
            self.assertIn("OPP 完整", proc.stdout)

    def test_unknown_flag_exits_2(self) -> None:
        proc = _run_script({}, "--bad-flag")
        self.assertEqual(proc.returncode, 2)


if __name__ == "__main__":
    unittest.main()
