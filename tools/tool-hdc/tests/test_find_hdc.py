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
"""find_hdc.sh 离线回归测试（基于 mock hdc 可执行文件，无真实设备依赖）。"""

from __future__ import annotations

import os
import stat
import subprocess
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "find_hdc.sh"


def _create_mock_hdc(
    path: Path,
    *,
    version: str = "Ver: 3.1.0e",
    targets_output: str = "MOCK_DEVICE_SN_001",
    targets_rc: int = 0,
) -> Path:
    body = (
        "#!/bin/sh\n"
        'case "$1" in\n'
        f"  version) echo '{version}'; exit 0 ;;\n"
        f"  list) echo '{targets_output}'; exit {targets_rc} ;;\n"
        "  *) exit 0 ;;\n"
        "esac\n"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


def _run_script(
    env_overrides: dict[str, str | None], *extra_args: str
) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env["PATH"] = "/usr/bin:/bin"
    env.pop("HDC_PATH", None)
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


class FindHdcTest(unittest.TestCase):
    def test_hdc_path_directory_with_online_device_passes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sdk_dir = Path(tmp) / "custom_sdk" / "toolchains"
            hdc_bin = _create_mock_hdc(sdk_dir / "hdc")
            proc = _run_script({"HOME": tmp, "HDC_PATH": str(sdk_dir)})
            self.assertEqual(proc.returncode, 0, msg=proc.stdout + proc.stderr)
            self.assertIn(f"hdc: {hdc_bin}", proc.stdout)
            self.assertIn("Ver: 3.1.0e", proc.stdout)
            self.assertIn("MOCK_DEVICE_SN_001", proc.stdout)

    def test_hdc_path_executable_file_with_tool_only_passes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            hdc_bin = _create_mock_hdc(
                Path(tmp) / "bin" / "hdc", targets_output="[Empty]"
            )
            proc = _run_script({"HOME": tmp, "HDC_PATH": str(hdc_bin)}, "--tool-only")
            self.assertEqual(proc.returncode, 0, msg=proc.stdout + proc.stderr)
            self.assertIn(f"hdc: {hdc_bin}", proc.stdout)

    def test_empty_targets_exits_1(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sdk_dir = Path(tmp) / "sdk"
            _create_mock_hdc(sdk_dir / "hdc", targets_output="[Empty]")
            proc = _run_script({"HOME": tmp, "HDC_PATH": str(sdk_dir)})
            self.assertEqual(proc.returncode, 1, msg=proc.stdout + proc.stderr)
            self.assertIn("未发现已连接设备", proc.stderr)

    def test_service_failure_exits_1(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sdk_dir = Path(tmp) / "sdk"
            _create_mock_hdc(
                sdk_dir / "hdc", targets_output="Connect server failed", targets_rc=1
            )
            proc = _run_script({"HOME": tmp, "HDC_PATH": str(sdk_dir)})
            self.assertEqual(proc.returncode, 1, msg=proc.stdout + proc.stderr)
            self.assertIn("hdc 服务异常", proc.stderr)

    def test_unknown_flag_exits_2(self) -> None:
        proc = _run_script({}, "--bad-flag")
        self.assertEqual(proc.returncode, 2)


if __name__ == "__main__":
    unittest.main()
