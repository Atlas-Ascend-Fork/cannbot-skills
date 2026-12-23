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

"""check_ready.sh 的 ASCEND_CUSTOM_OPP_PATH 隔离 vendor 校验回归（无 CANN/设备依赖）。"""

from __future__ import annotations

import os
import subprocess
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "check_ready.sh"


def run_check_ready(
    custom_opp: str | None,
    hap_file: Path | None = None,
) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env.pop("ASCEND_CUSTOM_OPP_PATH", None)
    env.pop("ASCEND_OPP_PATH", None)
    if custom_opp is not None:
        env["ASCEND_CUSTOM_OPP_PATH"] = custom_opp

    cmd = ["bash", str(SCRIPT), "--skip-device"]
    if hap_file is not None:
        cmd.extend(["--hap", str(hap_file)])
    return subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)


class TestCheckReadyCustomOpp(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.hap = self.root / "demo.hap"
        self.hap.write_bytes(b"hap")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _make_vendor(self, name: str, subdir: str) -> Path:
        vendor = self.root / "dev-package" / "vendors" / name
        (vendor / subdir).mkdir(parents=True)
        return vendor

    def test_single_valid_vendor_pass_for_each_marker_dir(self) -> None:
        for subdir in ("op_proto", "op_graph", "op_impl"):
            with self.subTest(subdir=subdir):
                vendor = self._make_vendor(f"Op_{subdir}", subdir)
                proc = run_check_ready(str(vendor), hap_file=self.hap)
                self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
                self.assertIn("[PASS] 已激活自定义 vendor:", proc.stdout)
                self.assertIn(str(vendor), proc.stdout)
                self.assertIn("WARN=0 FAIL=0", proc.stdout)

    def test_python_plugin_dir_prepended_without_false_warn(self) -> None:
        plugin_dir = self.root / "py_plugins"
        plugin_dir.mkdir()
        (plugin_dir / "custom_onnx_plugin.py").write_text("# plugin\n", encoding="utf-8")
        vendor = self._make_vendor("MyOp", "op_impl")

        proc = run_check_ready(f"{plugin_dir}:{vendor}", hap_file=self.hap)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("[PASS] 已激活自定义 vendor:", proc.stdout)
        self.assertIn(str(vendor), proc.stdout)
        self.assertIn("WARN=0 FAIL=0", proc.stdout)

    def test_multiple_vendors_pass_with_precedence_hint(self) -> None:
        vendor_a = self._make_vendor("OpA", "op_impl")
        vendor_b = self._make_vendor("OpB", "op_graph")

        proc = run_check_ready(f"{vendor_a}:{vendor_b}", hap_file=self.hap)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("共 2 个", proc.stdout)
        self.assertIn("靠前优先", proc.stdout)
        self.assertIn("WARN=0 FAIL=0", proc.stdout)

    def test_empty_or_missing_entry_triggers_warn(self) -> None:
        empty_dir = self.root / "empty_dir"
        empty_dir.mkdir()
        proc_empty = run_check_ready(str(empty_dir), hap_file=self.hap)
        self.assertEqual(proc_empty.returncode, 0, proc_empty.stdout + proc_empty.stderr)
        self.assertIn("[WARN] ASCEND_CUSTOM_OPP_PATH 中未发现有效 vendor 目录", proc_empty.stdout)

        vendor = self._make_vendor("OpValid", "op_proto")
        missing = self.root / "does_not_exist"
        proc_mixed = run_check_ready(f"{missing}:{vendor}", hap_file=self.hap)
        self.assertEqual(proc_mixed.returncode, 0, proc_mixed.stdout + proc_mixed.stderr)
        self.assertIn("[PASS] 已激活自定义 vendor:", proc_mixed.stdout)
        self.assertIn("[WARN] ASCEND_CUSTOM_OPP_PATH 包含不存在的目录:", proc_mixed.stdout)
        self.assertIn(str(missing), proc_mixed.stdout)

    def test_unset_custom_opp_path_triggers_warn(self) -> None:
        proc = run_check_ready(None, hap_file=self.hap)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("[WARN] ASCEND_CUSTOM_OPP_PATH 未设置", proc.stdout)


if __name__ == "__main__":
    unittest.main()
