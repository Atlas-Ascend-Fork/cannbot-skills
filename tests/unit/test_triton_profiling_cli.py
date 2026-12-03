# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------
import subprocess
import sys
import unittest
from pathlib import Path


SCRIPTS = Path(__file__).resolve().parents[2] / "ops/triton-simulator-optimizer/scripts"
CLI = SCRIPTS / "profiling.py"


class ProfilingCliTest(unittest.TestCase):
    def run_cli(self, *args):
        return subprocess.run(
            [sys.executable, str(CLI), *args],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=30,
        )

    def test_consolidated_file_layout(self):
        # 合并后同一 scripts/ 目录同时承载采集与分析脚本，两组入口都必须存在。
        analysis = {
            "profiling.py",
            "board_ops.py",
            "trace_ops.py",
            "sketch_ops.py",
            "ir_ops.py",
            "archive_ops.py",
        }
        collection = {
            "dispatch_kernel_enumerate.py",
            "dispatch_probe.py",
            "select_sim_case.py",
            "build_sim_index.py",
        }
        self.assertTrue(analysis.issubset({path.name for path in SCRIPTS.glob("*.py")}))
        self.assertTrue(
            collection.issubset({path.name for path in SCRIPTS.glob("*.py")})
        )
        self.assertFalse((SCRIPTS / "_lib").exists())

    def test_every_subcommand_help_exits_zero(self):
        """所有子命令的 --help 必须 rc=0 且带 usage；防新增子命令忘记处理 help。"""
        sys.path.insert(0, str(SCRIPTS))
        try:
            import profiling  # noqa: PLC0415
        finally:
            sys.path.pop(0)
        for group, actions in profiling.COMMANDS.items():
            for action, spec in actions.items():
                if spec[1] is None:
                    # shell 实现的子命令（如 ir diff-pass），help 由 bash 脚本自身处理
                    continue
                with self.subTest(cmd=f"{group} {action}"):
                    result = self.run_cli(group, action, "--help")
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertIn("usage", result.stdout.lower())

    def test_trace_wait_requires_trace_positional(self):
        result = self.run_cli("trace", "wait")
        self.assertEqual(result.returncode, 2)
        self.assertNotIn("Traceback", result.stderr)

    def test_group_help(self):
        result = self.run_cli("--help")
        self.assertEqual(result.returncode, 0, result.stderr)
        for group in ("collect", "trace", "sketch", "ir", "archive"):
            with self.subTest(group=group):
                self.assertIn(group, result.stdout)
                group_result = self.run_cli(group, "--help")
                self.assertEqual(group_result.returncode, 0, group_result.stderr)
                self.assertIn(f"profiling.py {group} <命令>", group_result.stdout)

    def test_csv_audit_entry_and_peak_option_are_exposed(self):
        group = self.run_cli("sketch", "--help")
        self.assertEqual(group.returncode, 0, group.stderr)
        self.assertIn("audit", group.stdout)
        peak = self.run_cli("sketch", "peak-gap", "--help")
        self.assertEqual(peak.returncode, 0, peak.stderr)
        self.assertIn("--audit-json", peak.stdout)

    def test_unknown_command_returns_usage_error(self):
        result = self.run_cli("trace", "not-a-command")
        self.assertEqual(result.returncode, 2)
        self.assertIn("未知命令", result.stderr)


if __name__ == "__main__":
    unittest.main()
