# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""公共VF结构检查对完整无VF回退的兼容性。"""

import importlib.util
from pathlib import Path
import unittest
import io
import subprocess
import tempfile
from contextlib import redirect_stdout
from unittest import mock

_path = Path(__file__).with_name("check_ir_after_vf.py")
_spec = importlib.util.spec_from_file_location("vf_structure_checker", _path)
checker = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(checker)


class EmptyVFDeclarationTests(unittest.TestCase):
    def test_explicit_fallback_keeps_non_degenerate_computation(self):
        source = (
            "VF_CHAINS = []\n# ---- VF 链 ----\n"
            "# ---- 计算流 ----\ndef simulate_kernel(x):\n    return x * x\n"
        )
        self.assertIs(checker.c_vf_naming(source)[0], True)

    def test_missing_declaration_is_not_a_fallback(self):
        self.assertIs(
            checker.c_vf_naming("# ---- VF 链 ----\n# ---- 计算流 ----\n")[0], False
        )

    def test_empty_declaration_rejects_live_vf_function(self):
        source = (
            "VF_CHAINS = []\n# ---- VF 链 ----\ndef vf_leftover(x):\n    return x\n"
        )
        self.assertIs(checker.c_vf_naming(source)[0], False)

    def test_empty_declaration_rejects_vf_outside_section(self):
        source = (
            "VF_CHAINS = []\ndef vf_hidden(x):\n    return x\n"
            "# ---- VF 链 ----\n# ---- 计算流 ----\n"
        )
        self.assertIs(checker.c_vf_naming(source)[0], False)

    def test_nonempty_declaration_requires_a_function(self):
        source = (
            "VF_CHAINS = [{'name': 'VF1'}]\n# ---- VF 链 ----\n# ---- 计算流 ----\n"
        )
        self.assertIs(checker.c_vf_naming(source)[0], False)

    def test_duplicate_empty_declarations_are_rejected(self):
        source = (
            "VF_CHAINS = []\nVF_CHAINS = []\n# ---- VF 链 ----\n# ---- 计算流 ----\n"
        )
        self.assertIs(checker.c_vf_naming(source)[0], False)

    def test_duplicate_declarations_reject_live_vf_function(self):
        source = (
            "VF_CHAINS = []\nVF_CHAINS = []\n# ---- VF 链 ----\n"
            "def vf_leftover(x):\n    return x\n# ---- 计算流 ----\n"
        )
        self.assertIs(checker.c_vf_naming(source)[0], False)

    def test_annotated_empty_declaration_rejects_live_vf_function(self):
        source = (
            "VF_CHAINS: list = []\n# ---- VF 链 ----\n"
            "def vf_leftover(x):\n    return x\n# ---- 计算流 ----\n"
        )
        self.assertIs(checker.c_vf_naming(source)[0], False)

    def test_annotated_fallback_remains_valid(self):
        source = (
            "VF_CHAINS: list = []\n# ---- VF 链 ----\n"
            "# ---- 计算流 ----\ndef simulate_kernel(x):\n    return x*x\n"
        )
        self.assertIs(checker.c_vf_naming(source)[0], True)

    def test_mixed_declarations_are_rejected(self):
        source = (
            "VF_CHAINS: list = []\nVF_CHAINS = []\n# ---- VF 链 ----\n"
            "def vf_leftover(x):\n    return x\n# ---- 计算流 ----\n"
        )
        self.assertIs(checker.c_vf_naming(source)[0], False)

    def test_regular_vf_remains_valid(self):
        source = (
            "# ---- VF 链 ----\ndef vf_square(x):\n    return x*x\n# ---- 计算流 ----\n"
        )
        self.assertIs(checker.c_vf_naming(source)[0], True)

    def test_zero_ub_degenerate_remains_not_applicable(self):
        source = (
            "DEGENERATE = True\nVF_CHAINS = []\n# ---- VF 链 ----\n# ---- 计算流 ----\n"
        )
        self.assertIsNone(checker.c_vf_naming(source)[0])

    def test_absence_of_chain_does_not_make_a_buffered_lane_degenerate(self):
        body = (
            "VF_CHAINS = []\n# ---- UB buffer 申请 ----\n# ---- VF 链 ----\n"
            "# ---- 计算流 ----\ndef process(n):\n    if n:\n        ub_out = np.empty(n)\n"
        )
        self.assertTrue(checker.c_vf_naming(body)[0])
        self.assertFalse(checker.c_vf_naming("DEGENERATE = True\n" + body)[0])

    def test_nonempty_declaration_cannot_use_degenerate_exemption(self):
        self.assertFalse(
            checker.c_vf_naming('DEGENERATE=True\nVF_CHAINS=[{"name":"x"}]\n')[0]
        )


class OperatorCheckExecutionTests(unittest.TestCase):
    def test_embedded_check_does_not_publish_parent_receipt(self):
        self.check_path.write_text(
            'import os\nassert not os.getenv("FUSION_CHECK_RESULTS")\n'
            'assert os.environ["GATE_LIB_DIR"] == "resources"\nprint("P1 = 1")\n'
        )
        with mock.patch.dict(
            "os.environ", {"GATE_LIB_DIR": "resources", "FUSION_CHECK_RESULTS": "outer"}
        ):
            ok, detail = checker.c_runnable(str(self.check_path))
            self.assertTrue(ok, detail)

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.ir = self.directory / "first_ir_after_vf.py"
        self.check_path = self.ir.with_name(self.ir.stem + "_check.py")
        self.ir.write_text(self.source(), encoding="utf-8")
        self.check_path.write_text('print("P1 = 3")\n', encoding="utf-8")

    @staticmethod
    def source(degenerate=False):
        declaration = "DEGENERATE = True\n" if degenerate else ""
        buffer = (
            ""
            if degenerate
            else (
                "def init_buffer(td, dtype):\n"
                "    ub_x = np.empty((1,), dtype=dtype)\n"
                "    return ub_x\n"
            )
        )
        return (
            declaration
            + "# ---- UB buffer 申请 ----\n"
            + buffer
            + "VF_CHAINS = []\n# ---- VF 链 ----\n# ---- 计算流 ----\n"
            + "def simulate_kernel(x):\n    return x * x\n"
        )

    @staticmethod
    def result(stdout="P1 = 3\n", returncode=0, stderr=""):
        return subprocess.CompletedProcess(
            ["operator-check"], returncode, stdout, stderr
        )

    def invoke(self, *paths):
        output = io.StringIO()
        with redirect_stdout(output):
            status = checker.main(["checker", *map(str, paths or (self.ir,))])
        return status, output.getvalue()

    def test_main_executes_real_operator_check_once(self):
        self.check_path.write_text(
            "from pathlib import Path\n"
            'count = Path(__file__).with_suffix(".count")\n'
            "count.write_text(str(int(count.read_text()) + 1 if count.exists() else 1))\n"
            'print("P1 = 3")\n',
            encoding="utf-8",
        )
        run = checker.subprocess.run
        with mock.patch.object(checker.subprocess, "run", wraps=run) as execute:
            status, output = self.invoke()
        self.assertEqual(status, 0, output)
        self.assertEqual(execute.call_count, 1)
        self.assertEqual(self.check_path.with_suffix(".count").read_text(), "1")
        self.assertEqual(execute.call_args.kwargs["timeout"], 60)
        self.assertIn("[PASS] C02", output)
        self.assertIn("[PASS] C04", output)

    def test_failed_process_cannot_pass_with_a_peak_declaration(self):
        with mock.patch.object(
            checker.subprocess,
            "run",
            return_value=self.result(returncode=9, stderr="operator failed"),
        ) as execute:
            status, output = self.invoke()
        self.assertEqual(execute.call_count, 1)
        self.assertEqual(status, 1)
        self.assertIn("[FAIL] C02", output)
        self.assertIn("[FAIL] C04", output)
        self.assertIn("operator failed", output)

    def test_missing_peak_and_non_degenerate_zero_fail_only_c04(self):
        for stdout in ("check finished\n", "P1 = 0\n"):
            with (
                self.subTest(stdout=stdout),
                mock.patch.object(
                    checker.subprocess, "run", return_value=self.result(stdout)
                ) as execute,
            ):
                status, output = self.invoke()
                self.assertEqual(execute.call_count, 1)
                self.assertEqual(status, 1)
                self.assertIn("[PASS] C02", output)
                self.assertIn("[FAIL] C04", output)

    def test_degenerate_peak_zero_and_contradictory_positive_peak(self):
        self.ir.write_text(self.source(degenerate=True), encoding="utf-8")
        for peak, expected in ((0, "[N/A] C04"), (3, "[FAIL] C04")):
            with (
                self.subTest(peak=peak),
                mock.patch.object(
                    checker.subprocess,
                    "run",
                    return_value=self.result(f"P1 = {peak}\n"),
                ) as execute,
            ):
                status, output = self.invoke()
                self.assertEqual(execute.call_count, 1)
                self.assertEqual(status, 0 if peak == 0 else 1, output)
                self.assertIn("[PASS] C02", output)
                self.assertIn("[N/A] C03", output)
                self.assertIn(expected, output)

    def test_launch_error_and_timeout_are_not_retried(self):
        for error in (
            OSError("cannot launch"),
            subprocess.TimeoutExpired("operator-check", 60),
        ):
            with (
                self.subTest(error=type(error).__name__),
                mock.patch.object(
                    checker.subprocess, "run", side_effect=error
                ) as execute,
            ):
                status, output = self.invoke()
                self.assertEqual(execute.call_count, 1)
                self.assertEqual(status, 1)
                self.assertIn("[FAIL] C02", output)
                self.assertIn("[FAIL] C04", output)
                self.assertIn(str(error), output)

    def test_missing_operator_check_does_not_launch_a_process(self):
        self.check_path.unlink()
        with mock.patch.object(checker.subprocess, "run") as execute:
            status, output = self.invoke()
        execute.assert_not_called()
        self.assertEqual(status, 1)
        self.assertIn("[FAIL] C02", output)
        self.assertIn("[FAIL] C04", output)
        self.assertIn("缺少算子验证文件", output)

    def test_each_target_uses_its_own_execution_result(self):
        other = self.directory / "second_ir_after_vf.py"
        other.write_text(self.source(), encoding="utf-8")
        other.with_name(other.stem + "_check.py").write_text("", encoding="utf-8")
        with mock.patch.object(
            checker.subprocess,
            "run",
            side_effect=[self.result("P1 = 3\n"), self.result("no peak\n")],
        ) as execute:
            status, output = self.invoke(self.ir, other)
        self.assertEqual(status, 1)
        self.assertEqual(execute.call_count, 2)
        self.assertEqual(
            [call.args[0][1] for call in execute.call_args_list],
            [str(self.check_path), str(other.with_name(other.stem + "_check.py"))],
        )
        self.assertEqual(output.count("[PASS] C02"), 2)
        self.assertEqual(output.count("[PASS] C04"), 1)
        self.assertEqual(output.count("[FAIL] C04"), 1)

    def test_direct_calls_remain_compatible_and_supplied_result_does_not_execute(self):
        peak_check = checker.c_p1
        for function, args in (
            (checker.c_runnable, (str(self.check_path),)),
            (peak_check, (self.source(), str(self.check_path))),
        ):
            with (
                self.subTest(function=function.__name__),
                mock.patch.object(
                    checker.subprocess, "run", return_value=self.result()
                ) as execute,
            ):
                self.assertIs(function(*args)[0], True)
                self.assertEqual(execute.call_count, 1)
            with mock.patch.object(checker.subprocess, "run") as execute:
                self.assertIs(function(*args, check_run=(self.result(), None))[0], True)
                execute.assert_not_called()


if __name__ == "__main__":
    unittest.main()
