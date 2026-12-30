# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""公共P₀检查的同次执行及失败传播回归。"""

import importlib.util
from pathlib import Path
import unittest
import io
import subprocess
import tempfile
from contextlib import redirect_stdout
from unittest import mock

_path = Path(__file__).with_name("check_ir_after_p0.py")
_spec = importlib.util.spec_from_file_location("p0_structure_checker", _path)
checker = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(checker)


class OperatorCheckExecutionTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.ir = self.directory / "first_ir_after_p0.py"
        self.check_path = self.ir.with_name(self.ir.stem + "_check.py")
        self.ir.write_text(self.source(), encoding="utf-8")
        self.check_path.write_text('print("P0 = 3")\n', encoding="utf-8")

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
            + "# ---- VF 链 ----\n# ---- 计算流 ----\n"
            + "def simulate_kernel(x):\n    return x * x\n"
        )

    @staticmethod
    def result(stdout="P0 = 3\n", returncode=0, stderr=""):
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
            'print("P0 = 3")\n',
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
        for stdout in ("check finished\n", "P0 = 0\n"):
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
                    return_value=self.result(f"P0 = {peak}\n"),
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

    def test_zero_work_branch_cannot_mark_other_ub_branch_degenerate(self):
        source = self.source(degenerate=True).replace(
            "return x * x",
            "if x:\n        ub_fill = np.empty(8)\n        return ub_fill\n    return x",
        )
        self.assertFalse(checker.c_buffer_name(source)[0])
        self.assertIsNone(checker.c_buffer_name(source.replace("ub_fill", "gm_out"))[0])
        host_only = (
            "def preprocess():\n    ub_shape_meta = np.empty(1)\n"
            + self.source(degenerate=True)
        )
        self.assertIsNone(checker.c_buffer_name(host_only)[0])

    def test_explicit_zeroing_is_required_for_each_ub_array(self):
        source = self.source().replace(
            "return ub_x", "ub_y = np.zeros(8)\n    return ub_x, ub_y"
        )
        self.assertFalse(checker.c_buffer_name(source)[0])

    def test_embedded_run_does_not_publish_the_outer_receipt(self):
        self.check_path.write_text(
            'import os\nassert os.environ["GATE_LIB_DIR"] == "resources"\n'
            'assert not os.getenv("FUSION_CHECK_RESULTS")\nprint("P0 = 1")\n'
        )
        with mock.patch.dict(
            "os.environ", {"GATE_LIB_DIR": "resources", "FUSION_CHECK_RESULTS": "outer"}
        ):
            ok, detail = checker.c_runnable(str(self.check_path))
            self.assertTrue(ok, detail)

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
        other = self.directory / "second_ir_after_p0.py"
        other.write_text(self.source(), encoding="utf-8")
        other.with_name(other.stem + "_check.py").write_text("", encoding="utf-8")
        with mock.patch.object(
            checker.subprocess,
            "run",
            side_effect=[self.result("P0 = 3\n"), self.result("no peak\n")],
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
        peak_check = checker.c_p0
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


class TransferAlignmentTests(unittest.TestCase):
    @staticmethod
    def source(allocations, process):
        return (
            "# ---- UB buffer 申请 ----\n"
            "def init_buffer(td):\n"
            + "".join("    " + line + "\n" for line in allocations.splitlines())
            + "# ---- 计算流 ----\n"
            + process
            + "\n"
        )

    def test_computation_intermediates_do_not_inherit_mte_row_alignment(self):
        src = self.source(
            "ub_data = np.empty((2, 8), dtype=np.float32)\n"
            "ub_mean = np.empty((2, 1), dtype=np.float32)",
            "def simulate_kernel(gm_x, gm_y, ub_data, ub_mean):\n"
            "    ub_data[:, :] = gm_x[:, :]\n"
            "    np.sum(ub_data, axis=-1, keepdims=True, out=ub_mean)\n"
            "    gm_y[:, :] = ub_data[:, :]",
        )
        ok, detail = checker.c_ub_align(src)
        self.assertIs(ok, True, detail)
        self.assertIn("识别 1 个搬运buffer", detail)

    def test_known_misaligned_copyin_and_copyout_fail(self):
        for transfer in ("ub_data[:, :] = gm_x[:, :]", "gm_y[:, :] = ub_data[:, :]"):
            with self.subTest(transfer=transfer):
                src = self.source(
                    "ub_data = np.empty((2, 1), dtype=np.float32)",
                    "def simulate_kernel(gm_x, gm_y, ub_data):\n    " + transfer,
                )
                ok, detail = checker.c_ub_align(src)
                self.assertIs(ok, False, detail)
                self.assertIn("ub_data", detail)
                self.assertIn("行距 4B", detail)

    def test_gm_broadcast_alias_still_identifies_the_copyin_buffer(self):
        src = self.source(
            "ub_data = np.empty((2, 1), dtype=np.float32)",
            "def simulate_kernel(gm_x, ub_data):\n"
            "    expanded = np.broadcast_to(gm_x, (2, 1))\n"
            "    ub_data[:, :] = expanded[:, :]",
        )
        self.assertIs(checker.c_ub_align(src)[0], False)

    def test_symbolic_shape_is_pending_even_if_its_name_suggests_alignment(self):
        for width in ("n", "n_pad", "td.width"):
            with self.subTest(width=width):
                src = self.source(
                    f"ub_data = np.empty((2, {width}), dtype=np.float32)",
                    "def simulate_kernel(gm_x, ub_data, n, n_pad, td):\n"
                    "    ub_data[:, :] = gm_x[:, :]",
                )
                ok, detail = checker.c_ub_align(src)
                self.assertIs(ok, True, detail)
                self.assertIn("待算子验证", detail)
                self.assertIn("实际行距", detail)

    def test_ub_reshape_does_not_use_the_original_array_row_as_the_transfer_layout(
        self,
    ):
        src = self.source(
            "ub_data = np.empty((8, 1), dtype=np.float32)",
            "def simulate_kernel(gm_y, ub_data):\n"
            "    flat = ub_data.reshape(-1)\n"
            "    gm_y[:] = flat[:]",
        )
        ok, detail = checker.c_ub_align(src)
        self.assertIs(ok, True, detail)
        self.assertIn("搬运视图", detail)
        self.assertIn("需运行期核验", detail)

    def test_unresolved_transfer_helper_is_not_proof_of_alignment(self):
        src = self.source(
            "ub_data = np.empty((2, 1), dtype=np.float32)",
            "def simulate_kernel(gm_x, ub_data):\n    copy_rows(ub_data, gm_x)",
        )
        ok, detail = checker.c_ub_align(src)
        self.assertIs(ok, True, detail)
        self.assertIn("待算子验证", detail)
        self.assertIn("调用的搬运", detail)

    def test_aliases_in_other_functions_do_not_turn_a_computation_into_a_transfer(self):
        src = self.source(
            "ub_data = np.empty((2, 8), dtype=np.float32)\n"
            "ub_mean = np.empty((2, 1), dtype=np.float32)",
            "def preprocess(gm_x):\n    same = gm_x\n    return same\n"
            "def simulate_kernel(ub_data, ub_mean):\n"
            "    same = ub_data\n    ub_mean[:, :] = same[:, :1]",
        )
        ok, detail = checker.c_ub_align(src)
        self.assertIs(ok, True, detail)
        self.assertIn("识别 0 个搬运buffer", detail)

    def test_copyto_checks_known_allocation_bytes(self):
        src = self.source(
            "ub_data = np.empty((1,), dtype=np.float32)",
            "def simulate_kernel(gm_x, ub_data):\n    np.copyto(ub_data, gm_x)",
        )
        ok, detail = checker.c_ub_align(src)
        self.assertIs(ok, False, detail)
        self.assertIn("nbytes=4", detail)

    def test_existing_group_norm_has_no_generic_mte_alignment_violation(self):
        src = (_path.parent / "samples/group_norm_ir_after_p0.py").read_text()
        ok, detail = checker.c_ub_align(src)
        self.assertIs(ok, True, detail)
        self.assertIn("识别 4 个搬运buffer", detail)


if __name__ == "__main__":
    unittest.main()
