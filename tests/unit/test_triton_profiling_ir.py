# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------
import importlib.util
import pathlib
import subprocess
import tempfile
import unittest
from unittest import mock


SCRIPT = (
    pathlib.Path(__file__).resolve().parents[2]
    / "ops/triton-simulator-optimizer/scripts/board_ops.py"
)
SPEC = importlib.util.spec_from_file_location("board_ops", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class BishengirPreferenceTests(unittest.TestCase):
    """bishengir-compile 必须优先取当前 triton 包自带（真实编译用），PATH 放最后。"""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)

    def _exe(self, name):
        path = self.root / name
        path.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
        path.chmod(0o755)
        return str(path)

    def test_triton_package_compiler_wins_over_path(self):
        ta = self._exe("bishengir-ta")
        cann = self._exe("bishengir-cann")
        with mock.patch.object(MODULE, "_triton_backend_compiler", return_value=ta):
            with mock.patch.object(MODULE.shutil, "which", return_value=cann):
                self.assertEqual(MODULE.find_bishengir_compile(), ta)

    def test_path_is_last_resort_when_triton_compiler_missing(self):
        cann = self._exe("bishengir-cann")
        with mock.patch.object(MODULE, "_triton_backend_compiler", return_value=None):
            with mock.patch.object(MODULE.shutil, "which", return_value=cann):
                with mock.patch.object(MODULE.glob, "glob", return_value=[]):
                    self.assertEqual(MODULE.find_bishengir_compile(), cann)

    def test_explicit_argument_still_wins(self):
        explicit = self._exe("bishengir-explicit")
        ta = self._exe("bishengir-ta")
        with mock.patch.object(MODULE, "_triton_backend_compiler", return_value=ta):
            self.assertEqual(MODULE.find_bishengir_compile(explicit), explicit)


class ReplayLastPassTest(unittest.TestCase):
    def test_compile_failure_preserves_log_but_is_not_success(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = pathlib.Path(tmp) / "in.mlir"
            source.write_text("module {}\n")
            out = str(pathlib.Path(tmp) / "kernel.mlir")
            runs = [
                subprocess.CompletedProcess(
                    [], 0, stdout="--mlir-print-ir-after-all\n"
                ),
                subprocess.CompletedProcess([], 1, stdout="", stderr="parse error\n"),
            ]
            with mock.patch.object(MODULE.subprocess, "run", side_effect=runs):
                result = MODULE.replay_last_pass("binc", str(source), out)

            self.assertFalse(result["ok"])
            self.assertEqual(result["returncode"], 1)
            self.assertIn("parse error", result["reason"])
            self.assertFalse(pathlib.Path(out).exists())
            self.assertEqual(pathlib.Path(out + ".full").read_text(), "parse error\n")

    def test_success_extracts_last_ir_dump(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = pathlib.Path(tmp) / "in.mlir"
            source.write_text("module {}\n")
            out = str(pathlib.Path(tmp) / "kernel.mlir")
            dump = "before\nIR Dump After FinalPass\nmodule { func.func @kernel() }\n"
            runs = [
                subprocess.CompletedProcess(
                    [], 0, stdout="--mlir-print-ir-after-all\n"
                ),
                subprocess.CompletedProcess([], 0, stdout=dump, stderr=""),
            ]
            with mock.patch.object(MODULE.subprocess, "run", side_effect=runs) as run:
                result = MODULE.replay_last_pass("binc", str(source), out)

            self.assertTrue(result["ok"])
            self.assertEqual(pathlib.Path(out + ".full").read_text(), dump)
            self.assertEqual(
                pathlib.Path(out).read_text(),
                "IR Dump After FinalPass\nmodule { func.func @kernel() }\n",
            )
            compile_cmd = run.call_args_list[1].args[0]
            self.assertIn("--enable-auto-multi-buffer=True", compile_cmd)
            self.assertIn("--mlir-print-debuginfo", compile_cmd)
            self.assertEqual(compile_cmd[-1], "in.mlir")

    def test_actual_bishengir_input_precedes_ttadapter(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            (root / "k_ttadapter.mlir").write_text("old syntax")
            (root / "k_bishengir_input.mlir").write_text("actual input")
            selected, source = MODULE.select_ir_input(tmp, "k")
            self.assertEqual(source, "bishengir_input")
            self.assertTrue(selected.endswith("k_bishengir_input.mlir"))

    def test_direct_dump_output_is_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = pathlib.Path(tmp) / "in.mlir"
            source.write_text("module {}\n")
            out = str(pathlib.Path(tmp) / "kernel.mlir")
            with (
                mock.patch.dict(
                    MODULE.os.environ,
                    {
                        "BISHENGIR_PRINT_IR_FLAG": "--bishengir-print-ir-after=hivm-inject-sync"
                    },
                ),
                mock.patch.object(
                    MODULE.subprocess,
                    "run",
                    return_value=subprocess.CompletedProcess(
                        [], 0, stdout="module { llvm.func @kernel() }\n", stderr=""
                    ),
                ),
            ):
                result = MODULE.replay_last_pass("binc", str(source), out)
            self.assertTrue(result["ok"])
            self.assertIn("llvm.func", pathlib.Path(out).read_text())


class ReuseFingerprintTest(unittest.TestCase):
    """复用必须过指纹 sidecar：输入 md5 / target 变化、sidecar 或 .full 缺失均重放。"""

    def _make_replay(self, root):
        source = root / "k_bishengir_input.mlir"
        source.write_text("module {}")
        out = root / "k_last_pass.mlir"
        out.write_text("IR")
        (root / "k_last_pass.mlir.full").write_text("FULL")
        MODULE.write_replay_meta(str(out), str(source), "Ascend910_9372")
        return source, out

    def test_reuse_ok_then_input_change_forces_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, out = self._make_replay(pathlib.Path(tmp))
            self.assertTrue(
                MODULE.reusable_output(str(out), str(source), "Ascend910_9372")
            )
            source.write_text("module { changed }")
            self.assertFalse(
                MODULE.reusable_output(str(out), str(source), "Ascend910_9372")
            )

    def test_reuse_rejects_missing_sidecar_or_full(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            source, out = self._make_replay(root)
            pathlib.Path(str(out) + ".replay_meta.json").unlink()
            self.assertFalse(
                MODULE.reusable_output(str(out), str(source), "Ascend910_9372")
            )
            MODULE.write_replay_meta(str(out), str(source), "Ascend910_9372")
            pathlib.Path(str(out) + ".full").unlink()
            self.assertFalse(
                MODULE.reusable_output(str(out), str(source), "Ascend910_9372")
            )

    def test_reuse_rejects_target_change(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, out = self._make_replay(pathlib.Path(tmp))
            self.assertFalse(MODULE.reusable_output(str(out), str(source), "Ascend950"))

    def test_mix_aic_kernel_name_resolves_without_alias(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            (root / "k_mix_aic_bishengir_input.mlir").write_text("module {}")
            kernel, selected, source = MODULE.resolve_kernel_input(tmp, "k_mix_aic")
            self.assertEqual(kernel, "k_mix_aic")
            self.assertEqual(source, "bishengir_input")
            self.assertTrue(selected.endswith("k_mix_aic_bishengir_input.mlir"))

    def test_alias_fallback_only_when_original_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            (root / "k_bishengir_input.mlir").write_text("module {}")
            kernel, selected, source = MODULE.resolve_kernel_input(tmp, "k_mix_aic")
            self.assertEqual(kernel, "k")
            self.assertIn("via_alias", source)

    def test_success_writes_fingerprint_sidecar(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = pathlib.Path(tmp) / "in.mlir"
            source.write_text("module {}\n")
            out = str(pathlib.Path(tmp) / "kernel.mlir")
            dump = "IR Dump After FinalPass\nmodule {}\n"
            runs = [
                subprocess.CompletedProcess(
                    [], 0, stdout="--mlir-print-ir-after-all\n"
                ),
                subprocess.CompletedProcess([], 0, stdout=dump, stderr=""),
            ]
            with mock.patch.object(MODULE.subprocess, "run", side_effect=runs):
                result = MODULE.replay_last_pass("binc", str(source), out)
            self.assertTrue(result["ok"])
            self.assertEqual(result["input_md5"], MODULE.file_md5(str(source)))
            self.assertTrue(pathlib.Path(out + ".replay_meta.json").exists())


if __name__ == "__main__":
    unittest.main()
