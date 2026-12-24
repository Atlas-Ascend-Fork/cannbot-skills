# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Offline regression checks for the standalone DSL templates."""

import ast
import csv
import json
import runpy
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

ROOT = (
    Path(__file__).resolve().parents[2]
    / "ops/ascendc-registry-invoke-template/references"
)


class OpKitTemplates(unittest.TestCase):
    def initialize(self, template, name, output):
        script = ROOT.parent / "scripts/init_dsl_op.py"
        return subprocess.run(
            [
                sys.executable,
                script,
                "--template",
                template,
                "--name",
                name,
                "--output",
                output,
            ],
            capture_output=True,
            text=True,
        )

    def test_generate_standalone_projects(self):
        for template in ("add", "reduce", "broadcast", "matmul", "attention"):
            with self.subTest(template=template), tempfile.TemporaryDirectory() as tmp:
                project = Path(tmp) / "new project"
                result = self.initialize(template, "MyMul", project)
                self.assertEqual(result.returncode, 0, result.stderr)
                for name in (
                    "CMakeLists.txt",
                    "package/pack_run.sh",
                    "examples/aclnn_sample.h",
                    "publish_opkit.py",
                    "stage_vendor.py",
                ):
                    self.assertTrue((project / "common" / name).is_file(), name)
                source = (project / "op_dsl/my_mul.py").read_text()
                ast.parse(source)
                self.assertIn('@opkit.aclnn("MyMul")', source)
                self.assertIn('@aot.export("MyMul")', source)
                self.assertIn("MY_MUL_BLOCKS", source)
                self.assertIn("get_platform_info().vector_core_num", source)
                self.assertIn("assert block_num > 0", source)
                self.assertRegex(source, r"(?m)^    (\w+) = \1\.view\(\1\.shape\)$")
                self.assertIn("[block_num](", source)
                self.assertIn("get_block_num()", source)
                self.assertIn("dtypes.int64", source)
                # The launch scalar belongs only to the private host path.
                definitions = {
                    fn.name: [arg.arg for arg in fn.args.args]
                    for fn in ast.walk(ast.parse(source))
                    if isinstance(fn, ast.FunctionDef)
                }
                self.assertEqual(definitions["run"][-1], "block_num")
                self.assertNotIn("block_num", definitions["my_mul"])
                cpp = (project / "examples/test_aclnn_my_mul.cpp").read_text()
                self.assertIn("aclnnMyMulGetWorkspaceSize", cpp)
                with (project / "tests/ttk/cases.csv").open(newline="") as cases:
                    apis = {row["api_name"] for row in csv.DictReader(cases)}
                self.assertEqual(apis, {"aclnnMyMul"})
                plugin = ast.parse((project / "tests/ttk/golden.py").read_text())
                classes = {n.name for n in plugin.body if isinstance(n, ast.ClassDef)}
                self.assertIn("aclnnMyMul".capitalize() + "TestSpec", classes)
                help_text = subprocess.check_output(
                    ["bash", project / "build.sh", "--help"], text=True
                )
                self.assertIn("MY_MUL_BLOCKS", help_text)

    def test_invalid_name_and_existing_project(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "out"
            for name in ("../Bad", "bad name", "Class"):
                self.assertNotEqual(self.initialize("add", name, output).returncode, 0)
                self.assertFalse(output.exists())
            output.mkdir()
            marker = output / "README.md"
            marker.write_text("local changes")
            self.assertNotEqual(self.initialize("add", "MyMul", output).returncode, 0)
            self.assertEqual(marker.read_text(), "local changes")

    def test_verify_published_package(self):
        verify = runpy.run_path(str(ROOT / "common/publish_opkit.py"))["verify_package"]
        integrity = Mock()
        package = Mock()
        package.snake_case.return_value = "my_add"
        modules = {"opkit.integrity": integrity, "opkit.package": package}
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, modules):
            output = Path(tmp)
            module = output / "aclnn/my_add"
            module.mkdir(parents=True)
            descriptor = output / "package.json"
            valid = {
                "kind": "opkit",
                "target": "dav-3510",
                "mode": "all",
                "operators": ["MyAdd"],
                "modules": {"MyAdd": "aclnn/my_add"},
            }
            descriptor.write_text(json.dumps(valid))
            for filename in ("plan.json", "CMakeLists.txt"):
                with self.assertRaisesRegex(FileNotFoundError, filename):
                    verify(output, "MyAdd", "dav-3510")
                (module / filename).touch()
            verify(output, "MyAdd", "dav-3510")
            integrity.verify_manifest.assert_called_with(output)
            package.snake_case.assert_called_with("MyAdd")

            for key, wrong in (
                ("kind", "unknown"),
                ("target", "other"),
                ("mode", "partial"),
                ("operators", ["Other"]),
                ("modules", {"MyAdd": "aclnn/other"}),
                ("modules", {"Other": "aclnn/my_add"}),
            ):
                with self.subTest(key=key, wrong=wrong):
                    descriptor.write_text(json.dumps({**valid, key: wrong}))
                    with self.assertRaisesRegex(ValueError, key):
                        verify(output, "MyAdd", "dav-3510")

            integrity.verify_manifest.side_effect = ValueError("manifest mismatch")
            with self.assertRaisesRegex(ValueError, "manifest mismatch"):
                verify(output, "MyAdd", "dav-3510")

    def test_stage_requires_operator_header(self):
        with tempfile.TemporaryDirectory() as tmp:
            package = Path(tmp)
            vendor = package / "vendor"
            lib = package / "libcust_opapi.so"
            lib.touch()
            descriptor = package / "package.json"
            api = package / "aclnn/add_dsl/op_api"
            api.mkdir(parents=True)
            (api / "aclnn_other.h").touch()
            kernel = package / "kernel/ascend950/AddDsl"
            kernel.mkdir(parents=True)
            (kernel / "add.o").touch()
            meta = {
                "supportInfo": {"simplifiedKey": ["AddDsl/test"]},
                "filePath": "ascend950/AddDsl/add.o",
                "coreType": "VectorCore",
            }
            (kernel / "add.json").write_text(json.dumps(meta))
            script = ROOT / "common/stage_vendor.py"
            cmd = [
                sys.executable,
                script,
                "--package",
                package,
                "--vendor",
                vendor,
                "--lib",
                lib,
            ]
            for modules, message in [
                ({}, "no ACLNN modules"),
                ({"AddDsl": "aclnn/add_dsl"}, "aclnn_add_dsl.h"),
            ]:
                descriptor.write_text(json.dumps({"modules": modules}))
                result = subprocess.run(cmd, capture_output=True, text=True)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(message, result.stderr)
                self.assertFalse(vendor.exists())
            (api / "aclnn_add_dsl.h").touch()
            subprocess.run(cmd, check=True, capture_output=True)
            self.assertTrue(
                (vendor / "op_api/include/aclnnop/aclnn_add_dsl.h").is_file()
            )


if __name__ == "__main__":
    unittest.main()
