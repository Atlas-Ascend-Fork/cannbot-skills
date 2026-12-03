#!/usr/bin/env python3
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""CANN 版本指纹一致性：collect.sh / dispatch_probe / build_sim_index 必须同口径。"""

import importlib.util
import os
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "ops/triton-simulator-optimizer/scripts"


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


cann_env = load_module("cann_env_under_test", SCRIPTS / "cann_env.py")


class CannVersionTagTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def install(self, relative, version="9.3.0", timestamp="20261203"):
        home = self.root / relative
        (home / "compiler").mkdir(parents=True)
        (home / "compiler/version.info").write_text(
            f"Version={version}\ntimestamp={timestamp}\n", encoding="utf-8"
        )
        return home

    @staticmethod
    def compare(first, second):
        build = load_module(
            "build_sim_index_for_comparison", SCRIPTS / "build_sim_index.py"
        )
        rounds = {}
        for position, tag in enumerate((first, second), 1):
            rounds[f"round{position}"] = {
                "env": {
                    "impl_sha256": "a" * 64,
                    "task_sha256": "b" * 64,
                    "task_json_sha256": "not-applicable",
                    "soc_version": "Ascend910B4",
                    "cann_version": tag,
                },
                "collections": [
                    {
                        "kernel": "k",
                        "status": "collected",
                        "sim_workload": {"mode": "real"},
                    }
                ],
            }
        return build.compute_comparability({"rounds": rounds})["k"]

    @staticmethod
    def tag(home):
        return cann_env.cann_version_tag({"ASCEND_HOME_PATH": str(home)})

    def test_symlinked_home_resolves_to_real_install(self):
        real = self.install("cann-9.3.0/cann")
        link = self.root / "latest/cann"
        link.parent.mkdir()
        try:
            link.symlink_to(real, target_is_directory=True)
        except (OSError, NotImplementedError):
            self.skipTest("当前平台不允许创建目录软链")
        self.assertEqual(self.tag(link), self.tag(real))
        self.assertNotEqual(self.tag(real), "unknown")

    def test_distinct_versions_with_same_basename_are_not_comparable(self):
        first = self.install("cann-9.2.0/cann", version="9.2.0")
        second = self.install("cann-9.3.0/cann", version="9.3.0")
        tags = (self.tag(first), self.tag(second))
        self.assertNotIn("unknown", tags)
        self.assertNotEqual(*tags)
        self.assertFalse(self.compare(*tags)["comparable"])

    def test_same_version_with_different_builds_is_not_comparable(self):
        first = self.install("first/cann", timestamp="20261124")
        second = self.install("second/cann", timestamp="20261203")
        self.assertFalse(self.compare(self.tag(first), self.tag(second))["comparable"])

    def test_identical_metadata_at_different_paths_is_comparable(self):
        first = self.install("first/cann")
        second = self.install("second/renamed-toolkit")
        self.assertEqual(self.tag(first), self.tag(second))
        self.assertTrue(self.compare(self.tag(first), self.tag(second))["comparable"])

    def test_component_metadata_change_invalidates_fingerprint(self):
        home = self.install("cann")
        runtime = home / "runtime/version.info"
        runtime.parent.mkdir()
        runtime.write_text("Version=9.3.0\ntimestamp=1\n", encoding="utf-8")
        before = self.tag(home)
        runtime.write_text("Version=9.3.0\ntimestamp=2\n", encoding="utf-8")
        self.assertNotEqual(before, self.tag(home))

    def test_nonexistent_explicit_home_is_unknown_without_fallback(self):
        valid = self.install("cann-9.3.0")
        with mock.patch.object(cann_env.glob, "glob", return_value=[str(valid)]):
            self.assertEqual(self.tag(self.root / "missing/cann-99.0.0"), "unknown")

    def test_directory_name_without_metadata_is_unknown(self):
        home = self.root / "cann-99.0.0"
        home.mkdir()
        self.assertEqual(self.tag(home), "unknown")

    def test_unrecognized_or_unreadable_metadata_is_unknown(self):
        home = self.install("cann")
        metadata = home / "compiler/version.info"
        for content in ("", "timestamp=20261203\n"):
            metadata.write_text(content, encoding="utf-8")
            self.assertEqual(self.tag(home), "unknown")
        with mock.patch.object(
            cann_env.Path, "read_bytes", side_effect=PermissionError
        ):
            self.assertEqual(self.tag(home), "unknown")

    def test_legacy_or_unknown_cann_tags_are_never_comparable(self):
        for tag in ("cann", "latest", "cann-9.3.0", "unknown"):
            with self.subTest(tag=tag):
                self.assertFalse(self.compare(tag, tag)["comparable"])

    def test_autodetect_picks_highest_version_naturally(self):
        old = self.install("cann-9.2.0", version="9.2.0")
        latest = self.install("cann-9.10.0", version="9.10.0")
        fake = [str(old), str(latest), str(self.root / "cann-99.0.0")]
        with mock.patch.object(cann_env.glob, "glob", return_value=fake):
            tag = cann_env.cann_version_tag({})
        self.assertEqual(tag, self.tag(latest))

    def test_entry_points_share_one_implementation(self):
        build = load_module("build_sim_index_for_tag", SCRIPTS / "build_sim_index.py")
        with mock.patch.dict(sys.modules, {"torch": types.ModuleType("torch")}):
            probe = load_module("dispatch_probe_for_tag", SCRIPTS / "dispatch_probe.py")
        home = self.install("cann")
        expected = self.tag(home)
        with mock.patch.dict(os.environ, {"ASCEND_HOME_PATH": str(home)}, clear=False):
            self.assertEqual(build.detect_cann_version(), expected)
            self.assertEqual(probe._detect_cann_version(), expected)
            actual = subprocess.check_output(
                [sys.executable, str(SCRIPTS / "cann_env.py")], text=True
            ).strip()
            self.assertEqual(actual, expected)

    def test_cli_empty_home_does_not_fall_back_to_environment(self):
        home = self.install("cann")
        actual = subprocess.check_output(
            [sys.executable, str(SCRIPTS / "cann_env.py"), "--home", ""],
            env=dict(os.environ, ASCEND_HOME_PATH=str(home)),
            text=True,
        ).strip()
        self.assertEqual(actual, "unknown")


if __name__ == "__main__":
    unittest.main()
