# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Exercise the route's Linux build driver with a local package fixture."""

import os
from pathlib import Path
import subprocess
import tempfile
import unittest

SCRIPT = (
    Path(__file__).resolve().parents[2]
    / "ops/ascendc-cross-gen-migration/routes/3510-to-2201/scripts/build_target.sh"
)
FIXTURE = """
set -eu
if [[ "$*" == "--pkg --help" ]]; then
    echo "  ${OPTION:---incremental}  reuse build"
    exit 0
fi
echo "$*" >> invocations
mkdir -p build build_out
for arg in "$@"; do
    if [[ $arg == --soc=* ]]; then dir=build/binary/${arg#*=}; fi
done
for op in op companion; do
    mkdir -p "$dir/src/$op/op_kernel" "$dir/bin/$op"
    cp "group/$op/op_kernel/x.h" "$dir/src/$op/op_kernel/"
    if [[ "$ACTION" != old_object || "$op" == op ]]; then
        cp "group/$op/op_kernel/x.h" "$dir/bin/$op/x.o"
    fi
done
case "$ACTION" in
    bad_copy) echo old > "$dir/src/op/op_kernel/x.h" ;;
    missing) rm "$dir/bin/companion/x.o" ;;
    drift) echo changed > group/op/op_kernel/x.h ;;
    kernel)
        dir=build/binary/ascend910b
        mkdir -p "$dir/gen" "$dir/bin/op" "$dir/src/op"
        if [[ ! -e "$dir/src/op/op_ascend910b_src_copy.done" ]]; then
            cp kernel.h "$dir/src/op/kernel.h"
            touch "$dir/src/op/op_ascend910b_src_copy.done"
        fi
        if [[ ! -e "$dir/gen/op_ascend910b_10.done" ]]; then
            cp "$dir/src/op/kernel.h" "$dir/bin/op/test.o"
            touch "$dir/gen/op_ascend910b_10.done"
        fi ;;
    fail) exit 42 ;;
    slow) sleep 5 ;;
    stale) exit 0 ;;
    empty) : > build_out/empty.run; exit 0 ;;
    multiple) echo other > build_out/other.run ;;
esac
echo "$*" > build_out/target.run
"""


class RouteBuildTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root / "build.sh").write_text(FIXTURE)
        for op in ("op", "companion"):
            folder = self.root / "group" / op / "op_kernel"
            folder.mkdir(parents=True)
            (folder / "x.h").write_text(op)
        self.log = self.root / "invocations"

    def build(self, mode, expected=0, **params):
        env = dict(os.environ)
        env.update(
            ASCEND_HOME_PATH=str(self.root),
            SOC_BUILD="ascend910b",
            BUILD_SECONDS="10",
            OP_NAME="op,companion",
            OP_DIRS="group/op:group/companion",
            EXPECT_KERNEL_CHANGE="",
            EQUIVALENT_KERNEL_REASON="",
            MIGRATION_DEADLINE_EPOCH="",
            JOBS="8",
            ACTION="ok",
        )
        env.update(params)
        result = subprocess.run(
            ["bash", str(SCRIPT), mode],
            cwd=self.root,
            env=env,
            text=True,
            capture_output=True,
            timeout=15,
        )
        self.assertEqual(result.returncode, expected, result.stdout + result.stderr)
        return result

    @unittest.skipUnless(os.name == "posix", "requires flock")
    def test_concurrent_writer_is_blocked(self):
        import fcntl

        state = self.root / ".migration-build"
        state.mkdir()
        with (state / "lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            result = self.build("first", expected=2)
            self.assertIn("another build", result.stderr)
            self.assertFalse(self.log.exists())

    @unittest.skipUnless(os.name == "posix", "requires bash and flock")
    def test_raw_incremental_in_disposable_checkout_is_checked(self):
        import shutil
        import sys

        folder = self.root / "route"
        folder.mkdir()
        for filename in (
            "bind_build.py",
            "build_target.sh",
            "check_artifacts.py",
            "local_capacity.py",
        ):
            shutil.copy2(SCRIPT.with_name(filename), folder)
        entry = self.root / "build.sh"
        entry.write_text("#!/bin/bash\n" + FIXTURE)
        original = entry.read_bytes()
        bind = [sys.executable, "route/bind_build.py"]
        for _ in range(2):
            subprocess.run(bind, cwd=self.root, check=True, capture_output=True)
        self.assertEqual(
            entry.read_text().count("BEGIN migration incremental entry"), 1
        )
        self.build("first")
        cmd = [
            "bash",
            "build.sh",
            "--pkg",
            "--ops=op,companion",
            "--soc=ascend910b",
            "--incremental",
            "-j8",
        ]
        env = dict(
            os.environ,
            ASCEND_HOME_PATH=str(self.root),
            ACTION="ok",
            OP_DIRS="group/op:group/companion",
            MIGRATION_DEADLINE_EPOCH="",
            MIGRATION_INNER_BUILD="",
        )
        src = self.root / "group/op/op_kernel/x.h"
        src.write_text("v2")
        result = subprocess.run(
            cmd, cwd=self.root, env=env, capture_output=True, text=True, timeout=15
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("evidence=.migration-build/retry.", result.stdout)
        self.assertEqual(len(self.log.read_text().splitlines()), 2)
        src.write_text("v3")
        bad = subprocess.run(
            cmd,
            cwd=self.root,
            env=dict(env, ACTION="bad_copy"),
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(bad.returncode, 0)
        self.assertIn("compiler input mismatch", bad.stderr)
        unsupported = subprocess.run(
            cmd + ["--unknown-flag"], cwd=self.root, env=env, capture_output=True
        )
        self.assertEqual(unsupported.returncode, 2)
        self.assertEqual(len(self.log.read_text().splitlines()), 3)
        subprocess.run(
            bind + ["--remove"], cwd=self.root, check=True, capture_output=True
        )
        self.assertEqual(entry.read_bytes(), original)

    def test_retry_after_compiler_error(self):
        self.build("first", 42, ACTION="fail")
        self.build("retry")
        base = "--pkg --ops=op,companion --soc=ascend910b -j8"
        self.assertEqual(
            self.log.read_text().splitlines(), [base, base + " --incremental"]
        )
        evidence = self.root / ".migration-build"
        self.assertEqual(len(list(evidence.glob("*/package.sha256"))), 1)
        self.assertEqual(len(list(evidence.glob("*/status"))), 2)

    def test_unconfirmed_option_never_triggers_full_rebuild(self):
        self.build("first")
        self.build("retry", 2, OPTION="--incremental-test")
        self.assertEqual(len(self.log.read_text().splitlines()), 1)

    def test_block_missing_companion_copy_mismatch_and_drift(self):
        self.build("first", 2, ACTION="missing")
        self.build("retry", 2, ACTION="bad_copy")
        self.build("retry", 2, ACTION="drift")
        self.assertFalse(list(self.root.glob(".migration-build/*/package.sha256")))

    def test_detect_one_stale_object_despite_other_changed_targets(self):
        self.build("first")
        for op in ("op", "companion"):
            (self.root / "group" / op / "op_kernel/x.h").write_text("updated")
        self.build("retry", 2, ACTION="old_object")
        self.build("retry")
        self.build("retry", 2, EXPECT_KERNEL_CHANGE="companion")

    def test_retry_archives_stale_state_for_current_soc_only(self):
        self.build("first", 42, ACTION="fail")
        gen = self.root / "build/binary/ascend910b/gen"
        other = self.root / "build/binary/ascend910_93/gen"
        for folder in (gen, other):
            folder.mkdir(parents=True)
            (folder / "compile_stop.flag").touch()
            (folder / "compile_pids.txt").write_text("99999999\n")
        (gen / "keep.done").touch()
        self.build("retry")
        evidence = next(self.root.glob(".migration-build/retry.*"))
        for item in ("compile_stop.flag", "compile_pids.txt"):
            self.assertEqual(
                (evidence / item).read_bytes(), (other / item).read_bytes()
            )
            self.assertFalse((gen / item).exists())
        self.assertTrue((gen / "keep.done").exists())

    def test_retry_rebuilds_only_target_kernel_markers(self):
        header = self.root / "kernel.h"
        header.write_text("first")
        self.build("first", ACTION="kernel")
        gen = self.root / "build/binary/ascend910b/gen"
        keep = [
            "op_ascend910b_src_1.done",
            "op_ascend910b_1_0.done",
            "other_ascend910b_10.done",
            "op_ascend910_93_10.done",
        ]
        for marker in keep:
            (gen / marker).touch()
        header.write_text("changed")
        self.build("retry", ACTION="kernel")
        evidence = next(self.root.glob(".migration-build/retry.*"))
        self.assertTrue((evidence / "op_ascend910b_10.done").exists())
        self.assertTrue((evidence / "op_ascend910b_src_copy.done").exists())
        self.assertEqual((gen.parent / "bin/op/test.o").read_text(), "changed")
        self.assertNotEqual(
            (evidence / "previous-kernels.sha256").read_bytes(),
            (evidence / "kernels.sha256").read_bytes(),
        )
        self.assertTrue(all((gen / marker).exists() for marker in keep))
        self.assertIn(
            "identical kernel objects", self.build("retry", ACTION="kernel").stderr
        )
        self.build("retry", 2)

    def test_retry_leaves_uncertain_compiler_state_intact(self):
        self.build("first", 42, ACTION="fail")
        gen = self.root / "build/binary/ascend910b/gen"
        gen.mkdir(parents=True)
        stop = gen / "compile_stop.flag"
        stop.touch()
        pids = gen / "compile_pids.txt"
        for entry in (str(os.getpid()), "invalid"):
            pids.write_text(entry)
            self.build("retry", 2)
            self.assertTrue(stop.exists())
            self.assertEqual(pids.read_text(), entry)
        pids.unlink()
        pids.symlink_to(self.log)
        self.build("retry", 2)
        self.assertTrue(stop.exists())
        self.assertEqual(len(self.log.read_text().splitlines()), 1)

    def test_cache_identity(self):
        self.build("retry", 2)
        self.build("first")
        self.build("first", 2)
        self.build("retry", 2, SOC_BUILD="ascend910_93")
        self.build("retry", 2, OP_NAME="other")
        self.build("retry", 2, CANN_VERSION="other")
        self.assertEqual(len(self.log.read_text().splitlines()), 1)

    def test_reject_stale_empty_and_ambiguous_outputs(self):
        self.build("first")
        for action in ("stale", "empty", "multiple"):
            with self.subTest(action=action):
                self.build("retry", 2, ACTION=action)
        self.assertFalse(
            list(self.root.glob(".migration-build/retry.*/package.sha256"))
        )

    def test_target_package_digest(self):
        self.build("first", SOC_BUILD="ascend910_93")
        manifest = next(self.root.glob(".migration-build/*/package.sha256"))
        self.assertIn("--soc=ascend910_93", self.log.read_text())
        cmd = ["sha256sum", "-c", str(manifest)]
        subprocess.run(cmd, cwd=self.root, check=True, capture_output=True)
        (self.root / "build_out/target.run").write_text("other")
        self.assertNotEqual(
            subprocess.run(cmd, cwd=self.root, capture_output=True).returncode, 0
        )

    def test_timed_out_retry_invalidates_cache(self):
        self.build("first")
        self.build("retry", 124, ACTION="slow", BUILD_SECONDS="1")
        self.build("retry", 2)
        self.assertEqual(len(self.log.read_text().splitlines()), 2)

    def test_timeout(self):
        self.build("first", 124, ACTION="slow", BUILD_SECONDS="1")
        self.assertFalse(list(self.root.glob(".migration-build/*/package.sha256")))

    def test_time_reserve_blocks_before_invalidating_cache(self):
        self.build("first")
        self.build(
            "retry",
            2,
            MIGRATION_DEADLINE_EPOCH="1",
            BUILD_ESTIMATE_SECONDS="3",
            VERIFY_RESERVE_SECONDS="5",
        )
        self.assertTrue((self.root / "build/.migration-config").exists())
        self.assertEqual(len(self.log.read_text().splitlines()), 1)
        self.build("retry")

    @unittest.skipUnless(os.name == "posix", "requires bash, flock, and symlinks")
    def test_retry_after_failed_first_detects_op_host_change_and_rejects_corrupt_state(
        self,
    ):
        host_dir = self.root / "group/op/op_host"
        host_dir.mkdir(parents=True)
        (host_dir / "def.cpp").write_text("// v1\n")
        self.build("first", 42, ACTION="fail")
        autogen = self.root / "build/autogen"
        autogen.mkdir(parents=True)
        stale_info = autogen / "aic-ascend910b-ops-info.json"
        stale_info.write_text("stale")
        # Editing op_host after a failed first build must invalidate autogen cache on retry
        (host_dir / "def.cpp").write_text("// v2\n")
        self.build("retry")
        self.assertFalse(stale_info.exists())
        # Corrupting .migration-last.json must block instead of silently treating cache as fresh
        (self.root / "build/.migration-last.json").write_text("{corrupt")
        self.build("retry", 2)

    @unittest.skipUnless(os.name == "posix", "requires symlinks")
    def test_build_symlink_outside_repo_is_refused(self):
        # First do a normal build to capture a valid .migration-config, then swap build -> outside symlink
        self.build("first")
        cfg_bytes = (self.root / "build/.migration-config").read_bytes()
        import shutil

        shutil.rmtree(self.root / "build")
        outside = tempfile.TemporaryDirectory()
        self.addCleanup(outside.cleanup)
        outside_path = Path(outside.name)
        (outside_path / ".migration-config").write_bytes(cfg_bytes)
        victim = outside_path / "binary/ascend910b/gen"
        victim.mkdir(parents=True)
        (victim / "sentinel.txt").write_text("do-not-delete")
        (self.root / "build").symlink_to(outside_path)
        self.build("retry", 2)
        self.assertTrue((victim / "sentinel.txt").exists())


if __name__ == "__main__":
    unittest.main()
