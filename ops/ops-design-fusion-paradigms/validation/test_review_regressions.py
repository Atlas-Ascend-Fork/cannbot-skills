# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from test_rectification import checker

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "common"))
import fusion_plugin
from gate_lib import (
    GateLibError,
    GateSet,
    Parts,
    Source,
    Verdict,
    count_matches,
    knowledge_path,
)


class CheckerTests(unittest.TestCase):
    def test_mutex_scope_and_order(self):
        check = checker("sync").c_mutex_pairs
        for source in (
            "def a(): mutex_lock(V,1)\ndef b(): mutex_unlock(V,1)",
            "def a():\n if x: mutex_unlock(V,1)\n mutex_lock(V,1)",
            "if x: mutex_lock(V,1)\nelse: mutex_unlock(V,1)",
            "mutex_lock(V, MUTEX_IDS['a'])\nmutex_unlock(V, MUTEX_IDS['b'])",
            "mutex_lock(pipe=V,mutex_id=1)\nmutex_unlock(pipe=V,mutex_id=2)",
            "mutex_lock(V)\nmutex_unlock(V)",
        ):
            with self.subTest(source=source):
                self.assertFalse(check(source)[0])
        self.assertTrue(
            check(
                "mutex_lock(V, MUTEX_IDS[slots[i]])\nmutex_unlock(mutex_id=MUTEX_IDS[slots[i]], pipe=V)"
            )[0]
        )

    def test_children_do_not_inherit_receipt(self):
        env = {f"FUSION_CHECK_{k}": "parent" for k in ("RUN_ID", "RESULTS", "LOG")}
        with tempfile.TemporaryDirectory() as temp, patch.dict(os.environ, env):
            script = Path(temp) / "probe.py"
            script.write_text(
                f"import os\nassert not set({list(env)!r}).intersection(os.environ)\n",
                encoding="utf-8",
            )
            for stage in (
                "dag",
                "preprocess",
                "tiling",
                "p0",
                "vf",
                "buffer",
                "sync",
                "tag",
            ):
                with self.subTest(stage=stage):
                    module = checker(stage)
                    run = (
                        module.c02_runnable if stage == "buffer" else module.c_runnable
                    )
                    ok, detail = run(str(script))
                    self.assertTrue(ok, detail)
            for key in env:
                self.assertEqual(os.environ[key], "parent")

    def test_peak_is_a_complete_line(self):
        for stage, name in (("p0", "P0"), ("vf", "P1")):
            check = getattr(checker(stage), "c_" + name.lower())
            for text, expected in [
                (f"STEP{name} = 12", False),
                (f"{name} = 3.5", False),
                (f"log\n{name} = 3\n", True),
            ]:
                with self.subTest(text=text):
                    run = subprocess.CompletedProcess([], 0, stdout=text, stderr="")
                    self.assertEqual(
                        check("x = 1", "unused", check_run=(run, None))[0], expected
                    )

    def test_sync_uses_matching_sample_only(self):
        module = checker("sync")
        name = "broadcast_add_ir_after_sync.py"
        self.assertTrue(module.buffer_source(Path(module.SAMPLES_DIR) / name))
        with tempfile.TemporaryDirectory() as temp:
            self.assertEqual(module.buffer_source(Path(temp) / name), "")

    def test_source_hash_retains_line_endings(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "sample.py"
            path.write_bytes(b"x=1\r\n")
            source = Source.from_path(path)
            self.assertEqual(source.text.encode(), path.read_bytes())
            self.assertNotEqual(
                source.with_text("x=1\n").text.encode(), path.read_bytes()
            )


class GateTests(unittest.TestCase):
    def test_nonempty_control_required(self):
        with self.assertRaises(GateLibError):
            count_matches("missing", [Source("a")], control="")

    def test_cache_replays_nested_reads(self):
        gates = GateSet("audit", Parts(x=1, y=2))

        @gates.derive
        def inner(p):
            return p.x

        @gates.derive
        def outer(p):
            return gates.get("inner", p)

        gates.get("inner", gates.parts)
        gates.get("outer", gates.parts)

        @gates.gate(
            "check",
            inputs=("y",),
            must_catch=[("change", lambda p: p.mutate("y", lambda _: 0))],
        )
        def check(p):
            return Verdict(True, gates.get("outer", p))

        with self.assertRaisesRegex(GateLibError, "未声明"):
            gates.run(selftests=False, exit_on_finish=False, stream=io.StringIO())

    def test_artifact_mutation_must_change_the_observed_input(self):
        for kind in ("structural", "liveness"):
            for change, expected in (
                ("noop", False),
                ("restore", False),
                ("real", True),
            ):
                calls = []
                gates = GateSet(
                    "artifact", Parts(ir=Source("ok"), tbl=True), artifact_parts=("ir",)
                )

                def mutate(parts):
                    calls.append(change)
                    if change != "noop":
                        parts = parts.mutate("ir", lambda src: src.with_text("bad"))
                    if change == "restore":
                        parts = parts.mutate("ir", lambda src: src.with_text("ok"))
                    return parts.mutate("ir", lambda src: src).mutate(
                        "tbl", lambda _: False
                    )

                @gates.gate(
                    "structure",
                    kind=kind,
                    inputs=("ir", "tbl"),
                    must_catch=[("change", mutate)],
                )
                def check(parts):
                    return Verdict(
                        parts.ir.text == "ok" and parts.tbl, (parts.ir.text, parts.tbl)
                    )

                with self.subTest(kind=kind, change=change):
                    self.assertEqual(
                        gates.run(exit_on_finish=False, stream=io.StringIO()), expected
                    )
                    result = gates.results()["structure"]
                    self.assertEqual(result["counted"], expected)
                    self.assertEqual(
                        result["selftest_evidence"][0]["mutated_parts"],
                        ["ir", "tbl"] if expected else ["tbl"],
                    )
                    self.assertEqual(calls, [change])

    def test_positive_mutation_and_results(self):
        gates = GateSet("mutations", Parts(x=1))

        @gates.gate(
            "positive",
            inputs=("x",),
            must_catch=[("negative", lambda p: p.mutate("x", lambda _: -1))],
            must_not_catch=[
                ("noop", lambda p: p.mutate("x", lambda x: x)),
                ("invalid", lambda p: 1),
            ],
        )
        def positive(p):
            return Verdict(p.x > 0, {"data": [p.x]})

        self.assertFalse(gates.run(exit_on_finish=False, stream=io.StringIO()))
        res = gates.results()["positive"]
        self.assertEqual([item[1] for item in res["selftests"]], [True, False, False])
        res["evidence"]["data"].clear()
        res["selftest_evidence"][0]["mutated_parts"].clear()
        fresh = gates.results()["positive"]
        self.assertEqual(fresh["evidence"]["data"], [1])
        self.assertEqual(fresh["selftest_evidence"][0]["mutated_parts"], ["x"])

    def test_no_empty_gates(self):
        with self.assertRaises(GateLibError):
            GateSet("empty", Parts(x=1)).run(exit_on_finish=False, stream=io.StringIO())

    def test_knowledge_root(self):
        with (
            tempfile.TemporaryDirectory() as temp,
            patch.dict(os.environ, {"REGBASE_KNOWLEDGE_ROOT": temp}),
        ):
            root = Path(temp)
            (root / "escape").symlink_to(ROOT)
            for rel in (
                str(ROOT / "SKILL.md"),
                "../" + root.name + "/escape/SKILL.md",
                "escape/SKILL.md",
                "references/knowledge/api/regbase_api_whitelist.md",
            ):
                with self.subTest(rel=rel), self.assertRaises(GateLibError):
                    knowledge_path(rel)

    def test_plugin_discovery_stays_with_installation(self):
        with (
            tempfile.TemporaryDirectory() as temp,
            patch.dict(os.environ, {}, clear=True),
        ):
            root = Path(temp)
            module = (
                root
                / "project/.agents/skills/ops-design-fusion-paradigms/common/fusion_plugin.py"
            )

            def make_plugin(base):
                agent = (
                    base
                    / ".cannbot/plugins/ops-fusion-design/agents/design-sync-planner/AGENT.md"
                )
                agent.parent.mkdir(parents=True)
                agent.touch()
                return agent.parents[2]

            with patch.object(fusion_plugin, "__file__", str(module)):
                make_plugin(root)
                with self.assertRaises(FileNotFoundError):
                    fusion_plugin.plugin_root()
                local = make_plugin(root / "project")
                self.assertEqual(fusion_plugin.plugin_root(), local)

    def test_invalid_explicit_roots(self):
        for name, resolve in (
            ("FUSION_PLUGIN_ROOT", fusion_plugin.plugin_root),
            ("GATE_LIB_DIR", fusion_plugin.skill_root),
        ):
            for bad in ("", "."):
                with (
                    patch.dict(os.environ, {name: bad}),
                    self.assertRaises(FileNotFoundError),
                ):
                    resolve()
