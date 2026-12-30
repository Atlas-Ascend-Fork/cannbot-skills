# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Regression cases for the Fusion-IR checkers and the Group route."""

import ast
from copy import deepcopy
import importlib.util
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from integration_support import require_plugin, require_skill
from vector_sample_checks import (
    IR_ROOT,
    _check_allocations,
    _check_double_buffer,
    _observe_allocation,
    _observe_slot,
    _slot_expression,
    assert_output,
    bind,
    load_ir,
    reference,
    samples,
    stage_path,
)


def load_source(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def checker(stage):
    return load_source(
        f"_check_{stage}",
        IR_ROOT / "ir-stages" / f"ir_after_{stage}" / f"check_ir_after_{stage}.py",
    )


def phase(
    name, group="K0", *, pub=(), con=(), handoff=(), barrier=False, isolated=False
):
    return {
        "name": name,
        "domain": 2,
        "role": "mixed",
        "partition": "work_begin",
        "kernel_group": group,
        "exec_domain": "ISOLATED_KERNEL" if isolated else "PHASE",
        "publish": list(pub),
        "consume": list(con),
        "handoff": list(handoff),
        "sync_after": "ALL_CORE_BARRIER" if barrier else "NONE",
    }


class RectificationTests(unittest.TestCase):
    def test_partition_uses_executable_index_dependencies(self):
        check = checker("buffer").c06_partition
        for body, accepted in [
            ("for row in range(block_idx, len(x), 4): out[row] = x[row]", True),
            ('"""tile_id"""\n out[:] = x[:]', False),
            ("tile_id = block_idx * 2\n out[:] = x[:]", False),
            ("if block_idx == 0: out[block_idx] = x[block_idx]", False),
            ("if False: out[block_idx] = x[block_idx]", False),
            ("start = block_idx * 2\n out[start:start+2] = x[start:start+2]", True),
        ]:
            with self.subTest(body=body):
                src = "def ir_after_buffer(block_idx, x, out):\n " + body
                self.assertEqual(check(src, 4)[0], accepted)
        source = (
            "def copy(rank, x, out): out[rank] = x[rank]\n"
            "def ir_after_buffer(x, out):\n"
            " for owner in range(4): copy(owner, x, out)"
        )
        self.assertTrue(check(source, 4)[0])
        self.assertFalse(
            check(source.replace("copy(owner, x, out)", "out[:] = x[:]"), 4)[0]
        )

    def test_broadcast_inputs_and_base(self):
        preprocess = load_ir("broadcast_add", "preprocess")
        with self.assertRaises(ValueError):
            preprocess.preprocess(np.zeros((2, 8)), np.zeros((3, 8)), np.zeros((1, 8)))
        p0, vf = (load_ir("broadcast_add", stage) for stage in ("p0", "vf"))
        for case_id, cores, tensors in samples("broadcast_add"):
            a = bind("broadcast_add", p0, cores, tensors)
            b = bind("broadcast_add", vf, cores, tensors)
            with self.subTest(case_id=case_id):
                self.assertEqual(vars(a[-2]), vars(b[-2]))
                np.testing.assert_array_equal(
                    p0.simulate_kernel(*a), vf.simulate_kernel(*b)
                )
        a, b, c = (
            np.array([2048], np.float16),
            np.array([1], np.float16),
            np.array([-2048], np.float16),
        )
        np.testing.assert_array_equal(
            vf.simulate_kernel(*bind("broadcast_add", vf, 3, (a, b, c))),
            np.array([0], np.float16),
        )

    def test_broadcast_split_fields(self):
        mod = checker("tiling")
        pre = ("AA", (10, 8), (8, 1), np.dtype("float32"), "optional")
        td = SimpleNamespace(
            block_dim=3, base=3, rem=1, ub_split_axis=0, ub_outer=10, ub_inner=1
        )
        with patch.object(mod, "replay", return_value=(pre, td)):
            self.assertTrue(mod.c_balance("ir.py", "check.py")[0])
            self.assertTrue(mod.c_ub_outer("ir.py", "check.py")[0])
            td.base = 2
            self.assertFalse(mod.c_balance("ir.py", "check.py")[0])
        self.assertFalse(mod._check_balanced(10, 2.5, 4, 0)[0])
        custom = SimpleNamespace(main_size=4)
        with patch.object(mod, "replay", return_value=(pre, custom)):
            self.assertIsNone(mod.c_balance("ir.py", "check.py")[0])
            self.assertIsNone(mod.c_ub_outer("ir.py", "check.py")[0])

    def test_tiling_incomplete_shared_fields(self):
        mod = checker("tiling")
        pre = ("AA", (7, 4), (4, 1), np.dtype("float32"))
        td = SimpleNamespace(block_dim=3, base=2)
        with patch.object(mod, "replay", return_value=(pre, td)):
            self.assertFalse(mod.c_balance("ir.py", "check.py")[0])
        td.rem = 1
        with patch.object(mod, "replay", return_value=(pre, td)):
            self.assertTrue(mod.c_balance("ir.py", "check.py")[0])

        pre = ("AR", (7, 4), (4, 1), np.dtype("float32"))
        td = SimpleNamespace(
            block_dim=3, block_split_a=3, block_split_r=1, base_a=2, rem_a=1, base_r=4
        )
        with patch.object(mod, "replay", return_value=(pre, td)):
            self.assertFalse(mod.c_balance("ir.py", "check.py")[0])

    def test_sample_checksums_are_fixed_and_stage_specific(self):
        loader = load_source("_checksums", IR_ROOT / "common" / "sample_checksums.py")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            name = "ir_after_p0/samples/sample.py"
            source = root / name
            source.parent.mkdir(parents=True)
            source.write_text("changed", encoding="utf-8")
            for stage, digest in (("ir_after_p0", "a" * 64), ("ir_after_vf", "b" * 64)):
                manifest = root / f"{stage}.sha256"
                manifest.write_text(f"{digest}  {name}\n", encoding="utf-8")
            for stage, digest in (("ir_after_p0", "a" * 64), ("ir_after_vf", "b" * 64)):
                checker = root / stage / "samples" / "sample_check.py"
                self.assertEqual(loader.load_sample_checksums(checker)[source], digest)

    def test_sample_checksums_reject_invalid_entries(self):
        loader = load_source("_checksums", IR_ROOT / "common" / "sample_checksums.py")
        with tempfile.TemporaryDirectory() as tmp:
            manifest = Path(tmp) / "ir_after_vf.sha256"
            checker = Path(tmp) / "ir_after_vf/samples/sample_check.py"
            name = "ir_after_vf/samples/sample.py"
            valid = f"{'a' * 64}  {name}\n"
            for content in (
                valid * 2,
                f"bad  {name}\n",
                valid.replace(name, "../other.py"),
            ):
                with self.subTest(content=content), self.assertRaises(ValueError):
                    manifest.write_text(content, encoding="utf-8")
                    loader.load_sample_checksums(checker)

    def test_slot_expression_uses_only_bound_fields(self):
        sizes = {"td.base_a": 4, "td.rem_a": 1, "dtype.itemsize": 2}
        self.assertEqual(_slot_expression("(td.base_a + (td.rem_a > 0),)", sizes), (5,))
        self.assertEqual(_slot_expression("td.base_a * dtype.itemsize", sizes), 8)
        for expression in (
            "td.missing",
            "td.__class__",
            "int(4)",
            "2 ** 8",
            "sizes[0]",
        ):
            with self.subTest(expression=expression), self.assertRaises(ValueError):
                _slot_expression(expression, sizes)

    def test_physical_slot_declarations(self):
        op = "broadcast_add"
        ir = load_ir(op, "buffer")
        case, cores, tensors = next(samples(op))
        args = bind(op, ir, cores, tensors)
        result, blocks, _, _ = _observe_allocation(ir, args)
        self.assertGreater(_check_allocations(ir, args, result.dtype, blocks, case), 0)
        for field, value in (
            ("shape", "(1,)"),
            ("dtype", "int8"),
            ("capacity_bytes", "1"),
            ("alignment", "128"),
        ):
            with self.subTest(field=field):
                declarations = deepcopy(ir.UB_BUFFERS)
                declarations[0][field] = value
                with (
                    patch.object(ir, "UB_BUFFERS", declarations),
                    self.assertRaises(AssertionError),
                ):
                    _check_allocations(ir, args, result.dtype, blocks, case)

    def test_cross_core_overlapping_slots(self):
        op = "broadcast_add"
        ir = load_ir(op, "buffer")
        case, cores, tensors = next(samples(op))
        args = bind(op, ir, cores, tensors)
        storage, offsets = {}, {}

        def overlapping_slot(name, shape, dtype):
            if name not in storage:
                storage[name] = np.empty(shape[0] + cores, dtype=dtype)
                offsets[name] = 0
            start = offsets[name]
            offsets[name] += 1
            end = start + shape[0]
            return storage[name][start:end]

        with patch.object(ir, "_ub_alloc", overlapping_slot):
            result, blocks, _, _ = _observe_allocation(ir, args)
        self.assertNotEqual(blocks[0][0][1].ctypes.data, blocks[1][0][1].ctypes.data)
        assert_output(result, load_ir(op, "dag").broadcast_add_dag(*tensors), case)
        with self.assertRaisesRegex(AssertionError, "跨核 UB 重叠"):
            _check_allocations(ir, args, result.dtype, blocks, case)

    def test_same_core_slots_overlap(self):
        op = "broadcast_add"
        ir = load_ir(op, "buffer")
        case, cores, tensors = next(samples(op))
        args = bind(op, ir, cores, tensors)
        allocations = {}

        for overlap in (False, True):
            with self.subTest(overlap=overlap):

                def allocate(name, shape, dtype):
                    width = shape[0]
                    if name == "ub_a0":
                        allocations["input"] = np.empty(2 * width, dtype=dtype)
                        return allocations["input"][:width]
                    if name == "ub_a1":
                        offset = 1 if overlap else width
                        end = offset + width
                        return allocations["input"][offset:end]
                    return np.empty(shape, dtype=dtype)

                with patch.object(ir, "_ub_alloc", allocate):
                    result, blocks, ranges, writes = _observe_allocation(ir, args)
                assert_output(
                    result, load_ir(op, "dag").broadcast_add_dag(*tensors), case
                )
                _check_double_buffer(ir, args, ranges, writes, case)
                if overlap:
                    with self.assertRaisesRegex(AssertionError, "同核 UB 重叠"):
                        _check_allocations(ir, args, result.dtype, blocks, case)
                else:
                    _check_allocations(ir, args, result.dtype, blocks, case)

    def test_observed_slot_tracks_views_but_not_copies(self):
        writes = []
        slot = _observe_slot(np.zeros(4), "slot", writes)
        slot[0] = 1
        view = slot[1:][::2]
        view[:] = 2
        self.assertEqual(writes, ["slot", "slot"])
        copied = slot[[0, 2]]
        copied[:] = 3
        self.assertEqual(writes, ["slot", "slot"])
        np.testing.assert_array_equal(slot, [1, 2, 0, 2])

    def test_double_buffer_uses_both_slots(self):
        op = "broadcast_add"
        ir = load_ir(op, "buffer")
        case, cores, tensors = next(samples(op))
        args = bind(op, ir, cores, tensors)
        _, _, ranges, writes = _observe_allocation(ir, args)
        _check_double_buffer(ir, args, ranges, writes, case)

        init_buffer = ir.init_buffer

        def reuse_first_slot(*params):
            # 保留两套真实分配，让两个槽号都指向首槽，模拟不轮换的实现。
            ub_a, ub_b, ub_c, ub_y = init_buffer(*params)
            return (ub_a[0], ub_a[0]), (ub_b[0], ub_b[0]), ub_c, ub_y

        with patch.object(ir, "init_buffer", reuse_first_slot):
            result, blocks, ranges, writes = _observe_allocation(ir, args)
        assert_output(result, load_ir(op, "dag").broadcast_add_dag(*tensors), case)
        _check_allocations(ir, args, result.dtype, blocks, case)
        with self.assertRaisesRegex(AssertionError, "双缓冲轮换不符"):
            _check_double_buffer(ir, args, ranges, writes, case)

    def test_reduce_mean_split_fields(self):
        x = np.ones((10, 1000), np.float32)
        for stage in ("tiling", "p0", "vf", "buffer", "sync"):
            with self.subTest(stage=stage):
                ir = load_ir("reduce_mean", stage)
                td = bind("reduce_mean", ir, 3, (x,))[1]
                self.assertEqual(
                    (td.block_dim, td.ub_inner_a, td.ub_outer_a), (3, 4, 1)
                )

        mod = checker("tiling")
        ir = load_ir("reduce_mean", "tiling")
        td = bind("reduce_mean", ir, 3, (x,))[1]
        with (
            patch.object(mod, "replay", return_value=(ir.preprocess(x), td)),
            patch.object(mod, "load_module", return_value=SimpleNamespace()),
        ):
            self.assertTrue(mod.c_ub_outer("ir.py", "check.py")[0])
            td.ub_split_axis_a = 1
            self.assertFalse(mod.c_ub_outer("ir.py", "check.py")[0])

    def test_reduce_mean_fp16_across_r_tiles(self):
        _, cores, inputs = next(
            case
            for case in samples("reduce_mean")
            if case[0] == "reduce_fp16_r_cancellation"
        )
        expected = reference(
            "reduce_mean", load_ir("reduce_mean", "dag").reduce_mean_dag, inputs
        )
        entries = {
            "p0": "simulate_kernel",
            "vf": "simulate_kernel",
            "buffer": "ir_after_buffer",
            "sync": "ir_after_sync",
        }
        for stage, entry in entries.items():
            with self.subTest(stage=stage):
                ir = load_ir("reduce_mean", stage)
                args = bind("reduce_mean", ir, cores, inputs)
                self.assertGreater(args[1].ub_outer_r, 1)
                actual = getattr(ir, entry)(*args)
                self.assertEqual(actual.dtype, expected.dtype)
                np.testing.assert_array_equal(actual, expected)

    def test_transposed_stride(self):
        mod = checker("preprocess")
        with tempfile.TemporaryDirectory() as tmp:
            ir, check = (Path(tmp) / name for name in ("ir.py", "check.py"))
            ir.write_text(
                "def preprocess(x):\n    return 'AA', x.shape, (1, 3), x.dtype\n",
                encoding="utf-8",
            )
            check.write_text(
                "import numpy as np\n"
                "def make_inputs():\n    return (np.empty((2, 3), dtype=np.float32).T,)\n"
                "def expected_stride(x):\n    return tuple(s // x.itemsize for s in x.strides)\n",
                encoding="utf-8",
            )
            self.assertTrue(mod.c_stride(str(ir), str(check))[0])
            ir.write_text(
                ir.read_text(encoding="utf-8").replace("(1, 3)", "(2, 1)"),
                encoding="utf-8",
            )
            self.assertFalse(mod.c_stride(str(ir), str(check))[0])

    def test_handoff_for_every_value(self):
        mod = checker("buffer")
        group = [
            phase("producer", pub=("a", "b"), barrier=True),
            phase("consumer", con=("a", "b")),
        ]
        self.assertTrue(mod.c07_handoff(group)[0])
        self.assertTrue(mod.c07b_exec_domain(group)[0])
        group[1]["domain"] = 1
        self.assertTrue(mod.c07_handoff(group)[0])
        missing = deepcopy(group)
        missing[1]["consume"].pop()
        self.assertFalse(mod.c07_handoff(missing)[0])
        missing = deepcopy(group)
        missing[0]["sync_after"] = "NONE"
        self.assertFalse(mod.c07_handoff(missing)[0])
        split = [
            phase("p", "K0", pub=("a",), handoff=("a",), isolated=True),
            phase("c", "K1", con=("a",), handoff=("a",), isolated=True),
        ]
        self.assertTrue(mod.c04_phase_plan(split, 2, False)[0])
        self.assertTrue(mod.c07_handoff(split)[0])
        self.assertTrue(mod.c07b_exec_domain(split)[0])
        split[1]["handoff"].clear()
        self.assertFalse(mod.c07_handoff(split)[0])
        split[1]["handoff"] = ["a"]
        split[0]["handoff"].clear()
        self.assertFalse(mod.c07_handoff(split)[0])
        split[1]["kernel_group"] = "K0"
        self.assertFalse(mod.c07b_exec_domain(split)[0])

    def test_degenerate_phase_plan_must_match_block_dim(self):
        mod = checker("buffer")
        for dim, domain, valid in (
            (None, 8, False),
            (1, 8, False),
            (8, 8, False),
            (1, 1, True),
        ):
            entry = phase("compute")
            entry["domain"] = domain
            plan = [entry]
            src = f"DEGENERATE = True\nPHASE_PLAN = {plan!r}\n"
            with self.subTest(dim=dim, domain=domain):
                self.assertEqual(mod.c04_phase_plan(plan, dim, True)[0], valid)
                self.assertEqual(mod.c06_partition(src, dim, True)[0], valid)
        self.assertTrue(mod.c04_phase_plan(None, None, True)[0])
        self.assertTrue(mod.c06_partition("DEGENERATE = True", None, True)[0])

    def test_phase_plan_rejects_invalid_block_dim_literals(self):
        check = checker("buffer").c04_phase_plan
        for block_dim, valid in (
            (-1, False),
            (True, False),
            (False, False),
            (0, True),
            (1, True),
        ):
            with self.subTest(block_dim=block_dim):
                self.assertEqual(check(None, block_dim, False)[0], valid)

    def test_handoff_single_block_and_invalid_declarations(self):
        mod = checker("buffer")
        self.assertFalse(mod.c07_handoff({}, 1)[0])
        self.assertFalse(mod.c07b_exec_domain({})[0])
        stages = [phase("p", pub=("a",)), phase("c", con=("a",))]
        for entry in stages:
            entry["domain"] = 1
        self.assertTrue(mod.c07_handoff(stages, 1)[0])
        self.assertFalse(mod.c07_handoff(stages, "td.block_dim")[0])
        self.assertFalse(mod.c07_handoff(stages, 2)[0])
        stages[0]["handoff"] = ["ghost"]
        self.assertFalse(mod.c07_handoff(stages, 1)[0])
        stages[0]["handoff"] = []
        stages[0]["publish"] = ["a", "a"]
        self.assertFalse(mod.c07_handoff(stages, 1)[0])

    def test_sync_failure_releases_resources_before_retry(self):
        for operator, vf in (
            ("broadcast_add", "vf_add_add"),
            ("group_norm", "vf_norm_scale_bias"),
            ("reduce_mean", "vf_scale"),
        ):
            with self.subTest(operator=operator):
                ir = load_ir(operator, "sync")
                case_id, cores, tensors = next(samples(operator))
                args = bind(operator, ir, cores, tensors)

                def reenter(*unused):
                    return ir.ir_after_sync(*args)

                with patch.object(ir, vf, reenter):
                    with self.assertRaisesRegex(
                        RuntimeError, "Sync CPU simulation is already running"
                    ):
                        ir.ir_after_sync(*args)
                self.assertFalse(ir.MUTEX_IDS)
                self.assertFalse(ir.sync_state)
                expected = getattr(load_ir(operator, "dag"), f"{operator}_dag")(
                    *tensors
                )
                assert_output(ir.ir_after_sync(*args), expected, case_id)

    def test_phase_groups_follow_launch_order(self):
        mod = checker("buffer")
        loop = [
            phase("before", "K0", pub=("a",), handoff=("a",)),
            phase("middle", "K1", pub=("b",), con=("a",), handoff=("b",)),
            phase("after", "K0", con=("b",)),
        ]
        self.assertTrue(mod.c07_handoff(loop)[0])
        self.assertFalse(mod.c07b_exec_domain(loop)[0])
        implicit = [
            phase("producer", pub=("a",), barrier=True),
            phase("consumer", con=("a",)),
        ]
        for entry in implicit:
            del entry["exec_domain"], entry["kernel_group"]
        self.assertTrue(mod.c07_handoff(implicit)[0])
        self.assertTrue(mod.c07b_exec_domain(implicit)[0])

    def test_group_norm_dag_is_preserved(self):
        def expression(stage):
            nodes = ast.parse(
                stage_path("group_norm", stage).read_text(encoding="utf-8")
            ).body
            return ast.dump(
                next(
                    node
                    for node in nodes
                    if isinstance(node, ast.FunctionDef)
                    and node.name == "group_norm_dag"
                )
            )

        expected = expression("dag")
        for stage in ("tiling", "p0", "vf", "buffer", "sync"):
            self.assertEqual(expression(stage), expected, stage)

    def test_tag_requires_explicit_predecessor_and_preserves_strings(self):
        require_skill()
        mod = checker("tag")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            before, after = root / "before.py", root / "layer_norm_ir_after_tag.py"
            source = 's = """line # content\n\nlast"""\nx = 1\n'
            before.write_text(source, encoding="utf-8")
            after.write_text(
                "# tag comment\n" + source.replace("x = 1", "x = 1  # new comment"),
                encoding="utf-8",
            )
            self.assertFalse(mod.c_tag_faithful(str(after))[0])
            self.assertTrue(mod.c_tag_faithful(str(after), str(before))[0])
            alias = root / "alias.py"
            alias.hardlink_to(after)
            self.assertFalse(mod.c_tag_faithful(str(after), str(alias))[0])
            self.assertFalse(
                mod.c_tag_wellformed(
                    "# example [API:Add, 基础] [Buffer:UB, STREAMING, x]\n"
                )[0]
            )
            after.write_text(source.replace("# content", "# changed"), encoding="utf-8")
            self.assertFalse(mod.c_tag_faithful(str(after), str(before))[0])
            after.write_text(
                source.replace("content\n\n", "content\n"), encoding="utf-8"
            )
            self.assertFalse(mod.c_tag_faithful(str(after), str(before))[0])
            self.assertFalse(
                mod.c_tag_wellformed(
                    's = "# [API:Add, 基础] [Buffer:UB, STREAMING, x]"'
                )[0]
            )

    def test_tag_workflow_checker_accepts_real_pair_and_rejects_alias(self):
        tool = require_skill() / "resources/check_ir_substance.py"
        tag = stage_path("layer_norm", "tag")
        sync = stage_path("layer_norm", "sync")

        def validate(before, after):
            return subprocess.run(
                [sys.executable, "-X", "utf8", str(tool), str(after), str(before)],
                capture_output=True,
                encoding="utf-8",
                timeout=30,
            )

        actual = validate(sync, tag)
        self.assertEqual(actual.returncode, 0, actual.stdout + actual.stderr)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            before, after = root / "sync.py", root / "tag.py"
            before.write_bytes(sync.read_bytes())
            after.hardlink_to(before)
            result = validate(before, after)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("同步前驱与被测 Tag 文件相同", result.stderr)
            after.unlink()

            before.write_text(f"x = 'a{chr(0x2028)}b'\n", encoding="utf-8")
            after.write_text(f"x = 'a{chr(0x2029)}b'\n", encoding="utf-8")
            self.assertFalse(checker("tag").c_tag_faithful(after, before)[0])
            result = validate(before, after)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("[FAIL] SUBSTANCE", result.stdout)

    def test_layer_norm_kernel_scope(self):
        for stage in ("p0", "vf", "sync", "tag"):
            with self.subTest(stage=stage):
                ir = load_ir("layer_norm", stage)
                ir.VECTOR_CORE_NUM = 3
                x = np.arange(56, dtype=np.float32).reshape(7, 8)
                gamma = np.ones((8,), dtype=np.float32)
                beta = np.zeros((8,), dtype=np.float32)
                td = ir.compute_tiling(*ir.preprocess(x, gamma, beta))
                allocations = []
                allocate = ir.init_buffer

                def record(*args):
                    slots = allocate(*args)
                    allocations.append(slots)
                    return slots

                with patch.object(ir, "init_buffer", record):
                    actual = ir.simulate_kernel(x, gamma, beta, td)
                np.testing.assert_allclose(actual, ir.layer_norm_dag(x, gamma, beta))
                self.assertEqual(len(allocations), td.block_dim)
                for next_index, left in enumerate(allocations, start=1):
                    for right in allocations[next_index:]:
                        self.assertFalse(
                            any(np.shares_memory(a, b) for a in left for b in right)
                        )
                if stage in ("sync", "tag"):
                    lifecycle = [
                        (event, mutex_id)
                        for event, _, mutex_id, *_ in ir.sync_trace
                        if event in ("alloc", "release")
                    ]
                    ids = [mid for event, mid in lifecycle if event == "alloc"]
                    self.assertEqual(len(set(ids)), td.block_dim)
                    self.assertEqual(
                        lifecycle,
                        [
                            (action, mid)
                            for mid in ids
                            for action in ("alloc", "release")
                        ],
                    )
                    self.assertFalse(ir.MUTEX_IDS)
                    self.assertFalse(ir.sync_state)

    def test_group_mapping_and_independent_blocks(self):
        example = (
            require_plugin()
            / "agents/design-ir2dsl-coder/examples/dua_quantize_add_layer_norm"
        )
        ir = load_source("_group_merge", example / "ir_after_merge.py")
        original_tiling = ir.group_compute_tiling
        for rows, width, route in (
            (0, 16, "empty"),
            (2, 16384, "group"),
            (2, 16, "base"),
        ):
            with self.subTest(route=route):
                init_name = f"{route}_init_buffer"
                original = getattr(ir, init_name)
                x = (np.arange(rows * width).reshape(rows, width) % 7 - 3).astype(
                    np.float16
                )
                zeros, ones = (
                    np.zeros((width,), np.float16),
                    np.ones((width,), np.float16),
                )
                args = (x, np.zeros_like(x), ones, zeros, zeros, ones, ones)
                blocks = []

                def remember(*values):
                    slots = original(*values)
                    blocks.append(slots)
                    return slots

                with (
                    patch.object(ir, init_name, side_effect=remember),
                    patch.object(
                        ir, "group_compute_tiling", wraps=original_tiling
                    ) as host,
                ):
                    result = ir.ir_after_merge(args)
                self.assertEqual(result["kernel"], route)
                expected = ir.group_dua_quantize_add_layer_norm_dag(*args, zeros, zeros)
                for actual, reference in zip(result["outputs"], expected, strict=True):
                    self.assertEqual(actual.dtype, reference.dtype)
                    np.testing.assert_array_equal(actual, reference)
                if route == "empty":
                    self.assertEqual(
                        (result["tiling"].used_core_num, result["tiling"].block_dim),
                        (0, 1),
                    )
                    host.assert_not_called()
                if route == "group":
                    self.assertEqual(host.call_args.args[3], np.dtype("float16"))
                if route in ("base", "group"):
                    self.assertEqual(len(blocks), result["tiling"].block_dim)
                    self.assertEqual(
                        len({block[0].ctypes.data for block in blocks}), len(blocks)
                    )

        parser = ast.parse(
            (example / "ir_after_merge_dsl.py").read_text(encoding="utf-8")
        )
        route_info = next(
            node
            for node in parser.body
            if isinstance(node, ast.FunctionDef) and node.name == "route_info"
        )
        call = next(
            node
            for node in ast.walk(route_info)
            if isinstance(node, ast.Call)
            and ast.unparse(node.func) == "group_compute_tiling"
        )
        self.assertEqual(ast.unparse(call.args[3]), "in_dtype")


if __name__ == "__main__":
    unittest.main()
