# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Physical IR and Sync checks for the representative Vector samples."""

import ast
import importlib.util
import inspect
import json
import sys
from itertools import chain, combinations
from pathlib import Path

import numpy as np

IR_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from fusion_plugin import plugin_root, skill_root


def stage_path(operator, stage):
    return (
        IR_ROOT
        / "ir-stages"
        / f"ir_after_{stage}"
        / "samples"
        / f"{operator}_ir_after_{stage}.py"
    )


def load_ir(operator, stage):
    path = stage_path(operator, stage)
    spec = importlib.util.spec_from_file_location(f"_fixture_{path.stem}", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def samples(operator):
    rng = np.random.default_rng(0)
    if operator == "broadcast_add":
        a = np.arange(80, dtype=np.float32).reshape(10, 8)
        b = (2 * np.arange(8, dtype=np.float32) + 1)[None, :]
        c = (3 * np.arange(10, dtype=np.float32) - 5)[:, None]
        yield "broadcast_three_core", 3, (a, b, c)
        yield (
            "broadcast_rank_three",
            3,
            (
                rng.normal(size=(4, 1, 7)).astype("float32"),
                rng.normal(size=(1, 3, 7)).astype("float32"),
                rng.normal(size=(7,)).astype("float32"),
            ),
        )
        yield (
            "broadcast_fp16_rounding",
            3,
            (
                np.full((3, 1), 2048, np.float16),
                np.array([1], np.float16),
                np.array([-2048], np.float16),
            ),
        )
        yield (
            "broadcast_mixed_dtype",
            3,
            (
                np.full((3, 1), 2048, np.float16),
                np.array([1], np.float16),
                np.array([-2048], np.float32),
            ),
        )
        yield "broadcast_empty", 3, (np.empty((0, 8), np.float32), b, b)
    elif operator == "reduce_mean":
        yield "reduce_short_a_long_r", 56, (np.ones((2, 56), np.float32),)
        yield (
            "reduce_default_capacity",
            56,
            (rng.normal(size=(1024, 1000)).astype("float32"),),
        )
        yield "reduce_r_tail", 3, (rng.normal(size=(4, 32773)).astype("float32"),)
        x = np.full((1, 62_000), -208, np.float16)
        x[:, :61_408] = 2
        yield "reduce_fp16_r_cancellation", 3, (x,)
        yield "reduce_empty_a", 3, (np.empty((0, 7), np.float32),)
        yield "reduce_unit_r", 3, (rng.normal(size=(2, 3, 1)).astype("float32"),)
    elif operator == "group_norm":
        x = rng.normal(size=(10, 3, 7)).astype("float32")
        gamma = rng.normal(size=x.shape[1:]).astype("float32")
        beta = rng.normal(size=x.shape[1:]).astype("float32")
        yield "group_norm_three_core", 3, (x, gamma, beta)
    else:
        raise ValueError(f"Unsupported sample: {operator}")


def bind(operator, ir, cores, tensors):
    ir.VECTOR_CORE_NUM = cores
    meta = ir.preprocess(*tensors)
    td = ir.compute_tiling(*meta)
    if operator == "broadcast_add":
        return (*tensors, td, meta[1])
    if operator == "reduce_mean":
        return (*tensors, td, *meta[1], meta[3])
    return (*tensors, td)


def assert_output(actual, expected, case_id):
    assert actual.shape == expected.shape, case_id
    assert actual.dtype == expected.dtype, case_id
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6, err_msg=case_id)


def reference(operator, dag, tensors):
    if operator == "reduce_mean" and tensors[0].dtype == np.float16:
        return dag(tensors[0].astype(np.float32)).astype(np.float16)
    return dag(*tensors)


def _slot_order(ir):
    return tuple(name for item in ir.UB_BUFFERS for name in item["slots"])


def _observe_slot(array, name, writes):
    """记录对当前槽及其共享存储视图的写入，排除副本。"""

    class ObservedSlot(np.ndarray):
        def __setitem__(self, index, value):
            super().__setitem__(index, value)
            if np.shares_memory(self, array):
                writes.append(name)

    return array.view(ObservedSlot)


def _observe_allocation(ir, args):
    allocations = []
    ranges = []
    writes_by_block = []
    buffered_slots = set()
    for item in ir.UB_BUFFERS:
        if item["db"] > 1:
            buffered_slots.update(item["slots"])
    current = None
    original_block = ir.process_block
    original_alloc = ir._ub_alloc
    block_signature = inspect.signature(original_block)

    def track(name, shape, dtype):
        assert current is not None, f"{name} allocated outside a block"
        array = original_alloc(name, shape, dtype)
        current.append((name, array))
        if name in buffered_slots:
            return _observe_slot(array, name, writes_by_block[-1])
        return array

    def run_block(*block_args):
        nonlocal current
        bound = block_signature.bind(*block_args).arguments
        ranges.append((bound["work_begin"], bound["length"]))
        current = []
        allocations.append(current)
        writes_by_block.append([])
        try:
            original_block(*block_args)
        finally:
            current = None

    ir._ub_alloc = track
    ir.process_block = run_block
    try:
        return ir.ir_after_buffer(*args), allocations, ranges, writes_by_block
    finally:
        ir.process_block = original_block
        ir._ub_alloc = original_alloc


def _slot_expression(expression, symbols):
    """只解析样例槽表中的整数、已绑定字段、元组、加法、乘法和大于比较。"""

    def read(node):
        if isinstance(node, ast.Constant) and type(node.value) is int:
            return node.value
        if isinstance(node, (ast.Name, ast.Attribute)):
            key = ast.unparse(node)
            if key in symbols:
                return symbols[key]
        if isinstance(node, ast.Tuple):
            return tuple(read(item) for item in node.elts)
        if isinstance(node, ast.BinOp):
            if isinstance(node.op, ast.Add):
                return read(node.left) + read(node.right)
            if isinstance(node.op, ast.Mult):
                return read(node.left) * read(node.right)
        if (
            isinstance(node, ast.Compare)
            and len(node.ops) == 1
            and isinstance(node.ops[0], ast.Gt)
        ):
            return read(node.left) > read(node.comparators[0])
        raise ValueError(f"不支持的槽表表达式：{expression}")

    return read(ast.parse(expression, mode="eval").body)


def _check_allocations(ir, args, result_dtype, blocks, case_id):
    expected_slots = sorted(_slot_order(ir))
    arrays = [array for _, array in chain.from_iterable(blocks)]
    assert len({array.ctypes.data for array in arrays}) == len(arrays), case_id
    for (first_core, first), (second_core, second) in combinations(
        enumerate(blocks), 2
    ):
        for first_slot, first_array in first:
            for second_slot, second_array in second:
                assert not np.shares_memory(first_array, second_array), (
                    f"{case_id}: 跨核 UB 重叠，核 {first_core} 的 {first_slot} 与"
                    f"核 {second_core} 的 {second_slot}"
                )
    bindings = inspect.signature(ir.ir_after_buffer).bind(*args).arguments
    td = bindings["td"]
    sizes = {}
    for key, value in vars(td).items():
        if not key.startswith("_"):
            sizes[f"td.{key}"] = value
    if hasattr(td, "h"):
        sizes["h"] = td.h
    dtypes = {
        f"{key}.dtype": x.dtype
        for key, x in bindings.items()
        if isinstance(x, np.ndarray)
    }
    dtypes["gm_y.dtype"] = np.dtype(result_dtype)
    if "dtype" in bindings:
        dtypes["dtype"] = np.dtype(bindings["dtype"])
        dtypes["acc_dtype"] = np.result_type(dtypes["dtype"], np.float32)
    sizes.update({f"{key}.itemsize": dtype.itemsize for key, dtype in dtypes.items()})
    declarations = {}
    for item in ir.UB_BUFFERS:
        alignment = int(item["alignment"])
        assert alignment == 32, (case_id, item["name"], "alignment", alignment)
        shape = _slot_expression(item["shape"], sizes)
        capacity = _slot_expression(item["capacity_bytes"], sizes)
        expression = item["dtype"]
        dtype = dtypes[expression] if expression in dtypes else np.dtype(expression)
        declared = (shape, dtype, capacity)
        for slot in item["slots"]:
            declarations[slot] = declared
    maximum = 0
    for core, block in enumerate(blocks):
        assert sorted(name for name, _ in block) == expected_slots, case_id
        for (first_slot, first_array), (second_slot, second_array) in combinations(
            block, 2
        ):
            assert not np.shares_memory(first_array, second_array), (
                f"{case_id}: 同核 UB 重叠，核 {core} 的 {first_slot} 与 {second_slot}"
            )
        count = getattr(ir, "CACHE_BUF_SIZE", 0)
        for name, array in block:
            observed = (array.shape, array.dtype, array.nbytes)
            assert observed == declarations[name], (
                case_id,
                name,
                observed,
                declarations[name],
            )
            count += (array.nbytes + 31) // 32 * 32
        assert count <= ir.UB_SIZE, (case_id, count, ir.UB_SIZE)
        maximum = max(maximum, count)
    return maximum


def _check_double_buffer(ir, args, ranges, writes_by_block, case_id):
    bindings = inspect.signature(ir.ir_after_buffer).bind(*args).arguments
    td = bindings["td"]
    groups = [tuple(item["slots"]) for item in ir.UB_BUFFERS if item["db"] > 1]
    for block_idx, ((_, rows), writes) in enumerate(
        zip(ranges, writes_by_block, strict=True)
    ):
        if "r_len" in bindings:
            # ReduceMean 在每个 A 分片内重新开始 R 轴槽轮换。
            repeats = (rows + td.ub_inner_a - 1) // td.ub_inner_a
            count = (bindings["r_len"] + td.ub_inner_r - 1) // td.ub_inner_r
        else:
            repeats, count = 1, rows
        for slots in groups:
            expected = [slots[index % len(slots)] for index in range(count)] * repeats
            actual = [slot for slot in writes if slot in slots]
            assert actual == expected, (
                f"{case_id}: 核 {block_idx} 双缓冲轮换不符，"
                f"槽组 {slots}，实际 {actual}，预期 {expected}"
            )


def check_buffer(operator):
    ir = load_ir(operator, "buffer")
    vf = load_ir(operator, "vf")
    dag = getattr(load_ir(operator, "dag"), f"{operator}_dag")
    for case_id, cores, tensors in samples(operator):
        args = bind(operator, ir, cores, tensors)
        result, blocks, ranges, writes = _observe_allocation(ir, args)
        assert_output(
            result, vf.simulate_kernel(*bind(operator, vf, cores, tensors)), case_id
        )
        assert_output(result, reference(operator, dag, tensors), case_id)
        allocated = _check_allocations(ir, args, result.dtype, blocks, case_id)
        _check_double_buffer(ir, args, ranges, writes, case_id)
        if result.size:
            n = (
                int(np.prod(tensors[0].shape[:-1]))
                if operator == "reduce_mean"
                else result.shape[0]
            )
            offset = 0
            for start, length in sorted(ranges):
                assert start == offset and length > 0, (case_id, ranges)
                offset += length
            assert offset == n, (case_id, ranges, n)
        if result.size and case_id.endswith("three_core"):
            assert len(blocks) == cores, case_id
        print(f"{case_id}: 完整输出、核内 {len(blocks)} 组分配、每核峰值 {allocated} B")
    case_id, cores, tensors = next(samples(operator))
    args = bind(operator, ir, cores, tensors)
    result, blocks, _, _ = _observe_allocation(ir, args)
    original_capacity = ir.UB_SIZE
    try:
        ir.UB_SIZE = 1
        try:
            _check_allocations(ir, args, result.dtype, blocks, case_id)
        except AssertionError:
            print("超预算实际分配：容量判据拒绝")
        else:
            raise AssertionError("超容量分配未被拒绝")
    finally:
        ir.UB_SIZE = original_capacity


def _operations(source, operation_spec):
    process = next(
        node
        for node in ast.parse(source).body
        if isinstance(node, ast.FunctionDef) and node.name == "process_block"
    )
    operations = []
    for node in ast.walk(process):
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
            callee = ast.unparse(node.value.func)
            if callee.startswith("vf_"):
                operations.append(
                    operation_spec(callee, "V", "process_block", node.lineno)
                )
            continue
        if isinstance(node, ast.Assign):
            target = node.targets[0]
        elif isinstance(node, ast.AugAssign):
            target = node.target
        else:
            continue
        if not isinstance(target, ast.Subscript):
            continue
        name = ast.unparse(target)
        if name.startswith("gm_y["):
            pipe = "MTE3"
        elif name.startswith("ub_"):
            reads_gm = any(
                isinstance(expr, ast.Name) and expr.id.startswith("gm_")
                for expr in ast.walk(node.value)
            )
            pipe = "MTE2" if reads_gm else "V"
        else:
            continue
        callee = (
            ast.unparse(node.value.func)
            if isinstance(node.value, ast.Call)
            else "<expression>"
        )
        operations.append(operation_spec(callee, pipe, "process_block", node.lineno))
    return tuple(operations)


def check_sync(operator, golden_tensors):
    scripts = plugin_root() / "agents/design-sync-planner/scripts"
    resources = skill_root() / "resources"
    sys.path[:0] = [str(scripts), str(resources)]
    try:
        from native_sync_trace import (
            AllocationSpec,
            OperationSpec,
            SyncTraceConfig,
            run_sync_trace,
        )
        from sync_frozen import check_frozen
        from gate_lib import GateSet, Parts, Source, Verdict
    finally:
        del sys.path[:2]

    ir = load_ir(operator, "buffer")
    before = stage_path(operator, "buffer").read_text(encoding="utf-8")
    after = stage_path(operator, "sync").read_text(encoding="utf-8")
    slot_order = _slot_order(ir)
    frozen = check_frozen(
        before,
        after,
        original_entry="ir_after_buffer",
        slot_order=slot_order,
        process="process_block",
        guard_entry=True,
    )
    assert frozen.ok, frozen.evidence()
    changed = after.replace("gm_y[", "gm_y_changed[", 1)
    assert changed != after
    mutated_frozen = check_frozen(
        before,
        changed,
        original_entry="ir_after_buffer",
        slot_order=slot_order,
        process="process_block",
        guard_entry=True,
    )
    assert not mutated_frozen.ok, mutated_frozen.evidence()
    print("改写冻结写回：FROZEN 拒绝")
    unguarded = after.replace("@sync_scope\n", "", 1)
    assert not check_frozen(
        before,
        unguarded,
        original_entry="ir_after_buffer",
        slot_order=slot_order,
        process="process_block",
        guard_entry=True,
    ).ok
    config = SyncTraceConfig(
        slot_order,
        (AllocationSpec("_ub_alloc"),),
        _operations(after, OperationSpec),
        process="process_block",
        setup_calls=("init_buffer",),
    )
    golden_args = bind(operator, ir, ir.VECTOR_CORE_NUM, golden_tensors)
    dag = getattr(load_ir(operator, "dag"), f"{operator}_dag")
    expected = dag(*golden_tensors)
    label, good, bad = {
        "broadcast_add": (
            "丢掉第三个输入 c",
            "ub_y[:m] = ab + ub_c[:m]",
            "ub_y[:m] = ab + ub_c[:m] * 0",
        ),
        "group_norm": (
            "centered 误加 mean",
            "ub_centered[:] = ub_x_tile - ub_mean",
            "ub_centered[:] = ub_x_tile + ub_mean",
        ),
        "reduce_mean": (
            "少除以 r_len",
            "ub_sum.view(dtype)[:m] = rounded / r",
            "ub_sum.view(dtype)[:m] = rounded",
        ),
    }[operator]
    assert after.count(good) == 1, (operator, good)
    parts = Parts(sync_source=Source.from_path(stage_path(operator, "sync")))
    gates = GateSet(f"{operator} sync", parts, artifact_parts=("sync_source",))

    @gates.gate(
        "GOLDEN",
        "Sync 完整输出与 DAG 一致",
        inputs=("sync_source",),
        kind="invariant",
        covers=("GOLDEN",),
        must_catch=[
            (
                label,
                lambda p: p.mutate(
                    "sync_source", lambda s: s.with_text(s.text.replace(good, bad, 1))
                ),
            )
        ],
    )
    def golden(p):
        result = run_sync_trace(p.sync_source.text, config, args=golden_args)
        assert result.ok, result.issues
        actual = result.value
        matches = (
            actual.shape == expected.shape
            and actual.dtype == expected.dtype
            and np.allclose(actual, expected, rtol=1e-5, atol=1e-6)
        )
        return Verdict(bool(matches), evidence={"case_id": "make_inputs"})

    gates.require_coverage(("GOLDEN",))

    for case_id, cores, tensors in samples(operator):
        args = bind(operator, ir, cores, tensors)
        report = run_sync_trace(after, config, args=args)
        assert report.ok, (case_id, report.issues)
        assert_output(report.value, ir.ir_after_buffer(*args), case_id)
        if report.value.size and case_id.endswith("three_core"):
            assert len(report.processes) == cores, case_id
        print(f"{case_id}: FROZEN、{len(report.processes)} 个 Process 与完整输出通过")

    # 删除第一次 CopyIn 的整组锁，保留行号和分配/释放，以隔离锁覆盖判据。
    lines = after.splitlines(keepends=True)
    lock = next(
        i for i, line in enumerate(lines) if 'mutex_lock("MTE2", MUTEX_IDS[' in line
    )
    unlock = next(
        i
        for i in range(lock + 1, len(lines))
        if 'mutex_unlock("MTE2", MUTEX_IDS[' in lines[i]
    )
    lines[lock] = "\n"
    lines[unlock] = lines[lock]
    _, cores, tensors = next(samples(operator))
    mutated = run_sync_trace(
        "".join(lines), config, args=bind(operator, ir, cores, tensors)
    )
    assert not mutated.ok_for("OP_ACCESS_LOCKS"), mutated.issues
    print("删除 CopyIn 整组锁：OP_ACCESS_LOCKS 拒绝")

    # 错绑第一个 CopyIn 的槽，其他操作和数值任务保持不变。
    lines = after.splitlines(keepends=True)
    actual_lock = lines[lock]
    if "_slots[slot]" in actual_lock:
        old, replacement = "[slot]", "[1 - slot]"
    else:
        old = ast.literal_eval(
            ast.parse(actual_lock.lstrip()).body[0].value.args[1].slice
        )
        replacement = next(name for name in slot_order if name != old)
    lines[lock] = lines[lock].replace(old, replacement, 1)
    lines[unlock] = lines[unlock].replace(old, replacement, 1)
    wrong = run_sync_trace(
        "".join(lines), config, args=bind(operator, ir, cores, tensors)
    )
    assert not wrong.ok_for("OP_ACCESS_LOCKS"), wrong.issues
    print("CopyIn 错绑槽：OP_ACCESS_LOCKS 拒绝")

    # 在第一次 CopyIn 前归还一个仍应存活的槽，保留后续的正常归还。
    lines = after.splitlines(keepends=True)
    start = next(
        i
        for i in range(lock - 1, -1, -1)
        if lines[i].strip().startswith("alloc_mutex_id(")
    )
    lines[start] += f"    release_mutex_id(MUTEX_IDS[{slot_order[0]!r}])\n"
    early_source = "".join(lines)
    early_config = SyncTraceConfig(
        slot_order,
        (AllocationSpec("_ub_alloc"),),
        _operations(early_source, OperationSpec),
        process="process_block",
        setup_calls=("init_buffer",),
    )
    early = run_sync_trace(
        early_source, early_config, args=bind(operator, ir, cores, tensors)
    )
    assert not early.ok_for("MUTEX_LIFETIME"), early.issues
    print("归还仍需使用的槽：MUTEX_LIFETIME 拒绝")
    assert gates.run(exit_on_finish=False), "Sync 数值反例未被 GOLDEN 捕获"
    vf = stage_path(operator, "vf")
    count_file = vf.with_name(f"{vf.stem}_count_result.json")
    print("P1 =", json.loads(count_file.read_text(encoding="utf-8"))["P"])
