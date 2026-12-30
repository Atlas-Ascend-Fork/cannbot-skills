#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""ir_after_buffer 阶段公共校验器。

`samples/` 下每个 `xxx_ir_after_buffer.py` 与 `xxx_ir_after_buffer_check.py` 成对：
本校验器只做算子无关检查（语法、可运行性、UB_BUFFERS、PhasePlan、每核 partition、
GM handoff、禁止细粒度同步、exec_domain/kernel_group 冲突 C07b）。算子特定物理/最终切分/数值校验由验证文件承担。
"""

from __future__ import annotations

import ast
import os
import re
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "common"))
from check_process import operator_check_env

HERE = os.path.dirname(os.path.abspath(__file__))
SAMPLES_DIR = os.path.join(HERE, "samples")
ALLOWED_SYNC = {"NONE", "ALL_CORE_BARRIER"}
FORBIDDEN = {
    "mutex": r"\bMutex\b|\bmutex_\w+|\bAllocMutexID\b|\bReleaseMutexID\b",
    "atomic": r"\bSetAtomic\w*\b|\bAtomicAdd\b",
    "cross_core_flag": r"\bCrossCoreSetFlag\b|\bCrossCoreWaitFlag\b",
    "tag": r"\btag\b",
}


def read(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def strip_comments(src):
    out = []
    for line in src.splitlines():
        # Keep code before an unquoted '#'; samples use simple literals/comments.
        idx = line.find("#")
        out.append(line if idx < 0 else line[:idx])
    return "\n".join(out)


def ast_assign(src, name):
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return None
    for node in tree.body:
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id == name
        ):
            try:
                return ast.literal_eval(node.value)
            except Exception:
                return None
    return None


def check_path_for(ir_path):
    exact = ir_path[:-3] + "_check.py"
    if os.path.isfile(exact):
        return exact
    stem = os.path.basename(ir_path)[:-3]
    d = os.path.dirname(os.path.abspath(ir_path))
    check_stem = os.path.join(d, "check_" + stem + ".py")
    if os.path.isfile(check_stem):
        return check_stem
    suffix = "_" + stem + "_check.py"
    cands = (
        [
            os.path.join(d, f)
            for f in os.listdir(d)
            if f.endswith(suffix) and os.path.isfile(os.path.join(d, f))
        ]
        if os.path.isdir(d)
        else []
    )
    return cands[0] if len(cands) == 1 else exact


def is_degenerate(src):
    """IR 是否显式声明 DEGENERATE = True。"""
    try:
        for node in ast.parse(src).body:
            if (
                isinstance(node, ast.Assign)
                and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id == "DEGENERATE"
                and isinstance(node.value, ast.Constant)
                and node.value.value is True
            ):
                return True
    except Exception:
        pass
    return False


def c01_syntax(src, check_path):
    try:
        ast.parse(src)
    except SyntaxError as e:
        return False, "IR 语法错误: %s" % e
    if os.path.isfile(check_path):
        try:
            ast.parse(read(check_path))
        except SyntaxError as e:
            return False, "验证文件语法错误: %s" % e
    return True, "IR/验证文件语法解析通过"


def c02_runnable(check_path):
    if not os.path.isfile(check_path):
        return False, "缺少算子验证文件 %s" % os.path.basename(check_path)
    try:
        r = subprocess.run(
            [sys.executable, check_path],
            env=operator_check_env(),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=120,
        )
    except Exception as e:
        return False, "运行异常: %s" % e
    if r.returncode != 0:
        msg = (r.stderr or r.stdout or "").strip().splitlines()
        return False, "退出码 %d: %s" % (r.returncode, msg[-1] if msg else "")
    return True, "验证文件可直接运行且内部断言通过"


def c03_buffers(buffers):
    if not isinstance(buffers, list):
        return False, "UB_BUFFERS 缺失或不是列表"
    if not buffers:
        return True, "UB_BUFFERS=[]（零 UB）"
    names, all_slots = [], []
    required = (
        "name",
        "role",
        "stages",
        "residency",
        "resident_scope",
        "db",
        "shape",
        "dtype",
        "slots",
        "capacity_bytes",
        "alignment",
    )
    for i, b in enumerate(buffers):
        if not isinstance(b, dict):
            return False, "UB_BUFFERS[%d] 不是 dict" % i
        for key in required:
            if key not in b:
                return False, "UB_BUFFERS[%d] 缺字段 %s" % (i, key)
        if not isinstance(b["name"], str) or not b["name"]:
            return False, "UB_BUFFERS[%d].name 非空字符串缺失" % i
        if not isinstance(b["db"], int) or b["db"] <= 0:
            return False, "UB_BUFFERS[%d].db 必须是正整数" % i
        slots = b["slots"]
        if (
            not isinstance(slots, list)
            or not slots
            or not all(isinstance(s, str) and s for s in slots)
        ):
            return False, "UB_BUFFERS[%d].slots 必须是非空字符串列表" % i
        if len(slots) != b["db"]:
            return False, "UB_BUFFERS[%d].slots 长度 %d != db %d" % (
                i,
                len(slots),
                b["db"],
            )
        if not isinstance(b["capacity_bytes"], str) or not b["capacity_bytes"].strip():
            return False, "UB_BUFFERS[%d].capacity_bytes 必须是非空表达式" % i
        names.append(b["name"])
        all_slots.extend(slots)
    if len(set(names)) != len(names):
        return False, "UB_BUFFERS name 重复"
    if len(set(all_slots)) != len(all_slots):
        return False, "UB_BUFFERS slots 跨组重复"
    return True, "UB_BUFFERS %d 组/%d 槽唯一且字段完整" % (len(names), len(all_slots))


def _domain_repr(v):
    """domain 允许 int 或运行时/TilingData 表达式字符串。"""
    if isinstance(v, bool):
        return None
    if isinstance(v, int):
        return v
    if isinstance(v, str) and v.strip():
        return v.strip()
    return None


def c04_phase_plan(phases, block_dim, degenerate):
    if isinstance(block_dim, bool) or (isinstance(block_dim, int) and block_dim < 0):
        return False, "BLOCK_DIM 字面量须为非负整数"
    if degenerate and isinstance(block_dim, int) and block_dim > 1:
        return False, "DEGENERATE=True 与 BLOCK_DIM>1 矛盾"
    if phases is not None and not isinstance(phases, list):
        return False, "PHASE_PLAN 必须为列表"
    if degenerate and block_dim is None and not phases:
        return True, "DEGENERATE=True，无 PhasePlan"
    if block_dim is None:
        return False, "BLOCK_DIM 缺失"
    if not phases:
        if isinstance(block_dim, int) and int(block_dim) <= 1:
            return True, "block_dim<=1，无 PhasePlan（退化）"
        return False, "block_dim>1 但 PHASE_PLAN 缺失/为空"
    domains = []
    barrier_count = 0
    for i, p in enumerate(phases):
        if not isinstance(p, dict):
            return False, "PHASE_PLAN[%d] 不是 dict" % i
        for key in (
            "name",
            "role",
            "domain",
            "partition",
            "publish",
            "consume",
            "sync_after",
        ):
            if key not in p:
                return False, "PHASE_PLAN[%d] 缺字段 %s" % (i, key)
        d = _domain_repr(p["domain"])
        if d is None:
            return False, "PHASE_PLAN[%d].domain 非 int/非空表达式" % i
        if isinstance(d, int) and d <= 0:
            return False, "PHASE_PLAN[%d].domain <= 0" % i
        if p["sync_after"] not in ALLOWED_SYNC:
            return False, "PHASE_PLAN[%d].sync_after 非法: %r" % (i, p["sync_after"])
        if p["sync_after"] == "ALL_CORE_BARRIER":
            barrier_count += 1
        domains.append(d)
    if all(isinstance(d, int) for d in domains):
        if not isinstance(block_dim, int) or int(block_dim) != max(domains):
            return False, "BLOCK_DIM=%s != max(domain)=%s" % (block_dim, max(domains))
    else:
        if not (isinstance(block_dim, str) and block_dim.strip()):
            return False, "符号 domain 需要 BLOCK_DIM 为非空表达式"
    return True, "PhasePlan %d 阶段，BLOCK_DIM=%s，barrier=%d" % (
        len(phases),
        block_dim,
        barrier_count,
    )


def c05_forbidden(src):
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return False, "语法错误，无法检查禁止项"
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            names.add(node.id)
        elif isinstance(node, ast.Attribute):
            names.add(node.attr)
        elif isinstance(node, ast.Call):
            f = node.func
            if isinstance(f, ast.Name):
                names.add(f.id)
            elif isinstance(f, ast.Attribute):
                names.add(f.attr)
    hits = []
    for label, pat in FORBIDDEN.items():
        if any(re.search(pat, n) for n in names):
            hits.append(label)
    if hits:
        return False, "发现细粒度同步/tag 标记: %s" % ",".join(hits)
    return True, "无 mutex/atomic/CrossCore/tag 标记"


def c06_partition(src, block_dim, degenerate=False):
    if degenerate:
        valid, detail = c04_phase_plan(ast_assign(src, "PHASE_PLAN"), block_dim, True)
        if not valid:
            return False, detail
        if block_dim is None:
            return True, "DEGENERATE=True，无 PhasePlan，单核分区不适用"
    if block_dim is None:
        return False, "BLOCK_DIM 缺失"
    if isinstance(block_dim, int) and int(block_dim) <= 1:
        return True, "block_dim<=1，单核分区不适用"
    try:
        module = ast.parse(src)
    except SyntaxError as error:
        return False, f"无法解析分区代码：{error.msg}"
    functions = {fn.name: fn for fn in module.body if isinstance(fn, ast.FunctionDef)}
    entries = [fn for name, fn in functions.items() if name.endswith("ir_after_buffer")]
    visited = set()

    def uses(expr, names):
        return any(
            isinstance(item, ast.Name)
            and isinstance(item.ctx, ast.Load)
            and item.id in names
            for item in ast.walk(expr)
        )

    def is_block_count(node):
        if isinstance(node, ast.Constant):
            return node.value == block_dim
        name = node.id if isinstance(node, ast.Name) else getattr(node, "attr", "")
        return name.lower() == "block_dim"

    def follow(fn, arguments):
        key = (fn.name, frozenset(arguments))
        if key in visited:
            return False
        visited.add(key)
        names = set(arguments)
        for loop in ast.walk(fn):
            if not isinstance(loop, ast.For):
                continue
            it = loop.iter
            if (
                isinstance(it, ast.Call)
                and isinstance(it.func, ast.Name)
                and it.func.id == "range"
                and len(it.args) == 3
                and is_block_count(it.args[2])
                and isinstance(it.args[0], ast.Name)
                and it.args[0].id
                in {p.arg for p in (*fn.args.posonlyargs, *fn.args.args)}
            ):
                names.add(it.args[0].id)
        return scan(fn.body, names)

    def scan(body, names):
        for stmt in body:
            if isinstance(stmt, ast.For):
                inner = names.copy()
                it = stmt.iter
                if (
                    isinstance(it, ast.Call)
                    and isinstance(it.func, ast.Name)
                    and it.func.id == "range"
                ):
                    core_loop = len(it.args) == 1 and is_block_count(it.args[0])
                    if core_loop or uses(it, names):
                        inner.update(
                            n.id
                            for n in ast.walk(stmt.target)
                            if isinstance(n, ast.Name)
                        )
                if scan(stmt.body, inner):
                    return True
                continue
            if isinstance(stmt, ast.If):
                # A producer owned solely by block zero is not evidence of multi-block work.
                test = stmt.test
                if isinstance(test, ast.Constant):
                    reachable = stmt.body if test.value else stmt.orelse
                    if scan(reachable, names.copy()):
                        return True
                    continue
                zero_test = (
                    isinstance(test, ast.Compare)
                    and len(test.ops) == 1
                    and isinstance(test.left, ast.Name)
                    and test.left.id in names
                    and isinstance(test.comparators[0], ast.Constant)
                    and test.comparators[0].value == 0
                )
                true_only_zero = zero_test and isinstance(test.ops[0], ast.Eq)
                false_only_zero = zero_test and isinstance(test.ops[0], ast.NotEq)
                true_names, false_names = names.copy(), names.copy()
                if not true_only_zero and scan(stmt.body, true_names):
                    return True
                if not false_only_zero and scan(stmt.orelse, false_names):
                    return True
                names.clear()
                names.update(true_names | false_names)
                if false_only_zero and isinstance(
                    stmt.body[-1], (ast.Continue, ast.Return, ast.Break)
                ):
                    return False
                continue
            for node in ast.walk(stmt):
                if isinstance(node, ast.Subscript) and uses(node.slice, names):
                    return True
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Name)
                    and node.func.id in functions
                ):
                    callee = functions[node.func.id]
                    params = (*callee.args.posonlyargs, *callee.args.args)
                    derived = set()
                    for param, value in zip(params, node.args):
                        if uses(value, names):
                            derived.add(param.arg)
                    for keyword in node.keywords:
                        if keyword.arg and uses(keyword.value, names):
                            derived.add(keyword.arg)
                    if follow(callee, derived):
                        return True
            if isinstance(stmt, ast.Assign):
                reads_id = (
                    isinstance(stmt.value, ast.Call)
                    and getattr(stmt.value.func, "id", None) == "get_block_idx"
                )
                derived = reads_id or uses(stmt.value, names)
                for target in stmt.targets:
                    if isinstance(target, ast.Name):
                        if derived:
                            names.add(target.id)
                        else:
                            names.discard(target.id)
        return False

    for fn in entries or functions.values():
        args = fn.args
        params = (*args.posonlyargs, *args.args, *args.kwonlyargs)
        parameters = {param.arg for param in params}
        if follow(fn, parameters & {"block_idx", "bi"}):
            return True, "核号参与实际索引或分区迭代；完整覆盖与互斥由算子用例核对"
    return False, "未找到从执行入口的核号到工作索引的分区依据"


def c07_handoff(phases, block_dim=None):
    """Check declared dependencies. The operator check verifies actual GM accesses."""
    if phases is None or phases == []:
        return True, "无 PhasePlan 交接"
    if not isinstance(phases, list) or not all(isinstance(p, dict) for p in phases):
        return False, "PhasePlan 必须是字典列表"
    producers = {}
    used = set()
    used_handoffs = set()
    for pos, consumer in enumerate(phases):
        for field in ("publish", "consume", "handoff"):
            values = consumer.get(field, [])
            if not isinstance(values, list) or not all(
                isinstance(v, str) and v for v in values
            ):
                return False, f"{consumer.get('name')}.{field} 必须为 GM 值名列表"
            if len(set(values)) != len(values):
                return False, f"{consumer.get('name')}.{field} 存在重复值"
        group = consumer.get("kernel_group", "K0")
        for value in consumer.get("consume", []):
            if value not in producers:
                return False, f"{consumer.get('name')} 消费 {value} 前无发布"
            source_pos, source = producers[value]
            if source.get("kernel_group", "K0") == group:
                ordered = any(
                    p.get("kernel_group", "K0") == group
                    and p.get("sync_after") == "ALL_CORE_BARRIER"
                    for p in phases[source_pos:pos]
                )
                single_block = type(block_dim) is int and block_dim == 1
                if not ordered and not single_block:
                    return False, f"{value} 同组发布与消费之间缺少 ALL_CORE_BARRIER"
            else:
                source_declares = value in source.get("handoff", [])
                target_declares = value in consumer.get("handoff", [])
                if (
                    not (source_declares or target_declares)
                    or (
                        source.get("exec_domain") == "ISOLATED_KERNEL"
                        and not source_declares
                    )
                    or (
                        consumer.get("exec_domain") == "ISOLATED_KERNEL"
                        and not target_declares
                    )
                ):
                    return (
                        False,
                        f"EXEC_DOMAIN_HANDOFF_MISSING: {value} 缺少跨组 handoff",
                    )
                if source_declares:
                    used_handoffs.add((source_pos, value))
                if target_declares:
                    used_handoffs.add((pos, value))
            used.add((source_pos, value))
        for value in consumer.get("publish", []):
            producers[value] = (pos, consumer)
    missing = [
        (p.get("name"), value)
        for i, p in enumerate(phases)
        for value in p.get("publish", [])
        if (i, value) not in used
    ]
    if missing:
        return False, f"发布值缺少后续消费：{missing}"
    for i, entry in enumerate(phases):
        for value in entry.get("handoff", []):
            if (i, value) not in used_handoffs:
                return False, f"{entry.get('name')}.handoff 中 {value} 无对应跨组依赖"
    return True, "每个发布值均有后续消费及对应阶段边界"


def c07b_exec_domain(phases):
    """Check the execution groups declared by the physical IR."""
    if phases is None or phases == []:
        return True, "无 PhasePlan 执行分组"
    if not isinstance(phases, list) or not all(isinstance(p, dict) for p in phases):
        return False, "PhasePlan 必须是字典列表"
    groups = {}
    previous_group = None
    for i, p in enumerate(phases):
        domain = p.get("exec_domain", "PHASE")
        group = p.get("kernel_group", "K0")
        if domain not in ("PHASE", "ISOLATED_KERNEL"):
            return False, f"PHASE_PLAN[{i}].exec_domain 非法：{domain!r}"
        if not isinstance(group, str) or not group.strip():
            return False, f"PHASE_PLAN[{i}].kernel_group 必须为非空字符串"
        if group != previous_group and group in groups:
            return False, f"EXEC_DOMAIN_CONFLICT: {group} 的阶段必须在同一次启动内连续"
        groups.setdefault(group, []).append(p)
        previous_group = group
    for group, entries in groups.items():
        if any(p.get("exec_domain", "PHASE") == "ISOLATED_KERNEL" for p in entries):
            if len(entries) != 1 or entries[0].get("sync_after") == "ALL_CORE_BARRIER":
                return (
                    False,
                    f"EXEC_DOMAIN_CONFLICT: {group} 中独立启动必须单独成组且无全核屏障",
                )
    return True, f"执行域与分组通过：{sorted(groups)}"


def check_one(ir_path):
    src = read(ir_path)
    name = os.path.basename(ir_path)
    check_path = check_path_for(ir_path)
    degenerate = is_degenerate(src)
    results = []
    ok, msg = c01_syntax(src, check_path)
    results.append(("C01", ok, msg))
    ok, msg = c02_runnable(check_path)
    results.append(("C02", ok, msg))
    buffers = ast_assign(src, "UB_BUFFERS")
    ok, msg = c03_buffers(buffers)
    results.append(("C03", ok, msg))
    phases = ast_assign(src, "PHASE_PLAN")
    block_dim = ast_assign(src, "BLOCK_DIM")
    ok, msg = c04_phase_plan(phases, block_dim, degenerate)
    results.append(("C04", ok, msg))
    ok, msg = c05_forbidden(src)
    results.append(("C05", ok, msg))
    ok, msg = c06_partition(src, block_dim, degenerate)
    results.append(("C06", ok, msg))
    ok, msg = c07_handoff(phases, block_dim)
    results.append(("C07", ok, msg))
    ok, msg = c07b_exec_domain(phases)
    results.append(("C07b", ok, msg))
    all_ok = all(ok for _, ok, _ in results)
    print("== %s: %s" % (name, "PASS" if all_ok else "FAIL"))
    for cid, ok, msg in results:
        print("  [%s] %s %s" % (cid, "PASS" if ok else "FAIL", msg))
    return all_ok


def main(argv):
    if len(argv) > 1:
        paths = []
        for a in argv[1:]:
            if os.path.isfile(a):
                paths.append(a)
            else:
                paths.extend(
                    sorted(
                        os.path.join(SAMPLES_DIR, f)
                        for f in os.listdir(SAMPLES_DIR)
                        if f.startswith(a)
                        and f.endswith("_ir_after_buffer.py")
                        and not f.endswith("_check.py")
                    )
                )
    else:
        paths = sorted(
            os.path.join(SAMPLES_DIR, f)
            for f in os.listdir(SAMPLES_DIR)
            if f.endswith("_ir_after_buffer.py") and not f.endswith("_check.py")
        )
    if not paths:
        print("未找到 ir_after_buffer 样例")
        return 1
    all_ok = True
    for p in paths:
        all_ok = check_one(p) and all_ok
    print("ALL %s" % ("PASS" if all_ok else "FAIL"))
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
