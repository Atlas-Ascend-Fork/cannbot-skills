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

"""ir_after_sync 阶段公共校验器。

拆分后 IR 文件（xxx_ir_after_sync.py）含 DAG + preprocess + compute_tiling + init_buffer + VF 链 + 同步 + process，
算子验证文件（xxx_ir_after_sync_check.py）含 make_inputs + check。本校验器只做算子无关检查：
语法 / 可运行性（运行验证文件）/ 同步辅助函数命名规范 / mutex Lock/Unlock 成对。
"""

import ast
from collections import Counter
import io
import re
import tokenize
import os
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "common"))
from check_process import operator_check_env

HERE = os.path.dirname(os.path.abspath(__file__))
SAMPLES_DIR = os.path.join(HERE, "samples")


# ---------------------------------------------------------------------------
# 通用工具
# ---------------------------------------------------------------------------


def read_sample(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def section(src, start_marker, end_marker=None):
    out, in_sec = [], False
    for ln in src.split("\n"):
        if start_marker in ln:
            in_sec = True
            continue
        if in_sec and end_marker and end_marker in ln:
            break
        if in_sec:
            out.append(ln)
    return "\n".join(out)


def check_path_for(ir_path):
    """由 IR 文件路径推导算子验证文件路径。

    约定：`<IR 文件名去 .py> + "_check.py"`；若 IR 使用短名（如 ir_after_sync.py）
    而算子验证文件带算子前缀（如 <op>_ir_after_sync_check.py），回退为同目录唯一
    匹配 `*_<stem>_check.py`；多匹配视为缺项（不猜）。
    """
    exact = ir_path[:-3] + "_check.py"
    if os.path.isfile(exact):
        return exact
    stem = os.path.basename(ir_path)[:-3]
    d = os.path.dirname(os.path.abspath(ir_path))
    suffix = "_" + stem + "_check.py"
    cands = (
        sorted(
            os.path.join(d, f)
            for f in os.listdir(d)
            if f.endswith(suffix) and os.path.isfile(os.path.join(d, f))
        )
        if os.path.isdir(d)
        else []
    )
    return cands[0] if len(cands) == 1 else exact


def is_degenerate(src):
    """优先核⑦冻结槽表；无槽表时兼容旧 IR 的退化声明。"""
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return False
    writes = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Name)
        and node.id == "UB_BUFFERS"
        and isinstance(node.ctx, ast.Store)
    ]
    if writes:
        return len(writes) == 1 and any(
            isinstance(node, ast.Assign)
            and node.targets == writes
            and isinstance(node.value, ast.List)
            and not node.value.elts
            for node in tree.body
        )
    return any(
        isinstance(node, ast.Assign)
        and len(node.targets) == 1
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id == "DEGENERATE"
        and isinstance(node.value, ast.Constant)
        and node.value.value is True
        for node in tree.body
    )


def buffer_source(path):
    """优先读取同目录前驱，仅内置样例允许查相邻阶段的同名样例。"""
    path = Path(path)
    suffix = "ir_after_sync.py"
    if not path.name.endswith(suffix):
        return ""
    name = path.name.removesuffix(suffix) + "ir_after_buffer.py"
    before = path.with_name(name)
    if not before.is_file() and path.parent.resolve() == Path(SAMPLES_DIR).resolve():
        before = Path(HERE).parent / "ir_after_buffer" / "samples" / name
    return read_sample(before) if before.is_file() else ""


# ---------------------------------------------------------------------------
# 校验点
# ---------------------------------------------------------------------------


def c_syntax(src):
    try:
        ast.parse(src)
        return True, "语法解析通过"
    except SyntaxError as e:
        return False, f"语法错误: {e}"


def c_runnable(check_path):
    if not os.path.isfile(check_path):
        return False, "缺少算子验证文件（xxx_ir_after_sync_check.py）"
    try:
        r = subprocess.run(
            [sys.executable, check_path],
            env=operator_check_env(),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
        )
    except Exception as e:
        return False, f"运行异常: {e}"
    if r.returncode != 0:
        msg = (r.stderr or r.stdout).strip()
        return False, f"退出码 {r.returncode}: {msg}"
    return True, "算子验证文件可直接运行且内部断言通过"


def c_sync_naming(src):
    try:
        deg = is_degenerate(src)
        # 固定设施按 sync_frozen_spec 在模块级插入
        tree = ast.parse(src)
        funcs = sorted(n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef))
        core = {"mutex_lock", "mutex_unlock"}
        missing_core = sorted(core - set(funcs))
        if missing_core:
            if deg and not (core | {"alloc_mutex_id", "release_mutex_id"}) & set(funcs):
                return None, "零 UB：无同步设施，C03 不适用"
            return False, f"缺少核心同步函数: {missing_core}（现有 {funcs or '无'}）"
        opt = sorted({"alloc_mutex_id", "release_mutex_id"} - set(funcs))
        hint = f"；缺可选 {opt}，建议补全" if opt else ""
        return True, f"同步辅助函数齐全（{funcs}）{hint}"
    except Exception as e:
        return False, f"分析异常: {e}"


class _MutexPairs(ast.NodeVisitor):
    """按语句顺序检查配对，每个函数单独维护锁栈。"""

    def __init__(self):
        self.stack = []
        self.locks = set()
        self.loops = []
        self.finalizers = []

    def check_scope(self, node):
        outer = self.stack, self.loops, self.finalizers
        self.stack, self.loops, self.finalizers = [], [], []
        self.visit_block(node.body)
        if self.stack:
            raise ValueError(
                f"{getattr(node, 'name', '模块')} 有未闭合的 Lock：{self.stack}"
            )
        self.stack, self.loops, self.finalizers = outer

    def visit_block(self, body):
        # None 表示当前路径已经退出，不再检查不可达语句或参与分支汇合。
        for statement in body:
            if self.stack is None:
                break
            self.visit(statement)

    def visit(self, node):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            self.check_scope(node)
        elif isinstance(node, ast.If):
            self.visit_if(node)
        elif isinstance(node, (ast.For, ast.While, ast.AsyncFor)):
            self.visit_loop(node)
        elif isinstance(node, (ast.Return, ast.Break, ast.Continue)):
            self.visit_exit(node)
        elif isinstance(node, ast.Try):
            self.visit_try(node)
        elif isinstance(node, (ast.With, ast.AsyncWith)):
            for item in node.items:
                self.visit(item)
            self.visit_block(node.body)
        elif isinstance(node, ast.Call):
            self.visit_call(node)
        else:
            self.generic_visit(node)

    def visit_paths(self, paths):
        incoming = self.stack
        live = []
        for body in paths:
            self.stack = incoming.copy()
            self.visit_block(body)
            if self.stack is not None:
                live.append(self.stack)
        if live and any(stack != live[0] for stack in live[1:]):
            raise ValueError("分支汇合时持有的锁不一致")
        self.stack = live[0] if live else None

    def visit_if(self, node):
        self.visit(node.test)
        self.visit_paths([node.body, node.orelse])

    def visit_loop(self, node):
        incoming = self.stack.copy()
        self.loops.append((incoming, len(self.finalizers)))
        self.visit_block(node.body)
        self.loops.pop()
        if self.stack is not None and incoming != self.stack:
            raise ValueError(f"L{node.lineno} 循环体内的锁未配平")
        self.stack = incoming
        self.visit_block(node.orelse)

    def visit_try(self, node):
        self.finalizers.append(node.finalbody)
        self.visit_paths(
            [node.body + node.orelse, *(handler.body for handler in node.handlers)]
        )
        self.finalizers.pop()
        self.visit_block(node.finalbody)

    def visit_exit(self, node):
        if isinstance(node, ast.Return):
            if node.value is not None:
                self.visit(node.value)
            expected, depth = [], 0
        else:
            if not self.loops:
                raise ValueError(f"L{node.lineno} 循环外的跳转")
            expected, depth = self.loops[-1]
        # 跳转只执行离开的 try 块的 finally。循环外已经持有的锁应保持不变。
        pending = self.finalizers
        self.finalizers = pending.copy()
        while self.stack is not None and len(self.finalizers) > depth:
            self.visit_block(self.finalizers.pop())
        self.finalizers = pending
        if self.stack is not None and self.stack != expected:
            raise ValueError(
                f"L{node.lineno} {type(node).__name__} 退出前锁未配平：{self.stack}"
            )
        self.stack = None

    def visit_call(self, node):
        self.generic_visit(node)
        name = node.func.id if isinstance(node.func, ast.Name) else ""
        if name not in ("mutex_lock", "mutex_unlock"):
            return
        fields = ("pipe", "mutex_id")
        args = dict(zip(fields, node.args))
        for kw in node.keywords:
            if kw.arg not in fields or kw.arg in args:
                raise ValueError(f"L{node.lineno} {name} 参数无效")
            args[kw.arg] = kw.value
        if (
            len(node.args) > 2
            or len(args) != 2
            or any(isinstance(v, ast.Starred) for v in args.values())
        ):
            raise ValueError(f"L{node.lineno} {name} 需要 pipe 和 mutex_id")
        pair = tuple(ast.unparse(args[k]) for k in fields)
        if name == "mutex_lock":
            self.locks.add(node)
            self.stack.append(pair)
        elif not self.stack:
            raise ValueError(f"L{node.lineno} Unlock{pair} 无对应 Lock")
        elif self.stack[-1] != pair:
            raise ValueError(
                f"L{node.lineno} Lock{self.stack[-1]} 与 Unlock{pair} 不匹配"
            )
        else:
            self.stack.pop()


def c_mutex_pairs(src):
    try:
        pairs = _MutexPairs()
        pairs.check_scope(ast.parse(src))
        if not pairs.locks:
            if is_degenerate(src):
                return None, "零 UB：无 mutex Lock/Unlock 调用，C04 不适用"
            return False, "未找到 mutex_lock/mutex_unlock 调用（未表达同步）"
        return True, f"mutex Lock/Unlock 成对（{len(pairs.locks)} 对）"
    except (SyntaxError, ValueError) as exc:
        return False, str(exc)


# ---------------------------------------------------------------------------
# 越界检查：检测 IR 文件是否出现后续阶段内容
# ---------------------------------------------------------------------------


def c_no_leak(src, upstream=""):
    """⑨ may preserve upstream annotations; adding independent tag metadata is out of scope."""

    def annotations(text):
        tokens = tokenize.generate_tokens(io.StringIO(text).readline)
        return Counter(
            tag
            for token in tokens
            if token.type == tokenize.COMMENT
            for tag in re.findall(r"\[(?:API|Buffer):[^\]]*(?:\]|$)", token.string)
        )

    try:
        added = annotations(src) - annotations(upstream)
    except (tokenize.TokenError, IndentationError) as error:
        return False, f"无法读取 IR 注释：{error}"
    if added:
        return False, "同步步骤新增 API/Buffer 标注：" + ", ".join(sorted(added))
    return True, "未新增独立 API/Buffer 标注"


# ---------------------------------------------------------------------------
# 编排
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# IR 纯净性：禁止测试脚手架与检查插桩
# ---------------------------------------------------------------------------
PURITY_FUNCS = frozenset(("run_ir", "make_inputs", "check", "p1_budget_check"))


def c_purity(src):
    try:
        tree = ast.parse(src)
        hits = []
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name in PURITY_FUNCS:
                hits.append(f"函数 {node.name}")
            elif isinstance(node, ast.ClassDef):
                for base in node.bases:
                    name = (
                        base.attr
                        if isinstance(base, ast.Attribute)
                        else getattr(base, "id", "")
                    )
                    if name == "ndarray":
                        hits.append(f"类 {node.name}({name})")
            elif isinstance(node, ast.If):
                t = node.test
                if isinstance(t, ast.Compare) and any(
                    isinstance(c, ast.Constant) and c.value == "__main__"
                    for c in t.comparators
                ):
                    hits.append("__main__ guard")
        if hits:
            return False, "IR 出现测试脚手架/检查插桩: " + "; ".join(sorted(set(hits)))
        return True, "IR 纯净（无测试脚手架/检查插桩）"
    except Exception as e:
        return False, f"分析异常: {e}"


def main(argv):
    sample_suffix = "_ir_after_sync.py"
    all_names = sorted(
        f
        for f in os.listdir(SAMPLES_DIR)
        if f.endswith(sample_suffix) and not f.endswith("_check.py")
    )

    requested = argv[1:]
    paths = []
    if not requested:
        paths = [os.path.join(SAMPLES_DIR, f) for f in all_names]
    else:
        missing = []
        for r in requested:
            if os.path.isfile(r):
                paths.append(os.path.abspath(r))
            else:
                name = r if r.endswith(sample_suffix) else r + sample_suffix
                p = os.path.join(SAMPLES_DIR, name)
                if os.path.isfile(p):
                    paths.append(p)
                else:
                    missing.append(r)
        if missing:
            print(f"未找到样例或文件: {missing}")
            print(f"可用样例: {all_names}")
            return 1

    if not paths:
        print(f"未找到样例文件（*{sample_suffix}）")
        return 1

    total_fail = 0
    total_na = 0
    for path in paths:
        src = read_sample(path)
        upstream = buffer_source(path)

        check_path = check_path_for(path)

        checks = [
            ("C01 语法解析", c_syntax(src)),
            ("C02 算子特定校验可运行性", c_runnable(check_path)),
            ("C03 同步辅助函数命名规范", c_sync_naming(src)),
            ("C04 mutex Lock/Unlock 成对", c_mutex_pairs(src)),
            ("C05 越界检查", c_no_leak(src, upstream)),
            ("C06 IR 纯净性", c_purity(src)),
        ]

        print(f"\n=== {os.path.basename(path)} ===")
        for cid, (ok, detail) in checks:
            if ok is None:
                print(f"  [N/A] {cid}: {detail}")
                total_na += 1
            elif ok:
                print(f"  [PASS] {cid}: {detail}")
            else:
                print(f"  [FAIL] {cid}: {detail}")
                total_fail += 1

    print(
        f"\n汇总：{len(paths)} 个文件，失败校验点 {total_fail} 个，不适用 {total_na} 个"
    )
    return 0 if total_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
