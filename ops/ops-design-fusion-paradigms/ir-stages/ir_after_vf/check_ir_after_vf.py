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

"""ir_after_vf 阶段公共校验器。

拆分后 IR 文件（xxx_ir_after_vf.py）含 DAG + preprocess + compute_tiling + init_buffer + VF 链 + simulate_kernel，
算子验证文件（xxx_ir_after_vf_check.py）含 make_inputs + check。本校验器只做算子无关检查：
语法 / 可运行性（运行验证文件）/ vf_ 命名规范 / P1 值声明。
"""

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

    约定：`<IR 文件名去 .py> + "_check.py"`；若 IR 使用短名（如 ir_after_vf.py）
    而算子验证文件带算子前缀（如 <op>_ir_after_vf_check.py），回退为同目录唯一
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
    """IR 是否显式声明 DEGENERATE = True（退化 kernel：无 VF 链 / P1=0）。"""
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


# ---------------------------------------------------------------------------
# 算子验证执行
# ---------------------------------------------------------------------------


def _run_operator_check(check_path):
    if not os.path.isfile(check_path):
        return None, "缺少算子验证文件（xxx_ir_after_vf_check.py）"
    try:
        r = subprocess.run(
            [sys.executable, check_path],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=operator_check_env(),
            timeout=60,
        )
    except Exception as e:
        return None, f"运行异常: {e}"
    return r, None


# ---------------------------------------------------------------------------
# 校验点
# ---------------------------------------------------------------------------


def c_syntax(src):
    try:
        ast.parse(src)
        return True, "语法解析通过"
    except SyntaxError as e:
        return False, f"语法错误: {e}"


def c_runnable(check_path, *, check_run=None):
    r, error = _run_operator_check(check_path) if check_run is None else check_run
    if error is not None:
        return False, error
    if r.returncode != 0:
        msg = (r.stderr or r.stdout).strip()
        return False, f"退出码 {r.returncode}: {msg}"
    return True, "算子验证文件可直接运行且内部断言通过"


def c_vf_naming(src):
    try:
        deg = is_degenerate(src)
        whole = ast.parse(src)
        declarations = []
        for node in whole.body:
            if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == "VF_CHAINS" for t in node.targets
            ):
                declarations.append(node.value)
            elif (
                isinstance(node, ast.AnnAssign)
                and isinstance(node.target, ast.Name)
                and node.target.id == "VF_CHAINS"
            ):
                declarations.append(node.value)
        if len(declarations) > 1:
            return False, "VF_CHAINS 必须是唯一模块级声明"
        empty = (
            len(declarations) == 1
            and isinstance(declarations[0], ast.List)
            and not declarations[0].elts
        )
        all_vf = [
            n.name
            for n in ast.walk(whole)
            if isinstance(n, ast.FunctionDef) and n.name.startswith("vf_")
        ]
        if empty and all_vf:
            return False, "VF_CHAINS=[] 与实际 vf_ 函数不一致"
        if deg:
            if all_vf or (declarations and not empty):
                return False, "DEGENERATE 声明与实际融合链不一致"
            flow = section(src, "# ---- UB buffer 申请")
            for node in ast.walk(ast.parse(flow)):
                if not isinstance(node, (ast.Assign, ast.AnnAssign)):
                    continue
                call = node.value
                if not (
                    isinstance(call, ast.Call)
                    and isinstance(call.func, ast.Attribute)
                    and isinstance(call.func.value, ast.Name)
                    and call.func.value.id == "np"
                    and call.func.attr in ("empty", "zeros")
                ):
                    continue
                targets = (
                    node.targets if isinstance(node, ast.Assign) else [node.target]
                )
                if any(
                    isinstance(t, ast.Name) and t.id.startswith("ub_") for t in targets
                ):
                    return False, "DEGENERATE 声明与计算流中的 UB 申请不一致"
        vf_src = section(src, "# ---- VF 链", "# ---- 计算流")
        tree = ast.parse(vf_src)
        funcs = [n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]
        if not funcs:
            if deg:
                return None, "DEGENERATE：无 VF 链，C03 不适用"
            if empty:
                return True, "VF_CHAINS=[]：保留完整无VF计算流，C03通过"
            return False, "VF 链段未找到 vf_ 函数（未表达 VF 融合）"
        bad = [f for f in funcs if not f.startswith("vf_")]
        if bad:
            return False, f"VF 链封装未用 vf_ 前缀: {bad}"
        return True, f"VF 链均用 vf_ 前缀（{funcs}）"
    except Exception as e:
        return False, f"分析异常: {e}"


def c_p1(src, check_path, *, check_run=None):
    r, error = _run_operator_check(check_path) if check_run is None else check_run
    if error is not None:
        return False, error
    if r.returncode != 0:
        return False, f"退出码 {r.returncode}: {(r.stderr or r.stdout).strip()}"
    m = re.search(r"^[ \t]*P1[ \t]*=[ \t]*(\d+)[ \t]*\r?$", r.stdout, re.MULTILINE)
    if not m:
        return False, "输出未找到 P1 值声明"
    p1 = int(m.group(1))
    if is_degenerate(src):
        if p1 == 0:
            return None, "DEGENERATE：P1 = 0，C04 不适用"
        return False, f"DEGENERATE 声明与 P1 不一致：P1 = {p1}"
    if p1 <= 0:
        return False, f"P1 应为正整数，实际 {p1}"
    return True, f"P1 = {p1}（正整数）"


# ---------------------------------------------------------------------------
# 越界检查：检测 IR 文件是否出现后续阶段内容
# ---------------------------------------------------------------------------

FORBIDDEN = {
    "calls": [
        "mutex_lock",
        "mutex_unlock",
        "sync_all",
        "alloc_mutex_id",
        "release_mutex_id",
    ],
    "const_prefixes": ["PIPE_"],
}


def _collect_signals(src):
    tree = ast.parse(src)
    funcs, classes, calls, consts, np_calls = set(), set(), set(), set(), set()
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            funcs.add(node.name)
        elif isinstance(node, ast.ClassDef):
            classes.add(node.name)
        elif isinstance(node, ast.Call):
            f = node.func
            if isinstance(f, ast.Name):
                calls.add(f.id)
            elif (
                isinstance(f, ast.Attribute)
                and isinstance(f.value, ast.Name)
                and f.value.id == "np"
            ):
                np_calls.add(f.attr)
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id.isupper():
                    consts.add(t.id)
    return funcs, classes, calls, consts, np_calls


def c_no_leak(src):
    try:
        funcs, classes, calls, consts, np_calls = _collect_signals(src)
        hits = []
        for f in FORBIDDEN.get("funcs", []):
            if f in funcs:
                hits.append("函数 " + f)
        for p in FORBIDDEN.get("func_prefixes", []):
            for f in sorted(funcs):
                if f.startswith(p):
                    hits.append("函数 " + f)
        for c in FORBIDDEN.get("classes", []):
            if c in classes:
                hits.append("类 " + c)
        for c in FORBIDDEN.get("calls", []):
            if c in calls:
                hits.append("调用 " + c)
        for p in FORBIDDEN.get("const_prefixes", []):
            for c in sorted(consts):
                if c.startswith(p):
                    hits.append("常量 " + c)
        for c in FORBIDDEN.get("np_calls", []):
            if c in np_calls:
                hits.append("np." + c + "（buffer 申请）")
        if hits:
            return False, "出现后续阶段内容: " + "; ".join(sorted(set(hits)))
        return True, "未出现后续阶段内容"
    except Exception as e:
        return False, "分析异常: " + str(e)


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
    sample_suffix = "_ir_after_vf.py"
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
        check_path = check_path_for(path)
        check_run = _run_operator_check(check_path)

        checks = [
            ("C01 语法解析", c_syntax(src)),
            ("C02 算子特定校验可运行性", c_runnable(check_path, check_run=check_run)),
            ("C03 vf_ 命名规范", c_vf_naming(src)),
            ("C04 P1 值声明", c_p1(src, check_path, check_run=check_run)),
            ("C05 越界检查", c_no_leak(src)),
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
