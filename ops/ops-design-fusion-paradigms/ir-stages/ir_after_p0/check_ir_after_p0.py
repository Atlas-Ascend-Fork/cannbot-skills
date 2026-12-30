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

"""ir_after_p0 阶段公共校验器。

拆分后 IR 文件（xxx_ir_after_p0.py）含 DAG + preprocess + compute_tiling + init_buffer + simulate_kernel，
算子验证文件（xxx_ir_after_p0_check.py）含 make_inputs + check。本校验器只做算子无关检查：
语法 / 可运行性（运行验证文件）/ UB buffer 具名规范 / P0 值声明 / 搬运Cast分离及对齐静态筛查。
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

    约定：`<IR 文件名去 .py> + "_check.py"`；若 IR 使用短名（如 ir_after_p0.py）
    而算子验证文件带算子前缀（如 <op>_ir_after_p0_check.py），回退为同目录唯一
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
    """IR 是否显式声明 DEGENERATE = True（退化 kernel：无 UB buffer / P0=0）。"""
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
        return None, "缺少算子验证文件（xxx_ir_after_p0_check.py）"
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


def named_array_allocations(src):
    for node in ast.walk(ast.parse(src)):
        if not isinstance(node, (ast.Assign, ast.AnnAssign)):
            continue
        val = node.value
        if not (
            isinstance(val, ast.Call)
            and isinstance(val.func, ast.Attribute)
            and isinstance(val.func.value, ast.Name)
            and val.func.value.id == "np"
            and val.func.attr in ("empty", "zeros")
        ):
            continue
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        for target in targets:
            if isinstance(target, ast.Name):
                yield target.id, val.func.attr


def c_buffer_name(src):
    try:
        deg = is_degenerate(src)
        buf_src = section(src, "# ---- UB buffer 申请", "# ---- 计算流")
        allocations = list(named_array_allocations(buf_src))
        if deg:
            flow_src = section(src, "# ---- 计算流")
            if allocations or any(
                name.startswith("ub_") for name, _ in named_array_allocations(flow_src)
            ):
                return False, "DEGENERATE 声明与 UB 申请不一致（存在 buffer 申请）"
        names = []
        for name, op in allocations:
            if op == "zeros":
                return (
                    False,
                    f"{name} 用 np.zeros 申请；UB 初值应在实际计算流中显式写入",
                )
            names.append(name)
        if not names:
            if deg:
                return None, "DEGENERATE：无 UB buffer 申请，C03 不适用"
            return False, "UB buffer 申请段未找到 np.empty / np.zeros 申请"
        bad = [n for n in names if not n.startswith("ub_")]
        if bad:
            return False, f"buffer 未用 ub_ 前缀: {bad}"
        return True, f"UB buffer 均用 ub_ 前缀（{names}）"
    except Exception as e:
        return False, f"分析异常: {e}"


def c_copy_cast(src):
    """搬运 Cast 分离（RULE.md §4.1/§5.1）：搬运语句不得承载 .astype()。

    判据（纯结构，无假阳性）：
      · 搬入：目标为 ub_，右值含 .astype( 且**不引用任何 ub_ 源**（源为 GM 或 GM 派生视图，
        如 `gm_x_v` / `a_bc`）→ FAIL；
      · 搬出：目标为 gm_，右值含 .astype( → FAIL。
    独立 Cast 语句（目标 ub_、右值引用 ub_ 源）不受限。
    """
    try:
        tree = ast.parse(src)
    except SyntaxError as e:
        return False, f"语法解析失败: {e}"

    def root_name(node):
        while isinstance(node, ast.Subscript):
            node = node.value
        return node.id if isinstance(node, ast.Name) else ""

    def has_call_attr(node, attr):
        return any(
            isinstance(n, ast.Call)
            and isinstance(n.func, ast.Attribute)
            and n.func.attr == attr
            for n in ast.walk(node)
        )

    def has_name_prefix(node, prefix):
        return any(
            isinstance(n, ast.Name) and n.id.startswith(prefix) for n in ast.walk(node)
        )

    bad = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            targets, value = node.targets, node.value
        elif isinstance(node, ast.AugAssign):
            targets, value = [node.target], node.value
        else:
            continue
        for tgt in targets:
            if not isinstance(tgt, ast.Subscript):
                continue
            dst = root_name(tgt)
            if not has_call_attr(value, "astype"):
                continue
            if dst.startswith("ub_") and not has_name_prefix(value, "ub_"):
                # 源不是任何 UB 值 → 该语句是「搬入 + Cast」合并（GM 或其视图/别名）
                bad.append(f"第 {node.lineno} 行 搬入语句带 Cast（dst={dst}）")
            elif dst.startswith("gm_"):
                bad.append(f"第 {node.lineno} 行 搬出语句带 Cast（dst={dst}）")
    if bad:
        return False, (
            "搬运语句不得承载 Cast，应拆成「同 dtype 搬运 + 独立 Cast」："
            + "; ".join(bad)
        )
    return True, "搬运语句无 Cast（升/降精度已拆成独立 Cast）"


def _mte_buffer_scope(tree, allocated):
    """只识别直接搬运及可解析视图别名；不把UB计算结果当搬运。"""
    view_calls = {
        "broadcast_to",
        "reshape",
        "ravel",
        "transpose",
        "swapaxes",
        "squeeze",
        "expand_dims",
        "view",
        "asarray",
        "astype",
    }
    transferred, view_layouts, pending = set(), set(), set()

    def walk_scope(node):
        for child in ast.iter_child_nodes(node):
            if isinstance(
                child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)
            ):
                continue
            yield child
            yield from walk_scope(child)

    def data_names(node):
        if isinstance(node, ast.Name):
            return {node.id}
        if isinstance(node, ast.Subscript):
            return data_names(node.value)  # 下标变量不是搬运数据源。
        if isinstance(node, ast.Attribute):
            return data_names(node.value)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr in view_calls:
                if isinstance(node.func.value, ast.Name) and node.func.value.id == "np":
                    return data_names(node.args[0]) if node.args else set()
                return data_names(node.func.value)
        return set()

    scopes = [tree] + [
        n
        for n in ast.walk(tree)
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]
    for scope in scopes:
        nodes = list(walk_scope(scope))
        aliases = {}
        for node in nodes:
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id not in allocated:
                        aliases.setdefault(target.id, set()).update(
                            data_names(node.value)
                        )

        def roots(names, seen=frozenset()):
            result = set()
            for name in names - seen:
                if name in aliases and aliases[name]:
                    result.update(roots(aliases[name], seen | {name}))
                else:
                    result.add(name)
            return result

        def record(dst, src):
            destinations = roots(data_names(dst))
            sources = roots(data_names(src))
            buffers = set()
            if any(name.startswith("gm_") for name in sources):
                buffers.update(destinations & allocated)
            if any(name.startswith("gm_") for name in destinations):
                buffers.update(sources & allocated)
            transferred.update(buffers)
            for operand in (dst, src):
                direct = (
                    operand.value if isinstance(operand, ast.Subscript) else operand
                )
                if isinstance(direct, ast.Call) or any(
                    name in aliases for name in data_names(operand)
                ):
                    view_layouts.update(roots(data_names(operand)) & buffers)

        for node in nodes:
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Subscript):
                        record(target, node.value)
            elif isinstance(node, ast.AnnAssign) and isinstance(
                node.target, ast.Subscript
            ):
                if node.value is not None:
                    record(node.target, node.value)
            elif isinstance(node, ast.Call):
                if (
                    isinstance(node.func, ast.Attribute)
                    and node.func.attr == "copyto"
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "np"
                    and len(node.args) >= 2
                ):
                    record(node.args[0], node.args[1])
                else:
                    arguments = set().union(
                        *(roots(data_names(arg)) for arg in node.args)
                    )
                    if arguments & allocated and any(
                        n.startswith("gm_") for n in arguments
                    ):
                        pending.add(f"第 {node.lineno} 行调用的搬运／布局需运行期核验")
    return transferred, view_layouts, pending


def c_ub_align(src):
    """通用MTE对齐的静态筛查；范式适用规定优先，符号量交算子验证。"""
    buf_src = section(src, "# ---- UB buffer 申请", "# ---- 计算流")
    if not buf_src.strip():
        return None, "无 UB buffer 申请段，C08 不适用"
    try:
        allocations = ast.parse(buf_src)
        tree = ast.parse(src)
    except SyntaxError as e:
        return False, f"语法解析失败: {e}"

    def literal_dtype(node):
        sizes = {
            "float32": 4,
            "float16": 2,
            "int8": 1,
            "uint8": 1,
            "int32": 4,
            "bfloat16": 2,
        }
        if (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id == "np"
        ):
            return sizes.get(node.attr)
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return sizes.get(node.value)
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "dtype"
            and node.args
        ):
            return literal_dtype(node.args[0])
        return None

    buffers = {}
    for node in ast.walk(allocations):
        if not isinstance(node, ast.Assign) or not isinstance(node.value, ast.Call):
            continue
        call = node.value
        if not (
            isinstance(call.func, ast.Attribute)
            and call.func.attr in ("empty", "zeros")
            and isinstance(call.func.value, ast.Name)
            and call.func.value.id == "np"
            and call.args
        ):
            continue
        shape = call.args[0]
        dimensions = shape.elts if isinstance(shape, (ast.Tuple, ast.List)) else [shape]
        itemsize = next(
            (literal_dtype(kw.value) for kw in call.keywords if kw.arg == "dtype"), None
        )
        for target in node.targets:
            if isinstance(target, ast.Name):
                buffers[target.id] = (dimensions, itemsize)

    transferred, view_layouts, pending = _mte_buffer_scope(tree, set(buffers))
    bad = []
    for name in sorted(transferred):
        dimensions, itemsize = buffers[name]
        values = [
            n.value if isinstance(n, ast.Constant) and type(n.value) is int else None
            for n in dimensions
        ]
        if itemsize is None:
            pending.add(f"{name}: dtype／字节数需运行期核验")
            continue
        if len(values) >= 2 and name not in view_layouts:
            if values[-1] is None:
                pending.add(f"{name}: 实际行距需运行期核验")
            elif values[-1] * itemsize % 32:
                bad.append(f"{name}: 搬运行距 {values[-1] * itemsize}B 未按 32B 对齐")
        elif name in view_layouts:
            pending.add(f"{name}: 搬运视图的实际布局／行距需运行期核验")
        if values and all(v is not None for v in values):
            nbytes = itemsize
            for value in values:
                nbytes *= value
            if nbytes % 32:
                bad.append(f"{name}: 搬运buffer nbytes={nbytes} 未按 32B 对齐")
        else:
            pending.add(f"{name}: 实际分配字节需运行期核验")
    if bad:
        return False, "通用MTE对齐静态发现不符（范式适用条款优先核对）：" + "; ".join(
            bad
        )
    detail = (
        f"通用MTE静态筛查未发现确定不符（识别 {len(transferred)} 个搬运buffer，"
        f"其余 {len(buffers) - len(transferred)} 个未在可识别搬运中出现）"
    )
    if pending:
        detail += "；待算子验证：" + "; ".join(sorted(pending))
    return True, detail + "；范式规定及未解析搬运仍须按适用条款核验"


def c_p0(src, check_path, *, check_run=None):
    r, error = _run_operator_check(check_path) if check_run is None else check_run
    if error is not None:
        return False, error
    if r.returncode != 0:
        return False, f"退出码 {r.returncode}: {(r.stderr or r.stdout).strip()}"
    m = re.search(r"^[ \t]*P0[ \t]*=[ \t]*(\d+)[ \t]*\r?$", r.stdout, re.MULTILINE)
    if not m:
        return False, "输出未找到 P0 值声明"
    p0 = int(m.group(1))
    if is_degenerate(src):
        if p0 == 0:
            return None, "DEGENERATE：P0 = 0，C04 不适用"
        return False, f"DEGENERATE 声明与 P0 不一致：P0 = {p0}"
    if p0 <= 0:
        return False, f"P0 应为正整数，实际 {p0}"
    return True, f"P0 = {p0}（正整数）"


# ---------------------------------------------------------------------------
# 越界检查：检测 IR 文件是否出现后续阶段内容
# ---------------------------------------------------------------------------

FORBIDDEN = {
    "func_prefixes": ["vf_"],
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


_SELFTEST_BAD = """
def f(gm_x, gm_a, ub_x, ub_y):
    ub_x[:4] = gm_x[:4].astype(np.float32)
    ub_y[:4] = np.broadcast_to(gm_a[:4].astype(np.float32), (4, 4))
def g(gm_y, ub_x):
    gm_y[:4] = ub_x[:4].astype(np.float16)
"""

_SELFTEST_GOOD = """
def f(gm_x, ub_x, ub_x32, gm_y):
    ub_x[:4] = gm_x[:4]
    ub_x32[:4] = ub_x[:4].astype(np.float32)
    gm_y[:4] = ub_x32[:4]
"""


_SELFTEST_ALIGN_BAD = """
# ---- UB buffer 申请
def init_buffer(td, a_lane):
    ub_mrg = np.empty((2, 1), dtype=np.float32)
    return (ub_mrg,)
# ---- 计算流
def simulate_kernel(gm_x, ub_mrg):
    ub_mrg[:, :] = gm_x[:, :]
"""

_SELFTEST_ALIGN_GOOD = """
# ---- UB buffer 申请
def init_buffer(td, a_lane):
    ub_mrg = np.empty((2, 8), dtype=np.float32)
    return (ub_mrg,)
# ---- 计算流
def simulate_kernel(gm_x, ub_mrg):
    ub_mrg[:, :] = gm_x[:, :]
"""


def selftest():
    """C07/C08 反例/正例自测（不依赖样例目录）。"""
    bad_ok, bad_msg = c_copy_cast(_SELFTEST_BAD)
    good_ok, good_msg = c_copy_cast(_SELFTEST_GOOD)
    al_bad, al_bad_msg = c_ub_align(_SELFTEST_ALIGN_BAD)
    al_good, al_good_msg = c_ub_align(_SELFTEST_ALIGN_GOOD)
    cases = [
        ("C07 反例：搬入/搬出带 Cast 必须 FAIL", bad_ok is False),
        ("C07 正例：同 dtype 搬入 + 独立 Cast 必须 PASS", good_ok is True),
        ("C08 反例：已知搬运行距4B必须 FAIL", al_bad is False),
        ("C08 正例：已知搬运行距32B通过静态筛查", al_good is True),
    ]
    for name, ok in cases:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    print(f"  C07 反例诊断：{bad_msg}")
    print(f"  C07 正例诊断：{good_msg}")
    print(f"  C08 反例诊断：{al_bad_msg}")
    print(f"  C08 正例诊断：{al_good_msg}")
    return 0 if all(ok for _, ok in cases) else 1


def main(argv):
    sample_suffix = "_ir_after_p0.py"
    if len(argv) > 1 and argv[1] == "--selftest":
        return selftest()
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
            ("C03 UB buffer 具名规范", c_buffer_name(src)),
            ("C04 P0 值声明", c_p0(src, check_path, check_run=check_run)),
            ("C05 越界检查", c_no_leak(src)),
            ("C06 IR 纯净性", c_purity(src)),
            ("C07 搬运 Cast 分离", c_copy_cast(src)),
            ("C08 搬运对齐静态筛查", c_ub_align(src)),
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
