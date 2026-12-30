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

"""ir_after_dag 阶段公共校验器。

按 CHECK.md 定义的校验点，校验 samples/ 下的样例文件对（IR 文件 + 算子验证文件），
逐点输出 PASS / FAIL 与失败详情，最后汇总。退出码 0 表示全部通过，1 表示存在失败。

拆分后 IR 文件（xxx_ir_after_dag.py）只含纯 IR（常量 + DAG），算子验证文件
（xxx_ir_after_dag_check.py）承载输入构造与算子特定校验。本校验器只做算子无关的
公共检查：语法 / 死节点 / 拓扑序 / 常量声明 / 广播写法 / 每条计算赋值一个数学原语 / 无原地改写
（静态，对 IR 文件），验证文件可运行性 / 数学入口可执行性（动态）。

算子验证文件定位：优先 `<IR 文件名去 .py>_check.py`；若 IR 使用短名
（如 ir_after_dag.py）而算子验证文件带算子前缀（如
dua_quantize_add_layer_norm_ir_after_dag_check.py），回退为同目录唯一匹配
`*_<stem>_check.py`（多匹配视为缺项，不猜）。

用法：
  python3 check_ir_after_dag.py                          # 校验 samples/ 下所有样例
  python3 check_ir_after_dag.py layer_norm               # 校验指定算子
  python3 check_ir_after_dag.py path/to/xxx_ir_after_dag.py  # 校验指定 IR 产物路径
  python3 check_ir_after_dag.py path/to/ir_after_dag.py --operator-run-log /abs/run.json
"""

import argparse
import ast
import importlib.util
import json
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
    """截取两个 `# ---- xxx ----` 注释分界之间的代码。"""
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


def load_module(name, path):
    """动态导入一个 .py 文件为模块（确保其所在目录在 sys.path，支持 from xxx import *）。"""
    d = os.path.dirname(path)
    if d not in sys.path:
        sys.path.insert(0, d)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def check_path_for(ir_path):
    """由 IR 文件路径推导算子验证文件路径。

    约定：`<IR 文件名去 .py> + "_check.py"`（如 xxx_ir_after_dag.py ->
    xxx_ir_after_dag_check.py）。若 IR 使用短名（如 ir_after_dag.py）而算子验证
    文件带算子前缀（如 <op>_ir_after_dag_check.py），回退为同目录唯一匹配
    `*_<stem>_check.py`；多匹配视为缺项（不猜）。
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


def dag_assigns(dag_src):
    """解析 DAG 段（DAG 函数体）为拓扑序的赋值节点 [(name, lineno, used_names)]。"""
    nodes = []
    bodies = []
    for node in ast.parse(dag_src).body:
        if isinstance(node, ast.FunctionDef):
            bodies.extend(node.body)
        else:
            bodies.append(node)
    for node in bodies:
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name):
                    used = set()
                    for item in ast.walk(node.value):
                        if isinstance(item, ast.Name):
                            used.add(item.id)
                    nodes.append((t.id, node.lineno, used))
    return nodes


def dag_func_name(dag_src):
    """返回 DAG 段定义的函数名。"""
    for node in ast.parse(dag_src).body:
        if isinstance(node, ast.FunctionDef):
            return node.name
    return None


# ---------------------------------------------------------------------------
# 静态校验点（对 IR 文件）
# ---------------------------------------------------------------------------


def c_syntax(src):
    try:
        ast.parse(src)
        return True, "语法解析通过"
    except SyntaxError as e:
        return False, f"语法错误: {e}"


def dag_outputs(dag_src):
    """从实际 return 表达式取得全部输出名。"""
    tree = ast.parse(dag_src)
    outputs = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Return) and node.value is not None:
            outputs.update(
                n.id
                for n in ast.walk(node.value)
                if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
            )
    return outputs


def c_dead(nodes, outputs):
    names = [n for n, _, _ in nodes]
    used_all = set()
    for _, _, used in nodes:
        used_all |= used
    if not outputs:
        return False, "DAG 未声明返回输出"
    dead = [nm for nm in names if nm not in outputs and nm not in used_all]
    if dead:
        return False, f"死节点（定义后从未被消费）: {dead}"
    return True, "无死节点"


def c_topo(nodes):
    def_pos = {n: i for i, (n, _, _) in enumerate(nodes)}
    issues = []
    for i, (name, _, used) in enumerate(nodes):
        for u in used:
            if u in def_pos and def_pos[u] >= i:
                issues.append(f"节点 {name} 引用了更晚定义的中间量 {u}")
    if issues:
        return False, "; ".join(issues)
    return True, "拓扑序正确（依赖均在前）"


def c_constants(src):
    const_src = section(src, "# ---- 常量", "# ---- DAG")
    names = [
        t.id
        for node in ast.parse(const_src).body
        if isinstance(node, ast.Assign)
        for t in node.targets
        if isinstance(t, ast.Name)
    ]
    bad = [n for n in names if not n.isupper()]
    if bad:
        return False, f"常量命名应全大写: {bad}"
    return True, f"常量集中顶部（{names or '无'}）"


def c_broadcast_index(dag_src):
    tree = ast.parse(dag_src)
    for node in ast.walk(tree):
        if not isinstance(node, ast.Subscript) or not isinstance(node.slice, ast.Tuple):
            continue
        dims = node.slice.elts
        if len(dims) != 2 or not isinstance(dims[0], ast.Slice):
            continue
        first, second = dims
        full_slice = first.lower is None and first.upper is None and first.step is None
        newaxis = (isinstance(second, ast.Constant) and second.value is None) or (
            isinstance(second, ast.Attribute)
            and second.attr == "newaxis"
            and isinstance(second.value, ast.Name)
            and second.value.id == "np"
        )
        if full_slice and newaxis:
            return (
                False,
                f"DAG 使用二维特例索引 {ast.unparse(node)}，应改为通用 [..., None]",
            )

    def data_names(expr):
        names = set()
        pending = [expr]
        while pending:
            node = pending.pop()
            if isinstance(node, ast.Name):
                names.add(node.id)
            elif isinstance(node, ast.Attribute) and node.attr in (
                "shape",
                "ndim",
                "size",
                "dtype",
            ):
                continue
            else:
                pending.extend(ast.iter_child_nodes(node))
        return names

    kept = set()
    for node in _dag_stmt_nodes(dag_src):
        if not isinstance(node, ast.Assign):
            continue
        consumed = kept & data_names(node.value)
        if (
            consumed
            and isinstance(node.value, (ast.Tuple, ast.List))
            and all(isinstance(value, ast.Name) for value in node.value.elts)
        ):
            kept.update(t.id for t in node.targets if isinstance(t, ast.Name))
            continue  # 只打包输出，不进行张量计算。
        if consumed:
            return (
                False,
                f"keepdims=True 的归约结果被后续计算消费: {', '.join(sorted(consumed))}",
            )
        call = node.value
        if (
            isinstance(call, ast.Call)
            and isinstance(call.func, ast.Attribute)
            and call.func.attr in ("sum", "mean")
            and any(
                kw.arg == "keepdims"
                and isinstance(kw.value, ast.Constant)
                and kw.value.value is True
                for kw in call.keywords
            )
        ):
            kept.update(t.id for t in node.targets if isinstance(t, ast.Name))
    return True, "广播写法检查通过；广播轴及完整性由算子验证和审核核实"


# ---------------------------------------------------------------------------
# 动态校验点（运行验证文件）
# ---------------------------------------------------------------------------


def _verified_operator_run(ir_path, check_path, run_log):
    """复用正式运行，不以退出码或文件存在替代同次结果和当前版本。"""
    resources = Path(os.environ["GATE_LIB_DIR"])
    if not resources.is_absolute() or not (resources / "check_support.py").is_file():
        raise ValueError("GATE_LIB_DIR 必须指向正式检查资源绝对路径")
    sys.path.insert(0, str(resources))
    import check_support

    if (
        Path(check_support.__file__).resolve()
        != (resources / "check_support.py").resolve()
    ):
        raise ValueError("check_support 来源与 GATE_LIB_DIR 不一致")
    report = check_support.verify_run(Path(run_log))
    payload = json.loads(Path(report["result"]).read_text(encoding="utf-8"))
    versions = payload["_versions"]
    checker = Path(check_path).resolve()
    if Path(versions["file:checker"]["path"]).resolve() != checker:
        raise ValueError("运行回执属于其他算子验证文件")
    target = Path(ir_path).resolve()
    if not any(
        v.get("path") and Path(v["path"]).resolve() == target for v in versions.values()
    ):
        raise ValueError("运行结果未绑定当前 IR 文件")
    receipt = json.loads(Path(run_log).read_text(encoding="utf-8"))
    command = receipt.get("command", [])
    if len(command) < 2 or (Path(receipt["cwd"]) / command[1]).resolve() != checker:
        raise ValueError("运行命令未直接执行当前算子验证文件")
    failed = [
        name
        for name in report["gate_names"]
        if not payload[name]["passed"] or not payload[name]["counted"]
    ]
    if failed:
        raise ValueError("运行结果存在未通过或未计入验收的闸门: " + ", ".join(failed))
    return True, f"复用已核验的算子验证回执: {run_log}"


def c_runnable(check_path, *, ir_path=None, run_log=None):
    if not os.path.isfile(check_path):
        return False, "缺少算子验证文件（xxx_ir_after_dag_check.py）"
    if run_log is not None:
        try:
            return _verified_operator_run(ir_path, check_path, run_log)
        except Exception as e:
            return False, f"验证回执不可复用: {e}"
    try:
        r = subprocess.run(
            [sys.executable, "-B", check_path],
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


def c_entry(ir_path, check_path):
    previous_modules = dict(sys.modules)
    previous_path = list(sys.path)
    previous_bytecode = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    stem = Path(ir_path).stem
    check_name = stem + "_entry_check"
    try:
        ir_src = read_sample(ir_path)
        dag_src = section(ir_src, "# ---- DAG", None)
        fname = dag_func_name(dag_src)
        if fname is None:
            return False, "IR 文件 DAG 段未定义函数"
        sys.modules.pop(stem, None)
        ir_mod = load_module(stem, ir_path)
        check_mod = load_module(check_name, check_path)
        dag_func = getattr(ir_mod, fname)
        inputs = check_mod.make_inputs()
        if not isinstance(inputs, (tuple, list)):
            return False, "make_inputs() 须返回与 DAG 位置参数对应的 tuple/list"
        output = dag_func(*inputs)
        if output is None or (isinstance(output, (tuple, list)) and not output):
            return False, "数学入口未返回输出"
        return True, "数学入口可执行；输出语义、特殊值及确定性由算子验证按契约核实"
    except Exception as e:
        return False, f"重放异常: {e}"
    finally:
        directory = Path(ir_path).resolve().parent
        for name, module in list(sys.modules.items()):
            filename = getattr(module, "__file__", None)
            if name in (stem, check_name) or (
                name not in previous_modules
                and filename
                and Path(filename).resolve().parent == directory
            ):
                if name in previous_modules:
                    sys.modules[name] = previous_modules[name]
                else:
                    sys.modules.pop(name, None)
        sys.path[:] = previous_path
        sys.dont_write_bytecode = previous_bytecode


# ---------------------------------------------------------------------------
# 写法约束（静态，对 IR 文件）：每条计算赋值一个数学原语、无原地改写
# ---------------------------------------------------------------------------


def _dag_stmt_nodes(dag_src):
    """展开 DAG 段：函数体节点 + 模块级节点。"""
    body = []
    for node in ast.parse(dag_src).body:
        if isinstance(node, ast.FunctionDef):
            body.extend(node.body)
        else:
            body.append(node)
    return body


_METADATA_CALLS = {
    "reshape": "a",
    "expand_dims": "a",
    "squeeze": "a",
    "broadcast_to": "array",
    "shape": "a",
    "ndim": "a",
    "size": "a",
}
# NumPy 归约函数的第二个位置参数、数组归约方法的第一个位置参数是轴。
_AXIS_REDUCTIONS = {
    "sum",
    "prod",
    "mean",
    "std",
    "var",
    "min",
    "max",
    "amin",
    "amax",
    "argmin",
    "argmax",
    "all",
    "any",
    "cumsum",
    "cumprod",
}
_MATH_NODES = (ast.BinOp, ast.Compare, ast.BoolOp, ast.IfExp, ast.UnaryOp)


def _metadata_operands(call):
    """返回允许的形状调用的数据表达式、元信息参数；其他调用返回 None。"""
    func = call.func
    if (
        isinstance(func, ast.Name)
        and func.id == "len"
        and len(call.args) == 1
        and not call.keywords
    ):
        return call.args[0], []
    if not isinstance(func, ast.Attribute):
        return None
    if isinstance(func.value, ast.Name) and func.value.id == "np":
        data_key = _METADATA_CALLS.get(func.attr)
        if data_key is None:
            return None
        if call.args:
            return call.args[0], call.args[1:] + [kw.value for kw in call.keywords]
        data = [kw.value for kw in call.keywords if kw.arg == data_key]
        if len(data) == 1:
            return data[0], [kw.value for kw in call.keywords if kw.arg != data_key]
    elif func.attr in ("reshape", "squeeze"):
        return func.value, call.args + [kw.value for kw in call.keywords]
    return None


def _metadata_integer(node):
    """仅对由整数和形状查询构成的运算免计数。"""
    if isinstance(node, ast.Constant):
        return type(node.value) is int
    if isinstance(node, ast.Attribute):
        return node.attr in ("shape", "ndim", "size")
    if isinstance(node, ast.Call):
        func = node.func
        return _metadata_operands(node) is not None and (
            isinstance(func, ast.Name) or func.attr in ("shape", "ndim", "size")
        )
    if isinstance(node, ast.Subscript):
        return _metadata_integer(node.value) and _metadata_integer(node.slice)
    if isinstance(node, ast.UnaryOp):
        return isinstance(node.op, (ast.UAdd, ast.USub)) and _metadata_integer(
            node.operand
        )
    if isinstance(node, ast.BinOp):
        return (
            isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.FloorDiv, ast.Mod))
            and _metadata_integer(node.left)
            and _metadata_integer(node.right)
        )
    return False


def _metadata_parameter_count(node):
    if isinstance(node, (ast.Tuple, ast.List)):
        return sum(_metadata_parameter_count(item) for item in node.elts)
    if isinstance(node, (ast.BinOp, ast.UnaryOp, ast.Subscript)) and _metadata_integer(
        node
    ):
        return sum(
            _metadata_parameter_count(child) for child in ast.iter_child_nodes(node)
        )
    return _math_primitive_count(node)


def _math_primitive_count(node):
    """区分形状元信息和数据计算，递归统计数学原语。"""
    if isinstance(node, ast.Call):
        metadata = _metadata_operands(node)
        if metadata is not None:
            data, parameters = metadata
            return _math_primitive_count(data) + sum(
                _metadata_parameter_count(parameter) for parameter in parameters
            )
        axis_index = None
        if isinstance(node.func, ast.Attribute) and node.func.attr in _AXIS_REDUCTIONS:
            receiver = node.func.value
            axis_index = (
                1 if isinstance(receiver, ast.Name) and receiver.id == "np" else 0
            )
        count = 1 + _math_primitive_count(node.func)
        for index, arg in enumerate(node.args):
            count += (
                _metadata_parameter_count(arg)
                if index == axis_index
                else _math_primitive_count(arg)
            )
        for kw in node.keywords:
            count += (
                _metadata_parameter_count(kw.value)
                if axis_index is not None and kw.arg == "axis"
                else _math_primitive_count(kw.value)
            )
        return count
    if (
        isinstance(node, ast.UnaryOp)
        and isinstance(node.operand, ast.Constant)
        and isinstance(node.operand.value, (int, float, complex))
    ):
        return 0
    return int(isinstance(node, _MATH_NODES)) + sum(
        _math_primitive_count(child) for child in ast.iter_child_nodes(node)
    )


def _has_metadata_transform(node):
    for part in ast.walk(node):
        if isinstance(part, ast.Call) and _metadata_operands(part) is not None:
            return True
        if isinstance(part, ast.Subscript):
            for index in ast.walk(part.slice):
                if (isinstance(index, ast.Constant) and index.value is None) or (
                    isinstance(index, ast.Attribute)
                    and index.attr == "newaxis"
                    and isinstance(index.value, ast.Name)
                    and index.value.id == "np"
                ):
                    return True
    return False


def c_no_chain(dag_src):
    """每条计算赋值一个数学原语，允许形状元信息随计算表达。"""
    try:
        issues = []
        for node in _dag_stmt_nodes(dag_src):
            if not isinstance(node, ast.Assign):
                continue
            count = _math_primitive_count(node.value)
            if count > 1:
                issues.append(
                    f"L{node.lineno}: 包含 {count} 个数学原语 {ast.unparse(node.value)}"
                )
            elif count == 0 and _has_metadata_transform(node.value):
                issues.append(
                    f"L{node.lineno}: 元信息变换独立成节点 {ast.unparse(node.value)}"
                )
        if issues:
            return False, "; ".join(sorted(set(issues))[:5])
        return True, "每条计算赋值一个数学原语，形状元信息随计算表达"
    except Exception as e:
        return False, f"分析异常: {e}"


def c_no_inplace(dag_src):
    """每条赋值产出新命名中间量：无 AugAssign、无重定义、无非 Name 目标。"""
    try:
        issues, seen = [], {}
        for node in _dag_stmt_nodes(dag_src):
            if isinstance(node, ast.AugAssign):
                issues.append(f"L{node.lineno}: 出现原地运算 {ast.unparse(node)}")
                continue
            if isinstance(node, ast.Assign):
                if len(node.targets) != 1 or not isinstance(node.targets[0], ast.Name):
                    target = ast.unparse(node.targets[0]) if node.targets else "空"
                    issues.append(f"L{node.lineno}: 赋值目标非单一 Name（{target}）")
                    continue
                name = node.targets[0].id
                if name in seen:
                    issues.append(
                        f"L{node.lineno}: 重复定义 {name}（首次 L{seen[name]}）"
                    )
                else:
                    seen[name] = node.lineno
        if issues:
            return False, "; ".join(issues[:5])
        return True, "赋值均为新命名中间量（无原地/重定义/非 Name 目标）"
    except Exception as e:
        return False, f"分析异常: {e}"


# ---------------------------------------------------------------------------
# 越界检查：检测 IR 文件是否出现后续阶段内容
# ---------------------------------------------------------------------------

FORBIDDEN = {
    "funcs": [
        "preprocess",
        "compute_tiling",
        "init_buffer",
        "process",
        "simulate_kernel",
    ],
    "func_prefixes": ["vf_"],
    "classes": ["TilingData"],
    "calls": [
        "mutex_lock",
        "mutex_unlock",
        "sync_all",
        "alloc_mutex_id",
        "release_mutex_id",
    ],
    "const_prefixes": ["PIPE_"],
    "np_calls": ["empty", "zeros"],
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


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("targets", nargs="*", help="算子名或 IR 文件路径")
    parser.add_argument(
        "--operator-run-log", help="当前算子验证的正式运行回执（仅单个 IR）"
    )
    args = parser.parse_args(argv[1:])
    sample_suffix = "_ir_after_dag.py"
    all_names = sorted(
        f
        for f in os.listdir(SAMPLES_DIR)
        if f.endswith(sample_suffix) and not f.endswith("_check.py")
    )

    requested = args.targets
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
    if args.operator_run_log and len(paths) != 1:
        parser.error("--operator-run-log 只适用于单个 IR")

    total_fail = 0
    for path in paths:
        src = read_sample(path)
        syntax_ok, syntax_detail = c_syntax(src)
        if not syntax_ok:
            print(
                f"\n=== {os.path.basename(path)} ===\n  [FAIL] C01 语法解析: {syntax_detail}"
            )
            total_fail += 1
            continue
        dag_src = section(src, "# ---- DAG", None)
        if not dag_src.strip():
            print(
                f"\n=== {os.path.basename(path)} ===\n  [FAIL] C01 语法解析: 缺少非空 DAG 段"
            )
            total_fail += 1
            continue
        nodes = dag_assigns(dag_src)
        check_path = check_path_for(path)

        checks = [
            ("C01 语法解析", c_syntax(src)),
            ("C02 死节点", c_dead(nodes, dag_outputs(dag_src))),
            ("C03 拓扑序", c_topo(nodes)),
            ("C04 常量声明", c_constants(src)),
            ("C05 广播写法通用性", c_broadcast_index(dag_src)),
            (
                "C06 算子特定校验可运行性",
                c_runnable(check_path, ir_path=path, run_log=args.operator_run_log),
            ),
            ("C07 数学入口可执行性", c_entry(path, check_path)),
            ("C08 越界检查", c_no_leak(src)),
            ("C09 每条计算赋值一个数学原语", c_no_chain(dag_src)),
            ("C10 无原地改写（新命名中间量）", c_no_inplace(dag_src)),
        ]

        print(f"\n=== {os.path.basename(path)} ===")
        for cid, (ok, detail) in checks:
            print(f"  [{'PASS' if ok else 'FAIL'}] {cid}: {detail}")
            if not ok:
                total_fail += 1

    print(f"\n汇总：{len(paths)} 个文件，失败校验点 {total_fail} 个")
    return 0 if total_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
