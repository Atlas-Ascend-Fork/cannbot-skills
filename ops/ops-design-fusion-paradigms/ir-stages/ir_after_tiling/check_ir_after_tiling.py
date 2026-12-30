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

"""ir_after_tiling 阶段公共校验器。

拆分后 IR 文件（xxx_ir_after_tiling.py）含 DAG + preprocess + compute_tiling，算子验证文件
（xxx_ir_after_tiling_check.py）含 make_inputs + check。本校验器只做算子无关检查：
语法 / 可运行性（运行验证文件）/ TilingData 结构 / 多核切分均衡 / UB 片数。
"""

import ast
from numbers import Integral
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
from dataclasses import is_dataclass

import numpy as np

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


def load_module(name, path):
    d = os.path.dirname(path)
    if d in sys.path:
        sys.path.remove(d)
    sys.path.insert(0, d)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    previous = sys.modules.get(name)
    sys.modules[name] = mod
    try:
        spec.loader.exec_module(mod)
    except BaseException:
        if previous is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = previous
        raise
    return mod


def check_path_for(ir_path):
    """由 IR 文件路径推导算子验证文件路径。

    约定：`<IR 文件名去 .py> + "_check.py"`（如 xxx_ir_after_tiling.py ->
    xxx_ir_after_tiling_check.py）。若 IR 使用短名（如 ir_after_tiling.py）
    而算子验证文件带算子前缀（如 <op>_ir_after_tiling_check.py），回退为同目录
    唯一匹配 `*_<stem>_check.py`；多匹配视为缺项（不猜）。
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


def replay(ir_path, check_path):
    """从算子夹具重放完整预处理序列及可选的切分参数绑定。"""
    ir_name = os.path.splitext(os.path.basename(ir_path))[0]
    ir_mod = load_module(ir_name, ir_path)
    check_mod = load_module("check_mod", check_path)
    inputs = check_mod.make_inputs()
    pre = ir_mod.preprocess(*inputs)
    if len(pre) < 4:
        raise ValueError("preprocess 返回序列缺少 pattern/merged_shape/stride/dtype")
    bindings = getattr(check_mod, "make_tiling_kwargs", None)
    kwargs = bindings(inputs, pre) if bindings is not None else {}
    td = ir_mod.compute_tiling(*pre, **kwargs)
    return pre, td


# ---------------------------------------------------------------------------
# 校验点
# ---------------------------------------------------------------------------


def upstream_definitions(tree):
    """保留每个具名绑定的全部定义，以识别在后文重新定义上游函数或常量。"""
    definitions = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names = [node.name]
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            names = [t.id for t in targets if isinstance(t, ast.Name)]
        else:
            continue
        for name in names:
            definitions.setdefault(name, []).append(ast.dump(node))
    return definitions


def c_syntax(src, ir_path=None):
    try:
        tree = ast.parse(src)
        if ir_path is None:
            return True, "语法解析通过"
        design = os.path.dirname(os.path.dirname(os.path.abspath(ir_path)))
        if (
            os.path.basename(ir_path) == "ir_after_tiling.py"
            and os.path.basename(design) == "design"
            and os.path.basename(os.path.dirname(design)) == "docs"
        ):
            upstream = read_sample(os.path.join(design, "ir_after_preprocess.py"))
            expected = upstream_definitions(ast.parse(upstream))
            actual = upstream_definitions(tree)
            if "preprocess" not in expected:
                return False, "③正式 IR 缺少 preprocess 定义"
            changed = [name for name in expected if actual.get(name) != expected[name]]
            if changed:
                return False, "③的定义缺失、被改写或重复: " + ", ".join(changed)
            return True, "语法解析通过，③的函数、类及具名赋值与正式 IR 一致"
        return True, "语法解析通过"
    except (OSError, SyntaxError) as e:
        return False, str(e)


def c_runnable(check_path):
    if not os.path.isfile(check_path):
        return False, "缺少算子验证文件（xxx_ir_after_tiling_check.py）"
    try:
        # C02 only checks that the operator file runs; its GateSet receipt belongs
        # to the separate, direct invocation of that file.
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
        return False, f"运行异常: {e}"
    if r.returncode != 0:
        msg = (r.stderr or r.stdout).strip()
        return False, f"退出码 {r.returncode}: {msg}"
    return True, "算子验证文件可直接运行且内部断言通过"


def c_struct(ir_path, check_path):
    try:
        pre, td = replay(ir_path, check_path)
        if not is_dataclass(td):
            return False, f"compute_tiling 返回值不是 dataclass: {type(td)}"
        fields = vars(td)
        if not fields:
            return False, "TilingData 无字段"
        for name, v in fields.items():
            if name == "block_split_axis" or name.startswith("ub_split_axis"):
                if not _valid_axis(v, pre[1]):
                    return False, f"{name}: 切分轴 {v} 越界或不是整数"
            elif _is_integer(v) and v < 0:
                return False, f"字段 {name} 应为非负整数，实际 {v}"
        return True, f"TilingData 为 dataclass（字段 {sorted(fields)}）"
    except Exception as e:
        return False, f"重放/调用异常: {e}"


def _is_integer(value):
    return isinstance(value, Integral) and not isinstance(value, bool)


def _check_balanced(length, count, base, rem):
    if not all(map(_is_integer, (length, count, base, rem))):
        return False, "任务长度、核数和主尾块字段须为整数"
    if length == 0:
        ok = count in (0, 1) and base == rem == 0
    else:
        ok = (
            count > 0 and base > 0 and 0 <= rem < count and count * base + rem == length
        )
    if not ok:
        return (
            False,
            f"均衡切分不能覆盖 {length}：block={count}, base={base}, rem={rem}",
        )
    return True, f"均衡切分覆盖 {length}：block={count}, base={base}, rem={rem}"


def _valid_axis(axis, shape):
    return _is_integer(axis) and -len(shape) <= axis < len(shape)


def _task_axis_length(shape, td):
    axis = getattr(td, "block_split_axis", 0)
    if not _valid_axis(axis, shape):
        raise ValueError(f"多核切分轴 {axis} 越界或不是整数")
    return shape[axis]


def c_balance(ir_path, check_path):
    try:
        pre, td = replay(ir_path, check_path)
        pattern, shape = pre[:2]
        fields = vars(td)
        if {"base", "rem"} & fields.keys():
            if not {"block_dim", "base", "rem"} <= fields.keys():
                return False, "均衡切分的 block_dim/base/rem 字段未完整声明"
            return _check_balanced(
                _task_axis_length(shape, td), td.block_dim, td.base, td.rem
            )
        if {"block_split_a", "block_split_r"} <= fields.keys() and pattern.count(
            "A"
        ) == pattern.count("R") == 1:
            if not {"block_dim", "base_a", "rem_a", "base_r", "rem_r"} <= fields.keys():
                return False, "A/R 均衡切分字段未完整声明"
            if (
                not _is_integer(td.block_dim)
                or td.block_dim != td.block_split_a * td.block_split_r
            ):
                return False, "block_dim 与 A/R 分核因子乘积不一致"
            for label in ("a", "r"):
                ok, detail = _check_balanced(
                    shape[pattern.index(label.upper())],
                    fields["block_split_" + label],
                    fields["base_" + label],
                    fields["rem_" + label],
                )
                if not ok:
                    return False, f"{label.upper()} 轴：{detail}"
            return True, "A/R 均衡分区覆盖完整"
        return None, "非通用任务坐标，按 C02 的算子验证核对分区"
    except Exception as e:
        return False, f"调用异常: {e}"


def _check_ub_outer(label, length, inner, outer):
    if not all(map(_is_integer, (length, inner, outer))) or length < 0 or inner <= 0:
        return False, f"{label}: 长度与片数须为整数，ub_inner 须为正"
    expected = (length + inner - 1) // inner
    if outer != expected:
        return (
            False,
            f"{label}: ub_outer {outer} != ceil({length}/{inner}) = {expected}",
        )
    return True, f"{label}: UB 片数为 {expected}"


def c_ub_outer(ir_path, check_path):
    try:
        pre, td = replay(ir_path, check_path)
        merged_shape = pre[1]
        pattern = pre[0]
        fields = vars(td)
        checked = 0
        for name in sorted(fields):
            if not name.startswith("ub_split_axis"):
                continue
            suffix = name.removeprefix("ub_split_axis")
            if not {"ub_inner" + suffix, "ub_outer" + suffix} <= fields.keys():
                return False, f"{name}: 缺少配套的 ub_inner 或 ub_outer"
            axis = fields[name]
            if not _valid_axis(axis, merged_shape):
                return False, f"{name}: 切分轴 {axis} 越界或不是整数"
            length = merged_shape[axis]
            if suffix in ("_a", "_r") and pattern.count(suffix[-1].upper()) == 1:
                label = suffix[-1].upper()
                if pattern[axis % len(merged_shape)] != label:
                    return False, f"{name}: 轴 {axis} 与唯一的 {label} 轴不一致"
                if {"base" + suffix, "rem" + suffix} <= fields.keys():
                    base, rem = fields["base" + suffix], fields["rem" + suffix]
                    if not all(map(_is_integer, (base, rem))) or min(base, rem) < 0:
                        return False, f"{name}: 基础量和余量须为非负整数"
                    length = base + int(rem > 0)
            ok, message = _check_ub_outer(
                name, length, fields["ub_inner" + suffix], fields["ub_outer" + suffix]
            )
            if not ok:
                return False, message
            checked += 1
        if checked == 0:
            return None, "非通用 UB 切分字段，按 C02 的算子验证核对片数"
        return True, f"UB 片数校验通过（{checked} 个切分轴）"
    except Exception as e:
        return False, f"调用异常: {e}"


# ---------------------------------------------------------------------------
# 越界检查：检测 IR 文件是否出现后续阶段内容
# ---------------------------------------------------------------------------

FORBIDDEN = {
    "funcs": ["init_buffer", "process", "simulate_kernel"],
    "func_prefixes": ["vf_"],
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
    sample_suffix = "_ir_after_tiling.py"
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

        checks = [
            ("C01 语法与上游承接", c_syntax(src, path)),
            ("C02 算子特定校验可运行性", c_runnable(check_path)),
            ("C03 TilingData 结构", c_struct(path, check_path)),
            ("C04 多核切分均衡", c_balance(path, check_path)),
            ("C05 UB 片数", c_ub_outer(path, check_path)),
            ("C06 越界检查", c_no_leak(src)),
        ]

        print(f"\n=== {os.path.basename(path)} ===")
        for cid, (ok, detail) in checks:
            if ok is None:
                print(f"  [N/A] {cid}: {detail}")
                total_na += 1
            else:
                print(f"  [{'PASS' if ok else 'FAIL'}] {cid}: {detail}")
                if not ok:
                    total_fail += 1

    print(
        f"\n汇总：{len(paths)} 个文件，失败校验点 {total_fail} 个，不适用 {total_na} 个"
    )
    return 0 if total_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
