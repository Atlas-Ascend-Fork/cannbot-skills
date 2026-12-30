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

"""ir_after_preprocess 阶段公共校验器。

拆分后 IR 文件（xxx_ir_after_preprocess.py）含 DAG + preprocess，算子验证文件
（xxx_ir_after_preprocess_check.py）含 make_inputs + check。本校验器只做算子无关检查：
语法 / 可运行性（运行验证文件）/ 预处理产物结构 / pattern 合法性 / stride 一致性。
"""

import ast
import importlib.util
from importlib.machinery import SourceFileLoader
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SAMPLES_DIR = os.path.join(HERE, "samples")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "common"))
from check_process import operator_check_env
from fusion_plugin import skill_root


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


class _CurrentSourceLoader(SourceFileLoader):
    """每次校验都读取当前源码，避免同名同大小的快速改写命中旧字节码。"""

    def get_code(self, fullname):
        path = self.get_filename(fullname)
        return self.source_to_code(self.get_data(path), path)


def load_module(name, path):
    d = os.path.dirname(path)
    if d not in sys.path:
        sys.path.insert(0, d)
    loader = _CurrentSourceLoader(name, os.fspath(path))
    spec = importlib.util.spec_from_file_location(name, path, loader=loader)
    mod = importlib.util.module_from_spec(spec)
    missing = object()
    previous = sys.modules.get(name, missing)
    sys.modules[name] = mod
    try:
        loader.exec_module(mod)
    except BaseException:
        if previous is missing:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = previous
        raise
    return mod


def check_path_for(ir_path):
    """由 IR 文件路径推导算子验证文件路径。

    约定：`<IR 文件名去 .py> + "_check.py"`（如 xxx_ir_after_preprocess.py ->
    xxx_ir_after_preprocess_check.py）。若 IR 使用短名（如 ir_after_preprocess.py）
    而算子验证文件带算子前缀（如 <op>_ir_after_preprocess_check.py），回退为同目录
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
    """import IR（preprocess）+ 验证文件（make_inputs），返回 preprocess 产物四元组。"""
    ir_mod = load_module("ir_mod", ir_path)
    check_mod = load_module("check_mod", check_path)
    return ir_mod.preprocess(*check_mod.make_inputs())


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
        return False, "缺少算子验证文件（xxx_ir_after_preprocess_check.py）"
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


def c_struct(ir_path, check_path):
    try:
        prod = replay(ir_path, check_path)
        if not isinstance(prod, (tuple, list)) or len(prod) < 4:
            return False, (
                "preprocess 应返回至少 4 项的序列（首四：pattern/merged_shape/stride/dtype），"
                f"实际 {type(prod).__name__} len={len(prod) if isinstance(prod, (tuple, list)) else '-'}"
            )
        pattern, merged_shape, stride, dtype = prod[0], prod[1], prod[2], prod[3]
        if not isinstance(pattern, str):
            return False, f"pattern 应为 str，实际 {type(pattern).__name__}"
        if not isinstance(merged_shape, (tuple, list)) or not all(
            isinstance(d, int) for d in merged_shape
        ):
            return False, f"merged_shape 应为整数序列，实际 {merged_shape!r}"
        if not isinstance(stride, (tuple, list)) or not all(
            isinstance(d, int) for d in stride
        ):
            return False, f"stride 应为整数序列，实际 {stride!r}"
        if isinstance(dtype, str):
            sys.path.insert(0, str(skill_root() / "resources"))
            try:
                from dtype_support import dtype_bits
            finally:
                sys.path.pop(0)
            dtype_bits(
                dtype
            )  # Canonical names also work without optional dtype packages.
        elif not isinstance(dtype, np.dtype):
            return (
                False,
                f"dtype 应为 np.dtype 或受支持的 spec 规范名字符串，实际 {type(dtype).__name__}",
            )
        extra = len(prod) - 4
        return (
            True,
            f"preprocess 返回序列类型合法（首四为 pattern/merged_shape/stride/dtype，扩展 {extra} 项）",
        )
    except Exception as e:
        return False, f"重放/调用异常: {e}"


def c_pattern(ir_path, check_path):
    try:
        prod = replay(ir_path, check_path)
        pattern, merged_shape = prod[0], prod[1]
        if len(pattern) != len(merged_shape):
            return (
                False,
                f"pattern 长度 {len(pattern)} != merged_shape 长度 {len(merged_shape)}",
            )
        legal = set("ARB")
        bad = sorted({c for c in pattern if c not in legal})
        if bad:
            return False, f"pattern 含非法字符 {bad}（合法集 {sorted(legal)}）"
        return True, f"pattern 长度一致且字符合法（{pattern}）"
    except Exception as e:
        return False, f"调用异常: {e}"


def c_stride(ir_path, check_path):
    try:
        ir_mod = load_module("ir_mod", ir_path)
        check_mod = load_module("check_mod", check_path)
        inputs = check_mod.make_inputs()
        _, merged_shape, stride, *_ = ir_mod.preprocess(*inputs)
        layout_reference = getattr(check_mod, "expected_stride", None)
        if layout_reference is None:
            expected = [1] * len(merged_shape)
            for i in range(len(merged_shape) - 2, -1, -1):
                expected[i] = expected[i + 1] * merged_shape[i + 1]
        else:
            expected = layout_reference(*inputs)
        expected = tuple(expected)
        if len(expected) != len(merged_shape) or tuple(stride) != expected:
            return False, f"stride {tuple(stride)} != 声明布局的参考步长 {expected}"
        return True, f"stride 与声明布局一致（{expected}）"
    except Exception as e:
        return False, f"调用异常: {e}"


# ---------------------------------------------------------------------------
# 越界检查：检测 IR 文件是否出现后续阶段内容
# ---------------------------------------------------------------------------

FORBIDDEN = {
    "funcs": ["compute_tiling", "init_buffer", "process", "simulate_kernel"],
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
    sample_suffix = "_ir_after_preprocess.py"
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
    for path in paths:
        src = read_sample(path)
        check_path = check_path_for(path)

        checks = [
            ("C01 语法解析", c_syntax(src)),
            ("C02 算子特定校验可运行性", c_runnable(check_path)),
            ("C03 预处理产物结构", c_struct(path, check_path)),
            ("C04 pattern 合法性", c_pattern(path, check_path)),
            ("C05 stride 一致性", c_stride(path, check_path)),
            ("C06 越界检查", c_no_leak(src)),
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
