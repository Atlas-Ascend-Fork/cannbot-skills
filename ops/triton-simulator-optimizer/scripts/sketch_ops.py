#!/usr/bin/env python3
# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------
"""A3-A4：草图冗余、变量流量、理论模型与峰值缺口。"""

from collections import defaultdict
from collections import deque
import argparse
import ast
import csv
import glob
import importlib.util
import json
import math
import operator as _opmod
import os
import re
import statistics as st
import subprocess
import sys

# ===== expr_whitelist =====
"""白名单表达式求值（triton-simulator-optimizer 分析层 A3/A4 共享件）。

kernel_sketch.json 的 exprs 只允许：数字、符号、+ - * / //、一元负号、cdiv(a,b)。
其余语法一律拒绝（ValueError）。AST 递归求值，不做动态表达式执行，无注入面。

历史：peak_gap_table / resource_audit 曾是正则加动态求值实现（会漏放 ** 和 %），
pipe_time_model 是 AST 实现——三份重复已收口至本模块（AST 口径为准，
** 与 % 本就不在文档化白名单内，统一后拒绝）。

仅依赖 Python 标准库。
"""

_BINOPS = {
    ast.Add: _opmod.add,
    ast.Sub: _opmod.sub,
    ast.Mult: _opmod.mul,
    ast.Div: _opmod.truediv,
    ast.FloorDiv: _opmod.floordiv,
}


def _ev(node, env):
    if isinstance(node, ast.Expression):
        return _ev(node.body, env)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.Name):
        if node.id not in env:
            raise ValueError(f"未知符号 {node.id}")
        return env[node.id]
    if isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
        # 统一 float 语义：int/float 混合时 int.__add__(float) 会返回 NotImplemented
        # （不抛错、以值传播），必须先把两操作数都收敛为 float
        a, b = float(_ev(node.left, env)), float(_ev(node.right, env))
        return _BINOPS[type(node.op)](a, b)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -float(_ev(node.operand, env))
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "cdiv"
        and len(node.args) == 2
        and not node.keywords
    ):
        x, y = float(_ev(node.args[0], env)), float(_ev(node.args[1], env))
        return float(-(-x // y))
    raise ValueError(f"不允许的语法: {ast.dump(node)[:80]}")


def eval_expr(expr, env):
    """白名单表达式求值 → float。env: {符号名: 数值}。越界抛 ValueError。"""
    return float(_ev(ast.parse(str(expr).strip(), mode="eval"), env))


# ===== ttir_traffic =====
"""TTIR 流量解析唯一实现：张量/标量 load/store、根入参与嵌套循环。

供 variable_traffic_account.py（变量×次数归账）和 pipe_time_model.py
（草图交叉对账）共用。只解析机械结构，不推断算子语义。
"""

DT_BYTES = {
    "i1": 1,
    "i8": 1,
    "u8": 1,
    "i16": 2,
    "u16": 2,
    "bf16": 2,
    "f16": 2,
    "fp16": 2,
    "i32": 4,
    "u32": 4,
    "f32": 4,
    "fp32": 4,
    "i64": 8,
    "u64": 8,
    "f64": 8,
    "fp64": 8,
}
FOR_PAT = re.compile(r"scf\.for\s+%[\w.]+\s*=\s*(\S+)\s+to\s+(\S+)\s+step\s+(\S+)")
CONST_PAT = re.compile(r"%c(-?\d+)_i\d+")
LOC_PAT = re.compile(r'loc\("([^"]+)"')
FUNC_PAT = re.compile(
    r"(?m)^\s*(?:func|tt|llvm)\.func\s+(?:(?:public|private)\s+)?@([\w$]+)"
)


class FunctionLines(list):
    """函数文本行及原文件行偏移，保证证据行号可回到原始 MLIR。"""

    def __init__(self, values, line_offset=0):
        super().__init__(values)
        self.line_offset = line_offset


def split_functions(text):
    """按 func.func / tt.func / llvm.func 切分；首函数保留前部 #loc 定义。"""
    matches = list(FUNC_PAT.finditer(text))
    if not matches:
        return {"kernel": FunctionLines(text.splitlines())} if text.strip() else {}
    functions = {}
    for index, match in enumerate(matches):
        start = 0 if index == 0 else match.start()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        functions[match.group(1)] = FunctionLines(
            text[start:end].splitlines(), text.count("\n", 0, start)
        )
    return functions


def build_defs(lines):
    defs = {}
    for index, line in enumerate(lines):
        match = re.match(r"\s+(%[\w.]+)\s*=", line)
        if match:
            defs[match.group(1)] = index
    return defs


def function_params(lines):
    """返回函数全部具名指针参数；括号配平兼容参数后的 loc(...) 属性。"""
    text = "\n".join(lines)
    match = re.search(
        r"(?:tt|func|llvm)\.func\s+(?:(?:public|private)\s+)?@[\w$]+\s*\(", text
    )
    if not match:
        return set()
    start = match.end()
    depth, in_string, escaped, end = 1, False, False, None
    for index in range(start, len(text)):
        char = text[index]
        if escaped:
            escaped = False
            continue
        if char == "\\" and in_string:
            escaped = True
            continue
        if char == '"':
            in_string = not in_string
        elif not in_string and char == "(":
            depth += 1
        elif not in_string and char == ")":
            depth -= 1
            if depth == 0:
                end = index
                break
    if end is None:
        return set()
    signature = text[start:end]
    return {
        "%" + name
        for name in re.findall(
            r"%([\w.]+)\s*:\s*(?:!tt\.ptr|tensor<[^=]*?!tt\.ptr)", signature
        )
    }


def trace_root(defs, lines, ssa, params=None):
    """沿 SSA def-use 链广度回溯根指针对象，支持 %argN 与具名参数。"""
    params = params or set()
    queue = deque([ssa])
    seen = set()
    while queue and len(seen) < 256:
        current = queue.popleft()
        if current in seen:
            continue
        seen.add(current)
        if current in params or re.fullmatch(r"%arg\d+", current):
            return current
        definition = defs.get(current)
        if definition is None:
            continue
        rhs = lines[definition].split("=", 1)[-1]
        for ref in re.findall(r"%[\w.]+", rhs):
            if ref != current:
                queue.append(ref)
    return None


def parse_transfer_sites(lines):
    """解析 tt.load/tt.store，覆盖指针张量、块指针结果张量和标量指针。"""
    sites = []
    for index, line in enumerate(lines):
        match = re.search(r"\btt\.(load|store)\s+(%[\w.]+)(.*)", line)
        if not match:
            continue
        direction = "读" if match.group(1) == "load" else "写"
        pointer, rest = match.group(2), match.group(3)
        dims = dtype = None
        typed = re.search(r"tensor<((?:\d+x)+)!tt\.ptr<(\w+)>", rest)
        if typed:
            dims, dtype = typed.group(1), typed.group(2)
        else:
            typed = re.search(r"tensor<((?:\d+x)+)(\w+)>", rest)
            if typed:
                dims, dtype = typed.group(1), typed.group(2)
            else:
                scalar = re.search(r"!tt\.ptr<(\w+)>", rest)
                if scalar:
                    dims, dtype = "", scalar.group(1)
        if dtype is None:
            continue
        item_bytes = DT_BYTES.get(dtype, 0)
        volume = item_bytes
        for dim in [int(x) for x in dims.rstrip("x").split("x") if x]:
            volume *= dim
        sites.append(
            {
                "line_index": index,
                "pointer": pointer,
                "bytes": volume,
                "dtype": dtype,
                "direction": direction,
                "access_kind": "标量" if dims == "" else "张量",
            }
        )
    return sites


def build_loops(lines):
    """扫描 scf.for，返回 (start, end, lb, ub, step)，end 由花括号配平。"""
    loops, stack = [], []
    depth = 0
    for index, line in enumerate(lines):
        opens, closes = line.count("{"), line.count("}")
        match = FOR_PAT.search(line)
        if match:
            stack.append(
                {
                    "start": index,
                    "lb": match.group(1),
                    "ub": match.group(2),
                    "step": match.group(3),
                    "depth": depth + (1 if opens else 0),
                }
            )
        depth += opens - closes
        while stack and depth < stack[-1]["depth"]:
            loop = stack.pop()
            loops.append((loop["start"], index, loop["lb"], loop["ub"], loop["step"]))
    while stack:
        loop = stack.pop()
        loops.append(
            (loop["start"], len(lines) - 1, loop["lb"], loop["ub"], loop["step"])
        )
    return loops


def _num(value):
    match = CONST_PAT.fullmatch(value)
    return int(match.group(1)) if match else None


def trip_of(value, defs, lines):
    """循环界 → (数值, 符号名)；动态界优先取 def 行 loc 名。"""
    number = _num(value)
    if number is not None:
        return number, None
    definition = defs.get(value)
    if definition is not None:
        constant = re.search(r"arith\.constant\s+(-?\d+)", lines[definition])
        if constant:
            return int(constant.group(1)), None
        loc = LOC_PAT.search(lines[definition])
        if loc:
            return None, loc.group(1)
    return None, re.sub(r"_\d+$", "", value.lstrip("%"))


def _conditional_ranges(lines):
    ranges, stack = [], []
    depth = 0
    for index, line in enumerate(lines):
        opens, closes = line.count("{"), line.count("}")
        if re.search(r"scf\.if\b", line):
            stack.append({"start": index, "depth": depth + (1 if opens else 0)})
        depth += opens - closes
        while stack and depth < stack[-1]["depth"]:
            item = stack.pop()
            ranges.append((item["start"], index))
    return ranges


def account_ttir(lines, symbols):
    """逐站点计算 变量字节×循环次数；最外层任务循环跨核只计总任务数。"""
    defs, loops = build_defs(lines), build_loops(lines)
    params = function_params(lines)
    conditionals = _conditional_ranges(lines)
    rows, unresolved = [], 0
    outer = min(loops, key=lambda item: item[0]) if loops else None
    for site in parse_transfer_sites(lines):
        index, pointer = site["line_index"], site["pointer"]
        root = trace_root(defs, lines, pointer, params) or "?未解析"
        factors, trip_symbols = [], []
        containing = [loop for loop in loops if loop[0] <= index <= loop[1]]
        for start, end, lower, upper, step in containing:
            upper_value, upper_symbol = trip_of(upper, defs, lines)
            lower_value, lower_symbol = trip_of(lower, defs, lines)
            step_value, step_symbol = trip_of(step, defs, lines)
            upper_name = upper_symbol or upper.lstrip("%")
            lower_name = lower_symbol or lower.lstrip("%")
            step_name = step_symbol or step.lstrip("%")

            def resolved(value, name):
                if value is not None:
                    return float(value)
                return float(symbols[name]) if name in symbols else None

            upper_resolved = resolved(upper_value, upper_name)
            lower_resolved = resolved(lower_value, lower_name)
            step_resolved = resolved(step_value, step_name)
            is_outer = outer is not None and (start, end) == (outer[0], outer[1])
            # 最外层 task = pid .. total_tasks step programs：所有 program 合计
            # total_tasks，因此步长不再次乘入；其余循环必须同时结算上下界和 step。
            required = (
                ("upper", upper_resolved, upper_name),
                ("lower", lower_resolved, lower_name),
            )
            if not is_outer:
                required += (("step", step_resolved, step_name),)
            missing = [name for _label, value, name in required if value is None]
            if missing:
                trip_symbols.extend(
                    name for name in missing if name not in trip_symbols
                )
                continue
            if is_outer:
                factors.append(max(0.0, upper_resolved - lower_resolved))
                continue
            if step_resolved <= 0:
                raise ValueError(f"scf.for step 必须为正数，实际为 {step_resolved}")
            factors.append(
                float(
                    max(0, math.ceil((upper_resolved - lower_resolved) / step_resolved))
                )
            )
        count = 1.0
        if not trip_symbols:
            for factor in factors:
                count *= factor
            volume_mb = site["bytes"] * count / 1e6
        else:
            count = None
            volume_mb = None
        if root == "?未解析" or site["bytes"] == 0:
            unresolved += 1
        rows.append(
            {
                "root": root,
                "direction": site["direction"],
                "bytes": site["bytes"],
                "dtype": site["dtype"],
                "access_kind": site["access_kind"],
                "line": getattr(lines, "line_offset", 0) + index + 1,
                "conditional": any(
                    start <= index <= end for start, end in conditionals
                ),
                "loop_depth": len(containing),
                "trip_factors": factors,
                "trip_symbols": trip_symbols,
                "count": count,
                "volume_mb": round(volume_mb, 6) if volume_mb is not None else None,
            }
        )
    return rows, unresolved


def loop_traffic(lines):
    """按嵌套层级拆字节：循环外 / 仅外层 / 内层，供理论模型避免错乘 NT。"""
    loops = build_loops(lines)
    out = {}
    for direction, op in (("读", "tt.load"), ("写", "tt.store")):
        key = op.replace(".", "_")
        for region in ("pre_loop", "outer_loop", "nested_loop"):
            out[f"{region}_{key}"] = 0
            out[f"{region}_{key}_det"] = []
        for site in parse_transfer_sites(lines):
            if site["direction"] != direction:
                continue
            depth = sum(
                1 for start, end, *_ in loops if start <= site["line_index"] <= end
            )
            region = (
                "pre_loop"
                if depth == 0
                else ("outer_loop" if depth == 1 else "nested_loop")
            )
            out[f"{region}_{key}"] += site["bytes"]
            source_line = getattr(lines, "line_offset", 0) + site["line_index"] + 1
            out[f"{region}_{key}_det"].append(
                f"{op} {site['dtype']}={site['bytes']}B L{source_line} depth={depth}"
            )
    return out


# ===== resource_audit =====
"""双资源审计脚本（搬运×计算，量×速度）：一套采集 → 四象限证据 + 报告骨架。

通用性约定：
  - 只依赖 CSV 原始列 + last_pass.mlir 通用结构（func.call/memref/affine），不预设算子
  - MMA 计算量换算用 FLOP = 2×sqrt(A×B×C)（三个操作数 cast 元素数），无分形布局歧义，零算子知识
  - 峰值/带宽分母自动调用同级 chip_spec.py（探测 SOC）；失败则标注"分母缺失"，禁止编造
  - 变量命名、语义理论量、冗余"为什么"属算子知识 → 输出【分析者填写】占位，脚本不下结论

用法:
  python3 profiling.py sketch audit --csv-dir <含5张CSV的OPPROF目录> --kernel <kernel> --case <case>
      [--mlir <last_pass.mlir>] [--hints hints.json] [--out report.md] [--json out.json]
  hints.json 可选字段: semantic_read_mb/semantic_write_mb（语义理论量）,
      arg_names {...}, nt(迭代数), field_unit_mb(datas 字段→MB 乘子, 默认 0.001 = KB)
  未知字段直接报错；programs 从 ArithmeticUtilization.csv 的 AIC 行数推导，不作为 hints 输入。

仅标准库。
"""

HERE = os.path.dirname(os.path.abspath(__file__))
LINE_BYTES = 128  # 缓存行


def safe_eval(expr, symbols):
    """白名单表达式求值：数字/符号/四则/cdiv（口径收口 expr_whitelist）。"""
    return eval_expr(expr, symbols)


def md5_prefix_match(expected, actual):
    """安全比较 10–32 位十六进制 MD5；长值必须与短值前缀一致。"""
    if not isinstance(expected, str) or not isinstance(actual, str):
        return False
    expected, actual = expected.lower(), actual.lower()
    valid = re.compile(r"[0-9a-f]{10,32}")
    if not valid.fullmatch(expected) or not valid.fullmatch(actual):
        return False
    return expected.startswith(actual) or actual.startswith(expected)


def audit_identity_error(audit, kernel, case, expected_md5):
    """返回禁止消费 audit 的身份原因；全部匹配时返回 None。"""
    reasons = []
    if not isinstance(audit, dict):
        return "audit 顶层不是对象"
    if not kernel:
        reasons.append("调用方缺目标 kernel")
    elif not audit.get("kernel"):
        reasons.append("audit 缺 kernel（旧格式不能安全消费）")
    elif audit.get("kernel") != kernel:
        reasons.append(f"audit kernel={audit.get('kernel')!r} 与目标 {kernel!r} 不一致")
    if not case:
        reasons.append("调用方未传 --case，禁止消费 audit")
    elif not audit.get("case"):
        reasons.append("audit 缺 case（旧格式不能安全消费）")
    elif audit.get("case") != case:
        reasons.append(f"audit case={audit.get('case')!r} 与目标 {case!r} 不一致")
    if not expected_md5:
        reasons.append("sketch 缺 code_md5_prefix 且未传 --expect-md5")
    actual_md5 = audit.get("code_md5_prefix") or audit.get("code_md5")
    if not actual_md5:
        reasons.append(
            "audit 缺代码指纹 code_md5_prefix/code_md5（旧格式不能安全消费）"
        )
    elif expected_md5 and not md5_prefix_match(expected_md5, actual_md5):
        reasons.append("audit 代码指纹与目标代码不一致或格式无效")
    return "；".join(reasons) if reasons else None


def validated_model_time(workload, rate, label):
    """理论模型只允许有限非负工作量、有限正速率及有限正的可实现时长。"""
    try:
        workload, rate = float(workload), float(rate)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} 缺有效理论速率或工作量") from exc
    if not math.isfinite(workload) or workload < 0:
        raise ValueError(f"{label} 工作量必须为有限非负数，实际为 {workload}")
    if not math.isfinite(rate) or rate <= 0:
        raise ValueError(f"{label} 理论速率必须为有限正数，实际为 {rate}")
    time_us = workload / rate * 1e6
    if not math.isfinite(time_us) or (workload > 0 and time_us <= 0):
        raise ValueError(f"{label} 理论时间无效: {time_us}")
    return time_us


def load_csv(d, name):
    p = os.path.join(d, name)
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def fnum(rows, col, pred=None):
    vs = [float(r[col]) for r in rows if r.get(col) not in (None, "", "NA")]
    return (st.mean(vs), sum(vs)) if vs else (None, None)


def infer_nt(hints, instr_mean, n_sites):
    """NT 推断（唯一口径）：hints.nt 优先；缺省 = 指令数/核 ÷ MMA 调用点数。"""
    return hints.get("nt") or (
        round(instr_mean / n_sites) if (instr_mean and n_sites) else None
    )


def rows_by(rows):
    cube = [r for r in rows if r.get("sub_block_id") == "cube0"]
    vec = [r for r in rows if (r.get("sub_block_id") or "").startswith("vector")]
    return cube, vec


def split_funcs(text):
    """切分 func/tt/llvm 函数；无函数标记时保留整文件，避免空集合崩溃。"""
    return split_functions(text)


def mm_sites(lines):
    """MMA 调用点：返回 (行号, [三个操作数 cast 行]) —— 向上最近 6 行内的 cbuf/cc cast。"""
    out = []
    pat = re.compile(r"func\.call @(\w*mma\w*)\s*\(")
    cast = re.compile(
        r"memref\.cast\s+%(\w+)\s*:\s*memref<([\dx?]+)x(f32|bf16|f16)?[^>]*address_space<(cbuf|cc)>"
    )
    for j, line in enumerate(lines):
        m = pat.search(line)
        if not m:
            continue
        shapes = []
        for k in range(max(0, j - 8), j):
            cm = cast.search(lines[k])
            if cm:
                dim = re.findall(r"\d+", cm.group(2))
                shapes.append((cm.group(4), eval_safe(dim)))
        if len(shapes) >= 3:
            out.append((j, m.group(1), shapes[-3:]))
    return out


def eval_safe(dims):
    n = 1
    for d in dims:
        n *= int(d)
    return n


def transfer_sites(lines):
    """搬运调用点几何（与逐变量归账同口径：gm 侧行走 + min 侧缓冲下界）。"""
    out = []
    pat = re.compile(
        r"func\.call @(\w*(?:nd2nz|nz2nd|load_gm_to_ubuf|store_ubuf_to_gm|fixpipe)\w*)\s*\(([^)]*)\)"
    )
    defs = {}
    for j, line in enumerate(lines):
        m = re.match(r"\s+(%[\w]+)\s*=", line)
        if m:
            defs[m.group(1)] = j
    for j, line in enumerate(lines):
        m = pat.search(line)
        if not m:
            continue
        name, args = m.group(1), [x.strip() for x in m.group(2).split(",")]
        gi = 0 if ("load" in name or "nd2nz" in name) else 1
        if gi >= len(args):
            continue
        shape = walk_shape(defs, lines, args[gi], "gm")
        other = args[1 - gi] if len(args) > 1 else None
        shape_ob = walk_shape(defs, lines, other, "ub") if other else None
        job, row = shape if shape else (None, None)
        if shape and shape_ob and shape_ob[0] < shape[0]:
            job = shape_ob[0]
        out.append((j, name, (job, row) if job else None))
    return out


def prod(xs):
    n = 1
    for x in xs:
        n *= x
    return n


def trace_arg(defs, lines, ssa, hops=40):
    """沿 def 链上溯第一个 %argN（根入参）。"""
    cur = ssa
    for _ in range(hops):
        if re.match(r"%arg\d+$", cur):
            return cur
        d = defs.get(cur)
        if d is None:
            return None
        refs = [r for r in re.findall(r"%[\w]+", lines[d]) if r != cur]
        hit = [r for r in refs if re.match(r"%arg\d+$", r)]
        if hit:
            return hit[0]
        if not refs:
            return None
        cur = refs[0]
    return None


def walk_shape(defs, lines, ssa, space, hops=12):
    """沿 def 链找 space 侧静态形状，返回 (字节数, 行连续段字节) 或 None。"""

    def dt_of(line):
        return (
            2.0
            if re.search(r"bf16|f16", line)
            else (4.0 if re.search(r"f32|float", line) else 2.0)
        )

    cur = ssa
    for _ in range(hops):
        d = defs.get(cur)
        if d is None:
            return None
        dl = lines[d]
        sz = re.search(r"sizes:\s*\[([\d?, ]+)\]", dl)
        if sz and "reinterpret_cast" in dl:
            dims = [int(x) for x in re.findall(r"\d+", sz.group(1))]
            if not dims:
                return None
            return (
                prod(dims) * dt_of(dl),
                (dims[-2] if len(dims) >= 2 else prod(dims)) * dt_of(dl),
            )

        def dims_of(body):
            b = re.sub(r"bf16|f16|f32|i32|i8|float|strided.*", "", body)
            ds = [int(x) for x in re.findall(r"\d+", b)]
            if ds and "?" not in b:
                return (
                    prod(ds) * dt_of(dl),
                    (ds[-2] if len(ds) >= 2 else prod(ds)) * dt_of(dl),
                )
            return None

        if re.search(r"memref\.(cast|view)\s", dl) and f"address_space<{space}>" in dl:
            parts = dl.split(" to ", 1)
            if len(parts) == 2:
                got = dims_of(parts[1])  # 仅 TO 侧（源侧是行距/别名，不可信）
                if got:
                    return got
        if f"address_space<{space}>" in dl and "pointer_cast" in dl:
            sm = re.search(r"memref<([^>]+)>", dl)
            if sm:
                got = dims_of(sm.group(1))
                if got:
                    return got
        refs = [r for r in re.findall(r"%[\w]+", dl) if r != cur]
        if not refs:
            return None
        cur = refs[0]
    return None


def site_traffic(lines, nt, ncore, names=None):
    """逐站点流量归账（机械证据）：每调用点 = job字节 × nt × 核数，按根入参聚合。

    IR 流量解析分工：本函数 = last_pass func.call 几何（--ir-accounting 深钻）；
    ttir 层 GM 总量 = pipe_time_model.ir_traffic；「变量大小×trip 次数」 =
    variable_traffic_account.py。三者输入层级不同，勿互换。
    """
    pat = re.compile(
        r"func\.call @(\w*(?:nd2nz|nz2nd|load_gm_to_ubuf|store_ubuf_to_gm|fixpipe)\w*)\s*\(([^)]*)\)"
    )
    defs = {}
    for j, line in enumerate(lines):
        m = re.match(r"\s+(%[\w]+)\s*=", line)
        if m:
            defs[m.group(1)] = j

    def dt_of(line):
        return (
            2.0
            if re.search(r"bf16|f16", line)
            else (4.0 if re.search(r"f32|float", line) else 2.0)
        )

    acc, unresolved = {}, 0
    for j, line in enumerate(lines):
        m = pat.search(line)
        if not m:
            continue
        name, args = m.group(1), [x.strip() for x in m.group(2).split(",")]
        gi = 0 if ("load" in name or "nd2nz" in name) else 1
        if gi >= len(args):
            continue
        shape = walk_shape(defs, lines, args[gi], "gm")
        other = args[1 - gi] if len(args) > 1 else None
        shape_ob = walk_shape(defs, lines, other, "ub") if other else None
        job, row = shape if shape else (None, None)
        if shape and shape_ob and shape_ob[0] < shape[0]:
            job = shape_ob[0]  # 量取 min 侧缓冲下界（子核切分安全）
        # 行连续段恒取 gm 侧布局（min 侧行距不代表 gm 访存连续性）
        if not job:
            unresolved += 1
            continue
        root = trace_arg(defs, lines, args[gi]) or "?未解析"
        key = (root, (names or {}).get(root, ""), name.split("_")[0])
        acc.setdefault(key, []).append(job)
    rows = [
        (k[0], k[1], k[2], sum(v) / 1e6 * nt * ncore, st.mean(v) / 1024, len(v))
        for k, v in sorted(acc.items(), key=lambda kv: -sum(kv[1]))
    ]
    return rows, unresolved


def vec_issue_density(lines, nt, freq_hz, busy_us):
    """发射密度机械估算：aiv 内 v* 调用附近 ub 静态元素数 × nt ÷ 128 lane ÷ 忙时周期。"""
    pat = re.compile(r"func\.call @(v\w+)\s*\(([^)]*)\)")
    defs = {}
    for j, line in enumerate(lines):
        m = re.match(r"\s+(%[\w]+)\s*=", line)
        if m:
            defs[m.group(1)] = j
    total_el = 0
    for j, line in enumerate(lines):
        m = pat.search(line)
        if not m:
            continue
        els = [walk_shape(defs, lines, x.strip(), "ub") for x in m.group(2).split(",")]
        els = [e[0] for e in els if e]
        if els:
            total_el += min(els)  # 每调用点按最小侧元素数计一次
    busy_cyc = busy_us * 1e-6 * freq_hz
    issue_cyc = total_el * nt / 128.0
    return total_el, issue_cyc, (issue_cyc / busy_cyc * 100 if busy_cyc else None)


def resource_audit_main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv-dir", required=True)
    ap.add_argument(
        "--kernel",
        required=True,
        help="kernel 名（必要产物标识，写入报告头与 manifest 字段）",
    )
    ap.add_argument("--case", required=True, help="case 标识（如 c1；必要产物标识）")
    ap.add_argument(
        "--code-md5",
        default="",
        help="本轮实际代码 MD5（10–32 位十六进制），写入 audit 供 peak-gap 对拍",
    )
    ap.add_argument("--mlir", default="")
    ap.add_argument("--hints", default="")
    ap.add_argument(
        "--sketch",
        default="",
        help="kernel_sketch.json——草图量对账（默认闭合口径）：表达式各项即"
        "「变量大小×搬运次数」，白名单求值后与 Memory.csv 通道实测核对",
    )
    ap.add_argument(
        "--symbols",
        default="{}",
        help="sketch 表达式符号值 JSON（与 peak_gap_table 同源）",
    )
    ap.add_argument(
        "--ir-accounting",
        action="store_true",
        help="可选深钻：IR 站点几何归账（func.call 形状外推，默认关闭——"
        "闭合判定以草图量对账为准，IR 归账只做未闭合时的下钻证据）",
    )
    ap.add_argument("--out", default="")
    ap.add_argument(
        "--emit-sketch-draft",
        default="",
        help="输出 kernel_sketch_draft.json（IR 重建路径：sketch.txt 缺失时供 agent 补全表达式后过机械闸）",
    )
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    if a.code_md5 and not re.fullmatch(r"[0-9a-fA-F]{10,32}", a.code_md5):
        ap.error("--code-md5 必须为 10–32 位十六进制 MD5 或其安全前缀")
    if a.hints:
        with open(a.hints, encoding="utf-8") as fh:
            hints = json.load(fh)
    else:
        hints = {}
    known_hint_keys = {
        "semantic_read_mb",
        "semantic_write_mb",
        "arg_names",
        "nt",
        "field_unit_mb",
    }
    unknown_hint_keys = set(hints) - known_hint_keys
    if unknown_hint_keys:
        raise SystemExit(
            f"hints.json 有未识别的字段 {sorted(unknown_hint_keys)}——键名写错会静默吃默认值"
        )
    audit_result = {"warnings": []}

    # ---- 阶段0 前置检查 ----
    opb = load_csv(a.csv_dir, "OpBasicInfo.csv")
    if not opb:
        print("FAIL: OpBasicInfo.csv 缺失")
        return 1
    if len(opb) != 1:
        audit_result["warnings"].append(
            f"OpBasicInfo {len(opb)} 行（多发射），时长/占比口径需拆分"
        )
    mem = load_csv(a.csv_dir, "Memory.csv")
    pu = load_csv(a.csv_dir, "PipeUtilization.csv")
    ar = load_csv(a.csv_dir, "ArithmeticUtilization.csv")
    missing = [
        n
        for n, d in [
            ("Memory", mem),
            ("PipeUtilization", pu),
            ("ArithmeticUtilization", ar),
        ]
        if not d
    ]
    if missing:
        print(f"FAIL: CSV 缺失 {missing}")
        return 1
    cube, vec = rows_by(mem)
    pcube, pvec = rows_by(pu)
    acube, avec = rows_by(ar)
    unit = hints.get(
        "field_unit_mb", 0.001
    )  # datas 字段→MB 乘子（默认 KB 字段 ×0.001）

    # ---- 阶段1 峰值/带宽分母（chip_spec）----
    spec = {}
    try:
        out = subprocess.run(
            [
                sys.executable,
                os.path.join(HERE, "profiling.py"),
                "collect",
                "chip-spec",
                "--json",
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        spec = json.loads(out.stdout)
    except Exception as e:
        audit_result["warnings"].append(
            f"chip_spec 不可用({e})——速度分母缺失，效率比本节禁报"
        )
    peak_core_tf = spec.get("cube_peak_tflops_fp16_bf16_dense")
    if peak_core_tf:
        peak_core_tf = peak_core_tf / max(1, spec.get("cube_core_cnt", 1))
    bw = spec.get("pipe_bandwidth_gbs", {})
    l2r = (bw.get("L2读") or {}).get("per_core_gbs")
    l2w = (bw.get("L2写") or {}).get("per_core_gbs")

    # ---- 阶段2 搬运量（Memory.csv 原始计数）----
    def col_sum(rows, pat, fallback=None):
        """逐行优先专用通道；整行专用列为 NA 时才回退通用 GM 计数列。"""
        total, sources = 0.0, set()
        for row in rows:
            row_total, row_sources, primary_found = 0.0, set(), False
            for column, value in row.items():
                if (
                    not column
                    or not re.search(pat, column)
                    or value in (None, "", "NA")
                ):
                    continue
                try:
                    row_total += float(value)
                    row_sources.add(column)
                    primary_found = True
                except ValueError:
                    pass
            if not primary_found and fallback:
                for column, value in row.items():
                    if (
                        not column
                        or not re.search(fallback, column)
                        or value in (None, "", "NA")
                    ):
                        continue
                    try:
                        row_total += float(value)
                        row_sources.add(column + "（专用通道 NA，通用列回退）")
                    except ValueError:
                        pass
            total += row_total
            sources.update(row_sources)
        return total, sorted(sources)

    mv, movement_sources = {}, {}
    channel_specs = (
        ("GM→L1", cube, r"GM_to_L1_datas", r"^read_main_memory_datas"),
        ("GM→UB", vec, r"GM_to_UB_datas", r"^read_main_memory_datas"),
        ("L0C→GM", cube, r"L0C_to_GM_datas", r"^write_main_memory_datas"),
        ("UB→GM", vec, r"UB_to_GM_datas", r"^write_main_memory_datas"),
    )
    for channel, rows, primary, fallback in channel_specs:
        value, sources = col_sum(rows, primary, fallback)
        mv[channel] = value * unit
        movement_sources[channel] = sources
        if any("回退" in source for source in sources):
            audit_result["warnings"].append(
                f"{channel} 专用通道存在 NA，已按原始 CSV 的通用 GM 计数列回退；来源逐列登记"
            )
    mv["读合计"] = mv["GM→L1"] + mv["GM→UB"]
    mv["写合计"] = mv["L0C→GM"] + mv["UB→GM"]
    mv["总搬运"] = mv["读合计"] + mv["写合计"]
    audit_result["movement_mb"] = mv
    audit_result["movement_sources"] = movement_sources

    # ---- 阶段3 计算量（指令计数 × IR 分形换算）----
    instr_mean, instr_sum = fnum(acube, "aic_cube_fp_instr_number")
    flop_mma = None
    frag_note = ""
    if a.mlir and os.path.exists(a.mlir):
        text = open(a.mlir).read()
        funcs = split_funcs(text)
        sec = next((k for k in funcs if "mix_aic" in k), None) or next(
            iter(funcs), None
        )
        lines = funcs.get(sec, [])
        sites = mm_sites(lines)
        flop_per_tile = []
        for j, name, shapes in sites:
            el = [s[1] for s in shapes]
            if len(el) == 3 and all(el):
                flop_per_tile.append(2 * (el[0] * el[1] * el[2]) ** 0.5)
        if flop_per_tile and instr_mean:
            calls_per_core = instr_mean
            per_iter_est = len(sites)
            nt = hints.get("nt")
            if nt and abs(calls_per_core / nt - per_iter_est) > 0.51:
                audit_result["warnings"].append(
                    f"指令数 {calls_per_core:.0f}/核 ≠ IR 调用点 {per_iter_est}×NT{nt} —— "
                    f"计算冗余或迭代口径不符"
                )
            frag = flop_per_tile[0] / 8192.0
            flop_mma = instr_sum * frag * 8192
            frag_note = f"{len(sites)} 调用点/迭代 × 片数 {frag:.0f} × 8192"
        vecf_sum = fnum(avec, "aiv_vec_fops")[1]
    else:
        vecf_sum = None
        audit_result["warnings"].append("未提供 --mlir，MMA 换算/归因检查跳过")
    audit_result["flop_mma"] = flop_mma

    # ---- 阶段4 速度对账（忙时 vs 分母）----
    def busy(col, rows):
        return fnum(rows, col)[0] if rows else None

    speed = []
    cb = busy("aic_cube_time(us)", pcube)
    if cb and flop_mma and peak_core_tf:
        ncore = max(1, len(acube))
        rate = (flop_mma / ncore) / (cb * 1e-6) / 1e12
        occ = fnum(pcube, "aic_cube_ratio")[0] * 100
        be = rate / peak_core_tf * 100
        speed.append(
            (
                "cube MMA(计算)",
                f"{rate:.2f} TFLOPS",
                f"{peak_core_tf:.2f}",
                be,
                occ,
                "aic_cube_ratio",
            )
        )
    elif not peak_core_tf:
        audit_result["warnings"].append("计算速度行缺分母，未输出")
    ch2spec = {
        "GM→L1": ("aic_mte2", l2r, pcube),
        "L0C→GM": ("aic_fixpipe", l2w, pcube),
        "GM→UB": ("aiv_mte2", l2r, pvec),
        "UB→GM": ("aiv_mte3", l2w, pvec),
    }
    for ch, (pcol, spkw, prows) in ch2spec.items():
        if not spkw:
            continue
        btime = fnum(prows, f"{pcol}_time(us)")[0]
        if not btime:
            continue
        ncore = len(prows) or 1
        rate = (mv[ch] / ncore) / (btime * 1e-6) / 1e3
        occ_c = [
            c
            for c in (prows[0] if prows else {})
            if re.search(re.escape(pcol) + r".*ratio", c)
        ]
        occ = fnum(prows, occ_c[0])[0] * 100 if occ_c else None
        occ_col = occ_c[0] if occ_c else ""
        be = rate / spkw * 100
        speed.append((ch, f"{rate:.1f} GB/s", f"{spkw:.1f}", be, occ, occ_col))
    audit_result["speed"] = speed

    # ---- 阶段5 归因检查（跳读/块大小；lane 填充/发射密度）----
    attr = {"jobs": [], "note": []}
    if a.mlir and os.path.exists(a.mlir):
        funcs = split_funcs(open(a.mlir).read())
        for sec, lines in funcs.items():
            side = "cube" if "aic" in sec else "vec"
            for j, name, geo in transfer_sites(lines):
                if geo:
                    job_b, row_b = geo
                    attr["jobs"].append((side, name, row_b, job_b))
        jump = [j for (s, n, rb, jb) in attr["jobs"] if rb is not None and rb < LINE_BYTES]  # fmt: skip
        cb_jobs = [jb for (s, n, rb, jb) in attr["jobs"] if s == "cube"]
        vb_jobs = [jb for (s, n, rb, jb) in attr["jobs"] if s == "vec"]
        attr["jump_read"] = jump
        attr["cube_job_mean_kb"] = st.mean(cb_jobs) / 1024 if cb_jobs else None
        attr["vec_job_mean_kb"] = st.mean(vb_jobs) / 1024 if vb_jobs else None
    audit_result["attribution"] = {k: v for k, v in attr.items()}

    # ---- 阶段5b 逐变量流量归账 + 发射密度（全部机械证据）----
    # 口径修订（2026-11-05）：IR 站点几何归账（site_traffic）降级为可选深钻
    # （--ir-accounting）——闭合判定的默认口径改为「草图量对账」（阶段5b'，
    # 变量大小×搬运次数的表达式求值 vs 实测通道），不做 IR 形状外推。
    per_var = None
    if a.mlir and os.path.exists(a.mlir):
        funcs = split_funcs(open(a.mlir).read())
        names = hints.get("arg_names", {})
        ncore = max(1, len(acube))
        nvec = max(1, len(avec))
        mm_n = (
            len(mm_sites(funcs[next(k for k in funcs if "mix_aic" in k)]))
            if any("mix_aic" in k for k in funcs)
            else 0
        )
        nt = infer_nt(hints, instr_mean, mm_n)
        if nt:
            source = (
                "hint" if hints.get("nt") else f"指令数{instr_mean:.0f}/调用点{mm_n}"
            )
            audit_result["nt_inferred"] = {"nt": nt, "来源": source}
            aic_sec = next((k for k in funcs if "mix_aic" in k), None)
            aiv_sec = next((k for k in funcs if "mix_aiv" in k), None)
            if a.ir_accounting:
                per_var = {}
                if aic_sec:
                    r, un = site_traffic(funcs[aic_sec], nt, ncore, names)
                    per_var["aic(GM→L1/L0C→GM)"] = (r, un)
                if aiv_sec:
                    r, un = site_traffic(funcs[aiv_sec], nt, nvec, names)
                    per_var["aiv(GM→UB/UB→GM)"] = (r, un)
            vbusy = fnum(pvec, "aiv_vec_time(us)")[0]
            if vbusy and aiv_sec:
                el, icy, den = vec_issue_density(
                    funcs[aiv_sec], nt, spec.get("cube_freq_mhz", 1800) * 1e6, vbusy
                )
                if den:
                    audit_result["vec_density"] = {
                        "元素/迭代/核": el,
                        "发射周期估算": round(icy),
                        "忙时周期": round(
                            vbusy * 1e-6 * spec.get("cube_freq_mhz", 1800) * 1e6
                        ),
                        "发射密度%": round(den, 1),
                    }
                else:
                    audit_result["warnings"].append(
                        "vec 发射密度：v* 调用无可解析静态 ub 形状，悬置"
                    )

    # ---- 阶段5b' 草图量对账（默认闭合口径）----
    # 草图表达式每项即「变量大小×搬运次数」（如 gm_in = tasks*QBYTES + S*(3*KBYTES)），
    # 白名单求值后与 Memory.csv 通道实测核对。变量×次数来自草图推导而非 IR 站点外推。
    closure_sketch = None
    sketch_fingerprint = None
    if a.sketch and os.path.exists(a.sketch):
        try:
            with open(a.sketch, encoding="utf-8") as fh:
                sk = json.load(fh)
            sketch_fingerprint = sk.get("code_md5_prefix")
            exprs = ((sk.get("kernels") or {}).get(a.kernel) or {}).get("exprs") or {}
            syms = json.loads(a.symbols) if a.symbols else {}

            def _ev(key):
                e = exprs.get(key)
                return safe_eval(e, syms) if e else None

            gin, gout, fxp = _ev("gm_in"), _ev("gm_out"), _ev("fixp_bytes")

            def closure_row(sketch_bytes, measured_mb):
                return {
                    "草图bytes": sketch_bytes,
                    "实测bytes": round(measured_mb * 1e6),
                    "草图MB": round(sketch_bytes / 1e6, 6)
                    if sketch_bytes is not None
                    else None,
                    "实测MB": round(measured_mb, 6),
                    "闭合%": (
                        round(sketch_bytes / 1e6 / measured_mb * 100, 2)
                        if sketch_bytes is not None and measured_mb
                        else None
                    ),
                }

            closure_sketch = {
                "读": closure_row(gin, mv["读合计"]),
                "写": closure_row(gout, mv["写合计"]),
                "FIXP": closure_row(fxp, mv.get("L0C→GM", 0)),
            }
            audit_result["closure_sketch"] = closure_sketch
        except Exception as e:
            audit_result["warnings"].append(f"草图量对账失败: {e}")

    # ---- 阶段5c 草图草稿（IR 重建路径）----
    if (
        a.emit_sketch_draft
        and a.mlir
        and os.path.exists(a.mlir)
        and flop_mma
        and instr_mean
    ):
        funcs = split_funcs(open(a.mlir).read())
        sec = next((k for k in funcs if "mix_aic" in k), next(iter(funcs)))
        sites = mm_sites(funcs[sec])
        nt = infer_nt(hints, instr_mean, len(sites))
        draft = {
            "provenance": "ir_reconstructed",  # 无 sketch.txt：设计意图不可考，锚 IR 实现事实
            "kernel": a.kernel,
            "case": a.case,
            "ir_refs": {
                "mlir": a.mlir,
                "mma_sites": [f"L{j + 1} {n}" for j, n, _ in sites],
            },
            "constants": {
                "NT": nt,
                "programs": max(1, len(acube)),
                "nvec": max(1, len(avec)),
                "mma_tile_elems": [s[1] for s in sites[0][2]] if sites else None,
            },
            "kernels": {
                sec: {
                    "exprs_draft": {
                        "c_flop": [
                            (
                                f"site L{j + 1} {n}: A={sh[0][1]} B={sh[1][1]} C={sh[2][1]} elems → "
                                f"每 tile 2·√(A·B·C) FLOP × NT × programs（sqrt 不在白名单，agent 换整数乘积形）"
                            )
                            for j, n, sh in sites
                        ],
                        "gm_in": "【agent 补】任务下限 + 复制因子（ir_read_duplication_audit 依赖集合→流数）",
                        "gm_out": "【agent 补】语义必需输出（S2 契约）",
                        "fixp_bytes": "【agent 补】L0C→GM 输出宽度",
                        "v_flop": "【agent 补】v* 调用清单（归因检查发射密度段可数）",
                    }
                },
                "measured_anchors": {
                    "flop_mma": flop_mma,
                    "channels_mb": mv,
                    "closure_pct": {
                        k: v for k, v in audit_result.get("closure", {}).items()
                    },
                },
            },
            "redundancy_notes": "【agent 补】对照任务下限逐 pipe 说明",
            "gates_note": "表达式须过白名单（数字/符号/四则/cdiv）+ gm_in≥任务下限 + md5 指纹，草稿未过闸，agent 补全后交 pipe_time_model --sketch",
        }
        json.dump(
            draft,
            open(a.emit_sketch_draft, "w", encoding="utf-8"),
            ensure_ascii=False,
            indent=1,
        )
        print(f"草图草稿（IR 重建） → {a.emit_sketch_draft}")

    # ---- 阶段6 输出 ----
    if (
        a.code_md5
        and sketch_fingerprint
        and not md5_prefix_match(a.code_md5, sketch_fingerprint)
    ):
        raise SystemExit(
            "resource_audit: --code-md5 与 --sketch 的 code_md5_prefix 不一致"
        )
    audit_result["code_md5_prefix"] = a.code_md5 or sketch_fingerprint
    lines_out = []
    add_line = lines_out.append
    audit_result["kernel"] = a.kernel
    audit_result["case"] = a.case
    add_line(
        f"# 双资源审计报告（resource_audit.py 自动产出骨架）—— kernel: {a.kernel} / case: {a.case}"
    )
    add_line("")
    add_line(f"采集目录: `{a.csv_dir}`｜发射行数: {len(opb)}")
    add_line("")
    add_line("## 【量·搬运】")
    add_line("| 通道 | 实测 MB |")
    add_line("|---|---|")
    for k in ["GM→L1", "GM→UB", "L0C→GM", "UB→GM", "读合计", "写合计", "总搬运"]:
        add_line(f"| {k} | {mv[k]:.6f} |")
    add_line("")
    add_line(
        "**语义理论量（分析者填写）**: 读 ___ / 写 ___（hint semantic_read_mb/semantic_write_mb 可自动填）"
    )
    sr, sw = hints.get("semantic_read_mb"), hints.get("semantic_write_mb")
    if sr and sw:
        add_line(
            f"→ 由 hints 填入: 读 {sr} / 写 {sw} = {sr + sw} MB；膨胀 {mv['总搬运'] / (sr + sw):.2f}×"
        )
    add_line("")
    add_line("## 【量·计算】")
    if flop_mma:
        add_line(
            f"- 执行指令数 {instr_mean:.0f}/核 × {len(acube)} 核 = {instr_sum:.0f}；"
            f"MMA 换算 FLOP = 指令 × {frag_note} = **{flop_mma / 1e6:.1f} MFLOP**"
        )
        add_line("- 语义理论 FLOP（分析者按 2×M×N×K×迭代×程序 填写）: ___ → 膨胀 ___")
    else:
        add_line("- MMA 换算跳过（缺 mlir 或形状含 ?）")
    if vecf_sum:
        add_line(
            f"- 向量侧 aiv_vec_fops Σ = {vecf_sum / 1e6:.1f} MFLOP（口径可信度高于 cube fops 列）"
        )
    add_line("")
    add_line("## 【速度·MFU 分解】整体效率 = 占用占比 × 忙时效率")
    add_line("| pipe | 忙时速率 | 峰值/带宽 | 忙时效率 | 占用占比 | 整体效率 |")
    add_line("|---|---|---|---|---|---|")
    for name, rate, pk, be, occ, occ_col in speed:
        os_ = f"{occ:.1f}%" if occ else "—"
        add_line(
            f"| {name} | {rate} | {pk} | {be:.1f}% | {os_} | {be * occ / 100:.2f}% |"
            if occ
            else f"| {name} | {rate} | {pk} | {be:.1f}% | — | — |"
        )
    add_line("")
    add_line("## 【归因检查（机械部分）】")
    if attr.get("jobs"):
        add_line("| 行 | op | 行连续段B | 作业KB | 跳读? |")
        add_line("|---|---|---|---|---|")
        for side, name, rb, jb in attr["jobs"]:
            row_text = f"{rb:.0f}" if rb else "—"
            jump_text = "⚠️<缓存行" if (rb is not None and rb < LINE_BYTES) else "否"
            add_line(
                f"| {side} | {name[:38]} | {row_text} | {jb / 1024:.1f} | {jump_text} |"
            )
        add_line("")
        add_line(
            "- 判读: 跳读列全部=否 → 跳读排除；作业KB 侧间差 → 块大小差异(小侧=descriptor开销占比高)"
        )
        add_line(
            "- 注: 几何=gm 侧 TO 静态形状（reinterpret_cast/view to/pointer_cast），量取 min 侧缓冲下界；异常行回 IR 人工核对"
        )
    if closure_sketch:
        add_line("")
        add_line("### 草图量对账（默认闭合口径：变量大小×次数求值 vs 实测通道）")
        add_line("| 口径 | 草图量 MB | 实测 MB | 闭合% |")
        add_line("|---|---|---|---|")
        for k in ("读", "写", "FIXP"):
            c = closure_sketch.get(k) or {}
            add_line(
                f"| {k} | {c.get('草图MB') if c.get('草图MB') is not None else '—'} | "
                f"{c.get('实测MB')} | {c.get('闭合%') if c.get('闭合%') is not None else '—'} |"
            )
        add_line(
            "- 口径：草图表达式每项 = 变量大小×搬运次数（白名单求值）；实测 = Memory.csv 通道合计"
        )
        add_line(
            "- 判定：闭合% 90~110 视为对上；超界 = 草图漏项/多项或实测含草图外流量，"
            "回草图表达式逐项核（不追 IR 站点几何；IR 归账为可选深钻 --ir-accounting）"
        )
    if per_var:
        add_line("")
        add_line(
            "### 逐变量流量归账（IR 站点几何外推，可选深钻 --ir-accounting；闭合判定以上方草图量对账为准）"
        )
        side_ch = {
            "aic(GM→L1/L0C→GM)": {"nd2nz": "GM→L1", "fixpipe": "L0C→GM"},
            "aiv(GM→UB/UB→GM)": {"load": "GM→UB", "store": "UB→GM"},
        }
        closure = {}
        for sec, (rows, un) in per_var.items():
            for root, nm, opc, mb, kb, n in rows:
                ch = side_ch.get(sec, {}).get(opc)
                if ch:
                    closure[ch] = closure.get(ch, 0) + mb
        audit_result["closure"] = {ch: round(closure[ch] / mv[ch] * 100) for ch in closure if mv.get(ch)}  # fmt: skip
        for sec, (rows, un) in per_var.items():
            add_line(f"**{sec}**（未解析站点 {un}）")
            add_line("| 根入参 | 名称 | op类 | 流量MB | 单次KB | 站点数 |")
            add_line("|---|---|---|---|---|---|")
            for root, nm, opc, mb, kb, n in rows:
                add_line(
                    f"| {root} | {nm or '【agent 定名】'} | {opc} | {mb:.2f} | {kb:.1f} | {n} |"
                )
        closure_text = "；".join(
            f"{ch} 归账{closure[ch]:.2f} vs 实测{mv.get(ch, 0):.2f} "
            f"({closure[ch] / mv[ch] * 100:.0f}%)"
            for ch in closure
            if mv.get(ch)
        )
        add_line("- 逐侧闭合: " + closure_text)
        add_line(
            "- 分析者: 未闭合侧回 IR 人工核对（子核切分/别名 cast）→ 命名 → 冗余分类（S4.5）"
        )
    if audit_result.get("vec_density"):
        d = audit_result["vec_density"]
        add_line("")
        add_line(
            f"- vec 发射密度（机械估算）: {d['元素/迭代/核']} 元素/迭代/核 → "
            f"发射 {d['发射周期估算']} 周期 / 忙时 {d['忙时周期']} 周期 = "
            f"**{d['发射密度%']}%**（其余=指令间空泡；lane 填充判定归 agent）"
        )
    if audit_result.get("nt_inferred"):
        add_line(
            f"- NT 推断: {audit_result['nt_inferred']['nt']}（{audit_result['nt_inferred']['来源']}）"
        )
    add_line("")
    add_line("## 【分析者填写】变量命名 / 冗余为什么 / 草图反馈")
    add_line(
        "（脚本只产证据；命名排除法、依赖集合→流数、A3 分类、草图回写见 references/channel-traffic-audit.md）"
    )
    if audit_result["warnings"]:
        add_line("")
        add_line("## 警告与悬置")
        for w in audit_result["warnings"]:
            add_line(f"- {w}")
    report = "\n".join(lines_out)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as fh:
            fh.write(report)
        print(f"报告骨架 → {a.out}")
    if a.json:
        with open(a.json, "w", encoding="utf-8") as fh:
            json.dump(audit_result, fh, ensure_ascii=False, indent=1, default=str)
    print(report)
    return 0


# ===== variable_traffic_account =====
"""TTIR 变量流量与语义必需量对账，直接判定搬运冗余。

任务语义必需量来自 hints.json 的 semantic_read_mb / semantic_write_mb；
IR 量来自 tt.load / tt.store 单次逻辑字节数 × 静态循环次数。二者同量即无冗余，
IR 量更大即存在冗余并按变量与源码站点定位；IR 量更小属于口径异常。
"""


def variable_traffic_account_main():
    parser = argparse.ArgumentParser(description="TTIR 搬运量与语义必需量冗余判定")
    parser.add_argument("--mlir", required=True, help="同代码指纹的 TTIR 文件")
    parser.add_argument("--symbols", default="{}", help="循环界符号值 JSON")
    parser.add_argument("--arg-names", default=None, help="{参数名: 语义名} JSON")
    parser.add_argument(
        "--hints",
        required=True,
        help="含 semantic_read_mb / semantic_write_mb 的 hints.json",
    )
    parser.add_argument("--md", help="markdown 报告输出")
    parser.add_argument("--json", help="机器可读 JSON 输出")
    args = parser.parse_args()

    symbols = json.loads(args.symbols)
    with open(args.hints, encoding="utf-8") as fh:
        hints = json.load(fh)
    names = dict(hints.get("arg_names") or {})
    if args.arg_names:
        with open(args.arg_names, encoding="utf-8") as fh:
            names.update(json.load(fh))
    with open(args.mlir, encoding="utf-8", errors="replace") as fh:
        functions = split_functions(fh.read())
    all_rows, total_unresolved = [], 0
    for function_name, lines in functions.items():
        rows, unresolved = account_ttir(lines, symbols)
        for row in rows:
            row["func"] = function_name
        all_rows.extend(rows)
        total_unresolved += unresolved

    channel_bytes = defaultdict(float)
    channel_partial = defaultdict(list)
    channel_conditional = defaultdict(int)
    for row in all_rows:
        channel = row["direction"]
        if row["count"] is not None:
            channel_bytes[channel] += row["bytes"] * row["count"]
        else:
            channel_partial[channel].append(row["trip_symbols"])
        if row.get("conditional"):
            channel_conditional[channel] += 1

    summary = {}
    semantic_keys = {"读": "semantic_read_mb", "写": "semantic_write_mb"}
    for channel, semantic_key in semantic_keys.items():
        semantic_mb = hints.get(semantic_key)
        semantic_bytes = semantic_mb * 1e6 if semantic_mb is not None else None
        ir_bytes = channel_bytes.get(channel, 0)
        has_partial = channel in channel_partial
        is_upper_bound = channel in channel_conditional
        redundant_bytes = (
            ir_bytes - semantic_bytes if semantic_bytes is not None else None
        )
        if has_partial or is_upper_bound or total_unresolved or semantic_bytes is None:
            verdict = "待确认"
        elif ir_bytes < semantic_bytes - 1e-6:
            verdict = "口径异常：IR 低于语义必需量"
        elif redundant_bytes > 1e-6:
            verdict = "存在冗余"
        else:
            verdict = "无冗余"
            redundant_bytes = 0.0
        summary[channel] = {
            "语义必需bytes": semantic_bytes,
            "IRbytes": ir_bytes if not has_partial else None,
            "语义必需MB": semantic_mb,
            "IR_MB": round(ir_bytes / 1e6, 6) if not has_partial else None,
            "冗余bytes": redundant_bytes,
            "冗余%": (
                round(redundant_bytes / semantic_bytes * 100, 2)
                if semantic_bytes and redundant_bytes is not None
                else None
            ),
            "complete": not (has_partial or is_upper_bound or total_unresolved),
            "upper_bound": is_upper_bound,
            "verdict": verdict,
        }

    md = [
        "# 变量流量与语义必需量对账",
        "",
        f"mlir: `{args.mlir}`｜站点 {len(all_rows)} 个｜未解析 {total_unresolved}",
        "",
        "| 根入参 | 名称 | 方向 | 类型 | 单次B | 行号 | 循环深度 | 次数 | IR流量MB |",
        "|---|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in sorted(all_rows, key=lambda item: -(item["volume_mb"] or 0)):
        count = (
            row["count"]
            if row["count"] is not None
            else "缺符号:" + ",".join(row["trip_symbols"])
        )
        conditional = "（条件上界）" if row.get("conditional") else ""
        md.append(
            f"| {row['root']} | {names.get(row['root'], '')} | {row['direction']}{conditional} | "
            f"{row.get('access_kind', '张量')} | {row['bytes']} | L{row['line']} | "
            f"{row['loop_depth']} | {count} | "
            f"{row['volume_mb'] if row['volume_mb'] is not None else '—'} |"
        )
    md += [
        "",
        "## 搬运冗余判定",
        "",
        "| 通道 | 语义必需MB | IR_MB | 冗余MB | 冗余% | 判定 |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for channel, values in summary.items():
        redundant_mb = (
            (values["冗余bytes"] / 1e6) if values["冗余bytes"] is not None else None
        )
        md.append(
            f"| {channel} | {values['语义必需MB'] if values['语义必需MB'] is not None else '—'} | "
            f"{values['IR_MB'] if values['IR_MB'] is not None else '—'} | "
            f"{redundant_mb if redundant_mb is not None else '—'} | "
            f"{values['冗余%'] if values['冗余%'] is not None else '—'} | {values['verdict']} |"
        )
    md += [
        "",
        "- 判定：IR 量 = 语义必需量 → 无冗余；IR 量更大 → 存在冗余并按变量与源码站点定位；"
        "IR 量更小 → 输入或解析口径异常。",
        "- 循环次数用于定位候选站点，不单独作为同址重复或硬件事务放大的证据。",
    ]
    if channel_partial:
        md += ["", "## 缺符号未结算通道", ""]
        for channel, symbol_lists in channel_partial.items():
            md.append(
                f"- {channel}: 待符号 {sorted({s for values in symbol_lists for s in values})}"
            )
    conditional_count = sum(1 for row in all_rows if row.get("conditional"))
    if conditional_count:
        md += [
            "",
            f"- {conditional_count} 个站点位于 scf.if：IR 量仅为执行上界，冗余判定待确认",
        ]
    output_md = "\n".join(md)
    print(output_md)
    if args.md:
        with open(args.md, "w", encoding="utf-8") as fh:
            fh.write(output_md + "\n")
    result = {
        "rows": all_rows,
        "summary": summary,
        "has_redundancy": any(
            value["verdict"] == "存在冗余" for value in summary.values()
        ),
        "unresolved_sites": total_unresolved,
        "conditional_sites": conditional_count,
        "symbols": symbols,
        "source": {
            "mlir": args.mlir,
            "hints": args.hints,
            "basis": "TTIR logical bytes vs semantic floor",
        },
    }
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(result, fh, ensure_ascii=False, indent=2)
        print(f"[json] {args.json}", file=sys.stderr)

    incomplete = any(
        value["verdict"] != "无冗余" and value["verdict"] != "存在冗余"
        for value in summary.values()
    )
    sys.exit(
        3
        if (incomplete or total_unresolved or channel_partial or conditional_count)
        else 0
    )


# ===== pipe_time_model =====
"""理论时间模型（算子无关，零内置算子模板）。

三级构成（语义不同，禁止互相替代）：
  (a) 任务级下限    ：输入张量字节和（任何正确实现都必须各读 ≥1 遍）——机械推导，永远可得
  (b) 实现草图量    ：agent 判断产物 kernel_sketch.json（表达式 + IR 引用 + 冗余注记），
                      受三道机械闸约束：表达式白名单 / gm_in ≥ 任务下限 / 代码指纹 md5
  (c) board 实测利用率：由 sketch peak-gap --board-json 装配；本命令的 --board 尚未实现，显式拒绝

历史版本曾在代码内置算子草图（r39 五段、GDN 融合段）——它们绑定具体实现，
对新算子/新实现必然张冠李戴（2026-10-26 事故：五段草图对 201_GDN 静默产错值，
T←头数、H←序列长）。现全部删除：草图判断交给 agent，代码只保留机械校验。

草图 schema（kernel_sketch.json）：
{
  "code_md5_prefix": "<最终代码 md5 前 10 位>",
  "constants":  {"BT": 64},
  "aliases":    {"K": "in0_d3", "Hv": "in1_d1", "NT": "nseg*cdiv(in0_d2,BT)", ...},
  "kernels": {"<保留kernel名>": {
      "ir_refs": ["last_pass.mlir:<行号> tt.load …"],
      "exprs": {"c_flop": "...", "v_flop": "...", "gm_in": "...", "gm_out": "...", "fixp_bytes": "..."},
      "redundancy_notes": ["…无效搬运/无效计算判断…"]}}}

机械符号表（本脚本提供，表达式只允许引用这些 + constants/aliases）：
  in{i}_d{k} / in{i}_bytes（第 i 个浮点输入张量的各维与字节数）、nseg、total_len
表达式白名单：数字、符号、+ - * / //、一元负号、cdiv(a,b)。其余语法一律拒绝。
"""


def load_theory():
    r = subprocess.run(
        [
            sys.executable,
            os.path.join(HERE, "profiling.py"),
            "collect",
            "chip-spec",
            "--json",
        ],
        capture_output=True,
        text=True,
    )
    return json.loads(r.stdout)


def ir_traffic(mlir_path, symbols=None):
    """用共享 TTIR 解析器计算完整 GM 流量，并保留循环层级明细。

    symbols 必须覆盖动态循环界（如 num_tasks/T）。缺符号时 complete=False，
    总量为 None，绝不退回“第一条 for 之后全部乘 NT”的错误估算。
    """
    with open(mlir_path, errors="ignore", encoding="utf-8") as fh:
        functions = split_functions(fh.read())
    symbols = symbols or {}
    rows, unresolved, static = [], 0, {}
    for lines in functions.values():
        function_rows, function_unresolved = account_ttir(lines, symbols)
        rows.extend(function_rows)
        unresolved += function_unresolved
        for key, value in loop_traffic(lines).items():
            if key.endswith("_det"):
                static.setdefault(key, []).extend(value)
            else:
                static[key] = static.get(key, 0) + value
    complete = bool(rows) and all(row["volume_mb"] is not None for row in rows)
    missing = sorted(
        {name for row in rows for name in row["trip_symbols"] if name not in symbols}
    )
    out = dict(static)
    out.update(
        {
            "rows": rows,
            "unresolved_sites": unresolved,
            "complete": complete,
            "missing_symbols": missing,
            "tt_load_bytes": (
                round(
                    sum(row["volume_mb"] for row in rows if row["direction"] == "读")
                    * 1e6
                )
                if complete
                else None
            ),
            "tt_store_bytes": (
                round(
                    sum(row["volume_mb"] for row in rows if row["direction"] == "写")
                    * 1e6
                )
                if complete
                else None
            ),
            # 兼容旧报告字段，但仅作静态循环层级展示，不再直接用于总量估算。
            "in_loop_tt_load": static.get("outer_loop_tt_load", 0)
            + static.get("nested_loop_tt_load", 0),
            "in_loop_tt_load_det": static.get("outer_loop_tt_load_det", [])
            + static.get("nested_loop_tt_load_det", []),
        }
    )
    return out


def pipe_time_model_main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--cases", default="1-7")
    ap.add_argument("--json", default=None)
    ap.add_argument(
        "--board", default=None, help="暂不支持；传入即报错，避免静默忽略 board 数据"
    )
    ap.add_argument(
        "--sketch", default=None, help="agent 推导的计算草图 kernel_sketch.json"
    )
    ap.add_argument(
        "--expect-md5", default=None, help="最终代码 md5 前 10/12 位（与草图指纹比对）"
    )
    ap.add_argument(
        "--ir",
        default=None,
        help="ir_dump/*_ttir.mlir（机械统计 tt.load/tt.store 逐迭代字节，"
        "与草图 gm_in/gm_out 对账；偏差>30%% 标 warning）",
    )
    ap.add_argument(
        "--kernel-name",
        default=None,
        help="无草图时任务下限条目的键名（保留 kernel 名）",
    )
    a = ap.parse_args()
    if a.board:
        ap.error("--board 的 pipe 利用率装配尚未实现；请移除该参数，不得静默忽略输入")

    import torch

    spec = importlib.util.spec_from_file_location("task", a.task)
    task = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(task)
    torch.manual_seed(0)

    chip = load_theory()
    cube_peak = chip.get("cube_peak_tflops_fp16_bf16_dense")
    vector_peak = chip.get("vector_tflops_fp32")
    rates = {
        "CUBE": cube_peak * 1e12 if cube_peak is not None else None,
        "VECTOR": vector_peak * 1e12 if vector_peak is not None else None,
    }
    for k, v in (chip.get("pipe_view") or {}).items():
        pipe = k.split("(")[0]
        side = k.split("(")[1][0]
        aggregate = v.get("aggregate_tbs")
        rates[f"{pipe}({side})"] = aggregate * 1e12 if aggregate is not None else None

    cases = []
    for part in a.cases.split(","):
        if "-" in part:
            lo, hi = part.split("-")
            cases.extend(range(int(lo), int(hi) + 1))
        else:
            cases.append(int(part))

    # ── 草图装载与指纹闸 ──
    sketch, sketch_err = None, None
    if a.sketch and os.path.exists(a.sketch):
        try:
            with open(a.sketch, encoding="utf-8") as fh:
                sketch = json.load(fh)
            if (
                a.expect_md5
                and sketch.get("code_md5_prefix")
                and not md5_prefix_match(a.expect_md5, sketch["code_md5_prefix"])
            ):
                sketch_err = f"指纹不匹配：草图 {sketch['code_md5_prefix']} ≠ 最终代码 {a.expect_md5[:10]}"
                sketch = None
        except Exception as e:
            sketch_err = f"草图 JSON 解析失败：{e}"
            sketch = None

    result = {
        "_meta": {
            "sketch": a.sketch,
            "sketch_verdict": None,
            "sketch_error": sketch_err,
        }
    }
    rejected = False

    def task_floor_entry(floor_in, kernel_name):
        bw = rates.get("MTE2(C)")
        if bw is None:
            bw = rates.get("MTE2(V)")
        try:
            time_us = validated_model_time(floor_in, bw, f"{kernel_name}.MTE2")
        except ValueError as e:
            raise SystemExit(f"[pipe_time_model] 任务下限模型无效：{e}") from e
        return {
            "MTE2": {
                "workload": f"{floor_in / 1e6:.2f} MB",
                "rate": f"{bw / 1e9:.0f} GB/s",
                "time_us": round(time_us, 2),
                "expr": "floor_in",
            },
            "_bound": "MTE2",
            "_theo_floor_us": round(time_us, 2),
        }

    for ci in cases:
        inputs = list(task.get_input_groups()[ci - 1])

        # cu_seqlens 探测（算子无关）：任意 1D 整型、首元素 0 且单调不减
        def _is_cu(t):
            return (
                torch.is_tensor(t)
                and t.dim() == 1
                and t.numel() >= 2
                and t.dtype in (torch.int32, torch.int64)
            )

        cu_t = next((t for t in inputs if _is_cu(t)), None)
        if cu_t is not None:
            if not ((cu_t[0] == 0) and bool((cu_t[1:] >= cu_t[:-1]).all())):
                cu_t = None

        # 机械符号表 + 任务级下限（浮点输入各读一遍的字节和）
        env, floor_in, ti, in_shapes = {}, 0, 0, []
        for t in inputs:
            if torch.is_tensor(t) and t.dim() >= 1 and t.is_floating_point():
                for k, s in enumerate(t.shape):
                    env[f"in{ti}_d{k}"] = int(s)
                b = int(t.numel() * t.element_size())
                env[f"in{ti}_bytes"] = b
                floor_in += b
                in_shapes.append(list(t.shape))
                ti += 1
        if cu_t is not None:
            env["nseg"] = len(cu_t) - 1
            env["total_len"] = int(cu_t[-1].item())

        env.update(sketch.get("constants", {}) if sketch else {})
        # 别名（agent 判断的语义符号），按序求值、允许链式引用
        alias_err = None
        if sketch:
            for name, expr in (sketch.get("aliases") or {}).items():
                try:
                    env[name] = eval_expr(expr, env)
                except Exception as e:
                    alias_err = f"别名 {name}={expr} 求值失败：{e}"
                    rejected = True
                    result["_meta"]["sketch_verdict"] = f"rejected: {alias_err}"
                    result["_meta"]["sketch_error"] = alias_err
                    break

        case_data = {"in_shapes": in_shapes, "floor_in_bytes": floor_in, "kernels": {}}

        if sketch and not alias_err and not rejected:
            for kn, kd in (sketch.get("kernels") or {}).items():
                pipes = {}
                for key, pipe, rate_key in [
                    ("c_flop", "CUBE(C)", "CUBE"),
                    ("v_flop", "VECTOR(V)", "VECTOR"),
                    ("gm_in", "MTE2", None),
                    ("gm_out", "MTE3", None),
                    ("fixp_bytes", "FIXP", None),
                ]:
                    expr = (kd.get("exprs") or {}).get(key)
                    if not expr:
                        continue
                    try:
                        val = eval_expr(expr, env)
                        if pipe in ("CUBE(C)", "VECTOR(V)"):
                            rate = rates.get(rate_key)
                            time_us = validated_model_time(val, rate, f"{kn}.{key}")
                            pipes[pipe] = {
                                "workload": f"{val / 1e9:.6f} GFLOP",
                                "workload_value": val,
                                "rate": f"{rate / 1e12:.1f} TFLOPS",
                                "time_us": round(time_us, 6),
                                "expr": expr,
                            }
                        else:
                            bw = rates.get(f"{pipe}(C)")
                            if bw is None:
                                bw = rates.get(f"{pipe}(V)")
                            time_us = validated_model_time(val, bw, f"{kn}.{key}")
                            pipes[pipe] = {
                                "workload": f"{val / 1e6:.6f} MB",
                                "workload_value": val,
                                "rate": f"{bw / 1e9:.0f} GB/s",
                                "time_us": round(time_us, 6),
                                "expr": expr,
                            }
                    except Exception as e:
                        rejected = True
                        result["_meta"]["sketch_verdict"] = (
                            f"rejected: {kn}.{key} 模型无效：{e}"
                        )
                        result["_meta"]["sketch_error"] = str(e)
                        break
                if rejected:
                    pipes = {}
                # 机械闸使用原始求值，禁止从已四舍五入的展示字符串反推字节。
                if not rejected and "MTE2" in pipes:
                    gmv = pipes["MTE2"]["workload_value"]
                    if gmv < floor_in * 0.999:
                        rejected = True
                        result["_meta"]["sketch_verdict"] = (
                            f"rejected: {kn} gm_in={gmv / 1e6:.6f}MB < 任务下限 {floor_in / 1e6:.6f}MB"
                            "（实现不可能读得比输入还少——草图低估，疑似少算）"
                        )
                        pipes = {}
                if pipes:
                    bound = max(pipes, key=lambda k: pipes[k]["time_us"])
                    pipes["_bound"] = bound
                    pipes["_theo_floor_us"] = max(
                        pipes[k]["time_us"] for k in pipes if not k.startswith("_")
                    )
                case_data["kernels"][kn] = pipes

            # IR 交叉对账与变量归账共用解析器：外层 task 与内层 T 各自计次。
            if a.ir and os.path.exists(a.ir):
                try:
                    ir_symbols = dict(env)
                    if "TASKS" in env:
                        ir_symbols.setdefault("num_tasks", env["TASKS"])
                        ir_symbols.setdefault("total_tasks", env["TASKS"])
                    if "programs" in env:
                        ir_symbols.setdefault("n_active", env["programs"])
                    irv = ir_traffic(a.ir, ir_symbols)
                    kn0 = next(
                        (
                            k
                            for k in case_data["kernels"]
                            if "MTE2" in case_data["kernels"][k]
                        ),
                        None,
                    )
                    if kn0 and not irv["complete"]:
                        case_data["ir_check"] = {
                            "kernel": kn0,
                            "complete": False,
                            "error": f"IR 动态循环界缺符号: {irv['missing_symbols']}",
                            "rows": irv["rows"],
                            "verdict": "incomplete",
                        }
                    elif kn0:
                        est = irv["tt_load_bytes"]
                        agent_v = case_data["kernels"][kn0]["MTE2"]["workload_value"]
                        dev = (
                            abs(agent_v - est) / est * 100
                            if est
                            else (0 if agent_v == 0 else 100)
                        )
                        case_data["ir_check"] = {
                            "kernel": kn0,
                            "complete": True,
                            "agent_gm_in_mb": round(agent_v / 1e6, 6),
                            "ir_est_mb": round(est / 1e6, 6),
                            "dev_pct": round(dev, 2),
                            "outer_loop_load_bytes": irv["outer_loop_tt_load"],
                            "nested_loop_load_bytes": irv["nested_loop_tt_load"],
                            "pre_loop_load_bytes": irv["pre_loop_tt_load"],
                            "loads": (
                                irv["pre_loop_tt_load_det"]
                                + irv["outer_loop_tt_load_det"]
                                + irv["nested_loop_tt_load_det"]
                            )[:12],
                            "verdict": "pass"
                            if dev <= 25
                            else "DEVIATION>25% 需人工复核",
                        }
                        if dev > 25:
                            result["_meta"]["sketch_verdict"] = (
                                f"accepted-with-warning: gm_in 与 IR 推导偏差 {dev:.0f}%"
                            )
                except Exception as e:
                    case_data["ir_check"] = {
                        "complete": False,
                        "error": str(e),
                        "verdict": "incomplete",
                    }
            case_data["redundancy_notes"] = [
                n
                for kd in (sketch.get("kernels") or {}).values()
                for n in (kd.get("redundancy_notes") or [])
            ]
            case_data["ir_refs"] = {
                kn: kd.get("ir_refs")
                for kn, kd in (sketch.get("kernels") or {}).items()
            }
        elif not sketch:
            # 无草图：只有任务下限一个条目（MTE2 口径；实现量与冗余度未知，报告须标注）
            kname = a.kernel_name or "task_floor"
            case_data["kernels"][kname] = task_floor_entry(floor_in, kname)

        if rejected and result["_meta"]["sketch_verdict"] and not case_data["kernels"]:
            # 草图被闸拒绝 → 全部 case 回落任务下限口径
            kname = a.kernel_name or "task_floor"
            case_data["kernels"][kname] = task_floor_entry(floor_in, kname)
        result[f"c{ci}"] = case_data

    if sketch and not result["_meta"]["sketch_verdict"]:
        result["_meta"]["sketch_verdict"] = "accepted"

    if a.json:
        with open(a.json, "w", encoding="utf-8") as fh:
            json.dump(result, fh, ensure_ascii=False, indent=1)
        print(f"\n[json] {a.json}")


# ===== peak_gap_table =====
"""峰值缺口对拍表装配（子报告 B 第四节的数据源）。

口径（triton-simulator-optimizer 固化）：
  - 峰值对拍用**语义必需量**（非草图量——冗余由子报告 B 第一/二节回答，此处不重复计入）；
  - 理论速率分母取 chip_spec.py --json 的本机规格；
  - 理论时间 = kernel 语义总量 / 全芯片聚合理论速率；
    缺口 = (每核理论速率 − 每核实测速率) / 每核理论速率 ×100，禁止跨粒度比较；
    缺口 >10% 才归因（七类：跳读 / burst 不足 / 地址不对齐 / i64 emu / L2 命中率低 /
    他 pipe 拖后腿 / 队列深度）；≤10% → 该 pipe 判「达峰」；
  - 实测速率只接受 busy 窗口内的每核机读来源：--measured-rate 显式给定，或
    --board-json 中的 aiv_mte2/mte3_active_bw（parse_board.py 产物，取 --kernel
    指定 kernel 的 mean），或 resource_audit MFU。禁止乘核数转为聚合值；
    无来源的 pipe 实测填 null + reason，禁止估算。

语义量求值：kernel_sketch.json 的 exprs 为白名单表达式（数字/符号/四则/cdiv），
本脚本用 --symbols 提供的符号值机械求值，表达式越界（白名单外语法）拒绝执行。

pipe 映射（固定）：
  c_flop→CUBE  v_flop→VECTOR  gm_in→MTE2(装载)  gm_out→MTE3(写回)  fixp_bytes→FIXP
  （MTE1 与 MTE2 同为装载路径但分属 L1 层；sketch 无独立 L1 字节表达式时
   MTE1 行 workload=null + reason，可用 --extra-workload 'MTE1(C)=12345' 补充）

用法：
  python3 chip_spec.py --json > spec.json
  python3 peak_gap_table.py --spec spec.json --sketch kernel_sketch.json \
      --symbols '{"nseg":4,"in0_d2":1024}' --kernel <kernel名> \
      [--board-json parse_board.json] [--measured-rate "CUBE=120TFLOPS"] \
      [--extra-workload "MTE1(C)=4096"] [--gap-threshold 10] [--json out.json]

退出码：0=表格产出（含 null 行）；2=输入缺失 / 表达式越界。
仅依赖 Python 标准库。
"""


def parse_kv_pairs(s):
    """'CUBE=120TFLOPS,MTE2(V)=800GB/s' → {pipe: (value, unit)}"""
    out = {}
    if not s:
        return out
    for item in s.split(","):
        k, _, v = item.partition("=")
        m = re.match(r"\s*([0-9.]+)\s*([A-Za-z/]*)", v.strip())
        if not k.strip() or not m:
            raise ValueError(f"无法解析键值对: {item}")
        out[k.strip()] = (float(m.group(1)), m.group(2))
    return out


UNIT_SCALE = {
    "TFLOPS": 1e12,
    "GFLOPS": 1e9,
    "TB/S": 1e12,
    "GB/S": 1e9,
    "TBPS": 1e12,
    "GBPS": 1e9,
    "B/S": 1.0,
    "": 1.0,
}
WORKLOAD_UNIT = {
    "CUBE": "FLOP",
    "VECTOR": "FLOP",
    "MTE2": "B",
    "MTE3": "B",
    "FIXP": "B",
    "MTE1": "B",
}

# audit MFU 行 → peak_gap pipe 映射（第三优先级实测源）。
# 所有 audit 速率均为 busy 窗口内每核口径，禁止再乘核数。
# A4: L0C→GM 通道以 aic_fixpipe_ratio 记账 = FIXP≡MTE3(C) 的实测（见 main 内架构说明）
AUDIT_MAP = {
    "CUBE": "cube MMA(计算)",
    "MTE2(C)": "GM→L1",
    "FIXP": "L0C→GM",
    "MTE3(C)": "L0C→GM",
    "MTE2(V)": "GM→UB",
    "MTE3(V)": "UB→GM",
}


def gap_verdict(theo, meas, threshold):
    """返回 (achieved_pct, gap_pct, verdict)。

    实测 > 理论 110% 不是「达峰」而是口径异常信号（单位/来源/分母不一致），
    必须显式标注，禁止静默落入达峰（SKILL：禁止静默丢弃异常判定结果）。
    """
    if not (theo and meas):
        return None, None, "对拍不完整（理论或实测缺失），不判定"
    achieved = meas / theo * 100
    gap = (theo - meas) / theo * 100
    if achieved > 110:
        verdict = "实测超理论 110%：口径异常（单位/来源/分母需核对），不判达峰"
    elif gap <= threshold:
        verdict = "达峰（缺口 ≤ 阈值）"
    else:
        verdict = "缺口>阈值，需归因（七类见 SKILL）"
    return round(achieved, 2), round(gap, 2), verdict


def theoretical_time(workload, aggregate_rate):
    """理论时间(us) = kernel 总量 ÷ 全芯片聚合速率；0 是合法语义量，不是缺失。"""
    if workload is None or not aggregate_rate:
        return None
    return workload / aggregate_rate * 1e6


def rate_from_spec(pipe, spec, side_pref=None, scope="aggregate"):
    """chip_spec → 同粒度理论速率；scope=aggregate 或 per_core。

    side_pref 指定时只取该侧。每核口径缺少核数或 per_core_gbs 时返回
    None + reason，禁止用聚合值冒充每核值。
    """
    if scope not in ("aggregate", "per_core"):
        raise ValueError(f"未知速率粒度: {scope}")
    if pipe in ("CUBE", "VECTOR"):
        if pipe == "CUBE":
            value = spec.get("cube_peak_tflops_fp16_bf16_dense")
            note = f"cube 稠密峰值 {value} TFLOPS"
            count = spec.get("cube_core_cnt")
        else:
            value = spec.get("vector_tflops_fp32")
            note = f"vector fp32(FMA 假设) {value} TFLOPS"
            count = spec.get("vector_core_cnt")
        if not value:
            return None, f"chip_spec 无 {pipe} 峰值"
        rate = value * 1e12
        if scope == "per_core":
            if not count:
                return None, f"chip_spec 无 {pipe} 核数，不能换算每核理论速率"
            return rate / count, f"{note} ÷ {count} 核 = 每核 {rate / count:.3g}/s"
        return rate, f"{note}（全芯片聚合）"
    sides = [side_pref] if side_pref else ["C", "V"]
    for side in sides:
        key = f"{pipe}({side})"
        data = (spec.get("pipe_view") or {}).get(key) or {}
        if scope == "per_core" and data.get("per_core_gbs"):
            return data["per_core_gbs"] * 1e9, f"{key} 每核 {data['per_core_gbs']} GB/s"
        if scope == "aggregate" and data.get("aggregate_tbs"):
            note = f"{key} 聚合 {data['aggregate_tbs']} TB/s"
            if not side_pref:
                note += "（未指定侧型，取首个可用侧）"
            return data["aggregate_tbs"] * 1e12, note
    if side_pref:
        return None, f"chip_spec pipe_view 无 {pipe}({side_pref}) 的 {scope} 速率"
    return None, f"chip_spec pipe_view 无 {pipe} 的 {scope} 速率"


def peak_gap_table_main():
    ap = argparse.ArgumentParser(description="峰值缺口对拍表装配")
    ap.add_argument("--spec", required=True, help="chip_spec.py --json 产物")
    ap.add_argument("--sketch", required=True, help="kernel_sketch.json")
    ap.add_argument("--symbols", default="{}", help="符号值 JSON（表达式求值用）")
    ap.add_argument("--kernel", required=True, help="kernel 名（sketch kernels 键）")
    ap.add_argument(
        "--case",
        default=None,
        help="目标 case；使用 --audit-json 时必填并与 audit.case 完全一致",
    )
    ap.add_argument(
        "--expect-md5",
        default=None,
        help="目标代码 MD5（10–32 位）；缺省使用 sketch.code_md5_prefix",
    )
    ap.add_argument(
        "--side",
        default=None,
        choices=["C", "V"],
        help="仅输出该侧行（默认输出全部分侧行：MTE1(C)/MTE2(C)/MTE3(C)/"
        "MTE2(V)/MTE3(V)——mix kernel 的两侧流水独立对拍）",
    )
    ap.add_argument(
        "--board-json", default=None, help="parse_board.py 产物（V 侧实测带宽来源）"
    )
    ap.add_argument(
        "--audit-json",
        default=None,
        help="resource_audit JSON（CSV 审计忙时每核速率，第三优先级实测源）",
    )
    ap.add_argument(
        "--measured-rate",
        default=None,
        help="显式 busy 窗口每核实测速率 'pipe=值单位,...'，优先于 board-json",
    )
    ap.add_argument(
        "--extra-workload",
        default=None,
        help="补充语义量 'MTE1(C)=4096,...'（sketch 无该表达式时）",
    )
    ap.add_argument(
        "--gap-threshold",
        type=float,
        default=10.0,
        help="缺口归因阈值%%（默认 10；缺口 ≤ 阈值判达峰）",
    )
    ap.add_argument("--json", help="peak_gap.json 输出路径")
    a = ap.parse_args()

    for path, what in ((a.spec, "spec"), (a.sketch, "sketch")):
        if not os.path.isfile(path):
            sys.exit(f"[peak_gap] 缺少{what}: {path}")
    with open(a.spec, encoding="utf-8") as fh:
        spec = json.load(fh)
    with open(a.sketch, encoding="utf-8") as fh:
        sketch = json.load(fh)
    try:
        symbols = json.loads(a.symbols)
    except Exception as e:
        sys.exit(f"[peak_gap] --symbols 解析失败: {e}")
    try:
        measured_cli = parse_kv_pairs(a.measured_rate)
        extra_wl = parse_kv_pairs(a.extra_workload)
    except ValueError as e:
        sys.exit(f"[peak_gap] {e}")

    exprs = ((sketch.get("kernels") or {}).get(a.kernel) or {}).get("exprs") or {}
    if not exprs:
        sys.exit(f"[peak_gap] sketch 无 kernels.{a.kernel}.exprs")
    fingerprint = sketch.get("code_md5_prefix")
    expected_fingerprint = a.expect_md5 or fingerprint
    if a.expect_md5 and fingerprint and not md5_prefix_match(a.expect_md5, fingerprint):
        sys.exit("[peak_gap] --expect-md5 与 sketch.code_md5_prefix 不一致或格式无效")
    audit = None
    audit_rejected_reason = None
    if a.audit_json:
        try:
            with open(a.audit_json, encoding="utf-8") as fh:
                audit = json.load(fh)
        except Exception as e:
            sys.exit(f"[peak_gap] audit-json 解析失败: {e}")
        audit_rejected_reason = audit_identity_error(
            audit, a.kernel, a.case, expected_fingerprint
        )

    # 分侧行：mix kernel 的 MTE2/MTE3 分 C/V 侧（split 架构两侧独立流水），
    # 每行理论/实测/语义量严格同侧——跨侧对拍（C 理论 × V 实测）口径无效。
    # sketch 表达式为 kernel 级总量，分侧语义量由 --extra-workload 显式补入。
    # ⚠ A3 架构事实：FIXP ≡ MTE3(C)（fixpipe 直写 GM，物理走 MTE3 写出链路）——
    #   不单独出 MTE3(C) 行，FIXP 行理论取 MTE3(C) HBM 写出速率。
    # ⚠ V 侧理论分母（pipe_view）缺失时不出 V 侧单独行——V 侧看法 = HBM 共享合并行
    #   （单列「不判定」无意义，合并行已含 V 侧实测分解）。
    is_a3 = "950" not in (spec.get("soc") or "")

    def eval_expr(pipe, expr_key):
        row_w = {
            "pipe": pipe,
            "workload_expr": exprs.get(expr_key),
            "workload": None,
            "workload_unit": WORKLOAD_UNIT.get(pipe.split("(")[0], "B"),
        }
        if exprs.get(expr_key):
            try:
                row_w["workload"] = safe_eval(exprs[expr_key], symbols)
            except ValueError as e:
                sys.exit(f"[peak_gap] {pipe} 语义量求值失败: {e}")
        return row_w

    side_workload_note = (
        "sketch 表达式为 kernel 级总量不可分侧；用 --extra-workload 显式补入各侧语义量"
    )
    rows = []
    side_pool = {}  # 未单独出列的侧行（V 理论缺失），供合并行聚合
    # 计算 pipe（无侧别）
    for pipe, expr_key in (("CUBE", "c_flop"), ("VECTOR", "v_flop")):
        rows.append(eval_expr(pipe, expr_key))
    # 搬运 pipe（强制分侧；V 侧理论缺失不入列、进 side_pool）
    for pipe in (
        "MTE1(C)",
        "MTE2(C)",
        "FIXP" if is_a3 else "MTE3(C)",
        "MTE2(V)",
        "MTE3(V)",
    ):
        r = eval_expr(pipe, None)
        r["workload_note"] = side_workload_note
        rows.append(r)
    if not is_a3:
        rows.append(eval_expr("FIXP", "fixp_bytes"))
    else:
        for r in rows:
            if r["pipe"] == "FIXP":
                r["workload_expr"] = exprs.get("fixp_bytes")
                if exprs.get("fixp_bytes"):
                    r["workload"] = safe_eval(exprs["fixp_bytes"], symbols)

    for row in rows:
        pipe = row["pipe"]
        base = pipe.split("(")[0]
        side = pipe.split("(")[1][0] if "(" in pipe else None
        # 缺口只比较忙时每核效率；理论时间仍用 kernel 总量 ÷ 全芯片聚合速率。
        theory_base = "MTE3" if (is_a3 and pipe == "FIXP") else base
        rate, note = rate_from_spec(theory_base, spec, side_pref=side, scope="per_core")
        aggregate_rate, _ = rate_from_spec(
            theory_base, spec, side_pref=side, scope="aggregate"
        )
        if is_a3 and pipe == "FIXP":
            note += "（A3: FIXP≡MTE3(C)，fixpipe 直写 GM 走 HBM 写出链路）"
        row["theoretical_rate"] = rate
        row["theoretical_aggregate_rate"] = aggregate_rate
        row["theoretical_per_core"] = rate
        row["rate_scope"] = "per_core"
        row["theoretical_note"] = note
        pv = (
            (spec.get("pipe_view") or {}).get(f"{theory_base}({side})")
            if side
            else None
        )
        if pv and pv.get("hbm_shared"):
            row["theoretical_note"] += "（⚠ 与对侧共享 HBM，单侧非独立预算）"
        row["theoretical_time_us"] = theoretical_time(row["workload"], aggregate_rate)
        row["theoretical_time_scope"] = "kernel_total / full_chip_aggregate"
        # 自动实测源均为每核均值；显式 --measured-rate 也必须传每核值。
        mr, munit = measured_cli.get(pipe, (None, None))
        if mr is not None:
            row["measured_rate"] = mr * UNIT_SCALE.get(munit.upper(), 1.0)
            row["measured_scope"] = "per_core"
            row["measured_source"] = f"--measured-rate ({munit or 'raw'}, per-core)"
        elif a.board_json and side == "V" and base in ("MTE2", "MTE3"):
            try:
                with open(a.board_json, encoding="utf-8") as fh:
                    board = json.load(fh)
            except Exception as e:
                sys.exit(f"[peak_gap] board-json 解析失败: {e}")
            col = {
                "MTE2": "aiv_mte2_active_bw(GB/s)",
                "MTE3": "aiv_mte3_active_bw(GB/s)",
            }[base]
            for k in board.get("kernels", []):
                if k.get("op_name") == a.kernel and k.get("vec"):
                    v = (k["vec"].get(col) or {}).get("mean")
                    if v:
                        row["measured_rate"] = v * 1e9
                        row["measured_scope"] = "per_core"
                        row["measured_source"] = f"board {col} mean（活跃核每核均值）"
                    break
        if row.get("measured_rate") is None:
            row["measured_rate"] = None
            row["measured_note"] = (
                "board 无 C 侧 active_bw 列"
                if side == "C"
                else "board 该 kernel 无 aiv_active_bw；可用每核 "
                "--measured-rate 或 --audit-json 补充"
            )
        # CSV 审计速率均为 busy 窗口内每核口径，禁止再乘核数。
        if row.get("measured_rate") is None and a.audit_json and pipe in AUDIT_MAP:
            if audit_rejected_reason:
                # 旧清单或异 kernel/case/代码指纹一律 fail-closed，禁止取错速率。
                row["measured_rate"] = None
                row["audit_rejected_reason"] = audit_rejected_reason
                row["measured_note"] = f"audit 未采用：{audit_rejected_reason}"
            else:
                audit_name = AUDIT_MAP[pipe]
                for entry in audit.get("speed") or []:
                    if len(entry) >= 2 and entry[0] == audit_name:
                        match = re.match(r"\s*([0-9.]+)\s*([A-Za-z/]+)", str(entry[1]))
                        if not match:
                            break
                        row["measured_rate"] = float(match.group(1)) * UNIT_SCALE.get(
                            match.group(2).upper(), 1.0
                        )
                        row["measured_scope"] = "per_core"
                        row["measured_note"] = f"CSV 审计 MFU 忙时每核 {entry[1]}"
                        row["measured_source"] = "resource_audit MFU"
                        break
        # 缺口 = 理论速率未达成比例 = (理论 − 实测)/理论 ×100
        theo, meas = row["theoretical_rate"], row.get("measured_rate")
        row["achieved_pct"], row["gap_pct"], row["verdict"] = gap_verdict(
            theo, meas, a.gap_threshold
        )
        # V 侧单独行出列条件：理论分母存在；缺失 → 记 side_pool（由 HBM 合并行承载，
        # V 侧的看法 = 合并行）。出列过滤推迟到 extra-workload 合并之后执行。
        if side == "V" and not row["theoretical_rate"]:
            side_pool[pipe] = row
    # extra workload（按 pipe 名合并进已有行，不重复出列；无对应行才追加）
    by_pipe = {r["pipe"]: r for r in rows}
    for key, (v, _u) in extra_wl.items():
        tgt = by_pipe.get(key)
        if tgt is not None:
            tgt["workload"] = v
            tgt["workload_expr"] = "(extra-workload)"
            tgt.pop("workload_note", None)
            if tgt.get("theoretical_aggregate_rate"):
                tgt["theoretical_time_us"] = v / tgt["theoretical_aggregate_rate"] * 1e6
            continue
        base = key.split("(")[0]
        side = key.split("(")[1][0] if "(" in key else None
        rate, note = rate_from_spec(base, spec, side_pref=side, scope="per_core")
        aggregate_rate, _ = rate_from_spec(
            base, spec, side_pref=side, scope="aggregate"
        )
        rows.append(
            {
                "pipe": key,
                "workload_expr": "(extra-workload)",
                "workload": v,
                "workload_unit": "B",
                "theoretical_rate": rate,
                "theoretical_aggregate_rate": aggregate_rate,
                "theoretical_note": note,
                "rate_scope": "per_core",
                "theoretical_time_us": v / aggregate_rate * 1e6
                if aggregate_rate
                else None,
                "measured_rate": None,
                "gap_pct": None,
                "verdict": "补充行，对拍不完整",
            }
        )

    # V 侧理论缺失行出列过滤（合并完成后执行）
    pooled = {id(v) for v in side_pool.values()}
    rows = [r for r in rows if id(r) not in pooled]

    # HBM 合并行只保留全芯片理论封顶和总语义量。单侧实测已统一为每核值，
    # 没有同网格聚合实测时禁止直接相加，更禁止与全芯片理论值计算缺口。
    by_pipe = {r["pipe"]: r for r in rows}
    for base in ("MTE2", "MTE3"):
        rc = by_pipe.get(f"{base}(C)")
        if base == "MTE3" and rc is None and is_a3:
            rc = by_pipe.get("FIXP")
        rv = by_pipe.get(f"{base}(V)") or side_pool.get(f"{base}(V)")
        if not rc and not rv:
            continue
        caps, cap_notes = [], []
        for side in ("C", "V"):
            entry = (spec.get("pipe_view") or {}).get(f"{base}({side})")
            if entry and entry.get("hbm_shared") and entry.get("aggregate_tbs"):
                caps.append(entry["aggregate_tbs"])
                cap_notes.append(f"{side}侧 {entry['aggregate_tbs']}")
        if not caps:
            continue
        cap = min(caps) * 1e12
        wl_values = [r["workload"] for r in (rc, rv) if r and r.get("workload") is not None]  # fmt: skip
        workload = sum(wl_values) if wl_values else None
        note = (
            f"HBM 共享封顶 = min({', '.join(cap_notes)}) TB/s（两侧合并，不分侧叠加）"
        )
        if not rv or not (spec.get("pipe_view") or {}).get(f"{base}(V)"):
            note += "；⚠ V 侧 pipe_view 缺失，封顶取可用侧口径"
        rows.append(
            {
                "pipe": f"{base}(C+V)",
                "workload_expr": "(C/V 侧合并)",
                "workload": workload,
                "workload_unit": "B",
                "workload_note": "两侧通道量之和" if workload is not None else None,
                "theoretical_rate": cap,
                "theoretical_aggregate_rate": cap,
                "rate_scope": "aggregate",
                "theoretical_note": note,
                "theoretical_time_us": theoretical_time(workload, cap),
                "measured_rate": None,
                "measured_scope": None,
                "measured_source": None,
                "measured_note": "单侧实测为每核口径，缺少同网格聚合实测；禁止直接相加或跨粒度计算缺口",
                "gap_pct": None,
                "verdict": "对拍不完整（缺同粒度聚合实测），不判定",
            }
        )

    if a.side:  # --side 过滤：无侧别行（CUBE/VECTOR/FIXP）保留，另一侧行剔除
        rows = [
            r
            for r in rows
            if "(" not in r["pipe"] or r["pipe"].split("(")[1][0] == a.side
        ]

    for row in rows:
        row.setdefault("achieved_pct", None)

    out = {
        "kernel": a.kernel,
        "soc": spec.get("soc"),
        "code_md5_prefix": fingerprint,
        "gap_threshold_pct": a.gap_threshold,
        "note": (
            "语义必需量口径（搬运行为分侧对拍，sketch 总量不可分侧时用 "
            "--extra-workload 补入）；缺口=(理论−实测)/理论×100（正=未达理论）；"
            ">阈值归因七类，≤阈值达峰"
        ),
        "rows": rows,
    }
    if a.audit_json:
        out["audit_identity"] = {
            "accepted": audit_rejected_reason is None,
            "reason": audit_rejected_reason,
            "expected_case": a.case,
            "expected_code_md5": expected_fingerprint,
        }
    for r in rows:
        w = f"{r['workload']:.4g}{r['workload_unit']}" if r["workload"] else "—"
        t = f"{r['theoretical_rate']:.3g}/s" if r["theoretical_rate"] else "—"
        m = f"{r['measured_rate']:.3g}/s" if r.get("measured_rate") else "—"
        g = f"{r['gap_pct']:+.1f}%" if r["gap_pct"] is not None else "—"
        print(
            f"[peak_gap] {r['pipe']:<10} 语义量={w:<14} 理论={t:<14} "
            f"实测={m:<14} 缺口={g:<9} {r['verdict']}"
        )
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=1)
        print(f"[json] {a.json}")
