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
"""A2/A5：IR 位置、双缓冲、结构清单与重复读取证。"""

from collections import defaultdict
from pathlib import Path
import argparse
import collections
import csv
import glob
import json
import os
import re
import sys
import time

# ===== ir_loc_resolver =====
"""IR #loc 锚点 → 源码行定位表（ttir / ttadapter / last_pass.mlir 通用）。

skill 3A.1「逐行 IR 形态核对」的脚本化：把每条 MLIR 操作的 #locN 解析回
源文件:行:列，并按标量降级形态归类（指针张量 gather / 逐元素算术 /
cumsum / 常量未标记），产出可直接贴进 §4.5 报告的定位表。

用法:
  ir_loc_resolver.py <kernel.mlir> [--op tt.load ...] [--gather-only] [--top N]
                     [--json [out.json]]  # 不带路径：JSON stdout；带路径：保留文本并落盘

输出三段：
  1) loc 统计（#loc 定义数 / 含 callsite 链解析数）
  2) 逐 op 定位表：mlir 行 | op | #locN | 源文件:行:列 | 源码语句
  3) 标量降级形态归类汇总：各形态命中的 op 数 + 源码行清单（去重）
"""

LOC_DEF = re.compile(r'^#loc(\d+)\s*=\s*loc\("([^"]+)":(\d+):(\d+)\)')
LOC_CALLSITE = re.compile(r"^#loc(\d+)\s*=\s*loc\(callsite\(#loc(\d+) at #loc(\d+)\)\)")
LOC_FUSED = re.compile(r"^#loc(\d+)\s*=\s*loc\(fused\[#loc(\d+)(?:, #loc\d+)*\]\)")
LOC_USE = re.compile(r"loc\(#loc(\d+)\)")
GATHER_TYPE = re.compile(r"tensor<\d+x!tt\.ptr")
SCALAR_ARITH = re.compile(
    r"arith\.(minsi|minf|maxsi|maxf|cmpf|cmpi|select|andi|ori|xori)\b"
)
FILE_LINES = {}


def load_locs(path):
    """解析 #loc 定义（含 callsite/fused 链）→ {id: (file, line, col)}。"""
    defs, chains = {}, {}
    with open(path, encoding="utf-8", errors="replace") as f:
        for raw in f:
            m = LOC_DEF.match(raw)
            if m:
                defs[int(m.group(1))] = (m.group(2), int(m.group(3)), int(m.group(4)))
                continue
            c = LOC_CALLSITE.match(raw)
            if c:
                chains[int(c.group(1))] = int(c.group(2))
                continue
            fz = LOC_FUSED.match(raw)
            if fz:
                chains[int(fz.group(1))] = int(fz.group(2))
    resolved = dict(defs)
    for cid, tgt in chains.items():
        if tgt in defs:
            resolved[cid] = defs[tgt]
    return resolved, len(defs)


def src_stmt(path, line, maxlen=72):
    try:
        if path not in FILE_LINES:
            with open(path, encoding="utf-8", errors="replace") as f:
                FILE_LINES[path] = f.readlines()
        ls = FILE_LINES[path]
        if 1 <= line <= len(ls):
            s = ls[line - 1].strip()
            return s if len(s) <= maxlen else s[: maxlen - 1] + "…"
    except Exception:
        pass
    return ""


def op_name(code):
    m = re.search(r"=\s*(tt\.[\w.]+|scf\.[\w.]+|arith\.[\w.]+|func\.[\w.]+)", code)
    if m:
        return m.group(1)
    m = re.match(r"\s*(tt\.[\w.]+|scf\.[\w.]+|arith\.[\w.]+|cf\.[\w.]+|return)\b", code)
    return m.group(1) if m else ""


def _ir_loc_analysis(mlir, ops, gather_only, top):
    """构造 locate 的唯一结果，文本与 JSON 两种视图共用过滤和归类口径。"""
    locs, n_defs = load_locs(mlir)
    rows = []
    with open(mlir, encoding="utf-8", errors="replace") as f:
        for no, raw in enumerate(f, 1):
            m = LOC_USE.search(raw)
            if not m:
                continue
            lid = int(m.group(1))
            code = raw.rstrip()
            rows.append(
                {
                    "line": no,
                    "lid": lid,
                    "op": op_name(code.strip()),
                    "gather": bool(GATHER_TYPE.search(raw)),
                    "scalar_arith": bool(SCALAR_ARITH.search(raw)),
                    "cumsum": "cumsum" in raw,
                    "tgt": locs.get(lid),
                    "code": code.strip()[:80],
                }
            )
    all_rows = rows  # 形态归类基于全量行，不受表格过滤影响
    if ops:
        rows = [r for r in rows if r["op"] in ops]
    if gather_only:
        rows = [
            r
            for r in rows
            if r["gather"]
            and r["op"] in ("tt.load", "tt.store", "tt.splat", "tt.addptr")
        ]

    def source(r):
        if not r["tgt"]:
            return None
        f0, l0, c0 = r["tgt"]
        return {"file": f0, "line": l0, "column": c0, "statement": src_stmt(f0, l0)}

    selected = []
    for r in rows[:top]:
        item = {k: v for k, v in r.items() if k != "tgt"}
        item["source"] = source(r)
        selected.append(item)

    cats = [
        (
            "指针张量 gather（tt.load/store tensor<Nx!tt.ptr>）",
            [r for r in all_rows if r["gather"] and r["op"] in ("tt.load", "tt.store")],
        ),
        (
            "指针张量构造（splat/addptr tensor<Nx!tt.ptr>，gather 的前驱）",
            [
                r
                for r in all_rows
                if r["gather"] and r["op"] in ("tt.splat", "tt.addptr")
            ],
        ),
        (
            "逐元素 i32/f32 比较-算术（minsi/minf/cmp/select）",
            [r for r in all_rows if r["scalar_arith"]],
        ),
        ("一维 cumsum / 标量归约", [r for r in all_rows if r["cumsum"]]),
    ]
    categories = []
    for title, rs in cats:
        seen = {}
        for r in rs:
            src = source(r)
            if src:
                seen[(src["file"], src["line"])] = src
        categories.append(
            {"title": title, "op_count": len(rs), "source_lines": list(seen.values())}
        )
    return {
        "mlir": os.path.abspath(mlir),
        "loc_stats": {
            "definitions": n_defs,
            "resolved": len(locs),
            "reference_rows": len(all_rows),
        },
        "filters": {"ops": ops, "gather_only": gather_only, "top": top},
        "matched_rows": len(rows),
        "rows": selected,
        "categories": categories,
    }


def _print_ir_loc_text(result):
    stats = result["loc_stats"]
    print(
        f"## loc 统计：#loc 定义 {stats['definitions']}，可解析锚点 {stats['resolved']}，"
        f"引用行 {stats['reference_rows']}"
    )
    rows = result["rows"]
    display_count = min(result["matched_rows"], result["filters"]["top"])
    print(f"\n## 逐 op 定位表（{display_count}/{result['matched_rows']} 行）")
    print(f"{'mlir行':>7} | {'op':<22} | {'#loc':>5} | {'源文件:行:列':<28} | 源码语句")
    for r in rows:
        if r["source"]:
            src = r["source"]
            fl = f"{os.path.basename(src['file'])}:{src['line']}:{src['column']}"
            st = src["statement"]
        else:
            fl, st = "（未解析）", ""
        print(f"{r['line']:>7} | {r['op']:<22} | #{r['lid']:>4} | {fl:<28} | {st}")
    print("\n## 标量降级形态归类汇总")
    for category in result["categories"]:
        # 保留旧文本视图按 basename+line 去重的口径；JSON 仍保留完整文件路径。
        sources = {}
        for src in category["source_lines"]:
            sources[(os.path.basename(src["file"]), src["line"])] = src
        print(
            f"- {category['title']}：{category['op_count']} 个 op，命中源码行 {len(sources)} 处"
        )
        for (_, line), src in sorted(sources.items(), key=lambda item: item[0][1])[:12]:
            print(f"    {os.path.basename(src['file'])}:{line:<5} | {src['statement']}")


def ir_loc_resolver_main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mlir")
    ap.add_argument(
        "--op",
        action="append",
        default=[],
        help="只看指定 op（可多次，如 --op tt.load --op scf.for）",
    )
    ap.add_argument(
        "--gather-only", action="store_true", help="只列指针张量 gather 相关行"
    )
    ap.add_argument("--top", type=int, default=60)
    ap.add_argument(
        "--json",
        nargs="?",
        const="-",
        default=None,
        help="机读 JSON；不带路径时仅写 stdout，带路径时保留文本并落盘",
    )
    a = ap.parse_args()
    result = _ir_loc_analysis(a.mlir, a.op, a.gather_only, a.top)
    if a.json == "-":
        print(json.dumps(result, ensure_ascii=False, indent=1))
        return
    _print_ir_loc_text(result)
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=1)
        print(f"[json] {a.json}")


# ===== dual_buffer_vars =====
"""双流水源码变量统计：统计源代码中的变量是否形成双流水。

硬判据（用户定义）：某变量对应的缓冲拿到 **≥2 个互不相同的地址** 才算双流水成立——
  - 双参数 pointer_cast(offA, offB) 且 offA != offB：编译器原生乒乓对（最强证据）；
  - 跨多个 pointer_cast op 出现 ≥2 个不同偏移：多实例地址（次强）；
  - 只有 1 个地址、或多个 op 地址全相同：**不算**（两个地址必须不同）。

输入：bishengir --mlir-print-debuginfo 的全量 dump（含 pointer_cast + loc 源码行）。
      ir_replay.py 的产物 <kernel>_last_pass_mb.mlir.full 即此格式（multibuffer=True 口径）。

用法:
  dual_buffer_vars.py <dump1.txt> [dump2.txt ...] [--src <impl.py>] [--json out.json] [--quiet]
  # --src 提供源码文件时，行号解析为变量名（取该行 `var = ...` 的左值）；缺省用 file:line 标签
"""

PC_DUAL = re.compile(
    r"pointer_cast\(%c(\d+)_i64,\s*%c(\d+)_i64\)\s*:\s*memref<([^,>]+),\s*"
    r'#hivm\.address_space<(\w+)>>\s*loc\("([^"]+)":(\d+):(\d+)\)'
)
PC_SINGLE = re.compile(
    r"pointer_cast\(%c(\d+)_i64\)\s*:\s*memref<([^,>]+),\s*"
    r'#hivm\.address_space<(\w+)>>\s*loc\("([^"]+)":(\d+):(\d+)\)'
)

LHS = re.compile(r"^\s*(?:%[0-9]+\s*=\s*)?([A-Za-z_]\w*)\s*(?::[^=]+)?=(?!=)")

_src_lines_cache = {}


def src_var(path, line):
    """源码行 → 左值变量名（无赋值语句则 None）。"""
    key = (path, line)
    if key not in _src_lines_cache:
        try:
            if path not in _src_lines_cache.get("__files__", {}):
                with open(path, encoding="utf-8", errors="replace") as f:
                    _src_lines_cache.setdefault("__files__", {})[path] = f.readlines()
            ls = _src_lines_cache["__files__"][path]
            _src_lines_cache[key] = ls[line - 1] if 1 <= line <= len(ls) else ""
        except Exception:
            _src_lines_cache[key] = ""
    m = LHS.match(_src_lines_cache[key] or "")
    return m.group(1) if m else None


def parse_dump(path):
    """dump → {kernel, vars: {(file,line): {var, shape, space, ops, dual_pairs,
    same_addr_duals, offsets}}}（按 kernel 从文件名或 module 名取）。
    """
    txt = open(path, encoding="utf-8", errors="replace").read()
    ctx_counts = {}
    # 本 kernel 已有 multi_buffer 标记的空间分布（识别枝5：某空间被溢出回退整组关闭）
    import re as _re2
    import collections as _cl

    mark_spaces = set(
        _re2.findall(
            r"annotation\.mark \%\d+ \{hivm\.multi_buffer = \d+ : i32\} : "
            r"memref<[^,>]+,\s*#hivm\.address_space<(\w+)>>",
            txt,
        )
    )
    kn = os.path.basename(path)
    # kernel 名算子无关：优先文件名主干（<kernel>_last_pass[_mb].mlir[.full] 产物命名），
    # 否则取 dump 内首个 func 名，再退化文件名（旧版硬编码 _gdnv_\w+_kernel，已废弃）
    base = re.sub(r"_last_pass(?:_mb)?\.mlir(?:\.\w+)?$", "", kn)
    if base != kn:
        kernel = base
    else:
        m = re.search(r"func\.func\s+(?:private\s+)?@([\w]+)", txt[:20000])
        kernel = m.group(1) if m else kn
    vars_ = defaultdict(
        lambda: {
            "ops": 0,
            "dual_pairs": 0,
            "same_addr_duals": 0,
            "offsets": set(),
            "shape": None,
            "space": None,
            "inplace_ctx": 0,
            "copy_ctx": 0,
        }
    )
    # locN → (file,line) 映射，用于统计每源码行的 IR 形态（判 mark 决策树挂枝）
    loc2line = {}
    for m2 in re.finditer(r'#loc(\d+) = loc\("([^"]+)":(\d+):\d+\)', txt):
        loc2line[int(m2.group(1))] = (m2.group(2), int(m2.group(3)))
    for ol in txt.splitlines():
        m2 = re.search(r"loc\(#[a-z]*(\d+)\)", ol)
        if not m2:
            continue
        key = loc2line.get(int(m2.group(1)))
        if not key:
            continue
        if "materialize_in_destination" in ol:
            ctx_counts.setdefault(key, {}).setdefault("inplace", 0)
            ctx_counts[key]["inplace"] += 1
        elif "memref.copy" in ol or "ND2NZ" in ol or "hivm.hir.load" in ol:
            ctx_counts.setdefault(key, {}).setdefault("copy", 0)
            ctx_counts[key]["copy"] += 1
    for a, b, shape, space, f, ln, col in PC_DUAL.findall(txt):
        v = vars_[(f, int(ln))]
        c = ctx_counts.get((f, int(ln)), {})
        if c.get("inplace"):
            v["inplace_ctx"] = 1
        if c.get("copy"):
            v["copy_ctx"] = 1
        v["ops"] += 1
        v["offsets"] |= {int(a), int(b)}
        v["shape"], v["space"] = shape, space
        if int(a) != int(b):
            v["dual_pairs"] += 1
        else:  # 硬判据防护：双参数同址不算双流水
            v["same_addr_duals"] += 1
    for off, shape, space, f, ln, col in PC_SINGLE.findall(txt):
        v = vars_[(f, int(ln))]
        v["ops"] += 1
        v["offsets"].add(int(off))
        if v["shape"] is None:
            v["shape"], v["space"] = shape, space
        c = ctx_counts.get((f, int(ln)), {})
        if c.get("inplace"):
            v["inplace_ctx"] = 1
        if c.get("copy"):
            v["copy_ctx"] = 1
    return kernel, vars_, mark_spaces


def judge(v):
    """硬判据：≥2 个互不相同地址。"""
    n = len(v["offsets"])
    if v["dual_pairs"] > 0:
        return "双流水成立（双缓冲对）"
    if n >= 2:
        return "双流水成立（跨op多副本）"
    if v["same_addr_duals"] > 0 and n == 1:
        return "不成立（双参数同址，两地址必须不同）"
    return "不成立（单副本）"


def buf_bytes(shape):
    """memref 形状 → 字节数（f32/i32=4，bf16/f16=2）。"""
    try:
        parts = shape.split("x")
        n = 1
        for d in parts[:-1]:
            n *= int(d)
        dt = parts[-1]
        return n * (2 if ("bf16" in dt or "f16" in dt) else 4)
    except Exception:
        return None


def unmarked_reason(v, mark_spaces=()):
    """未双缓冲原因（据 MarkMultiBuffer.cpp 决策树 + IR 形态 + 标记空间分布）：
    返回 (原因, 是否应双未双)。大且热的搬运/物化缓冲 → 应双未双（重点）。
    """
    size = buf_bytes(v.get("shape") or "")
    space = v.get("space") or ""
    # 枝5识别：本 kernel 有标记但全落其它空间 → 本空间被溢出回退整组关闭
    gate5 = mark_spaces and space not in mark_spaces
    if v.get("inplace_ctx"):
        hot = v["ops"] >= 3 and (size or 0) >= 8192
        if gate5 and hot:
            return (
                f"UB/L1 溢出回退整组关闭（{space} 组无任何标记，源码 disableMultiBufferOnXX）",
                True,
            )
        return (
            f"原地物化（根非独立 alloc，mark 枝2 排除；{(size or 0) // 1024}KB×{v['ops']}次）",
            hot,
        )
    if v.get("copy_ctx"):
        if (size or 0) >= 8192 and v["ops"] >= 5:
            if gate5:
                return (
                    f"{space} 空间多缓冲被溢出回退整组关闭（本 kernel 标记全落 {mark_spaces}）",
                    True,
                )
            return (
                f"搬运目的地未获标（{(size or 0) // 1024}KB 热缓冲，疑循环类型限制）",
                True,
            )
        return (f"小搬运缓冲（{size}B，多为循环外不变量，乒乓收益可忽略）", False)
    if size is not None and size <= 4096:
        return (f"小缓冲（{size}B），乒乓收益可忽略", False)
    if v["ops"] <= 2:
        return ("低频访问", False)
    return ("计算型/标量值（无搬运 op 挂钩，mark 枝1 不适用）", False)


def dual_buffer_vars_main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dumps", nargs="+", help="全量 dump（--mlir-print-debuginfo）文件")
    ap.add_argument("--src", default=None, help="源码 .py（行号→变量名）")
    ap.add_argument("--json", default=None)
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()

    out = {}
    for path in a.dumps:
        kernel, vars_, mark_spaces = parse_dump(path)
        rows = []
        for (f, ln), v in sorted(
            vars_.items(),
            key=lambda kv: -(kv[1]["dual_pairs"] or len(kv[1]["offsets"])),
        ):
            name = src_var(a.src or f, ln) if (a.src or os.path.exists(f)) else None
            offs = sorted(v["offsets"])
            verdict = judge(v)
            reason, should = (
                unmarked_reason(v, mark_spaces)
                if verdict.startswith("不成立")
                else ("", False)
            )
            rows.append(
                {
                    "var": name,
                    "line": ln,
                    "src": f"{os.path.basename(f or a.src or '?')}:{ln}",
                    "shape": v["shape"],
                    "space": v["space"],
                    "ops": v["ops"],
                    "size_bytes": buf_bytes(v.get("shape") or ""),
                    "distinct_addrs": len(offs),
                    "dual_pairs": v["dual_pairs"],
                    "same_addr_duals": v["same_addr_duals"],
                    "delta_bytes": ([offs[1] - offs[0]] if len(offs) == 2 else None),
                    "offsets": offs[:8],
                    "verdict": verdict,
                    "reason": reason,
                    "should_dual": should,
                }
            )
        ok = [r for r in rows if r["verdict"].startswith("双流水成立")]
        out[kernel] = {
            "vars_total": len(rows),
            "dual_ok": len(ok),
            "mark_spaces": sorted(mark_spaces),
            "vars": rows,
        }
        if not a.quiet:
            print(f"===== {kernel}: {len(ok)}/{len(rows)} 个源码行变量双流水成立 =====")
            print(
                f"{'变量':<10} {'行':>5} {'空间':<5} {'副本数':>4} {'双缓冲对':>5} {'间距B':>8}  判定"
            )
            for r in rows:
                d = (
                    r["delta_bytes"][0]
                    if r["delta_bytes"]
                    else ("—" if r["dual_pairs"] else "")
                )
                print(
                    f"{(r['var'] or '?'):<10} L{r['line']:<4} {r['space'] or '?':<5} "
                    f"{r['distinct_addrs']:>4} {r['dual_pairs']:>4} {str(d):>8}  {r['verdict']}"
                )
            print()
    if a.json:
        json.dump(out, open(a.json, "w"), ensure_ascii=False, indent=1)
        if not a.quiet:
            print(f"[json] {a.json}")


# ===== last_pass_inventory =====
"""last_pass.mlir 编译后 intrinsic 清单分析（片上层实现量/速率归因输入）。

方法论（2026-10-26 固化，用户指正驱动）：
- GM 层实现量用 ttir 解析（pipe_time_model.ir_traffic，形状清晰、循环内外可判）
- 片上层用 last_pass intrinsic call 清单——set_l1(UB→L1 预载)/fixpipe(L0C→UB 排流)/
  nd2nz(转置读通道)/vcast(数值重铸) 是编译器结构的唯一证据源，ttir 完全不可见

输出：逐 pipe 的 call 站点数、静态形状证据、（可选）与 instr_exe.csv 实测指令数
的交叉倍数（子 tile 化程度）。纯 stdlib，无 torch 依赖。
"""

# intrinsic 名前缀 → (pipe, 语义)。顺序敏感（前缀匹配，先专后通）。
INTRINSIC_MAP = [
    ("load_gm_to_ubuf", "MTE2", "GM→UB 读"),
    ("nd2nz", "MTE2", "GM→UB 转置读（硬件转置通道）"),
    ("nz2nd", "MTE2", "GM→UB 转置读"),
    ("set_l1", "MTE1", "UB→L1 dot 操作数预载（编译器新增层）"),
    ("load_l1", "MTE1", "L1 相关"),
    ("fixpipe", "FIXP", "L0C→UB dot 输出排流（编译器新增层）"),
    ("store_ubuf_to_gm", "MTE3", "UB→GM 写"),
    ("mma_tile", "CUBE", "dot（_ta=转置A）"),
    ("mmad", "CUBE", "dot"),
    ("set_flag", "SYNC", "同步"),
    ("wait_flag", "SYNC", "同步"),
    ("SET.FLAG", "SYNC", "同步"),
    ("WAIT.FLAG", "SYNC", "同步"),
    ("BARRIER", "SYNC", "同步"),
]

DT_SIZE = {
    "bf16": 2,
    "f16": 2,
    "fp16": 2,
    "f32": 4,
    "fp32": 4,
    "i32": 4,
    "i64": 8,
    "u32": 4,
    "i8": 1,
}
MEMREF_RE = re.compile(r"memref<([0-9x?]+)x?([a-z0-9]*)")
CALL_RE = re.compile(r"func\.call @([a-zA-Z_0-9]+)")
# A5 最终 IR 已降到 LLVM dialect，intrinsic 是 op 而非 func.call，例如：
# "hivm_regbaseintrins.intr.hivm.vadd.s.x"(...) : (...) -> (...)
INTRINSIC_OP_RE = re.compile(r'"([a-zA-Z_0-9.]*\.intr\.[a-zA-Z_0-9.]+)"')


def classify(name):
    # 去掉 A5 op 的 dialect 前缀，保留 vadd/vlds/vsts 等硬件语义名。
    short_name = name.split(".intr.hivm.", 1)[-1]
    for pref, pipe, sem in INTRINSIC_MAP:
        if pref in short_name:
            return pipe, sem
    if (
        short_name.startswith(("v", "plt", "pge"))
        or "broadcast_scalar" in short_name
        or short_name.startswith("vcast")
    ):
        return "VECTOR", "向量算术/铸型/向量访存"
    return "ADDR", "地址算术/控制（标量编排侧）"


def kernel_body(lines, kernel_hint=None):
    """截取目标 kernel；A5 多 outlined llvm.func 聚合为整个 module。"""
    funcs = []  # (name, start, end)
    for i, line in enumerate(lines):
        m = re.match(r"\s*(?:func|llvm)\.func (?:private )?@([a-zA-Z_0-9]+)\(", line)
        if m:
            funcs.append([m.group(1), i, None])
        elif funcs and funcs[-1][2] is None and line.rstrip() == "}":
            funcs[-1][2] = i
    if kernel_hint:
        for f in funcs:
            if f[0] == kernel_hint:
                return f
    if any(re.match(r"\s*llvm\.func", line) for line in lines):
        # 最终 LLVM IR 会把一个 Triton kernel 拆成多个 outlined vector func；
        # 只取首个 func 会漏掉绝大部分 intrinsic，因此按 module 聚合。
        return ["llvm.module", 0, len(lines)]
    # Keep CodeCheck slice spacing; Ruff would insert whitespace before ':'.
    # fmt: off
    best = max(
        funcs,
        key=lambda f: sum(
            1 for line in lines[f[1]:(f[2] or len(lines))] if "func.call" in line
        ),
        default=None,
    )
    # fmt: on
    return best


def last_pass_inventory_main():
    ap = argparse.ArgumentParser()
    ap.add_argument("last_pass", help="ir_dump/*_last_pass.mlir")
    ap.add_argument(
        "--kernel-body", default=None, help="目标 func 名（缺省=call 最多的 func）"
    )
    ap.add_argument(
        "--instr-csv",
        default=None,
        help="instr_exe.csv（可含通配符）：逐 pipe 实测指令数，与站点数交叉得子 tile 倍数",
    )
    ap.add_argument("--json", default=None, help="结果落盘路径")
    a = ap.parse_args()

    with open(a.last_pass, errors="ignore") as f:
        lines = f.readlines()
    fn = kernel_body(lines, a.kernel_body)
    if not fn:
        print("ERROR: 未找到 func.func/llvm.func 体", file=__import__("sys").stderr)
        raise SystemExit(2)
    body = lines[fn[1]:(fn[2] or len(lines))]  # fmt: skip

    calls = collections.Counter()
    for line in body:
        call = CALL_RE.search(line)
        intrinsic = INTRINSIC_OP_RE.search(line)
        if call:
            calls[call.group(1)] += 1
        elif intrinsic:
            calls[intrinsic.group(1)] += 1
    # hivm.hir.set_flag/wait_flag 是 op 不是 func.call，单独计数（同步密度证据）
    for op in ("set_flag", "wait_flag"):
        calls[f"hivm.hir.{op}"] = sum(1 for line in body if f".{op}" in line)
    pipes = collections.defaultdict(lambda: {"sites": 0, "sem": "", "intrinsics": {}})
    for name, cnt in calls.items():
        pipe, sem = classify(name)
        pipes[pipe]["sites"] += cnt
        pipes[pipe]["sem"] = sem
        pipes[pipe]["intrinsics"][name] = cnt

    # 静态形状证据（核体内静态 memref，聚合去重；动态 ? 不计字节，仅列证据）
    shapes = collections.Counter()
    for line in body:
        for m in MEMREF_RE.finditer(line):
            dims, dt = m.group(1), m.group(2) or "?"
            shapes[f"{dims}:{dt}"] += 1
    shape_list = []
    for s, c in shapes.most_common(20):
        dims, dt = s.rsplit(":", 1)
        try:
            n = 1
            for d in dims.split("x"):
                n *= int(d)
            nb = n * DT_SIZE.get(dt, 0)
        except ValueError:
            nb = None
        shape_list.append({"shape_dtype": s, "count": c, "bytes_if_static": nb})

    # 同步密度：兼容高层 set_flag/wait_flag 与 A5 SET.FLAG/WAIT.FLAG。
    sync = {
        k: calls.get(f"hivm.hir.{k}", 0)
        + sum(cnt for name, cnt in calls.items() if marker in name)
        for k, marker in (("set_flag", "SET.FLAG"), ("wait_flag", "WAIT.FLAG"))
    }
    for k in ("hivm.hir.set_flag", "hivm.hir.wait_flag"):
        calls.pop(k, None)  # 不混入 pipe 站点计数

    instr = None
    if a.instr_csv:
        agg = collections.defaultdict(lambda: [0, 0])
        for f in glob.glob(a.instr_csv, recursive=True):
            with open(f, encoding="utf-8", errors="ignore") as fh:
                for r in csv.DictReader(fh):
                    agg[r["pipe"]][0] += int(r["call_count"])
                    agg[r["pipe"]][1] += int(r["cycles"])
        instr = {
            p: {"instr_calls": c, "cycles": cyc}
            for p, (c, cyc) in sorted(agg.items(), key=lambda kv: -kv[1][1])
        }
        for p, inv in pipes.items():
            if p in instr and inv["sites"]:
                inv["instr_per_site"] = round(instr[p]["instr_calls"] / inv["sites"], 1)

    result = {
        "kernel_body": fn[0],
        "body_lines": [fn[1] + 1, (fn[2] or len(lines))],
        "total_call_sites": sum(calls.values()),
        "pipes": {
            p: v for p, v in sorted(pipes.items(), key=lambda kv: -kv[1]["sites"])
        },
        "sync": sync,
        "static_shape_evidence": shape_list,
        "note": "站点数=源层发射点；instr_per_site>1 即编译器子 tile 化倍数；"
        "MTE1/FIXP 站点为 ttir 不可见的编译器新增片上层",
    }
    if instr:
        result["instr_exe_by_pipe"] = instr
    out = json.dumps(result, ensure_ascii=False, indent=1)
    if a.json:
        with open(a.json, "w") as f:
            f.write(out)
    print(out)


# ===== ir_read_duplication_audit =====
"""通用 IR 读点重复审计：任意 last_pass.mlir 函数节的重复读入证据生成器。

不预设算子、拆分数、编译器操作名。对节内每个 func.call 的每个 memref 操作数：
  追溯根入参 → 引用计数 → 循环位置 → 地址算式链展开，
并输出 pid/子核分解算式与 workspace 槽线索。结论（依赖集合→地址流数→重复次数）
由分析者按 channel-traffic-audit.md S4.5 五步判定，脚本只产证据。

用法:
  python3 ir_read_duplication_audit.py <last_pass.mlir> <节名> [选项]
    --ops nd2nz,load_gm_to_ubuf   只看名字含这些子串的调用（默认全部 func.call）
    --hints hints.json            可选: {"arg_names": {"%arg3": "k"}, "program_count": 16}

仅用标准库。
"""


def split_funcs(text):
    parts = re.split(r"func\.func @([\w]+)", text)
    return {parts[i]: parts[i + 1].split("\n") for i in range(1, len(parts), 2)}


def build_defs(lines):
    defs = {}
    for j, line in enumerate(lines):
        m = re.match(r"\s+(%[\w]+)\s*=", line)
        if m:
            defs[m.group(1)] = j
    return defs


def find_loop(lines):
    for j, line in enumerate(lines):
        if re.search(r"\bscf\.for\b", line):
            ind = len(line) - len(line.lstrip())
            for k in range(j + 1, len(lines)):
                if (
                    lines[k].strip().startswith("}")
                    and (len(lines[k]) - len(lines[k].lstrip())) <= ind
                ):
                    return (j, k)
    return None


def parse_signature(line):
    """提取 memref 入参及其属性标记（workspace / tensor_kind=1 输出 / 普通）。"""
    out = []
    for m in re.finditer(r"(%arg\d+):\s*memref<[^{]+?\{([^}]*)\}", line):
        arg, attrs = m.group(1), m.group(2)
        kind = "普通"
        at = re.search(r"arg_type<(\w+)>", attrs)
        if at:
            kind = f"arg_type={at.group(1)}"
        elif re.search(r"tensor_kind\s*=\s*1", attrs):
            kind = "输出(tensor_kind=1)"
        out.append((arg, kind))
    return out


def trace_root(defs, lines, ssa, max_hops=40):
    """沿 def-use 链上溯到第一个 %argN。"""
    cur = ssa
    for _ in range(max_hops):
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


def unwind(defs, lines, ssa, max_depth=10, breadth=6):
    """展开定义链，返回 (行号, 截断行) 列表（只取搬算相关操作）。"""
    kw = (
        r"reinterpret_cast|affine\.apply|memref\.subview|memref\.view|memref\.collapse_shape"
        r"|index_cast|arith\.addi|arith\.muli|arith\.divsi|arith\.remsi|memref\.load"
    )
    seen, frontier, out = set(), [ssa], []
    for _ in range(max_depth):
        nxt = []
        for s in frontier:
            d = defs.get(s)
            if d is None:
                continue
            line = lines[d]
            if re.search(kw, line):
                out.append((d, line.strip()[:150]))
                for r in re.findall(r"%[\w]+", line):
                    if r != s and r not in seen:
                        seen.add(r)
                        nxt.append(r)
        frontier = nxt[:breadth]
        if not frontier:
            break
    return out


def decomp_lines(lines, window=80):
    """pid/子核分解算式：get_*_idx 之后窗口内的常量除法/取模/乘法。"""
    hits = []
    anchor = [
        j
        for j, line in enumerate(lines[:window])
        if re.search(r"get_block_idx|get_sub_block_idx", line)
    ]
    if not anchor:
        return hits
    lo = anchor[0]
    hi = (
        max(
            j
            for j, line in enumerate(lines[:window])
            if re.search(r"divsi|remsi", line)
        )
        if any(re.search(r"divsi|remsi", line) for line in lines[lo:window])
        else lo
    )
    for j in range(lo, min(hi + 1, len(lines))):
        if re.search(r"arith\.(divsi|remsi|muli)", lines[j]):
            hits.append((j, lines[j].strip()[:130]))
    return hits


def map_bodies(lines):
    """全节扫描 affine_map 定义体。"""
    body = "\n".join(lines)
    out = {}
    for m in re.finditer(r"#map\d+\s*=\s*affine_map<\((.*?)\) -> \((.*?)\)>", body):
        out[f"#map[{m.group(1)}]->[{m.group(2)}]"] = m.group(0)[:120]
    return list(out.items())


def ir_read_duplication_audit_main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mlir")
    ap.add_argument("section")
    ap.add_argument(
        "--ops", default="", help="逗号分隔的调用名子串过滤（默认全部 func.call）"
    )
    ap.add_argument("--hints", default="", help="JSON: arg_names / program_count")
    a = ap.parse_args()

    funcs = split_funcs(open(a.mlir).read())
    if a.section not in funcs:
        print(f"找不到节 {a.section}; 现有: {list(funcs)}")
        return 1
    lines = funcs[a.section]
    defs = build_defs(lines)
    loop = find_loop(lines)
    hints = {}
    if a.hints:
        with open(a.hints, encoding="utf-8") as fh:
            hints = json.load(fh)
    names = hints.get("arg_names", {})
    nprog = hints.get("program_count")

    print(f"# 节 {a.section}  scf.for={loop}  program总数={nprog or '(分析者填)'}")

    # A. 签名 memref 参数
    print("\n## A. 入参表（来自签名属性，非猜测）")
    for arg, kind in parse_signature(lines[0]):
        print(
            f"  {arg}: {kind}  名称={names.get(arg, '?')}  全节引用={len([1 for line in lines if arg in line])} 处"
        )

    # B. 分解算式
    print("\n## B. pid/子核分解算式（分析者标注各分量含义; 取模即拆分维度候选）")
    for j, line in decomp_lines(lines):
        print(f"  L{j}: {line}")

    # C. 调用点逐操作数审计
    ops_filter = [s for s in a.ops.split(",") if s]
    print("\n## C. 调用点逐 memref 操作数审计")
    for j, line in enumerate(lines):
        m = re.search(r"func\.call @(\w+)\s*\(([^)]*)\)", line)
        if not m:
            continue
        cname, cargs = m.group(1), [x.strip() for x in m.group(2).split(",")]
        if ops_filter and not any(s in cname for s in ops_filter):
            continue
        lp = "循环内" if (loop and loop[0] < j < loop[1]) else "循环外"
        print(f"\n  L{j} [{lp}] {cname}  操作数={cargs}")
        for idx, op in enumerate(cargs):
            if not re.match(r"%[\w]+", op):
                continue
            root = trace_root(defs, lines, op)
            if root is None:
                print(f"    op[{idx}] {op}: 根=? (非入参路径, 如 L0C/常量)")
                continue
            print(
                f"    op[{idx}] {op} → {root} 名称={names.get(root, '?')} 引用={len([1 for x in lines if root in x])}处"
            )
            for d, ul in unwind(defs, lines, op):
                print(f"      L{d}: {ul}")

    # D. workspace 视图与 affine map
    print("\n## D. workspace 视图槽（偏移含 pid → 私有 → 交换非重复）")
    wargs = [arg for arg, kind in parse_signature(lines[0]) if kind == "arg_type=workspace"]  # fmt: skip
    for j, line in enumerate(lines):
        for wa in wargs:
            if re.search(r"memref\.view " + re.escape(wa) + r"\[", line):
                print(f"  L{j}: {line.strip()[:130]}")
    print("\n## E. affine_map 定义体（地址算式的语义解码用）")
    for tag, raw in map_bodies(lines):
        print(f"  {raw}")

    print("\n# 通用判定规则（S4.5）:")
    print(
        "#  地址依赖集合不含某拆分分量且该分量变量整节不存在 → 该维度 program 重复读;"
    )
    print("#  重复次数 = program总数 / 地址流条数; workspace 槽偏移含 pid = 私有交换;")
    print("#  地址含循环变量 = 每迭代新数据; 采信门: IR倍数 vs 实测 <= 1.05")
    return 0


# ===== find_variants =====
# find_variants.py — 列出 triton 缓存中某 kernel 的所有编译变体，辅助辨认
# "哪个缓存目录对应哪个 shape/constexpr/编译选项"。
#
# 用法: find_variants.py <kernel名> [cache根目录]
# 示例: find_variants.py _attn_fwd


def find_variants_main():
    ap = argparse.ArgumentParser(
        prog="profiling.py ir variants",
        description="列出 triton 缓存中某 kernel 的所有编译变体",
    )
    ap.add_argument("kernel", help="kernel 名，例如 _attn_fwd")
    ap.add_argument(
        "cache_root",
        nargs="?",
        default=str(Path.home() / ".triton" / "cache"),
        help="triton cache 根目录（默认 ~/.triton/cache）",
    )
    a = ap.parse_args()
    kernel = a.kernel
    cache_root = Path(a.cache_root)

    rows = []
    for d in sorted(cache_root.iterdir()):
        ttir = d / f"{kernel}.ttir"
        if not ttir.exists():
            continue
        txt = ttir.read_text(errors="replace")
        # constexpr 线索：arith.constant 里的 c<数字>_i32
        consts = sorted(set(re.findall(r"%c(\d+)_i32", txt)), key=int)
        # tensor 形状线索
        shapes = sorted(set(re.findall(r"tensor<(\d+x\d+x(?:bf16|f32|f16))>", txt)))
        # 循环数
        nfor = txt.count("scf.for")
        # 选项
        opts = {}
        j = d / f"{kernel}.json"
        if j.exists():
            try:
                meta = json.loads(j.read_text(errors="replace"))
                flat = json.dumps(meta)
                for key in ["num_stages", "multibuffer", "workspace_multibuffer"]:
                    m = re.search(rf'"{key}":\s*(null|true|false|\d+)', flat)
                    if m:
                        opts[key] = m.group(1)
            except Exception:
                pass
        mt = time.strftime(
            "%m-%d %H:%M",
            time.localtime(j.stat().st_mtime if j.exists() else d.stat().st_mtime),
        )
        rows.append((d.name, mt, nfor, consts[:8], shapes[:4], opts))

    print(f"kernel={kernel}  共 {len(rows)} 个变体\n")
    for name, mt, nfor, consts, shapes, opts in rows:
        print(f"{name}")
        print(f"  mtime={mt}  scf.for={nfor}  consts={consts}  shapes={shapes}")
        if opts:
            print(f"  opts={opts}")
        print()
    print(
        "提示: consts 里的大数通常对应 N_CTX/维度；结合编译时的 shape 与选项批次(mtime)定位目标变体。"
    )
