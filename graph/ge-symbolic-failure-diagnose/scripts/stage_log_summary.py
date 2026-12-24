#!/usr/bin/env python3
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""解析 symbolic_shape_inference.cc 打印的推导阶段快照，定位值在哪个节点丢失。

日志来源（GE 模块 debug 级别，PrintSymbolShapeInfo）：
  Before_Infer_Symbol          推导前：只应看到输入（输出刚被 ClearOutputSymbol）
  After_Compute_Symbol         符号值计算后：输入 + 输出
  After_Custom_Infer_Symbol    自定义推导后：输入 + 输出
  After_Infer_Symbol_Static    静态兜底后：输入 + 输出
  After_Infer_Symbol           Shape 推导后：输入 + 输出

每行格式：
  <stage> op_desc[node] Input symbolic info:
    {IN[0] {origin:origin symbol shape: [...], symbolic value: ...}. }
  Output symbolic info: {OUT[0] {...}}

用法:
  python3 stage_log_summary.py ge_compiler.log
  python3 stage_log_summary.py ge_compiler.log --node OpsA
  python3 stage_log_summary.py ge_compiler.log --break-only
"""

import argparse
import re
import sys

STAGE_ORDER = [
    "Before_Infer_Symbol",
    "After_Compute_Symbol",
    "After_Custom_Infer_Symbol",
    "After_Infer_Symbol_Static",
    "After_Infer_Symbol",
]
STAGE_RE = re.compile(
    r"(Before_Infer_Symbol|After_Compute_Symbol|After_Custom_Infer_Symbol|"
    r"After_Infer_Symbol_Static|After_Infer_Symbol) op_desc\[([^\]]+)\] "
    r"Input symbolic info: \{(.*?)\} Output symbolic info: \{(.*?)\}(?:\s|$)"
)
ENTRY_RE = re.compile(r"(IN|OUT)\[(\d+)\]\s*\{origin:(.*?)\}\s*\.?")
TENSOR_RE = re.compile(
    r"origin symbol shape:\s*(\[[^\]]*\]),\s*symbolic value:\s*(None|\[[^\]]*\])"
)


def parse_entry(content):
    m = TENSOR_RE.search(content)
    if m is None:
        return None
    shape, value = m.group(1), m.group(2)
    return {"shape": shape, "has_value": value != "None"}


def parse_section(section):
    entries = []
    for m in ENTRY_RE.finditer(section):
        kind, idx, content = m.group(1), int(m.group(2)), m.group(3)
        info = parse_entry(content)
        if info is not None:
            entries.append((kind, idx, info))
    return entries


def parse_log(path):
    events = []
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for lineno, line in enumerate(fh, 1):
            m = STAGE_RE.search(line)
            if m is None:
                continue
            stage, node, in_sec, out_sec = (
                m.group(1),
                m.group(2),
                m.group(3),
                m.group(4),
            )
            events.append(
                {
                    "line": lineno,
                    "stage": stage,
                    "node": node,
                    "inputs": parse_section(in_sec),
                    "outputs": parse_section(out_sec),
                }
            )
    return events


def fmt_entries(entries):
    if not entries:
        return "-"
    parts = []
    for kind, idx, info in entries:
        val = "value" if info["has_value"] else "NO-value"
        parts.append(f"{kind}[{idx}]=shape{info['shape']} {val}")
    return "; ".join(parts)


def is_value_break(event):
    """输出无 Value 且所有有效输入都有 Value 时，才是节点内部的值断点。

    与 trace_value_chain.py 的 missing_parents 口径一致：任一输入缺值都判为
    CASCADE（缺值来自上游）；无输入时不凭输出无值判 BREAK。inputs 来自阶段
    快照，仅包含带 SymbolicDescAttr 的输入，悬空可选输入不会出现在其中。
    """
    if not event["outputs"] or not event["inputs"]:
        return False
    if any(info["has_value"] for _, _, info in event["outputs"]):
        return False
    return all(info["has_value"] for _, _, info in event["inputs"])


def main():
    ap = argparse.ArgumentParser(description="解析符号推导阶段快照，定位值丢失节点")
    ap.add_argument("log", help="GE 日志（debug 级别）")
    ap.add_argument("--node", default=None, help="只显示名称包含该子串的节点")
    ap.add_argument("--break-only", action="store_true", help="只显示值断点节点")
    args = ap.parse_args()

    try:
        events = parse_log(args.log)
    except OSError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    if not events:
        print(
            "未找到阶段快照。确认：1) GE 模块日志为 debug；2) 日志包含 "
            "Before_Infer_Symbol / After_Infer_Symbol 等关键字。",
            file=sys.stderr,
        )
        return 1

    grouped = {}
    for ev in events:
        if args.node and args.node not in ev["node"]:
            continue
        grouped.setdefault(ev["node"], []).append(ev)

    if not grouped:
        print(f"未找到匹配节点: {args.node}", file=sys.stderr)
        return 1

    breaks = []
    for node, evs in grouped.items():
        node_breaks = [ev for ev in evs if is_value_break(ev)]
        if args.break_only and not node_breaks:
            continue
        print(f"\n[node] {node}")
        for ev in evs:
            marker = "  <== VALUE BREAK" if is_value_break(ev) else ""
            print(
                f"  L{ev['line']:<6} {ev['stage']:<24} IN: {fmt_entries(ev['inputs'])}"
            )
            print(f"  {'':<6} {'':<24} OUT: {fmt_entries(ev['outputs'])}{marker}")
        if node_breaks:
            breaks.append(node)

    if breaks:
        print("\n值断点节点（输出无 Value 且输入有 Value）：")
        for node in breaks:
            print(f"  - {node}")
    else:
        print("\n未发现“输入有值、输出无值”的节点。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
