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
"""沿 Shape / SymbolicValue 缺失的输入向上游回溯，定位断符号的第一个节点。

适用场景：
  Data -> OpsA -> OpsB -> Reshape，Reshape 的 shape 输入需要值或 Shape。
  OpsA 的符号值计算失败但 Shape 推导成功时，OpsA 输出只有 Shape 没有 Value，
  导致 OpsB / Reshape 的值依赖输入缺失；Shape 通道同理可单独回溯。

判定规则（对选定通道）：
  - 输出存在该通道            -> OK，链路在此处完整。
  - 输出缺失，且所有输入都有  -> BREAK
    （候选断点：未实现、实现返回 UNSUPPORTED 或理论不可推导）。
  - 输出缺失，且某个输入缺失  -> CASCADE，继续沿缺失的输入向上。
  - Data 节点缺失             -> DATA-NO-SHAPE / DATA-NO-VALUE（源头未建立符号）。

BREAK 节点会打印日志候选分类：
  A 未实现、C 实现返回 UNSUPPORTED/错误、D 输入/配置；无命中时提示按 B/待定检查。

用法:
  python3 trace_value_chain.py ge_proto_00001.txt --node Reshape_1 --input 1
  python3 trace_value_chain.py ge_proto_00001.txt --node Reshape_1 --kind shape
  python3 trace_value_chain.py ge_proto_00001.txt --node Reshape_1 --kind both --log ge_compiler.log
  python3 trace_value_chain.py ge_proto_00001.txt --node Reshape_1 --all-inputs

dump 只接受单个目标阶段文件（如 AutoFuser_AfterPreprocess，Infer 之后）；
不要传 ge_proto_*.txt 或多个阶段文件，也不要合并不同阶段的节点状态。
"""

import argparse
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from parse_symbolic_dump import parse_file  # noqa: E402

KIND_LABELS = {"shape": "SHAPE", "value": "VALUE"}


def desc_has(node, out_idx, kind):
    outs = node.get("outputs", [])
    if not outs:
        return False
    candidates = outs if out_idx is None or out_idx >= len(outs) else [outs[out_idx]]
    for dims, values, present in candidates:
        if kind == "shape" and present:
            return True
        if kind == "value" and values:
            return True
    return False


def parse_edge(edge):
    m = re.match(r"^(.*):(\d+)$", edge.strip())
    if not m:
        return edge.strip(), None
    return m.group(1), int(m.group(2))


def node_state(node, kind):
    if not node.get("outputs"):
        return "NO-OUTPUT"
    return (
        "HAS-" + KIND_LABELS[kind]
        if desc_has(node, None, kind)
        else "NO-" + KIND_LABELS[kind]
    )


def load_log_hits(log_path):
    """返回 (node_hits, type_hits)，用于给 BREAK 节点补充证据。"""
    hits = {}
    type_hits = {}
    if not log_path:
        return hits, type_hits
    try:
        keys = (
            "Symbol compute unsupported",
            "Symbol infer unsupported",
            "unsupported assert failed",
            "Cannot find op type",
            "is not implemented",
            "pulled into current EP",
            "not symbolizable",
            "rank mismatch",
        )
        with open(log_path, "r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if not any(k in line for k in keys):
                    continue
                m = re.search(r"node ([^\[\] ,]+)\[", line)
                if m is None:
                    m = re.search(r"op_desc\[([^\]]+)\]", line)
                if m is None:
                    m = re.search(
                        r"\[([^\]]+)\]\[[^\]]+\] pulled into current EP", line
                    )
                if m:
                    hits.setdefault(m.group(1), []).append(line.rstrip())
                tm = re.search(r"Cannot find op type (\S+)", line)
                if tm:
                    type_hits.setdefault(tm.group(1), []).append(line.rstrip())
    except OSError as exc:
        print(f"[WARN] 无法读取日志 {log_path}: {exc}", file=sys.stderr)
    return hits, type_hits


class Tracer:
    def __init__(self, node_map, log_hits, type_hits, kind):
        self.node_map = node_map
        self.log_hits = log_hits
        self.type_hits = type_hits
        self.kind = kind
        self.seen = set()

    def find(self, name):
        node = self.node_map.get(name)
        if node is not None:
            return node
        for n, cand in self.node_map.items():
            if n.endswith("/" + name):
                return cand
        return None

    def input_edges(self, node):
        return [parse_edge(edge) for edge in node.get("edges", [])]

    def trace_inputs(self, node, indent, only_input, show_present):
        edges = self.input_edges(node)
        if not edges:
            print(f"{indent}<- (无输入边)")
            return
        for pos, (prod_name, out_idx) in enumerate(edges):
            if only_input is not None and pos != only_input:
                continue
            prod = self.find(prod_name)
            if prod is None:
                print(f"{indent}<- IN[{pos}] {prod_name}:{out_idx}  [NOT-IN-DUMP]")
                continue
            if desc_has(prod, out_idx, self.kind):
                if show_present:
                    print(
                        f"{indent}<- IN[{pos}] {prod['name']} ({prod['type']}) "
                        f"OUT[{out_idx}]  [OK: has {self.kind}]"
                    )
                continue
            if prod["type"] in ("Data", "DataFlow", "RefData", "AippData"):
                print(
                    f"{indent}<- IN[{pos}] {prod['name']} ({prod['type']}) OUT[{out_idx}]  "
                    f"[DATA-NO-{KIND_LABELS[self.kind]}]"
                )
                continue
            missing_parents = []
            for parent_name, parent_idx in self.input_edges(prod):
                parent = self.find(parent_name)
                if parent is None:
                    missing_parents.append((parent_name, parent_idx, None))
                elif not desc_has(parent, parent_idx, self.kind):
                    missing_parents.append((parent_name, parent_idx, parent))
            if not missing_parents:
                annotation = self.break_annotation(prod)
                print(
                    f"{indent}<- IN[{pos}] {prod['name']} ({prod['type']}) OUT[{out_idx}]  "
                    f"[BREAK: no {self.kind}, all inputs have {self.kind}]{annotation}"
                )
                continue
            print(
                f"{indent}<- IN[{pos}] {prod['name']} ({prod['type']}) OUT[{out_idx}]  "
                f"[CASCADE]"
            )
            if prod["name"] in self.seen:
                print(f"{indent}   (检测到环，停止)")
                continue
            self.seen.add(prod["name"])
            self.trace_inputs(prod, indent + "    ", None, False)

    def break_annotation(self, node):
        lines = self.log_hits.get(node["name"], []) + self.type_hits.get(
            node["type"], []
        )
        if not lines:
            return ""
        picked = []
        for line in lines:
            if any(
                k in line
                for k in (
                    "Symbol compute unsupported",
                    "Symbol infer unsupported",
                    "Cannot find op type",
                    "is not implemented",
                    "pulled into current EP",
                    "not symbolizable",
                    "rank mismatch",
                )
            ):
                picked.append(line.strip())
        if not picked:
            picked = [line.strip() for line in lines[:2]]
        return (
            "\n"
            + "\n".join(f"{'':>10}log> {p}" for p in picked)
            + "\n"
            + f"{'':>10}hint> {classify_hint(picked)}"
        )


def classify_hint(lines):
    joined = " ".join(lines)
    if (
        "is not implemented" in joined
        or "Cannot find op type" in joined
        or "no callback registered" in joined
        or "no lowering registered" in joined
    ):
        return "A 未实现符号化推导/值 kernel（补齐后需继续推演链路是否可通）"
    if "not symbolizable" in joined or "rank mismatch" in joined:
        return "D 输入/配置（hint、rank、format 等）"
    if "unsupported" in joined or "failed" in joined:
        return "C 实现返回 UNSUPPORTED/错误（需查代码分支与历史缺陷）"
    return "B/待定：检查运行期数据、hint/const、控制流或实现"


def run_kind(target, node_map, log_hits, type_hits, kind, args):
    print(f"\n== {kind} 通道 ==")
    print(
        f"[target] {target['name']} ({target['type']}) 状态: {node_state(target, kind)}"
    )
    for i, (dims, values, present) in enumerate(target.get("outputs", [])):
        shape = "present" if present else "MISSING"
        value = "present" if values else "MISSING"
        print(f"  OUT[{i}] shape={shape} value={value}")
    print("上游断符号链:")
    tracer = Tracer(node_map, log_hits, type_hits, kind)
    tracer.seen.add(target["name"])
    show_present = args.all_inputs or (args.input is not None)
    tracer.trace_inputs(target, "  ", args.input, show_present)


def main():
    ap = argparse.ArgumentParser(
        description="沿缺失 Shape/SymbolicValue 的输入向上游定位断符号节点"
    )
    ap.add_argument(
        "dump", help="单个目标阶段的 ge_proto dump 文件（不要传多个阶段文件）"
    )
    ap.add_argument("--node", required=True, help="失败的目标算子名")
    ap.add_argument(
        "--input",
        type=int,
        default=None,
        help="只追踪目标算子的第 N 个输入（从 0 开始）",
    )
    ap.add_argument(
        "--kind",
        choices=("both", "shape", "value"),
        default="both",
        help="追踪 Shape、SymbolicValue 或两者（默认 both）",
    )
    ap.add_argument(
        "--all-inputs", action="store_true", help="同时展示已有对应符号的输入"
    )
    ap.add_argument(
        "--log", default=None, help="可选：编译日志，用于给 BREAK 节点补充证据"
    )
    args = ap.parse_args()

    graphs = parse_file(args.dump)
    if not graphs:
        print("[ERROR] dump 中没有 graph", file=sys.stderr)
        return 1

    for graph in graphs:
        node_map = {n["name"]: n for n in graph["nodes"]}
        target = None
        for n in graph["nodes"]:
            if n["name"] == args.node or n["name"].endswith("/" + args.node):
                target = n
                break
        if target is None:
            continue
        print(f"[graph] {graph['name']}")
        log_hits, type_hits = load_log_hits(args.log)
        kinds = ("shape", "value") if args.kind == "both" else (args.kind,)
        for kind in kinds:
            run_kind(target, node_map, log_hits, type_hits, kind, args)
        return 0

    print(f"[ERROR] 未在 dump 中找到节点 {args.node}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
