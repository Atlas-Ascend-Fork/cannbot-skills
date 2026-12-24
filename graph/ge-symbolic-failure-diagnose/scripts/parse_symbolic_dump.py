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
"""解析 GE ge_proto dump 文本中的符号化信息。

提取内容：
  1. 图级 shape_env_attr_group：符号 -> hint 值、guard/assert 表达式及其 dfx
     （dfx 记录产生该 guard 的节点）。
  2. 节点级 input_desc/output_desc 中的 tensor_attr_group：origin_symbol_shape 与 symbolic_value。

用法:
  python3 parse_symbolic_dump.py ge_proto_*.txt
  python3 parse_symbolic_dump.py --all --node Reshape ge_proto_00001.txt
  python3 parse_symbolic_dump.py --guards-only ge_proto_00001.txt
"""

import argparse
import re
import sys


class ParseError(Exception):
    pass


def tokenize(text):
    tokens = []
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        if c in " \t\r\n,":
            i += 1
            continue
        if c == "#":
            j = text.find("\n", i)
            i = n if j < 0 else j + 1
            continue
        if c == '"':
            i += 1
            buf = []
            while i < n:
                ch = text[i]
                if ch == "\\":
                    if i + 1 >= n:
                        break
                    nxt = text[i + 1]
                    mapping = {"n": "\n", "t": "\t", "r": "\r", '"': '"', "\\": "\\"}
                    buf.append(mapping.get(nxt, nxt))
                    i += 2
                    continue
                if ch == '"':
                    i += 1
                    break
                buf.append(ch)
                i += 1
            tokens.append(("str", "".join(buf)))
            continue
        if c in "{}:;[]":
            tokens.append((c, c))
            i += 1
            continue
        j = i
        while j < n and text[j] not in " \t\r\n,:;{}[]":
            j += 1
        tokens.append(("id", text[i:j]))
        i = j
    return tokens


def parse_message(tokens, pos, terminator):
    fields = []
    while pos < len(tokens):
        kind, val = tokens[pos]
        if kind == terminator:
            return fields, pos + 1
        if kind in ("{", "}", ":", ";", "[", "]"):
            pos += 1
            continue
        # key
        key = val
        pos += 1
        if pos >= len(tokens):
            break
        nk, nv = tokens[pos]
        if nk == ":":
            pos += 1
            if pos >= len(tokens):
                break
            vk, vv = tokens[pos]
            pos += 1
            fields.append((key, vv))
        elif nk == "{":
            sub, pos = parse_message(tokens, pos + 1, "}")
            fields.append((key, sub))
        elif nk == "[":
            # 兼容 [ ... ] 形式，跳过
            depth = 1
            pos += 1
            while pos < len(tokens) and depth:
                if tokens[pos][0] == "[":
                    depth += 1
                elif tokens[pos][0] == "]":
                    depth -= 1
                pos += 1
        else:
            pos += 1
    return fields, pos


def get_all(fields, key):
    return [v for k, v in fields if k == key]


def get_first(fields, key, default=None):
    for k, v in fields:
        if k == key:
            return v
    return default


def as_msg(v):
    return v if isinstance(v, list) else []


def shape_to_str(dims):
    return "[" + ",".join(dims) + "]" if dims else "[]"


def collect_tensor_groups(desc_fields):
    """从 input_desc/output_desc 中收集 (origin_symbol_shape, symbolic_value, present)。

    present 表示该 desc 是否带有 tensor_attr_group；标量 Shape 的 origin_symbol_shape
    为空，但 present 仍为 True，用于区分“标量 Shape”和“没有符号属性”。
    """
    dims, values = [], []
    present = False
    for ag in get_all(desc_fields, "attr_groups"):
        for agd in get_all(as_msg(ag), "attr_group_def"):
            for tag in get_all(as_msg(agd), "tensor_attr_group"):
                present = True
                tag_fields = as_msg(tag)
                dims.extend(get_all(tag_fields, "origin_symbol_shape"))
                values.extend(get_all(tag_fields, "symbolic_value"))
    return dims, values, present


def parse_graph(graph_fields):
    graph_name = get_first(graph_fields, "name", "<unnamed>")
    symbols = {}
    guards, asserts = [], []

    for ag in get_all(graph_fields, "attr_groups"):
        for agd in get_all(as_msg(ag), "attr_group_def"):
            for env in get_all(as_msg(agd), "shape_env_attr_group"):
                env_fields = as_msg(env)
                for item in get_all(env_fields, "symbol_to_value"):
                    k = get_first(as_msg(item), "key")
                    v = get_first(as_msg(item), "value")
                    if k is not None:
                        symbols[k] = v
                for tag, bucket in (
                    ("symbol_check_infos", guards),
                    ("symbol_assert_infos", asserts),
                ):
                    for info in get_all(env_fields, tag):
                        f = as_msg(info)
                        bucket.append(
                            {
                                "expr": get_first(f, "expr", ""),
                                "file": get_first(f, "file", ""),
                                "line": get_first(f, "line", ""),
                                "dfx": get_first(f, "dfx", ""),
                            }
                        )

    nodes = []
    for op in get_all(graph_fields, "op"):
        op_fields = as_msg(op)
        name = get_first(op_fields, "name", "<unnamed>")
        otype = get_first(op_fields, "type", "<unknown>")
        inputs = []
        for desc in get_all(op_fields, "input_desc"):
            inputs.append(collect_tensor_groups(as_msg(desc)))
        outputs = []
        for desc in get_all(op_fields, "output_desc"):
            outputs.append(collect_tensor_groups(as_msg(desc)))
        edges = get_all(op_fields, "input")
        has_info = any(present for _, _, present in inputs) or any(
            present for _, _, present in outputs
        )
        nodes.append(
            {
                "name": name,
                "type": otype,
                "inputs": inputs,
                "outputs": outputs,
                "edges": edges,
                "has_info": has_info,
            }
        )
    return {
        "name": graph_name,
        "symbols": symbols,
        "guards": guards,
        "asserts": asserts,
        "nodes": nodes,
    }


def parse_file(path):
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        text = fh.read()
    tokens = tokenize(text)
    root, _ = parse_message(tokens, 0, None)
    graphs = []
    models = get_all(root, "model") or [root]
    for model in models:
        model_fields = as_msg(model)
        for m in get_all(model_fields, "graph"):
            graphs.append(parse_graph(as_msg(m)))
    if not graphs:
        graphs.append(parse_graph(root))
    return graphs


def fmt_symbols(symbols):
    if not symbols:
        return "(无)"
    return ", ".join(f"{k}={v}" for k, v in sorted(symbols.items()))


def print_guards(title, items):
    print(f"  {title}: {len(items)}")
    for i, g in enumerate(items):
        print(f"    [{i}] expr = {g['expr']}")
        if g.get("dfx") or g.get("file"):
            print(f"        dfx  = {g['dfx']}  ({g['file']}:{g['line']})")


def main():
    ap = argparse.ArgumentParser(description="解析 GE ge_proto dump 的符号化信息")
    ap.add_argument("files", nargs="+", help="ge_proto_*.txt")
    ap.add_argument(
        "--all", action="store_true", help="输出所有节点（默认只输出带符号属性的节点）"
    )
    ap.add_argument("--node", default=None, help="只输出名称包含该子串的节点")
    ap.add_argument("--guards-only", action="store_true", help="只输出图级符号与 guard")
    args = ap.parse_args()

    rc = 0
    for path in args.files:
        try:
            graphs = parse_file(path)
        except (OSError, ParseError) as exc:
            print(f"[ERROR] {path}: {exc}", file=sys.stderr)
            rc = 1
            continue
        print(f"\n########## {path} ##########")
        for g in graphs:
            print(f"\n[graph] {g['name']}")
            print(f"  symbols: {fmt_symbols(g['symbols'])}")
            print_guards("guards(check)", g["guards"])
            print_guards("guards(assert)", g["asserts"])
            if args.guards_only:
                continue
            print("  nodes:")
            shown = 0
            for node in g["nodes"]:
                if args.node and args.node not in node["name"]:
                    continue
                if not node["has_info"] and not args.all:
                    continue
                print(f"    - {node['name']} ({node['type']})")
                for idx, (dims, values, present) in enumerate(node["inputs"]):
                    if present or values:
                        shape = shape_to_str(dims) if present else "-"
                        print(
                            f"        IN[{idx}]  shape={shape} value={values if values else '-'}"
                        )
                for idx, (dims, values, present) in enumerate(node["outputs"]):
                    if present or values:
                        shape = shape_to_str(dims) if present else "-"
                        print(
                            f"        OUT[{idx}] shape={shape} value={values if values else '-'}"
                        )
                shown += 1
            if shown == 0:
                print("    (未找到带符号属性的节点；可加 --all 查看全部节点)")
    return rc


if __name__ == "__main__":
    sys.exit(main())
