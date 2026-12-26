# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Find direct, count-based vector writes to literal-sized local buffers.

This is an advisory source scan, not a C++ parser or a proof of memory safety.
"""

import argparse
import json
from pathlib import Path
import re
import sys

WIDTH = {
    "float": 4,
    "int32_t": 4,
    "uint32_t": 4,
    "half": 2,
    "bfloat16_t": 2,
    "int16_t": 2,
    "uint16_t": 2,
    "int8_t": 1,
    "uint8_t": 1,
}
ARITY = {
    "Duplicate": 3,
    "Add": 4,
    "Sub": 4,
    "Mul": 4,
    "Axpy": 4,
    "Muls": 4,
    "Adds": 4,
    "Relu": 3,
    "Abs": 3,
    "Max": 4,
    "Min": 4,
}
INIT = re.compile(
    r"\bInitBuffer\s*\(\s*(\w+)\s*,\s*(?:\d+[uU]?\s*,\s*)?([1-9]\d*)[uUlL]*\s*\)"
)
INIT_ANY = re.compile(r"\bInitBuffer\s*\(\s*(\w+)\s*,")
BIND = re.compile(r"\b(\w+)\s*=\s*(\w+)\s*\.\s*Get\s*<\s*(\w+)\s*>\s*\(\s*\)")
OP = re.compile(r"\b(" + "|".join(ARITY) + r")\s*(?:<[^;()]*>)?\s*\(([^;()]*)\)\s*;")
COMMENTS = re.compile(r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\])*"', re.S)


def scan(source, counts):
    valid_counts = isinstance(counts, dict)
    if valid_counts:
        for v in counts.values():
            if type(v) is not int or v < 0:
                valid_counts = False
                break
    if not valid_counts:
        raise ValueError("expected count names mapped to non-negative integer elements")
    text = COMMENTS.sub(lambda m: " " + "\n" * m.group().count("\n"), source)
    capacities, bindings = {}, {}
    for name, size in INIT.findall(text):
        capacities.setdefault(name, set()).add(int(size))
    for view, name, dtype in BIND.findall(text):
        bindings.setdefault(view, set()).add((name, dtype))
    for match in OP.finditer(text):
        op, args = match.groups()
        fields = [s.strip() for s in args.split(",")]
        if len(fields) != ARITY[op]:
            continue
        view, count = fields[0], fields[-1]
        if len(bindings.get(view, ())) != 1:
            continue
        name, dtype = next(iter(bindings[view]))
        if len(capacities.get(name, ())) != 1 or dtype not in WIDTH:
            continue
        capacity = next(iter(capacities[name]))
        value = counts.get(count)
        literal = re.fullmatch(r"(0|[1-9]\d*)[uUlL]*", count)
        if literal:
            value = int(literal[1])
        need = None if value is None else value * WIDTH[dtype]
        state = "review" if need is None else "overflow" if need > capacity else "fits"
        yield dict(
            line=text.count("\n", 0, match.start()) + 1,
            buffer=name,
            view=view,
            capacity_bytes=capacity,
            op=op,
            dtype=dtype,
            count=count,
            limit=capacity // WIDTH[dtype],
            required_bytes=need,
            state=state,
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sources", nargs="+", type=Path)
    p.add_argument(
        "--counts",
        type=Path,
        help="JSON object mapping count expression to maximum element count",
    )
    p.add_argument(
        "--strict",
        action="store_true",
        help="also reject unresolved writes and no matches",
    )
    args = p.parse_args()
    counts = json.loads(args.counts.read_text(encoding="utf-8")) if args.counts else {}
    found = unknown = errors = lit_bufs = non_lit_bufs = 0
    for path in args.sources:
        paths = sorted(path.rglob("*")) if path.is_dir() else [path]
        for item in paths:
            if item.is_symlink() or item.suffix not in (
                ".h",
                ".hpp",
                ".cpp",
                ".cc",
                ".asc",
                ".cce",
                ".inl",
            ):
                continue
            src_text = item.read_text(encoding="utf-8", errors="replace")
            clean_text = COMMENTS.sub(
                lambda m: " " + "\n" * m.group().count("\n"), src_text
            )
            n_lit = len(INIT.findall(clean_text))
            n_any = len(INIT_ANY.findall(clean_text))
            lit_bufs += n_lit
            non_lit_bufs += max(0, n_any - n_lit)
            for row in scan(src_text, counts):
                print(json.dumps(dict(file=str(item), **row)))
                found += 1
                unknown += row["state"] == "review"
                errors += row["state"] == "overflow"
    note = (
        " (no literal-sized InitBuffer matched; check dynamic/expression buffers manually)"
        if found == 0 and non_lit_bufs > 0
        else ""
    )
    print(
        f"local writes: {found}, unresolved: {unknown}, overflow: {errors}, "
        f"literal_inits: {lit_bufs}, non_literal_inits: {non_lit_bufs}.{note} "
        "Review aliases and strides manually.",
        file=sys.stderr,
    )
    return 1 if errors or (args.strict and (unknown or not found)) else 0


if __name__ == "__main__":
    sys.exit(main())
