# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------
"""Embed hash-checked Python DSL call sites and bounded implementation excerpts."""

from copy import deepcopy
import argparse
import ast
import hashlib
from pathlib import Path

from flow import read, render, validate, digest


def index_files(root, hashes):
    files = {}
    root = root.resolve()
    for name, expected_hash in hashes.items():
        path = (root / name).resolve()
        if (
            not path.is_relative_to(root)
            or path.suffix != ".py"
            or Path(name).is_absolute()
        ):
            raise ValueError("Invalid source path")
        if not path.is_file():
            continue
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != expected_hash:
            raise ValueError("Source hash mismatch: " + name)
        code = data.decode("utf-8")
        files[name] = (ast.parse(code), code.splitlines())
    return files


def definition(files, name, symbol):
    # Resolve local functions or explicit sibling imports, never global name guesses.
    if name not in files:
        return None
    matches = []
    for node in files[name][0].body:
        if isinstance(node, ast.FunctionDef) and node.name == symbol:
            matches.append((name, node))
        if isinstance(node, ast.ImportFrom) and node.level == 1 and node.module:
            for item in node.names:
                if (item.asname or item.name) != symbol:
                    continue
                sibling = str(
                    Path(name).parent / (node.module.replace(".", "/") + ".py")
                )
                if sibling in files:
                    matches.extend(
                        (sibling, fn)
                        for fn in files[sibling][0].body
                        if isinstance(fn, ast.FunctionDef) and fn.name == item.name
                    )
    return matches[0] if len(matches) == 1 else None


def calls(node, symbol):
    return [
        c
        for c in ast.walk(node)
        if isinstance(c, ast.Call)
        and isinstance(c.func, ast.Name)
        and c.func.id == symbol
    ]


def excerpts(files, hashes, site, stage, resolve=None):
    name, _, line = site["source"].rpartition(":")
    if name not in files or not line.isdigit():
        return []
    symbol = site["function"]
    found = [c for c in calls(files[name][0], symbol) if c.lineno == int(line)]
    if len(found) != 1:
        return []

    def snippet(label, start, stop, focus):
        lines = files[name][1]
        return dict(
            path=name,
            sha256=hashes[name],
            label=label,
            start=start,
            focus=focus,
            lines=lines[slice(start - 1, stop)],
        )

    call = found[0]
    result = [
        snippet(
            "调度 · " + symbol,
            max(1, call.lineno - 2),
            call.end_lineno + 1,
            [call.lineno],
        )
    ]
    route = resolve(stage, symbol) if resolve else ()
    for target in (*route, None):
        pair = definition(files, name, symbol)
        if not pair:
            break
        name, fn = pair
        points = sorted(c.lineno for c in calls(fn, target)) if target else []
        if target and not points:
            break
        start = max(fn.lineno, points[0] - 3) if points else fn.lineno
        stop = min(start + 19, fn.end_lineno)
        result.append(
            snippet(fn.name, start, stop, [i for i in points if i <= stop] or [start])
        )
        symbol = target
    return result


def attach(report, root, verified=None):
    report = deepcopy(report)
    validate(report)
    manifest = report.get("manifest", {})
    hashes = dict(manifest.get("sources", {}))
    resolve = None
    if report["operator"] in ("ep8", "v4"):
        from extensions.megamoe import stage_route

        resolve = stage_route
    if verified is not None:
        from extensions.megamoe import build_sources

        extra = build_sources(report, hashes, verified)
        if any(extra.get(k) != v for k, v in hashes.items()):
            raise ValueError("Build and capture sources differ")
        if report.get("measurement", {}).get("benchmark"):
            if verified["binary"] != report["measurement"]["benchmark"]["binary"]:
                raise ValueError("Build and benchmark differ")
        hashes.update(extra)
    files = index_files(root, hashes)
    sites = {}
    for site in manifest.get("sites", []):
        sites.setdefault(site["source"], []).append(site)
    mapping = {}
    for task in report["tasks"]:
        key = task.get("source", "")
        choices = sites.get(key, [])
        if len(choices) != 1:
            continue
        group = mapping.setdefault(key, {})
        if task["name"] not in group:
            group[task["name"]] = excerpts(
                files, hashes, choices[0], task["name"], resolve
            )
    report.pop("identity")
    report["source_map"] = mapping
    report["identity"] = digest(report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--verified", type=Path)
    parser.add_argument("-o", "--out", required=True)
    args = parser.parse_args()
    render(
        attach(
            read(args.report), args.root, read(args.verified) if args.verified else None
        ),
        args.out,
    )
