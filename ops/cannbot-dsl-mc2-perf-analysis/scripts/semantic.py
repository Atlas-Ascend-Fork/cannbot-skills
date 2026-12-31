# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------
"""Bind an Agent's domain hypotheses to explicit DSL sites and validated observations."""

import argparse
import ast
import json
from pathlib import Path

from dataset import digest, encode, file_hash, load, natural, require, unique
from fusion import bind
from graph import body_nodes, functions, inspect_source


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def label(value):
    return isinstance(value, str) and value.strip()


def check_graph(model):
    nodes = unique(model["nodes"])
    require(nodes, "empty semantic graph")
    parents = {}
    for key, item in nodes.items():
        require(label(item["meaning"]), "missing meaning")
        parent = item.get("parent")
        if parent is not None:
            require(parent in nodes, "unknown parent")
            parents[key] = parent
    for key in nodes:
        seen = set()
        while key in parents:
            require(key not in seen, "containment cycle")
            seen.add(key)
            key = parents[key]
    for edge in model["edges"]:
        require(edge["from"] in nodes and edge["to"] in nodes, "unknown endpoint")
        require(edge["kind"] in ("data", "sync", "resource", "reuse"), "edge kind")
    return nodes


def call_index(path, module):
    """Only direct same-module, sibling import and self calls are candidates."""
    tree = ast.parse(path.read_text(encoding="utf8"))
    imports = {}
    for item in tree.body:
        if isinstance(item, ast.ImportFrom) and item.module and item.level <= 1:
            for name in item.names:
                imports[name.asname or name.name] = item.module + "." + name.name
        if isinstance(item, ast.Import):
            for name in item.names:
                imports[name.asname or name.name] = name.name
    table = {}
    for owner, func in functions(tree):
        prefix = module + "." + (owner + "." if owner else "")
        key = prefix + func.name
        require(key not in table, "ambiguous definition")
        table[key] = {}
        shadowed = {arg.arg for arg in ast.walk(func.args) if isinstance(arg, ast.arg)}
        for child in body_nodes(func):
            if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Store):
                shadowed.add(child.id)
        for call in body_nodes(func):
            if not isinstance(call, ast.Call):
                continue
            target = ast.unparse(call.func)
            head, _, tail = target.partition(".")
            if head in shadowed and head != "self":
                continue
            if head == "self" and owner:
                callee = prefix + tail
            elif head in imports:
                callee = imports[head] + target.removeprefix(head)
            elif not tail:
                callee = module + "." + head
            else:
                continue
            table[key].setdefault(callee, []).append(call.lineno)
    return table


def inventory(root, files, helpers):
    calls = {}
    graphs = {}
    for name, expected in files.items():
        path = (root / name).resolve()
        require(
            path.parent == root.resolve()
            and name == path.name
            and path.suffix == ".py",
            "use sibling Python files",
        )
        require(file_hash(path) == expected, "source changed: " + name)
        calls.update(call_index(path, path.stem))
        graphs[name] = inspect_source(path, helpers.get(name, ()))
        require(graphs[name]["sha256"] == expected, "source changed during inspection")
    for name, entries in helpers.items():
        require(name in files and isinstance(entries, list), "unknown helper module")
        for entry in entries:
            require(Path(name).stem + "." + entry in calls, "unknown helper")
    return calls, graphs


def locate(site, calls, graphs):
    path = site["path"]
    require(
        isinstance(path, list) and path and label(site["role"]), "missing path or role"
    )
    for caller, target in zip(path, path[1:]):
        require(
            target in calls.get(caller, ()), f"unresolved call {caller} -> {target}"
        )
    file = site["file"]
    require(file in graphs and natural(site["line"]), "missing source")
    if "region" in site:
        require(len(path) >= 2 and path[-1] in calls, "unknown region function")
        require(path[-2].split(".")[0] == Path(file).stem, "wrong region file")
        lines = calls[path[-2]][path[-1]]
        require(
            lines.count(site["line"]) == 1 and label(site["region"]), "ambiguous region"
        )
        return dict(file=file, line=site["line"], id=site["region"], op=site["region"])
    require(natural(site.get("column", 0)), "invalid column")
    matches = []
    for node in graphs[file]["nodes"]:
        if (
            node["line"] != site["line"]
            or path[-1] != Path(file).stem + "." + node["function"]
        ):
            continue
        if site.get("column", node["column"]) == node["column"]:
            matches.append(node)
    require(len(matches) == 1, "expected one DSL operation; check line and column")
    return matches[0]


def observed(rows, tasks, mapping, graph, actual):
    # Never attach a measured duration to a label or to a static caller alone.
    matches = {}
    for item in mapping:
        site = item["operation"]
        key = site["id"]
        if key not in actual or not item.get("stage"):
            continue
        require(graph["sha256"] == actual[key]["sha256"], "instance source mismatch")
        require(site == actual[key]["node"], "instance site mismatch")
        matches.setdefault((key, item["stage"]), set()).add(item["semantic"])
    groups = {}
    placements = {}
    for row in rows.values():
        key = (row["node"], tasks[row["stage"]]["name"])
        choices = sorted(matches.get(key, ()))
        if choices:
            groups[row["id"]] = choices
            for choice in choices:
                entry = placements.setdefault(choice, {})
                placement = encode(
                    [row["rank"], row["block"], row["engine"], row["core"]]
                )
                entry.setdefault(placement, []).append(row["id"])
    return groups, placements


def stage_index(spec, nodes, stage):
    """Keep coarse markers distinct from dynamic operation evidence."""
    rules = {}
    for rule in spec.get("stages", []):
        require(
            rule["semantic"] in nodes and label(rule["stage"]), "unknown stage binding"
        )
        source = rule["source"]
        name, sep, line = source.rpartition(":")
        require(sep and line.isdecimal() and int(line) > 0, "need a source location")
        expected = spec["files"].get(Path(name).name)
        recorded = stage.get("manifest", {}).get("sources", {}).get(name)
        require(expected and recorded == expected, "unverified stage source")
        rules.setdefault((rule["stage"], source), set()).add(rule["semantic"])
    candidates = {}
    for task in stage["tasks"]:
        options = rules.get((task["name"], task.get("source")))
        if options:
            candidates[task["id"]] = sorted(options)
    return candidates


def analyze(folder, root, stages=None, instances=None):
    model = read(folder / "semantic_graph.json")
    spec = read(folder / "bindings.json")
    require(model["domain_sha256"] == file_hash(folder / "domain.md"), "domain changed")
    nodes = check_graph(model)
    calls, graphs = inventory(root, spec["files"], spec.get("helpers", {}))
    mapping = []
    covered = set()
    for site in spec["sites"]:
        require(site["semantic"] in nodes, "unknown semantic node")
        operation = locate(site, calls, graphs)
        mapping.append(dict(site, operation=operation))
        covered.add(site["semantic"])
    result = dict(
        model=model,
        bindings=mapping,
        files=spec["files"],
        binding_digest=digest(spec),
        helpers=spec.get("helpers", {}),
        unbound=sorted(set(nodes) - covered),
        evidence="static candidates",
    )
    for rule in spec.get("stages", []):
        require(
            rule["semantic"] in nodes and label(rule["stage"]), "unknown stage node"
        )
        filename, _, line = rule["source"].rpartition(":")
        require(
            line.isdecimal() and int(line) > 0 and Path(filename).name in graphs,
            "bad stage source",
        )
        text = (root / Path(filename).name).read_text(encoding="utf8")
        require(int(line) <= len(text.splitlines()), "stage source out of range")
    require((stages is None) == (instances is None), "supply both reports")
    if stages is not None:
        stage = read(stages)
        report = load(instances)
        rows = bind(stage, report)
        synthetic = stage.get("synthetic")
        require(
            synthetic is report["meta"].get("synthetic")
            and (synthetic is None or isinstance(synthetic, bool)),
            "synthetic mismatch",
        )
        result["synthetic"] = synthetic
        tasks = unique(stage["tasks"])
        stage_matches = stage_index(spec, nodes, stage)
        graph = report["graph"]
        actual = {}
        for node in graph["nodes"]:
            actual[node["id"]] = dict(
                node=node, sha256=graphs.get(node.get("file"), {}).get("sha256")
            )
        matches, placements = observed(rows, tasks, mapping, graph, actual)
        result.update(
            capture=stage["capture"],
            call=stage["call"],
            stage_identity=stage["identity"],
            instance_identity=digest(report["meta"]),
            candidates=matches,
            placements=placements,
            stages=stage_matches,
            unmatched_stages=len(tasks) - len(stage_matches),
            unmatched=len(rows) - len(matches),
            evidence="site and stage candidates",
        )
    result["identity"] = digest(result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--stages", type=Path)
    parser.add_argument("--instances", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = analyze(args.folder, args.root, args.stages, args.instances)
    with args.out.open("x", encoding="utf8") as stream:
        stream.write(encode(result) + "\n")


if __name__ == "__main__":
    main()
