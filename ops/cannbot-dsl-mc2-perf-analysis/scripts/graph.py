# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------
"""Read-only DSL source inspection. Symbolic dependencies are candidates."""

import ast
from pathlib import Path
from dataset import file_hash, digest

OPS = {
    "matmul",
    "mem_copy",
    "atomic_add",
    "vec_busy_wait",
    "vec_sync_notify",
    "vec_sync_wait",
    "cube_sync_block_wait",
    "vec_sync_block_wait",
    "vec_store_bypass",
    "cube_store_bypass",
    "load_bypass",
    "data_barrier",
    "global_sync_all",
    "cube_sync_all",
    "set_flag",
    "wait_flag",
    "set_cross_core_flag",
    "wait_cross_core_flag",
    "store_bypass",
}


def aliases(tree):
    result = {}
    for n in tree.body:
        if isinstance(n, ast.Import):
            for z in n.names:
                result[z.asname or z.name.split(".")[0]] = (
                    z.name if z.asname else z.name.split(".")[0]
                )
        if isinstance(n, ast.ImportFrom):
            for z in n.names:
                result[z.asname or z.name] = (n.module or "") + "." + z.name
        if isinstance(n, (ast.FunctionDef, ast.ClassDef)):
            result.pop(n.name, None)
    return result


def canonical(env, func):
    n = ast.unparse(func)
    a, _, tail = n.partition(".")
    return env.get(a, a) + ("." + tail if tail else "")


def kind(f, env):
    for d in f.decorator_list:
        name = canonical(env, d.func if isinstance(d, ast.Call) else d)
        if name.startswith("cannbotdsl."):
            return name.split(".")[-1]


def functions(tree):
    for n in tree.body:
        if isinstance(n, ast.FunctionDef):
            yield "", n
        elif isinstance(n, ast.ClassDef):
            for f in n.body:
                if isinstance(f, ast.FunctionDef):
                    yield n.name, f


def parents(tree):
    return {child: n for n in ast.walk(tree) for child in ast.iter_child_nodes(n)}


def context(n, up):
    while n in up:
        n = up[n]
        yield n


def body_nodes(func):
    """Do not attribute calls in a nested definition to its enclosing function."""
    pending = list(func.body)
    while pending:
        node = pending.pop()
        if isinstance(
            node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)
        ):
            continue
        yield node
        pending.extend(ast.iter_child_nodes(node))


def inspect_source(source, helpers=(), *, operations=None):
    p = Path(source)
    tree = ast.parse(p.read_text())
    env = aliases(tree)
    up = parents(tree)
    nodes = []
    edges = []
    calls = []
    sha = file_hash(p)
    for owner, f in functions(tree):
        fn = (owner + "." if owner else "") + f.name
        if not kind(f, env) and fn not in helpers:
            continue
        local = {
            k: v
            for k, v in env.items()
            if k not in {a.arg for a in f.args.args}
            and not any(
                isinstance(x, ast.Name) and isinstance(x.ctx, ast.Store) and x.id == k
                for x in body_nodes(f)
            )
        }
        writes = {}
        for c in sorted(
            (n for n in body_nodes(f) if isinstance(n, ast.Call)),
            key=lambda z: (z.lineno, z.col_offset),
        ):
            sym = canonical(local, c.func)
            op = sym.split(".")[-1]
            if operations and sym in operations:
                op = operations[sym]
                if op not in ("submit", "notify", "wait", "reduce", "observe"):
                    raise ValueError("unsupported communication operation")
            elif not sym.startswith("cannbotdsl."):
                if sym not in ("range", "len", "min", "max", "int", "float"):
                    calls.append(dict(caller=fn, callee=sym, line=c.lineno))
                continue
            elif op not in OPS and ".reg." not in sym:
                if (
                    op.startswith(("get_", "range_"))
                    or op in ("const_expr", "make_layout", "tile_slice", "RingBuffer")
                    or ".dtypes." in sym
                ):
                    continue
                op = "opaque"
            ctx = list(context(c, up))[::-1]
            args = [ast.unparse(a) for a in c.args]
            loops = [
                (
                    dict(var=ast.unparse(loop.target), bounds=ast.unparse(loop.iter))
                    if isinstance(loop, ast.For)
                    else dict(condition=ast.unparse(loop.test))
                )
                for loop in ctx
                if isinstance(loop, (ast.For, ast.While))
            ]
            guards = [
                dict(
                    test=ast.unparse(branch.test),
                    arm=(
                        "else"
                        if branch.orelse and branch.orelse[0].lineno <= c.lineno
                        else "then"
                    ),
                )
                for branch in ctx
                if isinstance(branch, ast.If)
            ]
            key = digest([sha, fn, c.lineno, c.col_offset])[:20]
            node = dict(
                id=key,
                op=op,
                symbol=sym,
                file=p.name,
                function=fn,
                line=c.lineno,
                column=c.col_offset,
                end_line=c.end_lineno,
                loops=loops,
                guards=guards,
                args=args,
                keywords={k.arg: ast.unparse(k.value) for k in c.keywords if k.arg},
            )
            if op in ("mem_copy", "matmul") and args:
                node.update(outputs=args[:1], inputs=args[1:])
                for a in args[1:]:
                    a = a.split(".next_read(")[0]
                    if a in writes:
                        edges.append(
                            {
                                "from": writes[a],
                                "to": key,
                                "kind": "data",
                                "evidence": "candidate",
                                "symbol": a,
                            }
                        )
                writes[args[0].split(".next_write(")[0]] = key
            nodes.append(node)
    return dict(file=p.name, sha256=sha, nodes=nodes, edges=edges, calls=calls)
