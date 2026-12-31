# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------
"""Bounded probes for block-strided loops. No business arguments are reused."""

import ast
from pathlib import Path
from dataset import require
from graph import aliases, functions, kind, canonical, context, parents, inspect_source


def code(s):
    return ast.parse(s).body


def trace(side, fields, slot, offset="0"):
    # Column 7 is reserved for overflow, independently per tile.
    where = slot
    return code(
        "\n".join(
            f"cf_trace_dsl.scalar.{side}_store_bypass(cf_trace.ptr(({where}, {offset} + {j})), "
            f"cf_trace_dsl.dtypes.int64({x}))"
            for j, x in enumerate(fields)
        )
    )


def name_of(c):
    f = c.func
    if isinstance(f, ast.Subscript):
        f = f.value
    return ast.unparse(f).split(".")[-1]


def insert(tree, anchor, before, after):
    for n in ast.walk(tree):
        for _, body in ast.iter_fields(n):
            if isinstance(body, list) and anchor in body:
                i = body.index(anchor)
                end = i + 1
                body[i:end] = before + [anchor] + after
                return
    raise ValueError("missing insertion anchor")


def transform(path, scope="tile", capacity=256, depth=16, selected=None):
    source = Path(path).read_text()
    require("cf_trace" not in source, "probe identifier collision")
    require(scope in ("tile", "k"), "unsupported scope")
    require(0 < capacity <= 1048576 and 0 < depth <= 1024, "invalid budget")
    graph = inspect_source(path)
    tree = ast.parse(source)
    up = parents(tree)
    env = aliases(tree)
    funcs = [(owner, f) for owner, f in functions(tree) if kind(f, env)]
    kernels = [(scope_owner, f) for scope_owner, f in funcs if kind(f, env) == "kernel"]
    require(len(kernels) == 1, "select one kernel per source")
    owner, kernel = kernels[0]
    by_name = {f.name: f for scope_owner, f in funcs if scope_owner == owner}
    calls = {
        n: [x for x in ast.walk(f) if isinstance(x, ast.Call) and name_of(x) in by_name]
        for n, f in by_name.items()
    }
    active = {kernel.name}
    for _ in by_name:
        active.update(name_of(c) for n in list(active) for c in calls[n])
    targets = []
    for n in sorted(active):
        f = by_name[n]

        def op(x):
            return canonical(env, x).split(".")[-1]

        bindings = {}
        for a in ast.walk(f):
            if not isinstance(a, ast.Assign):
                continue
            lhs = a.targets[0]
            rhs = a.value
            pairs = (
                zip(lhs.elts, rhs.elts)
                if isinstance(lhs, ast.Tuple) and isinstance(rhs, ast.Tuple)
                else [(lhs, rhs)]
            )
            for target, r in pairs:
                if isinstance(r, ast.Call):
                    bindings[ast.unparse(target)] = op(r.func)

        def expr(x, bindings=bindings):
            return (
                op(x.func) if isinstance(x, ast.Call) else bindings.get(ast.unparse(x))
            )

        for loop in ast.walk(f):
            if not isinstance(loop, ast.For) or not isinstance(loop.iter, ast.Call):
                continue
            a = loop.iter.args
            if (
                len(a) == 3
                and op(loop.iter.func) == "range"
                and expr(a[0]) == "get_block_idx"
                and expr(a[2]) == "get_block_num"
            ):
                targets.append(
                    (
                        n,
                        loop,
                        "vec" if "get_subblock_id" in bindings.values() else "cube",
                    )
                )
    require(
        targets and len({s for _, _, s in targets}) == len(targets),
        "no unique block-strided loop per engine",
    )
    require(
        any(side == "cube" for _, _, side in targets)
        and any(v["op"] == "matmul" for v in graph["nodes"]),
        "unverified engine; use explicit region probes",
    )
    for n, loop, _ in targets:
        require(isinstance(loop.target, ast.Name), "need scalar tile ID")
        require(
            not any(isinstance(a, (ast.For, ast.While)) for a in context(loop, up)),
            "reused tile scope",
        )
        require(
            not any(
                isinstance(a, ast.Name)
                and a.id == loop.target.id
                and isinstance(a.ctx, ast.Store)
                for stmt in loop.body
                for a in ast.walk(stmt)
            ),
            "tile index overwritten",
        )
    sites = []
    needed = {n for n, _, _ in targets}
    if scope == "k":
        mm = [
            v
            for v in graph["nodes"]
            if v["op"] == "matmul" and v["function"].split(".")[-1] in active
        ]
        if selected is not None:
            mm = [v for v in mm if v["id"] == selected]
        require(len(mm) == 1, "select one matmul site")
        node = mm[0]
        fn = node["function"].split(".")[-1]
        needed.add(fn)
    for _ in by_name:
        needed.update(n for n in by_name if any(name_of(c) in needed for c in calls[n]))
    hosts = [n for n in needed if kind(by_name[n], env) == "host"]
    require(len(hosts) == 1, "no unique DSL host launcher")
    # A single caller inside a loop can still write the same slot twice.
    for name in needed - set(hosts):
        incoming = []
        for parent in needed:
            incoming.extend(c for c in calls[parent] if name_of(c) == name)
        require(len(incoming) == 1, "non-unique probe path")
        ancestors = context(incoming[0], up)
        enclosing = [a for a in ancestors if isinstance(a, (ast.For, ast.While))]
        require(
            all(any(a is loop for _, loop, _ in targets) for a in enclosing),
            "repeated probe call may overwrite slots",
        )
    tile_params = set()
    if scope == "k":
        # Propagate the enclosing tile ordinal through helper functions.
        curr = fn
        while True:
            require(curr not in tile_params, "recursive scheduling path")
            here = [loop for n, loop, s in targets if n == curr and s == "cube"]
            if here:
                tile = ast.unparse(here[0].target)
                break
            tile_params.add(curr)
            callers = []
            for caller in active:
                for call_site in calls[caller]:
                    if name_of(call_site) == curr:
                        callers.append((caller, call_site))
            require(len(callers) == 1, "non-unique reduction path")
            curr = callers[0][0]
        call = next(
            x
            for x in ast.walk(by_name[fn])
            if isinstance(x, ast.Call)
            and (x.lineno, x.col_offset) == (node["line"], node["column"])
        )
        ctx = list(context(call, up))
        stmt = next(x for x in ctx if isinstance(x, ast.stmt))
        loops = [x for x in ctx if isinstance(x, ast.For) and x not in here][::-1]
        require(
            not any(isinstance(a, ast.While) for a in ctx)
            and all(
                isinstance(loop.iter, ast.Call) and isinstance(loop.target, ast.Name)
                for loop in loops
            ),
            "unsupported K loop",
        )
        require(0 < len(loops) <= 2, "unsupported K nesting")
        tile_expr = "cf_trace_tile" if fn in tile_params else tile
        coords = [ast.unparse(loop.target) for loop in loops]
        require(len(set(coords)) == len(coords), "shadowed K coordinate")
        k = "cf_trace_counter"
        insert(tree, loops[0], code(k + " = 0"), [])
        fields = ["cf_trace_k0", "cf_trace_k1"] + coords
        slot = tile_expr
        after = code("cf_trace_k1 = cf_trace_dsl.get_system_cycle()")
        static = all(op(loop.iter.func) == "range_constexpr" for loop in loops)
        test = f"cf_trace_const({k} < {depth})" if static else f"{k} < {depth}"
        check = code(f"if {test}: pass")[0]
        check.body = trace("cube", fields, slot, f"8 + 4 * {k}")
        check.orelse = trace("cube", ["1"], slot, "7")
        after += [check] + code(k + " = " + k + " + 1")
        insert(tree, stmt, code("cf_trace_k0 = cf_trace_dsl.get_system_cycle()"), after)
        sites.append(dict(node=node["id"], side="k", coords=coords))
    for n, loop, side in targets:
        tile_var = ast.unparse(loop.target)
        key = "loop" + str(loop.lineno)
        graph["nodes"].append(
            dict(
                id=key,
                op="tile",
                function=n,
                line=loop.lineno,
                end_line=loop.end_lineno,
                file=graph["file"],
            )
        )
        sub = "cf_trace_dsl.get_subblock_id()" if side == "vec" else "0"
        base = tile_var + (
            f" + {capacity} * (1 + " + sub + ")" if side == "vec" else ""
        )
        fields = [
            tile_var,
            "cf_trace_dsl.get_block_idx()",
            "cf_trace_dsl.get_core_id()",
            "cf_trace_t0",
            "cf_trace_t1",
            sub,
        ]
        extent = None
        if side == "vec":
            row_loops = [
                x
                for x in ast.walk(loop)
                if isinstance(x, ast.For)
                and x != loop
                and isinstance(x.iter, ast.Call)
                and ast.unparse(x.iter.func) == "range"
                and len(x.iter.args) == 1
                and isinstance(x.iter.args[0], ast.Name)
            ]
            if len(row_loops) == 1:
                val = row_loops[0].iter.args[0].id
                if any(
                    isinstance(v, ast.Assign) and ast.unparse(v.targets[0]) == val
                    for v in loop.body
                ):
                    extent = val
                    fields.append(val)
        require(
            not any(
                isinstance(item, (ast.Break, ast.Continue, ast.Return))
                for item in ast.walk(loop)
            ),
            "control transfer may bypass probe",
        )
        loop.body = (
            code("cf_trace_t0 = cf_trace_dsl.get_system_cycle()")
            + loop.body
            + code("cf_trace_t1 = cf_trace_dsl.get_system_cycle()")
            + trace(side, fields, base)
        )
        bound = loop.iter.args[1]
        if isinstance(bound, ast.Name):
            resolved = [
                a.value
                for a in by_name[n].body
                if isinstance(a, ast.Assign)
                and a.lineno < loop.lineno
                and ast.unparse(a.targets[0]) == bound.id
            ]
            if len(resolved) == 1:
                bound = resolved[0]
        sites.append(
            dict(node=key, side=side, bounds=ast.unparse(bound), extent=extent)
        )
    for n in needed:
        f = by_name[n]
        require(not f.args.defaults, "unsupported default parameter in probe path")
        f.args.args.append(ast.arg(arg="cf_trace"))
        if n in tile_params:
            f.args.args.append(ast.arg(arg="cf_trace_tile"))
        for c in calls[n]:
            if name_of(c) not in needed:
                continue
            c.args.append(ast.Name(id="cf_trace", ctx=ast.Load()))
            if name_of(c) in tile_params:
                c.args.append(
                    ast.Name(
                        id="cf_trace_tile" if n in tile_params else tile, ctx=ast.Load()
                    )
                )
    require(
        capacity
        * (3 if any(s == "vec" for _, _, s in targets) else 1)
        * (8 + 4 * depth if scope == "k" else 8)
        <= 16777216,
        "probe buffer exceeds 128 MiB",
    )
    tree.body.append(code("import cannbotdsl as cf_trace_dsl")[0])
    line = next(
        i
        for i, n in enumerate(tree.body)
        if not isinstance(n, (ast.Expr, ast.ImportFrom))
        or isinstance(n, ast.ImportFrom)
        and n.module != "__future__"
    )
    tree.body.insert(line, tree.body.pop())
    tree.body.insert(
        line,
        code("from cannbotdsl.lang.constexpr import const_expr as cf_trace_const")[0],
    )
    ast.fix_missing_locations(tree)
    transformed = ast.unparse(tree) + "\n"
    compile(transformed, str(path), "exec")
    return transformed, dict(
        graph=graph,
        sites=sites,
        owner=owner,
        host=hosts[0],
        capacity=capacity,
        depth=depth,
        scope=scope,
        shape=[
            capacity * (3 if any(s == "vec" for _, _, s in targets) else 1),
            8 + 4 * depth if scope == "k" else 8,
        ],
    )
