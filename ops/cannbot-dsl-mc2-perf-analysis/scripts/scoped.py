# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------
"""Explicit region recipes for custom protocols with caller-proved slot bounds."""

import ast
from dataset import require, digest
from graph import aliases, kind


def locate(fn, begin, finish):
    choices = []
    for node in ast.walk(fn):
        body = getattr(node, "body", None)
        if not isinstance(body, list):
            continue
        for i, stmt in enumerate(body):
            if isinstance(stmt, ast.Assign):
                anchor = ast.unparse(stmt.targets[0])
            elif isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
                anchor = ast.unparse(stmt.value.func)
            else:
                continue
            if anchor != begin:
                continue
            ends = [
                j
                for j, x in enumerate(body)
                if j >= i
                and isinstance(x, ast.Expr)
                and (
                    ast.unparse(x).startswith(finish + ".ptr")
                    or ast.unparse(x).startswith(finish + "(")
                )
            ]
            if ends:
                choices.append((body, i, max(ends)))
    require(len(choices) == 1, "ambiguous region")
    return choices[0]


def generate(src, recipes, alias="d"):
    tree = ast.parse(src)
    env = aliases(tree)
    require(
        env.get(alias) == "cannbotdsl" and "cf_trace" not in src,
        "unsupported DSL import or duplicate injection",
    )
    defs = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    sites = []
    for name, spec in recipes.items():
        fn = defs[name]
        require(kind(fn, env) == "kernel", "expected kernel")
        body, i, j = locate(fn, spec["begin"], spec["finish"])
        fields = spec["fields"]
        require(
            spec["engine"] in ("cube", "vec")
            and fields.count("$start") == fields.count("$end") == 1,
            "bad schema",
        )
        require(
            spec.get("bounds_basis") and len(fields) <= spec["width"],
            "unbounded recipe",
        )
        info = dict(
            spec, function=name, line=body[i].lineno, end_line=body[j].end_lineno
        )
        sites.append(info)
        stmts = [f"cf_trace_stop = {alias}.get_system_cycle()"]
        for q, field in enumerate(fields):
            val = {"$start": "cf_trace_start", "$end": "cf_trace_stop"}.get(
                field, field
            )
            expr = ast.parse(val, mode="eval")
            for x in ast.walk(expr):
                if isinstance(x, ast.Call):
                    require(
                        ast.unparse(x.func)
                        in (alias + ".get_block_idx", alias + ".get_core_id"),
                        "impure field",
                    )
            stmts.append(
                f"{alias}.scalar.{spec['engine']}_store_bypass(cf_trace.ptr(({spec['slot']}, {q})), "
                f"{alias}.dtypes.int64({val}))"
            )
        require(
            not any(
                isinstance(x, ast.Call)
                for x in ast.walk(ast.parse(spec["slot"], mode="eval"))
            ),
            "impure slot",
        )
        end = j + 1
        body[end:end] = ast.parse("\n".join(stmts)).body
        body[i:i] = ast.parse(f"cf_trace_start = {alias}.get_system_cycle()").body
        fn.args.args.append(ast.arg(arg="cf_trace"))
    launched = set()
    for f in defs.values():
        if kind(f, env) != "host":
            continue
        include = False
        for call in ast.walk(f):
            if not isinstance(call, ast.Call) or not isinstance(
                call.func, ast.Subscript
            ):
                continue
            name = ast.unparse(call.func.value)
            if name in recipes:
                require(name not in launched, "launch may overwrite trace")
                launched.add(name)
                call.args.append(ast.Name(id="cf_trace", ctx=ast.Load()))
                include = True
        if include:
            f.args.args.append(ast.arg(arg="cf_trace"))
    require(launched == set(recipes), "missing host launch")
    out = ast.unparse(ast.fix_missing_locations(tree)) + "\n"
    return out, dict(source=digest(src), output=digest(out), sites=sites)
