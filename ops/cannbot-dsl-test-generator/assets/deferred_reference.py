#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

"""Precision-path identity, independent reference binding and lazy stage-two cache."""

import ast
import hashlib
import json
from pathlib import Path
import tempfile


def digest(data):
    return hashlib.sha256(data).hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=path.parent, mode="w", encoding="utf-8", delete=False
    ) as out:
        json.dump(value, out, ensure_ascii=False, indent=2)
    Path(out.name).replace(path)


def precision(work):
    doc = work / "design/doc/DESIGN.md"
    lines = doc.read_text(encoding="utf-8").splitlines() if doc.is_file() else []
    start, end = "<!-- precision:start -->", "<!-- precision:end -->"
    if start not in lines and end not in lines:
        return ""
    if lines.count(start) != 1 or lines.count(end) != 1:
        raise ValueError("expected one pair of precision markers in DESIGN.md")
    flow = "\n".join(lines[lines.index(start) + 1:lines.index(end)]).strip()
    if not flow:
        raise ValueError("empty or inverted precision block")
    if flow.strip(" #*_`.<>[]。…").casefold() in {
        "",
        "tbd",
        "todo",
        "待补充",
        "待填写",
        "待定",
    }:
        return ""
    return flow


def require_precision(work, spec):
    """Check the handoff before freezing DESIGN, without generating a reference."""
    policies = (spec.get("numerical_tolerance") or {}).get("per_dtype") or {}
    if any(
        limits.get("metric") == "staged_relative"
        and limits.get("fallback", {}).get("reference_mode", "native") == "native"
        for limits in policies.values()
    ) and not precision(work):
        raise ValueError(
            "record the numerical path between <!-- precision:start --> and "
            "<!-- precision:end --> in DESIGN.md before final regression"
        )


def primary(work, op):
    names = (
        "testcase.csv",
        f"{op}_golden.py",
        f"test_{op}.py",
        "cannbotdsl_case_cache.py",
        "cannbotdsl_case_contract.py",
        "cannbotdsl_reference.py",
    )
    paths = [work / "req-specs/spec.yaml"] + [work / "test" / name for name in names]
    return {p.relative_to(work).as_posix(): digest(p.read_bytes()) for p in paths}


def binding(work, op):
    flow = precision(work)
    contract = [
        (work / "req-specs/spec.yaml").read_bytes(),
        (work / f"test/{op}_golden.py").read_bytes(),
        flow.encode(),
    ]
    key = digest(b"\0".join(contract))
    return flow, key, work / "test/native-references" / (key + ".py")


def identity(work, op, source_file=None):
    """Bind the imported entry and its sibling modules, including optimization copies."""
    _, key, ref = binding(work, op)
    if source_file is None:
        source_file = work / "impl" / op / f"{op}.py"
    entry = Path(source_file).resolve(strict=True)
    source = entry.parent
    return {
        "source_file": entry.relative_to(work.resolve()).as_posix(),
        "primary": primary(work, op),
        "precision": key,
        "native": digest(ref.read_bytes()) if ref.is_file() else None,
        "source": {
            str(p.relative_to(source)): digest(p.read_bytes())
            for p in source.rglob("*.py")
            if p.is_file()
        },
    }


def check_source(source, names):
    """Check the separate module's format and signature before it can be bound."""
    tree = ast.parse(source)
    functions = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            if (
                node.decorator_list
                or node.args.kwonlyargs
                or node.args.vararg
                or node.args.kwarg
            ):
                raise ValueError("use plain synchronous reference functions")
            for default in node.args.defaults:
                ast.literal_eval(default)
            if node.name == "native_reference":
                functions.append(node)
        elif isinstance(node, ast.Import):
            if any(
                item.name not in ("math", "torch", "torch.nn.functional")
                for item in node.names
            ):
                raise ValueError("unexpected native reference import")
        else:
            raise ValueError(
                "only torch/math imports and function definitions are allowed"
            )
    if (
        len(functions) != 1
        or [a.arg for a in functions[0].args.args] != names
        or functions[0].args.posonlyargs
    ):
        raise ValueError(f"expected native_reference with arguments {names}")
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and (
            node.id.startswith("__")
            or node.id
            in {
                "open",
                "exec",
                "eval",
                "compile",
                "getattr",
                "setattr",
                "globals",
                "locals",
                "input",
            }
        ):
            raise ValueError("unsupported name in native reference")
        if isinstance(node, ast.Attribute) and (
            node.attr.startswith("_")
            or node.attr
            in {
                "load",
                "save",
                "hub",
                "ops",
                "classes",
                "from_file",
                "storage",
                "distributed",
                "utils",
            }
        ):
            raise ValueError("unsupported attribute in native reference")
    return compile(tree, "<independent native_reference>", "exec")


def resolve(work, cache, data, output_map, pending):
    """Called only by the staged comparator after a stage-one miss."""
    import torch

    golden = cache.golden
    flow, key, path = binding(work, golden.OP_NAME)
    if not flow:
        raise pending("record the current numerical path in DESIGN.md, then rerun")
    prepared = work / "test/testcase_output/prepared.json"
    if json.loads(prepared.read_bytes()) != primary(work, golden.OP_NAME):
        raise ValueError("primary inputs changed after preparation")
    names = list(golden.INPUT_NAMES) + [a["name"] for a in cache.spec["attributes"]]
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        raise pending(
            f"implement native_reference({', '.join(names)}) in {path} and rerun"
        )
    raw = path.read_bytes()
    code = check_source(raw.decode("utf-8"), names)
    native_key = digest(
        (data["key"] + key + digest(raw) + cache.native_device).encode()
    )
    dst = cache.root / f"native-{native_key}.pt"
    if dst.is_file():
        saved = torch.load(dst, map_location="cpu", weights_only=True)
        if saved["key"] != native_key:
            raise ValueError("native cache key mismatch")
        result = saved["output"]
    else:
        scope = {}
        exec(code, scope)
        result = cache._call_native(
            scope["native_reference"], cache._reference_kwargs(data["inputs"])
        )
        cache.validate_output(result, data["inputs"], output_map)
        cache._write(dst, {"key": native_key, "output": result})
    return result
