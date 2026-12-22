#!/usr/bin/env python3
# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

"""Batch two read-only DSL implementations against the same frozen performance cases."""

import argparse
from functools import partial
import hashlib
import importlib.util
import json
import os
from pathlib import Path
from statistics import median
import sys

import yaml


def digest(data):
    return hashlib.sha256(data).hexdigest()


def fingerprint(root, files):
    return {str(p.relative_to(root)): digest(p.read_bytes()) for p in sorted(files)}


def load(name, path, package=False):
    # Separate module namespaces, even when both files use the same entry name.
    locations = [str(path.parent)] if package else None
    spec = importlib.util.spec_from_file_location(
        name, path, submodule_search_locations=locations
    )
    if spec is None or spec.loader is None:
        raise ValueError(f"expected Python source: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    # A quick edit can leave an old .pyc with the same timestamp and size.
    exec(compile(path.read_bytes(), str(path), "exec"), module.__dict__)
    return module


def implementation(path, op, entry, label):
    path = path.resolve(strict=True)
    file = path / (op + ".py") if path.is_dir() else path
    files = list(path.rglob("*.py")) if path.is_dir() else [file]
    identity = {"file": str(file), "sources": fingerprint(file.parent, files)}
    mod = load("_tuning_" + label, file, package=True)
    fn = getattr(mod, entry, None)
    if not callable(fn):
        raise ValueError(f"{file}: missing callable {entry}")
    if hasattr(mod, "_aicpu_preprocess"):
        raise ValueError("custom preprocessing requires a dedicated driver")
    return fn, identity


def resolve_entry(work, op, override):
    if override:
        return override
    runner = work / "console_runner.json"
    receipt = work / "test/testcase_output/verification.json"
    config = json.loads((runner if runner.is_file() else receipt).read_text())
    if config["module"] != f"impl.{op}.{op}" or not config.get("entry"):
        raise ValueError("check the production module and entry or specify --entry")
    return config["entry"]


def select(runner, ids):
    rows = {r["case_id"]: r for r in runner._rows("performance", None)}
    if not ids or len(ids) != len(set(ids)) or not set(ids) <= rows.keys():
        raise ValueError(
            "select unique active performance case IDs: " + ", ".join(rows)
        )
    cases = {}
    for key in ids:
        row = rows[key]
        if row.get("note") == "dst_args" or json.loads(row.get("output_json") or "{}"):
            raise ValueError(f"{key}: destination buffers require a dedicated driver")
        repeat, _, calls = runner.case_calls(
            json.loads(row["inputs_json"]),
            int(row.get("seed") or 42),
            json.loads(row.get("assertions_json") or "[]"),
        )
        if repeat != 1 or len(calls) != 1:
            raise ValueError(f"{key}: call sequence requires a dedicated driver")
        cases[key] = row, calls[0]
    return cases


def benchmark(args):
    import torch
    import torch_npu
    from npu_replay import Direct, Replay, profile_pairs

    work = args.work_dir.resolve(strict=True)
    test = work / "test"
    spec = work / "req-specs/spec.yaml"
    op = yaml.safe_load(spec.read_text())["op"]["name"]
    if not op.isidentifier():
        raise ValueError("invalid spec.op.name")
    entry = resolve_entry(work, op, args.entry)
    # Reuse the frozen runner's selection, recipe expansion and CPU case cache.
    sys.path.insert(0, str(test))
    os.environ["WORK_DIR"] = str(work)
    sys.dont_write_bytecode = True
    runner = load("_tuning_runner", test / f"test_{op}.py")
    if runner.OP_NAME != op:
        raise ValueError("runner and spec disagree")
    cases = select(runner, args.cases)
    cache = runner.CaseCache(test, runner._golden())
    output = args.output_dir or work / "local-tuning"
    device = torch.npu.current_device()
    if args.mode == "graph":
        torch.npu.set_stream(torch.npu.Stream())
    before, a = implementation(args.before, op, entry, "before")
    after, b = implementation(args.after or work / "impl" / op, op, entry, "after")
    inputs = {}
    pairs = {}
    mode = Direct if args.mode == "direct" else Replay
    for cid, (row, call) in cases.items():
        data = cache.get(row, call, 0)
        inputs[cid] = data["key"]
        kwargs = runner._to_device(data["inputs"], f"npu:{device}")
        pairs[cid] = (
            mode(partial(before, **kwargs), kernels=args.kernels[0]),
            mode(partial(after, **kwargs), kernels=args.kernels[1]),
        )
    meta = {
        "op": op,
        "entry": entry,
        "before": a,
        "after": b,
        "case_cache_keys": inputs,
        "frozen": fingerprint(work, [spec, test / "testcase.csv", *test.glob("*.py")]),
        "device": {"index": device, "name": torch.npu.get_device_name(device)},
        "python": sys.version.split()[0],
        "torch": str(torch.__version__),
        "torch_npu": str(torch_npu.__version__),
    }
    try:
        csv_path, times = profile_pairs(
            pairs, output, repeats=args.repeats, rounds=args.rounds, metadata=meta
        )
    except (ValueError, RuntimeError) as exc:
        if args.mode == "graph":
            raise RuntimeError(
                f"graph profile invalid; rerun both versions with --mode direct: {exc}"
            ) from exc
        raise
    for cid, (left, right) in times.items():
        a_us, b_us = median(left), median(right)
        print(f"{cid} {a_us:.4f} -> {b_us:.4f} us, reduction {(1 - b_us / a_us):+.2%}")
    print("raw:", csv_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument(
        "--before",
        type=Path,
        required=True,
        help="operator package directory or standalone .py",
    )
    parser.add_argument("--after", type=Path, help="defaults to the current impl/<op>")
    parser.add_argument(
        "--entry",
        help="production entry, default from the console runner or NPU receipt",
    )
    parser.add_argument("--cases", nargs="+", required=True)
    parser.add_argument("--mode", choices=("direct", "graph"), default="direct")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=12)
    parser.add_argument(
        "--kernels", nargs=2, type=int, default=(1, 1), metavar=("BEFORE", "AFTER")
    )
    benchmark(parser.parse_args())


if __name__ == "__main__":
    main()
