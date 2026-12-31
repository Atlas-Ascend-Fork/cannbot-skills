# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------
"""Offline inspection, isolated collection and report validation."""

import argparse
import ast
import difflib
import json
import os
from pathlib import Path
import subprocess
import shutil
import time
import uuid

from dataset import digest, load, save, require, file_hash, encode, migrate
from decode import decode
from instrument import transform
from graph import inspect_source


def prepare(source, out, scope, capacity, depth, node=None):
    text, plan = transform(source, scope, capacity, depth, node)
    tree = ast.parse(text)
    hits = 0
    for f in tree.body:
        if not isinstance(f, ast.FunctionDef) or f.decorator_list:
            continue
        objects = set()
        for n in ast.walk(f):
            if (
                isinstance(n, ast.Assign)
                and isinstance(n.value, ast.Call)
                and ast.unparse(n.value.func) == plan["owner"]
            ):
                objects.add(ast.unparse(n.targets[0]))
        for n in ast.walk(f):
            if (
                isinstance(n, ast.Call)
                and isinstance(n.func, ast.Attribute)
                and n.func.attr == plan["host"]
                and ast.unparse(n.func.value) in objects
            ):
                n.args[0:0] = [n.func.value, ast.Constant(value=n.func.attr)]
                n.func = ast.parse("cf_trace_runtime.invoke", mode="eval").body
                hits += 1
    require(
        hits == 1, "need one Python-side host call; use explicit launch integration"
    )
    text = ast.unparse(ast.fix_missing_locations(tree)) + "\n"
    text = text.replace(
        "import cannbotdsl as cf_trace_dsl",
        "import runtime_capture as cf_trace_runtime\nimport cannbotdsl as cf_trace_dsl",
        1,
    )
    compile(text, str(source), "exec")
    out.mkdir(parents=True, exist_ok=False)
    (out / source.name).write_text(text)
    clocks = [
        n
        for n in ast.walk(ast.parse(text))
        if isinstance(n, ast.Assign)
        and ast.unparse(n.targets[0]) in ("cf_trace_t0", "cf_trace_k0")
    ]
    for site in plan["sites"]:
        node_info = next(x for x in plan["graph"]["nodes"] if x["id"] == site["node"])
        site["source_line"] = node_info["line"]
        name = "cf_trace_k0" if site["side"] == "k" else "cf_trace_t0"
        lines = [n.lineno for n in clocks if ast.unparse(n.targets[0]) == name]
        if len(lines) == 1:
            site["probe_line"] = lines[0]
    plan["source"] = str(source.resolve())
    plan["instrumented"] = file_hash(out / source.name)
    tools = Path(__file__).parent.glob("[!._]*.py")
    plan["tools"] = {f.name: file_hash(f) for f in tools}
    (out / "plan.json").write_text(encode(plan))
    (out / "instrumentation.patch").write_text(
        "".join(
            difflib.unified_diff(
                source.read_text().splitlines(True),
                text.splitlines(True),
                "original",
                "instrumented",
            )
        )
    )
    return plan


def collect(plan_dir, out, command):
    plan = json.loads((plan_dir / "plan.json").read_text())
    src = Path(plan["source"])
    require(
        file_hash(src) == plan["graph"]["sha256"]
        and file_hash(plan_dir / src.name) == plan["instrumented"],
        "stale plan",
    )
    require(
        plan["tools"]
        == {f.name: file_hash(f) for f in Path(__file__).parent.glob("[!._]*.py")},
        "changed tool; regenerate plan",
    )
    # A hand-edited capacity can exceed the bounds compiled into the module.
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        node = next((s["node"] for s in plan["sites"] if s["side"] == "k"), None)
        check = Path(tmp) / "plan"
        expected = prepare(
            src, check, plan["scope"], plan["capacity"], plan["depth"], node
        )
        require(
            plan == expected
            and (plan_dir / "instrumentation.patch").read_bytes()
            == (check / "instrumentation.patch").read_bytes(),
            "plan changed; regenerate",
        )
    require(command and not out.exists(), "need fresh output and command")
    out.mkdir(parents=True)
    raw = out / "evidence"
    raw.mkdir()
    for name in ("plan.json", "instrumentation.patch", src.name):
        (raw / name).write_bytes((plan_dir / name).read_bytes())
    # A runner supplied via -c or an importing application resolves the temporary module first.
    env = dict(os.environ, CF_RAW=str(raw.resolve()), PYTHONDONTWRITEBYTECODE="1")
    provenance = out / "provenance"
    provenance.mkdir()
    for f in Path(__file__).parent.glob("[!._]*.py"):
        shutil.copyfile(f, provenance / f.name)
    env["PYTHONPATH"] = os.pathsep.join(
        [
            str(raw.resolve()),
            str(provenance.resolve()),
            str(src.parent),
            env.get("PYTHONPATH", ""),
        ]
    )
    argv = list(command)
    # An ordinary Python file normally inserts its own directory ahead of the probe.
    if (
        len(argv) > 1
        and Path(argv[0]).name.startswith("python")
        and Path(argv[1]).is_file()
    ):
        runner = Path(argv[1]).resolve()
        require(runner != src, "pass a separate runner importing the profiled module")
        env["PYTHONPATH"] = os.pathsep.join([env["PYTHONPATH"], str(runner.parent)])
        argv[1:2] = [
            "-c",
            'import runpy,sys;sys.argv=sys.argv[1:];runpy.run_path(sys.argv[0],run_name="__main__")',
            str(runner),
        ]
    begin = time.monotonic()
    status = subprocess.run(argv, env=env, cwd=raw)
    receipt = dict(
        tool=plan["tools"],
        source=plan["graph"]["sha256"],
        command_hash=digest(command),
        returncode=status.returncode,
        seconds=time.monotonic() - begin,
        accuracy="runner responsibility",
        benchmark="unmeasured",
    )
    (provenance / "receipt.json").write_text(encode(receipt))
    status.check_returncode()
    records = sorted(raw.glob("*.raw"))
    require(records, "no trace; verify module resolution and launched site")
    run = uuid.uuid4().hex
    index = []
    for record in records:
        value = json.loads(record.read_text())
        r = decode(
            plan,
            capture=run,
            **value,
            raw_hash=file_hash(record),
            plan_hash=file_hash(raw / "plan.json"),
        )
        head = save(r, out / record.stem)
        index.append(
            dict(
                id=record.stem,
                identity=head["identity"],
                rank=value["rank"],
                coverage=head["coverage"],
            )
        )
        print(record.stem, head["coverage"])
    (out / "index.json").write_text(encode(dict(run=run, calls=index)))


def main():
    parser = argparse.ArgumentParser()
    subs = parser.add_subparsers(dest="action", required=True)
    for name, help_text in {
        "inspect": "Read DSL source without running or instrumenting it",
        "samples": "Import validated per-rank msOpProf exports from a manifest",
        "collect": "Run a trusted accuracy-checking runner with the planned module",
        "validate": "Check one report, its evidence and references",
        "migrate": "Convert v1 into a separate v2 directory",
        "fuse": "Link business stages, device instances and optional hardware tracks",
        "view": "Render an offline v2 instance browser",
        "correlate": "Attach profiled instructions using a verified template",
        "verify-session": "Recompute every call and check the runner receipt",
        "join": "Match protocol endpoints with optional clock calibration",
    }.items():
        p = subs.add_parser(name, help=help_text)
        if name == "inspect":
            p.add_argument(
                "--operations",
                type=Path,
                help="JSON map of qualified names to communication roles",
            )
            p.add_argument("--source", type=Path, required=True)
        elif name == "collect":
            p.add_argument("--plan", type=Path, required=True)
            p.add_argument("command", nargs=argparse.REMAINDER)
        else:
            p.add_argument("report", type=Path)
        if name == "fuse":
            p.add_argument("--instances", type=Path, required=True)
            p.add_argument("--hardware", type=Path)
        if name == "join":
            p.add_argument("--endpoints", type=Path, required=True)
            p.add_argument("--clock-model", type=Path)
        if name == "correlate":
            p.add_argument("--asc", type=Path)
            p.add_argument("--source", type=Path)
            p.add_argument("--profile", type=Path, required=True)
            p.add_argument("--config", type=Path, required=True)
        if name not in ("validate", "verify-session"):
            p.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    if a.action == "inspect":
        operations = (
            json.loads(a.operations.read_text(encoding="utf8")) if a.operations else {}
        )
        require(
            isinstance(operations, dict)
            and all(
                isinstance(k, str)
                and "." in k
                and v in ("submit", "notify", "wait", "reduce", "observe")
                for k, v in operations.items()
            ),
            "use qualified operation names and supported communication roles",
        )
        graph = inspect_source(a.source, operations=operations)
        a.out.mkdir(parents=True)
        (a.out / "graph.json").write_text(encode(graph))
        print(len(graph["nodes"]), "nodes")
    elif a.action == "samples":
        from hardware import ingest

        try:
            result = ingest(a.report)
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
        with a.out.open("x", encoding="utf8") as stream:
            stream.write(encode(result))
        print(len(result["samples"]), "rank-local tracks")
    elif a.action == "collect":
        collect(a.plan, a.out, a.command[1:] if a.command[:1] == ["--"] else a.command)
    elif a.action == "verify-session":
        from verify_session import verify

        print(verify(a.report), "calls replayed")
    elif a.action == "join":
        from exchange import join

        model = json.loads(a.clock_model.read_text()) if a.clock_model else None
        endpoints = [json.loads(line) for line in a.endpoints.read_text().splitlines()]
        save(join(load(a.report), endpoints, model), a.out, source=a.report)
    elif a.action == "fuse":
        from fusion import fuse

        fuse(a.report, a.instances, a.hardware, a.out)
    elif a.action == "view":
        from view import render

        render(load(a.report), a.out)
    elif a.action == "correlate":
        from drilldown import attach_events

        save(
            attach_events(
                load(a.report),
                a.profile,
                json.loads(a.config.read_text()),
                a.asc,
                a.source,
            ),
            a.out,
            source=a.report,
        )
    elif a.action == "migrate":
        save(migrate(load(a.report)), a.out)
    else:
        data = load(a.report)
        print(data.get("meta", data).get("counts", "v1 verified"))


if __name__ == "__main__":
    main()
