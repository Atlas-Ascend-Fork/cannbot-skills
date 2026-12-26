# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Run a frozen plan against a fresh installation and guard performance commands."""

import argparse
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import time

from check_artifacts import digest, read, require, write
from check_cases import audit, observe, record_failure, validate


def protect(run):
    """Revalidate the actual files. A previous marker by itself is insufficient."""
    status = read(run / "case-check.json")
    require(status.get("scope") == "full", "full precision required")
    fresh = dict(audit(run), scope="full")
    require(fresh == status, "stale precision evidence")
    return fresh


def checkpoint(run):
    """Keep an immutable-by-convention copy outside the next build's output paths."""
    build = read(run / "build.json")
    package = Path(build["package"])
    dst = run / "validated"
    dst.mkdir()
    shutil.copy2(package, dst / package.name)
    require(
        digest(dst / package.name) == build["sha256"], "package changed while copying"
    )
    for name, folder in build["roots"].items():
        for sub in ("op_host", "op_api", "op_kernel"):
            src = Path(folder) / sub
            if src.is_dir():
                shutil.copytree(src, dst / name / sub, symlinks=True)
        entry = Path(folder) / "CMakeLists.txt"
        if entry.exists():
            shutil.copy2(entry, dst / name)
    shutil.copy2("build.sh", dst)
    return dst


def freeze(run, plan):
    validate(plan)
    require(plan["mode"] == "full", "use a full plan with a smoke subset")
    path = run / "plan.json"
    if not path.exists():
        write(path, plan)
        (run / "plan.sha256").write_text(digest(path) + "\n")
    require(
        plan == read(path)
        and digest(path) == (run / "plan.sha256").read_text().strip(),
        "changed plan: use a fresh run",
    )


def schedule(plan):
    """Change neighbours and positions without changing the seed or case identity."""
    cases = sorted(
        plan["cases"],
        key=lambda c: ("smoke" not in c["groups"], "regression" not in c["groups"]),
    )
    for repeat, order in enumerate((cases, cases[::-1], cases[1::2] + cases[::2])):
        for case in order:
            yield repeat, case


def work(run, adapter):
    sys.path.insert(0, str(adapter.parent))
    obj = runpy.run_path(str(adapter))
    plan = obj["plan"]
    freeze(run, plan)
    invoke = obj["invoke"]
    first = {}
    import json

    with (run / "observations.jsonl").open("x", encoding="utf-8") as out:
        for i, case in schedule(plan):
            write(run / "active.json", {"id": case["id"], "repeat": i})
            lib, checks, buffers = invoke(case)
            checks_ok = (
                isinstance(checks, dict)
                and set(checks) == set(case["outputs"])
                and all(x is True for x in checks.values())
            )
            if not checks_ok:
                record_failure(
                    run,
                    case,
                    i,
                    "comparison",
                    checks if isinstance(checks, dict) else {},
                )
            require(
                checks_ok,
                f"{case['id']}/{i}: comparison failed {checks}",
            )
            row = observe(run, case, i, checks, lib, buffers)
            out.write(json.dumps(row) + "\n")
            out.flush()
            allow_nd = case.get("allow_nondeterministic", False) is True
            if allow_nd:
                require(
                    case["inputs"].get("deterministic") is False,
                    f"allow_nondeterministic requires inputs.deterministic=false on {case['id']}",
                )
            elif (
                first.setdefault(case["id"], row["fingerprints"]) != row["fingerprints"]
            ):
                record_failure(run, case, i, "unstable", checks, row["fingerprints"])
                raise ValueError(f"{case['id']}/{i}: unstable output")
            print("PASS", i, case["id"], flush=True)
    (run / "active.json").unlink()


def test(run, adapter, timeout):
    require((run / "installed.json").is_file(), "verify installed package first")
    require(
        not (run / "observations.jsonl").exists(),
        "preserve previous observations, use a new run",
    )
    stamp = digest(adapter)
    cmd = [sys.executable, "-u", __file__, "_worker", str(run), str(adapter)]
    try:
        subprocess.run(cmd, check=True, timeout=timeout)
        require(digest(adapter) == stamp, "adapter changed during verification")
        result = dict(audit(run), scope="full")
        dst = checkpoint(run)
        shutil.copy2(adapter, dst / "adapter.py")
        require(
            result == dict(audit(run), scope="full"),
            "evidence changed during checkpoint",
        )
        write(run / "case-check.json", result)
        print("verified", result["cases"], "checkpoint", dst)
    except (subprocess.SubprocessError, ValueError, OSError):
        path = run / "active.json"
        print(
            "STOP",
            read(path) if path.exists() else "setup/audit",
            "remaining cases unverified",
            file=sys.stderr,
        )
        raise


def timed(run, command, timeout):
    require(command and command[0] != "--", "supply a performance command")
    before = protect(run)
    start = time.time_ns()
    measurements = run / "measurements.json"
    if measurements.exists():
        measurements.rename(run / f"previous-measurements-{start}.json")
    subprocess.run(command, check=True, timeout=timeout)
    require(protect(run) == before, "precision evidence changed during performance run")
    write(
        run / f"perf-{start}.json",
        {
            "start_ns": start,
            "end_ns": time.time_ns(),
            "measurements_sha256": digest(measurements)
            if measurements.exists()
            else None,
            "package": read(run / "build.json")["sha256"],
            "accuracy": before,
        },
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["test", "_worker", "perf", "check"])
    p.add_argument("run", type=Path)
    p.add_argument("args", nargs=argparse.REMAINDER)
    args = p.parse_args()
    run = args.run.resolve(strict=True)
    os.environ["RUN_DIR"] = str(run)
    timeout = int(os.environ.get("CYCLE_SECONDS", "600"))
    if "MIGRATION_DEADLINE_EPOCH" in os.environ:
        timeout = min(
            timeout, int(os.environ["MIGRATION_DEADLINE_EPOCH"]) - int(time.time()) - 10
        )
    require(timeout > 0, "time budget exhausted")
    if args.action == "check":
        print(protect(run))
    elif args.action == "perf":
        timed(run, args.args, timeout)
    else:
        require(len(args.args) == 1, "supply one Python adapter")
        adapter = Path(args.args[0]).resolve(strict=True)
        if args.action == "test":
            test(run, adapter, timeout)
        else:
            work(run, adapter)


if __name__ == "__main__":
    try:
        main()
    except (
        ValueError,
        OSError,
        TypeError,
        KeyError,
        subprocess.SubprocessError,
    ) as exc:
        print(f"BLOCKED: {exc}", file=sys.stderr)
        sys.exit(2)
