#!/usr/bin/env python3
#
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
#
# ----------------------------------------------------------------------------------------------------------
"""Record a profiler invocation. Dry-run by default, no global environment edits."""

import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def plan(
    engine,
    output,
    command,
    metric="PipeUtilization",
    sim_lib=None,
    device=None,
    kernel_name=None,
    timeout=None,
):
    if not command:
        raise ValueError("Application command required after --")
    env = {}
    app = shlex.join(command)
    prof = str(Path(output).absolute() / "raw")
    if engine == "msprof":
        if sim_lib:
            raise ValueError("Never attach simulator runtime to a hardware capture")
        argv = [
            "msprof",
            "--output=" + prof,
            "--application=" + app,
            "--aic-metrics=" + metric,
        ]
        if device is not None:
            env["ASCEND_RT_VISIBLE_DEVICES"] = str(device)
    elif engine == "cann-sim":
        if device is not None:
            raise ValueError("CANN CPU simulation does not select/reset a physical NPU")
        if sim_lib is None:
            raise ValueError("Explicit installed --sim-lib-dir required")
        # Keep the user-facing path (often tools/simulator/<SoC>/lib, a symlink):
        # resolving it to aarch64-linux/simulator/dav_XXXX/lib makes the simulator
        # pick a different config and aclnn init fails. Resolve only for validation.
        lib = Path(sim_lib).expanduser().absolute()
        resolved = lib.resolve(strict=True)
        if not all(
            (resolved / f).is_file()
            for f in ("libruntime_camodel.so", "libnpu_drv_camodel.so")
        ):
            raise ValueError("Not a validated CANN simulator runtime directory")
        # Put the simulator first, but keep the CANN runtime/libraries visible:
        # torch_npu still needs aclnn op configs and lib64 to build inputs.
        inherited = os.environ.get("LD_LIBRARY_PATH", "")
        cann_root = os.environ.get("ASCEND_HOME_PATH", "")
        layers = [str(lib)]
        layers.extend(x for x in inherited.split(os.pathsep) if x)
        if cann_root:
            layers.extend(
                [
                    str(Path(cann_root) / "lib64"),
                    str(Path(cann_root) / "runtime" / "lib64"),
                ]
            )
        env["LD_LIBRARY_PATH"] = os.pathsep.join(dict.fromkeys(layers))
        argv = [
            "msopprof",
            "simulator",
            "--application=" + app,
            "--output=" + prof,
            "--aic-metrics=" + metric,
            "--core-id=0",
        ]
        # Without --kernel-name the simulator can pick the first Cast kernel
        # instead of the operator under analysis; always pin it when known.
        if kernel_name:
            argv.append("--kernel-name=" + kernel_name)
        if timeout is not None:
            if timeout < 1:
                raise ValueError("Simulator timeout must be at least 1 minute")
            argv.append("--timeout=" + str(timeout))
    elif engine == "tilelang":
        if device is not None or sim_lib:
            raise ValueError(
                "TileLang CPU simulator must not inherit a CANN sim device/runtime override"
            )
        argv = command
    else:
        raise ValueError("Unknown capture engine")
    return argv, env


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("engine", choices=("msprof", "cann-sim", "tilelang"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--source", type=Path, action="append", required=True)
    p.add_argument(
        "--metric", choices=("PipeUtilization", "Memory"), default="PipeUtilization"
    )
    p.add_argument("--sim-lib-dir", type=Path)
    p.add_argument("--device", type=int)
    p.add_argument(
        "--kernel-name",
        help="Pin the device kernel (required for simulator to skip Cast/helper kernels)",
    )
    p.add_argument("--timeout", type=int, help="Simulator timeout in minutes")
    p.add_argument("--run", action="store_true")
    # parse_known_args would swallow mistakes; split exactly at the application delimiter.
    import sys

    if "--" not in sys.argv and any(x in sys.argv for x in ("--help", "-h")):
        p.print_help()
        return
    try:
        split = sys.argv.index("--")
    except ValueError:
        p.error("Separate the application command with --")
    a = p.parse_args(sys.argv[1:split])
    app_start = split + 1
    app_argv = sys.argv[app_start:]
    try:
        if a.device is not None and a.device < 0:
            raise ValueError("Device id must be nonnegative")
        if a.output.exists() or a.output.is_symlink():
            raise ValueError("Capture output must be a new directory")
        sources = []
        for x in a.source:
            sources.append({"path": str(x.resolve(strict=True)), "sha256": sha(x)})
        argv, override = plan(
            a.engine,
            a.output,
            app_argv,
            a.metric,
            a.sim_lib_dir,
            a.device,
            kernel_name=a.kernel_name,
            timeout=a.timeout,
        )
        info = {
            "engine": a.engine,
            "argv": argv,
            "sources_before": sources,
            "environment_override": {
                k: v for k, v in override.items() if k != "LD_LIBRARY_PATH"
            },
            "sim_lib_dir": str(a.sim_lib_dir) if a.sim_lib_dir else None,
            "runtime_root": os.environ.get("ASCEND_HOME_PATH"),
            "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "dry_run": not a.run,
            "note": "Capture wrapper, not an accuracy scorer or a proof of hardware saturation",
        }
        if a.engine != "msprof":
            info["simulation_scope"] = {
                "core_group": 0,
                "policy": "Single-core-group diagnostic only; preserve original task mapping and C/V lanes",
                "enforcement": (
                    "--core-id=0 selects CANN parsing, not execution; runner scope must be checked"
                    if a.engine == "cann-sim"
                    else "Runner must select core group 0 before program expansion/execution; "
                    "wrapper does not rewrite kernel"
                ),
            }
        if not a.run:
            print(json.dumps(info, indent=2))
            return
        if shutil.which(argv[0]) is None:
            raise ValueError(f"Tool/application not found: {argv[0]}")
        inherited = os.environ.get("LD_LIBRARY_PATH", "")
        if a.engine == "msprof" and (
            "simulator/" in inherited or "camodel" in inherited
        ):
            raise ValueError(
                "Hardware process inherits a simulator runtime; fix its environment first"
            )
        a.output.mkdir(parents=True)
        try:
            version = subprocess.run(
                [argv[0], "--version"], capture_output=True, text=True, timeout=10
            )
            info["tool_version"] = {
                "returncode": version.returncode,
                "output": (version.stdout + version.stderr)[:2000],
            }
        except (OSError, subprocess.TimeoutExpired) as e:
            info["tool_version"] = {"unavailable": str(e)}
        info["tool_path"] = shutil.which(argv[0])
        with (a.output / "capture.log").open("w") as log:
            completed = subprocess.run(
                argv,
                env={**os.environ, **override},
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        info["returncode"] = completed.returncode
        info["source_check_errors"] = []
        unchanged = []
        for source in sources:
            try:
                unchanged.append(sha(source["path"]) == source["sha256"])
            except OSError as e:
                unchanged.append(False)
                info["source_check_errors"].append(str(e))
        info["sources_unchanged"] = all(unchanged)
        info["status"] = (
            "command_completed"
            if completed.returncode == 0 and info["sources_unchanged"]
            else "failed"
        )
        with (a.output / "capture.json").open("x") as stream:
            json.dump(info, stream, indent=2)
        print(json.dumps(info, indent=2))
        if info["status"] != "command_completed":
            raise SystemExit(completed.returncode or 2)
    except (ValueError, OSError) as e:
        p.exit(2, f"capture: {e}\n")


if __name__ == "__main__":
    main()
