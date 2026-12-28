#!/usr/bin/env python3
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Export a Kirin camodel sim_log directory to msopprof Chrome Trace."""
import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path


def find_msopprof(explicit=None, cann_root=None):
    if explicit:
        return explicit
    found = shutil.which("msopprof")
    if found:
        return found
    cann = cann_root or os.environ.get("ASCEND_HOME_PATH") or os.environ.get("ASCEND_TOOLKIT_HOME")
    if cann:
        for rel in ("bin/msopprof", "tools/msopt/bin/msopprof"):
            p = Path(cann) / rel
            if p.is_file():
                return str(p)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim-log", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--soc", default="Kirin9030", choices=["Kirin9030", "KirinX90"])
    ap.add_argument("--msopprof", default=None)
    ap.add_argument("--cann-root", default=None)
    ap.add_argument("--env-script", default=None)
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--clean", action="store_true",
                    help="copy trace.json to <out-dir>/trace.json and remove OPPROF_*")
    ap.add_argument("--strict", action="store_true")
    args = ap.parse_args()

    sim_log = Path(args.sim_log).resolve()
    out = Path(args.out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    msopprof = find_msopprof(args.msopprof, args.cann_root)
    result = {
        "sim_log": str(sim_log),
        "out_dir": str(out),
        "soc": args.soc,
        "msopprof": msopprof,
        "status": "unavailable",
        "trace": None,
        "native_trace": None,
        "visualize_data": None,
        "reason": None,
    }
    if not sim_log.is_dir():
        result["reason"] = "sim_log directory not found"
    elif not msopprof:
        result["reason"] = "msopprof not found"
    else:
        cmd = [msopprof, "simulator", f"--export={sim_log}", f"--output={out}", f"--soc-version={args.soc}"]
        try:
            env = os.environ.copy()
            if args.cann_root:
                env["ASCEND_HOME_PATH"] = str(Path(args.cann_root).resolve())
            if args.env_script:
                cmd = ["bash", "-lc", "source %s && %s" % (shlex.quote(args.env_script), shlex.join(cmd))]
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=args.timeout, env=env)
            output = (proc.stdout or "") + (proc.stderr or "")
            (out / "msopprof.log").write_text(output)
            traces = sorted(out.glob("OPPROF_*/simulator/trace.json"))
            if proc.returncode == 0 and traces:
                result["status"] = "complete"
                native = traces[-1]
                flat = out / "trace.json"
                shutil.copy2(native, flat)
                result["trace"] = str(flat)
                result["native_trace"] = str(native)
                vis = native.parent / "visualize_data.bin"
                if args.clean:
                    for stale in out.glob("OPPROF_*"):
                        if stale.is_dir():
                            shutil.rmtree(stale)
                    result["visualize_data"] = None
                    result["native_trace"] = None
                else:
                    result["visualize_data"] = str(vis) if vis.is_file() else None
            else:
                result["status"] = "unavailable"
                result["reason"] = f"exit={proc.returncode}; trace found={bool(traces)}; output tail={output[-500:]}"
        except subprocess.TimeoutExpired:
            result["status"] = "unavailable"
            result["reason"] = f"msopprof timeout after {args.timeout}s"
        except Exception as exc:
            result["status"] = "unavailable"
            result["reason"] = str(exc)

    (out / "trace_result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if args.strict and result["status"] != "complete":
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
