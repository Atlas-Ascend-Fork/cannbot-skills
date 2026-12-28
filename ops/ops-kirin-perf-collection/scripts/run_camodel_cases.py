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

"""Run Kirin cases through a project-provided runner while preserving camodel logs.

For every case:
  warmup runs (default 1) + formal runs (default 3)
Each run gets a unique CAMODEL_LOG_PATH. A case is marked ok only when every
formal run completes with exit_code == 0; the first successful formal run is
then copied to <case>/sim_log for downstream parsing/trace.

Runner placeholders: {case_id}, {kernel_bin}, {run_dir}
Verify placeholders: {case_id}, {run_dir}
"""
import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

try:
    import yaml
except Exception:
    yaml = None


def load_cases(path):
    text = Path(path).read_text()
    if path.endswith(".json"):
        data = json.loads(text)
    else:
        if yaml is None:
            raise SystemExit("PyYAML is required for YAML cases")
        data = yaml.safe_load(text)
    if isinstance(data, dict):
        data = data.get("cases", [])
    if not isinstance(data, list):
        raise SystemExit("cases file must be a list or contain 'cases'")
    return data


def cid(case):
    raw = case.get("case_id")
    if raw is None or str(raw).strip() == "":
        raw = case.get("id")
    value = "" if raw is None else str(raw).strip()
    if not value or value in (".", "..") or "/" in value or "\\" in value:
        raise SystemExit(f"invalid or missing case_id/id: {raw!r}")
    return value


def redirect(cmd, log_path):
    return f"{{ {cmd} ; }} > {shlex.quote(str(log_path))} 2>&1"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--runner-cmd", required=True, help="shell template; {case_id} {kernel_bin} {run_dir}")
    ap.add_argument("--verify-cmd", default=None)
    ap.add_argument("--project", default=".")
    ap.add_argument("--kernel-bin", default="")
    ap.add_argument("--soc", default="Kirin9030", choices=["Kirin9030", "KirinX90"])
    ap.add_argument("--cann-root", default=os.environ.get("ASCEND_HOME_PATH"))
    ap.add_argument("--env-script", default=None)
    ap.add_argument("--ld-preload", default=None)
    ap.add_argument("--build-cmd", default=None)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--formal", type=int, default=3)
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--case-ids", default=None)
    args = ap.parse_args()

    project = Path(args.project).resolve()
    out_root = Path(args.out_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    cases = load_cases(args.cases)
    if args.case_ids:
        wanted = [x.strip() for x in args.case_ids.split(",") if x.strip()]
        cases = [c for c in cases if cid(c) in wanted]
    if not cases:
        raise SystemExit("no cases to run")
    if args.formal < 1:
        raise SystemExit("--formal must be >= 1")

    env_base = os.environ.copy()
    if args.cann_root:
        cann = str(Path(args.cann_root).resolve())
        env_base["ASCEND_HOME_PATH"] = cann
        sim_lib = str(Path(cann) / "x86_64-linux" / "simulator" / args.soc / "lib")
        env_base["LD_LIBRARY_PATH"] = sim_lib + ":" + env_base.get("LD_LIBRARY_PATH", "")
    if args.ld_preload:
        env_base["LD_PRELOAD"] = args.ld_preload + ":" + env_base.get("LD_PRELOAD", "")

    if args.build_cmd:
        print(f"[build] {args.build_cmd}")
        proc = subprocess.run(["bash", "-lc", args.build_cmd], cwd=project, env=env_base,
                              text=True, capture_output=True)
        (out_root / "build.log").write_text((proc.stdout or "") + (proc.stderr or ""))
        if proc.returncode != 0:
            print("build failed; see build.log", file=sys.stderr)
            return 1

    failures = 0
    for case in cases:
        case_id = cid(case)
        case_dir = out_root / case_id
        case_dir.mkdir(parents=True, exist_ok=True)
        runs = []
        for role, count in (("warmup", args.warmup), ("formal", args.formal)):
            for idx in range(1, count + 1):
                run_dir = case_dir / f"{role}_{idx}"
                sim_log = run_dir / "sim_log"
                sim_log.mkdir(parents=True, exist_ok=True)
                env = env_base.copy()
                env["CAMODEL_LOG_PATH"] = str(sim_log)
                env["CASE_ID"] = case_id
                env["RUN_DIR"] = str(run_dir)
                cmd = args.runner_cmd.format(case_id=case_id, kernel_bin=args.kernel_bin, run_dir=str(run_dir))
                if args.env_script:
                    cmd = "source %s && %s" % (shlex.quote(args.env_script), cmd)
                cmd = redirect(cmd, run_dir / "run.log")
                print(f"[{case_id}] {role} {idx}: {cmd}")
                try:
                    proc = subprocess.run(["bash", "-lc", cmd], cwd=project, env=env,
                                          text=True, capture_output=True, timeout=args.timeout)
                    exit_code = proc.returncode
                except subprocess.TimeoutExpired:
                    exit_code = 124
                verify = None
                if args.verify_cmd and exit_code == 0:
                    vcmd = args.verify_cmd.format(case_id=case_id, run_dir=str(run_dir))
                    if args.env_script:
                        vcmd = "source %s && %s" % (shlex.quote(args.env_script), vcmd)
                    try:
                        vproc = subprocess.run(["bash", "-lc", vcmd], cwd=project, env=env,
                                               text=True, capture_output=True, timeout=args.timeout)
                        verify = {"exit_code": vproc.returncode,
                                  "output": ((vproc.stdout or "") + (vproc.stderr or ""))[-1000:]}
                        (run_dir / "verify.log").write_text(verify["output"])
                        if vproc.returncode != 0:
                            exit_code = vproc.returncode
                    except subprocess.TimeoutExpired:
                        verify = {"exit_code": 124, "output": "verify timeout"}
                        exit_code = 124
                runs.append({
                    "role": role, "index": idx, "exit_code": exit_code,
                    "verify": verify,
                    "sim_log": str(sim_log), "run_dir": str(run_dir),
                })
                if exit_code != 0:
                    failures += 1
                    break
            if any(r["role"] == role and r["exit_code"] != 0 for r in runs):
                break
        formal_runs = [r for r in runs if r["role"] == "formal"]
        all_formal_ok = (len(formal_runs) == args.formal and
                         all(r["exit_code"] == 0 for r in formal_runs))
        chosen = next((r for r in formal_runs if r["exit_code"] == 0), None) if all_formal_ok else None
        if chosen:
            dst = case_dir / "sim_log"
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(chosen["sim_log"], dst)
        result = {
            "case_id": case_id,
            "shape": case.get("shape"),
            "attrs": case.get("attrs"),
            "runs": runs,
            "chosen_run": chosen["run_dir"] if chosen else None,
            "ok": all_formal_ok,
        }
        (case_dir / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
        print(f"[{case_id}] ok={result['ok']} chosen={result['chosen_run']}")
    print(f"failures={failures}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
