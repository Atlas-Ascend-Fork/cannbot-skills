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

"""Batch-export msopprof traces for every case under a camodel root."""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path


def flatten_result(out_dir, old, clean):
    """Make <out_dir>/trace.json the canonical path; optionally drop OPPROF_*."""
    trace = Path(old.get("trace") or "")
    flat = out_dir / "trace.json"
    if trace.is_file() and trace.resolve() != flat.resolve() and not flat.exists():
        shutil.copy2(trace, flat)
    if flat.is_file():
        old["native_trace"] = str(trace) if trace != flat else old.get("native_trace")
        old["trace"] = str(flat)
    if clean:
        for stale in out_dir.glob("OPPROF_*"):
            if stale.is_dir():
                shutil.rmtree(stale)
        old["visualize_data"] = None
        old["native_trace"] = None
    (out_dir / "trace_result.json").write_text(json.dumps(old, indent=2, ensure_ascii=False))
    return old


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camodel-root", required=True)
    ap.add_argument("--trace-root", required=True)
    ap.add_argument("--soc", default="Kirin9030", choices=["Kirin9030", "KirinX90"])
    ap.add_argument("--cann-root", default=None)
    ap.add_argument("--env-script", default=None)
    ap.add_argument("--msopprof", default=None)
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--case-ids", default=None)
    ap.add_argument("--clean", action="store_true",
                    help="copy trace.json to <trace-root>/<case>/trace.json and remove OPPROF_*")
    ap.add_argument("--strict", action="store_true")
    args = ap.parse_args()

    camodel_root = Path(args.camodel_root).resolve()
    trace_root = Path(args.trace_root).resolve()
    trace_root.mkdir(parents=True, exist_ok=True)
    wanted = set(x.strip() for x in args.case_ids.split(",") if x.strip()) if args.case_ids else None
    script = Path(__file__).with_name("export_trace.py")
    summary = []
    failures = 0
    for case_dir in sorted(camodel_root.iterdir()):
        if not case_dir.is_dir():
            continue
        # trace_root may live inside camodel_root; do not treat it as a case.
        if case_dir.resolve() == trace_root.resolve():
            continue
        case = case_dir.name
        if wanted and case not in wanted:
            continue
        sim_log = case_dir / "sim_log"
        if not sim_log.is_dir():
            summary.append({"case": case, "status": "unavailable", "reason": "sim_log missing"})
            failures += 1
            continue
        out_dir = trace_root / case
        existing = out_dir / "trace_result.json"
        if existing.is_file():
            try:
                old = json.loads(existing.read_text())
                if old.get("status") == "complete":
                    if args.clean or not (out_dir / "trace.json").is_file():
                        old = flatten_result(out_dir, old, args.clean)
                    summary.append({
                        "case": case,
                        **{k: old.get(k) for k in ("status", "trace", "visualize_data", "reason")},
                    })
                    continue
            except Exception:
                pass
        cmd = [sys.executable, str(script), "--sim-log", str(sim_log), "--out-dir", str(out_dir),
               "--soc", args.soc, "--timeout", str(args.timeout)]
        if args.cann_root:
            cmd += ["--cann-root", args.cann_root]
        if args.env_script:
            cmd += ["--env-script", args.env_script]
        if args.msopprof:
            cmd += ["--msopprof", args.msopprof]
        if args.clean:
            cmd += ["--clean"]
        proc = subprocess.run(cmd, text=True, capture_output=True)
        result = {}
        try:
            result = json.loads((out_dir / "trace_result.json").read_text())
        except Exception:
            result = {"status": "unavailable", "reason": (proc.stdout or "") + (proc.stderr or "")}
        summary.append({"case": case, **{k: result.get(k) for k in ("status", "trace", "visualize_data", "reason")}})
        if result.get("status") != "complete":
            failures += 1
            print(f"[{case}] {result.get('status')}: {result.get('reason')}", file=sys.stderr)
        else:
            print(f"[{case}] complete: {result.get('trace')}")
    (trace_root / "trace-summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"cases={len(summary)} failures={failures}")
    return 1 if args.strict and failures else 0


if __name__ == "__main__":
    sys.exit(main())
