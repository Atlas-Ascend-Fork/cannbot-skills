#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Build a compact, self-contained Stage 4 -> Stage 5 optimization handoff package.

Enables clean-context optimization handoff (fresh subagent or clean Stage 5 turn) by
bundling baseline package/git identity, fast A/B command, static A2 anti-pattern scan,
msprof structural diagnosis, and ONLY the routed pattern micro-cards to read.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from diagnose_profile import DEFAULT_L2_BYTES, diagnose_metrics, load_steady_metrics
from scan_a2_perf_antipatterns import load_waivers, scan_directory


def git_head(cwd: Path) -> str:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        return res.stdout.strip() if res.returncode == 0 else "unknown"
    except OSError:
        return "unknown"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Create Stage 4 -> Stage 5 perf_handoff.json for clean-context tuning."
    )
    ap.add_argument(
        "--run-dir",
        required=True,
        help="Evidence run directory containing plan.json & installed.json",
    )
    ap.add_argument(
        "--kernel-dir",
        required=True,
        help="Target arch22 kernel/host directory to scan",
    )
    ap.add_argument(
        "--profile",
        required=True,
        help="Baseline msprof op_summary*.csv or PROF_* directory",
    )
    ap.add_argument(
        "--op-name", default="", help="Optional op name filter for msprof CSV"
    )
    ap.add_argument(
        "--fast-ab-cmd",
        required=True,
        help="Single 1-5s representative bench + smoke command",
    )
    ap.add_argument(
        "--build-cmd", required=True, help="Incremental rebuild + install command"
    )
    ap.add_argument(
        "--workspace-bytes",
        type=int,
        default=None,
        help="Total kernel workspace bytes across cores",
    )
    ap.add_argument("--l2-bytes", type=int, default=DEFAULT_L2_BYTES)
    ap.add_argument("--det-csv", default="")
    ap.add_argument("--nondet-csv", default="")
    ap.add_argument("--waivers", default="")
    ap.add_argument(
        "--arch-strategy",
        choices=("", "REWRITE_A2_NATIVE", "ADAPT_IN_PLACE"),
        default="",
        help="Optional GATE-1 ARCH_STRATEGY (REWRITE_A2_NATIVE activates A2-PERF-11 anti-shelling)",
    )
    ap.add_argument(
        "--bound",
        choices=("", "compute", "memory"),
        default="",
        help="Optional Roofline bound class ('compute' or 'memory') for CRUSHED_COMPUTE_UTILIZATION check",
    )
    ap.add_argument(
        "--out",
        default="",
        help="Output JSON path (default: <run-dir>/perf_handoff.json)",
    )
    args = ap.parse_args(argv)

    run_dir = Path(args.run_dir).resolve()
    kernel_dir = Path(args.kernel_dir).resolve()
    installed_path = run_dir / "installed.json"
    installed = (
        json.loads(installed_path.read_text(encoding="utf-8"))
        if installed_path.exists()
        else {}
    )

    # 1. Static A2 anti-pattern lint (with multi-file 512B alignment & optional REWRITE_A2_NATIVE anti-shelling)
    waivers = load_waivers(Path(args.waivers)) if args.waivers else []
    target_files, lint_findings = scan_directory(
        kernel_dir, waivers=waivers, arch_strategy=args.arch_strategy
    )
    unwaived_lint = [x for x in lint_findings if not x["waived"]]

    # 2. msprof diagnosis
    metrics = load_steady_metrics(Path(args.profile), args.op_name)
    det_us = (
        load_steady_metrics(Path(args.det_csv), args.op_name)["duration_us"]
        if args.det_csv
        else None
    )
    nondet_us = (
        load_steady_metrics(Path(args.nondet_csv), args.op_name)["duration_us"]
        if args.nondet_csv
        else None
    )
    diag = diagnose_metrics(
        metrics,
        workspace_bytes=args.workspace_bytes,
        l2_bytes=args.l2_bytes,
        det_us=det_us,
        nondet_us=nondet_us,
        bound=args.bound or None,
    )

    routed_cards = sorted(
        set(diag["routed_pattern_cards"]) | {x["pattern_card"] for x in unwaived_lint}
    )
    routed_probes = sorted(
        set(diag["routed_probes"]) | {x["probe"] for x in unwaived_lint}
    )
    if not routed_cards:
        routed_cards = ["references/patterns/l1_double_buffer_and_tile_merge.md"]

    lint_high_rules = sorted(
        {x["rule"] for x in unwaived_lint if x["severity"] == "high"}
    )
    subagent_prompt = (
        "Stage-5 Clean-Context CODE-EDITING Optimization Handoff "
        "(invoke as FOREGROUND subagent, run_in_background=false). "
        "DO NOT run a read-only paper review: you MUST edit kernel/host source on a git branch, rebuild with "
        f"build_cmd=`{args.build_cmd}`, and measure real before_us/after_us timing "
        f"with fast_ab_cmd=`{args.fast_ab_cmd}`. "
        f"Baseline commit={git_head(kernel_dir if kernel_dir.is_dir() else kernel_dir.parent)}, "
        f"kernel_dir={kernel_dir}, run_dir={run_dir}. "
        f"Unresolved P0 msprof symptoms: {diag['p0_symptoms'] or 'none'}. "
        f"Unwaived high static anti-patterns: {lint_high_rules or 'none'}. "
        f"Read ONLY these routed micro-cards: {routed_cards} (and probes: {routed_probes}). "
        f"Fix all high static anti-patterns first, then iterate structural A/B; if any P0 remains and 2 consecutive "
        f"rounds each gain <15%, STOP micro-tweaks and execute a Tier-1 structural pivot. "
        "Record every EXECUTED round with measured positive before_us, after_us, gain_pct, tier, "
        "and decision (kept/reverted) plus subagent_handoff_executed=true in optimization_evidence.json "
        "(proposed-only rounds with after_us=null are rejected)."
    )

    handoff = {
        "schema_version": 2,
        "arch_strategy": args.arch_strategy or None,
        "bound": args.bound or None,
        "baseline": {
            "git_commit": git_head(
                kernel_dir if kernel_dir.is_dir() else kernel_dir.parent
            ),
            "package_sha256": installed.get("package_sha256", "unknown"),
            "run_dir": str(run_dir),
            "kernel_dir": str(kernel_dir),
            "kernel_files": target_files,
        },
        "commands": {
            "build_and_install": args.build_cmd,
            "fast_ab_and_smoke": args.fast_ab_cmd,
        },
        "static_lint": {
            "high": sum(1 for x in unwaived_lint if x["severity"] == "high"),
            "medium": sum(1 for x in unwaived_lint if x["severity"] == "medium"),
            "findings": unwaived_lint,
        },
        "profile_diagnosis": diag,
        "routed_pattern_cards": routed_cards,
        "routed_probes": routed_probes,
        "stagnation_pivot_policy": {
            "micro_gain_threshold_pct": 15.0,
            "max_consecutive_micro_rounds_with_p0": 2,
            "rule": (
                "If any P0 symptom remains and 2 consecutive optimization rounds each yield <15% gain, "
                "STOP Tier-2 micro-tweaks and execute a Tier-1 Architectural Pivot on a git branch."
            ),
        },
        "subagent_handoff_prompt": subagent_prompt,
    }

    out_path = Path(args.out) if args.out else (run_dir / "perf_handoff.json")
    out_path.write_text(
        json.dumps(handoff, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "handoff": str(out_path),
                "health_status": diag["health_status"],
                "p0_symptoms": diag["p0_symptoms"],
                "lint_high": handoff["static_lint"]["high"],
                "routed_pattern_cards": routed_cards,
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
