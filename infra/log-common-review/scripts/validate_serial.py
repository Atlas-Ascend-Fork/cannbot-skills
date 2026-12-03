#!/usr/bin/env python3
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 CANN-Tools contributors
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Run the pinned CANN validation cases sequentially in fresh processes."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

from model_client import REVIEW_MODEL
from validation_metrics import RESULTS_DIR, SKILL_DIR, VALIDATION_DIR


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, default=RESULTS_DIR, help="本轮新的输出目录"
    )
    args = parser.parse_args()
    manifest = json.loads((VALIDATION_DIR / "cases.json").read_text(encoding="utf-8"))
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        parser.error("请指定空目录，避免混入历史计量")
    settings = [
        "--model",
        REVIEW_MODEL,
        "--reasoning-effort",
        "low",
        "--no-sampling",
        "--timeout",
        "900",
        "--retries",
        "0",
    ]
    run = {
        "concurrent_cases": 1,
        "cli_settings": settings,
        "rules_sha256": hashlib.sha256(
            (SKILL_DIR / "references" / "log-rules.md").read_bytes()
        ).hexdigest(),
        "cases": [],
    }
    for case in manifest:
        ident = case["id"]
        patch = VALIDATION_DIR / "inputs" / (ident + ".patch")
        digest = hashlib.sha256(patch.read_bytes()).hexdigest()
        if digest != case["sha256"]:
            parser.error(f"{ident} 输入哈希与清单不一致")
        row = {
            "id": ident,
            "input_sha256": digest,
            "started_utc": utc_now(),
            "start_monotonic_ns": time.monotonic_ns(),
        }
        completed = subprocess.run(
            [
                sys.executable,
                "-Es",
                str(Path(__file__).with_name("review_diff.py")),
                "--diff",
                str(patch),
                "--out",
                str(out / ident),
                "--name",
                "review",
                *settings,
            ]
        )
        row.update(
            end_monotonic_ns=time.monotonic_ns(),
            finished_utc=utc_now(),
            exit_code=completed.returncode,
        )
        run["cases"].append(row)
        (out / "run.json").write_text(
            json.dumps(run, indent=2) + "\n", encoding="utf-8"
        )
    return int(any(row["exit_code"] != 0 for row in run["cases"]))


if __name__ == "__main__":
    sys.exit(main())
