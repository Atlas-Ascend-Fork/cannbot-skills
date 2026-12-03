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
"""Aggregate verified review measurements from local validation artifacts."""

import argparse
import json
import math
from pathlib import Path

from model_client import REVIEW_MODEL, TOKEN_FIELDS


SKILL_DIR = Path(__file__).resolve().parents[1]
VALIDATION_DIR = SKILL_DIR / "evals" / "validation"
RESULTS_DIR = SKILL_DIR / "output" / "validation" / "serial"


def count(row, field):
    value = row[field]
    if type(value) is not int or value < 0:
        raise ValueError(f"expected a nonnegative integer for {field}")
    return value


def elapsed(row):
    value = row["elapsed_seconds"]
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError("invalid elapsed_seconds")
    return value


def case_metrics(case, meta):
    if meta["complete"] is not True or meta["failures"] != []:
        raise ValueError("review is incomplete")
    if meta["model"] != REVIEW_MODEL:
        raise ValueError(f"unexpected model, expected {REVIEW_MODEL}")
    lines = count(meta, "reviewed_added_lines")
    if lines == 0 or lines != count(case, "added"):
        raise ValueError(
            "reviewed_added_lines must be positive and match manifest added"
        )
    attempts = meta["api_attempts"]
    if not isinstance(attempts, list) or not attempts:
        raise ValueError("missing API attempts")
    usage = dict.fromkeys(TOKEN_FIELDS, 0)
    for number, attempt in enumerate(attempts, 1):
        if attempt["response_model"] != REVIEW_MODEL:
            raise ValueError(f"unexpected response model on API attempt {number}")
        elapsed(attempt)
        for field in TOKEN_FIELDS:
            usage[field] += count(attempt["usage"], field)
    for field in TOKEN_FIELDS:
        if usage[field] != count(meta["usage"], field):
            raise ValueError(f"API attempt sum disagrees with review usage for {field}")
    return dict(
        reviewed_added_lines=lines,
        requests=len(attempts),
        log_statements=count(meta, "log_statements"),
        findings=count(meta, "findings"),
        elapsed_seconds=elapsed(meta),
        **usage,
    )


def aggregate(cases_path, results):
    cases = json.loads(cases_path.read_text(encoding="utf-8"))
    if not isinstance(cases, list) or not cases:
        raise ValueError("expected a nonempty array of validation cases")
    seen = set()
    totals = {}
    schedule_path = results / "run.json"
    schedule = (
        json.loads(schedule_path.read_text(encoding="utf-8"))
        if schedule_path.exists()
        else None
    )
    if schedule is not None:
        if schedule["concurrent_cases"] != 1 or [
            r["id"] for r in schedule["cases"]
        ] != [c["id"] for c in cases]:
            raise ValueError("serial run does not match the case manifest")
    rows = []
    previous_end = 0
    for position, case in enumerate(cases, 1):
        ident = case.get("id") if isinstance(case, dict) else None
        if (
            not isinstance(ident, str)
            or not ident
            or Path(ident).name != ident
            or ident == ".."
        ):
            raise ValueError(f"invalid case ID at manifest entry {position}")
        if ident in seen:
            raise ValueError(f"duplicate case ID {ident}")
        seen.add(ident)
        path = results / ident / "review_meta.json"
        try:
            meta = json.loads(path.read_text(encoding="utf-8"))
            metrics = case_metrics(case, meta)
            for field, value in metrics.items():
                totals[field] = totals.get(field, 0) + value
            if schedule is not None:
                record = schedule["cases"][position - 1]
                start, end = record["start_monotonic_ns"], record["end_monotonic_ns"]
                if (
                    start < previous_end
                    or end <= start
                    or record["exit_code"] != 0
                    or record["input_sha256"] != case["sha256"]
                    or meta.get("do_sample") is not False
                    or meta.get("reasoning_effort") != "low"
                ):
                    raise ValueError(
                        "overlapping intervals, invalid run, or different input/settings"
                    )
                rows.append(dict(id=ident, process_elapsed_ns=end - start, **metrics))
                previous_end = end
        except (OSError, TypeError, ValueError, KeyError) as exc:
            raise ValueError(f"{path}: {exc}") from exc
    lines = totals["reviewed_added_lines"]
    per_1000 = {
        field: value * 1000 / lines
        for field, value in totals.items()
        if field != "reviewed_added_lines"
    }
    report = dict(
        model=REVIEW_MODEL, cases=len(cases), **totals, per_1000_added_lines=per_1000
    )
    if schedule is not None:
        report["case_measurements"] = rows
        report["process_elapsed_ns"] = sum(r["process_elapsed_ns"] for r in rows)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, default=VALIDATION_DIR / "cases.json")
    parser.add_argument("--results", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()
    try:
        report = aggregate(args.cases, args.results)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Validation failed: {exc}\n")
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
