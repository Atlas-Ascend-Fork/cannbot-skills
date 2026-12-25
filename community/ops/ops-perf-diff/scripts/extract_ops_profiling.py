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
"""Convert cannbot ``ops-profiling`` standard-timing output into canonical format.

``ops-profiling``'s ``collect_perf_application.py`` writes
``<out>/performance.csv`` with columns::

    case_id,total_us,aggregation,sample_count,min_us,max_us,
    spread_over_median,block_num,target_kernel_sequence,...

``total_us`` is already the median of 10 warmup→target pairs. This adapter maps
it to canonical ``asc_us`` and optionally joins a cases CSV for shape/dtype.

Usage:
    python3 extract_ops_profiling.py --input <performance.csv|dir>... \
        --output <json> --label baseline [--cases-csv <cases.csv>]
"""

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path


def _to_float(raw):
    if raw is None:
        return None
    text = str(raw).strip()
    if not text or text.upper() in {"N/A", "NA", "NONE", "NULL", "-"}:
        return None
    try:
        value = float(text)
    except ValueError:
        return None
    return value


def _find_perf_csv(inputs):
    files = []
    for raw in inputs:
        p = Path(raw)
        if p.is_file():
            files.append(p)
        elif p.is_dir():
            files.extend(sorted(p.rglob("performance.csv")))
    seen, out = set(), []
    for f in files:
        r = f.resolve()
        if r not in seen:
            seen.add(r)
            out.append(f)
    return out


def _load_cases(cases_csv):
    mapping = {}
    if not cases_csv:
        return mapping
    path = Path(cases_csv)
    if not path.is_file():
        print(f"[WARN] cases CSV 不存在: {path}", file=sys.stderr)
        return mapping
    with path.open(newline="", encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            key = row.get("testcase_name") or row.get("case_id") or row.get("case")
            if key is None:
                continue
            mapping[str(key)] = (
                row.get("input_shapes") or row.get("shape") or "?",
                row.get("input_dtypes") or row.get("dtype") or "?",
            )
    return mapping


def main():
    ap = argparse.ArgumentParser(
        description="ops-profiling performance.csv -> canonical JSON"
    )
    ap.add_argument(
        "--input",
        nargs="+",
        required=True,
        help="performance.csv 或包含它的目录（可多个）",
    )
    ap.add_argument("--output", required=True, help="输出 canonical JSON")
    ap.add_argument("--label", default="ops-profiling", help="baseline | current")
    ap.add_argument(
        "--cases-csv", default=None, help="可选：用例定义 CSV，用于补 shape/dtype"
    )
    args = ap.parse_args()

    files = _find_perf_csv(args.input)
    if not files:
        raise SystemExit("[ERROR] 未找到 performance.csv")

    shape_map = _load_cases(args.cases_csv)
    agg = {}
    diagnostics = []
    for path in files:
        try:
            with path.open(newline="", encoding="utf-8-sig") as fh:
                reader = csv.DictReader(fh)
                if not reader.fieldnames or "total_us" not in reader.fieldnames:
                    diagnostics.append(
                        f"{path}: 缺少 total_us 列（表头={reader.fieldnames}）"
                    )
                    continue
                for row in reader:
                    case_id = str(row.get("case_id") or row.get("testcase_name") or "")
                    total = _to_float(row.get("total_us"))
                    if not case_id or total is None or total <= 0:
                        continue
                    shape, dtype = shape_map.get(case_id, ("?", "?"))
                    slot = agg.setdefault(
                        (case_id, str(shape), str(dtype)), {"total": [], "spread": []}
                    )
                    slot["total"].append(total)
                    spread = _to_float(row.get("spread_over_median"))
                    if spread is not None:
                        slot["spread"].append(spread)
        except (OSError, csv.Error) as exc:
            diagnostics.append(f"{path}: {exc}")

    if not agg:
        for d in diagnostics:
            print(f"[WARN] {d}", file=sys.stderr)
        raise SystemExit("[ERROR] 没有可用的 total_us 数据")

    cases = []
    for (case_id, shape, dtype), slot in agg.items():
        values = slot["total"]
        entry = {
            "case": case_id,
            "shape": shape,
            "dtype": dtype,
            "asc_us": statistics.median(values),
            "ref_us": None,
            "valid": True,
            "samples": len(values),
        }
        if slot["spread"]:
            entry["spread_over_median"] = statistics.median(slot["spread"])
        cases.append(entry)
    cases.sort(key=lambda c: (str(c["case"]), c["shape"], c["dtype"]))

    report = {
        "schema_version": 1,
        "source": "ops-profiling",
        "label": args.label,
        "cases": cases,
        "diagnostics": diagnostics,
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[INFO] ops-profiling performance.csv -> {out}（{len(cases)} 个用例）")


if __name__ == "__main__":
    main()
