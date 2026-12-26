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

"""Compare completed msprof application collections using the standard timing protocol."""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import geometric_mean, median

from collect_perf_application import (
    SAMPLES_PER_CASE,
    atomic_write_json,
    normalized_op_name,
)

MAX_SPREAD = 0.10


def read_object(path):
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"需要 JSON 对象: {path}")
    return value


def read_collection(root):
    manifest = read_object(root / "collection_manifest.json")
    validation = read_object(root / "validation.json")
    if (
        manifest.get("status") != "complete"
        or manifest.get("mode")
        not in (
            "msprof_application_single_session",
            "msprof_application_session_series",
        )
        or manifest.get("samples_per_case") != SAMPLES_PER_CASE
        or manifest.get("pair_order") != "warmup_then_target"
        or manifest.get("warmup_time_included") is not False
        or manifest.get("aggregation") != "median_target_total_us"
    ):
        raise ValueError(f"缺少已完成的 msprof application 标准采集: {root}")
    expected = validation.get("expected_relevant_launches")
    if (
        validation.get("status") != "pass"
        or type(expected) is not int
        or expected <= 0
        or expected != validation.get("parsed_relevant_launches")
        or expected != validation.get("mapped_relevant_launches")
    ):
        raise ValueError(f"采集缺少完整的 launch 映射证据: {root}")

    csv_path = root / "performance.csv"
    rows = {}
    with csv_path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream, strict=True)
        for row in reader:
            case_id = row["case_id"]
            samples = json.loads(row["sample_total_us"])
            total = float(row["total_us"])
            if (
                not case_id
                or case_id in rows
                or row["aggregation"] != "median"
                or int(row["sample_count"]) != SAMPLES_PER_CASE
                or not isinstance(samples, list)
                or len(samples) != SAMPLES_PER_CASE
                or not all(
                    type(sample) in (int, float)
                    and math.isfinite(sample)
                    and sample > 0
                    for sample in samples
                )
                or not math.isclose(total, median(samples), rel_tol=0, abs_tol=1e-6)
            ):
                raise ValueError(
                    f"样本数、样本值或中位数无效: {csv_path}:{reader.line_num}"
                )
            rows[case_id] = {
                "median_us": total,
                "sample_total_us": samples,
                "spread_over_median": (max(samples) - min(samples)) / total,
                "warmup_kernel_sequence": row["warmup_kernel_sequence"],
                "target_kernel_sequence": row["target_kernel_sequence"],
                "csv": str(csv_path),
                "line": reader.line_num,
            }
    if (
        not rows
        or list(rows) != manifest.get("case_ids")
        or list(rows) != validation.get("case_order")
        or len(rows) != manifest.get("case_count_collected")
        or len(rows) != manifest.get("case_count_expected")
    ):
        raise ValueError(f"CSV、采集清单和验证记录的用例范围不一致: {root}")
    return manifest, rows


def protocol_identity(manifest):
    identity = manifest["identity"]
    warmup = manifest["warmup"]
    fields = (
        ("cases_csv_sha256", manifest["cases_csv_sha256"]),
        ("target_operator", normalized_op_name(manifest["target_operator"])),
        ("device_id", identity["device_id"]),
        ("cann_version", identity["cann_version"]),
        ("frequency", identity["frequency"]),
        ("aic_mode", manifest["aic_mode"]),
        ("aic_metrics", manifest.get("aic_metrics")),
        ("warmup_mode", warmup["mode"]),
        ("warmup_logical_op", warmup["logical_op"]),
        ("warmup_implementation", warmup["implementation"]),
        ("warmup_tensor_allocation", warmup["tensor_allocation"]),
        (
            "warmup_binary_sha256",
            warmup["binary_sha256"] if warmup["mode"] == "compiled" else None,
        ),
    )
    for key, value in fields:
        if key not in ("aic_metrics", "warmup_binary_sha256") and value in (
            None,
            "",
            [],
            {},
        ):
            raise ValueError(f"采集清单缺少有效比较身份: {key}")
    if warmup["mode"] == "compiled" and not warmup["binary_sha256"]:
        raise ValueError("采集清单缺少编译预热产物 SHA")
    return dict(fields)


def compare(baseline, candidate):
    if baseline == candidate:
        raise ValueError("基线和候选须来自两个采集目录")
    left_manifest, left = read_collection(baseline)
    right_manifest, right = read_collection(candidate)
    left_protocol = protocol_identity(left_manifest)
    right_protocol = protocol_identity(right_manifest)
    mismatches = [
        key
        for key, baseline_value in left_protocol.items()
        if baseline_value != right_protocol[key]
    ]
    if mismatches or list(left) != list(right):
        raise ValueError(f"采集协议或用例不一致: {', '.join(mismatches) or 'case_ids'}")

    rows = []
    for case_id, original in left.items():
        updated = right[case_id]
        row = {"case_id": case_id, "baseline": original, "candidate": updated}
        if original["warmup_kernel_sequence"] != updated["warmup_kernel_sequence"]:
            row.update(status="incomparable", reason="预热 Kernel 序列不一致")
        elif (
            max(original["spread_over_median"], updated["spread_over_median"])
            > MAX_SPREAD
        ):
            row.update(status="unstable", reason="样本离散度大于 10%")
        else:
            old, new = original["median_us"], updated["median_us"]
            row.update(
                status="ok", speedup=old / new, reduction_percent=(1 - new / old) * 100
            )
        rows.append(row)

    valid = [row["speedup"] for row in rows if row["status"] == "ok"]
    return {
        "status": "ok" if len(valid) == len(rows) else "incomplete",
        "protocol": "msprof_application_median_target_total_us",
        "comparison_identity": left_protocol,
        "baseline": {
            "collection": str(baseline),
            "identity": left_manifest["identity"],
        },
        "candidate": {
            "collection": str(candidate),
            "identity": right_manifest["identity"],
        },
        "per_case": rows,
        "summary": {
            "cases": len(rows),
            "comparable_cases": len(valid),
            "geomean_speedup": geometric_mean(valid) if valid else None,
        },
    }


def write_reports(out, result):
    out.mkdir()
    atomic_write_json(out / "performance.json", result)
    lines = [
        "# msprof application 标准计时对比",
        "",
        "| 用例 | 基线（µs） | 候选（µs） | 加速比 | 耗时降幅 |",
        "|---|---:|---:|---:|---:|",
    ]
    log = []
    for row in result["per_case"]:
        case = row["case_id"].replace("|", "\\|").replace("\r", " ").replace("\n", " ")
        original = row["baseline"]["median_us"]
        updated = row["candidate"]["median_us"]
        detail = row.get("reason")
        if row["status"] == "ok":
            detail = f"{row['speedup']:.4f}×"
            lines.append(
                f"| {case} | {original:.6g} | {updated:.6g} | {detail} | {row['reduction_percent']:.2f}% |"
            )
        else:
            lines.append(f"| {case} | {original:.6g} | {updated:.6g} | — | {detail} |")
        log.append(f"{case}: {original:.6g} → {updated:.6g} µs ({detail})")
    summary = result["summary"]
    lines.extend(["", f"可比较用例 {summary['comparable_cases']}/{summary['cases']}。"])
    if summary["geomean_speedup"] is not None:
        lines.append(f"有效用例加速比的几何平均为 {summary['geomean_speedup']:.4f}×。")
    lines.extend(
        ["", "采集身份、10 次样本和 CSV 行号见 [performance.json](performance.json)。"]
    )
    (out / "performance.log").write_text("\n".join(log) + "\n", encoding="utf-8")
    (out / "perf_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("--baseline", "--candidate", "--out"):
        parser.add_argument(arg, type=Path, required=True)
    args = parser.parse_args()
    try:
        result = compare(args.baseline.resolve(), args.candidate.resolve())
        write_reports(args.out, result)
    except (OSError, ValueError, KeyError, TypeError, csv.Error) as error:
        parser.exit(2, f"对比失败: {error}\n")
    print(args.out / "perf_report.md")
    return 0 if result["status"] == "ok" else 2


if __name__ == "__main__":
    raise SystemExit(main())
