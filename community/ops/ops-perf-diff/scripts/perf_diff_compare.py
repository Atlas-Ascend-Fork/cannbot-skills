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
"""Compare operator performance before/after a code change.

Input: one or more ``performance.json`` files produced by
``tool-perf-collect`` (msprof_profile_run.sh --quick/--compare) for the
baseline side, and the same for the current side.

Each side may contain several rounds; per-case metrics are aggregated by
median across rounds. The primary decision metric is normalized by the
reference (model.py) timing, which cancels most run-to-run machine drift:

    delta      = cur_asc / base_asc - 1
    norm_delta = (cur_asc / cur_ref) / (base_asc / base_ref) - 1

Output: ``perf_diff.json`` + ``perf_diff_report.md``.
"""

import argparse
import datetime as _dt
import json
import math
import statistics
import sys
from pathlib import Path


def _iter_json_files(paths):
    for raw in paths:
        p = Path(raw)
        if p.is_dir():
            found = sorted(p.rglob("performance.json"))
            if not found:
                raise SystemExit(f"[ERROR] 目录下没有 performance.json: {p}")
            for f in found:
                yield f
        elif p.is_file():
            yield p
        else:
            raise SystemExit(f"[ERROR] 文件不存在: {p}")


def _case_key(row):
    shape = row.get("shape", "?")
    dtype = row.get("dtype", "?")
    case = row.get("case")
    return (case, str(shape), str(dtype))


def load_side(paths, label):
    agg = {}
    files = list(_iter_json_files(paths))
    if not files:
        raise SystemExit(f"[ERROR] {label} 未提供任何文件")
    for f in files:
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            raise SystemExit(f"[ERROR] 解析失败 {f}: {exc}")
        if isinstance(data.get("per_case"), list):
            rows = data["per_case"]  # tool-perf-collect
        elif isinstance(data.get("cases"), list):
            rows = data["cases"]  # canonical (ops-profiling 适配结果)
        else:
            rows = []
        if not rows:
            print(f"[WARN] {f} 中没有 per_case/cases 数据，跳过", file=sys.stderr)
            continue
        for row in rows:
            if row.get("valid") is False:
                continue
            key = _case_key(row)
            slot = agg.setdefault(
                key, {"asc": [], "ref": [], "spread": [], "files": []}
            )
            if row.get("asc_us") is not None:
                slot["asc"].append(float(row["asc_us"]))
            if row.get("ref_us") is not None:
                slot["ref"].append(float(row["ref_us"]))
            if row.get("spread_over_median") is not None:
                slot["spread"].append(float(row["spread_over_median"]))
            slot["files"].append(str(f))
            source = data.get("source")
            if source:
                slot.setdefault("sources", set()).add(source)
    return agg, [str(f) for f in files]


def _median(values):
    return statistics.median(values) if values else None


def _cv_pct(values):
    if len(values) < 2:
        return 0.0
    mean = statistics.mean(values)
    if mean == 0:
        return 0.0
    return statistics.stdev(values) / mean * 100.0


def _geo_mean_ratio(ratios):
    ratios = [r for r in ratios if r is not None and r > 0]
    if not ratios:
        return None
    return math.exp(sum(math.log(r) for r in ratios) / len(ratios))


def _flatten(nested):
    out = []
    for item in nested:
        out.extend(item if isinstance(item, list) else [item])
    return out


def _sources(side):
    out = set()
    for slot in side.values():
        out.update(slot.get("sources") or ())
    return sorted(out)


def build_report(args):
    base, base_files = load_side(_flatten(args.baseline), "baseline")
    cur, cur_files = load_side(_flatten(args.current), "current")
    keys = sorted(set(base) | set(cur), key=lambda k: (str(k[0]), k[1], k[2]))

    threshold = abs(float(args.threshold))
    cases = []
    direct_ratios = []
    norm_ratios = []
    unstable = 0

    for key in keys:
        case, shape, dtype = key
        b = base.get(key, {"asc": [], "ref": []})
        c = cur.get(key, {"asc": [], "ref": []})
        base_asc = _median(b["asc"])
        cur_asc = _median(c["asc"])
        base_ref = _median(b["ref"])
        cur_ref = _median(c["ref"])

        status = "missing"
        delta_pct = None
        norm_pct = None
        base_cv = _cv_pct(b["asc"])
        cur_cv = _cv_pct(c["asc"])
        if len(b["asc"]) < 2 and b.get("spread"):
            base_cv = statistics.median(b["spread"]) * 100.0
        if len(c["asc"]) < 2 and c.get("spread"):
            cur_cv = statistics.median(c["spread"]) * 100.0
        if base_asc is not None and cur_asc is not None and base_asc > 0:
            direct_ratio = cur_asc / base_asc
            delta_pct = (direct_ratio - 1.0) * 100.0
            direct_ratios.append(direct_ratio)
            if base_ref and cur_ref and base_ref > 0 and cur_ref > 0:
                norm_ratio = (cur_asc / cur_ref) / (base_asc / base_ref)
                norm_pct = (norm_ratio - 1.0) * 100.0
                norm_ratios.append(norm_ratio)
                decision = norm_pct
            else:
                decision = delta_pct
            if decision >= threshold:
                status = "regression"
            elif decision <= -threshold:
                status = "improvement"
            else:
                status = "neutral"
        if base_cv > 10.0 or cur_cv > 10.0:
            unstable += 1

        cases.append(
            {
                "case": case,
                "shape": shape,
                "dtype": dtype,
                "base_asc_us": base_asc,
                "cur_asc_us": cur_asc,
                "base_ref_us": base_ref,
                "cur_ref_us": cur_ref,
                "delta_pct": delta_pct,
                "norm_delta_pct": norm_pct,
                "base_cv_pct": base_cv,
                "cur_cv_pct": cur_cv,
                "status": status,
            }
        )

    valid = [c for c in cases if c["status"] != "missing"]
    regressions = [c for c in valid if c["status"] == "regression"]
    improvements = [c for c in valid if c["status"] == "improvement"]
    neutral = [c for c in valid if c["status"] == "neutral"]

    geo_direct = _geo_mean_ratio(direct_ratios)
    geo_norm = _geo_mean_ratio(norm_ratios)
    geo_direct_pct = (geo_direct - 1.0) * 100.0 if geo_direct else None
    geo_norm_pct = (geo_norm - 1.0) * 100.0 if geo_norm else None

    if regressions:
        verdict = "检测到性能回归"
    elif improvements:
        verdict = "性能提升"
    elif valid:
        verdict = "无显著性能变化"
    else:
        verdict = "数据不足，无法判定"

    noisy = bool(valid) and unstable / len(valid) > 0.30
    if noisy:
        verdict = f"测量噪声较大，结论仅供参考；{verdict}"

    def _sort_key(c):
        v = c["norm_delta_pct"]
        return (
            v
            if v is not None
            else (c["delta_pct"] if c["delta_pct"] is not None else -1e9)
        )

    summary = {
        "verdict": verdict,
        "threshold_pct": threshold,
        "n_cases_total": len(cases),
        "n_cases_valid": len(valid),
        "n_regressions": len(regressions),
        "n_improvements": len(improvements),
        "n_neutral": len(neutral),
        "n_missing": len(cases) - len(valid),
        "n_unstable": unstable,
        "geomean_direct_delta_pct": geo_direct_pct,
        "geomean_norm_delta_pct": geo_norm_pct,
        "normalized": bool(norm_ratios),
    }

    report = {
        "generated_at": _dt.datetime.now().isoformat(timespec="seconds"),
        "sources": sorted(set(_sources(base)) | set(_sources(cur))),
        "baseline_label": args.baseline_label,
        "current_label": args.current_label,
        "baseline_files": base_files,
        "current_files": cur_files,
        "summary": summary,
        "cases": cases,
        "top_regressions": sorted(regressions, key=_sort_key, reverse=True)[: args.top],
        "top_improvements": sorted(improvements, key=_sort_key)[: args.top],
    }
    return report


def _fmt(v, digits=2, suffix="", signed=False):
    if v is None:
        return "N/A"
    spec = "+" if signed else ""
    return f"{v:{spec}.{digits}f}{suffix}"


def _status_cn(status):
    return {
        "regression": "回归",
        "improvement": "提升",
        "neutral": "无显著变化",
        "missing": "数据缺失",
    }.get(status, status)


def render_markdown(report):
    s = report["summary"]
    out = []
    out.append("# 算子改动前后性能对比报告")
    out.append("")
    out.append(f"- 生成时间：{report['generated_at']}")
    out.append(f"- 基线版本：`{report['baseline_label']}`")
    out.append(f"- 修改后版本：`{report['current_label']}`")
    out.append(f"- 回归阈值：±{s['threshold_pct']:.1f}%")
    out.append(f"- 数据来源：{', '.join(report['sources']) or 'unknown'}")
    out.append(f"- 基线输入：{len(report['baseline_files'])} 个结果文件")
    out.append(f"- 修改后输入：{len(report['current_files'])} 个结果文件")
    out.append("")
    out.append("## 结论")
    out.append("")
    out.append(f"**{s['verdict']}**")
    out.append("")
    if not s.get("normalized", True) and s["n_cases_valid"]:
        out.append("- 本次对比缺少同轮 ref，使用直接变化判定（未归一化）。")
    if s["geomean_norm_delta_pct"] is not None:
        out.append(
            f"- 归一化几何平均变化：{s['geomean_norm_delta_pct']:+.2f}%"
            "（负值为变快，正值为变慢）"
        )
    if s["geomean_direct_delta_pct"] is not None:
        out.append(f"- 直接几何平均变化：{s['geomean_direct_delta_pct']:+.2f}%")
    out.append(
        f"- 用例：有效 {s['n_cases_valid']} / 共 {s['n_cases_total']}；"
        f"回归 {s['n_regressions']}，提升 {s['n_improvements']}，"
        f"无显著变化 {s['n_neutral']}，缺失 {s['n_missing']}"
    )
    out.append(f"- 测量不稳定用例（任一侧 CV>10%）：{s['n_unstable']}")
    out.append("")
    has_norm = bool(s.get("normalized"))
    out.append("## 用例明细")
    out.append("")
    if has_norm:
        out.append(
            "| Case | Shape | DType | 基线(us) | 修改后(us) | 变化% | 归一化变化% | 判定 |"
        )
        out.append("|---|---|---|---:|---:|---:|---:|---|")
    else:
        out.append("| Case | Shape | DType | 基线(us) | 修改后(us) | 变化% | 判定 |")
        out.append("|---|---|---|---:|---:|---:|---|")

    def _row_key(x):
        if x["norm_delta_pct"] is not None:
            return x["norm_delta_pct"]
        if x["delta_pct"] is not None:
            return x["delta_pct"]
        return -1e9

    for c in sorted(report["cases"], key=_row_key, reverse=True):
        if has_norm:
            out.append(
                f"| {c['case']} | {c['shape']} | {c['dtype']} | "
                f"{_fmt(c['base_asc_us'])} | {_fmt(c['cur_asc_us'])} | "
                f"{_fmt(c['delta_pct'], suffix='%', signed=True)} | "
                f"{_fmt(c['norm_delta_pct'], suffix='%', signed=True)} | "
                f"{_status_cn(c['status'])} |"
            )
        else:
            out.append(
                f"| {c['case']} | {c['shape']} | {c['dtype']} | "
                f"{_fmt(c['base_asc_us'])} | {_fmt(c['cur_asc_us'])} | "
                f"{_fmt(c['delta_pct'], suffix='%', signed=True)} | "
                f"{_status_cn(c['status'])} |"
            )
    out.append("")
    metric_label = "归一化变化%" if has_norm else "变化%"
    if report["top_regressions"]:
        out.append("## 回归用例 Top")
        out.append("")
        out.append(f"| Case | Shape | DType | 基线(us) | 修改后(us) | {metric_label} |")
        out.append("|---|---|---|---:|---:|---:|")
        for c in report["top_regressions"]:
            value = c["norm_delta_pct"] if has_norm else c["delta_pct"]
            out.append(
                f"| {c['case']} | {c['shape']} | {c['dtype']} | "
                f"{_fmt(c['base_asc_us'])} | {_fmt(c['cur_asc_us'])} | "
                f"{_fmt(value, suffix='%', signed=True)} |"
            )
        out.append("")
    if report["top_improvements"]:
        out.append("## 提升用例 Top")
        out.append("")
        out.append(f"| Case | Shape | DType | 基线(us) | 修改后(us) | {metric_label} |")
        out.append("|---|---|---|---:|---:|---:|")
        for c in report["top_improvements"]:
            value = c["norm_delta_pct"] if has_norm else c["delta_pct"]
            out.append(
                f"| {c['case']} | {c['shape']} | {c['dtype']} | "
                f"{_fmt(c['base_asc_us'])} | {_fmt(c['cur_asc_us'])} | "
                f"{_fmt(value, suffix='%', signed=True)} |"
            )
        out.append("")
    out.append("## 说明")
    out.append("")
    out.append(
        "- 变化% = 修改后 asc 耗时 / 基线 asc 耗时 - 1（直接对比，受机器漂移影响）。"
    )
    out.append(
        "- 归一化变化% = (修改后 asc/ref) / (基线 asc/ref) - 1，为主判定依据，可抵消大部分环境漂移。"
    )
    out.append("- 每侧跨轮取中位数；CV>10% 视为测量不稳定，结论仅供参考。")
    out.append("- 判定阈值：超过 +阈值 为回归，低于 -阈值 为提升，区间内为无显著变化。")
    out.append("")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description="算子改动前后性能对比")
    ap.add_argument(
        "--baseline",
        action="append",
        nargs="+",
        required=True,
        help="基线侧 performance.json（可重复/可接多个/可传目录）",
    )
    ap.add_argument(
        "--current",
        action="append",
        nargs="+",
        required=True,
        help="修改后侧 performance.json（可重复/可接多个/可传目录）",
    )
    ap.add_argument(
        "--threshold", type=float, default=5.0, help="回归/提升阈值百分比，默认 5"
    )
    ap.add_argument(
        "--top", type=int, default=10, help="Top 回归/提升展示条数，默认 10"
    )
    ap.add_argument("--output-dir", default="./perf_diff_out", help="输出目录")
    ap.add_argument("--baseline-label", default="HEAD", help="报告中基线版本标识")
    ap.add_argument(
        "--current-label", default="working-tree", help="报告中修改后版本标识"
    )
    args = ap.parse_args()

    report = build_report(args)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    json_path = out_dir / "perf_diff.json"
    json_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    md_path = out_dir / "perf_diff_report.md"
    md_path.write_text(render_markdown(report), encoding="utf-8")

    s = report["summary"]
    print(f"[INFO] 结论: {s['verdict']}")
    print(
        f"[INFO] 有效用例 {s['n_cases_valid']}/{s['n_cases_total']}，"
        f"回归 {s['n_regressions']}，提升 {s['n_improvements']}，"
        f"无显著变化 {s['n_neutral']}，缺失 {s['n_missing']}"
    )
    if s["geomean_norm_delta_pct"] is not None:
        print(f"[INFO] 归一化几何平均变化: {s['geomean_norm_delta_pct']:+.2f}%")
    print(f"[INFO] 报告: {md_path}")
    print(f"[INFO] 数据: {json_path}")


if __name__ == "__main__":
    main()
