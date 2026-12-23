# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""按会话比较同轮原版与布局候选的设备耗时。仅依赖 Python 标准库。"""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median


FIELDS = ("case", "layout", "session", "pair", "baseline_us", "candidate_us")


def read_pairs(path):
    groups = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        headers = reader.fieldnames or []
        if len(set(headers)) != len(headers) or not set(FIELDS) <= set(headers):
            raise ValueError(f"CSV 表头须含唯一的这些列：{', '.join(FIELDS)}")
        for row in reader:
            if None in row or not all((row[k] or "").strip() for k in FIELDS):
                raise ValueError(f"第 {reader.line_num} 行的字段数或内容有误")
            case, layout, session, pair = (row[k].strip() for k in FIELDS[:4])
            samples = (
                groups.setdefault(layout, {})
                .setdefault(case, {})
                .setdefault(session, {})
            )
            if pair in samples:
                raise ValueError(
                    f"第 {reader.line_num} 行重复配对：{(case, layout, session, pair)}"
                )
            base, candidate = (float(row[k]) for k in FIELDS[4:])
            if not all(math.isfinite(t) and t > 0 for t in (base, candidate)):
                raise ValueError(f"第 {reader.line_num} 行的耗时须为有限正数")
            gain = (base - candidate) / base * 100
            if not math.isfinite(gain):
                raise ValueError(f"第 {reader.line_num} 行的配对收益超出数值范围")
            samples[pair] = (base, candidate, gain)
    if not groups:
        raise ValueError("没有配对记录")
    return groups


def median_ci95(gains):
    """反演双侧符号检验，取覆盖率至少为 95% 的最窄对称秩区间。"""
    ordered = sorted(gains)
    n = len(ordered)
    # 单侧尾概率 sum(C(n,j), j<=k) / 2**n 至多为 1/40。
    mass, tail, outcomes = 1, 0, 2**n
    limits = None
    for k in range((n + 1) // 2):
        tail += mass
        if 40 * tail > outcomes:
            break
        limits = [ordered[k], ordered[-1 - k]]
        mass = mass * (n - k) // (k + 1)
    return limits


def summarize(sessions):
    result = {}
    for name, pairs in sorted(sessions.items()):
        baseline, candidate, gains = zip(*pairs.values())
        result[name] = dict(
            pairs=len(pairs),
            baseline_us=median(baseline),
            candidate_us=median(candidate),
            gain_pct=median(gains),
            gain_ci95_pct=median_ci95(gains),
        )
    return result


def judge_session(interval, control, *, target, threshold):
    if interval is None:
        return "inconclusive", "配对轮次不足以估计 95% 中位数区间"
    low, high = interval
    if control is not None:
        noise = control.get("gain_ci95_pct")
        if noise is None or not noise[0] <= 0 <= noise[1]:
            return "inconclusive", "同码对照精度不足或存在系统偏差"
        if target and low <= noise[1] and high >= noise[0]:
            return "inconclusive", "主目标收益与同码对照区间重叠"
    regression_limit = 0 if target else threshold
    if high < regression_limit:
        return "regression", "耗时回退超过容许范围"
    if low > threshold if target else low >= threshold:
        return "pass", "达到计时条件"
    return "inconclusive", "收益区间跨过门槛或尚未达到目标"


def judge(sessions, neutral, *, target, threshold):
    if not sessions:
        return "inconclusive", "缺少此用例的配对记录"
    if len(sessions) < 2:
        return "inconclusive", "需要独立会话复测"
    outcomes = []
    for name, data in sessions.items():
        status, reason = judge_session(
            data["gain_ci95_pct"],
            neutral.get(name, {}) if neutral is not None else None,
            target=target,
            threshold=threshold,
        )
        outcomes.append((status, f"{name}：{reason}"))
    for priority in ("regression", "inconclusive"):
        for status, reason in outcomes:
            if status == priority:
                return status, reason
    return "pass", "各独立会话均达到计时条件"


def compare(groups, target, guards, control, min_gain, max_regression):
    if control is not None and (control not in groups or len(groups) == 1):
        raise ValueError("--control 需要对应的同码对照和至少一个独立候选")
    required = [target, *guards]
    if len(set(required)) != len(required):
        raise ValueError("主目标与回归用例必须各自唯一")
    summaries = {
        layout: {case: summarize(sessions) for case, sessions in cases.items()}
        for layout, cases in groups.items()
    }
    decisions = {}
    controls = summaries.get(control, {})
    for layout, cases in sorted(summaries.items()):
        if layout == control:
            continue
        checks = {}
        for case in required:
            primary = case == target
            status, reason = judge(
                cases.get(case, {}),
                controls.get(case, {}) if control else None,
                target=primary,
                threshold=min_gain if primary else -max_regression,
            )
            checks[case] = dict(status=status, reason=reason)
        statuses = {v["status"] for v in checks.values()}
        decision = "pass" if statuses == {"pass"} else "inconclusive"
        if "regression" in statuses:
            decision = "regression"
        decisions[layout] = dict(timing=decision, cases=checks)
    return dict(
        target_case=target,
        guard_cases=guards,
        control=control,
        min_gain_pct=min_gain,
        max_regression_pct=max_regression,
        sessions=summaries,
        decisions=decisions,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="同轮配对的设备耗时 CSV")
    parser.add_argument("--target-case", required=True, help="主目标用例")
    parser.add_argument(
        "--guard-case", action="append", default=[], help="回归用例，可多次指定"
    )
    parser.add_argument("--control", help="可选的同码对照布局名")
    parser.add_argument(
        "--min-gain-pct", type=float, default=0, help="主目标最低收益百分比"
    )
    parser.add_argument(
        "--max-regression-pct", type=float, default=0, help="回归用例容许的变慢百分比"
    )
    args = parser.parse_args()
    try:
        if not all(
            math.isfinite(v) and v >= 0
            for v in (args.min_gain_pct, args.max_regression_pct)
        ):
            raise ValueError("计时阈值须为有限非负数")
        report = compare(
            read_pairs(args.csv),
            args.target_case,
            args.guard_case,
            args.control,
            args.min_gain_pct,
            args.max_regression_pct,
        )
        print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    except (OSError, ValueError, csv.Error) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
