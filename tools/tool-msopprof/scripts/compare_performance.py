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

"""Compare whole operator invocations using msopprof BasicInfo samples."""

import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
import re
import shutil
from statistics import geometric_mean, median

SIDES = ("baseline", "candidate")
MAX_LAUNCH_COUNT = 5000
SAMPLE_ERRORS = (OSError, ValueError, OverflowError, csv.Error)


def resolve_path(base, value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("路径必须是非空字符串")
    return (base / value).resolve()


def load_plan(path, offline):
    plan = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(plan, dict):
        raise ValueError("计划必须是 JSON 对象")
    infer_repeat_from_samples = offline and "repeat" not in plan
    for key, default, low, high in (
        ("device_id", None, 0, None),
        ("repeat", 10, 1, None),
        ("warm_up", 5, 0, 500),
    ):
        if offline and key == "warm_up" and key not in plan:
            continue
        value = plan.get(key, default)
        if type(value) is not int or value < low or (high is not None and value > high):
            raise ValueError(f"{key} 必须是有效的整数")
        plan[key] = value
    cases = plan.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError("cases 必须包含至少一个用例")
    ids = set()
    sample_roots = set()
    offline_input = None
    for case in cases:
        if not isinstance(case, dict):
            raise ValueError("用例必须是 JSON 对象")
        case_id = case.get("id")
        if not isinstance(case_id, str) or not case_id.strip() or case_id in ids:
            raise ValueError(f"用例 ID 缺失或重复: {case_id}")
        ids.add(case_id)
        for name in SIDES:
            side = case.get(name)
            if not isinstance(side, dict):
                raise ValueError(f"{case_id} 缺少 {name}")
            kernels = side.get("kernels")
            if (
                not isinstance(kernels, list)
                or not 1 <= len(kernels) < MAX_LAUNCH_COUNT
                or any(
                    not isinstance(kernel, str) or not kernel.strip()
                    for kernel in kernels
                )
            ):
                raise ValueError(f"{case_id}/{name} 需要 1 至 4999 个目标 Kernel 名称")
            if offline:
                input_key = "capture" if "capture" in side else "samples"
                if (
                    offline_input not in (None, input_key)
                    or {"capture", "samples"} <= side.keys()
                ):
                    raise ValueError("离线计划须统一使用 capture 或 samples")
                offline_input = input_key
                if input_key == "capture":
                    paths = [resolve_path(path.parent, side["capture"])]
                    side["capture"] = str(paths[0])
                else:
                    samples = side.get("samples")
                    if not isinstance(samples, list) or not samples:
                        raise ValueError(f"{case_id}/{name} 至少需要一个采集目录")
                    if infer_repeat_from_samples:
                        plan["repeat"] = len(samples)
                        infer_repeat_from_samples = False
                    if len(samples) != plan["repeat"]:
                        raise ValueError(
                            f"{case_id}/{name} 的采集目录数必须等于 repeat"
                        )
                    paths = [resolve_path(path.parent, item) for item in samples]
                    side["samples"] = [str(item) for item in paths]
                for item in paths:
                    if any(
                        item == other or item in other.parents or other in item.parents
                        for other in sample_roots
                    ):
                        raise ValueError(f"样本目录重复或相互包含: {item}")
                    sample_roots.add(item)
            else:
                if any(
                    re.fullmatch(r"[A-Za-z0-9_]+", kernel) is None for kernel in kernels
                ):
                    raise ValueError(
                        f"{case_id}/{name} 的在线 --kernel-name 筛选需要完整的 Op Name，"
                        "请从 OpBasicInfo CSV 核对名称（仅支持字母、数字和下划线）"
                    )
                if plan["repeat"] * len(kernels) >= MAX_LAUNCH_COUNT:
                    raise ValueError(
                        f"{case_id}/{name} 的目标 launch 总数须小于 {MAX_LAUNCH_COUNT}，为额外 launch 检查留出一条"
                    )
                argv = side.get("argv")
                if (
                    not isinstance(argv, list)
                    or not argv
                    or any(not isinstance(arg, str) for arg in argv)
                    or not argv[0]
                ):
                    raise ValueError(f"{case_id}/{name} 缺少有效 argv")
                cwd = resolve_path(path.parent, side.get("cwd", "."))
                if not cwd.is_dir():
                    raise ValueError(f"运行目录不存在: {cwd}")
                side["cwd"] = str(cwd)
    return plan


def read_sample_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        if not reader.fieldnames or len(set(reader.fieldnames)) != len(
            reader.fieldnames
        ):
            raise ValueError(f"CSV 表头缺失或重复: {path}")
        rows = []
        for row in reader:
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"CSV 第 {reader.line_num} 行的列数与表头不同: {path}")
            rows.append((reader.line_num, row))
    return reader.fieldnames, rows


def is_basic_info(path):
    return path.suffix == ".csv" and (
        path.stem == "OpBasicInfo" or path.stem.startswith("OpBasicInfo_")
    )


def read_launches(root, kernels, device_id, repeat=1):
    if root.is_file():
        if not is_basic_info(root) and root.name != "summary.csv":
            raise ValueError(f"需要 msopprof 原始 CSV: {root}")
        files = [root]
    elif root.is_dir():
        profiles = sorted(path for path in root.glob("OPPROF_*") if path.is_dir())
        if len(profiles) > 1:
            raise ValueError(f"样本包含多个 OPPROF 目录: {root}")
        profile = profiles[0] if profiles else root
        files = sorted(
            file for file in profile.rglob("OpBasicInfo*.csv") if is_basic_info(file)
        )
        summaries = sorted(profile.rglob("summary.csv"))
        if not files and len(summaries) == 1:
            files = summaries
    else:
        raise ValueError(f"样本不存在: {root}")
    if not files:
        raise ValueError(f"样本缺少 OpBasicInfo.csv 或唯一 summary.csv: {root}")

    launches = []
    for file in files:
        header, rows = read_sample_csv(file)
        columns = {column.strip().casefold(): column for column in header}
        required = ("op name", "task duration(us)", "device id", "pid")
        if not all(key in columns for key in required):
            raise ValueError(f"采集文件缺少名称、耗时、设备或进程列: {file}")
        for line, row in rows:
            try:
                duration = float(row[columns["task duration(us)"]])
                device = int(row[columns["device id"]])
                pid = int(row[columns["pid"]])
            except ValueError as error:
                raise ValueError(f"无效采集值: {file}:{line}") from error
            if (
                device != device_id
                or pid <= 0
                or not math.isfinite(duration)
                or duration <= 0
            ):
                raise ValueError(f"设备、进程或耗时与采集要求不符: {file}:{line}")
            launches.append(
                {
                    "kernel": row[columns["op name"]],
                    "duration_us": duration,
                    "device_id": device,
                    "pid": pid,
                    "csv": str(file.resolve()),
                    "line": line,
                    "current_freq": row.get(columns.get("current freq")),
                    "rated_freq": row.get(columns.get("rated freq")),
                }
            )
    if len({row["pid"] for row in launches}) > 1:
        raise ValueError(f"一个采集结果包含多个进程: {root}")
    actual = Counter(row["kernel"] for row in launches)
    expected = {kernel: count * repeat for kernel, count in Counter(kernels).items()}
    if actual != expected:
        raise ValueError(
            f"目标 Kernel 或次数不符: {root}，预期 {expected}，实际 {dict(actual)}"
        )
    return launches


def sample_record(root, launches, index):
    return {
        "sample": index + 1,
        "root": str(root.resolve()),
        "total_us": math.fsum(row["duration_us"] for row in launches),
        "launches": launches,
    }


def read_in_process_samples(root, kernels, device_id, repeat):
    launches = read_launches(root, kernels, device_id, repeat)
    if repeat == 1:
        return [sample_record(root, launches, 0)]

    by_kernel = {kernel: {} for kernel in kernels}
    for launch in launches:
        csv_path = Path(launch["csv"])
        index = csv_path.parent.name
        # msopprof numbers occurrences separately for each kernel.
        if not is_basic_info(csv_path) or not index.isdecimal():
            raise ValueError(f"进程内多样本需要逐 launch 的编号目录: {csv_path}")
        occurrence = int(index)
        records = by_kernel[launch["kernel"]]
        if occurrence in records:
            raise ValueError(f"重复的 Kernel launch 编号: {csv_path}")
        launch["occurrence"] = occurrence
        records[occurrence] = launch
    for kernel, records in by_kernel.items():
        if set(records) != set(range(len(records))):
            raise ValueError(f"{kernel} 的 launch 编号不连续: {root}")

    next_occurrence = Counter()
    samples = []
    for index in range(repeat):
        rows = []
        for kernel in kernels:
            rows.append(by_kernel[kernel][next_occurrence[kernel]])
            next_occurrence[kernel] += 1
        samples.append(sample_record(root, rows, index))
    return samples


def profiler_prefix(choice):
    if choice != "msprof-op" and (path := shutil.which("msopprof")):
        return [path]
    if choice != "msopprof" and (path := shutil.which("msprof")):
        return [path, "op"]
    raise ValueError(f"当前环境找不到指定的 msopprof 采集入口: {choice}")


def collect_capture(prefix, side, folder, repeat, warm_up, timeout, record):
    from runtime_guard import ManagedProcessSpec, run_managed_process

    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    output = folder / "profile"
    argv = [str(repeat) if arg == "{samples}" else arg for arg in side["argv"]]
    kernel_filter = "|".join(dict.fromkeys(side["kernels"]))
    command = [
        *prefix,
        "--aic-metrics=BasicInfo",
        "--replay-mode=kernel",
        f"--kernel-name={kernel_filter}",
        f"--warm-up={warm_up}",
        f"--launch-count={repeat * len(side['kernels']) + 1}",
        f"--output={output}",
        *argv,
    ]
    stdout = folder / "stdout.log"
    stderr = folder / "stderr.log"
    record.update(
        command=command, cwd=side["cwd"], stdout=str(stdout), stderr=str(stderr)
    )
    result = run_managed_process(
        ManagedProcessSpec(
            command,
            timeout=timeout,
            cwd=Path(side["cwd"]),
            stdout_log=stdout,
            stderr_log=stderr,
        )
    )
    record["return_code"] = result["return_code"]
    if result["return_code"] != 0 or result["timed_out"]:
        raise ValueError(f"采集进程失败或超时，详见 {stderr}")
    return output


def compare(plan, out, prefix, timeout):
    results = []
    in_process = bool(prefix) or "capture" in plan["cases"][0]["baseline"]
    repeat = plan["repeat"]
    device_id = plan["device_id"]
    log = out / "performance.log"
    with log.open("w", encoding="utf-8") as stream:
        for index, case in enumerate(plan["cases"], 1):
            row = {
                "case_id": case["id"],
                "shape": case.get("shape"),
                "dtype": case.get("dtype"),
            }
            row.update({side: {"samples": []} for side in SIDES})
            failed = False
            # Alternate which version starts across cases when using one process per version.
            order = SIDES if index % 2 else SIDES[::-1]
            for name in order:
                side = case[name]
                comparison = row[name]
                if in_process:
                    capture = {}
                    comparison["capture"] = capture
                    try:
                        if prefix:
                            root = collect_capture(
                                prefix,
                                side,
                                out / f"case-{index}" / name,
                                repeat,
                                plan["warm_up"],
                                timeout,
                                capture,
                            )
                        else:
                            root = Path(side["capture"])
                        capture["root"] = str(root.resolve())
                        comparison["samples"] = read_in_process_samples(
                            root, side["kernels"], device_id, repeat
                        )
                    except SAMPLE_ERRORS as error:
                        capture["error"] = str(error)
                        failed = True
                        stream.write(f"{case['id']} {name}: {error}\n")
                else:
                    for slot, sample_dir in enumerate(side["samples"]):
                        root = Path(sample_dir)
                        try:
                            launches = read_launches(root, side["kernels"], device_id)
                            comparison["samples"].append(
                                sample_record(root, launches, slot)
                            )
                        except SAMPLE_ERRORS as error:
                            comparison["samples"].append(
                                {"sample": slot + 1, "error": str(error)}
                            )
                            failed = True
                            break
                for sample in comparison["samples"]:
                    value = (
                        sample["error"]
                        if "error" in sample
                        else f"{sample['total_us']:.6g} us"
                    )
                    stream.write(f"{case['id']} {name} {sample['sample']}: {value}\n")
                stream.flush()
            if not failed:
                for name in SIDES:
                    samples = row[name]["samples"]
                    row[name]["median_us"] = median(
                        item["total_us"] for item in samples
                    )
                baseline, candidate = (row[name]["median_us"] for name in SIDES)
                row["speedup"] = baseline / candidate
                row["reduction_percent"] = (1 - candidate / baseline) * 100
            row["status"] = "failed" if failed else "ok"
            results.append(row)
    valid = [row for row in results if row["status"] == "ok"]
    return {
        "status": "ok" if len(valid) == len(results) else "incomplete",
        "source": "collected" if prefix else "offline",
        "profiler": prefix,
        "measurement": {
            "metric": "Task Duration(us)",
            "aggregation": "sum per invocation, median across samples",
            "device_id": device_id,
            "warm_up": plan.get("warm_up"),
            "repeat": repeat,
            "sample_mode": "in_process" if in_process else "separate_captures",
        },
        "comparison_assertions": plan.get("environment"),
        "per_case": results,
        "summary": {
            "cases": len(results),
            "comparable_cases": len(valid),
            "geomean_speedup": geometric_mean(row["speedup"] for row in valid)
            if valid
            else None,
        },
    }


def write_report(out, result):
    (out / "performance.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    lines = [
        "# msopprof 性能对比",
        "",
        "逐样本汇总目标 Kernel 的 Task 耗时，逐用例取样本中位数。",
        "",
        "| 用例 | 基线（µs） | 候选（µs） | 加速比 | 耗时降幅 |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in result["per_case"]:
        case_id = (
            row["case_id"].replace("|", "\\|").replace("\n", " ").replace("\r", " ")
        )
        if row["status"] == "ok":
            baseline, candidate = (row[name]["median_us"] for name in SIDES)
            lines.append(
                f"| {case_id} | {baseline:.6g} | {candidate:.6g} | "
                f"{row['speedup']:.4f}× | {row['reduction_percent']:.2f}% |"
            )
        else:
            lines.append(f"| {case_id} | — | — | — | 采集失败，见日志 |")
    summary = result["summary"]
    lines.extend(["", f"可比较用例 {summary['comparable_cases']}/{summary['cases']}。"])
    if summary["geomean_speedup"] is not None:
        lines.append(f"有效用例加速比的几何平均为 {summary['geomean_speedup']:.4f}×。")
    lines.extend(
        [
            "",
            "逐次采样、命令和 CSV 行号见 [performance.json](performance.json)。"
            "采集进度和失败说明见 [performance.log](performance.log)。",
        ]
    )
    (out / "perf_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--offline", action="store_true", help="读取计划指定的已有采集样本"
    )
    parser.add_argument(
        "--profiler", choices=("auto", "msopprof", "msprof-op"), default="auto"
    )
    parser.add_argument(
        "--timeout", type=int, default=120, help="单个用例每版一次采集的超时秒数"
    )
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error("--timeout 必须为正数")
    try:
        plan = load_plan(args.plan.resolve(), args.offline)
        prefix = None if args.offline else profiler_prefix(args.profiler)
        out = args.out.resolve()
        out.mkdir(mode=0o700)
        (out / "plan.json").write_text(
            json.dumps(plan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        result = compare(plan, out, prefix, args.timeout)
        write_report(out, result)
    except (OSError, ValueError, OverflowError, csv.Error) as error:
        parser.exit(2, f"对比失败: {error}\n")
    print(out / "perf_report.md")
    return 0 if result["status"] == "ok" else 2


if __name__ == "__main__":
    raise SystemExit(main())
