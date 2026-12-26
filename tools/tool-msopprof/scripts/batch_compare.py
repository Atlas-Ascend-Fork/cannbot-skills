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

"""Run multiple msopprof comparison plans, serializing runs on each device."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys

from compare_performance import load_plan

COMPARATOR = Path(__file__).with_name("compare_performance.py")


def run_device(plans, args):
    results = []
    for index, path in plans:
        output = args.out / f"plan-{index:03d}"
        log = output.with_suffix(".log")
        command = [
            sys.executable,
            str(COMPARATOR),
            "--plan",
            str(path),
            "--out",
            str(output),
            "--profiler",
            args.profiler,
            "--timeout",
            str(args.timeout),
        ]
        if args.offline:
            command.append("--offline")
        with log.open("w", encoding="utf-8") as stream:
            run = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT)
        result_file = output / "performance.json"
        result = (
            json.loads(result_file.read_text(encoding="utf-8"))
            if result_file.is_file()
            else {}
        )
        results.append(
            {
                "index": index,
                "plan": str(path),
                "return_code": run.returncode,
                "summary": result.get("summary"),
                "log": log.name,
                "report": f"{output.name}/perf_report.md"
                if result_file.is_file()
                else None,
            }
        )
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--plans", type=Path, required=True, help="包含对比计划路径的 JSON 数组"
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=1, help="最多并行处理的设备数")
    parser.add_argument(
        "--profiler", choices=("auto", "msopprof", "msprof-op"), default="auto"
    )
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    if args.jobs <= 0 or args.timeout <= 0:
        parser.error("--jobs 和 --timeout 必须为正数")

    try:
        entries = json.loads(args.plans.read_text(encoding="utf-8"))
        if (
            not isinstance(entries, list)
            or not entries
            or any(not isinstance(entry, str) or not entry.strip() for entry in entries)
        ):
            raise ValueError("批量配置必须是非空的计划路径数组")
        groups = {}
        paths = set()
        for index, entry in enumerate(entries, 1):
            path = (args.plans.parent / entry).resolve()
            if path in paths:
                raise ValueError(f"批量计划重复: {path}")
            paths.add(path)
            plan = load_plan(path, args.offline)
            groups.setdefault(plan["device_id"], []).append((index, path))

        args.out = args.out.resolve()
        args.out.mkdir(mode=0o700)
        with ThreadPoolExecutor(max_workers=min(args.jobs, len(groups))) as pool:
            results = [
                row
                for group in pool.map(
                    lambda plans: run_device(plans, args), groups.values()
                )
                for row in group
            ]
        results.sort(key=lambda row: row["index"])
        successful = sum(row["return_code"] == 0 for row in results)
        summary = {"plans": len(results), "completed": successful, "results": results}
        (args.out / "batch_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        lines = [
            "# msopprof 批量对比",
            "",
            f"完成 {successful}/{len(results)} 份计划。",
            "",
            "| 计划 | 状态 | 有效用例 | 结果 |",
            "|---|---|---:|---|",
        ]
        for row in results:
            report = (
                f"[对比报告]({row['report']})"
                if row["report"]
                else f"[采集日志]({row['log']})"
            )
            valid = (row["summary"] or {}).get("comparable_cases", 0)
            status = "完成" if row["return_code"] == 0 else "未完成"
            lines.append(f"| {row['index']} | {status} | {valid} | {report} |")
        (args.out / "batch_report.md").write_text(
            "\n".join(lines) + "\n", encoding="utf-8"
        )
        print(args.out / "batch_report.md")
        return 0 if successful == len(results) else 2
    except (OSError, ValueError) as error:
        parser.exit(2, f"批量对比失败: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
