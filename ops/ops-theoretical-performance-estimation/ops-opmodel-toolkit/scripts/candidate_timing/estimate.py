#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""在指定实现、切分或事件图的条件下估算候选耗时。"""

import argparse
from collections import Counter
import configparser
from fractions import Fraction
from functools import cache
import json
import math
from pathlib import Path
import runpy
import sys

import yaml

from accel_model.app.api import OpModelError
from accel_model.optimize.graph.global_search.research import safe_path

FORMULA = runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "lower_bound/formula_workload.py")
)


@cache
def skill_script(name):
    # 兼容命令行和按文件路径加载的 Python 调用方，无需改写 sys.path。
    return runpy.run_path(str(Path(__file__).with_name(name + ".py")))


def estimate(case, *, assume_cube=False, bound_only=False):
    required = {"hardware", "inputs", "outputs"}
    if not bound_only:
        required.add("formula")
    allowed = required | {"formula", "partitions", "finite", "required_reads"}
    if bound_only:
        allowed.update(("platform_ini", "trapezoid"))
    if not isinstance(case, dict) or not required <= case.keys() <= allowed:
        raise ValueError(
            f"case 需要 {sorted(required)}，可选 {sorted(allowed - required)}"
        )
    path, hardware, model, topology, inputs, outputs, formula, live, unresolved = (
        FORMULA["parse_case"](case)
    )
    used = {x.detail for x in live if x.op == "input"}
    used.update(FORMULA["declared_reads"](case, inputs))
    totals = FORMULA["boundary_bytes"](inputs, outputs, used)
    clock = Fraction(str(hardware["clock_ghz"])) if bound_only else None
    if bound_only and clock <= 0:
        raise ValueError("硬件表的 clock_ghz 须为正数")
    hbm = (
        FORMULA["hbm_rates"](topology, clock, case.get("platform_ini"))
        if bound_only
        else None
    )
    memory, missing, base, output_commit = FORMULA["price_boundaries"](
        totals, topology, hbm, bound_only, case.get("platform_ini")
    )
    macs, vector = Counter(), Counter()
    for value in live:
        if value.op == "contraction":
            dtype = max((p.spec.dtype for p in value.parents), key=model.dtype_bytes)
            macs[dtype] += value.work
        elif value.work:
            vector[value.op] += value.work
    cube_terms, cube_time = {}, Fraction(0)
    for dtype, amount in sorted(macs.items()):
        peak = Fraction(str(model.cube_mac_per_cycle(dtype))) * topology.groups
        cube_time += amount / peak
        cube_terms[dtype] = dict(macs=amount, device_macs_per_cycle=float(peak))
    conditional = math.ceil(max(base, cube_time))
    if vector:
        missing.append(
            "本轮 VEC 计算未计价，向量元素仅列工作量"
            if bound_only
            else "向量元素数已知，折算周期需要对允许实现均成立的吞吐上限"
        )
    if macs or vector:
        missing.append("中间值的片上搬运须确定必经路径及最少字节后计费")
    report = dict(
        analysis="candidate_timing",
        hardware=str(path),
        scope="fixed_dense_formula",
        lower_bound_cycles=conditional if assume_cube else math.ceil(base),
        basis="在给定稠密计算、初始驻留及独立输出提交的约束下，以模型的整周期计",
        boundary_lower_bound_cycles=math.ceil(base),
        output_commit_lower_bound_cycles=output_commit,
        required_inputs=sorted(used),
        memory=memory,
        standard_cube=dict(
            assumed=assume_cube,
            lower_bound_cycles=conditional,
            resource_cycles=math.ceil(cube_time),
            terms=cube_terms,
            groups=topology.groups,
            condition="每个已计数的稠密收缩按标准 MAC 在 Cube 上完成",
        ),
        vector_elements=dict(sorted(vector.items())),
        unresolved_outputs=unresolved,
        unpriced=missing,
    )
    if bound_only:
        report["service_floor"] = max(base, cube_time) if assume_cube else base
        result = quick_report(
            case, report, formula, outputs, hardware, model, topology, hbm, clock
        )
        if "trapezoid" in case:
            services = {"M": cube_time} if assume_cube else {}
            if hbm:
                counts = totals.get("HBM", {})
                services["HBM/read"] = counts.get("read", 0) / hbm[0]
                services["HBM/write"] = counts.get("write", 0) / hbm[1]
            skill_script("ideal_bounds")["add_trapezoid"](result, case, services, clock)
        return result

    partition = skill_script("partition_analysis")
    tail = skill_script("tail_vf")

    def finite_report(options, source):
        return skill_script("ideal_bounds")["analyze"](
            options,
            inputs,
            outputs,
            formula,
            hardware,
            model,
            topology,
            source,
            (partition["projection"], partition["parent_boxes"], tail["formula_vf"]),
            tail["VFCatalog"],
        )

    report["finite"] = finite_report(case.get("finite"), report)
    if "partitions" in case:
        candidates = case["partitions"]
        legacy = (
            [
                {k: v for k, v in item.items() if k != "finite"}
                if isinstance(item, dict)
                else item
                for item in candidates
            ]
            if isinstance(candidates, list)
            else candidates
        )
        report["partitions"] = partition["analyze_partitions"](
            legacy, formula, outputs, hardware, model, topology, report, assume_cube
        )
        for item, row in zip(candidates, report["partitions"]):
            if row["status"] == "evaluated" and "finite" in item:
                options = dict(item["finite"])
                if "events" not in options:
                    options["tile"] = item["tile"]
                    for field in ("owners", "lanes"):
                        if field in item:
                            options[field] = item[field]
                cube = item.get("standard_cube", assume_cube)
                base = (
                    report["standard_cube"]["lower_bound_cycles"]
                    if cube
                    else report["lower_bound_cycles"]
                )
                source = dict(
                    report,
                    lower_bound_cycles=base,
                    standard_cube=dict(report["standard_cube"], assumed=cube),
                )
                row["finite"] = finite_report(options, source)
    return report


def quick_report(case, roof, formula, outputs, hardware, model, topology, hbm, clock):
    """公式边界独立成立。只有同一候选的必要服务和必经依赖可以共同收紧。"""
    result = dict(
        analysis="candidate_timing",
        lower_bound_cycles=roof["lower_bound_cycles"],
        scope="formula",
        formula_lower_bound_cycles=roof["lower_bound_cycles"],
        vec_timing="excluded",
        clock_ghz=float(clock),
        **{
            k: roof[k]
            for k in (
                "hardware",
                "boundary_lower_bound_cycles",
                "output_commit_lower_bound_cycles",
                "memory",
                "required_inputs",
                "standard_cube",
                "vector_elements",
                "unresolved_outputs",
                "unpriced",
            )
        },
    )
    result["hbm"] = (
        dict(
            read_B_per_cycle=float(hbm[0]),
            write_B_per_cycle=float(hbm[1]),
            source=hbm[2],
            independent_directions=True,
        )
        if hbm
        else None
    )

    def finite(config, base):
        try:
            if not isinstance(config, dict):
                raise ValueError("finite 需要配置映射")
            if "events" not in config:
                return dict(
                    status="partial", reason="首尾需要必经事件、就绪粒度及输出提交边界"
                )
            return skill_script("ideal_bounds")["edge_roofline"](
                config,
                outputs,
                hardware,
                topology,
                roof,
                hbm,
                base,
                skill_script("partition_analysis")["group_roofline"],
            )
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            return dict(status="rejected", reason=str(exc))

    selected = []
    if "finite" in case:
        row = result["finite"] = finite(case["finite"], roof["service_floor"])
        if "lower_bound_cycles" in row:
            selected.append(("chosen_event_graph", row))
    if "partitions" in case:
        candidates = case["partitions"]
        if not isinstance(candidates, list):
            raise ValueError("partitions 应为候选列表")
        specs = [
            {k: v for k, v in c.items() if k != "finite"} if isinstance(c, dict) else c
            for c in candidates
        ]
        rows = skill_script("partition_analysis")["analyze_partitions"](
            specs,
            formula,
            outputs,
            hardware,
            model,
            topology,
            roof,
            roof["standard_cube"]["assumed"],
            bound_only=True,
            hbm=hbm,
        )
        for candidate, row in zip(candidates, rows):
            service_floor = row.pop("service_floor", None)
            if row["status"] == "evaluated" and "finite" in candidate:
                edges = row["finite"] = finite(candidate["finite"], service_floor)
                if "lower_bound_cycles" in edges:
                    row["lower_bound_cycles"] = edges["lower_bound_cycles"]
            if "lower_bound_cycles" in row:
                row["lower_bound_us"] = float(
                    row["lower_bound_cycles"] / (1000 * clock)
                )
        result["partitions"] = rows
        if len(rows) == 1 and rows[0]["status"] == "evaluated":
            selected.append(("chosen_partition", rows[0]))
    if len(selected) == 1 and len(case.get("partitions", [])) <= 1:
        result["scope"], row = selected[0]
        result["lower_bound_cycles"] = row["lower_bound_cycles"]
    if result["scope"] != "formula":
        result["saturation_conditions"] = [
            "最重实例按所选费率持续服务，各组有足够独立就绪块",
            "同向 HBM 请求合计可达目标带宽，读写可并行，缓冲与在途信用充足",
        ]
    return dict(
        lower_bound_us=float(result["lower_bound_cycles"] / (1000 * clock)), **result
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "case", nargs="?", default="-", help="YAML/JSON 文件，默认从标准输入读取"
    )
    parser.add_argument(
        "--assume-cube", action="store_true", help="明确确认标准稠密收缩均在 Cube 执行"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--bound-only",
        dest="detailed",
        action="store_false",
        help="按双向服务估计候选的条件下界（默认）",
    )
    mode.add_argument(
        "--detailed", action="store_true", help="原共享服务口径及可选 VF、有限排程"
    )
    parser.set_defaults(detailed=False)
    args = parser.parse_args(argv)
    try:
        if args.case == "-":
            case = yaml.safe_load(sys.stdin)
        else:
            with safe_path(args.case).open(encoding="utf-8") as stream:
                case = yaml.safe_load(stream)
        result = estimate(
            case, assume_cube=args.assume_cube, bound_only=not args.detailed
        )
    except (
        ValueError,
        KeyError,
        TypeError,
        SyntaxError,
        OSError,
        configparser.Error,
        OpModelError,
        yaml.YAMLError,
    ) as exc:
        parser.exit(2, f"输入或配置有误（{exc}）\n")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if result.get("finite", {}).get("status") == "rejected":
        parser.exit(
            2, f"事件图无效，已给出可独立使用的下界（{result['finite']['reason']}）\n"
        )
    reports = [
        result,
        result.get("finite", {}),
        *(p.get("finite", {}) for p in result.get("partitions", [])),
    ]
    for row in reports:
        reference = row.get("trapezoid", {})
        if reference.get("status") == "rejected":
            parser.exit(
                2, f"梯形参考输入有误，已给出独立下界（{reference['reason']}）\n"
            )


if __name__ == "__main__":
    main()
