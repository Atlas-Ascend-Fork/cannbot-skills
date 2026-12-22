#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""按数学语义、初始驻留和必交输出计算全设备的方案无关下界。"""

import argparse
import configparser
from fractions import Fraction
import json
import math
from pathlib import Path
import runpy
import sys

import yaml

from accel_model.app.api import OpModelError
from accel_model.optimize.graph.global_search.research import safe_path

FORMULA = runpy.run_path(str(Path(__file__).with_name("formula_workload.py")))


def full_read_source(value):
    """追溯覆盖整个操作数的归约、转置和标量恒等运算。"""
    neutral = {"add": 0, "sub": 0, "mul": 1, "div": 1}
    while True:
        if value.op in ("transpose", "sum", "max"):
            value = value.parents[0]
            continue
        if value.op not in neutral:
            break
        left, right = value.parents
        if left.op == "constant" and value.op in ("add", "mul"):
            left, right = right, left
        if (
            right.op != "constant"
            or right.spec.shape
            or right.detail != neutral[value.op]
        ):
            break
        value = left
    return value


def required_reads(case, inputs, outputs, formula):
    """从已化简的输出推导必读输入，再合并调用方给出的证明。"""
    result = FORMULA["declared_reads"](case, inputs)
    for name in outputs:
        value = formula.values.get(name)
        if value is None or not math.prod(value.spec.shape):
            continue
        if value.op in ("add", "mul", "sub", "contraction") and all(
            p.op == "input" for p in value.parents
        ):
            result.update(p.detail for p in value.parents)
            continue
        # 单路归约可穿过一次非常数逐点映射。合流可能相消，多次非线性映射可能饱和。
        source = full_read_source(value)
        if source.op in ("cast", "exp"):
            source = full_read_source(source.parents[0])
        if source.op == "input" and math.prod(source.spec.shape):
            result.add(source.detail)
    return result


def estimate(case):
    required = {"hardware", "inputs", "outputs"}
    candidate_keys = {"partitions", "finite", "trapezoid"}
    allowed = required | {"formula", "platform_ini", "required_reads"} | candidate_keys
    if not isinstance(case, dict) or not required <= case.keys() <= allowed:
        raise ValueError(
            f"case 需要 {sorted(required)}，可选 {sorted(allowed - required)}"
        )
    path, hardware, _, topology, inputs, outputs, formula, live, unresolved = FORMULA[
        "parse_case"
    ](case)
    proven = required_reads(case, inputs, outputs, formula)
    pending = sorted({value.detail for value in live if value.op == "input"} - proven)
    totals = FORMULA["boundary_bytes"](inputs, outputs, proven)
    clock = Fraction(str(hardware["clock_ghz"]))
    if clock <= 0:
        raise ValueError("硬件表的 clock_ghz 须为正数")
    hbm = FORMULA["hbm_rates"](topology, clock, case.get("platform_ini"))
    memory, missing, cycles, output_cycles = FORMULA["price_boundaries"](
        totals,
        topology,
        hbm,
        independent_hbm=True,
        platform_ini=case.get("platform_ini"),
    )
    if pending:
        missing.append("下列输入的全量读取尚待语义证明：" + "、".join(pending))
    if any(value.work for value in live):
        missing.append("尚缺对全部等价实现成立的运算量与吞吐上界，计算项暂未计时")
    cycles = math.ceil(cycles)
    return dict(
        scope="formula",
        hardware=str(path),
        clock_ghz=float(clock),
        lower_bound_cycles=cycles,
        lower_bound_us=float(cycles / (1000 * clock)),
        boundary_lower_bound_cycles=cycles,
        output_commit_lower_bound_cycles=output_cycles,
        required_inputs=sorted(proven),
        memory=memory,
        unresolved_outputs=unresolved,
        hbm=(
            dict(
                read_B_per_cycle=float(hbm[0]),
                write_B_per_cycle=float(hbm[1]),
                independent_directions=True,
                source=hbm[2],
            )
            if hbm
            else None
        ),
        unpriced=missing,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog=(
            "指定 Cube、VF、分核或排程的估算见 scripts/candidate_timing/estimate.py。"
        ),
    )
    parser.add_argument(
        "case", nargs="?", default="-", help="YAML/JSON 文件，默认从标准输入读取"
    )
    parser.add_argument(
        "--bound-only", action="store_true", help="按公式和边界求下界（默认）"
    )
    args = parser.parse_args(argv)
    try:
        if args.case == "-":
            case = yaml.safe_load(sys.stdin)
        else:
            with safe_path(args.case).open(encoding="utf-8") as stream:
                case = yaml.safe_load(stream)
        result = estimate(case)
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


if __name__ == "__main__":
    main()
