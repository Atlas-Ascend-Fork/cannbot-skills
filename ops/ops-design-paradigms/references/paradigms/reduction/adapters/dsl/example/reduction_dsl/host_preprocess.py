# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Reduction Host 预处理示例：shape + axes -> pattern / template / launch 参数。

纯 Python，不依赖 NPU 或 CANNBotDSL。它演示
``reduction/adapters/dsl/tiling-preprocess.md`` 中的 Host 侧流程：

1. axes 归一化（None / 空列表 / 负数 / 重复 / 越界）
2. EMPTY_A / EMPTY_R 短路（在合轴之前）
3. 四步合轴：去 1 轴、合轴、补 leading A、补 R 增广
4. pattern / tail 推导
5. 模板选择与 Base/Group launch 参数

边界：模板判定用 ``aTotal / rTotal`` 作为简化代理；生产实现必须按
``generic/splitting.md`` 用 UB 切分后的 ``aOuter / rOuter`` 计算。
"""

import argparse
from dataclasses import dataclass


@dataclass(frozen=True)
class VectorLayout:
    vector_bytes: int
    unit_bytes: int  # entry 使用地址对齐单位；dtype_paths 使用 datablock 大小

    def __post_init__(self):
        if any(
            type(n) is not int or n <= 0 for n in (self.vector_bytes, self.unit_bytes)
        ):
            raise ValueError("target sizes must be positive integers in bytes")
        if self.unit_bytes % 4 or self.vector_bytes % self.unit_bytes:
            raise ValueError(
                "the unit must contain whole f32 elements and divide the register width"
            )

    @property
    def f32_lanes(self):
        return self.vector_bytes // 4

    @property
    def f32_unit(self):
        return self.unit_bytes // 4


def parse_layout(unit_name):
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--vector-bytes",
        type=int,
        required=True,
        help="target vector register width in bytes",
    )
    parser.add_argument(
        f"--{unit_name}-bytes",
        type=int,
        dest="unit_bytes",
        required=True,
        help=f"target {unit_name} size in bytes",
    )
    args = parser.parse_args()
    try:
        return VectorLayout(args.vector_bytes, args.unit_bytes)
    except ValueError as error:
        parser.error(str(error))


@dataclass(frozen=True)
class ReductionPlan:
    normalized_axes: tuple
    empty: str | None
    axes: tuple
    pattern: str
    tail: str
    template: str
    a_total: int
    r_total: int
    num_blocks: int
    rows_per_block: int | None
    r_group_cnt: int | None
    notes: tuple


def normalize_axes(rank, axes, empty_axes_is_noop=True):
    """按通用层 §1 的 6 步做归一化；返回升序去重的轴下标。"""
    if rank < 0:
        raise ValueError("rank must be >= 0")
    if axes is None:
        return tuple(range(rank))
    if isinstance(axes, int):
        axes = [axes]

    values = list(axes)
    if not values:
        if empty_axes_is_noop:
            return ()
        return tuple(range(rank))

    normalized = set()
    for value in values:
        if not isinstance(value, int):
            raise TypeError(f"axis must be int, got {type(value).__name__}")
        if value < -rank or value >= rank:
            raise ValueError(f"axis {value} out of range for rank {rank}")
        if value < 0:
            value += rank
        normalized.add(value)
    return tuple(sorted(normalized))


def _empty_kind(axis_list):
    if any(size == 0 and not is_reduce for size, is_reduce in axis_list):
        return "EMPTY_A"
    if any(size == 0 and is_reduce for size, is_reduce in axis_list):
        return "EMPTY_R"
    return None


def _four_steps(axis_list):
    axes = [(size, is_reduce) for size, is_reduce in axis_list if size != 1]
    if not axes:
        axes = [(1, False)]

    fused = []
    for size, is_reduce in axes:
        if fused and fused[-1][1] == is_reduce:
            fused[-1] = (fused[-1][0] * size, is_reduce)
        else:
            fused.append((size, is_reduce))
    axes = fused

    if axes and axes[0][1]:
        axes.insert(0, (1, False))

    if not any(is_reduce for _, is_reduce in axes):
        if len(axes) == 1 and axes[0][0] == 1:
            axes.append((1, True))
        else:
            axes = [(1, False), (1, True)] + axes

    return tuple(axes)


def _product(values):
    result = 1
    for value in values:
        result *= value
    return result


def _ceil_div(a, b):
    return (a + b - 1) // b


def _ceil_align(value, align):
    return _ceil_div(value, align) * align


def _floor_align(value, align):
    return (value // align) * align


def plan_reduction(shape, axes, max_cores, empty_axes_is_noop=True):
    """返回 shape + axes 的规划结果；见模块 docstring 的边界说明。"""
    if max_cores <= 0:
        raise ValueError("max_cores must be positive")
    rank = len(shape)
    normalized = normalize_axes(rank, axes, empty_axes_is_noop=empty_axes_is_noop)
    reduce_set = set(normalized)
    axis_list = [(shape[i], i in reduce_set) for i in range(rank)]

    empty = _empty_kind(axis_list)
    if empty is not None:
        return ReductionPlan(
            normalized_axes=normalized,
            empty=empty,
            axes=(),
            pattern="",
            tail="",
            template="Empty",
            a_total=_product(size for size, is_reduce in axis_list if not is_reduce),
            r_total=_product(size for size, is_reduce in axis_list if is_reduce),
            num_blocks=0,
            rows_per_block=None,
            r_group_cnt=None,
            notes=("empty tensor: short-circuit before axis folding",),
        )

    folded = _four_steps(axis_list)
    pattern = "".join("R" if is_reduce else "A" for _, is_reduce in folded)
    tail = "R" if len(pattern) % 2 == 0 else "A"
    a_total = _product(size for size, is_reduce in folded if not is_reduce)
    r_total = _product(size for size, is_reduce in folded if is_reduce)

    if r_total == 1 and a_total > 1:
        template = "Copy"
        num_blocks = min(max_cores, a_total)
        rows_per_block = _ceil_div(a_total, num_blocks)
        r_group_cnt = None
        notes = ("pure A passthrough: copy path",)
    elif a_total > max_cores / 2 or r_total <= 1:
        template = "Base"
        num_blocks = min(max_cores, a_total)
        rows_per_block = _ceil_div(a_total, num_blocks)
        r_group_cnt = None
        notes = ("Base: A split across cores",)
    else:
        template = "Group"
        total_outer = a_total * r_total
        per_core = _ceil_div(total_outer, max_cores)
        num_blocks = _ceil_div(total_outer, per_core)
        aligned = _ceil_align(num_blocks, a_total)
        if aligned <= max_cores:
            num_blocks = aligned
        else:
            num_blocks = max(a_total, _floor_align(num_blocks, a_total))
        r_group_cnt = num_blocks // a_total
        rows_per_block = None
        notes = (
            "Group: aTotal/rTotal used as a proxy for aOuter/rOuter",
            "production must use generic/splitting.md aOuter/rOuter",
        )

    return ReductionPlan(
        normalized_axes=normalized,
        empty=empty,
        axes=folded,
        pattern=pattern,
        tail=tail,
        template=template,
        a_total=a_total,
        r_total=r_total,
        num_blocks=num_blocks,
        rows_per_block=rows_per_block,
        r_group_cnt=r_group_cnt,
        notes=notes,
    )


def _check(shape, axes, max_cores, pattern, tail, a_total, r_total):
    plan = plan_reduction(shape, axes, max_cores)
    assert plan.pattern == pattern, (shape, axes, plan.pattern, pattern)
    assert plan.tail == tail, (shape, axes, plan.tail, tail)
    assert plan.a_total == a_total, (shape, axes, plan.a_total, a_total)
    assert plan.r_total == r_total, (shape, axes, plan.r_total, r_total)
    return plan


def main():
    sample_core_budget = 5  # 纯 Python 用例显式注入的测试配额
    plan = _check((2, 3, 4, 5, 6), [1, 3], sample_core_budget, "ARARA", "A", 48, 15)
    assert plan.template == "Base", plan
    assert plan.num_blocks == sample_core_budget and plan.rows_per_block == 10, plan

    _check((1, 1, 1), [0, 1, 2], sample_core_budget, "AR", "R", 1, 1)

    plan = plan_reduction((3, 0, 4), [1], sample_core_budget)
    assert plan.empty == "EMPTY_R" and plan.template == "Empty", plan
    plan = plan_reduction((0, 3, 4), [1], sample_core_budget)
    assert plan.empty == "EMPTY_A" and plan.template == "Empty", plan

    _check((2, 1), [1], sample_core_budget, "ARA", "A", 2, 1)
    _check((2, 3, 4), [-1], sample_core_budget, "AR", "R", 6, 4)
    _check((2, 3), [], sample_core_budget, "ARA", "A", 6, 1)
    _check((2, 3), [0, 0], sample_core_budget, "ARA", "A", 3, 2)

    plan = plan_reduction((2, 3), [-1], sample_core_budget)
    assert plan.template == "Group", plan
    assert plan.num_blocks % plan.a_total == 0, plan
    assert plan.r_group_cnt == plan.num_blocks // plan.a_total, plan

    try:
        plan_reduction((2, 3), [2], sample_core_budget)
    except ValueError:
        pass
    else:
        raise AssertionError("out-of-range axis must raise")

    print("host preprocess: PASS")


if __name__ == "__main__":
    main()
