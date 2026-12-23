# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""把公式的实际 AIV 分片变为数值程序，复用逐次 VF 搜索与独立回放。"""

from fractions import Fraction
import json
import math


def formula_vf(node, shape, operands, *, cast_to=None):
    """operands 的 shape 是投影后的真实尺寸，常数直接写入程序。"""
    steps, tensors, names = [], {}, []

    def step(op, args, dims, dtype, **attrs):
        name = f"s{len(steps)}"
        steps.append(
            dict(
                id=name, op=op, inputs=args, shape=list(dims), dtype=dtype, attrs=attrs
            )
        )
        return name

    def expand(name, source, target, dtype):
        if source == target:
            return name
        offset = len(target) - len(source)
        keep = [i for i, n in enumerate(source) if n != 1 or target[offset + i] == 1]
        dims = tuple(source[i] for i in keep)
        if dims != source:
            name = step("reshape", [name], dims, dtype)
        return step("broadcast", [name], target, dtype, axes=[offset + i for i in keep])

    for index, (value, dims) in enumerate(operands):
        dtype = value.spec.dtype
        if value.op == "constant":
            name = step("fill", [], shape, node.spec.dtype, value=value.detail)
        else:
            name = f"x{index}"
            tensors[name] = dict(shape=list(dims), dtype=dtype)
            if node.op in ("add", "sub", "mul", "div"):
                name = expand(name, dims, shape, dtype)
        names.append(name)
    dtype = node.spec.dtype
    if node.op in ("sum", "max", "softmax"):
        axis = node.detail if node.op == "softmax" else node.detail[0]
        source = operands[0][1]
        next_axis = axis + 1
        reduced = source[:axis] + source[next_axis:]
        axes = [i for i in range(len(source)) if i != axis]
        if node.op == "softmax":
            high = step("max", names, reduced, dtype, axes=[axis])
            high = step("broadcast", [high], source, dtype, axes=axes)
            delta = step("sub", [names[0], high], source, dtype)
            weight = step("exp", [delta], source, dtype)
            total = step("sum", [weight], reduced, dtype, axes=[axis])
            total = step("broadcast", [total], source, dtype, axes=axes)
            result = step("div", [weight, total], source, dtype)
        else:
            result = step(node.op, names, reduced, dtype, axes=[axis])
            if shape != reduced:
                result = step("reshape", [result], shape, dtype)
    elif node.op == "constant":
        result = step("fill", [], shape, dtype, value=node.detail)
    else:
        result = step(node.op, names, shape, dtype)
    if cast_to is not None:
        result = step("cast", [result], shape, cast_to)
    program = dict(inputs=list(tensors), outputs={"out": result}, steps=steps)
    tensors["out"] = dict(shape=list(shape), dtype=cast_to or dtype)
    return dict(shape=list(shape), program=program, tensors=tensors)


class VFCatalog:
    """同一程序、分片与布局只评分一次；各事件仍独立占用其 AIV。"""

    def __init__(self, hardware, rv_clock, policy):
        self.hardware = hardware
        self.clock = rv_clock
        if rv_clock is not None and (
            type(rv_clock) not in (int, float)
            or not math.isfinite(rv_clock)
            or rv_clock <= 0
        ):
            raise ValueError("rv_clock_ghz 必须是正的有限频率")
        self.policy = policy
        self.keys = {}
        self.rows = {}

    def price(self, spec):
        key = json.dumps(spec, sort_keys=True)
        if key not in self.keys:
            name = f"vf{len(self.keys)}"
            self.keys[key] = name
            self.rows[name] = self.predict(spec)
        name = self.keys[key]
        row = self.rows[name]
        row["calls"] += 1
        rv = row.get("rv_full_cycles")
        if rv is None:
            return name, None
        return name, rv * Fraction(str(self.hardware["clock_ghz"])) / Fraction(
            str(self.clock)
        )

    def predict(self, spec):
        if (
            not isinstance(spec, dict)
            or not {"shape", "program", "tensors"} <= spec.keys()
            or spec.keys() - {"shape", "program", "tensors", "ub_offsets", "controls"}
        ):
            raise ValueError(
                "vf 需要实际 shape、program、tensors，可选 ub_offsets 和 controls"
            )
        row = dict(
            calls=0,
            shape=spec["shape"],
            program=spec["program"],
            tensors=spec["tensors"],
            rv_clock_ghz=self.clock,
        )
        if self.clock is None:
            return dict(row, status="missing", reason="需要 RV 时钟以换算设备周期")
        try:
            from accel_model.model.vf.stream_binding import bind_invocation
            from accel_model.model.vf.workflow import evaluate_program

            binding = bind_invocation(
                self.hardware,
                spec["shape"],
                spec["tensors"],
                spec.get("ub_offsets"),
                controls=spec.get("controls"),
            )
            result = evaluate_program(
                spec["program"], binding, self.hardware, policy=self.policy
            )
            cycles = result.require_cycles()
        except (
            ImportError,
            ValueError,
            KeyError,
            TypeError,
            OSError,
            RuntimeError,
        ) as exc:
            return dict(row, status="missing", reason=str(exc))
        info = result.provenance
        return dict(
            row,
            status=result.status,
            rv_full_cycles=cycles,
            model=info["model"],
            model_scope=info["model_scope"],
            target_family=info["target_family"],
            winner_key=info["request_key"],
            program_sha256=info["program_sha256"],
            ub_offsets=binding["ub_offsets"],
            proxies=info.get("proxies", []),
            policy=info["search"]["policy"],
            scored=info["search"]["coverage"],
            model_cycles=float(
                cycles
                * Fraction(str(self.hardware["clock_ghz"]))
                / Fraction(str(self.clock))
            ),
        )
