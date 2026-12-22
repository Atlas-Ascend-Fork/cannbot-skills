#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""从完整稠密公式及输入输出驻留边界计算模型周期下界。"""

import ast
from collections import Counter, defaultdict
import configparser
from dataclasses import dataclass
from fractions import Fraction
import math
import operator
import re

import numpy as np
import yaml

from accel_model.app.api import TensorSpec
from accel_model.kernel.config_core import hardware_yaml_path, validate_compute_config
from accel_model.kernel.core.pipeline_execution import interval_union
from accel_model.kernel.dag.formula import ContractionSpec
from accel_model.kernel.resources.pipeline import CycleModel
from accel_model.kernel.resources.topology import load_hardware_topology
from accel_model.model.validation.numeric_program import infer_program
from accel_model.optimize.graph.global_search.research import safe_path


class UnsupportedFormula(ValueError):
    """输出的声明写回仍可计费，未知表达式的读量和运算量暂缓。"""


@dataclass(frozen=True)
class Boundary:
    spec: TensorSpec
    location: str
    allocation: str
    offset: int
    nbytes: int


@dataclass(eq=False)
class Value:
    spec: TensorSpec
    op: str
    parents: tuple
    detail: object = None
    work: int = 0


def load_hardware(name):
    if not isinstance(name, str) or not name:
        raise ValueError("hardware 需要芯片名或 YAML 路径")
    if name.endswith((".yaml", ".yml")):
        path = safe_path(name)
    else:
        if not re.fullmatch(r"[\w-]+(?:/[\w-]+)*", name):
            raise ValueError(f"硬件名称 {name!r} 无效")
        path = safe_path(hardware_yaml_path(name))
    with path.open(encoding="utf-8") as stream:
        hardware = yaml.safe_load(stream)
    validate_compute_config(hardware)
    return path, hardware, CycleModel(hardware), load_hardware_topology(hardware)


def boundaries(entries, model, topology):
    if not isinstance(entries, dict):
        raise ValueError("inputs 和 outputs 应为命名张量映射")
    locations = {"HBM", "L2", *(m.name for m in topology.memories)}
    result = {}
    for name, data in entries.items():
        if (
            not isinstance(name, str)
            or not name.isidentifier()
            or not isinstance(data, dict)
        ):
            raise ValueError("边界张量需要合法名称和属性")
        if set(data) - {"shape", "dtype", "location", "allocation", "offset_bytes"}:
            raise ValueError(f"{name} 含不支持的边界属性")
        spec = TensorSpec(data["shape"], data["dtype"])
        location = data["location"]
        alloc, offset = data.get("allocation", name), data.get("offset_bytes", 0)
        if location not in locations or not isinstance(alloc, str) or not alloc:
            raise ValueError(f"{name} 的位置或存储标识无效")
        if type(offset) is not int or offset < 0:
            raise ValueError(f"{name}.offset_bytes 需要非负整数")
        size = math.ceil(
            math.prod(spec.shape) * Fraction(str(model.dtype_bytes(spec.dtype)))
        )
        result[name] = Boundary(spec, location, alloc, offset, size)
    return result


def step_shape(op, shapes, dtype, **attrs):
    names = [f"x{i}" for i in range(len(shapes))]
    step = dict(id="y", op=op, inputs=names, dtype=dtype, attrs=attrs)
    _, values = infer_program(
        dict(inputs=names, outputs={"result": "y"}, steps=[step]),
        {n: (s.shape, s.dtype) for n, s in zip(names, shapes)},
    )
    return TensorSpec(*values["y"])


def literal(node):
    if (
        isinstance(node, ast.Constant)
        or isinstance(node, ast.UnaryOp)
        and isinstance(node.op, ast.USub)
    ):
        return ast.literal_eval(node)
    raise ValueError("轴、dtype 和 einsum 下标必须是字面量")


def contraction_macs(m, n, k, batches, lhs, rhs):
    if not all((m, n, k, batches)):
        return 0
    # 将逻辑的批轴、转置外置。已有 ContractionSpec 接受标准的单批二维缩并。
    spec = ContractionSpec(
        "matmul",
        {
            "kind": "contraction",
            "indices": {"m": m, "n": n, "k": k},
            "inputs": {
                "left": {"tensor": "lhs", "indices": ["m", "k"], "dtype": lhs},
                "right": {"tensor": "rhs", "indices": ["k", "n"], "dtype": rhs},
            },
            "output": {
                "tensor": "out",
                "indices": ["m", "n"],
                "dtype": "fp32",
                "accumulation_dtype": "fp32",
            },
            "reduce": {"indices": ["k"], "op": "sum", "identity": 0},
            "expression": {"op": "mul", "args": ["left", "right"]},
        },
    )
    return batches * spec.mac({})


class Formula:
    def __init__(self, source, inputs):
        self.cache = {}
        self.values = {}
        aliases = {}
        for name, x in inputs.items():
            key = (x.location, x.allocation, x.offset, x.spec)
            if key not in aliases:
                aliases[key] = self.node(x.spec, "input", detail=name)
            self.values[name] = aliases[key]
        self.unsupported = {}
        if not isinstance(source, str):
            raise ValueError("formula 需要一个或多个数学赋值表达式")
        for stmt in ast.parse(source).body:
            if (
                not isinstance(stmt, ast.Assign)
                or len(stmt.targets) != 1
                or not isinstance(stmt.targets[0], ast.Name)
            ):
                raise ValueError("公式仅接受 Name = expression 形式的赋值")
            name = stmt.targets[0].id
            if name in self.values or name in self.unsupported:
                raise ValueError(f"张量 {name} 重复定义")
            # 不支持的数学原语可给部分下界，但其中引用的张量仍要有定义。
            calls = (n for n in ast.walk(stmt.value) if isinstance(n, ast.Call))
            functions = {call.func for call in calls}
            for ref in ast.walk(stmt.value):
                if (
                    isinstance(ref, ast.Name)
                    and ref not in functions
                    and ref.id not in self.values
                    and ref.id not in self.unsupported
                ):
                    raise ValueError(f"张量 {ref.id} 尚未定义")
            try:
                self.values[name] = self.expression(stmt.value)
            except UnsupportedFormula as exc:
                self.unsupported[name] = str(exc)

    def node(self, spec, op, parents=(), detail=None, work=0):
        operands = frozenset(parents) if op in ("add", "mul") else parents
        key = spec, op, operands, detail
        if key not in self.cache:
            self.cache[key] = Value(spec, op, parents, detail, work)
        return self.cache[key]

    def constant(self, number, spec=None):
        if type(number) not in (float, int) or not math.isfinite(number):
            raise ValueError("只支持有限数值常量")
        return self.node(spec or TensorSpec((), "fp32"), "constant", detail=number)

    def binary(self, op, left, right):
        shape = np.broadcast_shapes(left.spec.shape, right.spec.shape)
        dtype = right.spec.dtype if left.op == "constant" else left.spec.dtype
        if (
            left.op != "constant"
            and right.op != "constant"
            and left.spec.dtype != right.spec.dtype
        ):
            raise ValueError("逐元素运算的混合 dtype 需要显式 cast")
        spec = step_shape(op, [TensorSpec(shape, dtype)] * 2, dtype)
        if left.op == right.op == "constant":
            functions = {
                "add": operator.add,
                "sub": operator.sub,
                "mul": operator.mul,
                "div": operator.truediv,
            }
            if op == "div" and right.detail == 0:
                raise ValueError("常数除零")
            return self.constant(functions[op](left.detail, right.detail), spec)
        if left is right and op == "div":
            # 特殊数值可能仍需读取，放松为常数只会降低必需读取量。
            return self.constant(1, spec)
        if (
            op == "sub"
            and left is right
            or op == "div"
            and left.op == "constant"
            and left.detail == 0
            or op == "mul"
            and any(x.op == "constant" and x.detail == 0 for x in (left, right))
        ):
            return self.constant(0, spec)
        return self.node(spec, op, (left, right), work=math.prod(shape))

    def transpose(self, x):
        if len(x.spec.shape) < 2:
            raise ValueError("transpose 需要至少两个轴")
        if x.op == "transpose":
            return x.parents[0]
        shape = (*x.spec.shape[:-2], x.spec.shape[-1], x.spec.shape[-2])
        spec = TensorSpec(shape, x.spec.dtype)
        if x.op == "constant":
            return self.constant(x.detail, spec)
        return self.node(spec, "transpose", (x,))

    def reduce(self, op, x, axis, keepdims):
        rank = len(x.spec.shape)
        if (
            type(axis) is not int
            or not -rank <= axis < rank
            or type(keepdims) is not bool
        ):
            raise ValueError(f"{op} 的 axis 或 keepdims 无效")
        axis %= rank
        if op in ("softmax", "max") and x.spec.shape[axis] == 0:
            raise ValueError(f"{op} 的归约轴为空")
        if op == "softmax":
            if keepdims:
                raise ValueError("softmax 保持输入形状，不接收 keepdims=True")
            if x.spec.shape[axis] == 1:
                return self.constant(1, x.spec)
            # 复用框架的归约轴语义，保留 softmax 的数学工作量。
            step_shape("sum", [x.spec], x.spec.dtype, axes=[axis])
            return self.node(x.spec, op, (x,), axis, math.prod(x.spec.shape))
        spec = step_shape(op, [x.spec], x.spec.dtype, axes=[axis])
        if keepdims:
            if x.spec.shape[axis] == 1:
                return x
            shape = list(x.spec.shape)
            shape[axis] = 1
            spec = TensorSpec(tuple(shape), spec.dtype)
        if op == "sum" and x.op == "softmax" and x.detail == axis:
            return self.constant(1, spec)
        if x.op == "constant":
            number = x.detail * x.spec.shape[axis] if op == "sum" else x.detail
            return self.constant(number, spec)
        return self.node(spec, op, (x,), (axis, keepdims), math.prod(x.spec.shape))

    def matmul(self, a, b, equation=None):
        if a.spec.dtype not in ("bf16", "fp16", "fp32") or b.spec.dtype not in (
            "bf16",
            "fp16",
            "fp32",
        ):
            raise UnsupportedFormula("矩阵乘输入需为 BF16、FP16 或 FP32")
        if equation is None:
            if (
                min(len(a.spec.shape), len(b.spec.shape)) < 2
                or a.spec.shape[-1] != b.spec.shape[-2]
            ):
                raise ValueError("matmul 的秩或归约轴不匹配")
            batch = np.broadcast_shapes(a.spec.shape[:-2], b.spec.shape[:-2])
            m, k = a.spec.shape[-2:]
            n = b.spec.shape[-1]
            shape = (*batch, m, n)
        else:
            match = re.fullmatch(r"([a-zA-Z]+),([a-zA-Z]+)->([a-zA-Z]+)", equation)
            if not match:
                raise UnsupportedFormula("einsum 需要两个显式下标组和一个输出下标组")
            l_axes, r_axes, out = match.groups()
            if any(len(set(s)) != len(s) for s in match.groups()):
                raise UnsupportedFormula("对角访问尚未建立稠密下界")
            sizes = {}
            for axes, tensor in ((l_axes, a), (r_axes, b)):
                if len(axes) != len(tensor.spec.shape):
                    raise ValueError("einsum 下标与张量秩不符")
                for axis, size in zip(axes, tensor.spec.shape):
                    if sizes.setdefault(axis, size) != size:
                        raise ValueError(f"einsum 共享轴 {axis} 长度不一致")
            if set(out) - sizes.keys():
                raise ValueError("einsum 输出含未知轴")
            left_free, right_free = set(l_axes) - set(r_axes), set(r_axes) - set(l_axes)
            shared = set(l_axes) & set(r_axes)
            contracted = shared - set(out)
            if (
                len(left_free) != 1
                or len(right_free) != 1
                or len(contracted) != 1
                or not (left_free | right_free) <= set(out)
            ):
                raise UnsupportedFormula(
                    "einsum 当前计费两侧各一自由轴、一个归约轴的收缩"
                )
            dimensions = left_free, right_free, contracted
            m, n, k = (sizes[next(iter(s))] for s in dimensions)
            batch_axes = "".join(s for s in out if s in shared)
            batch = tuple(sizes[s] for s in batch_axes)
            shape = tuple(sizes[s] for s in out)
            row, col, red = (next(iter(s)) for s in (left_free, right_free, contracted))
            if (
                out == batch_axes + row + col
                and l_axes in (batch_axes + row + red, batch_axes + red + row)
                and r_axes in (batch_axes + red + col, batch_axes + col + red)
            ):
                # 相同的逻辑乘法共用一次工作量，即使以 @ 或改名的下标再次引用。
                a = a if l_axes[-1] == red else self.transpose(a)
                b = b if r_axes[-2] == red else self.transpose(b)
                equation = None
            else:
                roles = batch_axes + row + col + red
                equation = tuple(
                    tuple(roles.index(axis) for axis in axes)
                    for axes in (l_axes, r_axes, out)
                )
        spec = TensorSpec(shape, "fp32")
        macs = contraction_macs(m, n, k, math.prod(batch), a.spec.dtype, b.spec.dtype)
        if not macs or any(x.op == "constant" and x.detail == 0 for x in (a, b)):
            return self.constant(0, spec)
        return self.node(spec, "contraction", (a, b), equation, macs)

    def call(self, expr):
        if not isinstance(expr.func, ast.Name):
            raise ValueError("公式函数需要简单名称")
        name, args = expr.func.id, expr.args
        supported = (
            "sum",
            "max",
            "softmax",
            "einsum",
            "matmul",
            "cast",
            "exp",
            "sqrt",
            "transpose",
        )
        if name not in supported:
            raise UnsupportedFormula(f"未建立 {name} 的输入访问与成本规则")
        keywords = {k.arg: literal(k.value) for k in expr.keywords}
        if len(keywords) != len(expr.keywords) or None in keywords:
            raise ValueError("不支持重复或展开的关键字")
        if name in ("sum", "max", "softmax"):
            if (
                not 1 <= len(args) <= 2
                or keywords.keys() - {"axis", "keepdims"}
                or len(args) == 2
                and "axis" in keywords
            ):
                raise ValueError(f"{name} 接受 x、axis 和可选 keepdims")
            axis = literal(args[1]) if len(args) == 2 else keywords.get("axis", -1)
            return self.reduce(
                name, self.expression(args[0]), axis, keywords.get("keepdims", False)
            )
        if keywords:
            raise ValueError(f"{name} 不接受关键字")
        if name == "einsum" and len(args) == 3:
            equation = literal(args[0])
            if not isinstance(equation, str):
                raise ValueError("einsum 下标必须是字符串")
            return self.matmul(
                self.expression(args[1]),
                self.expression(args[2]),
                equation.replace(" ", ""),
            )
        if name == "matmul" and len(args) == 2:
            return self.matmul(self.expression(args[0]), self.expression(args[1]))
        if name == "cast" and len(args) == 2:
            x = self.expression(args[0])
            dtype = TensorSpec(x.spec.shape, literal(args[1])).dtype
            if dtype == x.spec.dtype:
                return x
            spec = step_shape("cast", [x.spec], dtype)
            if x.op == "constant" and x.detail in (0, 1):
                return self.constant(x.detail, spec)
            return self.node(spec, name, (x,), work=math.prod(spec.shape))
        if name in ("exp", "sqrt", "transpose") and len(args) == 1:
            x = self.expression(args[0])
            if name == "sqrt":
                if x.op != "constant" or x.spec.shape:
                    raise UnsupportedFormula("sqrt 当前支持缩放常数")
                return self.constant(math.sqrt(x.detail))
            if name == "transpose":
                return self.transpose(x)
            spec = step_shape(name, [x.spec], x.spec.dtype)
            if x.op == "constant" and x.detail == 0:
                return self.constant(1, spec)
            return self.node(spec, name, (x,), work=math.prod(spec.shape))
        raise ValueError(f"{name} 参数个数错误")

    def expression(self, expr):
        if isinstance(expr, ast.Name):
            if expr.id in self.unsupported:
                raise UnsupportedFormula(self.unsupported[expr.id])
            if expr.id not in self.values:
                raise ValueError(f"张量 {expr.id} 尚未定义")
            return self.values[expr.id]
        if isinstance(expr, ast.Constant):
            return self.constant(expr.value)
        if isinstance(expr, ast.Call):
            return self.call(expr)
        if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, ast.USub):
            return self.binary("mul", self.constant(-1), self.expression(expr.operand))
        if isinstance(expr, ast.BinOp):
            left, right = self.expression(expr.left), self.expression(expr.right)
            if isinstance(expr.op, ast.MatMult):
                return self.matmul(left, right)
            names = {ast.Add: "add", ast.Sub: "sub", ast.Mult: "mul", ast.Div: "div"}
            if type(expr.op) in names:
                return self.binary(names[type(expr.op)], left, right)
        raise UnsupportedFormula(f"表达式 {ast.unparse(expr)} 的稠密访问规则待补充")

    def live(self, outputs):
        seen, pending, unresolved = set(), [], {}
        for name, boundary in outputs.items():
            if name in self.unsupported:
                unresolved[name] = self.unsupported[name]
            elif name not in self.values or self.values[name].spec != boundary.spec:
                raise ValueError(f"输出 {name} 未定义或与声明的 shape/dtype 不符")
            else:
                pending.append(self.values[name])
        while pending:
            value = pending.pop()
            if value not in seen and math.prod(value.spec.shape):
                seen.add(value)
                pending.extend(value.parents)
        return seen, unresolved


def boundary_bytes(inputs, outputs, used):
    # 位置/分配完全相同的连续字节区间取并集。输出必须有独立、明确的写回边界。
    regions = defaultdict(list)
    input_ranges = defaultdict(list)
    for name, x in inputs.items():
        span = (x.offset, x.offset + x.nbytes)
        input_ranges[x.location, x.allocation].append(span)
        if name in used:
            regions[x.location, x.allocation, "read"].append(span)
    for x in outputs.values():
        regions[x.location, x.allocation, "write"].append(
            (x.offset, x.offset + x.nbytes)
        )
    totals = defaultdict(Counter)
    for (location, alloc, role), ranges in regions.items():
        amount = interval_union(ranges)
        if role == "write":
            reads = input_ranges.get((location, alloc), [])
            if (
                amount != sum(b - a for a, b in ranges)
                or interval_union(reads + ranges) != interval_union(reads) + amount
            ):
                raise ValueError("重叠的输出或输入输出原地别名需要独立的写回证明")
        totals[location][role] += amount
    return totals


def hbm_rates(topology, clock, platform_ini):
    if platform_ini is not None:
        path = safe_path(platform_ini)
        config = configparser.ConfigParser(interpolation=None)
        with path.open(encoding="utf-8-sig") as stream:
            config.read_file(stream)
        gb_per_second = Fraction(config["SoCInfo"]["memory_bandwidth"])
        if gb_per_second <= 0:
            raise ValueError("平台表的 memory_bandwidth 须为正的十进制 GB/s")
        per_cycle = gb_per_second / clock
        return per_cycle, per_cycle, f"{path} [SoCInfo] memory_bandwidth (GB/s)"
    service = topology.service("HBM")
    if service:
        return (
            Fraction(str(service.bandwidth)),
            Fraction(str(service.write_bandwidth or service.bandwidth)),
            "shared_services.HBM (B/model_cycle)",
        )
    return None


def parse_case(case):
    path, hardware, model, topology = load_hardware(case["hardware"])
    inputs = boundaries(case["inputs"], model, topology)
    outputs = boundaries(case["outputs"], model, topology)
    if not outputs or inputs.keys() & outputs.keys():
        raise ValueError("需要至少一个命名输出，输入输出名称须独立")
    formula = Formula(case.get("formula", ""), inputs)
    if "formula" not in case:
        formula.unsupported.update(dict.fromkeys(outputs, "未给公式，先计独立输出提交"))
    live, unresolved = formula.live(outputs)
    return path, hardware, model, topology, inputs, outputs, formula, live, unresolved


def declared_reads(case, inputs):
    names = case.get("required_reads", [])
    if not isinstance(names, list) or any(
        not isinstance(n, str) or n not in inputs for n in names
    ):
        raise ValueError("required_reads 须列出在所有合法实现中必读的输入名")
    return set(names)


def price_boundaries(totals, topology, hbm, independent_hbm, platform_ini=None):
    services = {s.name: s for s in topology.shared_services}
    memory, missing, base = {}, [], 0
    output_commit = 0
    for location, counts in sorted(totals.items()):
        row = dict(read_bytes=counts["read"], write_bytes=counts["write"])
        if location in services or location == "HBM" and hbm:
            service = services.get(location)
            if location == "HBM" and hbm:
                read, write, source = hbm
            else:
                read = Fraction(str(service.bandwidth))
                write = Fraction(str(service.write_bandwidth or service.bandwidth))
                source = f"shared_services.{location}"
            read_cycles = row["read_bytes"] / read
            write_cycles = row["write_bytes"] / write
            output_commit = max(output_commit, math.ceil(write_cycles))
            duplex = independent_hbm and location == "HBM"
            service_cycles = (
                max(read_cycles, write_cycles) if duplex else read_cycles + write_cycles
            )
            bound = math.ceil(service_cycles)
            row.update(
                read_bytes_per_cycle=float(read),
                write_bytes_per_cycle=float(write),
                lower_bound_cycles=bound,
                source=source,
                qualification="platform_declared"
                if duplex and platform_ini
                else service.qualification,
            )
            if duplex:
                row.update(
                    read_cycles=float(read_cycles),
                    write_cycles=float(write_cycles),
                    independent_directions=True,
                )
            base = max(base, service_cycles)
        else:
            missing.append(f"{location} 缺少已确定的整机必经服务，保留边界字节量")
        memory[location] = row
    return memory, missing, base, output_commit
