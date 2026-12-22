# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""逐物理实例核算同一合法分核的必要服务和绑定实现的 VEC 预测。"""

from collections import Counter, defaultdict
from fractions import Fraction
from functools import cached_property
from itertools import chain, product
import math
import json

from accel_model.kernel.core.hardware_transfer_profile import prepare_transfer_profiles
from accel_model.kernel.dag.control_flow import walk_control
from accel_model.kernel.dag.expr import resolve_value
from accel_model.kernel.dag.lowering import (
    DTypeResolver,
    aiv_move_ratio,
    aiv_vec_cycles,
    lower_move,
    lower_mmad,
)
from accel_model.kernel.resources.topology import EngineRef
from accel_model.model.case.config import load_static_config
from accel_model.model.split.model.constraints import (
    SplitConstraints,
    validate_assignment,
)
from accel_model.model.split.model.ir import (
    Assignment,
    CoreSchedule,
    SchedulePhase,
    Task,
)
from accel_model.optimize.graph.global_search.research import safe_path


CUBE_PIPES = ("MTE2_AIC", "MTE1", "M", "FIX")
VECTOR_PIPES = ("MTE2_AIV", "VEC", "MTE3")


def group_roofline(pipe_cycles, issued, read_bytes, write_bytes, hbm):
    """局部最重实例和同向整机字节都是必要条件，同一笔搬运在两者之间取最大值。"""

    def memory(read, write):
        return dict(
            read_bytes=read,
            write_bytes=write,
            read_cycles=float(read / hbm[0]) if hbm else None,
            write_cycles=float(write / hbm[1]) if hbm else None,
        )

    result = {}
    for name, pipes in (("cube", CUBE_PIPES), ("vector", VECTOR_PIPES)):
        local = {p: pipe_cycles.get(p) if p != "VEC" else None for p in pipes}
        traffic = memory(
            *(sum(issued.get((p, d), 0) for p in pipes) for d in ("read", "write"))
        )
        result[name] = dict(
            pipelines=local,
            hbm=traffic,
            cycles=max(
                [v or 0 for v in local.values()]
                + [traffic["read_cycles"] or 0, traffic["write_cycles"] or 0]
            ),
        )
    result["hbm"] = memory(read_bytes, write_bytes)
    return result


def rate(value):
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError("服务率或频率必须是正的有限数值")
    return Fraction(str(value))


def fields(data, allowed, required=()):
    if (
        not isinstance(data, dict)
        or not set(required) <= data.keys()
        or data.keys() - set(allowed)
    ):
        raise ValueError(f"字段无效，需要 {sorted(required)}，允许 {sorted(allowed)}")


def size_match(match, ctx, sizes):
    return (
        isinstance(match, dict)
        and bool(match)
        and sizes <= match.keys()
        and all(ctx.get(k) == v and k in ctx for k, v in match.items())
    )


def volume(box):
    return math.prod(end - start for start, end in box)


def union_size(regions):
    """轴对齐区域的精确并集，按边界扫描，无逐元素展开。"""
    boxes = tuple(set(regions))
    if not boxes:
        return 0
    if len(boxes) == 1:
        return volume(boxes[0])
    cuts = sorted({x for box in boxes for x in box[0]})
    return sum(
        (end - start) * union_size(b[1:] for b in boxes if b[0][0] <= start < b[0][1])
        for start, end in zip(cuts, cuts[1:])
    )


def broadcast_box(box, shape):
    offset = len(box) - len(shape)
    aligned = zip(shape, box[offset:])
    return tuple((0, 1) if dim == 1 else extent for dim, extent in aligned)


def parent_boxes(node, box):
    """从实际输出窗口反投影到全部必需操作数，归约维始终整段读取。"""
    shape = node.spec.shape
    if node.op == "contraction":
        left, right = (p.spec.shape for p in node.parents)
        if node.detail is None:
            return (
                broadcast_box(box[:-2], left[:-2]) + (box[-2], (0, left[-1])),
                broadcast_box(box[:-2], right[:-2]) + ((0, right[-2]), box[-1]),
            )
        la, ra, out = node.detail
        selected = dict(zip(out, box))
        return [
            tuple(selected.get(axis, (0, size)) for axis, size in zip(labels, sizes))
            for labels, sizes in ((la, left), (ra, right))
        ]
    if node.op == "transpose":
        return (box[:-2] + (box[-1], box[-2]),)
    if node.op in ("sum", "max"):
        axis, keep = node.detail
        whole = (0, node.parents[0].spec.shape[axis])
        next_axis = axis + int(keep)
        return (box[:axis] + (whole,) + box[next_axis:],)
    if node.op == "softmax" and box[node.detail] != (0, shape[node.detail]):
        raise ValueError(
            "softmax 归约轴被拆分，需要显式的跨核归约、舍入、通信及同步方案"
        )
    return [broadcast_box(box, p.spec.shape) for p in node.parents]


def projection(roots, box):
    regions = defaultdict(set)

    def visit(node, part):
        if part in regions[node] or not volume(part):
            return
        regions[node].add(part)
        for parent, needed in zip(node.parents, parent_boxes(node, part)):
            visit(parent, needed)

    for node in roots:
        visit(node, box)
    return regions


def make_assignment(shape, candidate, topology):
    tile = candidate["tile"]
    align = candidate.get("alignment", [1] * len(shape))
    if any(
        not isinstance(dims, list)
        or len(dims) != len(shape)
        or any(type(n) is not int or n < 1 for n in dims)
        for dims in (tile, align)
    ):
        raise ValueError(
            "tile、alignment 须按输出轴各给一个正整数；归约轴需要显式合并成本"
        )
    if any(step < size and step % unit for step, size, unit in zip(tile, shape, align)):
        raise ValueError("分核内部边界不满足 alignment")
    groups = topology.groups
    tasks = []
    for index, starts in enumerate(
        product(*(range(0, n, step) for n, step in zip(shape, tile)))
    ):
        box = tuple((s, min(n, s + t)) for s, t, n in zip(starts, tile, shape))
        tasks.append(Task.from_mapping(index, {"box": box}))
    owners = candidate.get("owners")
    if owners is not None and (
        not isinstance(owners, list)
        or len(owners) != len(tasks)
        or any(type(n) is not int or not 0 <= n < groups for n in owners)
    ):
        raise ValueError("owners 应为每个输出 tile 指定一个有效核组")
    assigned = defaultdict(list)
    load = [0] * groups
    for task in tasks:
        core = (
            owners[task.task_id]
            if owners is not None
            else min(range(groups), key=load.__getitem__)
        )
        assigned[core].append(task)
        load[core] += volume(task["box"])
    phase = SchedulePhase(
        0, tuple(CoreSchedule(i, tuple(items)) for i, items in assigned.items())
    )
    assignment = Assignment((phase,), groups)
    check = validate_assignment(
        assignment,
        tasks,
        SplitConstraints(),
        granularity="task",
        ncores=groups,
        params={},
    )
    if not check.feasible or sum(load) != math.prod(shape):
        raise ValueError(f"输出覆盖或分配不合法：{check.as_dict()}")
    return assignment


def summary(loads, engines):
    total = sum(loads.values())
    peak = max(loads.values(), default=0)
    mean = total / len(engines)
    return dict(
        heaviest_cycles=math.ceil(peak),
        mean_cycles=float(mean),
        heaviest_instances=[e.key for e in engines if peak and loads.get(e, 0) == peak],
        active=sum(x > 0 for x in loads.values()),
        available=len(engines),
        balance=float(mean / peak) if peak else None,
    )


def lane_boxes(box, axis, lanes):
    if axis is None:
        yield lanes[0], box
        return
    start, end = box[axis]
    width = math.ceil((end - start) / len(lanes))
    next_axis = axis + 1
    for lane in lanes:
        if start < end:
            interval = (start, min(end, start + width))
            yield lane, box[:axis] + (interval,) + box[next_axis:]
        start += width


def structured_values(value, ctx):
    if isinstance(value, list):
        return [structured_values(v, ctx) for v in value]
    if isinstance(value, dict) and set(value) != {"expr"}:
        return {k: structured_values(v, ctx) for k, v in value.items()}
    return resolve_value(value, ctx)


class NativeCosts:
    """按声明的调用几何展开原生 stage，复用 opmodel 的控制流、局部 lowering 和 VF 估算。"""

    def __init__(self, binding, formula, hw, model, topology, *, bound_only=False):
        fields(
            binding,
            {
                "operator",
                "axes",
                "params",
                "stages",
                "condition",
                "gm_reads",
                "covers",
                "via_l2",
                "rv_clock_ghz",
                "analytic_vfs",
                "streams",
                "dtypes",
            },
            {"operator", "axes", "condition"},
        )
        if (
            not isinstance(binding["condition"], str)
            or not binding["condition"].strip()
        ):
            raise ValueError("需要注明实现的语义、精度与成本适用条件")
        for key in ("params", "dtypes", "analytic_vfs", "streams"):
            if key in binding and not isinstance(binding[key], dict):
                raise ValueError(f"native.{key} 需要名称映射")
        if binding.get("analytic_vfs", {}).keys() & binding.get("streams", {}).keys():
            raise ValueError("同一 VF 需要指定唯一的估算来源")
        if "covers" in binding and (
            not isinstance(binding["covers"], list)
            or not all(isinstance(k, str) for k in binding["covers"])
        ):
            raise ValueError("covers 应为操作名列表")
        cfg = load_static_config(str(safe_path(binding["operator"])))
        self.source_hw = cfg["hardware"]
        if self.source_hw["compute"]["vec"].get("target_family") != hw["compute"][
            "vec"
        ].get("target_family"):
            raise ValueError("VEC 成本来源与目标硬件系列不匹配")
        self.model, self.hw, self.topology = model, hw, topology
        self.bound_only = bound_only
        self.binding = binding
        self.formula = formula
        self.params = dict(cfg["params"])
        for key, value in binding.get("params", {}).items():
            if isinstance(value, dict):
                fields(value, {"value", "axis"}, {"value", "axis"})
                value = self.shape_axis(value)[1]
            self.params[key] = value
        self.dag = cfg["operator"]["dag"]
        self.resolver = DTypeResolver(self.dag.get("dtypes", {}), model)
        for value_name, native_tensor in binding.get("dtypes", {}).items():
            if (
                formula.values[value_name].spec.dtype
                != self.dag["dtypes"][native_tensor]
            ):
                raise ValueError(
                    f"{value_name} 的 dtype 与绑定实现 {native_tensor} 不符"
                )
        phases = cfg["operator"]["pipeline"]["phases"]
        self.stages = list(chain.from_iterable(phases))
        self.selected = binding.get("stages", self.stages)
        if not isinstance(self.selected, list) or set(self.selected) - set(self.stages):
            raise ValueError("未知的 stage")
        self.axes = binding["axes"]
        if not isinstance(self.axes, list):
            raise ValueError("axes 需要调用轴列表")
        variables, dimensions, split_axes = (
            {"owner", "lane_index", "lane_size"},
            set(),
            0,
        )
        for a in self.axes:
            fields(
                a,
                {"value", "axis", "tile", "size", "index", "last", "lanes"},
                {"value", "axis", "tile", "size"},
            )
            node, _ = self.shape_axis(a)
            key = node, a["axis"]
            if key in dimensions:
                raise ValueError("同一张量的调用轴重复")
            dimensions.add(key)
            if (
                type(a["tile"]) is not int
                or a["tile"] <= 0
                or type(a.get("lanes", False)) is not bool
            ):
                raise ValueError("调用切块和 lane 声明无效")
            for attr in ("size", "index", "last"):
                if attr in a:
                    name = a[attr]
                    if (
                        not isinstance(name, str)
                        or not name.isidentifier()
                        or name in variables
                    ):
                        raise ValueError("调用上下文变量必须唯一")
                    variables.add(name)
            split_axes += a.get("lanes", False)
        if split_axes > 1:
            raise ValueError("同一次 VF 调用只沿一个显式独立轴分给组内 AIV")
        self.gm_reads = binding.get("gm_reads", "fastest")
        if self.gm_reads not in ("fastest", "declared"):
            raise ValueError("gm_reads 应为 fastest 或 declared")
        if type(binding.get("via_l2", False)) is not bool:
            raise ValueError("via_l2 应为布尔值")
        self.cache = {}

    def shape_axis(self, spec):
        node = self.formula.values[spec["value"]]
        axis = spec["axis"]
        if type(axis) is not int or not 0 <= axis < len(node.spec.shape):
            raise ValueError(f"{spec['value']} 的调用轴越界")
        return node, node.spec.shape[axis]

    def invocations(self, regions):
        ranges = []
        for a in self.axes:
            node, _ = self.shape_axis(a)
            boxes = regions[node]
            if len(boxes) != 1:
                raise ValueError(f"{a['value']} 的调用域须绑定到唯一矩形")
            start, end = next(iter(boxes))[a["axis"]]
            ranges.append(range(start, end, a["tile"]))
        for starts in product(*ranges):
            ctx = dict(self.params)
            lane_var = None
            for a, span, start in zip(self.axes, ranges, starts):
                ctx[a["size"]] = min(a["tile"], span.stop - start)
                if "index" in a:
                    ctx[a["index"]] = (start - span.start) // a["tile"]
                if "last" in a:
                    ctx[a["last"]] = start + a["tile"] >= span.stop
                if a.get("lanes"):
                    lane_var = a["size"]
            yield ctx, lane_var

    @cached_property
    def vf_hardware(self):
        # 与 vf_predict prepare 按同一份目标硬件签名匹配制品。纯下界计算无需展开。
        hardware, _ = prepare_transfer_profiles(self.hw)
        return hardware

    def vec_cost(self, stage, node, ctx, info):
        name = f"{stage}/{node['name']}"
        stream = self.binding.get("streams", {}).get(name)
        analytic = self.binding.get("analytic_vfs", {}).get(name)
        size_keys = {a["size"] for a in self.axes}
        if stream is not None:
            from accel_model.model.vf.raw_stream import search_bound_stream
            from accel_model.model.vf.invocation import native_prediction

            fields(
                stream,
                {"request", "vfmodel", "match", "accept_estimated", "max_candidates"},
                {"match"},
            )
            if ("request" in stream) == ("vfmodel" in stream):
                raise ValueError("逐调用绑定需要 request 或 vfmodel")
            if not size_match(stream["match"], ctx, size_keys):
                raise ValueError("指令流的分片/入口绑定与当前调用不符")
            rv_clock = rate(self.binding["rv_clock_ghz"])
            if "vfmodel" in stream:
                if {"accept_estimated", "max_candidates"} & stream.keys():
                    raise ValueError("逐调用搜索策略应在 vfmodel.search 中声明")
                if not isinstance(stream["vfmodel"], dict):
                    raise ValueError("vfmodel 需要成本配置映射")
                # 只解析本次调用。冻结制品内的名字、数值程序和指纹属于原始证据。
                spec = {
                    key: value if key == "artifact" else structured_values(value, ctx)
                    for key, value in stream["vfmodel"].items()
                }
                pred = native_prediction(spec, self.vf_hardware, None)
            else:
                request = structured_values(stream["request"], ctx)
                if request.get("target_family") != self.hw["compute"]["vec"].get(
                    "target_family"
                ):
                    raise ValueError("指令流硬件系列不匹配")
                pred = search_bound_stream(
                    request,
                    accept_estimated=stream.get("accept_estimated", False),
                    max_candidates=stream.get("max_candidates", 16),
                )
            info.update(
                pred.provenance, method=pred.provenance.get("source", "vfmodel_stream")
            )
            return pred.require_cycles() * rate(self.hw["clock_ghz"]) / rv_clock
        if analytic is not None:
            from accel_model.model.vf import estimate_vf

            fields(
                analytic,
                {"program", "plan", "hardware_cost", "invocation", "match"},
                {"program", "plan", "hardware_cost", "invocation"},
            )
            raw = analytic["invocation"]
            # 固定形状的解析调用也须匹配真实尾块。显式绑定到长度变量的维度逐次求值。
            dynamic = {
                dim["expr"]
                for section in ("inputs", "outputs")
                for shape, _ in raw.get(section, {}).values()
                for dim in shape
                if isinstance(dim, dict) and isinstance(dim.get("expr"), str)
            }
            remaining = size_keys - dynamic
            if (remaining or "match" in analytic) and not size_match(
                analytic.get("match"), ctx, remaining
            ):
                raise ValueError("解析 VF 的固定形状与本次调用未绑定")
            inv = structured_values(analytic["invocation"], ctx)
            if inv.get("hardware") != self.hw["name"]:
                raise ValueError("解析 VF 调用的硬件与目标不一致")
            estimate = estimate_vf(
                analytic["program"], inv, analytic["plan"], analytic["hardware_cost"]
            )
            info.update(method="estimate_vf", identity=estimate.identity)
            return estimate.cycles * rate(self.hw["clock_ghz"]) / rate(inv["clock_ghz"])
        # ctx 已经是这个物理 lane 的实际分片。与原生 compiler 相同，每次调用单独转为整周期。
        value = aiv_vec_cycles(
            dict(node, aiv_presplit=True),
            self.vf_hardware,
            self.params,
            ctx,
            prediction_info=info,
        )
        if not math.isfinite(value) or value < 0:
            raise ValueError("VF 周期无效")
        clock = self.source_hw["clock_ghz"]
        if info:
            # 只有预测分支返回 provenance，原生周期表达式按源模型时钟计价。
            if "rv_clock_ghz" not in self.binding:
                raise ValueError("rv_full_cycles 需要 RV 时钟才能比较整机周期")
            clock = self.binding["rv_clock_ghz"]
            info["method"] = info.get("source", "vfmodel_stream")
        else:
            info["method"] = "native_vec_cycles"
        info["clock_ghz"] = clock
        return max(1, int(value)) * rate(self.hw["clock_ghz"]) / rate(clock)

    def invocation_costs(self, ctx, lane_var, lane_ids):
        # 核组只决定归属；条件表达式仍消费该组本次实际的 task 上下文。
        key = (
            tuple(
                (a[k], ctx[a[k]])
                for a in self.axes
                for k in ("size", "index", "last")
                if k in a
            ),
            tuple(lane_ids),
            ctx.get("owner"),
        )
        if key in self.cache:
            return self.cache[key]
        local = []  # (pipe, lane 或 None, 服务周期, 工作量与单位)
        calls, gaps, gm = [], [], Counter()
        if lane_var:
            align = self.params.get("vec_split_align", 1)
            if type(align) is not int or align < 1:
                raise ValueError("vec_split_align 必须为正整数")
            width = math.ceil(math.ceil(ctx[lane_var] / len(lane_ids)) / align) * align
            lanes = [
                (i, {**ctx, lane_var: min(width, ctx[lane_var] - pos * width)})
                for pos, i in enumerate(lane_ids)
                if pos * width < ctx[lane_var]
            ]
        else:
            lanes = [(lane_ids[0], ctx)]
        for stage in self.stages:
            body = self.dag[stage]["body"]
            for v in walk_control(body, ctx):
                if v.kind not in ("vec", "mmad", "move"):
                    gaps.append(
                        ("execution", stage, f"{v.kind} 的发射、依赖或额外服务待绑定")
                    )
                if v.kind == "mmad" and stage not in self.selected:
                    gaps.append(("M", stage, "未绑定该阶段的 MMAD"))
                if v.kind == "mmad" and stage in self.selected:
                    op = lower_mmad(v.node, v.context, self.resolver)
                    dtype = max((op.a_dtype, op.b_dtype), key=self.model.dtype_bytes)
                    service = Fraction(op.mac_ops) / rate(
                        self.model.cube_mac_per_cycle(dtype)
                    )
                    local.append(("M", None, service, op.mac_ops, "MAC"))
                if v.kind != "move":
                    continue
                src, dst = (v.node[k]["mem"] for k in ("src", "dst"))
                route = self.topology.route(src, dst)
                if stage not in self.selected:
                    gaps.append((route.pipe, stage, "未绑定该阶段的搬运"))
                    continue
                if route.pipe in ("MTE2_AIV", "MTE3"):
                    continue  # 下面按实际 AIV 分片重新展开
                op = lower_move(v.node, v.context, self.resolver)
                fraction = 1
                if (
                    (src, dst) == ("L0C", "UB")
                    and lane_var == self.params.get("vec_split_dim")
                    and lane_var
                    and len(lane_ids) == self.topology.aiv_per_aic
                ):
                    ratio = aiv_move_ratio(
                        v.node,
                        stage,
                        src,
                        dst,
                        self.hw,
                        self.params,
                        v.context,
                        src_dtype=op.src_dtype,
                        dst_dtype=op.dst_dtype,
                    )
                    if ratio < 1:
                        fraction = Fraction(
                            max(c[lane_var] for _, c in lanes), ctx[lane_var]
                        )
                self.move_cost(op, route, None, local, gm, gaps, stage, fraction)
            for lane, lane_ctx in lanes:
                lane_ctx = dict(lane_ctx, lane_index=lane)
                if lane_var:
                    lane_ctx["lane_size"] = lane_ctx[lane_var]
                for v in walk_control(body, lane_ctx):
                    if v.kind == "move":
                        route = self.topology.route(
                            v.node["src"]["mem"], v.node["dst"]["mem"]
                        )
                        if (
                            route.pipe in ("MTE2_AIV", "MTE3")
                            and stage in self.selected
                        ):
                            op = lower_move(v.node, v.context, self.resolver)
                            self.move_cost(op, route, lane, local, gm, gaps, stage)
                    if v.kind != "vec" or self.bound_only:
                        continue
                    name = v.node["name"]
                    if stage not in self.selected:
                        gaps.append(("VEC", name, f"未绑定阶段 {stage}"))
                        continue
                    info = {}
                    call_ctx = dict(v.context)
                    if lane_var:
                        call_ctx["lane_size"] = lane_ctx[lane_var]
                        if v.node.get("aiv_presplit"):
                            call_ctx[lane_var] = ctx[lane_var]
                    try:
                        cycles = self.vec_cost(stage, v.node, call_ctx, info)
                    except (
                        ValueError,
                        KeyError,
                        TypeError,
                        TimeoutError,
                        OSError,
                    ) as exc:
                        gaps.append(("VEC", name, str(exc)))
                        continue
                    local.append(("VEC", lane, cycles, 1, "call"))
                    calls.append((stage, name, lane, cycles, info))
        self.cache[key] = local, calls, gaps, gm
        return self.cache[key]

    def move_cost(self, op, route, lane, local, gm, gaps, stage, fraction=1):
        src, dst = route.source, route.destination
        if (
            op.explicit_cycles is not None
            or op.transform
            or op.fixpipe
            or op.gm_access
            or op.transfer.cost_scope == "heaviest_engine"
            or op.gm_strides
            or op.gm_region
            or op.gm_read_region
        ):
            gaps.append((route.pipe, stage, "显式时序、变换或 GM 协议须另绑定资源服务"))
            return
        tier = op.tier
        if src == "GM" and route.tiers and self.gm_reads == "fastest":
            tier = max(route.tiers, key=lambda pair: pair[1])[0]
        local_tier = (
            None
            if self.bound_only
            and tier == "HBM"
            and not route.tiers
            and "GM" in (src, dst)
            else tier
        )
        bandwidth = route.tier_bandwidth(
            local_tier, src_dtype=op.src_dtype, dst_dtype=op.dst_dtype
        )
        amount = Fraction(str(op.data_bytes))
        service = amount * fraction / rate(bandwidth)
        local.append((route.pipe, lane, service, amount, "B"))
        if src == "GM":
            gm["read"] += op.transfer.source_bytes
            if self.gm_reads == "declared" and tier == "HBM":
                gm["hbm_read"] += op.transfer.source_bytes
                gm[route.pipe, "read"] += op.transfer.source_bytes
        if dst == "GM":
            gm["write"] += op.transfer.destination_bytes
            if tier == "HBM":
                gm[route.pipe, "write"] += op.transfer.destination_bytes


def pipeline_rows(pipe_engines, loads, work, notes, call_counts):
    rows = {}
    for pipe, physical in pipe_engines.items():
        row = summary(loads[pipe], physical)
        row["work_unit"] = "MAC" if pipe == "M" else "call" if pipe == "VEC" else "B"
        row["heaviest_work"] = float(max(work[pipe].values(), default=0))
        row["missing"] = sorted(notes[pipe])
        status = "estimated" if pipe == "VEC" and call_counts else "service_bound"
        if notes[pipe]:
            status = "partial" if loads[pipe] else "unknown"
        elif not loads[pipe]:
            status = "unused"
        row["status"] = status
        row["covered_cycles"] = row["heaviest_cycles"]
        if status in ("partial", "unknown"):
            row["heaviest_cycles"] = None
        rows[pipe] = row
    return rows


def shared_rows(roof, native, topology, shared_io):
    shared = {}
    counts = {k: [v["read_bytes"], v["write_bytes"]] for k, v in roof["memory"].items()}
    if native and native.binding.get("via_l2"):
        entry = counts.setdefault("L2", [0, 0])
        entry[0] = max(entry[0], shared_io["read"])
        entry[1] = max(entry[1], shared_io["write"])
    if shared_io["hbm_read"]:
        entry = counts.setdefault("HBM", [0, 0])
        entry[0] = max(entry[0], shared_io["hbm_read"])
    for name, (read, write) in counts.items():
        service = topology.service(name)
        if service:
            cycles = math.ceil(
                read / rate(service.bandwidth)
                + write / rate(service.write_bandwidth or service.bandwidth)
            )
            shared[name] = dict(
                read_bytes=read,
                write_bytes=write,
                cycles=cycles,
                qualification=service.qualification,
            )
    return shared


def requirements(window, rows, shared, vector_elements):
    if not window:
        return None
    return dict(
        window_cycles=window,
        pipeline_work_per_cycle={
            p: r["heaviest_work"] / window
            for p, r in rows.items()
            if r["heaviest_work"]
        },
        pipeline_budget={
            p: dict(
                covered_cycles=r["covered_cycles"],
                remaining_cycles=window - r["covered_cycles"],
                status=r["status"],
            )
            for p, r in rows.items()
        },
        vector_elements_per_device_cycle={
            op: n / window for op, n in vector_elements.items()
        },
        shared={
            s: dict(
                read_B_per_cycle=r["read_bytes"] / window,
                write_B_per_cycle=r["write_bytes"] / window,
                fits=r["cycles"] <= window,
            )
            for s, r in shared.items()
        },
    )


def analyze(
    candidate,
    formula,
    outputs,
    hw,
    model,
    topology,
    roof,
    assume_cube,
    native_cache,
    *,
    bound_only=False,
    hbm=None,
):
    fields(
        candidate,
        {
            "name",
            "tile",
            "alignment",
            "owners",
            "lanes",
            "native",
            "lane_axis",
            "vec_peak",
            "transfers",
            "standard_cube",
            "dependency_cycles",
            "dependency_source",
        },
        {"name", "tile"},
    )
    if not isinstance(candidate["name"], str) or not candidate["name"]:
        raise ValueError("分核需要非空 name")
    if roof["unresolved_outputs"]:
        raise ValueError("有未解析的输出，不能验证整个 case 的分核")
    shapes = {bound.spec.shape for bound in outputs.values()}
    if len(shapes) != 1:
        raise ValueError("多个输出需要相同的分片域，异形输出须另绑定坐标关系")
    roots = [formula.values[name] for name in outputs]
    shape = shapes.pop()
    assignment = make_assignment(shape, candidate, topology)
    lane_ids = candidate.get("lanes", list(range(topology.aiv_per_aic)))
    if (
        not isinstance(lane_ids, list)
        or not lane_ids
        or any(type(n) is not int for n in lane_ids)
        or len(set(lane_ids)) != len(lane_ids)
    ):
        raise ValueError("lanes 需要不重复的实际 AIV lane 编号")
    for i in lane_ids:
        topology.validate_engine(EngineRef(0, "AIV", i))
    native = None
    if "native" in candidate:
        key = json.dumps(candidate["native"], sort_keys=True)
        if key not in native_cache:
            native_cache[key] = NativeCosts(
                candidate["native"], formula, hw, model, topology, bound_only=bound_only
            )
        native = native_cache[key]
        for a in native.axes:
            if a.get("lanes") and a["value"] not in outputs:
                raise ValueError("AIV 切分须绑定独立输出轴，跨 lane 归约需要显式合并")
    cube = candidate.get("standard_cube", assume_cube)
    if type(cube) is not bool or (assume_cube and not cube):
        raise ValueError("standard_cube 应与整机 Cube 假设一致")
    dependency = candidate.get("dependency_cycles", 0)
    if (
        type(dependency) is not int
        or dependency < 0
        or (dependency and not candidate.get("dependency_source"))
    ):
        raise ValueError("必经依赖链下界需要非负整数周期与依据")
    peaks, transfers = {}, candidate.get("transfers", [])
    if "vec_peak" in candidate and not bound_only:
        peak = candidate["vec_peak"]
        fields(peak, {"rates", "source"}, {"rates", "source"})
        if (
            not isinstance(peak["source"], str)
            or not peak["source"].strip()
            or not isinstance(peak["rates"], dict)
            or not peak["rates"]
            or peak["rates"].keys() - roof["vector_elements"].keys()
        ):
            raise ValueError("vec_peak 需要已证明的逐操作单 AIV 吞吐上界及来源")
        peaks = {op: rate(value) for op, value in peak["rates"].items()}
    axis = candidate.get("lane_axis")
    if axis is not None and (type(axis) is not int or not 0 <= axis < len(shape)):
        raise ValueError("lane_axis 必须是独立输出轴")
    if native and (transfers or peaks or axis is not None):
        raise ValueError("已有 native 绑定时，按该实现的 lane、VF、搬运统一计费")
    routes = []
    cold_routes = {}
    for move in transfers:
        fields(
            move, {"value", "src", "dst", "tier", "dst_dtype"}, {"value", "src", "dst"}
        )
        value = formula.values[move["value"]]
        route = topology.route(move["src"], move["dst"])
        if move.get("dst_dtype", value.spec.dtype) != value.spec.dtype:
            from accel_model.kernel.core.fixpipe import mode_for_dtypes

            if (
                route.pipe != "FIX"
                or mode_for_dtypes(value.spec.dtype, move["dst_dtype"]) is None
            ):
                raise ValueError("该路线没有声明的 dtype 转换")
        if any((v, r) == (value, route) for v, r, _ in routes):
            raise ValueError("同一值的同一物理搬运重复声明")
        tier = move.get("tier")
        if bound_only and tier == "HBM" and "GM" in (route.source, route.destination):
            cold_routes[value, route] = move.get("dst_dtype", value.spec.dtype)
            if not route.tiers:
                tier = None
        bw = route.tier_bandwidth(
            tier,
            src_dtype=value.spec.dtype,
            dst_dtype=move.get("dst_dtype", value.spec.dtype),
        )
        if route.tiers and "tier" not in move:
            bw = max([bw, *(b for _, b in route.tiers)])
        routes.append((value, route, rate(bw)))
    engines = topology.engines()
    pipe_engines = {
        p: [
            e
            for e in engines
            if e.kind == ("AIV" if p in ("VEC", "MTE3", "MTE2_AIV") else "AIC")
        ]
        for p in hw["pipelines"]
    }
    loads, work = defaultdict(Counter), defaultdict(Counter)
    notes = defaultdict(set)
    call_counts, call_time, sources = Counter(), defaultdict(Counter), {}
    shared_io = Counter()
    formula_m = Counter()
    vec_bound = Counter()
    for core in assignment.cores:
        aic = EngineRef(core.core_id, "AIC")
        by_value = defaultdict(set)
        by_lane = defaultdict(lambda: defaultdict(set))
        for task in core.tasks:
            regions = projection(roots, task["box"])
            for value, parts in regions.items():
                by_value[value].update(parts)
            if native is None:
                if routes or peaks:
                    for lane, piece in lane_boxes(task["box"], axis, lane_ids):
                        for value, parts in projection(roots, piece).items():
                            by_lane[lane][value].update(parts)
                continue
            for a in native.axes:
                if a.get("lanes") and len(lane_ids) > 1:
                    for _, piece in lane_boxes(task["box"], a["axis"], lane_ids):
                        projection(roots, piece)
            for ctx, lane_var in native.invocations(regions):
                ctx["owner"] = core.core_id
                local, calls, gaps, gm = native.invocation_costs(
                    ctx, lane_var, lane_ids
                )
                shared_io.update(gm)
                for pipe, lane, cycles, amount, unit in local:
                    instance = (
                        aic if lane is None else EngineRef(core.core_id, "AIV", lane)
                    )
                    loads[pipe][instance] += cycles
                    work[pipe][instance] += amount
                for stage, name, lane, cycles, info in calls:
                    label = f"{stage}/{name}"
                    call_counts[label] += 1
                    call_time[label][EngineRef(core.core_id, "AIV", lane)] += cycles
                    sources.setdefault(label, {})[json.dumps(info, sort_keys=True)] = (
                        info
                    )
                for pipe, name, reason in gaps:
                    notes[pipe].add(f"{name}: {reason}")
        for value, parts in by_value.items():
            if value.op == "contraction" and cube:
                macs = union_size(parts) * (value.work // math.prod(value.spec.shape))
                dtype = max(
                    (p.spec.dtype for p in value.parents), key=model.dtype_bytes
                )
                formula_m[aic] += Fraction(macs) / rate(model.cube_mac_per_cycle(dtype))
                if native is None:
                    work["M"][aic] += macs
        for lane, lane_values in by_lane.items():
            per_op = Counter()
            for value, parts in lane_values.items():
                if value.op in peaks:
                    elements = union_size(parts) * (
                        value.work // math.prod(value.spec.shape)
                    )
                    per_op[value.op] += elements / peaks[value.op]
            vec_bound[EngineRef(core.core_id, "AIV", lane)] = max(
                per_op.values(), default=0
            )
        for value, route, bw in routes:
            locations = (
                [(aic, by_value)]
                if route.pipe not in ("MTE3", "MTE2_AIV")
                else [
                    (EngineRef(core.core_id, "AIV", i), values)
                    for i, values in by_lane.items()
                ]
            )
            for engine, values in locations:
                nbytes = union_size(values[value]) * Fraction(
                    str(model.dtype_bytes(value.spec.dtype))
                )
                loads[route.pipe][engine] += nbytes / bw
                work[route.pipe][engine] += nbytes
                if (value, route) in cold_routes:
                    direction = "read" if route.source == "GM" else "write"
                    dtype = (
                        value.spec.dtype
                        if direction == "read"
                        else cold_routes[value, route]
                    )
                    shared_io[route.pipe, direction] += union_size(
                        values[value]
                    ) * Fraction(str(model.dtype_bytes(dtype)))

    if native is None:
        for pipe in pipe_engines:
            if pipe not in ("M", "VEC") and not any(
                route.pipe == pipe for _, route, _ in routes
            ):
                notes[pipe].add("片上搬运路线与必经流量待绑定")
    for e, demand in formula_m.items():
        if native and loads["M"][e] < demand:
            notes["M"].add("已展开的 MMAD 服务未覆盖该核的标准收缩")
        loads["M"][e] = max(demand, loads["M"][e])
    if roof["standard_cube"]["terms"] and not (cube or loads["M"]):
        notes["M"].add("标准收缩的执行资源待确认")
    ops = set(roof["vector_elements"])
    covered = set(native.binding.get("covers", ())) if native else set()
    if covered - ops:
        raise ValueError(f"covers 含公式外的向量操作 {sorted(covered - ops)}")
    if ops - covered - peaks.keys():
        notes["VEC"].add(f"待绑定公式操作 {sorted(ops - covered - peaks.keys())}")
    if ops and not call_counts and not peaks:
        notes["VEC"].add("缺少该分片的 VF 周期")
    if peaks:
        loads["VEC"] = Counter({e: cycles for e, cycles in vec_bound.items() if cycles})

    rows = pipeline_rows(pipe_engines, loads, work, notes, call_counts)
    if bound_only:
        local = {
            pipe: float(max(instances.values()))
            for pipe, instances in loads.items()
            if instances and pipe != "VEC"
        }
        baseline = roof["memory"].get("HBM", {})
        traffic = [
            max(
                baseline.get(d + "_bytes", 0),
                sum(shared_io[p, d] for p in pipe_engines),
            )
            for d in ("read", "write")
        ]
        groups = group_roofline(
            local,
            {k: float(v) for k, v in shared_io.items() if isinstance(k, tuple)},
            *(float(v) for v in traffic),
            hbm,
        )
        terms = [
            roof["service_floor"],
            dependency,
            *(max(ws.values()) for ws in loads.values() if ws),
        ]
        if hbm:
            terms.extend(n / bw for n, bw in zip(traffic, hbm))
        floor = max(terms)
        return dict(
            name=candidate["name"],
            status="evaluated",
            scope="chosen_partition",
            groups=groups,
            service_floor=floor,
            lower_bound_cycles=math.ceil(floor),
            vec_timing="excluded",
            heaviest_instances={
                p: row["heaviest_instances"] for p, row in rows.items() if p in local
            },
            missing={
                p: sorted(gaps) for p, gaps in notes.items() if gaps and p != "VEC"
            },
            dependency_cycles=dependency,
            dependency_source=candidate.get("dependency_source"),
        )
    shared = shared_rows(roof, native, topology, shared_io)
    strict = {p: r["covered_cycles"] for p, r in rows.items() if p != "VEC"}
    if peaks:
        strict["VEC"] = math.ceil(max(vec_bound.values(), default=0))
    strict.update({s: r["cycles"] for s, r in shared.items()})
    if dependency:
        strict["dependency"] = dependency
    bound = max([roof["lower_bound_cycles"], *strict.values()])
    comparisons = (
        dict(strict, VEC=rows["VEC"]["covered_cycles"]) if "VEC" in rows else strict
    )
    target = max([bound, *comparisons.values()])
    m = rows.get("M", {}).get("heaviest_cycles")
    vec = rows.get("VEC", {})
    valid_m = m is not None and m > 0
    known_vec = vec.get("covered_cycles", 0)
    actual_vec = vec.get("heaviest_cycles") if call_counts or not ops else None
    critical_lane = vec.get("heaviest_instances", [])
    # 对应同一最重 lane 的组成；各 VF 的独立最大值不能相加。
    lane = next(
        (e for e in engines if critical_lane and e.key == critical_lane[0]), None
    )
    coverage = {
        name: dict(
            device_calls=count,
            cycles_on_heaviest_aiv=float(call_time[name][lane]),
            cost_sources=list(sources[name].values()),
        )
        for name, count in sorted(call_counts.items())
    }
    return dict(
        name=candidate["name"],
        status="evaluated",
        tile=candidate["tile"],
        tiles_by_group={
            core.core_id: [t.task_id for t in core.tasks] for core in assignment.cores
        },
        pipelines=rows,
        shared=shared,
        standard_cube=cube,
        dependency_source=candidate.get("dependency_source"),
        partition_lower_bound_cycles=bound,
        candidate_window_cycles=target,
        candidate_bottlenecks=[
            p for p, cycles in comparisons.items() if cycles == target and target
        ],
        remaining_m_cycles=m - actual_vec
        if valid_m and actual_vec is not None
        else None,
        m_budget_after_covered_vec=m - known_vec if valid_m else None,
        vf_coverage=dict(
            calls=coverage,
            missing=sorted(notes["VEC"]),
            formula_ops=sorted(covered),
            peak_source=candidate.get("vec_peak", {}).get("source"),
            source_operator=native.binding["operator"] if native else None,
            condition=native.binding["condition"] if native else None,
        ),
        gm_policy=dict(
            read_tier=native.gm_reads,
            via_l2=native.binding.get("via_l2", False),
            native_read_bytes=shared_io["read"],
            native_write_bytes=shared_io["write"],
        )
        if native
        else None,
        saturation=dict(
            at_m=requirements(m, rows, shared, roof["vector_elements"]),
            at_candidate=requirements(target, rows, shared, roof["vector_elements"]),
            over_m=[p for p, t in comparisons.items() if valid_m and t > m],
            unpriced=sorted(p for p, gaps in notes.items() if gaps),
            missing={p: sorted(gaps) for p, gaps in notes.items() if gaps},
            timing="必要平均吞吐；tile 就绪、在途容量、启动和排空需同一排程验证",
        ),
    )


def analyze_partitions(
    candidates,
    formula,
    outputs,
    hw,
    model,
    topology,
    roof,
    assume_cube,
    *,
    bound_only=False,
    hbm=None,
):
    if not isinstance(candidates, list):
        raise ValueError("partitions 应为候选列表")
    reports, cache = [], {}
    for c in candidates:
        try:
            result = analyze(
                c,
                formula,
                outputs,
                hw,
                model,
                topology,
                roof,
                assume_cube,
                cache,
                bound_only=bound_only,
                hbm=hbm,
            )
        except (
            ValueError,
            KeyError,
            TypeError,
            IndexError,
            OSError,
            ArithmeticError,
        ) as exc:
            result = dict(
                name=c.get("name") if isinstance(c, dict) else None,
                status="rejected",
                reason=str(exc),
            )
        reports.append(result)
    return reports
