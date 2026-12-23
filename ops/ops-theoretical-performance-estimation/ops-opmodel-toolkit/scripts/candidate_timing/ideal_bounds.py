# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""有限批次的依赖下界、理想资源排程、流水排空和分片规约。"""

from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction
from graphlib import TopologicalSorter
from heapq import heappop, heappush
from itertools import product
import math

from accel_model.kernel.resources.topology import EngineRef


def duration(value):
    if (
        not isinstance(value, (int, float, Fraction))
        or isinstance(value, bool)
        or value < 0
    ):
        raise ValueError("周期须为有限非负数")
    return Fraction(str(value))


def number(value):
    return int(value) if int(value) == value else float(value)


@dataclass
class Event:
    name: str
    pipe: str
    resource: str
    after: tuple
    release: Fraction
    latency: Fraction | None
    service: Fraction | None
    floor: Fraction
    service_floor: Fraction
    category: str
    group: int
    vf: str | None
    amount: int | None
    direction: str | None


class Graph:
    def __init__(self, hardware, topology, catalog, *, bound_only=False, hbm=None):
        self.hardware = hardware
        self.topology = topology
        self.catalog = catalog
        self.bound_only = bound_only
        self.hbm = hbm
        self.events = {}
        self.missing = {}
        self.split_reductions = []

    def add(self, raw):
        allowed = {
            "id",
            "pipe",
            "group",
            "lane",
            "after",
            "release",
            "cycles",
            "predicted_cycles",
            "vf",
            "bytes",
            "direction",
            "route",
            "tier",
            "service_cycles",
            "missing",
        }
        if not isinstance(raw, dict) or raw.keys() - allowed:
            raise ValueError("有限事件含未知字段")
        name, pipe = raw["id"], raw.get("pipe")
        if not isinstance(name, str) or not name or name in self.events:
            raise ValueError(f"重复或无效的有限事件 {name!r}")
        after = raw.get("after", [])
        if not isinstance(after, (list, tuple)) or not all(
            isinstance(p, str) for p in after
        ):
            raise ValueError(f"{name} 的 after 需要事件名列表")
        if len(set(after)) != len(after):
            raise ValueError(f"{name} 的 after 重复")
        group, lane = raw.get("group", 0), raw.get("lane", 0)
        direction = raw.get("direction")
        if direction not in (None, "read", "write"):
            raise ValueError("direction 需要 read 或 write")
        route = self.topology.route(*raw["route"]) if "route" in raw else None
        if route:
            if pipe and pipe != route.pipe:
                raise ValueError("搬运路由与 pipe 不符")
            pipe = route.pipe
        shared = self.topology.service(pipe)
        if type(group) is not int or not 0 <= group < self.topology.groups:
            raise ValueError("事件核组超出硬件范围")
        shared_event = shared is not None or self.bound_only and pipe == "HBM"
        if shared_event:
            if lane or not direction:
                raise ValueError("共享服务事件需要方向，物理服务按整机计一次")
            resource = f"HBM/{direction}" if self.bound_only and pipe == "HBM" else pipe
        elif pipe:
            if pipe not in self.hardware["pipelines"]:
                raise ValueError(f"未知物理流水 {pipe}")
            kind = "AIV" if pipe in ("VEC", "MTE3", "MTE2_AIV") else "AIC"
            owner = self.topology.validate_engine(EngineRef(group, kind, lane))
            resource = f"{pipe}/{owner.key}"
        else:
            resource = ""
        methods = raw.keys() & {"cycles", "predicted_cycles", "vf", "bytes", "missing"}
        if len(methods) != 1:
            raise ValueError(f"{name} 需要唯一的计费方式")
        vf, amount = None, raw.get("bytes")
        if self.bound_only and pipe == "VEC":
            latency = 0
        elif "vf" in methods:
            if pipe != "VEC":
                raise ValueError("VF 须放在物理 AIV 的 VEC 上")
            vf, latency = self.catalog.price(raw["vf"])
            if latency is None:
                self.missing[name] = self.catalog.rows[vf]["reason"]
        elif "missing" in methods:
            self.missing[name] = str(raw["missing"])
            latency = None
        elif "bytes" in methods:
            if type(amount) is not int or amount < 0 or not (route or shared_event):
                raise ValueError("字节计费需要非负整数及实际路由或共享服务")
            if self.bound_only and pipe == "HBM":
                bw = self.hbm[0 if direction == "read" else 1] if self.hbm else None
            elif shared:
                bw = (
                    shared.bandwidth
                    if direction == "read"
                    else shared.write_bandwidth or shared.bandwidth
                )
            else:
                bw = route.tier_bandwidth(raw.get("tier"))
            latency = amount / Fraction(str(bw)) if bw else None
            if bw is None:
                self.missing[name] = "硬件表缺少 HBM 费率"
        else:
            latency = duration(raw[next(iter(methods))])
        service = (
            duration(raw["service_cycles"])
            if "service_cycles" in raw
            else latency
            if resource
            else 0
        )
        if self.bound_only and pipe == "VEC":
            service = 0
        elif (
            self.bound_only
            and pipe == "HBM"
            and amount is not None
            and latency is not None
        ):
            service = max(
                service, latency
            )  # 指令可提前再发射，字节仍占足整机总线服务。
        if service is not None and (
            not resource and service or latency is not None and service > latency
        ):
            raise ValueError("独占服务须位于事件开始至数据就绪之间")
        predicted = latency is None or bool(
            methods & {"vf", "predicted_cycles", "missing"}
        )
        if self.bound_only and "predicted_cycles" in methods and pipe != "VEC":
            self.missing[name] = "条件预测尚无必要服务下界"
        category = (
            "vec"
            if pipe == "VEC"
            else "compute"
            if pipe == "M"
            else "transfer"
            if pipe
            else "wait"
        )
        self.events[name] = Event(
            name,
            pipe,
            resource,
            tuple(after),
            duration(raw.get("release", 0)),
            latency,
            service,
            0 if predicted else latency,
            0 if predicted else service,
            category,
            group,
            vf,
            amount,
            direction,
        )
        return name

    def order(self, commits, steady):
        events = self.events
        if any(
            parent not in events for event in events.values() for parent in event.after
        ):
            raise ValueError("有限图的前驱事件不存在")
        for event in events.values():
            for name in event.after:
                parent = events[name]
                if (
                    event.pipe == parent.pipe == "VEC"
                    and event.resource != parent.resource
                ):
                    raise ValueError("跨 AIV 的部分结果需要显式搬运及目标侧到达事件")
        if not isinstance(steady, list) or any(n not in events for n in steady):
            raise ValueError("稳态边界需要已声明的事件")
        sinks = set()
        for names in commits.values():
            if (
                not isinstance(names, list)
                or not names
                or any(n not in events for n in names)
            ):
                raise ValueError("每个输出需要有效的提交事件列表")
            sinks.update(names)
        order = tuple(
            TopologicalSorter({n: e.after for n, e in events.items()}).static_order()
        )
        live = set(sinks)
        for n in reversed(order):
            if n in live:
                live.update(events[n].after)
        if live != events.keys():
            raise ValueError("有限图含未通向任何必需输出的事件")
        return order


def edge_credit(jobs, side, horizon):
    """时长 t 的首窗或尾窗内最多能覆盖已满足该端就绪条件的服务。"""
    common = min(job[side] for job in jobs)
    if horizon is None or horizon <= common:
        return common, common, common
    at = Counter()
    for job in jobs:
        if job[side] <= horizon:
            at[job[side]] += job[1]
    covered, best, cut = 0, common, common
    for time, service in sorted(at.items()):
        if time - covered > best:
            best, cut = time - covered, time
        covered += service
    return best, cut, common


def ramp_parameters(raw, *, head):
    allowed = {"fixed_cycles", "window_cycles", "service_cycles", "multiplier"}
    if head:
        allowed.add("read_pattern")
    if not isinstance(raw, dict) or raw.keys() - allowed:
        raise ValueError("梯形首尾参数含未知字段")
    fixed = duration(raw.get("fixed_cycles", 0))
    if "service_cycles" in raw:
        services = raw["service_cycles"]
        if "window_cycles" in raw or not isinstance(services, dict) or not services:
            raise ValueError(
                "同一窗口使用 window_cycles 或非空的 service_cycles 服务表"
            )
        window = max(fixed, max(duration(v) for v in services.values()))
    else:
        window = duration(raw.get("window_cycles", fixed))
        if window < fixed:
            raise ValueError("首尾窗口必须包含本端的固定等待或提交")
    pattern = raw.get("read_pattern", "unspecified")
    multipliers = {
        "unspecified": 1,
        "dense": Fraction(11, 10),
        "sparse": Fraction(27, 20),
    }
    if not isinstance(pattern, str) or pattern not in multipliers:
        raise ValueError("首批 read_pattern 可选 dense、sparse 或 unspecified")
    multiplier = duration(raw.get("multiplier", multipliers[pattern]))
    if not multiplier:
        raise ValueError("梯形损失倍数必须为正")
    return fixed, window, multiplier


def trapezoid_reference(config, services, lower_bound, clock):
    """同一资源的首升、尾降按吞吐曲线的面积计费，固定等待和末次提交各计一次。"""
    if not isinstance(config, dict) or config.keys() - {"resource", "head", "tail"}:
        raise ValueError("trapezoid 需要 resource 和可选的 head、tail")
    resource = config.get("resource")
    if (
        not isinstance(resource, str)
        or not resource
        or not ({"head", "tail"} & config.keys())
    ):
        raise ValueError("梯形参考需要一个已计价资源和至少一端的窗口")
    ends = {
        side: ramp_parameters(config.get(side, {}), head=side == "head")
        for side in ("head", "tail")
    }
    work = services.get(resource)
    if not work:
        return dict(
            status="unavailable",
            resource=resource,
            reason="该口径没有此资源的正服务周期",
        )
    work = duration(work)
    ramps = {
        side: (window - fixed) * multiplier
        for side, (fixed, window, multiplier) in ends.items()
    }
    ramp_sum = sum(ramps.values())
    fixed_sum = sum(fixed for fixed, _, _ in ends.values())
    if 2 * work >= ramp_sum:
        profile, peak, credit_ratio = "trapezoid", 1, Fraction(1, 2)
        plateau = work - ramp_sum / 2
        curve_cycles = math.ceil(fixed_sum + work + ramp_sum / 2)
    else:
        # 首尾相遇时保留两端斜率，峰高 p 满足 (上升宽度 + 下降宽度) × p² / 2 = 工作量。
        profile, plateau = "triangle", 0
        credit_ratio = work / ramp_sum
        peak = math.sqrt(2 * credit_ratio)
        # 总时间为 fixed_sum + sqrt(2*work*ramp_sum)。在整数边界用有理数精确比较。
        square = 2 * work * ramp_sum
        boundary = math.ceil(fixed_sum) + math.isqrt(
            square.numerator // square.denominator
        )
        curve_cycles = boundary + ((boundary - fixed_sum) ** 2 < square)
    edges = {}
    for side, (fixed, window, multiplier) in ends.items():
        span = fixed + ramps[side] * peak
        credit = ramps[side] * credit_ratio
        edges[side] = dict(
            fixed_cycles=number(fixed),
            base_window_cycles=number(window),
            multiplier=number(multiplier),
            window_cycles=number(span),
            covered_cycles=number(credit),
            loss_cycles=number(span - credit),
        )
    reference = max(lower_bound, curve_cycles)
    return dict(
        status="evaluated",
        resource=resource,
        profile=profile,
        peak_fraction=float(peak),
        service_cycles=number(work),
        plateau_cycles=number(plateau),
        **edges,
        curve_cycles=curve_cycles,
        reference_cycles=reference,
        reference_us=float(reference / (1000 * clock)),
    )


def add_trapezoid(report, config, services, clock):
    if "trapezoid" in config:
        try:
            report["trapezoid"] = trapezoid_reference(
                config["trapezoid"], services, report["lower_bound_cycles"], clock
            )
        except ValueError as exc:
            report["trapezoid"] = dict(status="rejected", reason=str(exc))


def edge_windows(events, order, borders, base, commits):
    """只收紧首尾。中间没有队列、发射序或资源前驱产生的等待。"""
    heads, tails = {}, defaultdict(int)
    for name in order:
        event = events[name]
        heads[name] = max((heads[p] + events[p].floor for p in event.after), default=0)
        heads[name] = max(heads[name], event.release)
    work = defaultdict(list)
    for name in reversed(order):
        event = events[name]
        finish = tails[name] + event.floor
        for parent in event.after:
            tails[parent] = max(tails[parent], finish)
        if event.service_floor:
            work[event.resource].append(
                (heads[name], event.service_floor, finish - event.service_floor)
            )

    if not isinstance(borders, dict) or borders.keys() - {"first", "last"}:
        raise ValueError("edges 仅接受 first 和 last 两个事件集合")
    for names in borders.values():
        if (
            not isinstance(names, list)
            or not names
            or any(n not in events for n in names)
        ):
            raise ValueError("首尾锚点需要非空的已声明事件列表")
    first = min((heads[n] for n in borders.get("first", ())), default=None)
    last = max((tails[n] for n in borders.get("last", ())), default=None)
    demand = {r: sum(w for _, w, _ in jobs) for r, jobs in work.items()}
    steady = max([base, *demand.values()])
    warm = total = steady
    witness = None
    for resource, jobs in work.items():
        head, start, common_head = edge_credit(jobs, 0, first)
        tail, end, common_tail = edge_credit(jobs, 2, last)
        w = demand[resource]
        warm = max(warm, w + head)
        if start + end <= steady:
            extra = head + tail
        else:
            # 两个扫描窗口可能相交。一端只取所有工作共有的前驱或后缀，仍可相加。
            extra = max(head + common_tail, common_head + tail)
        if w + extra > total:
            total, witness = w + extra, resource
    # 还须等独立输出的最早可能提交。即使该支路只有通知和传播，也可超过资源窗。
    output_ready = max(
        heads[n] + events[n].floor for ids in commits.values() for n in ids
    )
    if output_ready > total:
        total, witness = output_ready, "output_commit"
    return dict(
        steady_cycles=number(steady),
        head_cycles=number(warm - steady),
        tail_cycles=number(total - warm),
        lower_bound_cycles=math.ceil(total),
        steady_resources=sorted(r for r, w in demand.items() if w == steady),
        edge_resource=witness,
    ), demand


def edge_roofline(config, outputs, hw, topology, roof, hbm, base, group_roofline):
    """显式事件声明必要的物理实例、搬运粒度和必经依赖；同一输出的提交覆盖分别核验。"""
    graph = Graph(hw, topology, None, bound_only=True, hbm=hbm)
    traffic, issued, commit_bytes = Counter(), Counter(), {}
    if not isinstance(config["events"], list):
        raise ValueError("events 需要有限事件列表")
    for data in config["events"]:
        if not isinstance(data, dict):
            raise ValueError("有限事件须为映射")
        raw = dict(data)
        if "hbm_bytes" in raw:
            # 一条冷 DMA 同时占端口和 HBM，共同就绪后用较晚的完成时刻。
            amount = raw.pop("hbm_bytes")
            route = topology.route(*raw["route"])
            if "GM" not in (route.source, route.destination):
                raise ValueError("hbm_bytes 只用于带 GM 端点的冷搬运")
            direction = "read" if route.source == "GM" else "write"
            name = raw["id"]
            if raw.get("tier") == "HBM" and not route.tiers:
                del raw["tier"]
            local = graph.add(dict(raw, id=name + "/port"))
            bus = graph.add(
                dict(
                    id=name + "/hbm",
                    pipe="HBM",
                    direction=direction,
                    bytes=amount,
                    after=raw.get("after", []),
                    release=raw.get("release", 0),
                )
            )
            graph.add(dict(id=name, cycles=0, after=[local, bus]))
            issued[route.pipe, direction] += amount
            commit_bytes[name] = ("HBM", direction, amount)
            traffic["HBM", direction] += amount
        else:
            name = graph.add(raw)
            event = graph.events[name]
            if event.direction and event.amount is not None:
                traffic[event.pipe, event.direction] += event.amount
                commit_bytes[name] = (event.pipe, event.direction, event.amount)

    commits = config.get("commits")
    if not isinstance(commits, dict) or commits.keys() != outputs.keys():
        raise ValueError("commits 须覆盖全部必需输出")
    order = graph.order(commits, config.get("steady", []))
    claimed = set()
    output_gaps = {}
    for name, boundary in outputs.items():
        if not boundary.nbytes or not (
            topology.service(boundary.location) or boundary.location == "HBM"
        ):
            continue
        ids = commits[name]
        if len(set(ids)) != len(ids) or claimed.intersection(ids):
            raise ValueError("独立输出重复绑定同一写提交")
        claimed.update(ids)
        writes = [commit_bytes.get(i) for i in ids]
        if (
            any(not item or item[:2] != (boundary.location, "write") for item in writes)
            or sum(item[2] for item in writes) != boundary.nbytes
        ):
            output_gaps[name] = (
                f"输出需要向 {boundary.location} 提交 {boundary.nbytes} 字节"
            )
    if output_gaps:
        return dict(
            status="partial", missing=output_gaps, reason="输出边界不匹配，采用独立下界"
        )
    for location, row in roof["memory"].items():
        if (topology.service(location) or location == "HBM") and traffic[
            location, "read"
        ] < row["read_bytes"]:
            graph.missing[location] = (
                f"必读 {row['read_bytes']} 字节，图内已覆盖 {traffic[location, 'read']}"
            )
    window, demand = edge_windows(
        graph.events, order, config.get("edges", {}), base, commits
    )
    local = {}
    for resource, cycles in demand.items():
        pipe = resource.split("/", 1)[0]
        if pipe in hw["pipelines"]:
            local[pipe] = max(local.get(pipe, 0), number(cycles))
    boundary = roof["memory"].get("HBM", {})
    counts = [
        max(traffic["HBM", direction], boundary.get(direction + "_bytes", 0))
        for direction in ("read", "write")
    ]
    report = dict(
        **window,
        scope="chosen_event_graph",
        status="partial" if graph.missing else "evaluated",
        groups=group_roofline(local, issued, *counts, hbm),
        vec_timing="excluded",
        missing=graph.missing,
        event_count=len(config["events"]),
    )
    add_trapezoid(report, config, demand, Fraction(str(hw["clock_ghz"])))
    return report


def resource_bound(events, order):
    """时间窗内同一独占资源的必经服务。整段命令延迟与发射占用可分别声明。"""
    heads, tails, work = {}, defaultdict(int), defaultdict(list)
    critical = 0
    for name in order:
        event = events[name]
        heads[name] = max(
            [event.release, *(heads[p] + events[p].floor for p in event.after)]
        )
        critical = max(critical, heads[name] + event.floor)
    for name in reversed(order):
        event = events[name]
        tail = event.floor + tails[name]
        for parent in event.after:
            tails[parent] = max(tails[parent], tail)
        if event.resource and event.service_floor:
            work[event.resource].append(
                (heads[name], event.service_floor, tail - event.service_floor)
            )
    best, witness = critical, {"kind": "dependency", "cycles": number(critical)}
    for resource, tasks in work.items():
        tasks.sort(key=lambda item: -item[2])
        releases = sorted({h for h, _, _ in tasks})
        # 每一条均为有效切面。大图取至多 64 个分位点，控制计算量。
        if len(releases) > 64:
            releases = [releases[i * (len(releases) - 1) // 63] for i in range(64)]
        for threshold in releases:
            demand = 0
            for head, service, drain in tasks:
                if head >= threshold:
                    demand += service
                    value = threshold + demand + drain
                    if value > best:
                        best = value
                        witness = dict(
                            kind="resource_window",
                            resource=resource,
                            head=number(threshold),
                            service=number(demand),
                            drain=number(drain),
                            cycles=number(value),
                        )
    return best, witness


def schedule(events, order):
    """就绪列表排程。释放时刻和物理服务结束共同决定可发射时间。"""
    children = defaultdict(list)
    pending, heap, starts, finishes, free = {}, [], {}, {}, defaultdict(int)
    previous, last = {}, {}
    index = {name: i for i, name in enumerate(order)}
    for name in order:
        event = events[name]
        pending[name] = len(event.after)
        for parent in event.after:
            children[parent].append(name)
        if not event.after:
            heappush(heap, (event.release, index[name], name))
    while heap:
        time, tie, name = heappop(heap)
        event = events[name]
        if event.resource and free[event.resource] > time:
            heappush(heap, (free[event.resource], tie, name))
            continue
        starts[name], finishes[name] = time, time + event.latency
        if event.resource:
            previous[name] = last.get(event.resource)
            last[event.resource] = name
            free[event.resource] = time + event.service
        for child in children[name]:
            pending[child] -= 1
            if not pending[child]:
                item = events[child]
                ready = max([item.release, *(finishes[p] for p in item.after)])
                heappush(heap, (ready, index[child], child))
    return starts, finishes, previous


def reduction_paths(events, order, declarations):
    """只追踪明确为同一输出生成独立部分结果的分支及其合并路径。"""
    if not isinstance(declarations, list):
        raise ValueError("split_reductions 需要规约列表")
    rank = {name: i for i, name in enumerate(order)} if declarations else {}
    paths = []
    merges = set()
    for declaration in declarations:
        if not isinstance(declaration, dict) or declaration.keys() != {
            "axis",
            "partials",
            "merge",
        }:
            raise ValueError("分片规约需要 axis、partials 和 merge")
        axis, partials, merge = (declaration[k] for k in ("axis", "partials", "merge"))
        if not ((isinstance(axis, str) and axis.strip()) or type(axis) is int):
            raise ValueError("需要分片的规约轴")
        if (
            not isinstance(merge, str)
            or merge not in events
            or merge in merges
            or not isinstance(partials, list)
            or len(partials) < 2
            or any(
                not isinstance(p, str) or p not in events or p == merge
                for p in partials
            )
            or len(set(partials)) != len(partials)
        ):
            raise ValueError("分片规约需要不同的部分结果和唯一的最终合并")
        merges.add(merge)
        ancestors, stack = set(), [merge]
        while stack:
            name = stack.pop()
            if name not in ancestors:
                ancestors.add(name)
                stack.extend(events[name].after)
        leaves = set(partials)
        if not leaves <= ancestors:
            raise ValueError("最终合并必须依赖所有部分结果")
        reached = set()
        for name in sorted(ancestors, key=rank.__getitem__):
            follows_partial = any(parent in reached for parent in events[name].after)
            if name in leaves and follows_partial:
                raise ValueError("部分结果之间必须相互独立")
            if name in leaves or follows_partial:
                reached.add(name)
        paths.append((declaration, reached - leaves))
    return paths


def reduction_tail(events, starts, finishes, previous, commits, paths, end):
    """固定同一资源顺序，只移去末份部分结果就绪后发生的合并工作，求交付时间差。"""
    if not paths:
        return dict(tail_cycles=0, split_reductions=[])
    cuts, rows = {}, []
    for declaration, work in paths:
        cut = max(finishes[p] for p in declaration["partials"])
        rows.append(
            dict(
                axis=declaration["axis"],
                merge=declaration["merge"],
                partials=len(declaration["partials"]),
                partials_ready_cycles=number(cut),
                merge_done_cycles=number(finishes[declaration["merge"]]),
            )
        )
        for name in work:
            cuts[name] = min(cuts.get(name, cut), cut)
    done, accepted = {}, {}
    # 排程的发射顺序同时满足数据前驱和实际独占资源前驱，平行分支可继续遮住合并。
    for name, start in starts.items():
        event = events[name]
        ready = max(
            [
                event.release,
                *(done[p] for p in event.after),
                accepted.get(previous.get(name), 0),
            ]
        )
        latency, service = event.latency, event.service
        if name in cuts:
            before_last_partial = max(0, cuts[name] - start)
            latency = min(latency, before_last_partial)
            service = min(service, before_last_partial)
        done[name], accepted[name] = ready + latency, ready + service
    baseline = max(done[n] for names in commits.values() for n in names)
    return dict(tail_cycles=number(end - baseline), split_reductions=rows)


def tail_report(events, starts, finishes, previous, commits, steady, paths=()):
    output_times = {}
    for name, names in commits.items():
        output_times[name] = max(finishes[n] for n in names)
    output = max(output_times, key=output_times.get)
    end = output_times[output]
    anchor = max((finishes[n] for n in steady), default=None)
    cut = anchor or 0
    totals = Counter(vec=0, transfer=0, compute=0, wait=0)
    intervals = []

    def segment(name, kind, start, finish, via):
        start = max(start, cut)
        if finish > start:
            event = events[name]
            totals[kind] += finish - start
            intervals.append(
                dict(
                    event=name,
                    kind=kind,
                    resource=event.resource,
                    vf=event.vf,
                    via=via,
                    start=number(start),
                    finish=number(finish),
                )
            )

    name = max(commits[output], key=finishes.get)
    through, via = end, "output"
    while name is not None and through > cut:
        event = events[name]
        segment(name, event.category, starts[name], through, via)
        parent = max(event.after, key=finishes.get, default=None)
        ready = max(event.release, finishes[parent] if parent else 0)
        blocker = previous.get(name)
        if starts[name] > ready and blocker is not None:
            # 上一条命令只占到其 service 结束。把排队归到真实的阻塞工作。
            name, through, via = blocker, starts[name], "resource"
            continue
        segment(name, "wait", ready, starts[name], "release")
        if parent is None or finishes[parent] < ready:
            segment(name, "wait", 0, ready, "release")
            break
        name, through, via = parent, finishes[parent], "dependency"
    demand = defaultdict(Counter)
    for name, event in events.items():
        if event.resource:
            demand[event.pipe][event.resource] += event.service
    return dict(
        commit_cycles=number(end),
        output_commit_cycles={n: number(t) for n, t in output_times.items()},
        critical_output=output,
        steady_end_cycles=None if anchor is None else number(anchor),
        pipeline_drain_cycles=None if anchor is None else number(end - cut),
        **reduction_tail(events, starts, finishes, previous, commits, paths, end),
        critical_segments=list(reversed(intervals)),
        critical_cycles={k: number(v) for k, v in totals.items()},
        heaviest_service_cycles={p: number(max(d.values())) for p, d in demand.items()},
    )


def hbm_groups(config, hw, roof, topology):
    """固定同一连续冷读字节集合，按完整命令尽量均分，逐资源合并实际工作比例。"""
    from accel_model.kernel.core.hardware_transfer_profile import (
        prepare_transfer_profiles,
    )
    from accel_model.kernel.core.gm_read_transactions import split_requests
    from accel_model.kernel.resources.mte_receive import write_beats
    from accel_model.model.transfer_analysis import (
        theoretical_upper_bound,
        transfer_spec,
    )

    if not isinstance(config, dict) or config.keys() - {
        "command_bytes",
        "address",
        "pipe",
        "compute_cycles",
        "replay_groups",
    }:
        raise ValueError("HBM 扫描需要命令字节、首地址、读端口及可选计算窗口")
    size, address = config["command_bytes"], config.get("address", 0)
    if type(size) is not int or size < 1 or type(address) is not int or address < 0:
        raise ValueError("无效的 HBM 命令几何")
    pipe = config.get("pipe", "MTE2_AIC")
    window = duration(config["compute_cycles"]) if "compute_cycles" in config else None
    if window == 0:
        raise ValueError("compute_cycles 须为正数")
    memory = roof["memory"].get("HBM", {})
    total = memory.get("read_bytes", 0)
    if not total:
        return dict(status="no_cold_reads")
    # 显式展开硬件的传输与信用约束。理论分析采用无经验供给限流的路径。
    if hw.get("mte2_profile"):
        hw = dict(hw, mte2_profile=dict(hw["mte2_profile"], fitted_tiers=[]))
    try:
        hw, _ = prepare_transfer_profiles(hw, activate_read=True)
        params = transfer_spec(hw, pipe)
        if (
            params["gm_read"]["tier"] != "HBM"
            or "HBM" in params["latency_scenario"]["supply"]
        ):
            raise ValueError("需要未混入拟合供给曲线的冷读 HBM 路径")
    except (KeyError, ValueError) as exc:
        return dict(status="unknown", reason=str(exc))
    alignment = max(params["gm_read"]["burst_bytes"])
    spec = params["gm_read"]
    timing = params["routes"].get(
        "GM->" + ("UB" if pipe == "MTE2_AIV" else "L1"), params["timing"]
    )
    head = timing["cold_cycles"] + params["latency_scenario"]["cycles"]
    memo = {}

    def geometry(payload, pos):
        key = payload, pos % alignment
        if key not in memo:
            desc = theoretical_upper_bound(
                hw,
                size_bytes=payload,
                cores=1,
                pipe=pipe,
                address=key[1],
                cache_path=False,
            )
            drains = []
            for burst in split_requests(
                payload, key[1], spec["burst_bytes"], spec["tag_bytes"]
            ):
                emitted = written = 0
                for beat in write_beats(burst, spec):
                    emitted += beat["emit_cycles"]
                    written = max(written, emitted) + beat["write_cycles"]
                path = spec.get("return_path")
                propagation = (
                    burst["request_bytes"] / path["bytes_per_cycle"]
                    + params["return_latency_scenario"]["cycles"]
                    + path["port_fifo_latency_cycles"]
                    if path
                    else 0
                )
                drains.append(propagation + written)
            desc["last_burst_drain"] = min(drains)
            memo[key] = desc
        return memo[key]

    service = topology.service("HBM")
    wire_peak = service.bandwidth
    write_time = memory.get("write_bytes", 0) / (service.write_bandwidth or wire_peak)
    feed = total / float(window) if window else None
    full, last = divmod(total, size)
    period = alignment // math.gcd(size, alignment)
    commands = full + bool(last)
    probes = config.get("replay_groups", [])
    if (
        not isinstance(probes, list)
        or any(
            type(g) is not int or not 1 <= g <= min(topology.groups, commands)
            for g in probes
        )
        or len(set(probes)) != len(probes)
    ):
        raise ValueError("replay_groups 需要当前字节数可使用的不同核组数")
    curve, sat, feeds = [], None, None
    for groups in range(1, min(topology.groups, commands) + 1):
        local_max, device, wire, finite_local = 0, 0, 0, 0
        drain = math.inf
        start = 0
        for group in range(groups):
            count = commands // groups + (group < commands % groups)
            tail = last and start + count == commands
            normal = count - bool(tail)
            freq = Counter()
            for j in range(min(period, normal)):
                key = size, (address + (start + j) * size) % alignment
                freq[key] += 1 + (normal - 1 - j) // period
            if tail:
                freq[last, (address + full * size) % alignment] += 1
            local = Counter()
            for (payload, pos), repeats in freq.items():
                desc = geometry(payload, pos)
                drain = min(drain, desc["last_burst_drain"])
                wire += repeats * desc["geometry"]["wire_bytes"]
                for key, limit in desc["constraints"].items():
                    cost = payload * repeats / limit["useful_B_per_cycle"]
                    if key == "shared_service":
                        device += cost
                    else:
                        local[key] += cost
            local_max = max(local_max, *local.values())
            finite_local = max(
                finite_local,
                *(
                    local[n]
                    for n in ("return_transport", "align_emission", "l1_writer")
                ),
            )
            start += count
        span = max(device, local_max)
        useful, bus = total / span, wire / span
        if sat is None and (bus >= wire_peak or math.isclose(bus, wire_peak)):
            sat = groups
        if (
            feeds is None
            and window
            and device + write_time <= float(window) * (1 + 1e-12)
            and useful >= feed * (1 - 1e-12)
        ):
            feeds = groups
        curve.append(
            dict(
                groups=groups,
                useful_B_per_cycle=useful,
                wire_B_per_cycle=bus,
                finite_read_lower_bound_cycles=max(head + device + drain, finite_local),
            )
        )
    replays = []
    if probes:
        from accel_model.model.gm_read_experiment import run_clients

        for groups in probes:
            clients, start = [], 0
            for g in range(groups):
                count = commands // groups + (g < commands % groups)
                tail = last and start + count == commands
                if tail and count > 1:
                    break
                clients.append(
                    dict(
                        group=g,
                        kind=pipe.removeprefix("MTE2_"),
                        lane=0,
                        size_bytes=last if tail else size,
                        commands=count,
                        address=address + start * size,
                        command_stride=size,
                    )
                )
                start += count
            if len(clients) < groups:
                replays.append(
                    dict(
                        groups=groups,
                        status="partial",
                        reason="该组内有异长末命令，逐客户端回放要求等长",
                    )
                )
                continue
            detail, items = run_clients(
                hw, clients, backend="replay", include_instructions=True
            )
            rows = []
            for item in items:
                rows.extend(item.gm_read_record["chunks"])
            amount = sum(r["request_bytes"] for r in rows)
            first = min(r["service_start"] for r in rows)
            end = max(r["service_done"] for r in rows)
            rate = amount / (end - first)
            replays.append(
                dict(
                    groups=groups,
                    status="replayed",
                    read_done_cycles=max(r["write_done"] for r in rows),
                    first_hbm_service=first,
                    last_hbm_service=end,
                    wire_B_per_cycle=rate,
                    full_service_window=math.isclose(rate, wire_peak),
                    steady_status=detail["steady"]["status"],
                )
            )
    return dict(
        status="conditional_steady_upper",
        pipe=pipe,
        address=address,
        command_bytes=size,
        fixed_read_bytes=total,
        wire_peak_B_per_cycle=wire_peak,
        target_read_B_per_cycle=feed,
        min_groups_for_peak_necessary=sat,
        min_groups_to_feed_necessary=feeds,
        curve=curve,
        finite_replays=replays,
        first_hbm_service_floor=head,
        wire_service_cycles=device,
        last_burst_drain_floor=drain,
        finite_read_window_floor=head + device + drain,
        assumptions=[
            "连续冷读地址；每组一个读端口；按固定命令比例重复",
            "独占寿命、信用和硬件返回口给出必要门槛；写回共用设备服务",
            "有限窗口从空队列开始至最后一次目的存储写入，信用稳态费率不参与该窗口",
        ],
    )


def ready_groups(events, finishes, anchor):
    changes = defaultdict(Counter)
    for n, e in events.items():
        if e.pipe == "HBM" and e.direction == "read":
            ready = max([e.release, *(finishes[p] for p in e.after)])
            if finishes[n] > ready:
                changes[ready][e.group] += 1
                changes[finishes[n]][e.group] -= 1
    active, peak, at_cut, initial = Counter(), 0, 0, None
    for time in sorted(changes):
        active.update(changes[time])
        count = sum(v > 0 for v in active.values())
        if initial is None:
            initial = count
        peak = max(peak, count)
        if anchor is not None and time <= anchor:
            at_cut = count
    return dict(
        first=initial, peak=peak, at_steady_end=at_cut if anchor is not None else None
    )


def read_deliveries(events, order, pipe):
    """追踪冷读到其接收端，L2 或纯依赖节点可以在这条路径中间。"""
    cold, delivered, routes, origins, arrivals = set(), set(), set(), {}, []
    for n in order:
        event = events[n]
        if event.pipe == "HBM" and event.direction == "read":
            cold.add(n)
            origins[n] = {n}
            continue
        if (
            not event.pipe
            or event.pipe in ("MTE2_AIC", "MTE2_AIV")
            or (event.pipe == "L2" and event.direction == "read")
        ):
            roots = set().union(*(origins[p] for p in event.after if p in origins))
            if roots and event.pipe in ("MTE2_AIC", "MTE2_AIV"):
                routes.add(event.pipe)
                delivered.update(roots)
                arrivals.append(n)
            elif roots:
                origins[n] = roots
    return arrivals if cold and cold == delivered and routes == {pipe} else []


def steady_events(events, core):
    """在末处理的上游选择累计服务最大的重复物理流水。"""
    body, pending = set(), list(core)
    if not pending:
        vec = {n for n, e in events.items() if e.pipe == "VEC"}
        for name in vec:
            pending.extend(events[name].after)
        if not pending:
            pending = list(vec)
    while pending:
        n = pending.pop()
        if n not in body:
            body.add(n)
            pending.extend(events[n].after)
    demand, count = Counter(), Counter()
    for n in body:
        event = events[n]
        if event.resource and event.service is not None:
            demand[event.resource] += event.service
            count[event.resource] += 1
    repeated = [r for r in demand if count[r] > 1]
    if not repeated:
        return []
    winner = max(sorted(repeated), key=demand.get).split("/")[0]
    return sorted(n for n in body if events[n].pipe == winner)


def rectangles(shape, tile):
    if len(tile) != len(shape) or any(type(n) is not int or n <= 0 for n in tile):
        raise ValueError("tile 或 grain 须为与输出同秩的正整数")
    for start in product(*(range(0, n, k) for n, k in zip(shape, tile))):
        yield tuple((s, min(s + k, n)) for s, k, n in zip(start, tile, shape))


def replace_extent(box, axis, interval):
    next_axis = axis + 1
    return box[:axis] + (interval,) + box[next_axis:]


def extents(box):
    return tuple(b - a for a, b in box)


class FormulaGraph:
    """从公式构造一份逐独立输出块的条件方案，公共值按区域和物理归属复用。"""

    def __init__(
        self,
        graph,
        inputs,
        formula,
        model,
        parents,
        vf_program,
        cube,
        reduction,
        owners,
    ):
        self.graph, self.inputs, self.model = graph, inputs, model
        self.parents, self.vf_program, self.cube = parents, vf_program, cube
        self.names = {v: n for n, v in formula.values.items()}
        self.memo = {}
        self.labels = Counter()
        self.core_events = set()
        self.reduction = reduction
        self.owners = owners

    def event(self, label, **data):
        index = self.labels[label]
        self.labels[label] += 1
        return self.graph.add(dict(data, id=f"{label}#{index}"))

    def deliver_partial(self, item, target, label, size):
        dep, owner = item
        if owner == target:
            return dep
        src_group, src_lane = owner
        dst_group, dst_lane = target
        dep = self.event(
            label + ":send",
            route=["UB", "GM"],
            group=src_group,
            lane=src_lane,
            bytes=size,
            after=[dep],
        )
        if not self.graph.topology.service("L2"):
            return self.event(
                label, missing="跨 AIV 的部分结果需绑定共享存储和接收路径", after=[dep]
            )
        for direction, group in (("write", src_group), ("read", dst_group)):
            dep = self.event(
                label + ":L2",
                pipe="L2",
                group=group,
                direction=direction,
                bytes=size,
                after=[dep],
            )
        return self.event(
            label + ":receive",
            route=["GM", "UB"],
            group=dst_group,
            lane=dst_lane,
            bytes=size,
            after=[dep],
        )

    def reduction_tree(self, node, box, group, lane, label, cast_to):
        axis, _ = node.detail
        source = node.parents[0]
        region = self.parents(node, box)[0]
        lo, hi = region[axis]
        shape, dtype = extents(box), node.spec.dtype
        root = (group, lane)
        owners = (
            self.owners if self.reduction.get("placement") == "balanced" else [root]
        )
        shift = owners.index(root)
        pending = []
        for index, start in enumerate(range(lo, hi, self.reduction["chunk"])):
            owner = owners[(index + shift) % len(owners)]
            end = min(start + self.reduction["chunk"], hi)
            part = replace_extent(region, axis, (start, end))
            dep = self.provide(source, part, *owner, "UB")
            vf = self.vf_program(node, shape, [(source, extents(part))])
            partial = self.event(
                f"{label}:partial",
                pipe="VEC",
                group=owner[0],
                lane=owner[1],
                after=[dep] if dep else [],
                vf=vf,
            )
            pending.append((partial, owner))
        return self.merge_partials(
            pending, root, label, axis, node.op, shape, dtype, cast_to
        )

    def merge_partials(
        self,
        pending,
        root,
        label,
        axis,
        operation,
        shape,
        dtype,
        cast_to=None,
        leaves=None,
    ):
        leaves = leaves or [name for name, _ in pending]
        distributed = len({owner for _, owner in pending}) > 1
        size = math.ceil(
            math.prod(shape) * Fraction(str(self.model.dtype_bytes(dtype)))
        )
        while len(pending) > 1:
            merged = []
            for i in range(0, len(pending) - 1, 2):
                op = "maximum" if operation == "max" else "add"
                steps = [dict(id="v", op=op, inputs=["a", "b"], dtype=dtype)]
                output_dtype = (
                    cast_to
                    if len(pending) == 2 and cast_to and not distributed
                    else dtype
                )
                if output_dtype != dtype:
                    steps.append(
                        dict(
                            id="converted", op="cast", inputs=["v"], dtype=output_dtype
                        )
                    )
                tensors = {n: dict(shape=list(shape), dtype=dtype) for n in ("a", "b")}
                tensors["out"] = dict(shape=list(shape), dtype=output_dtype)
                vf = dict(
                    shape=list(shape),
                    tensors=tensors,
                    program=dict(
                        inputs=["a", "b"], outputs={"out": steps[-1]["id"]}, steps=steps
                    ),
                )
                target = root if len(pending) == 2 else pending[i][1]
                pair = pending[i], pending[i + 1]
                deps = [self.deliver_partial(p, target, label, size) for p in pair]
                merged.append(
                    (
                        self.event(
                            f"{label}:merge",
                            pipe="VEC",
                            group=target[0],
                            lane=target[1],
                            after=deps,
                            vf=vf,
                        ),
                        target,
                    )
                )
            pending = merged + (pending[-1:] if len(pending) % 2 else [])
        result = pending[0][0]
        if distributed:
            self.graph.split_reductions.append(
                dict(axis=axis, partials=leaves, merge=result)
            )
            self.core_events.update(leaves)
            if cast_to and cast_to != dtype:
                vf = dict(
                    shape=list(shape),
                    tensors={
                        "a": dict(shape=list(shape), dtype=dtype),
                        "out": dict(shape=list(shape), dtype=cast_to),
                    },
                    program=dict(
                        inputs=["a"],
                        outputs={"out": "v"},
                        steps=[dict(id="v", op="cast", inputs=["a"], dtype=cast_to)],
                    ),
                )
                result = self.event(
                    f"{label}:cast",
                    pipe="VEC",
                    group=root[0],
                    lane=root[1],
                    after=[result],
                    vf=vf,
                )
        return result

    def split_k_axes(self, node):
        if (
            node.op != "contraction"
            or not self.reduction
            or self.reduction.get("axis") != "K"
            or self.reduction["placement"] != "balanced"
            or len({g for g, _ in self.owners}) < 2
        ):
            return None
        if node.detail is None:
            axes = (
                len(node.parents[0].spec.shape) - 1,
                len(node.parents[1].spec.shape) - 2,
            )
        else:
            left, right, output = node.detail
            (k,) = set(left).intersection(right).difference(output)
            axes = left.index(k), right.index(k)
        if node.parents[0].spec.shape[axes[0]] > self.reduction["chunk"]:
            return axes
        return None

    def matrix_product(
        self, node, label, shape, boxes, group, lane, k, accumulator=None
    ):
        needs = [
            self.provide(p, b, group, lane, memory)
            for p, b, memory in zip(node.parents, boxes, ("L0A", "L0B"))
        ]
        needs.append(accumulator)
        dtype = max((p.spec.dtype for p in node.parents), key=self.model.dtype_bytes)
        macs = math.prod(shape) * k
        cost = (
            dict(
                cycles=Fraction(macs)
                / Fraction(str(self.model.cube_mac_per_cycle(dtype)))
            )
            if self.cube
            else dict(missing="收缩的标准 Cube 路径待确认")
        )
        event = self.event(
            label,
            pipe="M",
            group=group,
            after=list(dict.fromkeys(n for n in needs if n)),
            **cost,
        )
        self.core_events.add(event)
        return event

    def split_matrix_product(self, node, label, shape, boxes, group, lane, axes, size):
        groups = list(dict.fromkeys(g for g, _ in self.owners))
        first = groups.index(group)
        lo, hi = boxes[0][axes[0]]
        chunk = self.reduction["chunk"]
        count = min(len(groups), math.ceil((hi - lo) / chunk))
        # 核间按商余数均分，核内的 K 子块在同一 L0C 部分积上继续累加。
        ranges = fair_boxes((hi - lo,), [0], range(count))
        pending, leaves = [], []
        for index, ((start, stop),) in ranges:
            owner = groups[(first + index) % len(groups)], lane
            part = None
            for offset in range(start, stop, chunk):
                end = min(offset + chunk, stop)
                args = [
                    replace_extent(box, ax, (lo + offset, lo + end))
                    for box, ax in zip(boxes, axes)
                ]
                part = self.matrix_product(
                    node, f"{label}:partial", shape, args, *owner, end - offset, part
                )
            leaves.append(part)
            saved = self.event(
                f"{label}:partial>UB",
                route=["L0C", "UB"],
                group=owner[0],
                bytes=size,
                after=[part],
            )
            pending.append((saved, owner))
        capacity = self.graph.topology.memory("L0C").size_bytes
        if capacity is not None and size > capacity:
            self.graph.missing[f"{label}:L0C"] = (
                f"部分积需要 {size} 字节，L0C 容量为 {capacity}；需细分"
            )
        return self.merge_partials(
            pending,
            (group, lane),
            label,
            "K",
            "sum",
            shape,
            node.spec.dtype,
            leaves=leaves,
        )

    def provide(self, node, box, group, lane, dst):
        # L0/L1 属于 AIC，UB 属于 AIV；共享服务按整机唯一字节窗口复用。
        if node.op == "transpose":
            if dst == "UB":
                self.graph.missing["transpose:UB"] = (
                    "向量消费转置视图需要绑定实际 UB 步长或布局转换"
                )
            return self.provide(
                node.parents[0], self.parents(node, box)[0], group, lane, dst
            )
        key = (node, box, group, lane if dst == "UB" else None, dst)
        if key in self.memo:
            return self.memo[key]
        label = self.names.get(node, node.op)
        dims = extents(box)
        amount = math.ceil(
            math.prod(dims) * Fraction(str(self.model.dtype_bytes(node.spec.dtype)))
        )
        if dst in ("UB", "L0A", "L0B", "L0C", "L1"):
            capacity = self.graph.topology.memory(dst).size_bytes
            if capacity is not None and amount > capacity:
                self.graph.missing[f"{label}:{dst}"] = (
                    f"该块需要 {amount} 字节，{dst} 容量为 {capacity}；需细分"
                )
        if node.op == "input":
            origin = self.inputs[node.detail].location
        else:
            origin = (
                "L0C"
                if node.op == "contraction" and not self.split_k_axes(node)
                else "UB"
            )
        if dst == origin:
            if node.op == "input":
                event = None
            elif node.op == "contraction":
                args = self.parents(node, box)
                axes = self.split_k_axes(node)
                if axes:
                    event = self.split_matrix_product(
                        node, label, dims, args, group, lane, axes, amount
                    )
                else:
                    k = node.work // math.prod(node.spec.shape)
                    event = self.matrix_product(node, label, dims, args, group, lane, k)
            else:
                base = node
                cast_to = None
                if node.op == "cast" and node.parents[0].op in (
                    "div",
                    "add",
                    "sub",
                    "mul",
                    "sum",
                    "max",
                ):
                    base, cast_to = node.parents[0], node.spec.dtype
                if (
                    self.reduction
                    and "axis" not in self.reduction
                    and base.op in ("sum", "max")
                ):
                    axis = base.detail[0]
                    if base.parents[0].spec.shape[axis] > self.reduction["chunk"]:
                        event = self.reduction_tree(
                            base, box, group, lane, label, cast_to
                        )
                        self.memo[key] = event
                        return event
                args = list(zip(base.parents, self.parents(base, box)))
                needs = [
                    self.provide(p, b, group, lane, "UB")
                    for p, b in args
                    if p.op != "constant"
                ]
                vf = self.vf_program(
                    base, dims, [(p, extents(b)) for p, b in args], cast_to=cast_to
                )
                event = self.event(
                    label,
                    pipe="VEC",
                    group=group,
                    lane=lane,
                    after=list(dict.fromkeys(n for n in needs if n)),
                    vf=vf,
                )
        elif dst in ("L0A", "L0B"):
            src = "L1"
            dep = self.provide(node, box, group, lane, src)
            event = self.event(
                f"{label}:{src}>{dst}",
                route=[src, dst],
                group=group,
                bytes=amount,
                after=[dep] if dep else [],
            )
        elif origin in ("HBM", "L2", "GM"):
            cold_key = node, box, origin
            if cold_key not in self.memo:
                if self.graph.topology.service(origin):
                    dep = self.event(
                        f"{label}:{origin}",
                        pipe=origin,
                        group=group,
                        direction="read",
                        bytes=amount,
                    )
                else:
                    dep = self.event(
                        label, missing=f"{origin} 的冷读/驻留层级或服务待确认"
                    )
                self.memo[cold_key] = dep
            r = self.graph.topology.route("GM", dst)
            tier = {"tier": "L2"} if "L2" in dict(r.tiers) else {}
            event = self.event(
                f"{label}:GM>{dst}",
                group=group,
                lane=lane if dst == "UB" else 0,
                route=["GM", dst],
                bytes=amount,
                after=[self.memo[cold_key]],
                **tier,
            )
        else:
            dep = self.provide(node, box, group, lane, origin)
            event = self.event(
                f"{label}:{origin}>{dst}",
                group=group,
                lane=lane if origin == "UB" else 0,
                route=[origin, dst],
                bytes=amount,
                after=[dep] if dep else [],
            )
        self.memo[key] = event
        return event

    def commit(self, name, node, box, boundary, group, lane):
        src = (
            "L0C" if node.op == "contraction" and not self.split_k_axes(node) else "UB"
        )
        target = boundary.location
        local = target if target not in ("HBM", "L2", "GM") else src
        dep = self.provide(node, box, group, lane, local)
        if target == local:
            if dep is None and local == "UB":
                shape = list(extents(box))
                view = dict(shape=shape, dtype=boundary.spec.dtype)
                vf = dict(
                    shape=shape,
                    tensors={"src": view, "out": view},
                    program=dict(
                        inputs=["src"],
                        outputs={"out": "v"},
                        steps=[
                            dict(
                                id="v",
                                op="copy",
                                inputs=["src"],
                                dtype=boundary.spec.dtype,
                            )
                        ],
                    ),
                )
                return self.event(
                    f"{name}:copy", pipe="VEC", group=group, lane=lane, vf=vf
                )
            return dep or self.event(
                f"{name}:copy", missing=f"独立输出需要绑定 {local} 内的复制路径"
            )
        size = math.ceil(
            math.prod(extents(box))
            * Fraction(str(self.model.dtype_bytes(node.spec.dtype)))
        )
        dep = self.event(
            f"{name}:{src}>GM",
            group=group,
            lane=lane if src == "UB" else 0,
            route=[src, "GM"],
            bytes=size,
            after=[dep] if dep else [],
        )
        for tier in (
            ("L2", "HBM")
            if target == "HBM" and self.graph.topology.service("L2")
            else (target,)
        ):
            cost = (
                dict(pipe=tier, bytes=size, direction="write")
                if self.graph.topology.service(tier)
                else dict(missing=f"{tier} 的提交时刻待确认")
            )
            dep = self.event(f"{name}:commit:{tier}", group=group, after=[dep], **cost)
        return dep


def fair_boxes(shape, cuts, engines):
    """等工作量输出的独立坐标按商余数均分，连续区间再分解成矩形。"""
    axes, count = [], 1
    for axis in cuts:
        if count >= len(engines):
            break
        axes.append(axis)
        count *= shape[axis]
    whole = [(0, n) for n in shape]

    def cover(depth, size, left, right):
        if depth >= len(axes) or (left == 0 and right == size):
            yield tuple(whole)
            return
        axis = axes[depth]
        stride = size // shape[axis]
        pos = left
        while pos < right:
            index, offset = divmod(pos, stride)
            if not offset and right - pos >= stride:
                end = right // stride
                whole[axis] = index, end
                yield tuple(whole)
                pos = end * stride
            else:
                end = min(stride, offset + right - pos)
                whole[axis] = index, index + 1
                yield from cover(depth + 1, stride, offset, end)
                pos += end - offset
        whole[axis] = 0, shape[axis]

    if math.prod(shape):
        lo = 0
        for i, engine in enumerate(engines):
            hi = lo + count // len(engines) + (i < count % len(engines))
            if hi > lo:
                for box in cover(0, count, lo, hi):
                    yield engine, box
            lo = hi


def automatic(graph, config, inputs, outputs, formula, model, helpers, cube):
    project, parents, program = helpers
    reduction = config.get("reduction")
    if reduction is not None and (
        not isinstance(reduction, dict)
        or not {"chunk", "condition"} <= reduction.keys()
        or reduction.keys() - {"chunk", "condition", "placement", "axis"}
        or ("axis" in reduction and reduction["axis"] != "K")
        or reduction.get("placement", "local") not in ("balanced", "local")
        or type(reduction["chunk"]) is not int
        or reduction["chunk"] <= 0
        or not isinstance(reduction["condition"], str)
        or not reduction["condition"].strip()
    ):
        raise ValueError("归约重排须声明正整数 chunk 和允许改变合并顺序的数值条件")
    if reduction and "placement" not in reduction:
        visible = all(b.location in ("HBM", "L2") for b in inputs.values())
        reduction = dict(reduction, placement="balanced" if visible else "local")
    topology = graph.topology
    groups = config.get("groups", topology.groups)
    if type(groups) is not int or not 1 <= groups <= topology.groups:
        raise ValueError("groups 超出核组范围")
    commits = {}
    loads = [0] * groups
    lanes = config.get("lanes", list(range(topology.aiv_per_aic)))
    if (
        not isinstance(lanes, list)
        or not lanes
        or len(set(lanes)) != len(lanes)
        or any(type(i) is not int or not 0 <= i < topology.aiv_per_aic for i in lanes)
    ):
        raise ValueError("lanes 需要不同的合法 AIV 编号")
    build = FormulaGraph(
        graph,
        inputs,
        formula,
        model,
        parents,
        program,
        cube,
        reduction,
        list(product(range(groups), lanes)),
    )
    owners = config.get("owners")
    if owners is not None and (
        "tile" not in config
        or not isinstance(owners, list)
        or any(type(i) is not int or not 0 <= i < groups for i in owners)
    ):
        raise ValueError("owners 须按 tile 声明实际核组")
    for name, output in outputs.items():
        node = formula.values[name]
        shape = node.spec.shape
        cuts = []
        for axis, n in enumerate(shape):
            if n > 1:
                box = tuple((0, 1 if i == axis else dim) for i, dim in enumerate(shape))
                try:
                    project([node], box)
                except ValueError:
                    continue
                cuts.append(axis)
        commits[name] = []
        if "tile" in config:
            placements = []
            for i, box in enumerate(rectangles(shape, config["tile"])):
                group = (
                    owners[i]
                    if owners is not None and i < len(owners)
                    else min(range(groups), key=loads.__getitem__)
                )
                loads[group] += math.prod(extents(box))
                placements.append((group, box))
            if owners is not None and len(owners) != len(placements):
                raise ValueError("owners 与实际 tile 数量不符")
        else:
            placements = fair_boxes(shape, cuts, range(groups))
        for group, box in placements:
            local = extents(box)
            if "grain" in config:
                lane_loads = dict.fromkeys(lanes, 0)
                shards = []
                for part in rectangles(local, config["grain"]):
                    lane = min(lanes, key=lane_loads.get)
                    lane_loads[lane] += math.prod(extents(part))
                    shards.append((lane, part))
            else:
                shards = fair_boxes(local, cuts, lanes)
            for lane, part in shards:
                sub = tuple((a + s, a + e) for (a, _), (s, e) in zip(box, part))
                commits[name].append(build.commit(name, node, sub, output, group, lane))
        if not commits[name]:
            commits[name].append(build.event(f"{name}:empty", cycles=0))
    return commits, steady_events(graph.events, build.core_events)


def mandatory_bound(roof, inputs, outputs, formula, topology, model):
    """标准 MAC 域的全设备资源窗，只依赖第一个可读元素和最后一个必交元素。"""
    base = roof["lower_bound_cycles"]
    cube = roof["standard_cube"]
    if not cube["assumed"] or not cube["terms"] or roof["unresolved_outputs"]:
        return base, None
    live, _ = formula.live(outputs)
    front = {}

    def first(node):
        if node not in front:
            value = 0
            if node.op == "input":
                service = topology.service(inputs[node.detail].location)
                if service:
                    value = Fraction(
                        str(model.dtype_bytes(node.spec.dtype))
                    ) / Fraction(str(service.bandwidth))
            elif node.parents:
                value = max(first(p) for p in node.parents)
            front[node] = value
        return front[node]

    macs = [n for n in live if n.op == "contraction"]
    head = min(first(n) for n in macs)
    tails = []
    for name, output in outputs.items():
        ancestors, _ = formula.live({name: output})
        if any(n in ancestors for n in macs):
            service = topology.service(output.location)
            tails.append(
                Fraction(str(model.dtype_bytes(output.spec.dtype)))
                / Fraction(str(service.write_bandwidth or service.bandwidth))
                if service
                else 0
            )
    drain = min(tails, default=0)
    work = sum(
        t["macs"] / Fraction(str(t["device_macs_per_cycle"]))
        for t in cube["terms"].values()
    )
    return max(base, math.ceil(head + work + drain)), dict(
        resource="M",
        head=number(head),
        service=number(work),
        drain=number(drain),
        condition="标准稠密 MAC；每个输入元素送达后可用，输出元素生成后提交",
    )


def analyze(
    config, inputs, outputs, formula, hw, model, topology, roof, helpers, make_catalog
):
    if config is not None and not isinstance(config, dict):
        raise ValueError("finite 需要配置映射")
    automatic_mode = config is None or "events" not in config
    requested = config is not None
    config = {} if config is None else config
    common = {"rv_clock_ghz", "search", "hbm"}
    extra = (
        {"tile", "grain", "groups", "owners", "lanes", "steady_pipe", "reduction"}
        if automatic_mode
        else {"events", "commits", "steady", "split_reductions"}
    )
    if config.keys() - common - extra:
        raise ValueError("finite 需要公式分块或显式有限事件及其提交边界")
    global_bound, cut = mandatory_bound(roof, inputs, outputs, formula, topology, model)
    result = dict(
        scope="fixed_dense_formula",
        lower_bound_cycles=global_bound,
        mandatory_window=cut,
        graph_lower_bound_cycles=None,
        commit_cycles=None,
        pipeline_drain_cycles=None,
        tail_cycles=None,
        status="partial",
    )
    rv_clock = config.get(
        "rv_clock_ghz", hw.get("compute", {}).get("vec", {}).get("rv_clock_ghz")
    )
    if "hbm" in config:
        result["hbm"] = hbm_groups(config["hbm"], hw, roof, topology)
    if roof["unresolved_outputs"]:
        return dict(result, missing=roof["unresolved_outputs"])
    if not requested and rv_clock is None and roof["vector_elements"]:
        return dict(
            result, missing={"VEC": "可给 finite.rv_clock_ghz，按实际公式分片回放 VF"}
        )
    catalog = make_catalog(hw, rv_clock, config.get("search"))
    graph = Graph(hw, topology, catalog)
    if automatic_mode:
        try:
            commits, steady = automatic(
                graph,
                config,
                inputs,
                outputs,
                formula,
                model,
                helpers,
                roof["standard_cube"]["assumed"],
            )
        except KeyError as exc:
            return dict(result, missing={"route": str(exc)}, vf_coverage=catalog.rows)
        if "steady_pipe" in config:
            pipe = config["steady_pipe"]
            if pipe not in hw["pipelines"] and not topology.service(pipe):
                raise ValueError("steady_pipe 需要实际资源名")
            steady = [n for n, e in graph.events.items() if e.pipe == pipe]
    else:
        if not isinstance(config["events"], list):
            raise ValueError("events 需要有限事件列表")
        for event in config["events"]:
            graph.add(event)
        commits, steady = config.get("commits"), config.get("steady", [])
        graph.split_reductions = config.get("split_reductions", [])
    if not isinstance(commits, dict) or commits.keys() != outputs.keys():
        raise ValueError("commits 须覆盖全部必需输出")
    order = graph.order(commits, steady)
    events = graph.events
    paths = reduction_paths(events, order, graph.split_reductions)
    if not paths:
        result.update(tail_cycles=0, split_reductions=[])
    claimed = set()
    for name, boundary in outputs.items():
        if boundary.nbytes and topology.service(boundary.location):
            sinks = [events[n] for n in commits[name]]
            if claimed.intersection(commits[name]):
                raise ValueError("独立输出重复绑定同一共享写提交")
            claimed.update(commits[name])
            if (
                len(set(commits[name])) != len(sinks)
                or any(
                    e.pipe != boundary.location or e.direction != "write" for e in sinks
                )
                or sum(e.amount or 0 for e in sinks) != boundary.nbytes
            ):
                graph.missing[name] = (
                    f"输出需要向 {boundary.location} 提交 {boundary.nbytes} 字节"
                )
    for tier, row in roof["memory"].items():
        if topology.service(tier):
            read = sum(
                e.amount or 0
                for e in events.values()
                if e.pipe == tier and e.direction == "read"
            )
            if read < row["read_bytes"]:
                graph.missing[tier] = (
                    f"有限图读取 {read} 字节，边界要求 {row['read_bytes']} 字节"
                )
    bound, witness = resource_bound(events, order)
    graph_bound = max(global_bound, math.ceil(bound))
    if global_bound > math.ceil(bound):
        witness = dict(kind="formula_lower_bound", cycles=global_bound)
    result.update(
        graph_scope="chosen_granularity_and_routes",
        graph_lower_bound_cycles=graph_bound,
        graph_bound_witness=witness,
        event_count=len(events),
        vf_coverage=catalog.rows,
        missing=graph.missing,
        steady_pipes=sorted({events[n].pipe for n in steady if events[n].pipe}),
    )
    arrivals = []
    hbm = result.get("hbm", {})
    if hbm.get("status") == "conditional_steady_upper":
        arrivals = read_deliveries(events, order, hbm["pipe"])
        hbm["matches_read_destination"] = bool(arrivals)
        if arrivals:
            result["with_detailed_hbm_lower_bound_cycles"] = max(
                result["graph_lower_bound_cycles"],
                math.ceil(hbm["finite_read_window_floor"]),
            )
    if not graph.missing:
        starts, finishes, previous = schedule(events, order)
        prediction = tail_report(
            events, starts, finishes, previous, commits, steady, paths
        )
        exact_end = max(finishes[n] for names in commits.values() for n in names)
        if math.ceil(exact_end) < result["graph_lower_bound_cycles"]:
            result["missing"]["coverage"] = (
                "排程耗时低于必要资源或依赖下界，需补齐工作量"
            )
            return result
        result.update(
            prediction,
            status="conditional_schedule",
            graph_gap_cycles=math.ceil(exact_end) - result["graph_lower_bound_cycles"],
            hbm_ready_groups=ready_groups(
                events, finishes, max((finishes[n] for n in steady), default=None)
            ),
            assumptions=[
                "声明的就绪粒度和独占发射服务；足够缓冲和命令信用",
                "VF 按实际分片暖入口回放；未声明的端口冲突和延迟留作条件",
            ],
        )
        if arrivals:
            read_end = max(finishes[n] for n in arrivals)
            hbm["flat_schedule_read_done_cycles"] = number(read_end)
            hbm["flat_schedule_meets_read_floor"] = read_end >= Fraction(
                str(hbm["finite_read_window_floor"])
            )
        if hbm.get("status") == "conditional_steady_upper":
            peak_ready = result["hbm_ready_groups"]["peak"]
            for target, key in (
                ("peak", "min_groups_for_peak_necessary"),
                ("feed", "min_groups_to_feed_necessary"),
            ):
                needed = hbm[key]
                hbm[f"ready_groups_meet_{target}_threshold"] = (
                    peak_ready >= needed if needed is not None else None
                )
    if automatic_mode and config.get("reduction"):
        ordered = analyze(
            {k: v for k, v in config.items() if k != "reduction"},
            inputs,
            outputs,
            formula,
            hw,
            model,
            topology,
            roof,
            helpers,
            make_catalog,
        )
        result["reduction_comparison"] = dict(
            condition=config["reduction"]["condition"],
            ordered_commit_cycles=ordered["commit_cycles"],
            ordered_missing=ordered["missing"],
            tree_commit_cycles=result["commit_cycles"],
        )
    return result
