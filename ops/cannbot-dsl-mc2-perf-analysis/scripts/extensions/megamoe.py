# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------
"""Read archived stage markers. No device or project dependency."""

import re
import json

WIDTH = 4096


def decode(raw):
    """Preserve scalar progress separately from transfer completion."""
    import math

    manifest = raw["manifest"]
    op = manifest["operator"]
    factor = raw["cycles_per_us"]
    if not factor:
        raise ValueError(
            "Raw ticks only: supply calibrated cycles_per_us before conversion"
        )
    transport = raw["transport"]
    if (
        op not in ("ep8", "v4")
        or transport not in ("UB", "URMA")
        or manifest.get("combine", transport) != transport
        or op == "ep8"
        and transport != "UB"
        or not math.isfinite(factor)
        or factor <= 0
    ):
        raise ValueError("Check transport, adapter and calibrated clock")
    ticks = raw["ticks"]
    if not ticks or len(ticks) % 3 or any(len(r) != WIDTH for r in ticks):
        raise ValueError("Expected three 4096-word role rows per core")
    tasks = []
    edges = []

    def edge(a, b, kind, reason):
        edges.append({"from": a["id"], "to": b["id"], "kind": kind, "reason": reason})

    for row, words in enumerate(ticks):
        core, role = divmod(row, 3)
        lane = ("AIC", "AIV0", "AIV1")[role]
        for left, right in ((0, 3072), (3072, 4092)):
            if words[right - 6]:
                raise ValueError("Probe capacity reached; narrow the selected sites")
            for j in range(left, right, 6):
                sid, start, stop, expert, offset, _ = words[slice(j, j + 6)]
                if not sid:
                    if any(words[j:right]):
                        raise ValueError("Incomplete event record")
                    break
                if not 1 <= sid <= len(manifest["sites"]) or stop < start or not start:
                    raise ValueError("Invalid probe record")
                site = manifest["sites"][sid - 1]
                name = site["stage"]
                if op == "ep8" and name == "归约":
                    name = "Token 输出融合"
                if op == "v4" and name == "Combine 检查" and transport == "URMA":
                    continue
                if name.startswith("路由专家") and role:
                    g1 = name.endswith("1")
                    if op == "ep8":
                        name = (
                            "权重展开 " + name[-4:]
                            if role == 1
                            else "激活与量化"
                            if g1
                            else "Combine"
                        )
                    elif role == 1:
                        name = "路由激活" if g1 else "GMM2 后处理"
                    else:
                        name = "GMM2 调度"
                unit = (
                    f"E{expert} +{offset}"
                    if expert >= 0
                    else f"S{sid} #{(j - left) // 6}"
                )
                tasks.append(
                    dict(
                        id=f"{row}.{j}",
                        rank=raw["rank"],
                        core=core,
                        lane=lane,
                        name=name,
                        unit=unit,
                        start=start,
                        end=stop,
                        evidence="measured",
                        source=site["source"],
                        reason="标量调度区间，含可能的等待，未证明硬件连续忙碌",
                    )
                )
    if not tasks:
        raise ValueError("No device events; verify loaded program and eager invocation")
    # Collect candidates before sorting: a consumer may enter a wait before its producer runs.
    by_unit = {}
    for t in tasks:
        by_unit.setdefault((t["core"], t["unit"], t["name"]), []).append(t)
    origin = min(t["start"] for t in tasks)
    tasks.sort(key=lambda t: t["start"])
    for t in tasks:
        for key in ("start", "end"):
            t[key] = (t[key] - origin) / factor
    producers = {}
    previous = {}
    reduction = next((t for t in tasks if t["name"] == "Token 输出融合"), None)
    drains = {t["core"]: t for t in tasks if t["name"] == "URMA 排空"}
    # AIV1 first waits for the input count table, then exports the count workspace.
    # Its check can happen after the other roles have already resumed.
    count_inputs = {}
    for task in tasks:
        if task["name"] == "等待路由表" and task["lane"] == "AIV1":
            count_inputs[task["core"]] = task
    for t in tasks[:]:
        k = (t["core"], t["lane"])
        if k in previous:
            edge(previous[k], t, "resource", "同一标量执行序列，尚未确认阻塞")
        previous[k] = t
        name = t["name"]
        if name == "等待计数" and t["core"] in count_inputs:
            src = count_inputs[t["core"]]
            edge(
                src, t, "sync", "AIV1 读取路由表后发布计数，同组消费者检查 counts_ready"
            )
            edges[-1].update(
                source=src["source"],
                hypothesis="核对计数发布时刻与各 Rank 启动偏差，检查能否按专家提前发布",
            )
        if name in ("Dispatch", "Combine", "Combine 调度", "Combine 收尾"):
            mode = "UB" if name == "Dispatch" else transport
            drain = drains.get(t["core"]) if mode == "URMA" else None
            comm = dict(
                t,
                id=t["id"] + "c",
                lane="AIV-" + mode,
                end=None,
                evidence="unknown",
                reason="调度入口，实际投递及完成时间未知",
            )
            if "sources" in manifest:
                if name == "Dispatch":
                    comm.update(
                        end=t["end"],
                        evidence="inferred",
                        reason="调度跨度上界 · dispatch_token_range 在发布前等待 MTE3，可能含空分片或环槽等待",
                    )
                elif op == "ep8" and reduction and reduction["start"] >= t["end"]:
                    comm.update(
                        end=reduction["start"],
                        evidence="inferred",
                        reason="调度至 Token 输出融合前 cross_rank_exit 全 AIV 屏障上界，含计算和同步",
                    )
                    edge(
                        comm,
                        reduction,
                        "sync",
                        "跨卡退出与本地 MTE3 屏障，未确认该分片造成等待",
                    )
            if drain and drain["start"] >= t["end"]:
                comm.update(
                    end=drain["end"],
                    evidence="inferred",
                    reason="同一写入者排空给出上界，需核对实际投递",
                )
                edge(comm, drain, "sync", "发送端排空，不代表接收端已消费")
            tasks.append(comm)
            edge(t, comm, "resource", "AIV 调度通信，实际传输需另证")
            if name == "Dispatch":
                producers.setdefault(t["core"], []).append(comm)
    for t in tasks:
        if t["name"] == "路由专家 GMM1":
            sources = producers.get(t["core"], [])
            matches = [src for src in sources if src["unit"] == t["unit"]]
            if len(matches) == 1:
                edge(
                    matches[0],
                    t,
                    "data",
                    "候选 · 同组起点匹配，需核对跨核行归属与就绪事件",
                )
                edges[-1].update(
                    source=t["source"],
                    hypothesis="核对 Dispatch 发布粒度和首个 GMM1 分片的实际输入范围",
                )
    # Match business boundaries only. No inferred tile ordering or false wait attribution.
    pairs = {
        "激活与量化": "路由专家 GMM1",
        "路由激活": "路由专家 GMM1",
        "路由专家 GMM2": "激活与量化" if op == "ep8" else "路由激活",
        "Combine": "路由专家 GMM2",
        "GMM2 调度": "路由专家 GMM2",
    }
    for t in tasks:
        if t["lane"] not in ("AIC", "AIV0", "AIV1") or t["name"] not in pairs:
            continue
        matches = by_unit.get((t["core"], t["unit"], pairs[t["name"]]), [])
        if len(matches) == 1 and t["unit"].startswith("E"):
            edge(
                matches[0],
                t,
                "data",
                "候选 · 专家和分片起点一致，仍需核对实际行范围、生产核及就绪标记",
            )
            edges[-1].update(
                source=matches[0]["source"],
                hypothesis="检查下一阶段是否可按已就绪的数据分片提前消费",
            )
    if not any(t["lane"] == "AIC" for t in tasks):
        raise ValueError("Missing AIC probe records")
    return dict(
        operator=op,
        capture=raw["capture"],
        clock=raw["clock"],
        call=raw["call"],
        manifest=manifest,
        transport=transport,
        tasks=tasks,
        edges=edges,
        cycles_per_us=factor,
        origin_ticks=origin,
        expected=len(ticks) // 3,
        note=f"临时插桩 · {factor:g} 周期/µs · 深浅表示调度区间覆盖核数，可能包含等待。通信斜纹为时间上界，菱形为调度入口。",
    )


def describe_ranges(tasks, counts=None):
    """Decode only after dependency matching, which uses the raw start coordinates."""
    groups = {}
    for t in tasks:
        match = re.fullmatch(r"E(\d+) \+(\d+)", t["unit"])
        if not match:
            continue
        e, row = map(int, match.groups())
        t["unit"] = f"从专家{e} 第{row}行起"
        t["position"] = [e, row]
        groups.setdefault((t["rank"], t["core"], t["lane"], t["name"]), []).append(t)
    if not counts:
        return
    # The EP8 loop walks the unpadded rows of each local expert in order.
    base = [0]
    for n in counts:
        base.append(base[-1] + n)
    for (_, _, _, name), group in groups.items():
        single = name in ("路由专家 GMM1", "权重展开 GMM1", "激活与量化")
        if not single and name not in (
            "Dispatch",
            "路由专家 GMM2",
            "权重展开 GMM2",
            "Combine",
        ):
            continue
        starts = []
        for t in sorted(group, key=lambda t: t["start"]):
            e, row = t["position"]
            if e >= len(counts) or row >= counts[e] and row != 0:
                break
            starts.append((base[e] + row, t))
        if len(starts) != len(group) or starts[0][0] != 0:
            continue
        stops = [x for x, _ in starts[1:]] + [base[-1]]
        if any(
            a >= b or (single and b > base[t["position"][0] + 1])
            for (a, t), b in zip(starts, stops)
        ):
            continue
        for (a, t), b in zip(starts, stops):
            spans = [
                [i, max(0, a - x), min(b, y) - x]
                for i, (x, y) in enumerate(zip(base, base[1:]))
                if max(a, x) < min(b, y)
            ]
            i, lo, hi = spans[0]
            if len(spans) == 1:
                unit = f"专家{i} [{lo},{hi})"
            elif all(
                low == 0 and high == counts[k] for k, low, high in spans
            ) and spans[-1][0] - i + 1 == len(spans):
                unit = f"专家{i}–{spans[-1][0]}"
            else:
                unit = "、".join(f"专家{k} [{low},{high})" for k, low, high in spans)
            t.update(unit=unit, expert_rows=spans, range_evidence="inferred")
            t["reason"] += (
                " · 范围按本卡专家计数和连续调度起点推断，表示调度范围，非单核实际处理量"
            )


def confirmed_counts(src, raw):
    path = src.parent / "dense" / f"rank{raw['rank']}.json"
    if raw["manifest"]["operator"] != "ep8" or not path.is_file():
        return None
    row = json.loads(path.read_text(encoding="utf8"))
    counts = row.get("input_generation", {}).get("local_expert_counts")
    if (
        row.get("rank") != raw["rank"]
        or row.get("final_expert_counts_exact") is not True
        or row.get("execution_completed") is not True
        or row.get("phase") != "complete"
        or row.get("diagnostic_only") is not True
        or str(raw["call"]) != "3"
        or not isinstance(counts, list)
        or not counts
        or any(type(n) is not int or n < 0 for n in counts)
    ):
        return None
    return counts


# Only follow direct calls found in the verified implementation. These are
# static role hints, not evidence that a particular branch ran on a core.
GMM = (
    "compute_routed_tile",
    "compute_persistent_gmm",
    "compute_prefetched_tile",
    "compute_l1_tile",
    "accumulate_mx_strip",
)
PATHS = {
    "Dispatch": ("dispatch_token_range",),
    "路由专家 GMM1": GMM,
    "路由专家 GMM2": ("gmm2_expert_slice", *GMM),
    "权重展开 GMM1": ("produce_w4_problem",),
    "权重展开 GMM2": ("gmm2_expert_slice", "produce_w4_problem"),
    "激活与量化": ("consume_gmm1_tile",),
    "Combine": ("gmm2_expert_slice", "combine_gmm2_tile"),
}


def stage_route(stage, symbol):
    if symbol in ("dispatch_wave_range", "gmm1_expert_slice", "gmm2_wave"):
        return PATHS.get(stage, ())
    return ()


def build_sources(report, hashes, verified):
    if report["operator"] != "ep8" or not hashes:
        raise ValueError("Expected an EP8 manifest")
    return {"basic_ops/mega_moe/" + k: v for k, v in verified["sources"].items()}


def match_routes(scope, routes, sent, received, *, require_ticket=False):
    """Match a known assignment set, allowing fan-out and coalesced destination tiles."""
    from dataset import require

    fields = ("capture", "call", "group", "protocol", "sequence")
    require(
        all(isinstance(scope.get(k), str) and scope[k].strip() for k in fields[:-1])
        and type(scope.get("sequence")) is int
        and scope["sequence"] >= 0,
        "incomplete route scope",
    )

    # A retry protocol must opt in even if every producer omitted the field.
    # Otherwise infer the schema once from the independent assignment stream.
    ticketed = True if require_ticket else None

    def index(records, endpoint):
        nonlocal ticketed
        table = {}
        for row in records:
            require(
                all(
                    type(row.get(field)) is type(scope[field])
                    and row[field] == scope[field]
                    for field in fields
                ),
                "mixed route scope",
            )
            key = (row["source"], row["token"], row["slot"])
            if ticketed is None:
                ticketed = "ticket" in row
            require(("ticket" in row) == ticketed, "inconsistent ticket schema")
            if ticketed:
                key += (row["ticket"],)
            require(all(type(x) is int and x >= 0 for x in key), "invalid assignment")
            require(key not in table, "duplicate assignment")
            for field in ("destination", "expert"):
                require(
                    type(row[field]) is int and row[field] >= 0,
                    "invalid expert placement",
                )
            if endpoint:
                require(
                    type(row.get("rank")) is int
                    and row["rank"] == row[endpoint]
                    and isinstance(row.get("payload"), str)
                    and row["payload"].strip(),
                    "wrong endpoint",
                )
            table[key] = row
        return table

    expected = index(routes, None)
    sources = index(sent, "source")
    targets = index(received, "destination")
    require(
        expected and expected.keys() == sources.keys() == targets.keys(),
        "route coverage",
    )
    occupied = set()
    edges = []
    for key, route in expected.items():
        source = sources[key]
        target = targets[key]
        for field in ("expert", "destination"):
            require(source[field] == target[field] == route[field], "wrong route")
        require(source["payload"] == target["payload"], "payload mismatch")
        position = (target["rank"], target["expert"], target["row"])
        require(
            type(target["row"]) is int
            and target["row"] >= 0
            and position not in occupied,
            "row collision",
        )
        occupied.add(position)
        edges.append(dict(route=route, row=target["row"], payload=source["payload"]))
    return edges
