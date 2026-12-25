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
"""A1-A2：trace 统一口径、空泡、等待与双流水归因。"""

from collections import defaultdict
import argparse
import glob
import itertools
import json
import math
import os
import re
import sys

# ===== trace_core =====
"""trace.json 公共解析内核（triton-simulator-optimizer 采集层→分析层的共享口径）。

本模块是全部 trace 消费脚本的**唯一口径来源**——统一入口 trace_analyze.py
（ratio / busy / overlap / bubble_gap 四板块）与归因类脚本一律从这里 import，
禁止各自复制（历史上的「口径完全一致，不得各自漂移」注释即由本模块收口）。

分层：
  常量层   AUX_PIPES / DEFAULT_PIPE_MAP / ARCH_MULTIBUFFER_DEFAULTS / 等待类判定
  IO 层    load_events / discover_pipes / group_events（识别子核 vs 合并两种结构）
           / load_detail_events（事件级富字段：name/code/detail/pc，归因类脚本用）
  区间层   merge_intervals / total_len / intersect_len / complement_intervals
  组织层   normalize_groups（pipe 归一化）/ select_first_core_subcores / side_of
  口径层   steady_window（稳态窗口）/ analyze_group（四口径统计）/ pick_bound
  环境层   arch_family / detect_soc_safe / load_pipe_map（CLI 公共件）

口径固化（改动必须四脚本同步验证，见各脚本 docstring）：
  - 稳态窗口：t_first = 保留子核 eff（剔 WAIT_FLAG/BAR）事件最小 ts；
              t_end   = 全 X 事件（含全部核）最大结束时刻
  - queue（merged）= 物理队列占用（含等待驻留）；active（eff）= 剔等待类有效活跃
  - 分侧聚合 = 侧内全体子核区间并集（跨核并行只计一次活跃，禁止按子核/pipe 相加）
  - bound 候选剔除 AUX_PIPES 与 SCALAR；SCALAR 居首只标 scalar_dominant
仅依赖 Python 标准库。
"""

# ── 常量层 ────────────────────────────────────────────────────────────────

# 辅助队列，非工作 pipe（busy/bound 口径剔除；PUSHQ=VF/SIMT 类指令泳道，
# USERMARK=用户自定义打点泳道——两者均非工作 pipe）
AUX_PIPES = frozenset({"FLOWCTRL", "CACHEMISS", "ALL", "PUSHQ", "USERMARK"})

# A5 SIMT 指令泳道前缀（msopprof 生成：子核文件为 WARP_<n> 独立泳道，合并文件为
# tid="WARP_<n>"）：SIMT 维度单列统计，剔除出 bound 候选（pipe 级占比对 warp 泳道
# 无意义），但不剔除出 busy——纯 SIMT kernel 的有效工作全在 WARP 泳道上
SIMT_LANE_PREFIX = "WARP_"

# A5 上 VECTOR 按寄存器维度拆分（官方泳道名 RVECLD/RVECEX/RVECST，亦见 VRF*/VREG*
# 变体）——归并 = 区间并集（VF 父级范围与内部 RVEC 不重复统计，禁止按 pipe 相加）。
# PUSHQ = A5 发射队列，属 AUX_PIPES 剔除，不在此归并。
DEFAULT_PIPE_MAP = [(re.compile(r"^(VEC|VRF|VREG|RVEC)"), "VECTOR")]

# arch 默认 multibuffer_mode（掩盖预期列 / 空泡首查提示的分级依据）
ARCH_MULTIBUFFER_DEFAULTS = {
    "A3": {"gm": 4, "l1": 2, "l0c": 1, "ub": 1},
    "A5": {"gm": 2, "l1": 2, "l0c": 1, "ub": 2},
}

# 取指/译码头段事件：生成器为几乎每条指令附带 cache_time=[icacheTick,ccuTick)
# 与 ccu_time=[ccuTick,startTick) 两个 X 事件（subcore_timeline.CollectEvents →
# AddScalarHeadEvents；core_timeline.GenerateEvent 同款，仅 BAR/CACHEMISS 豁免）——
# 非执行本体，进组会把指令间隙填成"活跃"（SCALAR 域指令最密、失真最大），统一剔除
HEAD_EVENT_NAMES = frozenset({"cache_time", "ccu_time"})

WAIT_FLAG_PREFIX = (
    "WAIT_FLAG"  # 空等指令前缀：覆盖 WAIT_FLAG / WAIT_FLAG_DEVI / WAIT_FLAG_DEV
)
# 等设备级变体（驻留 FLOWCTRL 队列）；ph=X 无法区分，须按 name 剔
# A5 块内同步等待：WAIT_INTRA_BLOCK / WAIT_INTRA_BLOCKI（FCInstrTable2A5）。
# IsIntraBlockInstr 分流只存在于 core_timeline（合并路径）；子核文件中它们以
# 真实时长的普通 X 事件出现——属等待非工作，不并入等待口径会静默计入 eff
INTRA_WAIT_PREFIX = "WAIT_INTRA_BLOCK"
SYNC_BLOCK_INSTR = {"BAR"}  # barrier 汇合（精确匹配，非计算）

# WAIT_FLAG detail 串解析：等待方 ← 触发方（FLAGID）
# FLAGID 取 \w+：仿真器多数产出数字 id，但存在非数字 flag 名的实测样本
# （trace_wait_anatomy 历史口径），过窄会静默漏归因
WAIT_DETAIL = re.compile(
    r"PIPE:(?P<pipe>[A-Za-z0-9]+),TRIGGERPIPE:(?P<trig>[A-Za-z0-9]+)(?:,FLAGID:(?P<flag>\w+))?"
)

PIPE_ALIAS = {"VEC": "VECTOR"}  # detail 缩写 → flow cat 全名

# 掩盖对清单（唯一来源）：trace_analyze 的 PPT_PAIRS（报告标签）与
# dual_pipeline_check 的 CANONICAL（双流水判定）都从这里派生——新增/改名一对
# 只改这里，禁止两处各维护一份。泳道名以 msopprof pipeVec_ 为准（CUBE/FIXP）。
PAIR_DEFS = {
    # tag: (pipeA, pipeB, 说明)
    "C_MTE2_MTE1": ("MTE2", "MTE1", "GM搬入×L0装载"),
    "C_MTE1_MAC": ("MTE1", "CUBE", "L0装载×Cube计算"),
    "C_MTE2_MAC": ("MTE2", "CUBE", "GM搬入×Cube计算"),
    "C_MAC_FIXPIPE": ("CUBE", "FIXP", "Cube计算×FIXP排流"),
    "V_MTE2_VEC": ("MTE2", "VECTOR", "GM搬入×Vector计算"),
    "V_VEC_MTE3": ("VECTOR", "MTE3", "Vector计算×搬出"),
}


def is_wait_instr(name):
    """空等指令判定：WAIT_FLAG 前缀匹配（含 _DEVI/_DEV 设备级变体）
    ∪ WAIT_INTRA_BLOCK 前缀（A5 块内同步等待，子核文件为普通 X 事件）。

    实测 200_GDN_vllm trace：WAIT_FLAG_DEVI 占总等待约一半（state 50.2µs vs
    WAIT_FLAG 51.1µs），精确匹配会把它漏进 eff 口径（FLOWCTRL eff 虚高至 95%）。
    """
    return isinstance(name, str) and (
        name.startswith(WAIT_FLAG_PREFIX) or name.startswith(INTRA_WAIT_PREFIX)
    )


# ── IO 层 ─────────────────────────────────────────────────────────────────


def load_events(path):
    """读 trace.json → (displayTimeUnit, traceEvents)。"""
    with open(path) as f:
        d = json.load(f)
    return d.get("displayTimeUnit", "?"), d.get("traceEvents", [])


def discover_pipes(events):
    """metadata（ph=M process_name）→ pid 映射。返回 pid→pipe 名（无映射的 pid 原样）。"""
    m = {}
    for e in events:
        if e.get("ph") == "M" and e.get("name") == "process_name":
            args = e.get("args") or {}
            if "pid" in e and isinstance(args, dict) and args.get("name"):
                m[e["pid"]] = args["name"]
    return m


def group_events(events):
    """识别 trace 结构并按 (子核, pipe) 分组 X 事件。

    返回 (groups, merged_schema, wait_groups, bar_groups, eff_groups)：
      groups:      {(subcore, pipe): [[ts, end], ...]  全部 X 事件（物理队列口径）
      wait_groups: 同结构，仅 WAIT_FLAG 前缀的空等事件
      bar_groups:  同结构，仅 name==BAR 的 barrier 汇合事件
      eff_groups:  同结构，剔除 WAIT_FLAG 与 BAR 后的事件（有效计算口径）；
                   仅含等待/同步的泳道保留空列表，不能回退为队列活跃
      子核文件：subcore="self"，pipe=metadata 映射后的 pid
      合并文件：subcore=pid（coreN.子核N），pipe=tid
    """
    pid2name = discover_pipes(events)
    groups = defaultdict(list)
    wait_groups = defaultdict(list)
    bar_groups = defaultdict(list)
    eff_groups = defaultdict(list)
    merged_schema = False
    for e in events:
        if e.get("ph") != "X" or not isinstance(e.get("ts"), (int, float)):
            continue
        pid = e.get("pid")
        if isinstance(pid, str) and "." in pid:  # 合并文件：pid=coreN.veccoreN
            merged_schema = True
            subcore, pipe = pid, str(e.get("tid"))
        else:
            subcore, pipe = "self", pid2name.get(pid, str(pid))
        ts = float(e["ts"])
        dur = float(e.get("dur") or 0)
        if e.get("name") in HEAD_EVENT_NAMES:  # 取指/译码头段，非执行本体
            continue
        iv = [ts, ts + dur]
        key = (subcore, pipe)
        groups[key].append(iv)
        eff_groups.setdefault(key, [])
        name = e.get("name")
        if is_wait_instr(name):
            wait_groups[key].append(list(iv))
        elif name in SYNC_BLOCK_INSTR:  # BAR
            bar_groups[key].append(list(iv))
        else:
            eff_groups[key].append(iv)
    return groups, merged_schema, wait_groups, bar_groups, eff_groups


def x_span(events):
    """全 X 事件时间跨度 → (t_min, t_end)。无事件返回 None。"""
    complete_events = [
        e
        for e in events
        if e.get("ph") == "X" and isinstance(e.get("ts"), (int, float))
    ]
    if not complete_events:
        return None
    t0 = min(e["ts"] for e in complete_events)
    t1 = max(e["ts"] + float(e.get("dur") or 0) for e in complete_events)
    return t0, t1


def load_detail_events(path):
    """读 trace.json → 事件级富字段列表（等待/阻塞归因类脚本的统一入口）。

    group_events 只留区间（ratio/busy/overlap/bubble 比率类板块足够）；归因类
    脚本还需要 name / code / detail / pc 事件级字段——统一从这里取，禁止各自
    再写一遍 json.load + process_name 解析（trace_wait_anatomy /
    blocking_point_analysis 即经此入口）。

    返回按 ts 排序的 list[dict]：
      ts/te/dur  float（µs）
      subcore    子核文件恒 "self"；合并文件为 pid（coreN.veccoreN）
      pipe       子核文件 = metadata 映射名；合并文件 = tid
      name       指令名（WAIT_FLAG 前缀 / BAR / 计算指令……）
      code       args.code 原文（多行内联帧链不截断，截断是展示层的事）
      detail     args.detail 原文（PIPE:...,TRIGGERPIPE:...,FLAGID:...）
      pc         args.pc_addr（无则 None）
    """
    _unit, events = load_events(path)
    pid2name = discover_pipes(events)
    out = []
    for e in events:
        if e.get("ph") != "X" or not isinstance(e.get("ts"), (int, float)):
            continue
        pid = e.get("pid")
        if isinstance(pid, str) and "." in pid:  # 合并文件：pid=coreN.veccoreN
            subcore, pipe = pid, str(e.get("tid"))
        else:
            subcore, pipe = "self", pid2name.get(pid, str(pid))
        a = e.get("args") or {}
        ts = float(e["ts"])
        dur = float(e.get("dur") or 0)
        if e.get("name") in HEAD_EVENT_NAMES:  # 取指/译码头段，非执行本体
            continue
        out.append(
            {
                "ts": ts,
                "te": ts + dur,
                "dur": dur,
                "subcore": subcore,
                "pipe": pipe,
                "name": str(e.get("name", "")),
                "code": str(a.get("code", "")),
                "detail": str(a.get("detail", "")),
                "pc": a.get("pc_addr"),
            }
        )
    out.sort(key=lambda x: x["ts"])
    return out


# ── 区间层 ────────────────────────────────────────────────────────────────


def merge_intervals(iv):
    """区间归并为互不相交集合（pipe 内并发折叠成墙钟时间线）。"""
    iv = sorted(iv)
    out = []
    for a, b in iv:
        if out and a <= out[-1][1]:
            if b > out[-1][1]:
                out[-1][1] = b
        else:
            out.append([a, b])
    return out


def total_len(iv):
    return sum(b - a for a, b in iv)


def intersect_len(left, right):
    """双指针求两组互不相交区间的交集总时长。"""
    i = j = 0
    s = 0.0
    while i < len(left) and j < len(right):
        a = left[i][0] if left[i][0] > right[j][0] else right[j][0]
        b = left[i][1] if left[i][1] < right[j][1] else right[j][1]
        if b > a:
            s += b - a
        if left[i][1] < right[j][1]:
            i += 1
        else:
            j += 1
    return s


def complement_intervals(busy, a, b):
    """归并区间的补集（[a,b] 内的空泡段）。"""
    gaps = []
    cur = a
    for s, e in busy:
        if s > cur:
            gaps.append([cur, min(s, b)])
        cur = max(cur, e)
        if cur >= b:
            break
    if cur < b:
        gaps.append([cur, b])
    return [g for g in gaps if g[1] - g[0] > 1e-12]


def pair_overlap(iv_a, iv_b):
    """掩盖对重叠度（%）= 交集/min(活跃A,B)——掩盖对计算的唯一实现。

    活跃区间 = 剔等待类后的 eff 区间（调用方负责剔）；分母取 min 而非并集：
    「用时较少一方的活跃被对方覆盖的比例」，避免并集分母惩罚短 pipe。
    输入未归并也可以（内部先归并）。任一侧无有效活跃返回 None。
    消费方：trace_analyze overlap 板块 / dual_pipeline_check.trace_side /
    blocking_point_analysis.pair_analysis。
    """
    ua, ub = merge_intervals(iv_a), merge_intervals(iv_b)
    ta, tb = total_len(ua), total_len(ub)
    if ta <= 0 or tb <= 0:
        return None
    return intersect_len(ua, ub) / min(ta, tb) * 100


# ── 组织层 ────────────────────────────────────────────────────────────────


def normalize_groups(groups, pipe_map):
    """pipe 名归一化：A5 寄存器 pipe → 逻辑 pipe（区间并入同一键，归并=并集）。"""
    out = defaultdict(list)
    for (sc, p), iv in groups.items():
        q = p
        for rx, canon in pipe_map:
            if rx.match(p):
                q = canon
                break
        out[(sc, q)].extend(iv)
    return out


def canonical_of(pipe, pipe_map):
    """单 pipe 名的归一化结果（归并证据用）。"""
    for rx, canon in pipe_map:
        if rx.match(pipe):
            return canon
    return pipe


def select_first_core_subcores(subcore_names):
    """自适应选取第一个核心（core0）的子核：1 个 cubecore + 至多 2 个 veccore。

    不同算子类型采集到的子核/pipe 构成不同（vector 型无 cubecore、cube 型无
    veccore、mix 型 1C+2V 全有，pipe 个数随之变化）——按实际存在的 core0.*
    子核选取，不假设固定数量。返回排序后列表（cube 在前，vec 按序号）。
    """

    def key(name):
        kind = 0 if "cubecore" in name else (1 if "veccore" in name else 2)
        return (kind, name)

    return sorted([s for s in subcore_names if s.startswith("core0.")], key=key)


def op_type_hint(subcore_names):
    """由子核构成推断算子类型（仅提示用）。"""
    has_c = any("cubecore" in s for s in subcore_names)
    has_v = any("veccore" in s for s in subcore_names)
    if has_c and has_v:
        return "mix 型（1C+2V）"
    return "cube 型" if has_c else "vector 型"


def side_of(subcore):
    """子核名 → 侧（C=cubecore / V=veccore），无法判定返回 None。"""
    if "cubecore" in subcore:
        return "C"
    if "veccore" in subcore:
        return "V"
    return None


# ── 口径层 ────────────────────────────────────────────────────────────────


def steady_window(events, eff_groups, keep=None):
    """稳态窗口 → (t_first, t_end)。无 eff 事件返回 None。

    t_first = 保留子核（keep 为 None 时全部）eff 事件最小 ts（prologue 剔除锚点）；
    t_end   = 全 X 事件（含全部核）最大结束时刻。
    """
    span = x_span(events)
    if span is None:
        return None
    _, t_end = span
    eff_iv = [
        iv
        for (sc, _p), ivs in eff_groups.items()
        if keep is None or sc in keep
        for iv in ivs
    ]
    if not eff_iv:
        return None
    t_first = min(a for a, _ in eff_iv)
    return t_first, t_end


def _steady_window_error(t_first, t_end):
    """非有限或非正稳态窗口的统一错误；调用方不得继续计算占比/bound。"""
    if math.isfinite(t_first) and math.isfinite(t_end) and t_end > t_first:
        return None
    return (
        f"非法稳态窗口：t_first={t_first!r}, t_end={t_end!r}；"
        "要求两者均为有限值且 t_end > t_first，不计算占比，不产出 bound 结论"
    )


def analyze_group(
    intervals,
    events_of_pipe,
    span,
    wait_intervals=None,
    eff_intervals=None,
    bar_intervals=None,
):
    """单个 (子核, pipe) 的统计（四个口径）。

    merged_pct：物理队列占用（含 WAIT_FLAG/BAR）→ 空泡率 = 100 − merged_pct
    wait_pct  ：其中 WAIT_FLAG 空等占比（逻辑空泡）
    bar_pct   ：其中 BAR barrier 汇合占比（同步，非计算）
    eff_pct   ：剔除 WAIT_FLAG 与 BAR 的有效活跃（有效计算口径）
    """
    merged = merge_intervals(intervals)
    wait_m = merge_intervals(wait_intervals or [])
    eff_m = merge_intervals(eff_intervals if eff_intervals is not None else intervals)
    bar_m = merge_intervals(bar_intervals or [])
    return {
        "events": events_of_pipe,
        "raw_busy": total_len(intervals),
        "merged_busy": total_len(merged),
        "merged_pct": (total_len(merged) / span * 100) if span > 0 else 0.0,
        "wait_busy": total_len(wait_m),
        "wait_pct": (total_len(wait_m) / span * 100) if span > 0 else 0.0,
        "bar_busy": total_len(bar_m),
        "bar_pct": (total_len(bar_m) / span * 100) if span > 0 else 0.0,
        "eff_busy": total_len(eff_m),
        "eff_pct": (total_len(eff_m) / span * 100) if span > 0 else 0.0,
        "merged": merged,
        "wait_merged": wait_m,
        "bar_merged": bar_m,
        "eff_merged": eff_m,
    }


def pick_bound(pipes_pct, basis=None):
    """bound 候选 = 非 AUX、非 SCALAR、非 SIMT 泳道中占比最高者；返回 (bound_pipe, pct, scalar_dominant)。

    口径全脚本一致：SCALAR 居首只标注、不作 bound（掩盖判定基准）；
    WARP_* SIMT 指令泳道同样剔除——pipe 级占比对 warp 泳道无意义（SIMT 维度
    单列统计），混进来会污染 bound 判定。
    basis 仅作记录透传，不影响选择。
    """
    cand = {
        p: v
        for p, v in pipes_pct.items()
        if p not in AUX_PIPES and p != "SCALAR" and not p.startswith(SIMT_LANE_PREFIX)
    }
    if not cand:
        return None, None, False
    bound = max(cand, key=cand.get)
    scalar_pct = pipes_pct.get("SCALAR")
    scalar_dominant = scalar_pct is not None and scalar_pct > cand[bound]
    return bound, cand[bound], scalar_dominant


# ── 环境层（CLI 公共件）──────────────────────────────────────────────────


def arch_family(soc):
    """SOC 名 → 架构族。950 系 → A5（RegBase），其余 Ascend → A3（membase）。
    无法判定返回 None（arch 预期列留空，不猜测）。
    """
    if not soc:
        return None
    return "A5" if "950" in soc else "A3"


def detect_soc_safe():
    """SOC 探测（detect_soc 封装）：失败返回 None，调用方留空不猜测。"""
    try:
        from board_ops import detect

        return detect()
    except Exception:
        return None


def load_pipe_map(path):
    """--pipe-map 公共解析：JSON [[regex, canonical], ...] 或 {regex: canonical}。

    path 为 None 时返回 DEFAULT_PIPE_MAP。
    """
    if not path:
        return DEFAULT_PIPE_MAP
    with open(path) as f:
        raw = json.load(f)
    items = raw.items() if isinstance(raw, dict) else [tuple(x) for x in raw]
    return [(re.compile(pat), canon) for pat, canon in items]


# ===== trace_analyze =====
"""trace 统一分析（triton-simulator-optimizer 分析层 A1/A2 单入口）。

一次读入 trace.json、一次分组归一化，顺序产出四个板块，落**一份** JSON：

  ratio   每 pipe 活跃区间占比（queue/active 双口径）+ 分侧并集 + bound_pipe
          （仿真口径，瓶颈归因唯一数据口；原 pipe_active_ratio.py）
  busy    稳态 busy ≥95% 单维闸判定（不代表空泡维度整体收敛；原 busy_verify.py）
  overlap pipe 掩盖矩阵 + WAIT_FLAG 归因 + CV 并集重叠（原 pipe_overlap_analysis.py）
  bubble  分侧 bound 候选空泡 ∩ 他 pipe 活跃 → 缺失掩盖对 + 层级 + 首查
          （仅合并 trace；原 bubble_gap_analysis.py）

口径全部来自 trace_ops.py（唯一口径来源），四板块共享同一次解析结果，
禁止各自重读 trace、禁止口径分叉。

用法：
  python3 trace_analyze.py <trace.json> [--json trace_analysis.json]
  python3 trace_analyze.py --dir <OPPROF_*/simulator> [--json out.json]
选项：
  --soc <型号>            A3/A5 判定（缺省自动探测，失败仅留空不猜测）
  --pipe-map <j>          pipe 归一化表（默认 ^(VEC|VRF|VREG|RVEC) → VECTOR）
  --all-cores             保留全部子核（默认聚焦 core0.* 稳态代表）
  --bound-basis queue|active   bound 判定口径（默认 queue）
  --busy-threshold <f>    busy 闸阈值 %（默认 95）
  --threshold <f>         掩盖失效判定阈值 %（默认 10）
  --min-activity <f>      进入掩盖矩阵的最小 pipe 活跃度 %（默认 1）
  --sections a,b,c        只跑指定板块（ratio,busy,overlap,bubble 子集，默认全部）
  --deps                  打印 pipe 依赖图（flow×WAIT×SET 三源交叉 + 传播时延）并退出
                          （取输入清单首个文件）
  --gate                  busy 未达阈值时退出码=3（默认分析脚本 rc 恒 0/2；
                          供流程分支判断用，原 busy_verify rc 语义）
  --show-intervals [PIPE…] / --export-intervals PATH [--max-intervals N]
                          调试：打印/导出各 pipe 原始与归并区间（人工核对用）

输出 JSON 顶层：source / window / pipe_merge / arch_checks / capture /
  ratio / busy / overlap / bubble_gap（各板块结构 = 原独立脚本 JSON 的顶层内容；
  数据缺口一律显式 null + reason，禁止估算填充）。

退出码：0=正常；2=输入不存在 / 无有效事件；--gate 时 busy 未达阈值另返回 3。
仅依赖 Python 标准库 + 本目录 trace_core。
"""


AUX_PIPES = sorted(AUX_PIPES)  # JSON 序列化用有序列表；成员判定不受影响


# ═══════════════════════ 板块 1：ratio（原 pipe_active_ratio）═══════════════


def _pipe_stats(pipes_stats):
    """{pipe: analyze_group 结果} → 报告行（queue/active 双口径）。"""
    return {
        p: {
            "queue_pct": round(s["merged_pct"], 2),
            "active_pct": round(s["eff_pct"], 2),
            "wait_pct": round(s["wait_pct"], 2),
            "bar_pct": round(s["bar_pct"], 2),
            "queue_busy_us": round(s["merged_busy"], 3),
            "active_busy_us": round(s["eff_busy"], 3),
            "events": s["events"],
        }
        for p, s in sorted(pipes_stats.items(), key=lambda kv: -kv[1]["merged_pct"])
    }


def _merged_raw_pipes_of(raw_keys, pipe_map):
    """归并证据：{canonical: [raw_pipe, ...]}——A5 上实际并入 VECTOR 的寄存器 pipe。"""
    out = defaultdict(set)
    for p in raw_keys:
        c = canonical_of(p, pipe_map)
        if c != p:
            out[c].add(p)
    return {c: sorted(v) for c, v in sorted(out.items())}


def _arch_vector_merge_check(arch, merged_raw):
    """A5 显式校验（A5 专属分支）：RegBase 架构上 VECTOR 应由寄存器 pipe
    （RVEC*/VRF*/VREG*）归并而成；A5 且无归并记录 → 告警（口径校准信号）。"""
    if arch != "A5":
        return None
    if merged_raw.get("VECTOR"):
        return None
    return (
        "A5 trace 未发生任何寄存器 pipe 归并（RVEC*/VRF*/VREG* 均未出现）"
        "——VECTOR 占比口径可能不全；请核对实际泳道名，必要时用 "
        "--pipe-map 回填归并表"
    )


def ratio_merged(ctx):
    """合并 trace（全局统一时间轴）→ sides 并集占比 + 分侧/全局 bound。"""
    groups = ctx["groups"]
    if not ctx["merged_schema"]:
        return None, (
            "输入为子核 trace（时间轴仅本子核有效）——分侧跨核并集无意义；"
            "请用 OPPROF 根级合并 trace.json，或 --dir 模式逐子核分析"
        )
    pipe_map, arch = ctx["pipe_map"], ctx["arch"]
    all_cores, bound_basis = ctx["all_cores"], ctx["bound_basis"]
    groups_n = ctx["groups_n"]
    wait_n, bar_n, eff_n = ctx["wait_n"], ctx["bar_n"], ctx["eff_n"]

    keep = (
        sorted({sc for sc, _ in groups_n})
        if all_cores
        else select_first_core_subcores({sc for sc, _ in groups_n})
    )
    keep = [sc for sc in keep if any(k[0] == sc for k in groups_n)]
    if not keep:
        return None, "（聚焦后）无保留子核"
    dropped = len({sc for sc, _ in groups_n}) - len(keep)

    # 全局稳态窗口（t_first 取保留子核 eff 最小 ts，t_end 取全 X 最大结束）
    win = steady_window(ctx["events"], eff_n, keep=set(keep))
    if win is None:
        return None, "无 eff 事件（全为等待/ Barrier？）"
    t_first, t_end = win
    window_error = _steady_window_error(t_first, t_end)
    if window_error:
        return None, window_error
    window = t_end - t_first

    # 子核明细（各自窗口独立）
    subcores = {}
    for sc in keep:
        sgroups = {p: iv for (s, p), iv in groups_n.items() if s == sc}
        sweights = {p: iv for (s, p), iv in wait_n.items() if s == sc}
        sbars = {p: iv for (s, p), iv in bar_n.items() if s == sc}
        seffs = {p: iv for (s, p), iv in eff_n.items() if s == sc}
        if not sgroups:
            continue
        x0 = min(a for ivs in sgroups.values() for a, _ in ivs)
        x1 = max(b for ivs in sgroups.values() for _, b in ivs)
        span = x1 - x0
        stats = {
            p: analyze_group(
                iv, len(iv), span, sweights.get(p), seffs.get(p, iv), sbars.get(p)
            )
            for p, iv in sgroups.items()
        }
        pct = {
            p: s["eff_pct"] if bound_basis == "active" else s["merged_pct"]
            for p, s in stats.items()
        }
        bp, bv, sd = pick_bound(pct, bound_basis)
        subcores[sc] = {
            "window": {
                "t0": round(x0, 3),
                "t1": round(x1, 3),
                "span_us": round(span, 3),
            },
            "pipes": _pipe_stats(stats),
            "bound_pipe": bp,
            "bound_pct": round(bv, 2) if bv is not None else None,
            "scalar_dominant": sd,
        }

    sides = {
        "C": defaultdict(lambda: {"merged": [], "eff": []}),
        "V": defaultdict(lambda: {"merged": [], "eff": []}),
    }
    for (sc, p), iv in groups_n.items():
        if sc not in keep:
            continue
        side = side_of(sc)
        if side:
            sides[side][p]["merged"] += iv
    for (sc, p), iv in eff_n.items():
        if sc not in keep:
            continue
        side = side_of(sc)
        if side:
            sides[side][p]["eff"] += iv

    out_sides = {}
    for side, pdata in sides.items():
        rows = {}
        for p, d in pdata.items():
            if p in AUX_PIPES:
                continue
            merged_m = merge_intervals(d["merged"])
            eff_m = merge_intervals(d["eff"])
            rows[p] = {
                "queue_pct": round(total_len(merged_m) / window * 100, 2),
                "active_pct": round(total_len(eff_m) / window * 100, 2),
                "queue_busy_us": round(total_len(merged_m), 3),
                "active_busy_us": round(total_len(eff_m), 3),
            }
        if not rows:
            continue
        pct = {
            p: r["active_pct"] if bound_basis == "active" else r["queue_pct"]
            for p, r in rows.items()
        }
        bp, bv, sd = pick_bound(pct, bound_basis)
        out_sides[side] = {
            "subcores": sorted(sc for sc in keep if side_of(sc) == side),
            "pipes": dict(sorted(rows.items(), key=lambda kv: -kv[1]["queue_pct"])),
            "bound_pipe": bp,
            "bound_pct": round(bv, 2) if bv is not None else None,
            "scalar_dominant": sd,
        }

    global_bound, global_side, global_pct = None, None, None
    for side, d in out_sides.items():
        if d["bound_pipe"] is None:
            continue
        if global_pct is None or d["bound_pct"] > global_pct:
            global_bound, global_side, global_pct = (
                d["bound_pipe"],
                side,
                d["bound_pct"],
            )

    mr = _merged_raw_pipes_of({p for (_sc, p) in groups}, pipe_map)
    return {
        "window": {
            "t0": round(t_first, 3),
            "t1": round(t_end, 3),
            "span_us": round(window, 3),
        },
        "subcore_focus": ("all" if all_cores else "core0"),
        "dropped_subcores": dropped,
        "sides": out_sides,
        "bound_pipe": (
            {
                "pipe": global_bound,
                "side": global_side,
                "basis": bound_basis,
                "pct": round(global_pct, 2),
            }
            if global_bound
            else None
        ),
        "subcores": subcores,
        "pipe_merge": {
            "rules_applied": [[rx.pattern, c] for rx, c in pipe_map],
            "merged_raw_pipes": mr,
            "rule": "A5 寄存器 pipe 区间并集并入 VECTOR（VF 父级与内部 RVEC "
            "不重复统计，禁止按 pipe 相加）",
        },
        "arch_checks": {"a5_vector_merge": _arch_vector_merge_check(arch, mr)},
        "notes": [
            "queue_pct=队列占用（含 WAIT_FLAG/BAR 驻留），active_pct=剔等待类有效活跃；"
            "两者分母均为 window（t_first=保留子核 eff 最小 ts，t_end=全 X 最大结束）",
            "合并 trace 上 SET_FLAG/WAIT_FLAG 为 B/E 事件（不进 X 分组）→ "
            "wait_pct 恒 0、queue≡active 口径退化，等待期在泳道上表现为空洞；"
            "等待归因请用子核文件（trace_wait_anatomy.py）",
            "分侧 pipes 为侧内全体子核区间并集 / window（跨核并行只计一次活跃）",
            f"bound 判定口径 = {bound_basis}（queue 与 bubble_gap_analysis 一致）；"
            "候选剔除 AUX 与 SCALAR，SCALAR 居首见 scalar_dominant",
            "采集时长敏感：pipe 占比是稳态相对量，window 须覆盖足够迭代；"
            "只消费上游 verdict=complete、artifacts_complete=true 且 execution_complete=true 的数据包。"
            "跨轮须核对 sim_index.json.comparability、"
            "workload/收缩规格、策略与环境，同 timeout 本身不保证可比；"
            "缩分核（cores<N）占比只作相对归因，禁止外推绝对延时",
        ],
    }, None


def _ratio_subcore_ctx(
    groups, wait_n, bar_n, eff_n, raw_pipes, pipe_map, bound_basis="queue"
):
    """单子核 trace 的 ratio（无跨核并集，无全局 bound 口径）。"""
    x0 = min(a for ivs in groups.values() for a, _ in ivs)
    x1 = max(b for ivs in groups.values() for _, b in ivs)
    window_error = _steady_window_error(x0, x1)
    if window_error:
        return {
            "error": window_error,
            "window": None,
            "window_null_reason": window_error,
            "pipes": None,
            "pipes_null_reason": window_error,
            "bound_pipe": None,
            "bound_pct": None,
            "bound_null_reason": window_error,
        }
    span = x1 - x0

    def by_pipe(gr):
        return {p: iv for (s, p), iv in gr.items()}

    waits_p, effs_p, bars_p = by_pipe(wait_n), by_pipe(eff_n), by_pipe(bar_n)
    stats = {
        p: analyze_group(
            iv, len(iv), span, waits_p.get(p), effs_p.get(p, iv), bars_p.get(p)
        )
        for p, iv in by_pipe(groups).items()
    }
    pct = {
        p: s["eff_pct"] if bound_basis == "active" else s["merged_pct"]
        for p, s in stats.items()
    }
    bp, bv, sd = pick_bound(pct, bound_basis)
    mr = _merged_raw_pipes_of(raw_pipes, pipe_map)
    return {
        "window": {"t0": round(x0, 3), "t1": round(x1, 3), "span_us": round(span, 3)},
        "pipes": _pipe_stats(stats),
        "bound_pipe": bp,
        "bound_pct": round(bv, 2) if bv is not None else None,
        "scalar_dominant": sd,
        "pipe_merge": {
            "rules_applied": [[rx.pattern, c] for rx, c in pipe_map],
            "merged_raw_pipes": mr,
        },
        "arch_checks": {"a5_vector_merge": None},  # arch 校验在调用方按 arch 补
    }


# ═══════════════════════ 板块 2：busy（原 busy_verify）══════════════════════


def busy_file(ctx_like, threshold):
    """单 trace（单文件口径）：稳态窗口内每 pipe merged 占用 + 尾部证据。"""
    groups = ctx_like["groups_n"]
    eff_n = ctx_like["eff_n"]
    if not groups:
        return None
    win = steady_window(ctx_like["events"], eff_n)
    if win is None:
        return None
    t_first, t_end = win
    if _steady_window_error(t_first, t_end):
        return None
    last_work_end = {}
    for (sc, _p), iv in groups.items():
        last_work_end[sc] = max(
            last_work_end.get(sc, 0.0), max((b for _, b in iv), default=0.0)
        )
    rows = {}
    for (sc, p), iv in groups.items():
        merged = merge_intervals(iv)
        clip = [[max(a, t_first), b] for a, b in merged if b > t_first]
        busy = total_len(merge_intervals(clip)) / (t_end - t_first) * 100
        rows.setdefault(sc, {})[p] = round(busy, 2)
    return {
        "window_us": round(t_end - t_first, 4),
        "t_first_work": round(t_first, 4),
        "t_end": round(t_end, 4),
        "subcores": rows,
        "last_work_end": last_work_end,
    }


def run_busy_gate(per_file_ctxs, threshold):
    """逐文件判定，整体 = 各子核最差值 → (verdict_dict, worst_entry)。"""
    results, worst = [], None
    for path, r in per_file_ctxs:
        if not r:
            print(f"[警告] {path}: 无有效事件，跳过", file=sys.stderr)
            continue
        subcores = r["subcores"]
        if len(subcores) > 1:
            keep = set(select_first_core_subcores(subcores.keys()))
            subcores = {sc: p for sc, p in subcores.items() if sc in keep}
        for sc, pipes in subcores.items():
            work = {p: b for p, b in pipes.items() if p not in AUX_PIPES} or pipes
            top_p = max(work, key=work.get)
            last_end = r["last_work_end"].get(sc, 0.0)
            tail_pct = (
                max(0.0, (r["t_end"] - last_end) / r["window_us"] * 100)
                if r["window_us"]
                else 0.0
            )
            entry = {
                "file": path,
                "subcore": sc,
                "window_us": r["window_us"],
                "t_first_work": r["t_first_work"],
                "t_end": r["t_end"],
                "tail_idle_pct": round(tail_pct, 2),
                "pipe_busy_pct": dict(sorted(pipes.items(), key=lambda kv: -kv[1])),
                "top_pipe": top_p,
                "top_busy_pct": pipes[top_p],
                "converged": pipes[top_p] >= threshold,
            }
            results.append(entry)
            if worst is None or pipes[top_p] < worst["top_busy_pct"]:
                worst = entry
        print(
            f"[busy] {os.path.basename(path)} 窗口={r['window_us']:.1f}us "
            f"prologue 截止 t={r['t_first_work']:.1f}"
        )
        for sc, pipes in sorted(subcores.items()):
            for p, b in sorted(pipes.items(), key=lambda kv: -kv[1]):
                print(f"    {sc:<22} {p:<10} {b:6.2f}%")
    if not results:
        return None, None
    overall = worst["top_busy_pct"] >= threshold
    ends = [e.get("t_end") for e in results if e.get("t_end")]
    spread = (max(ends) - min(ends)) if len(ends) > 1 else 0.0
    verdict = {
        "threshold_pct": threshold,
        "completion_spread_us": round(spread, 2),
        "overall_converged": overall,
        "overall_top_pipe": worst["top_pipe"],
        "overall_busy_pct": worst["top_busy_pct"],
        "note": (
            "busy 口径=merged 含队列等待；稳态窗口剔除首个工作事件前 prologue；"
            "overall=各子核最差值"
        ),
        "per_subcore": results,
    }
    return verdict, worst


# ═══════════════════════ 板块 3：overlap（原 pipe_overlap_analysis）═════════

# PPT 气泡定位表中的 pipe 对 → 报告标签（存在才计算）
# 泳道名以 sim_dump_parser_task.h pipeVec_ 为准：CUBE / FIXP（无 MAC/FIXPIPE）
# 清单唯一来源 = trace_core.PAIR_DEFS；此处只挑 PPT 表需要的五对（C_MTE2_MAC
# 属 dual_pipeline_check 判定域，不进 PPT 表）。
PPT_PAIRS = {
    frozenset((PAIR_DEFS[tag][0], PAIR_DEFS[tag][1])): f"{tag} 掩盖"
    for tag in (
        "C_MTE2_MTE1",
        "C_MTE1_MAC",
        "C_MAC_FIXPIPE",
        "V_MTE2_VEC",
        "V_VEC_MTE3",
    )
}


def pair_expect(pair, arch):
    """掩盖对 → (存储层级, arch 默认预期, 未形成时首查提示)。

    预期 = 该层级 multibuffer_mode 默认 N>1 即「默认应形成」，N=1 即「默认不形成
    （预期形态，先查配置再查编译器）」。详见 references/compiler-options.md
    「A3/A5 差异附录」。
    """
    lv = ARCH_MULTIBUFFER_DEFAULTS.get(arch) if arch else None
    if pair == frozenset(("MTE2", "MTE1")):
        return (
            "GM/L1",
            "应形成" if lv and lv["l1"] > 1 else "未知",
            "IR 取证（mark / pointer_cast 双参 / 轮换链）",
        )
    if pair == frozenset(("CUBE", "MTE1")):
        return (
            "L1",
            "应形成" if lv and lv["l1"] > 1 else "未知",
            "IR 取证（mark / pointer_cast 双参 / 轮换链）",
        )
    if pair == frozenset(("CUBE", "FIXP")):
        return (
            "L0C",
            "默认不形成（l0c=1，预期形态）" if lv and lv["l0c"] == 1 else "应形成",
            "--multibuffer-mode [(l0c,2)]（先核实下发值）",
        )
    if pair in (frozenset(("VECTOR", "MTE2")), frozenset(("VECTOR", "MTE3"))):
        if lv and lv["ub"] == 1:
            return (
                "UB",
                "默认不形成（ub=1，预期形态）",
                "核实 multibuffer_mode 实际下发值 → [(ub,2)] 加深",
            )
        return (
            "UB",
            "应形成" if lv else "未知",
            "IR 取证（mark / pointer_cast 双参 / 轮换链）",
        )
    return ("", "", "")


def wait_flag_attribution(events, span):
    """WAIT_FLAG 事件按 detail（等待方←触发方, FLAGID）归因，按总时长降序。

    注意：事件自身 pid 与等待方/触发方不保证一致，一律以 detail 字符串为准。
    """
    agg = defaultdict(lambda: [0, 0.0])
    uimm_re = re.compile(r"UIMM:(0x[0-9a-fA-F]+)")
    for e in events:
        if e.get("ph") != "X" or not is_wait_instr(e.get("name")):
            continue
        detail = str((e.get("args") or {}).get("detail", ""))
        m = WAIT_DETAIL.search(detail)
        if m:
            key = (m.group("pipe"), m.group("trig"), m.group("flag"))
        else:
            # 设备级变体（WAIT_FLAG_DEVI/_DEV）：detail 只有 UIMM flag 掩码——
            # 以指令名+UIMM 分组单列，不归入 "?"
            um = uimm_re.search(detail)
            key = (e.get("name"), "(device)", um.group(1) if um else "?")
        agg[key][0] += 1
        agg[key][1] += float(e.get("dur") or 0)
    rows = [
        (k[0], k[1], k[2], v[0], v[1], (v[1] / span * 100) if span > 0 else 0.0)
        for k, v in agg.items()
    ]
    return sorted(rows, key=lambda r: -r[4])


def dependency_graph(events):
    """pipe 间依赖边（三源证据交叉：flow s/t 按 id 配对 × WAIT_FLAG × SET_FLAG）。

    返回行：[(等待方, 触发方, flow数, 时延p50, 时延max, WAIT数, WAIT时长, SET数)]，
    按 WAIT 时长降序（无等待时按 flow 数）。

    方向口径（core_timeline.GetFlowEvents / subcore GetFlowEventsForSeq 源码实证）：
      flow cat = "触发方To等待方"（s 挂在 SET 方、t 挂在 WAIT 方）——解析后须
      对调成 (等待方, 触发方) 才与 WAIT 边同向；
      子核文件 SET/WAIT 为 X 事件；合并文件被分流为 B/E 成对事件（id 配对，
      detail 挂在 B 上）——两形态都要统计，否则合并 trace 上 WAIT/SET 列恒 0。
    """
    src, dst = {}, {}
    wf = defaultdict(lambda: [0, 0.0])
    sf = defaultdict(int)
    flag_be = {}  # 合并 trace B/E 旗语：id -> [edge, begin_ts, is_wait]
    for e in events:
        ph = e.get("ph")
        if ph == "s":
            src[e["id"]] = (e.get("cat"), e["ts"])
        elif ph == "t":
            dst[e["id"]] = (e.get("cat"), e["ts"])
        elif ph == "X" and (
            is_wait_instr(e.get("name")) or e.get("name") == "SET_FLAG"
        ):
            m = WAIT_DETAIL.search(str((e.get("args") or {}).get("detail", "")))
            if not m:
                continue
            edge = (
                PIPE_ALIAS.get(m.group("pipe"), m.group("pipe")),
                PIPE_ALIAS.get(m.group("trig"), m.group("trig")),
            )
            if is_wait_instr(e["name"]):
                wf[edge][0] += 1
                wf[edge][1] += float(e.get("dur") or 0)
            else:
                sf[edge] += 1
        elif ph == "B" and (
            is_wait_instr(e.get("name")) or e.get("name") == "SET_FLAG"
        ):
            m = WAIT_DETAIL.search(str((e.get("args") or {}).get("detail", "")))
            if not m:
                continue
            edge = (
                PIPE_ALIAS.get(m.group("pipe"), m.group("pipe")),
                PIPE_ALIAS.get(m.group("trig"), m.group("trig")),
            )
            flag_be[e.get("id")] = [
                edge,
                float(e.get("ts") or 0),
                is_wait_instr(e.get("name")),
            ]
        elif ph == "E" and e.get("id") in flag_be:
            edge, bts, is_wait = flag_be.pop(e.get("id"))
            if is_wait:
                wf[edge][0] += 1
                wf[edge][1] += max(float(e.get("ts") or 0) - bts, 0.0)
            else:
                sf[edge] += 1
    lat = defaultdict(list)
    for i, (cat, ts) in src.items():
        if i in dst and cat and dst[i][0] == cat:
            trig, _, waiter = cat.partition("To")  # cat = 触发方To等待方
            if waiter:
                lat[
                    (PIPE_ALIAS.get(waiter, waiter), PIPE_ALIAS.get(trig, trig))
                ].append(dst[i][1] - ts)
    edges = set(lat) | set(wf) | set(sf)
    rows = []
    for a, b in edges:
        v = sorted(lat.get((a, b), []))
        rows.append(
            (
                a,
                b,
                len(v),
                v[len(v) // 2] if v else None,
                v[-1] if v else None,
                wf.get((a, b), (0, 0.0))[0],
                wf.get((a, b), (0, 0.0))[1],
                sf.get((a, b), 0),
            )
        )
    return sorted(rows, key=lambda r: (-r[6], -r[2]))


def overlap_file(ctx, threshold, min_activity):
    """单 trace 的掩盖矩阵 + WAIT_FLAG 归因 + CV 并集重叠。

    掩盖口径：活跃区间 = eff（剔 WAIT_FLAG/BAR）归并；重叠度 = 交集/min(活跃A,B)
    ——「用时较少一方的活跃被对方覆盖的比例」，避免并集分母惩罚短 pipe；
    等待指令占队列但非工作，用队列占用口径会把「双方同时在等」误计为掩盖。
    """
    events = ctx["events"]
    groups_n = ctx["groups_n"]
    span_xy = x_span(events)
    if span_xy is None:
        return None
    t0, t1 = span_xy
    span = t1 - t0

    result = {
        "file": ctx["path"],
        "span": span,
        "t0": t0,
        "t1": t1,
        "merged_schema": ctx["merged_schema"],
        "subcores": {},
        "waits": wait_flag_attribution(events, span),
    }

    wait_n, bar_n, eff_n = ctx["wait_n"], ctx["bar_n"], ctx["eff_n"]
    for (subcore, pipe), iv in groups_n.items():
        key = (subcore, pipe)
        result["subcores"].setdefault(subcore, {})[pipe] = analyze_group(
            iv, len(iv), span, wait_n.get(key), eff_n.get(key, iv), bar_n.get(key)
        )

    # 合并文件聚焦 core0.*（子核文件本身就是单子核，无需过滤）
    if ctx["merged_schema"]:
        keep = select_first_core_subcores(result["subcores"].keys())
        dropped = len(result["subcores"]) - len(keep)
        result["subcores"] = {s: result["subcores"][s] for s in keep}
        result["dropped_subcores"] = dropped

    pair_rows = []
    for subcore, pipes in result["subcores"].items():
        active = [
            (p, s["eff_merged"])
            for p, s in pipes.items()
            if span > 0 and s["eff_busy"] / span * 100 >= min_activity
        ]
        for (pa, left), (pb, right) in itertools.combinations(sorted(active), 2):
            ov = pair_overlap(left, right)
            if ov is None:
                ov = 0.0
            key = frozenset((pa, pb))
            level, expect, first_check = pair_expect(key, ctx["arch"])
            pair_rows.append(
                {
                    "subcore": subcore,
                    "pipe_a": pa,
                    "pipe_b": pb,
                    "overlap_pct": ov,
                    "label": PPT_PAIRS.get(key, ""),
                    "level": level,
                    "arch_expect": expect,
                    "first_check": first_check,
                    "hit": ov < threshold,
                }
            )
    result["pairs"] = pair_rows

    # CV 并集重叠（集合口径）：仅合并 trace 具备全局统一时间轴；mix 型才计算
    cube_pipes = {"CUBE", "MTE1", "MTE2", "FIXP"}
    vector_pipes = {"VECTOR", "MTE2", "MTE3"}
    result["cv_union"] = None
    if ctx["merged_schema"]:
        c_iv, v_iv = [], []
        for subcore, pipes in result["subcores"].items():
            if "cubecore" in subcore:
                c_iv += [
                    iv
                    for p, s in pipes.items()
                    if p in cube_pipes
                    for iv in s["eff_merged"]
                ]
            elif "veccore" in subcore:
                v_iv += [
                    iv
                    for p, s in pipes.items()
                    if p in vector_pipes
                    for iv in s["eff_merged"]
                ]
        if c_iv and v_iv:
            cube_intervals = merge_intervals(c_iv)
            vector_intervals = merge_intervals(v_iv)
            inter = intersect_len(cube_intervals, vector_intervals)
            union = total_len(merge_intervals(cube_intervals + vector_intervals))
            result["cv_union"] = {
                "overlap_pct": (inter / union * 100) if union > 0 else 0.0,
                "c_busy": total_len(cube_intervals),
                "v_busy": total_len(vector_intervals),
                "inter": inter,
                "union": union,
                "has_cube": True,
                "has_vec": True,
            }
        elif c_iv or v_iv:
            result["cv_union"] = {
                "overlap_pct": None,
                "has_cube": bool(c_iv),
                "has_vec": bool(v_iv),
                "note": "非 mix 型，无 CV 跨核掩盖对",
            }
    return result


def gap_attribution(pipes, span, t0, t1, min_activity=1.0, top_n=3):
    """每 pipe 空泡归因（打印用）：空泡=活跃补集；覆盖率=他人活跃∩空泡。"""
    act = {
        p: s["eff_merged"]
        for p, s in pipes.items()
        if span > 0 and s["eff_busy"] / span * 100 >= min_activity
    }
    rows = []
    for p, s in pipes.items():
        if p not in act:
            continue
        gaps = complement_intervals(s["eff_merged"], t0, t1)
        bubble = total_len(gaps)
        if bubble <= 0:
            continue
        others = {q: intersect_len(gaps, a) / bubble * 100 for q, a in act.items() if q != p}  # fmt: skip
        union_others = merge_intervals(
            [iv for q, a in act.items() if q != p for iv in a]
        )
        global_idle = (bubble - intersect_len(gaps, union_others)) / bubble * 100
        top = sorted(others.items(), key=lambda kv: -kv[1])[:top_n]
        rows.append(
            (
                p,
                bubble / span * 100 if span > 0 else 0.0,
                [(q, c) for q, c in top if c > 1.0],
                global_idle,
            )
        )
    return sorted(rows, key=lambda r: -r[1])


# ═══════════════════════ 板块 4：bubble（原 bubble_gap_analysis）═══════════


def _fc_ub(arch):
    lv = ARCH_MULTIBUFFER_DEFAULTS.get(arch, {})
    if lv.get("ub", 2) == 1:
        return (
            "核实 multibuffer_mode 实际下发值 → [(ub,2)] 加深（A3 默认 ub=1，预期形态）"
        )
    return "IR 取证（mark / pointer_cast 双参 / 轮换链；A5 默认 ub=2，未形成即异常）"


# 空泡期间在跑的 pipe → (缺失掩盖对判定, 层级, 首查提示)
GAP_MAP = {
    "C": {
        "MTE2": (
            "GM→L1 装载与计算串行",
            "GM/L1",
            "multibuffer_mode 的 gm/l1 层 + IR 取证",
        ),
        "MTE1": ("L1→L0 装载与计算串行", "L1", "multibuffer_mode 的 l1 层 + IR 取证"),
        "MTE3": ("写回与计算串行", "GM", "set_workspace_multibuffer + IR 取证"),
        "FIXP": (
            "累加输出与 mmad 串行",
            "L0C",
            "[(l0c,2)]（两代 arch 默认 l0c=1，预期形态，先核实下发值）",
        ),
        "CUBE": (
            "mmad 与累加输出串行（bound 为 FIXP 时）",
            "L0C",
            "[(l0c,2)]（两代 arch 默认 l0c=1，预期形态，先核实下发值）",
        ),
        "SCALAR": (
            "空泡期间标量发射域在跑",
            "SCALAR",
            "ir_loc_resolver.py 标量降级形态归类（>30% 触发）",
        ),
    },
    "V": {
        "MTE2": ("GM→UB 装载与计算串行", "UB", _fc_ub),
        "MTE3": ("UB→GM 写回与计算串行", "UB", _fc_ub),
        "VECTOR": (
            "向量计算与搬运串行（bound 为搬运 pipe 时）",
            "UB",
            "multibuffer_mode 的 ub 层 + IR 取证",
        ),
        "SCALAR": (
            "空泡期间标量发射域在跑",
            "SCALAR",
            "ir_loc_resolver.py 标量降级形态归类（>30% 触发）",
        ),
    },
}


def _percentile(sorted_vals, q):
    """线性插值分位数（stdlib-only；输入须已排序）。"""
    if not sorted_vals:
        return None
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = (len(sorted_vals) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = pos - lo
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * frac


def _pipe_gap_stats(iv):
    """单 pipe 相邻归并活跃区间的内部空泡分位数。

    口径（msopprof 仓 example/sample_sim_analysis）：区间先归并为互不相交集合，
    gap = next.start - cur.end（只算内部空泡，不含窗口首尾填充/排空段）。
    p50/p90/p99 分离稳态节拍间隙与病态长空洞——官方案例的病根全在 p90+。
    """
    lens = sorted(iv[i + 1][0] - iv[i][1] for i in range(len(iv) - 1))
    if not lens:
        return None
    return {
        "n": len(lens),
        "total_us": round(sum(lens), 4),
        "p50_us": round(_percentile(lens, 0.50), 4),
        "p90_us": round(_percentile(lens, 0.90), 4),
        "p99_us": round(_percentile(lens, 0.99), 4),
        "max_us": round(lens[-1], 4),
    }


def bubble_merged(ctx):
    """分侧 bound 候选 → eff 补集（空泡）∩ 他 pipe 活跃 → 缺失掩盖对 + 层级 + 首查。"""
    if not ctx["merged_schema"]:
        return None, ("需合并 trace.json（全局统一时间轴）；子核文件请看 overlap 板块")
    groups_n, eff_n = ctx["groups_n"], ctx["eff_n"]
    arch = ctx["arch"]
    keep = select_first_core_subcores({sc for sc, _ in groups_n})
    subcores = {sc: {"merged": defaultdict(list), "eff": defaultdict(list)} for sc in keep}  # fmt: skip
    for (sc, p), iv in groups_n.items():
        if sc in subcores:
            subcores[sc]["merged"][p] += iv
    for (sc, p), iv in eff_n.items():
        if sc in subcores:
            subcores[sc]["eff"][p] += iv
    if not subcores:
        return None, "core0.* 子核无事件"

    _, t_end = x_span(ctx["events"])
    all_eff = []
    for subcore in subcores.values():
        for intervals in subcore["eff"].values():
            all_eff.extend(intervals)
    if not all_eff:
        return None, "无 eff 事件"
    t_first = min(a for a, _ in all_eff)
    window_error = _steady_window_error(t_first, t_end)
    if window_error:
        return None, window_error

    # 分侧聚合（V 侧跨全部 veccore 合并）
    sides = {
        "C": {"merged": defaultdict(list), "eff": defaultdict(list), "subcores": []},
        "V": {"merged": defaultdict(list), "eff": defaultdict(list), "subcores": []},
    }
    for sc, d in subcores.items():
        s = side_of(sc)
        if not s:
            continue
        sides[s]["subcores"].append(sc)
        for p, iv in d["merged"].items():
            sides[s]["merged"][p] += iv
        for p, iv in d["eff"].items():
            sides[s]["eff"][p] += iv
    sides = {s: d for s, d in sides.items() if d["subcores"]}

    out_sides = {}
    for s, d in sides.items():
        eff_m = {p: merge_intervals(iv) for p, iv in d["eff"].items() if p not in AUX_PIPES}  # fmt: skip
        merged_pct = {
            p: total_len(merge_intervals(iv)) / (t_end - t_first) * 100
            for p, iv in d["merged"].items()
            if p not in AUX_PIPES
        }
        bound, bound_pct, scalar_dominant = pick_bound(merged_pct)
        if bound is None:
            continue
        gaps = complement_intervals(eff_m.get(bound, []), t_first, t_end)
        gap_len = total_len(gaps)
        span = t_end - t_first
        rows, other_side_cov = [], 0.0
        if gap_len > 1e-12:
            for p, iv in sorted(eff_m.items()):
                if p == bound:
                    continue
                cov = intersect_len(gaps, iv)
                if cov <= 0:
                    continue
                entry = GAP_MAP.get(s, {}).get(p)
                if entry:
                    verdict, level, fc = entry
                    if callable(fc):
                        fc = fc(arch)
                else:
                    verdict, level, fc = (f"空泡期间 {p} 在跑", "待人工归类", "—")
                rows.append(
                    {
                        "pipe": p,
                        "cover_pct": round(cov / gap_len * 100, 2),
                        "cover_us": round(cov, 4),
                        "verdict": verdict,
                        "level": level,
                        "first_check": fc,
                    }
                )
            other = "V" if s == "C" else "C"
            if other in sides:
                other_union = merge_intervals(
                    [
                        iv
                        for p, ivs in sides[other]["eff"].items()
                        if p not in AUX_PIPES
                        for iv in ivs
                    ]
                )
                cov = intersect_len(gaps, other_union)
                other_side_cov = cov / gap_len * 100
                if cov > 0:
                    rows.append(
                        {
                            "pipe": f"{other}_side_union",
                            "cover_pct": round(other_side_cov, 2),
                            "cover_us": round(cov, 4),
                            "verdict": "CV 跨核流水未掩盖（另一侧在跑但本侧空泡）",
                            "level": "跨核",
                            "first_check": "表 B：enable_dynamic_cv_pipeline / "
                            "buf_slot_num_of_* / enable_preload（skew）",
                        }
                    )
        union_all = merge_intervals([iv for p, iv in eff_m.items() for iv in iv])
        global_idle = (
            (gap_len - intersect_len(gaps, union_all)) / gap_len * 100
            if gap_len > 1e-12
            else 0.0
        )
        # 形态补充：① 空泡集中窗口头/尾 10% → 启动/排空/尾块形态，不归稳态同步
        win = t_end - t_first
        if win > 0 and gap_len > 1e-12:
            edge = 0.1 * win
            ht = 0.0
            for a, b in gaps:
                ht += (
                    max(0.0, min(b, t_first + edge) - a) if a < t_first + edge else 0.0
                )
                ht += max(0.0, b - max(a, t_end - edge)) if b > t_end - edge else 0.0
            ht_pct = ht / gap_len * 100
            if ht_pct > 50:
                rows.append(
                    {
                        "pipe": "(head_tail)",
                        "cover_pct": round(ht_pct, 2),
                        "cover_us": round(ht, 4),
                        "verdict": "空泡集中于窗口首/尾 10%：启动/排空/尾块形态",
                        "level": "头尾形态",
                        "first_check": "busy_verdict.json tail_idle/完成差分离头尾；不归稳态同步",
                    }
                )
        # ② 全流水空闲但 SCALAR 活跃 → 发射开销假设
        sc_iv = eff_m.get("SCALAR", [])
        if sc_iv and gap_len > 1e-12:
            sc_cov = intersect_len(gaps, sc_iv) / gap_len * 100
            if sc_cov > 30:
                rows.append(
                    {
                        "pipe": "SCALAR",
                        "cover_pct": round(sc_cov, 2),
                        "cover_us": round(gap_len * sc_cov / 100, 4),
                        "verdict": "空泡期间 SCALAR 活跃：发射/控制开销假设",
                        "level": "SCALAR",
                        "first_check": "ir_loc_resolver.py 标量形态归类",
                    }
                )
        if global_idle > 30:
            rows.append(
                {
                    "pipe": "(global_idle)",
                    "cover_pct": round(global_idle, 2),
                    "cover_us": round(gap_len * global_idle / 100, 4),
                    "verdict": "空泡期间本职侧与对侧均无活跃：等待依赖/跨核同步",
                    "level": "同步层",
                    "first_check": "表 C：sync_solver / EVENT_ID 着色 / "
                    "blocking_point_analysis.py 阻塞点",
                }
            )
        scalar_note = None
        if scalar_dominant:
            scalar_note = (
                f"SCALAR 占比 {merged_pct['SCALAR']:.1f}% 高于 bound 候选 "
                f"——>30% 触发 IR 标量降级分析（ir_loc_resolver.py）"
            )
        # 每 pipe 内部空泡分位数（p50/p90/p99/max）：稳态节拍间隙 vs 病态长空洞
        # （口径来源：msopprof example/sample_sim_analysis——相邻归并活跃区间
        # gap = next.start - cur.end，不含窗口首尾段）
        gap_stats = {}
        for p, iv in sorted(eff_m.items()):
            st = _pipe_gap_stats(iv)
            if st:
                gap_stats[p] = st
        out_sides[s] = {
            "subcores": d["subcores"],
            "bound_candidate": bound,
            "bound_busy_pct": round(merged_pct[bound], 2),
            "scalar_note": scalar_note,
            "bubble_pct": round(gap_len / span * 100, 2) if span > 0 else 0.0,
            "during_gaps": sorted(rows, key=lambda r: -r["cover_pct"]),
            "global_idle_pct": round(global_idle, 2),
            "gap_stats": gap_stats,
        }
    return {
        "window_us": round(t_end - t_first, 4),
        "t_first_work": round(t_first, 4),
        "sides": out_sides,
    }, None


# ═══════════════════════ 调试：区间打印 / 导出 ═════════════════════════════


def show_intervals(ctx, selected, max_show):
    """打印各 pipe 的原始/归并活跃区间与源事件样例，供人工对照原始 trace。"""
    events = ctx["events"]
    pid2name = discover_pipes(events)
    name2pid = {v: k for k, v in pid2name.items()}
    groups, merged_schema = ctx["groups"], ctx["merged_schema"]
    if merged_schema:
        target = sorted({k[0] for k in groups})[0]
        pipe_groups = {k[1]: v for k, v in groups.items() if k[0] == target}
        print(f"[提示] 合并文件结构：展示首个子核 {target}")
    else:
        target = "self"
        pipe_groups = {k[1]: v for k, v in groups.items() if k[0] == "self"}
    selected_set = set(selected) if selected else None
    pipes = [p for p in sorted(pipe_groups) if selected_set is None or p in selected_set]  # fmt: skip
    if not pipes:
        avail = ", ".join(sorted(pipe_groups))
        print(f"[警告] 未匹配到 pipe（可选：{avail}）", file=sys.stderr)
        return
    sample = defaultdict(list)
    for e in events:
        if e.get("ph") != "X" or not isinstance(e.get("ts"), (int, float)):
            continue
        if merged_schema and isinstance(e.get("pid"), str) and "." in e["pid"]:
            sc, pipe = e["pid"], str(e.get("tid"))
        else:
            sc, pipe = "self", pid2name.get(e.get("pid"), str(e.get("pid")))
        if sc == target and pipe in pipes and len(sample[pipe]) < 3:
            sample[pipe].append(e)
    for pipe in pipes:
        iv = pipe_groups.get(pipe) or []
        m = merge_intervals(iv)
        pid_disp = name2pid.get(pipe, "tid") if not merged_schema else "tid"
        print(f"\n== pipe {pipe}（pid={pid_disp} @ {target}）==")
        print(
            f"原始区间 {len(iv)} 条（每条 X 事件 [ts, ts+dur]）→ 归并后 {len(m)} 条，"
            f"归并总长 {total_len(m):.4f}"
        )
        print("  源事件样例（前 3 条，字段与 trace.json 原文一致，可直接对照）:")
        for e in sample.get(pipe, []):
            print(
                f'    {{"ph": "X", "pid": {e.get("pid")!r}, "tid": {e.get("tid")!r}, '
                f'"ts": {e.get("ts")}, "dur": {e.get("dur")}, "name": {e.get("name")!r}}}'
            )
        srt = sorted(iv)
        head = ", ".join(f"[{a:.4f},{b:.4f})" for a, b in srt[:max_show])
        print(f"  原始区间（ts 升序）前 {min(max_show, len(srt))} 条: {head}")
        head_m = ", ".join(f"[{a:.4f},{b:.4f})" for a, b in m[:max_show])
        print(f"  归并区间前 {min(max_show, len(m))} 条: {head_m}")


def export_intervals(ctx, out_path, max_intervals=0):
    """各 pipe 的原始/归并活跃区间导出 JSON，供人工对照原始 trace 验证。"""
    events = ctx["events"]
    pid2name = discover_pipes(events)
    name2pid = {v: k for k, v in pid2name.items()}
    groups, merged_schema = ctx["groups"], ctx["merged_schema"]
    wait_g, bar_g, eff_g = ctx["wait_g"], ctx["bar_g"], ctx["eff_g"]
    data = {
        "file": ctx["path"],
        "merged_schema": merged_schema,
        "note": "raw_intervals 与 ph=X 事件一一对应 [ts, ts+dur]；"
        "merged_intervals 为归并后互不相交活跃时间线；"
        "wait_intervals/effective_intervals 为按等待类拆分的子集（归并后）"
        + (
            f"；每 pipe 仅保留前 {max_intervals} 条（num_* 为全量）"
            if max_intervals
            else ""
        ),
        "pipes": {},
    }
    for (subcore, pipe), iv in sorted(groups.items()):
        key = pipe if not merged_schema else f"{subcore}:{pipe}"
        gkey = (subcore, pipe)
        m = merge_intervals(iv)
        wm = merge_intervals(wait_g.get(gkey, []))
        em = merge_intervals(eff_g.get(gkey, iv))
        bm = merge_intervals(bar_g.get(gkey, []))
        raw_sorted = sorted([a, b] for a, b in iv)
        data["pipes"][key] = {
            "pid": name2pid.get(pipe) if not merged_schema else subcore,
            "num_raw": len(iv),
            "raw_intervals": raw_sorted[:max_intervals]
            if max_intervals
            else raw_sorted,
            "num_merged": len(m),
            "merged_intervals": m[:max_intervals] if max_intervals else m,
            "merged_busy": round(total_len(m), 6),
            "bar_busy": round(total_len(bm), 6),
            "num_wait": len(wait_g.get(gkey, [])),
            "wait_intervals": (wm[:max_intervals] if max_intervals else wm),
            "wait_busy": round(total_len(wm), 6),
            "num_effective": len(eff_g.get(gkey, [])),
            "effective_intervals": (em[:max_intervals] if max_intervals else em),
            "effective_busy": round(total_len(em), 6),
        }
    with open(out_path, "w") as f:
        json.dump(data, f, ensure_ascii=False)
    total_raw = sum(p["num_raw"] for p in data["pipes"].values())
    print(f"[导出] {out_path}  pipes={len(data['pipes'])} 原始区间共 {total_raw} 条")


# ═══════════════════════ 主流程 ═══════════════════════════════════════════


def load_ctx(path, pipe_map, arch, all_cores=False, bound_basis="queue"):
    """一次读入 + 一次分组归一化，产共享上下文（四板块复用）。"""
    _, events = load_events(path)
    groups, merged_schema, wait_g, bar_g, eff_g = group_events(events)
    if not groups:
        return None
    return {
        "path": path,
        "events": events,
        "groups": groups,
        "merged_schema": merged_schema,
        "wait_g": wait_g,
        "bar_g": bar_g,
        "eff_g": eff_g,
        "groups_n": normalize_groups(groups, pipe_map),
        "wait_n": normalize_groups(wait_g, pipe_map),
        "bar_n": normalize_groups(bar_g, pipe_map),
        "eff_n": normalize_groups(eff_g, pipe_map),
        "pipe_map": pipe_map,
        "arch": arch,
        "all_cores": all_cores,
        "bound_basis": bound_basis,
    }


def fmt_md(result):
    """主报告 §3 可直接引用的 Markdown 区块（数字全部来自 JSON 字段）。"""
    lines = []
    ratio = result.get("ratio") or {}
    w = ratio.get("window") or result.get("window") or {}
    if w:
        lines.append(
            f"- window: [{w['t0']}, {w['t1']}) span={w['span_us']} µs"
            f"（{result['source']['schema']}）"
        )
    sides = ratio.get("sides")
    if sides:
        for side in ("C", "V"):
            d = sides.get(side)
            if not d:
                continue
            lines.append(f"\n**{side} 侧**（子核: {', '.join(d['subcores'])}）")
            lines.append("| pipe | queue_pct | active_pct | wait/active 差 |")
            lines.append("|---|---|---|---|")
            for p, r in d["pipes"].items():
                lines.append(
                    f"| {p} | {r['queue_pct']} | {r['active_pct']} | "
                    f"{round(r['queue_pct'] - r['active_pct'], 2)} |"
                )
            b = f"{d['bound_pipe']} ({d['bound_pct']}%)"
            sd = " ⚠SCALAR 居首" if d["scalar_dominant"] else ""
            lines.append(f"\nbound_pipe[{side}] = {b}{sd}")
    bp = ratio.get("bound_pipe")
    if bp:
        lines.append(
            f"\n**全局 bound_pipe = {bp['pipe']}（{bp['side']} 侧, "
            f"{bp['basis']} 口径, {bp['pct']}%）**"
        )
    busy = result.get("busy")
    if busy and busy.get("error"):
        lines.append(f"\n**busy 分析失败：{busy['error']}**")
    elif busy:
        lines.append(
            f"\n**busy 单维闸：{'通过' if busy['overall_converged'] else '未通过'}"
            f"（不代表整体收敛；最差子核 top={busy['overall_top_pipe']} "
            f"busy={busy['overall_busy_pct']}% 阈值={busy['threshold_pct']}%）**"
        )
    bubble = result.get("bubble_gap")
    if bubble and bubble.get("sides"):
        for s, d in bubble["sides"].items():
            lines.append(
                f"\n**{s} 侧空泡**（bound 候选={d['bound_candidate']} "
                f"{d['bound_busy_pct']}%，空泡={d['bubble_pct']}%）"
            )
            for r in d["during_gaps"][:5]:
                lines.append(
                    f"- 空泡期间 {r['pipe']} 覆盖 {r['cover_pct']}%"
                    f"  [{r['level']}] {r['verdict']}"
                )
            gs = d.get("gap_stats") or {}
            if gs:
                top3 = sorted(gs.items(), key=lambda kv: -kv[1]["p90_us"])[:3]
                brief = "；".join(
                    f"{p} p50/p90={v['p50_us']}/{v['p90_us']}µs(n={v['n']})"
                    for p, v in top3
                )
                lines.append(f"- pipe 内部空泡分位数 TOP3（按 p90）：{brief}")
    if ratio.get("sides_null_reason"):
        lines.append(f"\n> sides/bound_pipe = null：{ratio['sides_null_reason']}")
    return "\n".join(lines)


def trace_analyze_main():
    ap = argparse.ArgumentParser(
        description="trace 统一分析：占比+bound / busy / 掩盖矩阵 / 空泡定位"
    )
    ap.add_argument("trace", nargs="?", help="合并 trace.json（全局统一时间轴）")
    ap.add_argument(
        "--dir", help="OPPROF_*/simulator 目录：优先合并 trace.json，缺失逐子核分析"
    )
    ap.add_argument("--json", help="统一结果落盘路径（默认打印不落盘）")
    ap.add_argument(
        "--soc", default=None, help="SOC 型号（缺省自动探测，仅作 arch 标注与预期列）"
    )
    ap.add_argument(
        "--pipe-map",
        default=None,
        help="pipe 归一化表 JSON：[[regex, canonical], ...]（默认 A5 Vector 表）",
    )
    ap.add_argument(
        "--all-cores",
        action="store_true",
        help="保留全部子核（默认聚焦 core0.* 稳态代表）",
    )
    ap.add_argument(
        "--bound-basis",
        choices=["queue", "active"],
        default="queue",
        help="bound 判定口径（默认 queue）",
    )
    ap.add_argument(
        "--busy-threshold", type=float, default=95.0, help="busy 闸阈值 %%（默认 95）"
    )
    ap.add_argument(
        "--threshold", type=float, default=10.0, help="掩盖失效判定阈值 %%（默认 10）"
    )
    ap.add_argument(
        "--min-activity",
        type=float,
        default=1.0,
        help="进入掩盖矩阵的最小 pipe 活跃度 %%（默认 1）",
    )
    ap.add_argument(
        "--sections",
        default="ratio,busy,overlap,bubble",
        help="逗号分隔的板块子集：ratio,busy,overlap,bubble（默认全部）",
    )
    ap.add_argument(
        "--deps",
        action="store_true",
        help="打印 pipe 依赖图（flow×WAIT×SET 三源交叉 + 传播时延）并退出"
        "（取输入清单首个文件）",
    )
    ap.add_argument(
        "--gate", action="store_true", help="busy 未达阈值时退出码=3（供流程分支判断）"
    )
    ap.add_argument("--top", type=int, default=8, help="WAIT_FLAG 归因显示条数")
    ap.add_argument(
        "--show-intervals",
        nargs="*",
        metavar="PIPE",
        default=None,
        help="打印所选 pipe 的原始/归并活跃区间与源事件样例（调试用）",
    )
    ap.add_argument(
        "--export-intervals",
        metavar="PATH",
        help="将各 pipe 完整原始/归并区间导出为 JSON（调试用）",
    )
    ap.add_argument(
        "--max-intervals",
        type=int,
        default=0,
        help="--export-intervals 每 pipe 保留条数（默认 0=全量）",
    )
    ap.add_argument(
        "--max-show",
        type=int,
        default=10,
        help="--show-intervals 每段显示条数（默认 10）",
    )
    args = ap.parse_args()
    if not args.trace and not args.dir:
        ap.error("需要 <trace.json> 或 --dir <dir>")

    soc = args.soc or detect_soc_safe()
    arch = arch_family(soc)
    pipe_map = load_pipe_map(args.pipe_map)
    sections = {s.strip() for s in args.sections.split(",") if s.strip()}

    if arch:
        print(
            f"[arch] soc={soc} → {arch}（multibuffer 默认 "
            f"{ARCH_MULTIBUFFER_DEFAULTS[arch]}）"
        )
    elif not soc:
        print(
            "[arch] SOC 探测失败且未传 --soc——arch 预期列留空（请显式指定）",
            file=sys.stderr,
        )

    # ── 输入定位：--dir 优先合并 trace；缺失时逐子核降级 ──
    merged_path = None
    subcore_files = []
    if args.dir:
        cand = os.path.join(args.dir, "trace.json")
        if os.path.isfile(cand):
            merged_path = cand
        subcore_files = sorted(glob.glob(os.path.join(args.dir, "*", "trace.json")))
        if not merged_path and not subcore_files:
            print(
                f"[错误] {args.dir} 下无 trace.json（无合并文件也无子核文件）",
                file=sys.stderr,
            )
            sys.exit(2)
    else:
        if not os.path.isfile(args.trace):
            print(f"[错误] 文件不存在: {args.trace}", file=sys.stderr)
            sys.exit(2)
        merged_path = args.trace

    result = {
        "source": {
            "trace": args.dir or args.trace,
            "schema": None,
            "soc": soc,
            "arch": arch,
        },
        "ratio": None,
        "busy": None,
        "overlap": None,
        "bubble_gap": None,
    }

    # ── 调试出口：--show-intervals / --export-intervals / --deps（取输入清单首个文件）──
    if args.show_intervals is not None or args.export_intervals or args.deps:
        first = merged_path or (subcore_files[0] if subcore_files else None)
        dctx = load_ctx(first, pipe_map, arch) if first else None
        if dctx is None:
            print(f"[错误] {first}: 无有效 X 事件", file=sys.stderr)
            sys.exit(2)
        if args.show_intervals is not None:
            show_intervals(dctx, args.show_intervals, args.max_show)
            return
        if args.export_intervals:
            export_intervals(dctx, args.export_intervals, args.max_intervals)
            return
        span_xy = x_span(dctx["events"])
        span = (span_xy[1] - span_xy[0]) if span_xy else 0
        print(f"pipe 依赖图 @ {first}（span={span:.2f}）：")
        _fmt_deps(dependency_graph(dctx["events"]), span)
        return

    # ── 合并 trace：一次加载，ratio/overlap/bubble 共享 ──
    ctx = None
    if merged_path:
        ctx = load_ctx(merged_path, pipe_map, arch, args.all_cores, args.bound_basis)
        if ctx is None:
            print(f"[错误] {merged_path}: 无有效 X 事件", file=sys.stderr)
            sys.exit(2)
        result["source"]["schema"] = "merged" if ctx["merged_schema"] else "per_subcore"
        n_events = sum(
            1
            for e in ctx["events"]
            if e.get("ph") == "X" and isinstance(e.get("ts"), (int, float))
        )
        result["capture"] = {"total_x_events": n_events}
        if n_events and n_events < 500:
            print(
                f"[警告] 启发式：X 事件仅 {n_events} 条——采集窗口可能过短，"
                f"pipe 占比代表性存疑（跨轮对比须同采集策略）",
                file=sys.stderr,
            )

        if "ratio" in sections:
            r, err = ratio_merged(ctx)
            if err:
                print(f"[ratio] {err}", file=sys.stderr)
                result["ratio"] = {
                    "error": err,
                    "sides": None,
                    "sides_null_reason": err,
                    "bound_pipe": None,
                    "bound_null_reason": err,
                }
            else:
                result["ratio"] = r
        if "overlap" in sections:
            ov = overlap_file(ctx, args.threshold, args.min_activity)
            if ov:
                # 落盘前剥掉区间数组（体大无用，调试走 --export-intervals）
                slim_sub = {
                    sc: {
                        p: {
                            k: v
                            for k, v in s.items()
                            if k
                            not in ("merged", "wait_merged", "bar_merged", "eff_merged")
                        }
                        for p, s in pipes.items()
                    }
                    for sc, pipes in ov["subcores"].items()
                }
                result["overlap"] = {
                    "threshold": args.threshold,
                    "min_activity": args.min_activity,
                    "subcores": slim_sub,
                    "pairs": ov["pairs"],
                    "waits": ov["waits"],
                    "cv_union": ov.get("cv_union"),
                }
        if "bubble" in sections:
            bg, err = bubble_merged(ctx)
            if err:
                print(f"[bubble] {err}", file=sys.stderr)
                result["bubble_gap"] = {
                    "error": err,
                    "sides": None,
                    "sides_null_reason": err,
                }
            else:
                result["bubble_gap"] = bg

    # ── busy：合并 trace 用共享窗口；--dir 无合并时逐子核独立窗口 ──
    if "busy" in sections:
        if merged_path and ctx:
            r = busy_file(ctx, args.busy_threshold)
            verdict, worst = (
                run_busy_gate([(merged_path, r)], args.busy_threshold)
                if r
                else (None, None)
            )
        else:
            # 逐子核文件（各自独立窗口），聚焦 core0.*
            sub_names = [os.path.basename(os.path.dirname(f)) for f in subcore_files]
            keep = select_first_core_subcores(sub_names)
            files = [f for f, s in zip(subcore_files, sub_names) if s in keep]
            per = []
            for f in files:
                fctx = load_ctx(f, pipe_map, arch)
                if fctx:
                    per.append((f, busy_file(fctx, args.busy_threshold)))
            verdict, worst = run_busy_gate(per, args.busy_threshold)
        if verdict is None:
            print("[busy] 没有任何有效结果", file=sys.stderr)
            result["busy"] = {"error": "无有效结果"}
        else:
            result["busy"] = verdict

    # ── --dir 无合并 trace 时，ratio 逐子核降级（sides/bound 显式 null）──
    if not merged_path and "ratio" in sections:
        subcores = {}
        ratio_errors = []
        for f in subcore_files:
            fctx = load_ctx(f, pipe_map, arch, bound_basis=args.bound_basis)
            if not fctx:
                continue
            name = os.path.basename(os.path.dirname(f))
            raw_pipes = {p for (_sc, p) in fctx["groups"]}
            r = _ratio_subcore_ctx(
                fctx["groups_n"],
                fctx["wait_n"],
                fctx["bar_n"],
                fctx["eff_n"],
                raw_pipes,
                pipe_map,
                bound_basis=fctx["bound_basis"],
            )
            subcores[name] = r
            if r.get("error"):
                ratio_errors.append(f"{name}: {r['error']}")
                print(f"[ratio] {name}: {r['error']}", file=sys.stderr)
                continue
            r["arch_checks"] = {
                "a5_vector_merge": _arch_vector_merge_check(
                    arch, r["pipe_merge"]["merged_raw_pipes"]
                )
            }
        if subcores:
            result["ratio"] = {
                "subcores": subcores,
                "sides": None,
                "sides_null_reason": "无合并 trace.json——子核时间轴互不统一，"
                "跨核区间并集无意义；请用 OPPROF 根级合并文件",
                "bound_pipe": None,
                "bound_null_reason": "同 sides_null_reason",
                "notes": [
                    "--dir 降级为逐子核口径：各子核 window 独立，占比不可跨核比较"
                ],
            }
            if ratio_errors:
                err = "；".join(ratio_errors)
                result["ratio"].update(
                    {
                        "error": err,
                        "sides_null_reason": err,
                        "bound_null_reason": err,
                    }
                )
            result["source"]["schema"] = "per_subcore"
        else:
            result["ratio"] = {"error": "子核文件均无有效事件"}

    if not merged_path and "overlap" in sections:
        ovs = []
        for f in subcore_files:
            fctx = load_ctx(f, pipe_map, arch)
            if not fctx:
                continue
            name = os.path.basename(os.path.dirname(f))
            ov = overlap_file(fctx, args.threshold, args.min_activity)
            if ov:
                slim_sub = {
                    sc: {
                        p: {
                            k: v
                            for k, v in s.items()
                            if k
                            not in ("merged", "wait_merged", "bar_merged", "eff_merged")
                        }
                        for p, s in pipes.items()
                    }
                    for sc, pipes in ov["subcores"].items()
                }
                ovs.append(
                    {
                        "subcore": name,
                        "subcores": slim_sub,
                        "pairs": ov["pairs"],
                        "waits": ov["waits"],
                    }
                )
        result["overlap"] = (
            {
                "threshold": args.threshold,
                "min_activity": args.min_activity,
                "per_subcore": ovs,
            }
            if ovs
            else {"error": "无有效结果"}
        )
    if not merged_path and "bubble" in sections and result["bubble_gap"] is None:
        result["bubble_gap"] = {"error": "无合并 trace.json——跨子核交集需全局时间轴"}

    # ── A5 校验告警汇总（stderr）──
    warns = []
    ratio = result.get("ratio") or {}
    top_chk = (ratio.get("arch_checks") or {}).get("a5_vector_merge")
    if top_chk:
        warns.append(top_chk)
    for sc, d in (ratio.get("subcores") or {}).items():
        w = ((d or {}).get("arch_checks") or {}).get("a5_vector_merge")
        if w:
            warns.append(f"{sc}: {w}")
    for w in dict.fromkeys(warns):
        print(f"[警告] A5 校验: {w}", file=sys.stderr)

    if args.json:
        with open(args.json, "w") as f:
            json.dump(result, f, ensure_ascii=False, indent=1)
        print(f"[落盘] {args.json}")
    print(fmt_md(result))

    failed_sections = (("ratio", "ratio"), ("busy", "busy"))
    analysis_failed = any(
        section in sections and (result.get(key) or {}).get("error")
        for section, key in failed_sections
    )
    bubble_error = (result.get("bubble_gap") or {}).get("error", "")
    invalid_bubble_window = "bubble" in sections and "非法稳态窗口" in bubble_error
    if analysis_failed or invalid_bubble_window:
        sys.exit(2)
    if args.gate:
        busy = result.get("busy") or {}
        if not busy.get("overall_converged"):
            sys.exit(3)
    sys.exit(0)


def _fmt_deps(rows, span):
    print(
        f"{'依赖边(等待方 依赖 触发方)':<30}{'flow数':>7}{'时延p50':>9}{'时延max':>9}"
        f"{'WAIT数':>7}{'等待时长':>10}{'占span%':>8}{'SET数':>6}"
    )
    for a, b, n, p50, mx, wcnt, wdur, scnt in rows:
        p50_s = f"{p50:.3f}" if p50 is not None else "-"
        mx_s = f"{mx:.3f}" if mx is not None else "-"
        pct = f"{wdur / span * 100:7.1f}" if span > 0 else "-"
        print(
            f"{a + ' 依赖 ' + b:<30}{n:>7}{p50_s:>9}{mx_s:>9}{wcnt:>7}{wdur:>10.2f}{pct:>8}{scnt:>6}"
        )


# ===== trace_wait_anatomy =====
"""trace_wait_anatomy.py — trace.json 等待归因（ rounds6 实战沉淀 ）。

用法: python3 trace_wait_anatomy.py <trace.json>

输出三段:
  1. WAIT_FLAG 全表（按 等待方pipe/被等PIPE/源码行/FLAGID 聚合）——注意口径:
     大管线(VECTOR/MTE3) dur=等待时长; SCALAR 管道 dur 恒 0, ts=旗语满足时刻
     (该管道不记录等待占用), 其等待须由空档分析(第 2 段)揭示。
  2. 发射侧空档表: SCALAR/SCALARLDST/FLOWCTRL 合并占用区间之间的 >min_gap 空洞,
     每个空档给出: 时长 / 结束时刻的指令(在等谁) / 空档期间各 pipe 占用率。
  3. pipe 活跃速览(merged/eff)。

口径收口：trace 加载 / pid→pipe 映射 / 区间归并 / WAIT_FLAG 前缀判定 /
WAIT_DETAIL 正则一律来自 trace_ops.py（禁止各自复制漂移）。
"""


ISSUE_PIPES = ("SCALAR", "SCALARLDST", "FLOWCTRL")


def load(path):
    """trace_core 事件级入口 + 本脚本展示口径：code 只取首行（内联帧链截断）。"""
    evs = load_detail_events(path)
    for e in evs:
        e["code"] = e["code"].split("\n")[0]
    return evs


def trace_wait_anatomy_main(path, min_gap_ns=50):
    evs = load(path)
    span = (min(e["ts"] for e in evs), max(e["te"] for e in evs))

    print("== 1. WAIT_FLAG 聚合（等待方 ← 被等PIPE, 源码行, FLAGID）==")
    agg = defaultdict(lambda: [0, 0.0])
    for e in evs:
        if not is_wait_instr(e["name"]):
            continue
        m = WAIT_DETAIL.search(e["detail"])
        if not m:
            continue
        key = (e["pipe"], m.group("pipe"), e["code"].split("/")[-1], m.group("flag"))
        agg[key][0] += 1
        agg[key][1] += e["dur"]
    for (wp, tp, code, flag), (c, s) in sorted(agg.items(), key=lambda kv: -kv[1][1]):
        note = " (dur口径:满足时刻)" if wp == "SCALAR" and s == 0 else ""
        print(
            f"  {wp:10s} ← {tp:8s} flag={flag:4s} ×{c:3d} 共{s:8.3f}µs  {code[:50]}{note}"
        )

    print("\n== 2. 发射侧空档（SCALAR 域三队列合并占用 + 空洞归因）==")
    iss = [e for e in evs if e["pipe"] in ISSUE_PIPES]
    iv = merge_intervals([(e["ts"], e["te"]) for e in iss])
    busy = sum(b - a for a, b in iv)
    print(
        f"  发射侧占用 {busy:.2f}µs / span {span[1] - span[0]:.2f}µs = {busy / (span[1] - span[0]) * 100:.0f}%"
    )
    for i in range(len(iv) - 1):
        g0, g1 = iv[i][1], iv[i + 1][0]
        if (g1 - g0) * 1000 < min_gap_ns:
            continue
        # 空档结束时刻的指令
        nxt = next((e for e in iss if e["ts"] >= g1 - 0.002), None)
        # 空档期间各 pipe 占用
        act = {}
        for e in evs:
            if e["pipe"] in ISSUE_PIPES or e["te"] <= g0 or e["ts"] >= g1:
                continue
            act[e["pipe"]] = act.get(e["pipe"], 0) + (
                min(e["te"], g1) - max(e["ts"], g0)
            )
        top = "  ".join(
            f"{p}={v / (g1 - g0) * 100:.0f}%"
            for p, v in sorted(act.items(), key=lambda kv: -kv[1])
            if v > 0
        )
        nxt_s = (
            f"{nxt['name']} @ {nxt['code'].split('/')[-1][:40]} {nxt['detail'][:36]}"
            if nxt
            else "?"
        )
        print(
            f"  空档 {g0:8.3f}->{g1:8.3f} ({(g1 - g0) * 1000:5.0f}ns) 结束时: {nxt_s}"
        )
        print(f"           期间: {top}")

    print("\n== 3. pipe 活跃速览 ==")
    for pipe in sorted({e["pipe"] for e in evs}):
        pe = [e for e in evs if e["pipe"] == pipe]
        ivp = merge_intervals([(e["ts"], e["te"]) for e in pe])
        merged_pct = sum(b - a for a, b in ivp) / (span[1] - span[0]) * 100
        eff = [
            e
            for e in pe
            if not is_wait_instr(e["name"]) and e["name"] not in SYNC_BLOCK_INSTR
        ]
        eff_pct = (
            sum(b - a for a, b in merge_intervals([(e["ts"], e["te"]) for e in eff]))
            / (span[1] - span[0])
            * 100
            if eff
            else 0
        )
        print(f"  {pipe:11s} merged={merged_pct:5.1f}%  eff={eff_pct:5.1f}%")

    print("\n== 4. 双流水阻塞 flag 定位（pc 级轮转判定，判定参考 §4 严格口径）==")
    print(
        "   判据: 同一 pc 的同一 WAIT_FLAG 跨迭代交替 ≥2 个 FLAG id = 乒乓（多份缓冲）;"
    )
    print("         恒定单 ID 且等待非零 = 单缓冲同步点 = 双流水阻塞点。")
    print("   ⚠ SCALAR 管道 dur 恒 0（记录的是旗语满足时刻），其等待须看第 2 段空档。")
    bypc = defaultdict(list)
    for e in evs:
        if not is_wait_instr(e["name"]):
            continue
        m = WAIT_DETAIL.search(e["detail"])
        if not m:
            continue
        pc = e["pc"] if e["pc"] is not None else "?"
        bypc[(e["pipe"], m.group("pipe"), pc, e["code"].split("/")[-1])].append(
            (e["ts"], m.group("flag"), e["dur"])
        )
    print(f"   {'等待方←被等':22s} {'IDs 时序':26s} {'总等待':>9s}  判定")
    # 预计算各 pipe 的 eff 活跃区间（剔除 WAIT/BAR），用于"等待期间其它 pipe 是否在干活"
    eff_iv = {}
    for pipe in {e["pipe"] for e in evs}:
        ivp = [
            (e["ts"], e["te"])
            for e in evs
            if e["pipe"] == pipe
            and not is_wait_instr(e["name"])
            and e["name"] not in SYNC_BLOCK_INSTR
        ]
        eff_iv[pipe] = merge_intervals(ivp)
    work_pipes = [p for p in ("MTE2", "MTE3", "RVECLD", "RVECST") if p in eff_iv]
    # trigger 名到工作 pipe 的映射（VEC→RV 向量域）
    trig_map = {
        "VEC": ("RVECLD", "RVECST", "VECTOR"),
        "SCALAR": ("SCALAR", "SCALARLDST"),
    }

    def others_busy(t0, t1, self_pipe, trig_pipe):
        if t1 - t0 <= 0:
            return 0.0
        tot = 0.0
        excl = {self_pipe} | set(trig_map.get(trig_pipe, (trig_pipe,)))
        for p in work_pipes:
            if p in excl:
                continue
            for a, b in eff_iv[p]:
                lo, hi = max(a, t0), min(b, t1)
                if hi > lo:
                    tot += hi - lo
        return min(tot / (t1 - t0), 1.0)

    for (wp_, tp_, pc, code), seq in sorted(
        bypc.items(), key=lambda kv: -sum(x[2] for x in kv[1])
    ):
        ids = [f for _, f, _ in seq]
        uniq = sorted(set(ids))
        total = sum(d for _, _, d in seq)
        rotating = len(uniq) >= 2
        # 等待期间其它工作 pipe 的覆盖率（中位）
        covs = sorted(
            others_busy(t0, t1, wp_, tp_)
            for t0, _, d in seq
            for t1 in [t0 + d]
            if d > 0.001
        )
        cov = covs[len(covs) // 2] if covs else -1
        if rotating and total > 0.05:
            verdict = "✅ 乒乓轮转"
        elif total <= 0.05:
            verdict = "单ID但零等待(无害)"
        elif cov >= 0.5:
            verdict = f"单ID但已被掩盖(等待期其它pipe忙{cov * 100:.0f}%)"
        else:
            verdict = (
                f"★ 单缓冲阻塞点(等待期其它pipe忙{cov * 100:.0f}%)"
                if cov >= 0
                else "★ 单缓冲阻塞点"
            )
        ids_s = " ".join(str(i) for i in ids[:10]) + (" …" if len(ids) > 10 else "")
        print(
            f"   {wp_ + '←' + tp_:22s} {ids_s:26s} {total:8.3f}µs  {verdict}  {code[:40]}"
        )


# ===== blocking_point_analysis =====
"""阻塞点分析 v3（定义：某 pipe 执行时其他 pipe 都在等待 = 独占执行期）。
区间扫描实现：每 pipe 指针推进，O(S*P)。

v3 增强——源码行定位（skill 口径 6b/6c 的脚本化）：
  1. args.code 解析保留 file:line（v2 只取 basename 丢行号）；
     多行 code 为内联帧链，取首个非 internal 帧为主帧，其余计为内联帧数；
     internal:0 为编译器内部标签（标记展示，不作优化靶点）。
  2. 聚合输出 源文件:行 + 源码语句（--no-src 可关）。
  3. 新增「按等待行」与「执行→等待 联合定位」两张表（哪一行在等谁）。
  4. 非 kernel 主源文件的行标 ⚠外部（越界行隔离，口径 6c）。

口径收口（trace_ops.py）：
  - trace 加载 / pid→pipe 映射 = trace_core.load_detail_events（单次加载，
    历史版本 pipe_states 与 main_source_file 各读一遍文件，已并轨）；
  - 等待类判定 = is_wait_instr 前缀匹配（WAIT_FLAG/_DEVI/_DEV 等设备级变体）
    ∪ SYNC_BLOCK_INSTR（BAR 在阻塞语义下算等待——它把本 pipe 卡死）。
    ⚠ 历史版本用精确集合 {"WAIT_FLAG","WAIT_FLAG_DEVI","BAR"}，新出变体
    会被漏算进「执行」侧导致阻塞判定失真，已修复；
  - 区间归并 = merge_intervals。
"""


_INTERNAL = "internal:0"
_FILE_LINES = {}


def parse_code(code):
    """args.code → (primary_full_loc|None, inline_extra:int, internal_only:bool)"""
    lines = [line for line in (code or "").splitlines() if line]
    primary, extra = None, 0
    for line in lines:
        if line.endswith(_INTERNAL):
            continue
        if primary is None:
            primary = line
        else:
            extra += 1
    return primary, extra, (primary is None and bool(lines))


def loc_file_line(full):
    """abspath:line → (abspath, line:int) 或 (None, None)"""
    if not full:
        return None, None
    m = re.match(r"^(.*):(\d+)$", full)
    return (m.group(1), int(m.group(2))) if m else (None, None)


def src_stmt(full, maxlen=56):
    """读取 abspath:line 的源码语句（缓存；不可读返回 ''）。"""
    path, line = loc_file_line(full)
    if not path:
        return ""
    try:
        if path not in _FILE_LINES:
            with open(path, encoding="utf-8", errors="replace") as f:
                _FILE_LINES[path] = f.readlines()
        ls = _FILE_LINES[path]
        if 1 <= line <= len(ls):
            s = ls[line - 1].strip()
            return s if len(s) <= maxlen else s[: maxlen - 1] + "…"
    except Exception:
        pass
    return ""


def fmt_loc(full, main_file, with_src=True):
    """格式化定位标签：basename:line[⚠外部]（+ 语句）。"""
    if not full:
        return "internal"
    path, line = loc_file_line(full)
    if not path:
        return os.path.basename(full)
    tag = f"{os.path.basename(path)}:{line}"
    if main_file and os.path.abspath(path) != main_file:
        tag += "⚠外部"
    if with_src:
        st = src_stmt(full)
        if st:
            tag += f"  | {st}"
    return tag


def subtract(waits, execs):
    """waits 区间去掉与 execs 的重叠，返回独占等待区间（本脚本独有区间运算）。"""
    out = []
    for a, b in waits:
        cur = a
        for ea, eb in execs:
            if eb <= cur:
                continue
            if ea >= b:
                break
            if ea > cur:
                out.append((cur, min(ea, b)))
            cur = max(cur, eb)
            if cur >= b:
                break
        if cur < b:
            out.append((cur, b))
    return out


def pipe_states(events):
    """事件列表（trace_core.load_detail_events）→
    {pipe: {"exec": raw [(a,b,loc,extra,internal)], "wait": raw [(a,b,(loc,extra))]}}
    """
    pipes = defaultdict(lambda: {"exec": [], "wait": []})
    for e in events:
        a, b = e["ts"], e["te"]
        pipe = e["pipe"]
        if is_wait_instr(e["name"]) or e["name"] in SYNC_BLOCK_INSTR:
            loc, extra, _ = parse_code(e["code"])
            pipes[pipe]["wait"].append((a, b, (loc, extra)))
        else:
            loc, extra, internal = parse_code(e["code"])
            pipes[pipe]["exec"].append((a, b, loc, extra, internal))
    for p in pipes.values():
        p["exec"].sort(key=lambda x: (x[0], x[1]))
        p["wait"].sort(key=lambda x: (x[0], x[1]))
    return pipes


def main_source_file(events):
    """kernel 主源文件 = exec/wait 事件占比最高的源码文件（越界行隔离基准，口径 6c）。"""
    cnt = defaultdict(int)
    for e in events:
        loc, _, _ = parse_code(e["code"])
        path, _ = loc_file_line(loc)
        if path:
            cnt[os.path.abspath(path)] += 1
    return max(cnt.items(), key=lambda kv: kv[1])[0] if cnt else None


MAJOR_CUBECORE = {"CUBE", "MTE1", "MTE2", "FIXP"}  # cube 子核主要工作 pipe
MAJOR_VECCORE = {"VECTOR", "MTE2", "MTE3"}  # vector 子核主要工作 pipe
# FLOWCTRL/SCALAR/SCALARLDST/CACHEMISS 为调度/停泊/辅助 pipe，不参与阻塞判定


def analyze(events, top=8, strict=True):
    """阻塞点聚合。

    strict=True（默认，严格口径）：某 pipe 执行期间，**本子核其余所有主要工作
    pipe 全部处于等待**才算阻塞点——即该 pipe 把整个子核的工作流水全部挡住；
    主要 pipe 若本切片空闲（无等待区间）则不满足"全部被堵"，该切片不计。
    strict=False 为旧宽松口径（≥1 pipe 在等）。
    按阻塞时长降序输出四张表。
    """
    pipes = pipe_states(events)
    all_pipes = set(pipes)
    majors = (MAJOR_CUBECORE & all_pipes) or (MAJOR_VECCORE & all_pipes) or all_pipes
    pipe_states_by_name = {}
    for p, d in pipes.items():
        ex_raw = d["exec"]
        ex_m = merge_intervals([(a, b) for a, b, *_ in ex_raw])
        wa_m = merge_intervals([(a, b) for a, b, _ in d["wait"]])
        wa_only = subtract(wa_m, ex_m)
        pipe_states_by_name[p] = {
            "exec": ex_raw,
            "wait": wa_only,
            "wait_raw": d["wait"],
        }
    pts = set()
    for p in pipe_states_by_name.values():
        for a, b, *_ in p["exec"]:
            pts.add(a)
            pts.add(b)
        for a, b in p["wait"]:
            pts.add(a)
            pts.add(b)
    pts = sorted(pts)
    idx = {p: {"e": 0, "w": 0, "wr": 0} for p in pipe_states_by_name}
    # 第一遍：收集严格切片（按阻塞者分组，留时间戳供周期性判定）
    slices_by_blocker = defaultdict(list)  # (ep, eloc, extra) -> [(t0, dt, waits)]
    for i in range(len(pts) - 1):
        t0, t1 = pts[i], pts[i + 1]
        dt = t1 - t0
        if dt <= 0:
            continue
        execs, waits = [], []
        for p, st in pipe_states_by_name.items():
            ii = idx[p]
            while ii["e"] < len(st["exec"]) and st["exec"][ii["e"]][1] <= t0:
                ii["e"] += 1
            while ii["w"] < len(st["wait"]) and st["wait"][ii["w"]][1] <= t0:
                ii["w"] += 1
            if ii["e"] < len(st["exec"]) and st["exec"][ii["e"]][0] <= t0:
                _a, _b, loc, extra, _internal = st["exec"][ii["e"]]
                execs.append((p, loc, extra))
            elif ii["w"] < len(st["wait"]) and st["wait"][ii["w"]][0] <= t0:
                while (
                    ii["wr"] < len(st["wait_raw"]) and st["wait_raw"][ii["wr"]][1] <= t0
                ):
                    ii["wr"] += 1
                wloc = None
                if ii["wr"] < len(st["wait_raw"]) and st["wait_raw"][ii["wr"]][0] <= t0:
                    wloc = st["wait_raw"][ii["wr"]][2][0]
                waits.append((p, wloc))
        if len(execs) == 1 and waits:
            ep, eloc, eextra = execs[0]
            if strict:
                # 严格：其余所有主要工作 pipe 必须全部在等（任一空闲即不满足"全部被堵"）
                waiting_pipes = {wp for wp, _ in waits}
                if not all(q in waiting_pipes for q in majors if q != ep):
                    continue
            slices_by_blocker[(ep, eloc, eextra)].append((t0, t1, waits))

    # 第二遍：同一阻塞者的相邻切片先合并成"阻塞事件"（同一步内被事件边界切碎的
    # 连续阻塞算一次），再按事件起点判周期——须重复 ≥3 次且间隔大致均匀
    # （一次性/启动期阻塞不算阻塞点；max_interval ≤ 2.5×median_interval）
    def is_periodic(ts):
        if len(ts) < 3:
            return False, 0.0
        ivs = [b - a for a, b in zip(ts, ts[1:])]
        med = sorted(ivs)[len(ivs) // 2]
        if med <= 0:
            return False, 0.0
        return max(ivs) <= med * 2.5 and min(ivs) >= med / 2.5, med

    agg_pipe = defaultdict(float)
    agg_loc = defaultdict(float)  # (pipe, loc, extra) → 周期阻塞总时长
    agg_wait = defaultdict(float)  # (pipe, wait_loc) → 同时长
    agg_joint = defaultdict(float)  # ((ep,eloc),(wp,wloc)) → 时长
    period_info = {}  # (pipe, loc) → (事件数, 周期µs)
    for (ep, eloc, eextra), sls in slices_by_blocker.items():
        # 相邻切片合并为阻塞事件（间隔≤1e-3µs 视为同一事件）
        sls = sorted(sls, key=lambda x: x[0])
        eps = []  # (start, dur, waits_map wp→wloc)
        for t0, t1, waits in sls:
            if eps and t0 - eps[-1][0] - eps[-1][1] <= 1e-3:
                p0, pd0, pw = eps[-1]
                for wp, wloc in waits:
                    pw.setdefault(wp, wloc)
                eps[-1] = (p0, t1 - p0, pw)
            else:
                eps.append((t0, t1 - t0, {wp: wloc for wp, wloc in waits}))
        ts = [e[0] for e in eps]
        ok, med = is_periodic(ts)
        if not ok:
            continue
        n = len(eps)
        dur = sum(d for _, d, _ in eps)
        period_info[(ep, eloc)] = (n, med)
        agg_pipe[ep] += dur
        agg_loc[(ep, eloc, eextra)] += dur
        for t0, dt, waits in eps:
            for wp, wloc in waits.items():
                agg_wait[(wp, wloc)] += dt
                agg_joint[((ep, eloc), (wp, wloc))] += dt
    return {
        "sole_exec_by_pipe": sorted(agg_pipe.items(), key=lambda kv: -kv[1])[:top],
        "sole_exec_by_loc": sorted(agg_loc.items(), key=lambda kv: -kv[1])[:top],
        "wait_by_loc": sorted(agg_wait.items(), key=lambda kv: -kv[1])[:top],
        "joint": sorted(agg_joint.items(), key=lambda kv: -kv[1])[:top],
        "period_info": period_info,
    }


def pair_analysis(events, threshold=10.0, top=6):
    """掩盖失效对（重叠度<阈值%）+ 每侧主导代码行（根因→代码位置）。"""
    pipes = pipe_states(events)
    pipe_states_by_name = {p: [(a, b, loc) for a, b, loc, _, _ in d["exec"]] for p, d in pipes.items()}  # fmt: skip
    span = max(
        (b for line in pipe_states_by_name.values() for a, b, _ in line), default=0.0
    )
    # 噪声管道过滤：活跃 <1% span 不进矩阵（与掩盖矩阵口径一致）
    names = sorted(
        p
        for p, line in pipe_states_by_name.items()
        if sum(b - a for a, b, _ in line) > 0.01 * span
    )

    def top_locs(p, n=3):
        agg = defaultdict(float)
        for a, b, loc in pipe_states_by_name[p]:
            agg[loc] += b - a
        return sorted(agg.items(), key=lambda kv: -kv[1])[:n]

    import itertools

    out = []
    for a, b in itertools.combinations(names, 2):
        ov = pair_overlap(
            [(x, y) for x, y, _ in pipe_states_by_name[a]],
            [(x, y) for x, y, _ in pipe_states_by_name[b]],
        )
        if ov is None:
            continue
        if ov < threshold:
            out.append((a, b, ov, top_locs(a), top_locs(b)))
    out.sort(key=lambda t: t[2])
    return out[:top]


def main_pairs(events, threshold, with_src, main_file):
    print("== 掩盖失效对（活跃区间重叠度<阈值；每侧给主导代码行）==")
    for a, b, ov, la, lb in pair_analysis(events, threshold):
        print(f"  {a} x {b}: 重叠 {ov:.1f}% ★")
        print(
            f"    {a:<10}: "
            + " / ".join(
                f"{fmt_loc(line, main_file, with_src)}({d:.0f}us)" for line, d in la
            )
        )
        print(
            f"    {b:<10}: "
            + " / ".join(
                f"{fmt_loc(line, main_file, with_src)}({d:.0f}us)" for line, d in lb
            )
        )


def blocking_point_analysis_main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("--top", type=int, default=8)
    ap.add_argument("--pairs", action="store_true", help="掩盖失效对 + 代码归因模式")
    ap.add_argument("--threshold", type=float, default=10.0)
    ap.add_argument(
        "--no-src", action="store_true", help="不读取源码语句（大 trace 提速）"
    )
    a = ap.parse_args()
    with_src = not a.no_src
    events = load_detail_events(a.trace)
    main_file = main_source_file(events)
    if a.pairs:
        main_pairs(events, a.threshold, with_src, main_file)
        return
    r = analyze(events, a.top)
    mf = os.path.basename(main_file) if main_file else "?"
    print(
        f"== 阻塞点（严格：1 pipe 独占执行 + 其余主要 pipe 全等待 + 周期重复≥3次）==  [主源文件: {mf}]"
    )
    print("-- 按执行 pipe：")
    for p, dur in r["sole_exec_by_pipe"]:
        print(f"   {p:<12} S{dur:9.1f}")
    print("-- 按执行 pipe + 代码行（源文件:行 + 语句）：")
    for (p, loc, extra), dur in r["sole_exec_by_loc"]:
        tag = fmt_loc(loc, main_file, with_src)
        if extra:
            tag += f" [+{extra}内联帧]"
        pinf = r.get("period_info", {}).get((p, loc))
        tail = f" S{dur:9.1f}" + (f"  ×{pinf[0]} 周期≈{pinf[1]:.2f}µs" if pinf else "")
        print(f"   {p:<12} {tag:<70}{tail}")
    print("-- 按等待 pipe + 等待行（哪一行在等）：")
    for (p, wloc), dur in r["wait_by_loc"]:
        print(f"   {p:<12} {fmt_loc(wloc, main_file, with_src):<70} S{dur:9.1f}")
    print("-- 执行→等待 联合定位（执行方行 ← 等待方行）：")
    for ((ep, eloc), (wp, wloc)), dur in r["joint"]:
        print(f"   {ep} @ {fmt_loc(eloc, main_file, with_src)}")
        print(f"      ← {wp} 等 @ {fmt_loc(wloc, main_file, with_src)}  S{dur:9.1f}")


# ===== dual_pipeline_check =====
"""双流水（double buffering / 软件流水）生效性判定：IR × trace 交叉。

IR 侧口径（依据 /path/AscendNPU-IR/docs，BISHENG/HIVM 权威文档）分两层：
  1. frontend_request（意图）：ttir/ttadapter 中 num_stages>1 循环属性——
     源码 tl.range(num_stages=N) 的**前端请求**，≠ 已落地（实测 triton-ascend 3.2
     的 .ttadapter 仅保留该属性，多缓冲不在此层发生）；
  2. backend_applied（落地）：CVPipelining/PlanMemory 的落地标记——
     {cube_loop}/{vector_loop} 循环属性、set-workspace-multibuffer/
     alloc_workspace、local_alloc/memdesc 多缓冲、insert/extract_slice 乒乓。
     triton-ascend 3.2 的 .ttadapter 实测全部缺失（下游 CANN 编译器完成），
     该层命中即证实；缺失不能证伪（需 trace 侧定实效）。

trace 侧（运行时实效，本 stack 上唯一可靠的"生效"证据）：
  a. 在途并发：pipe 原始忙碌和/归并占用 > 1 ⇒ 同 pipe 多笔在途（传输自身多缓冲）；
  b. 掩盖对重叠度（活跃区间=剔 WAIT_FLAG*/BAR，重叠度=交集/min(活跃)）：
     cube 侧 C_MTE2_MTE1 / C_MTE1_MAC(MTE1×CUBE) / C_MTE2_MAC；
     vec  侧 V_MTE2_VEC(MTE2×VECTOR) / V_VEC_MTE3(VECTOR×MTE3)。

判定（主对 = cube 侧 max(C_MTE1_MAC, C_MTE2_MAC)，vec 侧 V_MTE2_VEC）：
  重叠度 ≥30% → 生效；10–30% → 部分；<10%（掩盖失效线）→ 未生效。

用法:
  dual_pipeline_check.py --dir <OPPROF_*/simulator> [--ir-dir <.triton_cache>] \
      [--kernel _gdnv_state_kernel] [--json out.json]
"""


# 掩盖对清单唯一来源 = trace_core.PAIR_DEFS；此处取双流水判定需要的五对
CANONICAL = {
    tag: PAIR_DEFS[tag]
    for tag in ("C_MTE2_MTE1", "C_MTE1_MAC", "C_MTE2_MAC", "V_MTE2_VEC", "V_VEC_MTE3")
}


def is_wait(name):
    """等待类 = WAIT_FLAG 前缀（含 _DEVI/_DEV 变体）∪ BAR（口径收口 trace_core）。"""
    return is_wait_instr(name) or name in SYNC_BLOCK_INSTR


def load_pipes(trace):
    """→ {pipe: {"raw": Σdur, "act": 活跃区间（剔等待）}}。

    IO 收口 trace_core.load_detail_events（子核/合并两种 schema、pid→pipe
    映射统一），本函数只做 raw/act 分类。
    """
    pipes = defaultdict(lambda: {"raw": 0.0, "act": []})
    for e in load_detail_events(trace):
        p = pipes[e["pipe"]]
        p["raw"] += e["dur"]
        if not is_wait(e["name"]):
            p["act"].append((e["ts"], e["te"]))
    return pipes


def trace_side(simdir):
    """core0 子核（cube/vec 按存在自适应）→ 双流水指标。"""
    res = {"in_flight": {}, "pairs": {}}
    files = sorted(glob.glob(os.path.join(simdir, "core0.*", "trace.json")))
    if not files:
        return None
    for f in files:
        sub = os.path.basename(os.path.dirname(f))
        pipes = load_pipes(f)
        # 在途并发（传输 pipe）
        for pn in ("MTE2", "MTE1"):
            p = pipes.get(pn)
            if not p or not p["act"]:
                continue
            m = merge_intervals(p["act"])
            r = total_len(p["act"])
            key = f"{sub[: sub.rfind('.') + 3]}.{pn}" if "." in sub else f"{sub}.{pn}"
            res["in_flight"].setdefault(key, []).append(
                r / total_len(m) if total_len(m) else 0.0
            )
        # 掩盖对（重叠度唯一实现 = trace_core.pair_overlap）
        for tag, (pa, pb, _) in CANONICAL.items():
            left, right = pipes.get(pa), pipes.get(pb)
            if not left or not right or not left["act"] or not right["act"]:
                continue
            ov = pair_overlap(left["act"], right["act"])
            if ov is None:
                continue
            res["pairs"].setdefault(tag, []).append(ov)
    # 子核取中位数
    res["in_flight"] = {k: sorted(v)[len(v) // 2] for k, v in res["in_flight"].items()}
    res["pairs"] = {k: round(sorted(v)[len(v) // 2], 2) for k, v in res["pairs"].items()}  # fmt: skip
    return res


def dual_pipeline_verdict(tr):
    """C/V 各侧内部双流水判定（重叠率 ≥30% 为达成，<30% 为未达成；无数据为不适用）：
    - C 侧：CUBE 子核内数据搬运与 CUBE 计算的重叠率，取 C_MTE1_MAC 与 C_MTE2_MAC 的较大值；
    - V 侧：VECTOR 子核内数据搬运与 VECTOR 计算的重叠率，取 V_MTE2_VEC；
    """
    if not tr or not tr.get("pairs"):
        return {"level": "无数据", "dims": {}}
    pairs = tr["pairs"]
    dims = {}
    cube_pairs = [p for p in ("C_MTE1_MAC", "C_MTE2_MAC") if p in pairs]
    if cube_pairs:
        best = max(cube_pairs, key=lambda p: pairs[p])
        dims["c"] = {"overlap": pairs[best], "ok": pairs[best] >= 30}
    if "V_MTE2_VEC" in pairs:
        dims["v"] = {"overlap": pairs["V_MTE2_VEC"], "ok": pairs["V_MTE2_VEC"] >= 30}
    n_ok = sum(1 for d in dims.values() if d["ok"])
    lvl = "生效" if n_ok else "未生效"
    return {"level": lvl, "dims": dims}


def _lvl(ov):
    return "生效" if ov >= 30 else ("部分" if ov >= 10 else "未生效")


# BISHENG/HIVM CVPipelining & PlanMemory 落地标记（AscendNPU-IR/docs 权威口径）
BACKEND_MARKERS = {
    "cube_loop": "CVPipelining cube 工作项循环属性",
    "vector_loop": "CVPipelining vector 工作项循环属性",
    "multibuffer": "set-workspace-multibuffer 编译选项",
    "alloc_workspace": "PlanMemory CV 流 Workspace 分配",
    "local_alloc": "多缓冲 local 分配",
    "memdesc": "多缓冲 memdesc",
}
# 编译旋钮（cache <kernel>.json 元数据；比文本标记更可靠——多缓冲开关的后端真值）
COMPILE_KNOBS = [
    "multibuffer",
    "num_stages",
    "num_buffers_warp_spec",
    "set_workspace_multibuffer",
    "enable_dynamic_cv_pipeline",
]


def ir_side(ir_dir, kernel):
    """triton cache → 三层流水化证据。
    frontend_request: num_stages>1 循环数（前端请求）；
    backend_applied: CVPipelining/PlanMemory 落地标记命中清单；
    compile_knobs: <kernel>.json 编译旋钮（multibuffer 等后端开关真值）。
    """
    out = {
        "frontend_num_stages_loops": 0,
        "max_stages": None,
        "backend_markers": {},
        "compile_knobs": {},
        "files": 0,
    }
    if not ir_dir:
        return out
    files = glob.glob(
        os.path.join(ir_dir, "**", f"{kernel}.tta*"), recursive=True
    ) + glob.glob(os.path.join(ir_dir, "**", f"{kernel}.ttir"), recursive=True)
    out["files"] = len(files)
    for f in files:
        try:
            txt = open(f, encoding="utf-8", errors="replace").read()
        except Exception:
            continue
        for m in re.finditer(r"num_stages\s*=\s*(\d+)", txt):
            v = int(m.group(1))
            if v > 1:
                out["frontend_num_stages_loops"] += 1
                out["max_stages"] = max(out["max_stages"] or 0, v)
        for pat in BACKEND_MARKERS:
            if pat in txt:
                out["backend_markers"][pat] = out["backend_markers"].get(
                    pat, 0
                ) + txt.count(pat)
    # 编译旋钮（json 元数据，多变体取"最真值"：multibuffer 任一 True 即 True）
    for jf in glob.glob(os.path.join(ir_dir, "**", f"{kernel}.json"), recursive=True):
        try:
            with open(jf, encoding="utf-8") as fh:
                meta = json.load(fh)
        except Exception:
            continue
        for k in COMPILE_KNOBS:
            v = meta.get(k)
            if v is None:
                continue
            if k == "multibuffer":
                out["compile_knobs"][k] = bool(out["compile_knobs"].get(k) or v)
            elif k not in out["compile_knobs"]:
                out["compile_knobs"][k] = v
    return out


def parse_last_pass(ir_dump_dir, kernel, suffix=""):
    """解析 skill IR 提取产物 <kernel>_last_pass<suffix>.mlir（bishengir 重放 + PlanMemory 后）：
    pointer_cast 字面字节偏移 = 缓冲地址层——同形 memref 的等距偏移群即多缓冲槽位。
    suffix="" 为 run_and_extract 默认口径（--enable-auto-multi-buffer=False）；
    suffix="_mb" 为 A/B 对照口径（True）——两者 diff 即双流水结构是否落地的 IR 证据。
    """
    import re as _re

    f = os.path.join(ir_dump_dir, f"{kernel}_last_pass{suffix}.mlir")
    if not os.path.exists(f):
        return None
    # 全量 dump（双地址 pointer_cast 在中间 pass，last_pass 只有最终地址）
    ff = f + ".full"
    txt_full = (
        open(ff, encoding="utf-8", errors="replace").read()
        if os.path.exists(ff)
        else None
    )
    txt = open(f, encoding="utf-8", errors="replace").read()
    pc = _re.findall(
        r"pointer_cast\(%c(\d+)_i64\)\s*:\s*memref<([^,>]+),\s*#hivm\.address_space<(\w+)>>",
        txt,
    )
    by_key = {}
    for off, shape, space in pc:
        by_key.setdefault((space, shape), set()).add(int(off))
    arenas = []
    for (space, shape), offs in sorted(by_key.items()):
        offs = sorted(offs)
        if len(offs) >= 2:
            deltas = sorted({b - a for a, b in zip(offs, offs[1:])})
            arenas.append(
                {
                    "space": space,
                    "shape": shape,
                    "offsets": offs,
                    "slots": len(offs),
                    "stride_bytes": deltas[0] if len(deltas) == 1 else deltas[:3],
                }
            )
    # 双地址 pointer_cast（多缓冲乒乓对）：同 op 双偏移 + loc 源码行——
    # "同一行代码的同一缓冲拿到两个地址"的直接表达（实测仅在 multibuffer=True 时出现）
    dual = _re.findall(
        r"pointer_cast\(%c(\d+)_i64,\s*%c(\d+)_i64\)\s*:\s*"
        r'memref<([^,>]+),\s*#hivm\.address_space<(\w+)>>\s*loc\("([^"]+)":(\d+):',
        txt_full or txt,
    )
    per_line = {}
    for a, b, shape, space, _f, ln in dual:
        k = (int(ln), shape, space)
        per_line.setdefault(k, []).append(int(b) - int(a))
    dual_lines = [
        {
            "line": k[0],
            "shape": k[1],
            "space": k[2],
            "pairs": len(v),
            "delta_bytes": sorted(set(v)),
        }
        for k, v in sorted(per_line.items())
    ]
    return {
        "pointer_cast_count": len(pc),
        "arenas": arenas,
        "dual_addr_lines": dual_lines,
        "files": os.path.basename(f),
    }


def parse_pass_diff(ir_dump_dir, kernel):
    """解析 Pass 差异采集结果，分别记录执行状态和 IR 是否发生变化。"""
    f = os.path.join(ir_dump_dir, f"{kernel}_pass_diff.txt")
    if not os.path.exists(f):
        return None
    res, cur = {}, None
    for line in open(f, encoding="utf-8", errors="replace"):
        if line.startswith("===== pass="):
            cur = line.strip()[len("===== pass="):]  # fmt: skip
        elif cur and line.startswith("变换:"):
            res[cur] = (
                "有可见变化"
                if "有" in line
                else "无可见变化（原因待确认，不代表执行失败）"
            )
        elif cur and line.startswith("SKIP:"):
            res[cur] = "未执行（编译成功，当前管线不包含该 Pass）"
        elif cur and line.startswith("ERROR:"):
            res[cur] = "执行失败"
    return res or None


def dual_flag_edges(simdir):
    """运行时乒乓签名（pc 级，严格口径）：
    **同一同步点（同一 pc 的 WAIT_FLAG）跨迭代交替使用 ≥2 个 FLAG id**
    = 一个代码位置对应多份缓冲（各自旗标）——双流水乒乓的直接证据。
    注意区分：仅"同一依赖边上有多个 flag"不成立（可能是多条数据流各自的
    单缓冲同步点）；必须同一 pc 交替才算。返回 {边: {pc: [flag ids]}}。
    """
    import re  # noqa: F401  （保留局部 import 习惯；正则本体已收口 trace_core.WAIT_DETAIL）

    out = {}
    for f in sorted(glob.glob(os.path.join(simdir, "core0.*", "trace.json"))):
        pc_flags = {}
        pc_edge = {}
        for e in load_detail_events(f):
            if not is_wait_instr(e["name"]):
                continue
            m = WAIT_DETAIL.search(e["detail"])
            if not m:
                continue
            pc = e["pc"]
            pc_flags.setdefault(pc, set()).add(m.group("flag"))
            pc_edge[pc] = f"{m.group('pipe')}<-{m.group('trig')}"
        for pc, flags in pc_flags.items():
            if len(flags) >= 2:
                out.setdefault(pc_edge[pc], {})[pc] = sorted(flags)
    return out


def dual_pipeline_check_main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="OPPROF_*/simulator 目录")
    ap.add_argument("--ir-dir", default=None, help="triton cache 目录（旋钮/标记检查）")
    ap.add_argument(
        "--ir-dump-dir",
        default=None,
        help="triton-latency-optimizer run_and_extract.sh 产物目录（<kernel>_last_pass.mlir 地址层）",
    )
    ap.add_argument("--kernel", default=None, help="kernel 名（IR 文件匹配）")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()

    tr = trace_side(a.dir)
    vd = dual_pipeline_verdict(tr)
    ir = (
        ir_side(a.ir_dir, a.kernel)
        if (a.ir_dir and a.kernel)
        else {
            "frontend_num_stages_loops": None,
            "backend_markers": {},
            "compile_knobs": {},
        }
    )
    dfe = dual_flag_edges(a.dir) if a.dir else {}
    mb_knob = bool((ir.get("compile_knobs") or {}).get("multibuffer"))
    dims = vd.get("dims") or {}
    parts = []
    for k, name in (("c", "C 侧"), ("v", "V 侧")):
        if k in dims:
            status = "达成" if dims[k]["ok"] else "未达成"
            parts.append(f"{name}重叠率={dims[k]['overlap']}%（{status}）")
    combined = "，".join(parts)
    fail_any = any(k in dims and not dims[k]["ok"] for k in ("c", "v"))
    if fail_any and mb_knob:
        combined += "；多缓冲编译选项为 multibuffer=True，未达成项表示重叠率不足，不表示缺少缓冲"
    out = {
        "trace": tr,
        "verdict": vd,
        "ir": ir,
        "dual_flag_edges": dfe,
        "combined": combined,
    }
    # 地址层（last_pass.mlir，来自 skill IR 提取脚本；best-effort）
    lp = (
        parse_last_pass(a.ir_dump_dir, a.kernel)
        if (a.ir_dump_dir and a.kernel)
        else None
    )
    out["last_pass"] = lp
    # A/B 对照（multibuffer=True 重放）：结构 diff 判定双流水是否落地
    lp_mb = (
        parse_last_pass(a.ir_dump_dir, a.kernel, "_mb")
        if (a.ir_dump_dir and a.kernel)
        else None
    )
    out["last_pass_mb"] = lp_mb
    if lp and lp_mb:
        n_off = sum(x["slots"] for x in lp["arenas"])
        n_on = sum(x["slots"] for x in lp_mb["arenas"])
        out["mb_ab"] = {
            "slots_off": n_off,
            "slots_on": n_on,
            "ptr_cast_off": lp["pointer_cast_count"],
            "ptr_cast_on": lp_mb["pointer_cast_count"],
            "struct_changed": (
                n_off != n_on or lp["pointer_cast_count"] != lp_mb["pointer_cast_count"]
            ),
        }
        ch = out["mb_ab"]["struct_changed"]
        print(
            f"地址层 A/B(multibuffer off→on): 槽位 {n_off}→{n_on}，"
            f"pointer_cast {lp['pointer_cast_count']}→{lp_mb['pointer_cast_count']} ⇒ "
            f"{'双流水结构落地（结构随旋钮变化）' if ch else '旋钮无结构效果（该 kernel 未受 multibuffer 影响）'}"
        )
    # pass 级变换验证（diff_pass.sh 产物，最直接的编译器证据）
    out["pass_diff"] = (
        parse_pass_diff(a.ir_dump_dir, a.kernel) if a.ir_dump_dir else None
    )
    if out["pass_diff"]:
        print("pass 变换:", out["pass_diff"])

    if lp:
        arena_s = "; ".join(
            f"{x['space']}:{x['shape'].split('x')[0]}形×{x['slots']}槽(stride {x['stride_bytes']}B)"
            for x in lp["arenas"][:3]
        )
        print(
            f"地址层(last_pass): pointer_cast×{lp['pointer_cast_count']}"
            + (f"，槽位群: {arena_s}" if arena_s else "")
        )
    print(f"侧内掩盖: {combined}")
    if tr:
        print("掩盖对:", tr["pairs"])
        print(
            "在途并发(raw/merged):",
            {k: round(v, 2) for k, v in tr["in_flight"].items()},
        )
    print("IR 编译旋钮:", ir.get("compile_knobs"))
    print("双flag多缓冲边:", dfe if dfe else "无")
    print("综合判定:", combined)
    if a.json:
        json.dump(out, open(a.json, "w"), ensure_ascii=False, indent=1)
        print(f"[json] {a.json}")


# ===== rvec_idu_anatomy =====
"""rvec_idu_anatomy.py — RVec IDU_BLOCK 阻塞原因归因（A5/dav-3510 专用）。

归因范围（只回答"为什么"，不给优化建议）：
  trace 上 RVEC 泳道出现空洞时，区分空洞的硬件成因——
    A. 发射/寄存器资源压力（指令发不出来）
    B. 供数等待（等 MTE 搬运，属 trace WAIT_FLAG 归因域，本脚本不判）
  IDU_BLOCK 是 A 类的直接计数证据；B 类请回到子核 trace 的 WAIT_FLAG 口径。

数据源：camodel 原始 dump `OPPROF_*/dump/*rvec.IDU.dump`（--dump=true 保留；
Ascend 950 默认 camodel 在线解析不落盘，需显式开 dump）。
格式依据：闭源 camodel 产物，开源 msopprof 仓无解析代码；唯一公开格式依据是
msopprof 仓 example/sample_sim_analysis/README.md 展示的两种行形态——
  1. `PERF IDU_BLOCK ...` 阻塞记录行（官方案例按行计数：优化前 14641 → 优化后 586）
  2. 逐周期 `instr blocked` 行（官方案例按行计数：20546 → 1107）
阻塞原因以自由文本随记录行给出（官方案例实测高频原因：
`OOO no avail phy vreg`（物理向量寄存器耗尽）、
`VEC dispatch number reached`（VEC 发射槽位打满））。
格式未完整公开 → 解析保守：原因原文逐字聚合，不猜未出现过的字段；
识别不到的行不计数、不丢弃（--dump-unknown 可抽查）。

归因分类（reason → 类别，只判资源压力侧细分；证据不足如实标"未分类"）：
  寄存器压力  物理向量寄存器耗尽（no avail phy vreg / vreg / register 字样）
  发射压力    发射槽位/派遣数打满（dispatch ... reached / issue 字样）
  VF 相关     VF 指令级依赖（vf 字样，排除上述两类后）
  未分类      其余原文——保留原文，数量大时提示需要补充格式依据

用法：
  python3 rvec_idu_anatomy.py <OPPROF_*/dump 目录 | 单个 .dump 文件>
          [--json out.json] [--top 10] [--dump-unknown]
"""

# 记录行识别（官方案例展示的两种行形态）
RE_IDU_BLOCK = re.compile(r"PERF\s+IDU_BLOCK", re.IGNORECASE)
RE_INSTR_BLOCKED = re.compile(r"\binstr\s+blocked\b", re.IGNORECASE)

# 阻塞原因抽取：IDU_BLOCK 标记之后的原因短语（剥掉行首时间戳/级别前缀与尾部空白）
RE_REASON_AFTER = re.compile(r"PERF\s+IDU_BLOCK[:\s\-]*(?P<reason>.*)$", re.IGNORECASE)

# 归因分类规则（按优先级；命中即归类，只判资源侧细分）
REASON_CLASSES = [
    (
        "寄存器压力",
        re.compile(r"no avail phy vreg|phy\s*vreg|vreg|register", re.IGNORECASE),
    ),
    ("发射压力", re.compile(r"dispatch|issue", re.IGNORECASE)),
    ("VF 相关", re.compile(r"\bvf\b", re.IGNORECASE)),
]
CLASS_UNCLASSIFIED = "未分类"

# 归因结论阈值：某类占比 ≥60% 判主导；均 <60% 标"混合压力"
DOMINANT_RATIO = 0.6


def find_idu_dumps(path):
    """定位 IDU dump 文件：目录递归找 *IDU*.dump；单文件直接使用。"""
    if os.path.isfile(path):
        return [path]
    hits = []
    for root, _, files in os.walk(path):
        for f in files:
            if "idu" in f.lower() and f.endswith(".dump"):
                hits.append(os.path.join(root, f))
    return sorted(hits)


def core_of(path):
    """从文件名提取核标识（core0.veccore1.rvec.IDU.dump → core0.veccore0；
    提取不到返回文件名）。
    """
    base = os.path.basename(path)
    m = re.match(r"(core\d+\.(?:vec|cube)core\d+)", base)
    return m.group(1) if m else base


def parse_file(path):
    """解析单个 IDU dump：返回 (idu_block 行数, instr_blocked 行数,
    原因→计数 dict, 未识别行样本 list)。
    """
    n_idu = 0
    n_instr_blocked = 0
    reasons = defaultdict(int)
    unknown = []
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if RE_IDU_BLOCK.search(line):
                n_idu += 1
                m = RE_REASON_AFTER.search(line)
                reason = m.group("reason").strip() if m else ""
                reasons[reason if reason else "(无原因文本)"] += 1
            elif RE_INSTR_BLOCKED.search(line):
                n_instr_blocked += 1
    return n_idu, n_instr_blocked, reasons, unknown


def classify(reason):
    for cls, pat in REASON_CLASSES:
        if pat.search(reason):
            return cls
    return CLASS_UNCLASSIFIED


def rvec_idu_verdict(class_counts):
    """归因结论（证据口径，不给建议）：
    - 总阻塞为 0 → 无资源压力证据（空洞成因须回 trace 查供数等待）
    - 单类 ≥60% → 该类主导
    - 其余 → 混合压力
    """
    total = sum(class_counts.values())
    if total == 0:
        return "无 IDU_BLOCK 记录：无发射/寄存器资源压力证据"
    parts = []
    for cls, cnt in sorted(class_counts.items(), key=lambda kv: -kv[1]):
        parts.append(f"{cls} {cnt} ({cnt / total * 100:.0f}%)")
    top_cls, top_cnt = max(class_counts.items(), key=lambda kv: kv[1])
    head = (
        f"{top_cls}主导"
        if top_cnt / total >= DOMINANT_RATIO
        else "混合压力（无单类主导）"
    )
    return f"{head}：" + "，".join(parts)


def rvec_idu_anatomy_main():
    ap = argparse.ArgumentParser(
        description="RVec IDU_BLOCK 阻塞原因归因（A5 专用，归因-only）"
    )
    ap.add_argument("path", help="OPPROF_*/dump 目录或单个 .dump 文件")
    ap.add_argument("--json", help="结果落 JSON 文件")
    ap.add_argument("--top", type=int, default=10, help="高频原因展示条数（默认 10）")
    ap.add_argument(
        "--dump-unknown",
        action="store_true",
        help="打印未分类原因原文样本（默认只计数）",
    )
    args = ap.parse_args()

    files = find_idu_dumps(args.path)
    if not files:
        print(f"未找到 *IDU*.dump：{args.path}")
        print(
            "提示：Ascend 950 默认 camodel 在线解析不落 dump，需 --dump=true 保留；"
            "无 IDU dump 时 RVEC 空洞成因只能走 trace WAIT_FLAG 口径。"
        )
        sys.exit(2)

    per_core = {}
    g_idu = g_blocked = 0
    g_reasons = defaultdict(int)
    for path in files:
        n_idu, n_blocked, reasons, _ = parse_file(path)
        core = core_of(path)
        per_core[core] = {
            "file": os.path.basename(path),
            "idu_block_lines": n_idu,
            "instr_blocked_lines": n_blocked,
            "reasons": dict(reasons),
        }
        g_idu += n_idu
        g_blocked += n_blocked
        for r, c in reasons.items():
            g_reasons[r] += c

    class_counts = defaultdict(int)
    for r, c in g_reasons.items():
        class_counts[classify(r)] += c

    result = {
        "source": "rvec_idu_anatomy",
        "scope": "attribution-only（资源压力侧细分；供数等待回 trace WAIT_FLAG 口径）",
        "files": len(files),
        "idu_block_total": g_idu,
        "instr_blocked_total": g_blocked,
        "class_counts": dict(class_counts),
        "verdict": rvec_idu_verdict(class_counts),
        "top_reasons": sorted(g_reasons.items(), key=lambda kv: -kv[1])[: args.top],
        "per_core": per_core,
    }

    print(f"== RVec IDU 阻塞归因（{len(files)} 个 dump 文件）==")
    print(f"  PERF IDU_BLOCK 总行数: {g_idu}    逐周期 instr blocked 行数: {g_blocked}")
    print(f"  归因结论: {result['verdict']}")
    print(f"\n== 高频阻塞原因 TOP{args.top} ==")
    for reason, cnt in result["top_reasons"]:
        cls = classify(reason)
        print(f"  {cnt:>8d}  [{cls}] {reason[:90]}")
    uncls = [(r, c) for r, c in g_reasons.items() if classify(r) == CLASS_UNCLASSIFIED]
    if uncls:
        print(
            f"\n  ⚠ 未分类原因 {sum(c for _, c in uncls)} 行 / {len(uncls)} 种"
            f"（格式依据仅官方案例两种行形态，未分类不猜语义）"
        )
        if args.dump_unknown:
            for r, c in sorted(uncls, key=lambda kv: -kv[1])[: args.top]:
                print(f"    {c:>8d}  {r[:100]}")
    print("\n== 分核明细 ==")
    for core, d in sorted(per_core.items()):
        print(
            f"  {core:18s} idu_block={d['idu_block_lines']:>8d}  "
            f"instr_blocked={d['instr_blocked_lines']:>8d}"
        )

    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(result, fh, ensure_ascii=False, indent=2)
        print(f"\nJSON 已落盘: {args.json}")


def trace_wait_main():
    ap = argparse.ArgumentParser(
        prog="profiling.py trace wait", description="WAIT_FLAG 等待链解剖"
    )
    ap.add_argument("trace", help="trace.json 路径（或 OPPROF_*/simulator 目录）")
    ap.add_argument(
        "--min-gap-ns", type=int, default=50, help="等待链最小间隔（ns，默认 50）"
    )
    a = ap.parse_args()
    return trace_wait_anatomy_main(a.trace, a.min_gap_ns)
