#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""pipe-gap-analysis：opmodel trace.json 的 pipe 空泡分解与归因（算子无关）。

用法：
    python pipe_gaps.py <trace.json> [--engine ENGINE] [--pipe M] [--total CYC] [--top 15]

输出四段：
  1. 所选执行实例的逐 pipe 忙碌周期及占比，同一 pipe 的执行区间取并集。
  2. 目标 pipe 的 gap 表（含首段 fill = 首事件前的 [0, first_start) 与
     尾段 drain = (last_end, total]）
  3. 各空闲窗口中的逐 pipe 忙碌比例，按 --min-gap 与 --top 选择窗口。
  4. 全程两条 pipe 的执行区间交集、并集和比值。用就绪、槽位及信用事件核对门控。

单核和原生全核 trace 使用周期时间戳。四层图微秒 trace 使用指令记录的
start_cycle/end_cycle。busy 为物理执行区间的并集长度，全核各实例单独统计。

给定 --total 时核对 trace 末事件与该窗口。分析前对齐输入、硬件与运行身份。
"""

import argparse
import bisect
import json
import math
import re
import sys


# 事件对象抽取：我们的 exporter（tracing/exporter.py json.dump indent=2）
# 产出的事件对象最多一层嵌套（args），字段值无花括号。一条正则 C 级扫全
# 文，比 Python 逐字符括号配对快一个量级（实测 181MB：5.3s → 0.3s）。
# 若对象形态超出假设（更深层嵌套/字符串含花括号），该对象会被切碎，
# 由 load_events 里的 json.loads 回退 + 末尾事件数自检兜底。
_RE_OBJ = re.compile(r"\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}")
_RE_PID = re.compile(r'"pid"\s*:\s*(\d+)')
_RE_TS = re.compile(r'"ts"\s*:\s*([\d.eE+-]+)')
_RE_DUR = re.compile(r'"dur"\s*:\s*([\d.eE+-]+)')
_RE_ARGS_NAME = re.compile(r'"args"\s*:\s*\{[^}]*"name"\s*:\s*"([^"]+)"')
_RE_PH_X = re.compile(r'"ph"\s*:\s*"X"')
_AUX_CATEGORIES = ("slot", "issue_gate", "issue_backpressure", "control_state", "wait")
_AUX_THREADS = (
    "slot/",
    "issue/",
    "control/",
    "transfer/",
    "fixpipe/",
    "l1_to_l0/",
    "outstanding/",
    "gm_read/",
    "execution_wait/",
)
# 普通数字 pid 的指令直接走快路径。字符串线程或疑似辅助类别核对顶层字段。
_RE_CHECK_LANE = re.compile(
    r'"tid"\s*:\s*"|"cat"\s*:\s*"(?:' + "|".join(_AUX_CATEGORIES) + r')"'
)


def _execution_span(event):
    if event.get("cat") in _AUX_CATEGORIES:
        return False
    thread = event.get("tid")
    if isinstance(thread, str) and thread.startswith(_AUX_THREADS):
        return False
    # 共享内存与 BRIF 的内部阶段和父搬运同时导出。
    pid = event["pid"]
    return not (
        isinstance(pid, str)
        and (pid == "HBM" or pid.startswith(("memory/", "brif/")))
        and thread is not None
        and thread == event.get("cat")
    )


def _num(s):
    """整数周期按原值读取，小数保留浮点精度。"""
    try:
        return int(s)
    except ValueError:
        return float(s)


def _cycle_text(cycles):
    if isinstance(cycles, float) and cycles.is_integer():
        return str(int(cycles))
    return str(cycles)


def _physical_tracks(document):
    """原生全核按 pid/tid，四层图按 engine/pipe，固定流水按确切周期区间。"""
    unit = document.get("timestamp_unit") or document.get("metadata", {}).get(
        "timestamp_unit"
    )
    if unit is not None and unit not in ("cycles", "us"):
        raise ValueError(f"不支持的 trace 时间单位 {unit!r}")
    if unit is None and "timeline_cycles" not in document:
        return None
    tracks = {}
    for event in document.get("traceEvents", []):
        if event.get("ph") != "X" or not _execution_span(event):
            continue
        # 普通单核导出按数字 PID 命名流水，即使显式标注周期也沿用该格式。
        if unit == "cycles" and isinstance(event["pid"], int):
            return None
        args = event.get("args", {})
        if unit == "us":
            engine, pipe = args.get("engine"), event.get("cat")
        else:
            engine, pipe = event.get("pid"), event.get("tid")
            # 流水搜索将无物理 pipe 的协议指令导出到 control 轨。
            if unit is None and pipe == "control":
                continue
        if not isinstance(engine, str) or not isinstance(pipe, str):
            raise ValueError("全核指令缺少物理 engine 或 pipe 身份")
        if unit == "cycles":
            start, end = event["ts"], event["ts"] + event["dur"]
        else:
            if "start_cycle" not in args or "end_cycle" not in args:
                raise ValueError(
                    "微秒 trace 需要指令的 args.start_cycle 和 args.end_cycle"
                )
            start, end = args["start_cycle"], args["end_cycle"]
        if not (math.isfinite(start) and math.isfinite(end) and 0 <= start <= end):
            raise ValueError(f"{engine}/{pipe} 的执行区间无效")
        tracks.setdefault((engine, pipe), []).append((start, end))
    if not tracks:
        raise ValueError("全核 trace 无可计时的执行指令")
    for intervals in tracks.values():
        intervals.sort()
    return tracks


def load_events(path):
    """返回各执行轨的有序周期区间，全核轨按 (engine, pipe) 标识。

    全核导出读取格式声明和指令字段。普通单核导出沿用按事件抽取的快路径，
    字段缺失或出现更深嵌套时回退到 JSON 解码。
    """
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    if '"timestamp_unit"' in text or '"timeline_cycles"' in text:
        document = json.loads(text)
        if isinstance(document, dict):
            tracks = _physical_tracks(document)
            if tracks is not None:
                return tracks
    # 自检：每个事件对象都有 "ph" 字段；正则切出的含 "ph" 对象数必须与
    # 全文 "ph" 出现数一致，否则说明对象形态超出 _RE_OBJ 假设（切碎），
    # 整体回退 json.load 慢路径
    objs = _RE_OBJ.findall(text)
    if (
        len(objs) == 1
        and '"traceEvents"' in objs[0]
        or sum('"ph"' in obj for obj in objs) != text.count('"ph"')
    ):
        d = json.loads(text)
        objs = [json.dumps(e) for e in (d["traceEvents"] if isinstance(d, dict) else d)]
    names = {}
    by_pipe = {}
    for raw in objs:
        is_x = _RE_PH_X.search(raw) is not None
        is_pn = "process_name" in raw
        if not (is_x or is_pn):
            continue
        m_pid = _RE_PID.search(raw)
        if is_x:
            m_ts = _RE_TS.search(raw)
            m_dur = _RE_DUR.search(raw)
            if m_pid and m_ts and m_dur and not _RE_CHECK_LANE.search(raw):
                ts = _num(m_ts.group(1))
                by_pipe.setdefault(int(m_pid.group(1)), []).append(
                    (ts, ts + _num(m_dur.group(1)))
                )
                continue
        elif is_pn:
            m_name = _RE_ARGS_NAME.search(raw)
            if m_pid and m_name:
                names[int(m_pid.group(1))] = m_name.group(1)
                continue
        # 回退：完整解析该对象
        e = json.loads(raw)
        if e.get("ph") == "X" and _execution_span(e):
            by_pipe.setdefault(e["pid"], []).append((e["ts"], e["ts"] + e["dur"]))
        elif e.get("name") == "process_name":
            names[e["pid"]] = e["args"]["name"]

    # 只统计执行流水，槽位占用、发射等待及控制状态不属于 pipe 服务。
    auxiliary = {
        pid
        for pid, name in names.items()
        if name.startswith(("slot/", "issue/", "control/"))
    }
    out = {}
    for pid, iv in by_pipe.items():
        if pid in auxiliary:
            continue
        # 同名多 pid（理论上不该有）合并到同一 pipe，与旧口径一致
        out.setdefault(names.get(pid, f"pid{pid}"), []).extend(iv)
    if not out:
        sys.exit("trace.json 无 X（complete）事件")
    for iv in out.values():
        iv.sort()
    return out


def merged_busy(iv):
    """merge 重叠区间后的 busy；同时返回合并后区间列（供 gap 计算）。"""
    out = []
    for a, b in iv:
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return sum(b - a for a, b in out), out


def intersect_len(m1, m2):
    """两条 merged（不重叠、有序）区间列的交集总长。"""
    total = 0
    i = j = 0
    while i < len(m1) and j < len(m2):
        a = max(m1[i][0], m2[j][0])
        b = min(m1[i][1], m2[j][1])
        if a < b:
            total += b - a
        if m1[i][1] < m2[j][1]:
            i += 1
        else:
            j += 1
    return total


class WindowBusy:
    """通过合并区间的前缀和，在 O(log n) 时间内查询窗口 [s, e) 的忙碌时长。"""

    def __init__(self, merged_iv):
        self.iv = merged_iv
        self.starts = [a for a, _ in merged_iv]
        self.ps = [0]  # ps[k] = 前 k 个区间的 busy 和
        for a, b in merged_iv:
            self.ps.append(self.ps[-1] + b - a)

    def _cover(self, x):
        """[0, x) 内的 busy。"""
        i = bisect.bisect_right(self.starts, x)
        if i == 0:
            return 0
        a, b = self.iv[i - 1]  # a <= x 的最后一个区间
        return self.ps[i - 1] + min(b, x) - a

    def query(self, s, e):
        return self._cover(e) - self._cover(s)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("trace")
    ap.add_argument("--engine", help="全核 trace 中的物理执行实例")
    ap.add_argument("--pipe", default="M", help="目标 pipe（默认 M）")
    ap.add_argument(
        "--total",
        type=int,
        default=None,
        help="仿真 total_cycles（缺省取 max(ts+dur)）",
    )
    ap.add_argument("--top", type=int, default=15, help="gap 表最多打印条数")
    ap.add_argument(
        "--min-gap", type=int, default=50, help="参与归因打印的最小 gap 长度（cyc）"
    )
    args = ap.parse_args()

    try:
        tracks = load_events(args.trace)
    except (ValueError, KeyError, TypeError) as exc:
        ap.error(str(exc))
    max_end = max(b for iv in tracks.values() for _, b in iv)
    total = args.total if args.total is not None else max_end
    if total <= 0 or total < max_end:
        ap.error(f"总周期应为正数且覆盖最后一个执行事件（{_cycle_text(max_end)} 周期）")
    engines = sorted({key[0] for key in tracks if isinstance(key, tuple)})
    if engines:
        engine = args.engine or (engines[0] if len(engines) == 1 else None)
        if engine not in engines:
            ap.error(f"请用 --engine 选择物理执行实例，可选 {'、'.join(engines)}")
        by_pipe = {pipe: iv for (owner, pipe), iv in tracks.items() if owner == engine}
        print(f"物理执行实例 {engine}")
    else:
        if args.engine is not None:
            ap.error("当前 trace 按流水 PID 组织，可用 --pipe 选择")
        by_pipe = tracks
    if abs(max_end - total) > 0.05 * total:
        print(
            f"WARNING: 执行末周期={max_end} 与 --total={total} 偏差 "
            f"{abs(max_end - total) / total:.0%}——trace 可能不是你以为的那次 run"
            f"（核对同目录 params.json 的 B/shape/num_groups/num_tasks）",
            file=sys.stderr,
        )

    # 1. 全 pipe busy 表
    print(f"== per-pipe merged busy（total={total} cyc）==")
    merged = {}
    for p in sorted(by_pipe, key=lambda p: -merged_busy(by_pipe[p])[0]):
        b, m = merged_busy(by_pipe[p])
        merged[p] = m
        bar = "#" * int(100 * b / total / 5)
        print(f"  {p:12s} {_cycle_text(b):>8} cyc  {100 * b / total:5.1f}%  {bar}")

    # 2. 目标 pipe gap 表
    if args.pipe not in merged:
        sys.exit(f"pipe {args.pipe!r} 不在 trace 中；已知：{sorted(by_pipe)}")
    m = merged[args.pipe]
    gaps = []
    prev_end = 0
    for a, b in m:
        if a > prev_end:
            gaps.append((prev_end, a, a - prev_end))
        prev_end = b
    if m[-1][1] < total:
        gaps.append((m[-1][1], total, total - m[-1][1]))
    idle = sum(g[2] for g in gaps)
    busy = merged_busy(by_pipe[args.pipe])[0]
    print(
        f"\n== {args.pipe} gap 表（busy {busy} = {100 * busy / total:.1f}%，"
        f"idle {idle} = {100 * idle / total:.1f}%，共 {len(gaps)} 段）=="
    )
    print("  首段 = fill（首事件前），末段 = drain（末事件后）")
    for s, e, length in sorted(gaps, key=lambda g: -g[2])[: args.top]:
        tag = ""
        if s == 0:
            tag = "  [fill]"
        elif e == total:
            tag = "  [drain]"
        print(
            f"  [{_cycle_text(s):>8}, {_cycle_text(e):>8}]  len {_cycle_text(length):>7}  "
            f"({100 * length / idle:4.1f}% of idle){tag}"
        )

    # 3. 逐 gap 归因：窗口内其他 pipe 的 busy%（前缀和 O(log n)/次查询；
    #    打印与 gap 表同受 --top 限制，周期 case 下 big gap 可达数千条）
    others = {p: WindowBusy(v) for p, v in merged.items() if p != args.pipe}
    big = [g for g in gaps if g[2] >= args.min_gap]
    if big:
        shown = sorted(big, key=lambda g: -g[2])[: args.top]
        print(
            f"\n== 逐 gap 归因（len>={args.min_gap} 共 {len(big)} 段，"
            f"按长度 top {len(shown)}，窗口内其他 pipe busy%）=="
        )
        for s, e, length in shown:
            parts = [
                f"{p} {100 * wb.query(s, e) / length:3.0f}%"
                for p, wb in sorted(others.items())
            ]
            print(
                f"  [{_cycle_text(s):>8}, {_cycle_text(e):>8}] {_cycle_text(length):>6} cyc | "
                + "  ".join(parts)
            )

    # 4. 目标 pipe 与其余各 pipe 的 overlap_pct = intersect/union（全 run 口径）
    print(f"\n== {args.pipe} 与各 pipe 的 overlap（intersect/union，全 run 口径）==")
    tgt_m = merged[args.pipe]
    tgt_busy = sum(b - a for a, b in tgt_m)
    for p in sorted(others, key=lambda p: -others[p].ps[-1]):
        ob = others[p].ps[-1]
        inter = intersect_len(tgt_m, others[p].iv)
        union = tgt_busy + ob - inter
        pct = 100 * inter / union if union else 0.0
        print(
            f"  {p:12s} overlap {pct:5.1f}%  交集 {_cycle_text(inter)} / 并集 {_cycle_text(union)} 周期"
        )


if __name__ == "__main__":
    main()
