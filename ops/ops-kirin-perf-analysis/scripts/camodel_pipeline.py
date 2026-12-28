#!/usr/bin/python3
# -*- coding:utf-8 -*-
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Parse Kirin camodel logs and summarize pipeline behaviour.

The Kirin simulator writes cycle-stamped dump files under CAMODEL_LOG_PATH:

  core<M>.veccore<K>.instr_log.dump      vector pipe events (RVECLD/RVECEX/RVECST/RVECSU/PUSHQ)
  core<M>.veccore<K>.instr_popped_log.dump  queue-popped view (used as fallback)
  core<M>.cubecore<K>.instr_log.dump     cube-side pipes (SCALAR/MTE1/MTE2/MTE3/FIXP/CUBE/...)
  core<M>.cubecore<K>.instr_popped_log.dump  queue-popped view (used as fallback)
  core<M>.cubecore<K>.dcache_log.dump    D-cache HIT/MISS, MSHR, BIU requests
  core<M>.cubecore<K>.ifu.icache.log     I-cache fetch events

All pipes (cube-side SCALAR/MTE1/MTE2/MTE3/FIXP/CUBE) compute busy_cycles as the
union of issue->completion intervals (wall-clock busy, matching instr_popped_log
issue cycle to instr_log completion cycle by instruction ID), so busy_ratio
stays <= 1.0 even when instructions queue/overlap. vector_busy.busy_cycles is
the union of PUSHQ issue->completion intervals, i.e. the VF-level window
(in-VF waits included). If the popped log is unavailable, cube-side pipes fall
back to the legacy unique-completion-stamp count and record
busy_cycles_source=completion_stamps.

Instr-log lines are long-format:

  [info] [00001847] (PC: 0x0) MTE2 : (Binary: 0x0) (ID: 7) COPY_GM_TO_L1

Usage:
  python3 camodel_pipeline.py --log-root <camodel-root> --out <analysis-dir>
  python3 camodel_pipeline.py --sim-log <camodel-root>/<case>/sim_log --case-id <case> --out <analysis-dir>
  python3 camodel_pipeline.py --log-root <base-root> --compare <cand-root> --out <analysis-dir>
"""
import argparse
import json
import os
import re
import sys
from collections import Counter, defaultdict

INSTR_LINE_RE = re.compile(
    r"^\[info\] \[(\d+)\] \(PC: (0x[0-9a-fA-F]+)\)\s+([A-Za-z0-9_]+)\s*"
    r"(?::\s*\(Binary: (0x[0-9a-fA-F]+)\)\s*\(ID:\s*(\d+)\)\s*(\S+))?"
)
CYCLE_BODY_AT_RE = re.compile(r"^\[info\]\s+@?(\d+):\s*(.*)$")
CORE_LOG_RE = re.compile(
    r"^(core(\d+))\.(?:veccore|cubecore)(\d+)\.instr(?:_popped)?_log(?:\.\d+)?\.dump$"
)
TASK_DONE_RE = re.compile(r"start:\s*(\d+),\s*tick:\s*(\d+),\s*kernal:")
TASK_TICK_RE = re.compile(r"tick:\s*(\d+),\s*kernal:")
# vector_busy measures VF-level occupancy: union of PUSHQ issue->completion
# intervals (the whole VF window, including in-VF waits).
VEC_BUSY_STAGES = ("PUSHQ",)
# Cube-side pipes whose real wall-clock occupancy is the union of
# issue->completion intervals (so busy_ratio stays <= 1.0 under queuing/overlap).
INTERVAL_PIPES = ("SCALAR", "MTE1", "MTE2", "MTE3", "FIXP", "CUBE")
CORE_METRIC_KEYS = (
    ("MTE1", "mte1"),
    ("MTE2", "mte2"),
    ("MTE3", "mte3"),
    ("FIXP", "fixp"),
    ("CUBE", "cube"),
)


def _dump_parts(path):
    """Return all parts of a dump file in chronological order.

    Simulator uses rotating logs: base.N.dump (oldest), ..., base.2.dump,
    base.1.dump, base.dump (newest/remainder).
    """
    numbered = []
    base = path
    if base.endswith(".dump"):
        stem = base.rsplit(".dump", 1)[0]
        i = 1
        while True:
            p = "%s.%d.dump" % (stem, i)
            if os.path.isfile(p):
                numbered.append(p)
                i += 1
            else:
                break
    elif base.endswith(".log"):
        stem = base.rsplit(".log", 1)[0]
        i = 1
        while True:
            p = "%s.%d.log" % (stem, i)
            if os.path.isfile(p):
                numbered.append(p)
                i += 1
            else:
                break
    numbered.reverse()
    parts = list(numbered)
    if os.path.isfile(base):
        parts.append(base)
    return parts


def _iter_dump_lines(path):
    """Iterate lines from all parts of a dump file."""
    for part in _dump_parts(path):
        with open(part, "r", errors="replace") as f:
            for line in f:
                yield line


def parse_vector(path, issue_path=None):
    """Summarize vector pipes as issue→completion interval unions.

    Pairs the same instruction ID in instr_log (completion) and
    instr_popped_log (issue), matching msopprof's per-event duration view.
    """
    completion_by_key = defaultdict(list)
    if not _dump_parts(path):
        return None
    for line in _iter_dump_lines(path):
        if "(PC: " not in line:
            continue
        m = INSTR_LINE_RE.match(line)
        if not m:
            continue
        raw_id = m.group(5)
        if raw_id is None:
            continue
        completion_by_key[(m.group(3), int(raw_id))].append(int(m.group(1)))
    if not completion_by_key:
        return None

    issue_by_key = defaultdict(list)
    if issue_path and _dump_parts(issue_path):
        for line in _iter_dump_lines(issue_path):
            if "(PC: " not in line:
                continue
            m = INSTR_LINE_RE.match(line)
            if not m:
                continue
            raw_id = m.group(5)
            if raw_id is None:
                continue
            issue_by_key[(m.group(3), int(raw_id))].append(int(m.group(1)))

    stage_intervals = defaultdict(list)
    for key, completions in completion_by_key.items():
        stage, _ = key
        issues = sorted(issue_by_key.get(key, []))
        ptr = 0
        for completion in sorted(completions):
            issue = None
            while ptr < len(issues) and issues[ptr] <= completion:
                issue = issues[ptr]
                ptr += 1
                break
            if issue is None:
                # No usable issue stamp: keep one completion cycle.
                stage_intervals[stage].append((completion, completion + 1))
            else:
                stage_intervals[stage].append((issue, max(completion, issue + 1)))

    all_intervals = [
        iv
        for ivs in stage_intervals.values()
        for iv in ivs
    ]
    merged_all = _merge_interval_list(all_intervals)
    if not merged_all:
        return None
    first = merged_all[0][0]
    last = merged_all[-1][1]
    span = last - first + 1

    vec_intervals = [
        iv
        for stage in VEC_BUSY_STAGES
        for iv in stage_intervals.get(stage, [])
    ]
    vec_busy_cycles = _merge_intervals(vec_intervals)

    return {
        "first_cycle": first,
        "last_cycle": last,
        "total_cycles": span,
        "busy_cycles": vec_busy_cycles,
        "busy_ratio": round(vec_busy_cycles / span, 6) if span else 0.0,
    }


def _scan_done_ticks(path):
    """Return (start_tick, done_tick) from simulator done footer lines, if present."""
    if not path or not _dump_parts(path):
        return None, None
    start_tick = done_tick = None
    for line in _iter_dump_lines(path):
        if "kernal:" not in line:
            continue
        dm = TASK_DONE_RE.search(line)
        if dm:
            st, dt = int(dm.group(1)), int(dm.group(2))
            start_tick = st if start_tick is None else min(start_tick, st)
            done_tick = dt if done_tick is None else max(done_tick, dt)
            continue
        tm = TASK_TICK_RE.search(line)
        if tm:
            dt = int(tm.group(1))
            done_tick = dt if done_tick is None else max(done_tick, dt)
    return start_tick, done_tick


def _iter_instruction_records(path):
    """Yield (cycle, pipe, instruction_id, opcode) from one instr log dump."""
    for line in _iter_dump_lines(path):
        if "(PC: " not in line:
            continue
        m = INSTR_LINE_RE.match(line)
        if not m:
            continue
        raw_id = m.group(5)
        yield (
            int(m.group(1)),
            m.group(3),
            int(raw_id) if raw_id is not None else None,
            m.group(6) or m.group(3),
        )


def _merge_interval_list(intervals):
    """Merge half-open [start, end) intervals and return the merged list."""
    merged = []
    for start, end in sorted(intervals):
        if end <= start:
            continue
        if merged and start <= merged[-1][1]:
            if end > merged[-1][1]:
                merged[-1] = (merged[-1][0], end)
        else:
            merged.append((start, end))
    return merged


def _merge_intervals(intervals):
    """Return the union length of half-open [start, end) intervals."""
    return sum(end - start for start, end in _merge_interval_list(intervals))


def parse_pipe_events(path, issue_path=None):
    """Summarize one core instr_log into per-pipe wall-clock busy cycles.

    ``path`` is the completion log (``*.instr_log.dump``); ``issue_path`` is the
    queue-popped log (``*.instr_popped_log.dump``) for the same core. For
    SCALAR/MTE1/MTE2/MTE3/FIXP/CUBE, the same instruction ID is paired across
    both logs and busy_cycles is the union of ``[issue, max(completion, issue + 1))`` intervals
    (wall-clock busy, <= total_cycles even when DMA/MTE instructions overlap in
    hardware queues). Other pipes keep the legacy unique-completion-stamp count.

    Short-format logs are not supported; lines without an ID column are
    ignored for interval pairing. If the popped log is missing, or no ID pair
    can be aligned, the affected pipe falls back to the legacy
    unique-completion-stamp count and reports ``busy_cycles_source`` as
    ``completion_stamps`` (or ``mixed`` when only some completions match an
    issue stamp).
    """
    if not _dump_parts(path):
        return None

    pipe_events = Counter()
    pipe_cycles = defaultdict(set)
    pipe_completion = defaultdict(lambda: defaultdict(list))  # pipe -> id -> [completion, ...]
    pipe_issue = defaultdict(lambda: defaultdict(list))       # pipe -> id -> [issue, ...]
    first = last = None
    first_id = None
    events = 0
    for cycle, pipe, instr_id, _opcode in _iter_instruction_records(path):
        events += 1
        pipe_events[pipe] += 1
        pipe_cycles[pipe].add(cycle)
        if instr_id is not None:
            pipe_completion[pipe][instr_id].append(cycle)
            if first_id is None or instr_id < first_id:
                first_id = instr_id
        if first is None or cycle < first:
            first = cycle
        if last is None or cycle > last:
            last = cycle
    if events == 0:
        return None

    if issue_path and _dump_parts(issue_path):
        for cycle, pipe, instr_id, _opcode in _iter_instruction_records(issue_path):
            if instr_id is not None:
                pipe_issue[pipe][instr_id].append(cycle)
                if first_id is None or instr_id < first_id:
                    first_id = instr_id

    pipes = {}
    for pipe_name, cycles in pipe_cycles.items():
        events_n = pipe_events[pipe_name]
        durations = []
        intervals = []
        unmatched_completions = []
        match_by = None
        busy = len(cycles)
        source = "completion_stamps"
        if pipe_name in INTERVAL_PIPES:
            # Preferred: match the same instruction ID across the two logs,
            # preserving multiple occurrences when hardware IDs wrap around.
            completion_by_id = pipe_completion.get(pipe_name, {})
            issue_by_id = pipe_issue.get(pipe_name, {})
            if completion_by_id and issue_by_id:
                for instr_id, completions in completion_by_id.items():
                    issues = sorted(issue_by_id.get(instr_id, []))
                    ptr = 0
                    for completion in sorted(completions):
                        issue = None
                        while ptr < len(issues) and issues[ptr] <= completion:
                            issue = issues[ptr]
                            ptr += 1
                            break
                        if issue is None:
                            unmatched_completions.append((completion, completion + 1))
                            continue
                        durations.append(completion - issue)
                        intervals.append((issue, max(completion, issue + 1)))
                if durations:
                    unmatched = events_n - len(durations)
                    match_by = "id"
            if durations:
                # Wall-clock union of issue->completion intervals (unmatched
                # instructions keep a single completion-cycle fallback).
                busy = _merge_intervals(intervals + unmatched_completions)
                source = "issue_to_completion" if unmatched == 0 else "mixed"
        pipes[pipe_name] = {
            "events": events_n,
            "busy_cycles": busy,
            "busy_cycles_source": source,
            "duration_match": match_by,
            "duration_events": len(durations),
            "first_cycle": min((s for s, _ in intervals), default=min(cycles)),
            "last_cycle": max((e for _, e in intervals), default=max(cycles)),
        }

    all_cycles = set()
    for cycles in pipe_cycles.values():
        all_cycles |= cycles
    pipe_firsts = [p["first_cycle"] for p in pipes.values() if p.get("first_cycle") is not None]
    pipe_lasts = [p["last_cycle"] for p in pipes.values() if p.get("last_cycle") is not None]
    if pipe_firsts:
        first = min(first, *pipe_firsts) if first is not None else min(pipe_firsts)
    if pipe_lasts:
        last = max(last, *pipe_lasts) if last is not None else max(pipe_lasts)
    span = (last - first + 1) if first is not None and last is not None else 0
    start_tick, done_tick = _scan_done_ticks(path)
    if issue_path:
        ist, idt = _scan_done_ticks(issue_path)
        if ist is not None:
            start_tick = ist if start_tick is None else min(start_tick, ist)
        if idt is not None:
            done_tick = idt if done_tick is None else max(done_tick, idt)

    return {
        "events": events,
        "first_cycle": first,
        "last_cycle": last,
        "total_cycles": span,
        "busy_cycles": len(all_cycles),
        "first_id": first_id,
        "start_tick": start_tick,
        "done_tick": done_tick,
        "pipes": pipes,
    }


def parse_dcache(path):
    hit = miss = mshr = rd = wr = dcci = 0
    first = last = None
    if not _dump_parts(path):
        return None
    for line in _iter_dump_lines(path):
        m = CYCLE_BODY_AT_RE.match(line)
        if not m:
            tm = TASK_TICK_RE.search(line)
            if tm:
                last = int(tm.group(1))
            continue
        cycle = int(m.group(1))
        body = m.group(2)
        if first is None or cycle < first:
            first = cycle
        if last is None or cycle > last:
            last = cycle
        if "lookup_tag is HIT" in body:
            hit += 1
        elif "lookup_tag is MISS" in body:
            miss += 1
        elif "push req to mshr" in body:
            mshr += 1
        elif "send_rd_biu_req" in body:
            rd += 1
        elif "send_wr_biu_req" in body:
            wr += 1
        elif "dcci_all_invalid" in body:
            dcci += 1
    if hit + miss == 0:
        return None
    return {"hit": hit, "miss": miss, "miss_ratio": round(miss / (hit + miss), 6),
            "mshr": mshr, "rd_biu": rd, "wr_biu": wr, "dcci": dcci}


def parse_icache(path):
    hit = miss = 0
    first = last = None
    if not _dump_parts(path):
        return None
    for line in _iter_dump_lines(path):
        m = CYCLE_BODY_AT_RE.match(line)
        if not m:
            tm = TASK_TICK_RE.search(line)
            if tm:
                last = int(tm.group(1))
            continue
        cycle = int(m.group(1))
        body = m.group(2)
        if first is None or cycle < first:
            first = cycle
        if last is None or cycle > last:
            last = cycle
        if "status is MISS" in body:
            miss += 1
        elif "status is HIT" in body or "hit pc send" in body:
            hit += 1
    if hit + miss == 0:
        return None
    return {"hit": hit, "miss": miss, "miss_ratio": round(miss / (hit + miss), 6)}


def _ratio(cycles, total):
    if cycles is None or not total:
        return None
    return round(cycles / total, 6)


def _pipe_metric(stats, total_cycles):
    """Flatten one pipe's stats into the summary metric shape."""
    if not stats:
        return None
    busy = stats.get("busy_cycles")
    return {
        "events": stats.get("events"),
        "busy_cycles": busy,
        "busy_ratio": _ratio(busy, total_cycles),
        "busy_cycles_source": stats.get("busy_cycles_source"),
        "first_cycle": stats.get("first_cycle"),
        "last_cycle": stats.get("last_cycle"),
    }


def _vector_metrics(vec, total_cycles):
    """Flatten vector stats into the vector_busy metric shape."""
    if not vec:
        return None
    return {
        "busy_cycles": vec.get("busy_cycles"),
        "busy_ratio": _ratio(vec.get("busy_cycles"), total_cycles),
        "total_cycles": vec.get("total_cycles"),
        "first_cycle": vec.get("first_cycle"),
        "last_cycle": vec.get("last_cycle"),
    }


def _discover_cores(sim):
    """Discover all (core_key, outer_prefix, sub_idx) tuples under sim_log.

    Supports both multi-core layouts:
      - core0.cubecore0, core1.cubecore0, ...       -> keys: core0, core1, ...
      - core0.cubecore0, core0.cubecore1, ...
                                                    -> keys: core0.0, core0.1, ...
    """
    found = set()
    if os.path.isdir(sim):
        for name in os.listdir(sim):
            m = CORE_LOG_RE.match(name)
            if m:
                found.add((int(m.group(2)), int(m.group(3))))
    if not found:
        return [("core0", "core0", 0)]
    has_sub = any(sub_idx != 0 for _, sub_idx in found)
    specs = []
    for outer_idx, sub_idx in sorted(found):
        outer = f"core{outer_idx}"
        key = f"{outer}.{sub_idx}" if has_sub else outer
        specs.append((key, outer, sub_idx))
    return specs


def _parse_single_core(sim, outer_prefix, sub_idx=0):
    vec_prefix = f"{outer_prefix}.veccore{sub_idx}"
    cube_prefix = f"{outer_prefix}.cubecore{sub_idx}"
    vec = parse_vector(
        os.path.join(sim, f"{vec_prefix}.instr_log.dump"),
        os.path.join(sim, f"{vec_prefix}.instr_popped_log.dump"),
    )
    if vec is None:
        vec = parse_vector(os.path.join(sim, f"{vec_prefix}.instr_popped_log.dump"))
    completion_dump = os.path.join(sim, f"{cube_prefix}.instr_log.dump")
    issue_dump = os.path.join(sim, f"{cube_prefix}.instr_popped_log.dump")
    cube = parse_pipe_events(completion_dump, issue_dump)
    if cube is None:
        # Completion log missing: fall back to the issue log alone. Durations
        # are unavailable, so busy_cycles stays on the legacy stamp count.
        cube = parse_pipe_events(issue_dump)
    cube_pipes = (cube.get("pipes") or {}) if cube else {}
    dcache = parse_dcache(os.path.join(sim, f"{cube_prefix}.dcache_log.dump"))
    icache = parse_icache(os.path.join(sim, f"{cube_prefix}.ifu.icache.log"))

    first = min([x["first_cycle"] for x in (vec, cube) if x and x.get("first_cycle") is not None] or [None])
    last = max([x["last_cycle"] for x in (vec, cube) if x and x.get("last_cycle") is not None] or [None])
    instr_span = (last - first + 1) if first is not None and last is not None else None

    start_tick = cube.get("start_tick") if cube else None
    done_tick = cube.get("done_tick") if cube else None
    if done_tick is None and vec is not None:
        vst, vdt = _scan_done_ticks(os.path.join(sim, f"{vec_prefix}.instr_log.dump"))
        if vdt is None:
            vst, vdt = _scan_done_ticks(os.path.join(sim, f"{vec_prefix}.instr_popped_log.dump"))
        start_tick, done_tick = vst, vdt

    base_start = start_tick or 0
    done_span = (done_tick - base_start) if (done_tick is not None and done_tick > base_start) else None
    total_cycles = done_span if done_span is not None else instr_span

    out = {
        "first_cycle": first,
        "last_cycle": last,
        "total_cycles": total_cycles,
        "vector_busy": _vector_metrics(vec, total_cycles),
    }
    if done_span is not None:
        out["start_tick"] = base_start
        out["done_tick"] = done_tick
        cov = None
        if instr_span is not None:
            out["instr_span_cycles"] = instr_span
            cov = round(instr_span / done_span, 6)
            out["log_coverage_ratio"] = cov
        # Truncation checks, layered by reliability:
        # 1) id_jump (primary): long-format logs number instructions
        #    continuously from ~1 within the kernel, so a large earliest ID
        #    means earlier instructions were rotated out. Decisive unless the
        #    simulator wraps/resets IDs.
        # 2) coverage (fallback): for ID wrap/reset cases. Coarse gate:
        #    flags only truncation heavy enough to destroy the residual
        #    metrics.
        checks = []
        first_id = cube.get("first_id") if cube else None
        if first_id is not None and first_id > 64:
            checks.append(f"id_jump: earliest instr_log ID is {first_id} (>64)")
        if cov is not None and cov < 0.5 and (first - base_start) > 1000:
            checks.append(
                f"coverage: instr_log covers {instr_span}/{done_span} ticks "
                f"({cov * 100:.1f}%, first_cycle={first})"
            )
        if checks:
            out["log_truncated"] = True
            out["warnings"] = [
                "log_truncated [%s]: earlier instructions may have been rotated out"
                % "; ".join(checks)
            ]
    elif cube and cube.get("first_id") is not None and cube["first_id"] > 64:
        # No done footer: id_jump is the only decisive check.
        first_id = cube["first_id"]
        out["log_truncated"] = True
        out["warnings"] = [
            f"log_truncated [id_jump]: earliest instr_log ID is {first_id} (>64); "
            f"earlier instructions may have been rotated out"
        ]
    scalar_stats = cube_pipes.get("SCALAR")
    if scalar_stats:
        out["scalar"] = _pipe_metric(scalar_stats, total_cycles)
    for pipe_name, key in CORE_METRIC_KEYS:
        stats = cube_pipes.get(pipe_name)
        if stats:
            out[key] = _pipe_metric(stats, total_cycles)
    if dcache:
        out["dcache"] = dcache
    if icache:
        out["icache"] = icache
    return out


def _natural_key(name):
    return [(0, int(tok)) if tok.isdigit() else (1, tok.lower())
            for tok in re.split(r"(\d+)", str(name))]


def parse_sim_log(sim, case_name):
    core_specs = _discover_cores(sim)
    per_core = {}
    for core_key, outer, sub_idx in core_specs:
        data = _parse_single_core(sim, outer, sub_idx)
        if data["total_cycles"] is not None or len(core_specs) == 1:
            per_core[core_key] = data
    if not per_core:
        core_key, outer, sub_idx = core_specs[0]
        per_core[core_key] = _parse_single_core(sim, outer, sub_idx)

    if len(per_core) == 1:
        only = next(iter(per_core.values()))
        return {"case": case_name, **only}

    firsts = [c["first_cycle"] for c in per_core.values() if c.get("first_cycle") is not None]
    lasts = [c["last_cycle"] for c in per_core.values() if c.get("last_cycle") is not None]
    first = min(firsts) if firsts else None
    last = max(lasts) if lasts else None
    instr_span = (last - first + 1) if first is not None and last is not None else None
    start_ticks = [c["start_tick"] for c in per_core.values() if c.get("start_tick") is not None]
    done_ticks = [c["done_tick"] for c in per_core.values() if c.get("done_tick") is not None]
    min_start = min(start_ticks) if start_ticks else 0
    max_done = max(done_ticks) if done_ticks else None
    done_span = (max_done - min_start) if (max_done is not None and max_done > min_start) else None
    total_cycles = done_span if done_span is not None else instr_span

    primary_core = max(
        per_core.keys(),
        key=lambda cid: per_core[cid].get("total_cycles") or -1,
    )
    primary = per_core[primary_core]

    out = {
        "case": case_name,
        "first_cycle": first,
        "last_cycle": last,
        "total_cycles": total_cycles,
        "core_count": len(per_core),
        "primary_core": primary_core,
        "vector_busy": primary.get("vector_busy"),
    }
    if done_span is not None:
        out["start_tick"] = min_start
        out["done_tick"] = max_done
        if instr_span is not None:
            out["instr_span_cycles"] = instr_span
            out["log_coverage_ratio"] = round(instr_span / done_span, 6)
    trunc_cores = [cid for cid, c in per_core.items() if c.get("log_truncated")]
    if trunc_cores:
        out["log_truncated"] = True
        out["warnings"] = [
            f"log_truncated on cores {','.join(trunc_cores)}: "
            f"instr_log covers {instr_span}/{total_cycles} ticks; "
            f"earlier instructions may have been rotated out"
        ]
    for key in ("scalar", "mte1", "mte2", "mte3", "fixp", "cube", "dcache", "icache"):
        if key in primary:
            out[key] = primary[key]
    out["cores"] = per_core
    return out


def parse_case(case_dir):
    return parse_sim_log(os.path.join(case_dir, "sim_log"), os.path.basename(case_dir))


def load_cases(log_root):
    cases = []
    for name in sorted(os.listdir(log_root), key=_natural_key):
        p = os.path.join(log_root, name)
        if os.path.isdir(p) and os.path.isdir(os.path.join(p, "sim_log")):
            cases.append(parse_case(p))
    return cases


def write_csv(path, rows, columns):
    import csv
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in columns})


def flat_row(c):
    v = c.get("vector_busy") or {}
    sp = c.get("scalar") or {}

    return {
        "case": c["case"],
        "total_cycles": c.get("total_cycles"),
        "core_count": c.get("core_count", 1),
        "log_truncated": bool(c.get("log_truncated", False)),
        "vec_busy_cycles": v.get("busy_cycles"),
        "vec_busy_ratio": v.get("busy_ratio"),
        "scalar_events": sp.get("events"),
        "scalar_busy_cycles": sp.get("busy_cycles"),
        "mte1_cycles": (c.get("mte1") or {}).get("busy_cycles"),
        "mte2_cycles": (c.get("mte2") or {}).get("busy_cycles"),
        "mte3_cycles": (c.get("mte3") or {}).get("busy_cycles"),
        "fixp_cycles": (c.get("fixp") or {}).get("busy_cycles"),
        "cube_cycles": (c.get("cube") or {}).get("busy_cycles"),
    }


def compare_cases(base_cases, cand_cases, title):
    if not base_cases or not cand_cases:
        cols = ["case"]
        lines = ["# %s" % title, "", "_no cases to compare_", "",
                 "| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
        return [], cols, "\n".join(lines)
    base = {c["case"]: c for c in base_cases}
    cand = {c["case"]: c for c in cand_cases}
    rows = []
    for case in sorted(set(base) & set(cand), key=_natural_key):
        b = flat_row(base[case])
        c = flat_row(cand[case])
        row = {"case": case}
        for k in b:
            if k == "case":
                continue
            bv, cv = b[k], c[k]
            row[k + "_base"] = bv
            row[k + "_cand"] = cv
            if (not isinstance(bv, bool) and not isinstance(cv, bool)
                    and isinstance(bv, (int, float)) and isinstance(cv, (int, float)) and bv):
                row[k + "_delta_pct"] = round((cv - bv) * 100.0 / bv, 2)
        rows.append(row)
    cols = ["case"]
    for k in flat_row(base_cases[0]).keys():
        if k == "case":
            continue
        cols += [k + "_base", k + "_cand", k + "_delta_pct"]
    lines = ["# %s" % title, "", "| " + " | ".join(cols) + " |",
             "|" + "|".join(["---"] * len(cols)) + "|"]
    for r in rows:
        lines.append("| " + " | ".join(str(r.get(k, "")) for k in cols) + " |")
    return rows, cols, "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log-root", default=None, help="run dir containing <case>/sim_log")
    ap.add_argument("--sim-log", default=None, help="single sim_log directory")
    ap.add_argument("--case-id", default=None, help="case id for --sim-log")
    ap.add_argument("--compare", default=None, help="second run dir to compare against")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    if not args.log_root and not args.sim_log:
        print("error: provide --log-root or --sim-log", file=sys.stderr)
        return 2

    os.makedirs(args.out, exist_ok=True)
    if args.sim_log:
        sim = os.path.abspath(args.sim_log)
        case_name = args.case_id or (
            os.path.basename(os.path.dirname(sim)) if os.path.basename(sim) == "sim_log"
            else os.path.basename(sim)
        )
        base_cases = [parse_sim_log(sim, case_name)]
    else:
        base_cases = load_cases(args.log_root)
    payload = json.dumps(base_cases, indent=2)
    # Canonical M1 outputs; legacy summary.* aliases removed.
    with open(os.path.join(args.out, "M1-camodel-pipeline.json"), "w") as f:
        f.write(payload)
    flat = [flat_row(c) for c in base_cases]
    cols = list(flat[0].keys()) if flat else ["case"]
    write_csv(os.path.join(args.out, "M1-camodel-pipeline.csv"), flat, cols)
    print("wrote", args.out)
    for c in base_cases:
        v = c.get("vector_busy") or {}
        sp = c.get("scalar") or {}
        trunc_tag = " [WARN: log_truncated]" if c.get("log_truncated") else ""
        print("%-24s total_cycles=%-9s vec_busy=%-8s vec_ratio=%-7s scalar_events=%-8s scalar_busy=%s%s" % (
            c["case"], c.get("total_cycles"), v.get("busy_cycles"), v.get("busy_ratio"),
            sp.get("events"), sp.get("busy_cycles"), trunc_tag))
        for w in c.get("warnings") or []:
            print("  WARN [%s]: %s" % (c["case"], w), file=sys.stderr)

    if args.compare:
        cand_cases = load_cases(args.compare)
        with open(os.path.join(args.out, "M1-camodel-pipeline-compare.json"), "w") as f:
            json.dump({"base": base_cases, "cand": cand_cases}, f, indent=2)
        rows, cols, md = compare_cases(base_cases, cand_cases, "camodel base vs cand")
        write_csv(os.path.join(args.out, "M1-camodel-pipeline-compare.csv"), rows, cols)
        with open(os.path.join(args.out, "M1-camodel-pipeline-compare.md"), "w") as f:
            f.write(md)
        print("wrote compare")
        for r in rows:
            print("%-24s total_cycles_delta=%-8s vec_busy_delta=%-8s scalar_delta=%-8s" % (
                r["case"], r.get("total_cycles_delta_pct"), r.get("vec_busy_cycles_delta_pct"),
                r.get("scalar_busy_cycles_delta_pct")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
