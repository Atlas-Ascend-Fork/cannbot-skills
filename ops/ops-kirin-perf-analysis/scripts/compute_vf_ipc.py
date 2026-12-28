#!/usr/bin/env python3
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You can redistribute it and/or modify it under the terms of the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Compute per-VF vector IPC from Kirin camodel instruction logs.

NOTE: in the current workflow, IPC is computed in the analysis stage from the
raw camodel logs; the collection stage only preserves ``sim_log`` and does not
produce ``M2-IPC_vf.json``.

Primary metric (``ipc_vf``):
    per-VF:  sum(RVECEX issued inside VF segments) / sum(VF segment cycles)
    VF segment: from the PUSHQ VF marker's popped (issue) cycle to the completion
    cycle of the same instruction ID in instr_log.dump. The window includes every
    instruction issued inside the segment (RVECSU/RVECLD/RVECST/RVECEX, dependency
    bubbles and VF queue wait). VF segments with zero RVECEX still contribute
    their cycles to the denominator.

Logs are long-format:
  ... (PC: 0x...) PUSHQ : (Binary: 0x...) (ID: n) VF
When VF segments cannot be built (popped log missing, no PUSHQ VF markers, no
RVECEX events, or marker IDs unmatched in instr_log), the case is reported as
``status`` = ``unavailable`` with a reason. No case-level fallback statistic is
produced: its caliber differs from the per-VF metric and would mislead.

Log discovery supports ``pem.veccore0``, ``core0.veccore0``, ``ca.veccore0``
and ``ca0.veccore0`` instruction logs, including split ``.1.dump`` files.

Usage:
  python3 compute_vf_ipc.py --log-root <camodel-root> \
      --out-json M2-IPC_vf.json
  python3 compute_vf_ipc.py --sim-log <sim_log-dir> --case-id 11 \
      --out-json M2-IPC_vf.json
"""
import argparse
import json
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

PREFIXES = ("pem.veccore0", "core0.veccore0", "ca.veccore0", "ca0.veccore0")
VECCORE_LOG_RE = re.compile(
    r"^((?:core(\d+))\.veccore(\d+))\.instr_log(?:\.\d+)?\.dump$"
)
CORE_SUB_RE = re.compile(r"^(core\d+)\.(\d+)$")
LOG_RE = re.compile(
    r"^\[info\] \[(\d+)\] \(PC: (0x[0-9a-fA-F]+)\)\s+([A-Za-z0-9_]+)\s*"
    r"(?::\s*\(Binary: 0x[0-9a-fA-F]+\)\s*\(ID:\s*(\d+)\)\s*(\S+))?"
)


def merge_log(root, base):
    """Concatenate rotating dump parts in chronological order: .N.dump -> ... -> .1.dump -> .dump."""
    numbered = []
    idx = 1
    while True:
        path = root / f"{base}.{idx}.dump"
        if not path.is_file():
            break
        numbered.append(path)
        idx += 1
    numbered.reverse()
    parts = list(numbered)
    last = root / f"{base}.dump"
    if last.is_file():
        parts.append(last)
    if not parts:
        return None
    return "\n".join(p.read_text(errors="replace") for p in parts)


def _has_log(base, prefix):
    return (
        (base / f"{prefix}.instr_log.dump").is_file()
        or (base / f"{prefix}.instr_log.1.dump").is_file()
    )


def _resolve_core_prefix(core_id):
    """Map --core-id to a veccore log prefix.

    Accepts ``core0.1`` (M1 ``primary_core`` format -> ``core0.veccore1``),
    ``core0.veccore1`` (explicit prefix), or ``core1`` (-> ``core1.veccore0``).
    """
    if ".veccore" in core_id:
        return core_id
    m = CORE_SUB_RE.match(core_id)
    if m:
        return f"{m.group(1)}.veccore{m.group(2)}"
    return f"{core_id}.veccore0"


def _discover_veccore_prefixes(base):
    found = {}
    if base.is_dir():
        for p in base.iterdir():
            m = VECCORE_LOG_RE.match(p.name)
            if m:
                found[(int(m.group(2)), int(m.group(3)))] = m.group(1)
    return [found[k] for k in sorted(found)]


def find_logs(case_dir, core_id=None):
    case_dir = Path(case_dir)
    candidates = [case_dir, case_dir / "sim_log"]
    prefixes = (_resolve_core_prefix(core_id),) if core_id else PREFIXES
    for base in candidates:
        if not base.is_dir():
            continue
        for prefix in prefixes:
            if _has_log(base, prefix):
                return base, prefix
        if not core_id:
            for prefix in _discover_veccore_prefixes(base):
                if _has_log(base, prefix):
                    return base, prefix
    return None, None


def parse_entries(text):
    entries = []
    for line in text.splitlines():
        m = LOG_RE.match(line)
        if not m:
            continue
        ts, pc, stage, inst_id, op = m.groups()
        entries.append({
            "ts": int(ts),
            "pc": pc,
            "stage": stage,
            "id": (inst_id or "").lstrip("0") or "",
            "raw_id": inst_id or "",
            "op": op,
        })
    return entries


def _has_nonempty_log(base, prefix):
    for cand in (base / f"{prefix}.instr_log.dump", base / f"{prefix}.instr_log.1.dump"):
        if cand.is_file() and cand.stat().st_size > 0:
            return True
    return False


def _discover_nonempty_veccore_prefixes(base):
    base = Path(base)
    seen = set()
    ordered = []
    for prefix in (*PREFIXES, *_discover_veccore_prefixes(base)):
        if prefix in seen:
            continue
        seen.add(prefix)
        if _has_nonempty_log(base, prefix):
            ordered.append(prefix)
    return ordered


def natural_key(case):
    return [(0, int(tok)) if tok.isdigit() else (1, tok.lower())
            for tok in re.split(r"(\d+)", str(case))]


def id_key(entry):
    try:
        return int(entry["id"])
    except (TypeError, ValueError):
        return 0


def _merge_interval_len(intervals):
    merged = []
    for start, end in sorted(intervals):
        if end <= start:
            continue
        if merged and start <= merged[-1][1]:
            if end > merged[-1][1]:
                merged[-1] = (merged[-1][0], end)
        else:
            merged.append((start, end))
    return sum(end - start for start, end in merged)


def build_case(case, log_dir, min_ipc, core_id=None):
    log_dir = Path(log_dir)
    available_cores = _discover_nonempty_veccore_prefixes(log_dir)
    instr = None
    prefix = None
    if core_id:
        prefix = _resolve_core_prefix(core_id)
        instr = merge_log(log_dir, f"{prefix}.instr_log")
    else:
        if available_cores:
            prefix = "core0.veccore0" if "core0.veccore0" in available_cores else available_cores[0]
            instr = merge_log(log_dir, f"{prefix}.instr_log")
        else:
            instr = merge_log(log_dir, "core0.veccore0.instr_log")
            prefix = "core0.veccore0"
            if instr is None:
                for candidate in (*PREFIXES, *_discover_veccore_prefixes(log_dir)):
                    instr = merge_log(log_dir, f"{candidate}.instr_log")
                    if instr is not None:
                        prefix = candidate
                        break
    if instr is None:
        return {"case": case, "status": "unavailable", "verdict": "unavailable",
                "core_prefix": prefix, "available_cores": available_cores,
                "reason": f"{prefix or 'veccore0'} instr_log.dump not found"}

    popped = merge_log(log_dir, f"{prefix}.instr_popped_log")
    entries = parse_entries(instr)
    entries.sort(key=lambda e: e["ts"])
    popped_entries = parse_entries(popped) if popped else []
    popped_entries.sort(key=lambda e: e["ts"])

    def _annotate(res):
        res["core_prefix"] = prefix
        res["available_cores"] = available_cores
        return res

    def _unavailable(reason):
        return _annotate({"case": case, "status": "unavailable",
                          "verdict": "unavailable", "reason": reason})

    if not popped_entries:
        return _unavailable(
            "instr_popped_log.dump unavailable; VF windows cannot be built")

    vf_markers = [e for e in popped_entries if e["stage"] == "PUSHQ" and e["op"] == "VF"]
    if not vf_markers:
        return _unavailable(
            "no PUSHQ VF markers in instr_popped_log.dump; VF windows cannot be built")

    ex_entries = [e for e in popped_entries if e["stage"] == "RVECEX"]
    if not ex_entries:
        return _unavailable(
            "no RVECEX issue events in instr_popped_log.dump")

    pushq_completions = defaultdict(list)
    for e in entries:
        if e["stage"] == "PUSHQ" and e["id"] and (e["op"] is None or e["op"] == "VF"):
            pushq_completions[e["id"]].append(e)
    comp_ptrs = defaultdict(int)
    segments = []
    unmatched = 0
    for vf in sorted(vf_markers, key=lambda e: (e["ts"], id_key(e))):
        cands = pushq_completions.get(vf["id"], [])
        ptr = comp_ptrs[vf["id"]]
        end_entry = None
        while ptr < len(cands):
            if cands[ptr]["ts"] >= vf["ts"]:
                end_entry = cands[ptr]
                ptr += 1
                break
            ptr += 1
        comp_ptrs[vf["id"]] = ptr
        if end_entry is None:
            unmatched += 1
            continue
        segments.append({"vf": vf, "start": vf["ts"], "end": end_entry["ts"]})

    if not segments:
        return _unavailable(
            "VF marker IDs in instr_popped_log could not be matched to "
            "instr_log completions")

    # Assign each RVECEX instruction to at most one VF segment (latest-started
    # active segment containing e["ts"]) so overlapping VFs never double-count.
    ex_counts = [0] * len(segments)
    active = []
    seg_ptr = 0
    for e in ex_entries:
        ts = e["ts"]
        while seg_ptr < len(segments) and segments[seg_ptr]["start"] < ts:
            active.append(seg_ptr)
            seg_ptr += 1
        if active:
            active = [i for i in active if segments[i]["end"] >= ts]
            if active:
                ex_counts[active[-1]] += 1

    per_vf = []
    groups = {}
    for idx, segment in enumerate(segments):
        vf = segment["vf"]
        start = segment["start"]
        end = segment["end"]
        ex_n = ex_counts[idx]
        vf_cycles = max(1, end - start)
        rec = {
            "vf_id": vf["id"],
            "vf_id_raw": vf.get("raw_id") or vf["id"],
            "vf_pc": vf["pc"],
            "ex_instr": ex_n,
            "vf_first": start,
            "vf_last": end,
            "vf_start_cycle": start,
            "vf_end_cycle": end,
            "vf_cycles": vf_cycles,
            "ipc_vf": ex_n / vf_cycles,
        }
        per_vf.append(rec)
        group = groups.setdefault(vf["pc"], {
            "vf_pc": vf["pc"], "vf_count": 0, "ex_instr": 0,
            "vf_cycles": 0,
            "first_vf_start": start, "first_vf_id": vf["id"],
            "first_vf_id_raw": vf.get("raw_id") or vf["id"],
            "last_vf_end": end,
        })
        group["vf_count"] += 1
        group["ex_instr"] += rec["ex_instr"]
        group["vf_cycles"] += rec["vf_cycles"]
        group["first_vf_start"] = min(group["first_vf_start"], start)
        group["last_vf_end"] = max(group["last_vf_end"], end)

    total_ex = sum(r["ex_instr"] for r in per_vf)
    total_vf_cycles = sum(r["vf_cycles"] for r in per_vf)
    vf_cycles_union = _merge_interval_len([(s["start"], s["end"]) for s in segments])
    overlap_vf_cycles = max(0, total_vf_cycles - vf_cycles_union)
    ipc_vf = total_ex / total_vf_cycles if total_vf_cycles else None

    values = [r["ipc_vf"] for r in per_vf]
    verdict = "ok" if ipc_vf is not None and ipc_vf >= min_ipc else "below_threshold"

    for group in groups.values():
        group["ipc_vf"] = (group["ex_instr"] / group["vf_cycles"]) if group["vf_cycles"] else None

    summary = {
        "mode": "per_vf",
        "per_vf_available": True,
        "vf_count": len(per_vf),
        "vf_markers": len(vf_markers),
        "unmatched_vf_markers": unmatched,
        "ex_instr": total_ex,
        "vf_cycles": total_vf_cycles,
        "vf_cycles_union": vf_cycles_union,
        "overlap_vf_cycles": overlap_vf_cycles,
        "ipc_vf": ipc_vf,
        "min_ipc": min_ipc,
        "below_threshold_vfs": sum(1 for v in values if v < min_ipc),
        "per_vf": {
            "vf": _distribution(values),
        },
    }
    return _annotate({
        "case": case,
        "status": "complete",
        "mode": "per_vf",
        "per_vf_available": True,
        "log_dir": str(log_dir),
        "summary": summary,
        "verdict": verdict,
        "groups": sorted(groups.values(), key=lambda g: (g["first_vf_start"], g["vf_pc"])),
        "per_vf": per_vf,
    })


def build_cases_for_dir(case, log_dir, min_ipc, core_id=None, all_cores=False):
    if all_cores and not core_id:
        nonempty = _discover_nonempty_veccore_prefixes(log_dir)
        if len(nonempty) > 1:
            return [
                build_case(f"{case}@{prefix}", log_dir, min_ipc, core_id=prefix)
                for prefix in nonempty
            ]
    return [build_case(case, log_dir, min_ipc, core_id=core_id)]


def _distribution(values):
    if not values:
        return None
    return {
        "min": min(values),
        "median": statistics.median(values),
        "mean": statistics.mean(values),
        "max": max(values),
    }


def fmt(value, digits=3):
    return "-" if value is None else f"{value:.{digits}f}"


def print_summary(cases):
    """Print the legacy-style VF IPC summary to stdout."""
    for case in cases:
        if len(cases) > 1:
            print(f"\n[{case['case']}]")
        print("详细VF统计信息:")
        if case["status"] != "complete":
            print(f"状态: {case['status']}（{case.get('reason') or '-'}）")
            continue
        s = case["summary"]
        vf_count = s.get("vf_count")
        print(f"总VF组数: {len(case.get('groups') or [])}")
        print(f"总VF数: {vf_count if vf_count is not None else '-'}")
        print(f"总指令数: {s.get('ex_instr', '-')}")
        print(f"VF窗口总Cycle数: {s.get('vf_cycles', '-')}")
        ipc = s.get("ipc_vf")
        print(f"平均IPC_vf: {ipc:.2f}" if ipc is not None else "平均IPC_vf: -")
        per_vf = case.get("per_vf") or []
        by_pc = defaultdict(list)
        for rec in per_vf:
            by_pc[rec["vf_pc"]].append(rec)
        print("\n按PC分组统计:")
        for pc, recs in sorted(by_pc.items()):
            cycles = [r["vf_cycles"] for r in recs]
            ipcs = [r["ipc_vf"] for r in recs]
            tot_ex = sum(r["ex_instr"] for r in recs)
            tot_cyc = sum(r["vf_cycles"] for r in recs)
            weighted_ipc = (tot_ex / tot_cyc) if tot_cyc else 0.0
            print(f"\nPC {pc}:")
            print(f"  Cycle数: {min(cycles):.2f}~{max(cycles):.2f}, Avg: {statistics.mean(cycles):.2f}")
            print(f"  IPC_vf: {min(ipcs):.2f}~{max(ipcs):.2f}, 加权Avg: {weighted_ipc:.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log-root", default=None, help="root containing <case>/sim_log or <case>/<prefix>.instr_log.dump")
    ap.add_argument("--sim-log", default=None, help="single sim_log directory")
    ap.add_argument("--case-id", default=None, help="case id for --sim-log")
    ap.add_argument(
        "--core-id", default=None,
        help="target core id, e.g. core0.1, core0.veccore1, or core1 (default: auto)",
    )
    ap.add_argument("--all-cores", action="store_true", help="analyze every non-empty veccore log separately")
    ap.add_argument("--cases", default=None)
    ap.add_argument("--out-json", default="M2-IPC_vf.json")
    ap.add_argument("--min-ipc", type=float, default=0.6)
    ap.add_argument("--no-per-vf", action="store_true")
    ap.add_argument(
        "--strict", action="store_true",
        help="fail only when IPC cannot be computed; below-threshold is diagnostic",
    )
    args = ap.parse_args()

    if not args.log_root and not args.sim_log:
        print("error: provide --log-root or --sim-log", file=sys.stderr)
        return 2

    selected = None
    if args.cases:
        selected = set(x.strip() for x in args.cases.split(",") if x.strip())

    cases = []
    if args.sim_log:
        sim = Path(args.sim_log).resolve()
        case = args.case_id or (sim.parent.name if sim.name == "sim_log" else sim.name)
        if selected is None or case in selected:
            cases.extend(build_cases_for_dir(
                case, Path(args.sim_log), args.min_ipc,
                core_id=args.core_id, all_cores=args.all_cores,
            ))
    else:
        root = Path(args.log_root)
        if not root.is_dir():
            print(f"error: log-root not found: {root}", file=sys.stderr)
            return 2
        for child in sorted(root.iterdir(), key=lambda p: natural_key(p.name)):
            if not child.is_dir():
                continue
            if selected is not None and child.name not in selected:
                continue
            base, prefix = find_logs(child, core_id=args.core_id)
            if base is None:
                cases.append({"case": child.name, "status": "unavailable",
                              "verdict": "unavailable",
                              "core_prefix": None, "available_cores": [],
                              "reason": f"{args.core_id or 'veccore0'} instr_log.dump not found"})
                continue
            cases.extend(build_cases_for_dir(
                child.name, base, args.min_ipc,
                core_id=args.core_id, all_cores=args.all_cores,
            ))

    print_summary(cases)
    if not args.all_cores and not args.core_id:
        for c in cases:
            avail = c.get("available_cores") or []
            if len(avail) > 1:
                print(
                    f"INFO [{c['case']}]: multiple non-empty veccore logs detected "
                    f"({', '.join(avail)}); analyzed {c.get('core_prefix')} "
                    f"(use --core-id or --all-cores for others)",
                    file=sys.stderr,
                )
    for case in cases:
        if args.no_per_vf:
            case.pop("per_vf", None)
    out = {
        "log_root": args.log_root,
        "sim_log": args.sim_log,
        "min_ipc": args.min_ipc,
        "cases": cases,
    }
    Path(args.out_json).write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"wrote {args.out_json}", file=sys.stderr)

    unavailable = [c["case"] for c in cases if c["status"] != "complete"]
    below = [c["case"] for c in cases if c["verdict"] == "below_threshold"]
    if args.strict and unavailable:
        print(f"error: unavailable={unavailable} below_threshold={below}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
