#!/usr/bin/env python3
# coding=utf-8
#
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
#
# ----------------------------------------------------------------------------------------------------------
"""lingxi-evo deep-profiling adapter built on ops-profile-pipeline.

Produces ``deep_profiling_result.json`` in the shape consumed by
``wm_ops.py deep-profiling``. Evidence is discovered under ``--work-dir`` in
this order:

1. msopprof simulator instruction trace (``simulator/coreN.veccoreM/trace.json``
   or the aggregated ``simulator/trace.json``) -- causal gap/wait/hotspot
   analysis in ``simulator_analysis.py``;
2. ``op_summary_*.csv`` from msprof (pipe ratios / task wait);
3. a Chrome trace: hardware ``PipeTrace.json`` (``groupN.cubecore/veccore0/1``),
   CANN simulator ``coreN.cubecoreN/veccoreN`` directories, or a TileLang
   simulator trace -- analysed with the sibling ``analyze_trace.py``;
4. ``evaluation_results.json -> evolved.pipeline`` as an explicit fallback.

Limits are kept explicit:

* trace values are instruction-interval residency/overlap proxies, **not** PMU
  service time or exclusive stall; ``d_class_pct`` / ``c_class_pct`` stay 0;
* scalar residency cannot distinguish scalar compute from waits;
* no Roofline bound is certified without calibrated work terms;
* ``bottleneck_type`` is always mapped into wm_ops' legal vocabulary.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

# Optional sibling modules: keep import failures non-fatal.
try:  # pragma: no cover - optional dependency
    from roofline import evaluate as roofline_evaluate  # noqa: F401
except Exception:  # noqa: BLE001
    roofline_evaluate = None

try:  # pragma: no cover - optional dependency
    import analyze_trace as _analyze_trace
except Exception:  # noqa: BLE001
    _analyze_trace = None

try:  # pragma: no cover - optional dependency
    import simulator_analysis as _simulator_analysis
except Exception:  # noqa: BLE001
    _simulator_analysis = None


RATIO_FIELDS = (
    "aic_mac_ratio",
    "aic_mte1_ratio",
    "aic_mte2_ratio",
    "aic_scalar_ratio",
    "aic_fixpipe_ratio",
    "aiv_vec_ratio",
    "aiv_scalar_ratio",
    "aiv_mte2_ratio",
    "aiv_mte3_ratio",
)

TIME_FIELDS = (
    "aic_mac_time(us)",
    "aic_mte1_time(us)",
    "aic_mte2_time(us)",
    "aic_scalar_time(us)",
    "aic_fixpipe_time(us)",
    "aiv_vec_time(us)",
    "aiv_scalar_time(us)",
    "aiv_mte2_time(us)",
    "aiv_mte3_time(us)",
)

# wm_ops.py validate: Invariant 6 rejects anything outside this set.
LEGAL_BOTTLENECKS = {
    "mte2_stall",
    "mte3_stall",
    "tiling_imbalance",
    "scalar_loading",
    "scalar_compute",
    "compute_bound",
    "near_optimal",
    "no_overlap",
    "partial_overlap",
    "undersize_transfer",
    "bus_contention",
    "icache_miss",
}

STRATEGY_MAP = {
    "mte2_stall": {"suggested": ["P1", "P10", "P25", "P66", "P2"], "anti": ["P3"]},
    "mte3_stall": {"suggested": ["P1", "P10", "P8", "P19", "P40"], "anti": []},
    "compute_bound": {"suggested": ["D1", "P46", "P47", "P68"], "anti": []},
    "scalar_loading": {"suggested": ["P5", "P67", "P2", "P10"], "anti": []},
    "scalar_compute": {"suggested": ["P5", "P67", "P94", "P95"], "anti": []},
    "no_overlap": {"suggested": ["P1", "P10", "P19"], "anti": []},
    "partial_overlap": {"suggested": ["P1", "P2", "P8", "P18"], "anti": []},
    "near_optimal": {"suggested": [], "anti": []},
}

ACTION_MAP = {
    "inefficient_mte": [
        "合并小 DMA / 增大搬运粒度，检查 stride、对齐与实际 issue 数",
        "复用已 gather 的块，减少重复转换",
    ],
    "inefficient_cube": [
        "检查实际 M/N/K、padding 与 L0/L1 复用是否造成额外 Cube 工作量",
        "调整 tile 粒度/布局；不要只凭 cube_utilization 高就判定 compute-bound",
    ],
    "inefficient_vector": [
        "合并 Vector pass、批量处理标量工作，检查 mask/repeat/布局",
        "区分真实标量计算与等待/背压，必要时做 scoped probe",
    ],
    "insufficient_supply_or_overlap": [
        "检查 producer/consumer、buffer 复用与 wait 因果，提前发射或预取到独立 bank",
        "用双缓冲/流水调整，但必须证明关键路径 gap 缩小",
    ],
    "mixed_unknown": [
        "补采 Memory/stall 探针或指令级 trace，再做定向诊断",
        "保留 unknown 证据质量，不要用单一 ratio 直接归因",
    ],
}

CANN_CORE_PATH = re.compile(r"core(\d+)\.(cubecore|veccore)(\d+)")
# Hardware msprof PipeTrace.json encodes the core group in the pid, not the path.
PIPE_TRACE_PID = re.compile(
    r"^(?:process\d+\.result\d+\.device\d+\.replay\d+\.)?"
    r"group(?P<group>\d+)\.(?P<core>cubecore|veccore\d+)$"
)
MAX_TRACE_BYTES = 256 * 1024 * 1024

TRACE_DEFINITION = (
    "Instruction-interval unions/intersections from Chrome traceEvents; "
    "residency and overlap proxies, not PMU service time or exclusive stall."
)


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------


def _legal_bottleneck(value: str | None) -> str:
    """Map adapter-internal values into wm_ops' legal bottleneck vocabulary."""
    if value in LEGAL_BOTTLENECKS:
        return value
    return "near_optimal"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_json(path: Path):
    if path.stat().st_size > MAX_TRACE_BYTES:
        raise ValueError(f"trace too large (> {MAX_TRACE_BYTES} bytes): {path}")
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _events_of(data):
    events = data.get("traceEvents") if isinstance(data, dict) else data
    return events if isinstance(events, list) else None


def _looks_like_pipe_trace(events) -> bool:
    return any(
        PIPE_TRACE_PID.fullmatch(str(e.get("pid", "")))
        for e in events
        if e.get("ph") == "X"
    )


def _looks_like_simulator_trace(events) -> bool:
    meta = [e for e in events if e.get("ph") == "M"]
    if any(e.get("name") == "simulator_metadata" for e in meta):
        return True
    return any(
        re.search(
            r"core[- ]?\d+", str(e.get("pid", "")) + " " + str(e.get("tid", "")), re.I
        )
        for e in events
        if e.get("ph") == "X"
    )


# ---------------------------------------------------------------------------
# Trace discovery
# ---------------------------------------------------------------------------


def _pipe_trace_groups(events) -> list[int]:
    groups = []
    for event in events:
        if event.get("ph") != "X":
            continue
        match = PIPE_TRACE_PID.fullmatch(str(event.get("pid", "")))
        if match:
            groups.append(int(match.group("group")))
    return sorted(set(groups))


def _find_pipe_trace(work_dir: Path, core: int) -> tuple[list[Path], list[str], int]:
    unique: dict[Path, Path] = {}
    for pattern in ("PipeTrace.json", "*PipeTrace*.json"):
        for path in work_dir.rglob(pattern):
            if path.is_file():
                unique.setdefault(path.resolve(), path)
    candidates = sorted(unique.values(), key=lambda p: p.stat().st_mtime, reverse=True)
    for path in candidates:
        try:
            events = _events_of(_load_json(path))
        except (OSError, ValueError, json.JSONDecodeError):
            continue
        if events and _looks_like_pipe_trace(events):
            groups = _pipe_trace_groups(events)
            chosen = core if core in groups else groups[0]
            ignored = [str(p) for p in candidates if p != path]
            return [path], ignored, chosen
    return [], [str(p) for p in candidates], core


def _find_core_traces(work_dir: Path, core: int) -> tuple[list[Path], list[str], int]:
    groups: dict[tuple[str, int], list[Path]] = {}
    for path in work_dir.rglob("*.json"):
        match = CANN_CORE_PATH.search(str(path))
        if not match:
            continue
        groups.setdefault((str(path.parent.parent), int(match.group(1))), []).append(
            path
        )
    if not groups:
        return [], [], core
    core_numbers = sorted({key[1] for key in groups})
    selected_core = core if core in core_numbers else core_numbers[0]
    roots = [(root, paths) for (root, c), paths in groups.items() if c == selected_core]
    root, paths = max(roots, key=lambda item: len(item[1]))
    ignored = [
        str(p)
        for (r, c), ps in groups.items()
        if not (r == root and c == selected_core)
        for p in ps
    ]
    return sorted(paths), ignored, selected_core


def _find_simulator_traces(work_dir: Path) -> tuple[list[Path], list[str]]:
    candidates: list[Path] = []
    for path in work_dir.rglob("*.json"):
        if path.name == "PipeTrace.json" or CANN_CORE_PATH.search(str(path)):
            continue
        if "trace" not in path.name.lower():
            continue
        try:
            events = _events_of(_load_json(path))
        except (OSError, ValueError, json.JSONDecodeError):
            continue
        if events and _looks_like_simulator_trace(events):
            candidates.append(path)
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    selected = candidates[:4]
    offset = len(selected)
    return selected, [str(p) for p in candidates[offset:]]


MSO_CORE_PID = re.compile(r"^core(\d+)\.(cubecore|veccore)(\d+)$")
MSO_PIPE_NAMES = {
    "SCALAR",
    "SCALARLDST",
    "VECTOR",
    "MTE1",
    "MTE2",
    "MTE3",
    "CUBE",
    "FIXP",
    "FLOWCTRL",
    "ALL",
    "CACHEMISS",
}


def _is_msopprof_trace(data) -> bool:
    """Both simulator layouts: aggregated (pid=coreN.veccoreM) and per-core
    trace.json (numeric pid + process_name pipe metadata)."""
    if isinstance(data, dict) and data.get("profilingType") == "op":
        return True
    events = _events_of(data) or []
    if any(
        MSO_CORE_PID.fullmatch(str(e.get("pid", "")))
        for e in events
        if e.get("ph") == "X"
    ):
        return True
    names = {
        str(e.get("args", {}).get("name", "")).upper()
        for e in events
        if e.get("ph") == "M" and e.get("name") == "process_name"
    }
    return bool(names & MSO_PIPE_NAMES) and any(
        str(e.get("pid", "")).isdigit() for e in events if e.get("ph") == "X"
    )


def _msopprof_launch_dir(path: Path) -> Path:
    return (
        path.parent.parent if MSO_CORE_PID.fullmatch(path.parent.name) else path.parent
    )


def _find_msopprof_traces(
    work_dir: Path, core: int
) -> tuple[list[Path], list[str], int, str | None]:
    groups: dict[str, list[Path]] = {}
    for path in work_dir.rglob("trace.json"):
        if "simulator" not in path.parts:
            continue
        try:
            data = _load_json(path)
        except (OSError, ValueError, json.JSONDecodeError):
            continue
        if not _is_msopprof_trace(data):
            continue
        groups.setdefault(str(_msopprof_launch_dir(path)), []).append(path)
    if not groups:
        return [], [], core, None

    launch, paths = max(
        groups.items(), key=lambda item: max(p.stat().st_mtime for p in item[1])
    )
    cores = sorted(
        {
            int(match.group(1))
            for path in paths
            if (match := MSO_CORE_PID.fullmatch(path.parent.name))
        }
    )
    chosen_core = core if core in cores else (cores[0] if cores else core)
    per_core = [
        path
        for path in paths
        if (match := MSO_CORE_PID.fullmatch(path.parent.name))
        and int(match.group(1)) == chosen_core
    ]
    if per_core:
        selected = sorted(set(per_core))
    else:
        aggregated = Path(launch) / "trace.json"
        selected = [aggregated] if aggregated.is_file() else sorted(paths)[:1]
    ignored = [str(path) for path in paths if path not in selected]
    return selected, ignored, chosen_core, "msopprof-sim"


def _discover_traces(
    work_dir: Path, core: int
) -> tuple[list[Path], str | None, list[str], int]:
    paths, ignored, chosen, engine = _find_msopprof_traces(work_dir, core)
    if paths:
        return paths, engine, ignored, chosen
    paths, ignored, chosen = _find_pipe_trace(work_dir, core)
    if paths:
        return paths, "cann", ignored, chosen
    paths, ignored, chosen = _find_core_traces(work_dir, core)
    if paths:
        return paths, "cann", ignored, chosen
    paths, ignored = _find_simulator_traces(work_dir)
    if paths:
        return paths, "tilelang", ignored, core
    return [], None, [], core


def _infer_core(paths: list[Path], requested: int) -> int:
    for path in paths:
        match = CANN_CORE_PATH.search(str(path))
        if match:
            return int(match.group(1))
    for path in paths:
        try:
            events = _events_of(_load_json(path))
        except (OSError, ValueError, json.JSONDecodeError):
            continue
        if events and _looks_like_pipe_trace(events):
            groups = _pipe_trace_groups(events)
            if groups:
                return requested if requested in groups else groups[0]
    return requested


def _infer_engine(paths: list[Path]) -> str | None:
    for path in paths:
        try:
            data = _load_json(path)
        except (OSError, ValueError, json.JSONDecodeError):
            continue
        if _is_msopprof_trace(data):
            return "msopprof-sim"
    for path in paths:
        if CANN_CORE_PATH.search(str(path)) or path.name == "PipeTrace.json":
            return "cann"
    for path in paths:
        try:
            events = _events_of(_load_json(path))
        except (OSError, ValueError, json.JSONDecodeError):
            continue
        if events and _looks_like_pipe_trace(events):
            return "cann"
    for path in paths:
        try:
            events = _events_of(_load_json(path))
        except (OSError, ValueError, json.JSONDecodeError):
            continue
        if events and _looks_like_simulator_trace(events):
            return "tilelang"
    return None


# ---------------------------------------------------------------------------
# op_summary parsing / classification
# ---------------------------------------------------------------------------


def _find_op_summary(work_dir: Path) -> Path | None:
    patterns = [
        work_dir
        / "profiling"
        / "PROF_GROUP_*"
        / "PROF_*"
        / "mindstudio_profiler_output"
        / "op_summary_*.csv",
        work_dir
        / "PROF_GROUP_*"
        / "PROF_*"
        / "mindstudio_profiler_output"
        / "op_summary_*.csv",
    ]
    candidates: list[Path] = []
    for pattern in patterns:
        candidates.extend(
            Path(p) for p in sorted(work_dir.glob(str(pattern.relative_to(work_dir))))
        )
    if not candidates:
        candidates = sorted(work_dir.rglob("op_summary_*.csv"))
    if not candidates:
        return None

    def score(path: Path) -> int:
        try:
            with path.open(encoding="utf-8-sig", newline="") as f:
                header = next(csv.reader(f), [])
            return len(header)
        except OSError:
            return 0

    return max(candidates, key=score)


def _num(value: str | None) -> float | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text or text in {"-", "N/A", "None"}:
        return None
    try:
        number = float(text)
    except ValueError:
        return None
    return number if math.isfinite(number) else None


def _parse_rows(
    path: Path, op_name: str, kernels: list[str]
) -> tuple[list[dict], list[str], str]:
    rows: list[dict] = []
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fields = list(reader.fieldnames or [])
        for raw in reader:
            row = {
                "op_name": raw.get("Op Name", ""),
                "duration_us": _num(raw.get("Task Duration(us)")),
                "wait_us": _num(raw.get("Task Wait Time(us)")),
                "block_num": _num(raw.get("Block Num")),
                "cube_utilization": _num(raw.get("cube_utilization(%)")),
            }
            for field in RATIO_FIELDS:
                row[field] = _num(raw.get(field))
            for field in TIME_FIELDS:
                row[field] = _num(raw.get(field))
            if row["duration_us"] is not None and row["duration_us"] > 0:
                rows.append(row)

    selection = "all_rows"
    if kernels:
        wanted = {k.lower() for k in kernels}
        matched = [r for r in rows if r["op_name"].lower() in wanted]
        if matched:
            rows, selection = matched, "kernel_exact"
        else:
            selection = "all_rows_kernel_no_match"
    elif op_name:
        matched = [r for r in rows if op_name.lower() in r["op_name"].lower()]
        if matched:
            rows, selection = matched, "op_name_substring"
        else:
            selection = "all_rows_op_name_no_match"
    return rows, fields, selection


def _weighted(values: list[tuple[float, float]]) -> float | None:
    total_weight = sum(w for w, _ in values if w > 0)
    if total_weight <= 0:
        return None
    return sum(v * w for w, v in values if w > 0 and v is not None) / total_weight


def _aggregate(rows: list[dict]) -> dict:
    total_duration = sum(r["duration_us"] or 0.0 for r in rows)
    metrics: dict[str, float | None] = {}
    for field in RATIO_FIELDS:
        metrics[field] = _weighted(
            [(r["duration_us"] or 0.0, r[field]) for r in rows if r[field] is not None]
        )
    metrics["wait_ratio"] = (
        sum(r["wait_us"] or 0.0 for r in rows) / total_duration
        if total_duration > 0
        else None
    )
    cubes = [r["cube_utilization"] for r in rows if r["cube_utilization"] is not None]
    metrics["cube_utilization"] = max(cubes) if cubes else None
    blocks = [r["block_num"] for r in rows if r["block_num"] is not None]
    metrics["block_num_max"] = max(blocks) if blocks else None
    metrics["block_num_min"] = min(blocks) if blocks else None
    metrics["row_count"] = float(len(rows))
    metrics["total_duration_us"] = total_duration
    return metrics


def _classify(metrics: dict) -> tuple[str, str, float, str]:
    """Return (raw_bottleneck, component_diagnosis, confidence, note)."""

    def value(name: str) -> float:
        raw = metrics.get(name)
        return raw if isinstance(raw, (int, float)) else 0.0

    mte2 = max(value("aic_mte2_ratio"), value("aiv_mte2_ratio"))
    mte3 = value("aiv_mte3_ratio")
    mac = value("aic_mac_ratio")
    vec = value("aiv_vec_ratio")
    scalar = max(value("aic_scalar_ratio"), value("aiv_scalar_ratio"))
    wait_ratio = value("wait_ratio")
    value("cube_utilization")
    available = sum(1 for key in RATIO_FIELDS if metrics.get(key) is not None)

    if available == 0:
        return "unknown", "mixed_unknown", 0.2, "op_summary has no pipe ratio columns"

    if wait_ratio >= 0.30 and max(mte2, mte3, mac, vec) < 0.75:
        return (
            "no_overlap",
            "insufficient_supply_or_overlap",
            0.55,
            f"task wait / duration = {wait_ratio:.0%}; check producer/consumer and buffer reuse",
        )

    # Align with ascendc-evolution-world-model classify_bottleneck():
    # D-class bubble > 30% -> MTE stall; C-class scalar pressure > 20% ->
    # scalar loading; pure vector compute > 70% -> compute bound.
    d_class_pct = 100.0 * max(mte2, mte3)
    c_class_pct = 100.0 * scalar if scalar > 0.15 else 0.0
    if d_class_pct > 30.0:
        if mte2 >= mte3:
            return (
                "mte2_stall",
                "inefficient_mte",
                0.55,
                f"MTE2 ratio {mte2:.0%} (D-class proxy {d_class_pct:.0f}%); "
                "check producer/consumer, transfer granularity and buffer reuse",
            )
        return (
            "mte3_stall",
            "inefficient_mte",
            0.55,
            f"MTE3 ratio {mte3:.0%} (D-class proxy {d_class_pct:.0f}%); "
            "check writeback granularity/overlap",
        )
    if c_class_pct > 20.0:
        return (
            "scalar_loading",
            "inefficient_vector",
            0.40,
            f"scalar ratio {scalar:.0%} (C-class proxy {c_class_pct:.0f}%); "
            "residency alone cannot separate scalar compute from wait",
        )
    if vec > 0.70:
        return (
            "compute_bound",
            "inefficient_vector",
            0.55,
            f"AIV VEC ratio {vec:.0%}; inspect repeated passes/mask/layout",
        )
    if mac > 0.70:
        return (
            "compute_bound",
            "inefficient_cube",
            0.55,
            f"AIC MAC ratio {mac:.0%}; check padding/L0-L1 reuse and executed M/N/K",
        )
    return (
        "near_optimal",
        "mixed_unknown",
        0.35,
        "no D/C-class pressure or compute saturation above the world-model thresholds",
    )


def _provenance_csv(
    path: Path, fields: list[str], rows: list[dict], op_name: str, selection: str
) -> dict:
    return {
        "source": "ops-profile-pipeline/op_summary",
        "csv_path": str(path),
        "csv_sha256": _sha256(path),
        "columns": fields,
        "row_count": len(rows),
        "selection": selection,
        "op_name": op_name,
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


# ---------------------------------------------------------------------------
# Trace analysis
# ---------------------------------------------------------------------------


def _intervals(records, pipes: set[str], analyze_trace) -> list[tuple[float, float]]:
    return [
        (r["event"]["ts"], r["event"]["ts"] + r["event"]["dur"])
        for r in records
        if r["pipe"] in pipes and not analyze_trace.is_sync(r["event"])
    ]


def _subtract(left: list[list[float]], right: list[list[float]]) -> float:
    """Length of left not covered by right; both are disjoint sorted unions."""
    total = 0.0
    j = 0
    for start, end in left:
        cur = start
        while j < len(right) and right[j][1] <= cur:
            j += 1
        k = j
        while k < len(right) and right[k][0] < end:
            r_start, r_end = right[k]
            if r_start > cur:
                total += min(r_start, end) - cur
            cur = max(cur, r_end)
            if cur >= end:
                break
            k += 1
        if cur < end:
            total += end - cur
    return total


def _overlap_status(fraction: float | None) -> str:
    if fraction is None:
        return "unknown"
    if fraction < 0.10:
        return "no_overlap"
    if fraction <= 0.50:
        return "partial_overlap"
    return "full_overlap"


def _analyze_traces(
    paths: list[Path],
    engine: str,
    core: int,
    timestamp_unit: str | None,
    ignored: list[str],
) -> dict:
    if _analyze_trace is None:
        return {
            "available": False,
            "reason": "analyze_trace.py is not importable",
            "ignored": ignored,
        }
    try:
        records, sources, _aux, unit = _analyze_trace.load(
            paths, engine, core=core, timestamp_unit=timestamp_unit
        )
        report = _analyze_trace.analyze(records, unit)
    except (ValueError, OSError, json.JSONDecodeError, KeyError, TypeError) as exc:
        return {
            "available": False,
            "reason": f"{type(exc).__name__}: {exc}",
            "ignored": ignored,
        }

    span = float(report.get("span") or 0.0)
    simulator = None
    if engine == "msopprof-sim" and _simulator_analysis is not None:
        # Per-core trace: keep the core directory so instr/code CSVs cannot leak
        # in from other cores. Aggregated trace: its parent is the simulator dir.
        simulator_dirs = sorted({str(path.parent) for path in paths})
        try:
            simulator = _simulator_analysis.analyze(
                records, unit, span=span, simulator_dirs=simulator_dirs
            )
        except (ValueError, OSError, KeyError, TypeError) as exc:
            simulator = {"error": f"{type(exc).__name__}: {exc}"}
    m = _analyze_trace.union(_intervals(records, {"M"}, _analyze_trace))
    v = _analyze_trace.union(_intervals(records, {"V"}, _analyze_trace))
    fix = _analyze_trace.union(_intervals(records, {"FIX"}, _analyze_trace))
    mte = _analyze_trace.union(
        _intervals(records, {"MTE1", "MTE2", "MTE3"}, _analyze_trace)
    )
    scalar = _analyze_trace.union(
        _intervals(records, {"SCALAR", "SCALARLDST"}, _analyze_trace)
    )

    compute_pipe = "M" if m else ("V" if v else None)
    compute = m if m else _analyze_trace.union(v + fix)

    compute_len = _analyze_trace.length(compute)
    mte_len = _analyze_trace.length(mte)
    overlap_len = _analyze_trace.intersection(compute, mte)
    overlap_fraction = overlap_len / compute_len if compute_len > 0 else None
    compute_idle_pct = (
        100.0 * (1.0 - compute_len / span) if span > 0 and compute_len >= 0 else None
    )
    mte_without_compute_pct = (
        100.0 * _subtract(mte, compute) / span if span > 0 else None
    )

    def residency_pct(pipe: str) -> float | None:
        entry = report.get("pipe_residency", {}).get(pipe)
        if not entry or entry.get("fraction_of_span") is None:
            return None
        return 100.0 * float(entry["fraction_of_span"])

    lanes = sorted({r["lane"] for r in records})
    pipes = sorted(report.get("pipe_residency", {}).keys())
    # A tiny compute window can make overlap_fraction look high without saying
    # anything useful; require a meaningful compute residency before scoring.
    compute_residency = compute_len / span if span > 0 else 0.0
    if not mte or not compute or compute_residency < 0.10:
        status = "unknown"
    else:
        status = _overlap_status(overlap_fraction)

    metrics = {
        "unit": unit,
        "span": span,
        "instruction_count": report.get("instruction_count"),
        "pipe_residency_pct": {pipe: residency_pct(pipe) for pipe in pipes},
        "compute_pipe": compute_pipe,
        "compute_residency_pct": 100.0 * compute_len / span if span > 0 else None,
        "mte_residency_pct": 100.0 * mte_len / span if span > 0 else None,
        "mte2_residency_pct": residency_pct("MTE2"),
        "mte3_residency_pct": residency_pct("MTE3"),
        "v_residency_pct": residency_pct("V"),
        "scalar_residency_pct": 100.0 * _analyze_trace.length(scalar) / span
        if span > 0
        else None,
        "compute_idle_pct": compute_idle_pct,
        "compute_mte_overlap_fraction": overlap_fraction,
        "mte_active_without_compute_pct": mte_without_compute_pct,
        "lane_coverage": {
            "lanes": lanes,
            "has_cube": bool(m),
            "vector_lanes": sorted(
                {lane.split("/")[0] for lane in lanes if lane.startswith("vector")}
            ),
            "mte_lanes": [pipe for pipe in pipes if pipe.startswith("MTE")],
        },
        "definition": TRACE_DEFINITION,
        "confidence": 0.55 if (m or v) and mte else 0.35,
    }
    if simulator and "metrics" in simulator:
        metrics["simulator"] = simulator["metrics"]
        overlap_status = simulator["classification"]["raw_bottleneck"]
        if overlap_status in {"no_overlap", "partial_overlap"}:
            status = overlap_status

    return {
        "available": True,
        "engine": engine,
        "core": core,
        "sources": sources,
        "ignored": ignored,
        "metrics": metrics,
        "simulator": simulator,
        "overlap_status": status,
        "overlap_policy": report.get("overlap_policy"),
        "interpretation": report.get("interpretation"),
        "explicit_waits": report.get("explicit_waits", [])[:5],
        "major_M_gaps": report.get("major_M_gaps", [])[:5],
    }


def _classify_trace(trace: dict) -> tuple[str, str, float, str]:
    simulator = trace.get("simulator") or {}
    classification = simulator.get("classification")
    if classification:
        return (
            classification["raw_bottleneck"],
            classification["component_diagnosis"],
            classification["confidence"],
            classification["diagnosis_note"],
        )
    metrics = trace.get("metrics", {})
    overlap = trace.get("overlap_status")
    compute_idle = metrics.get("compute_idle_pct") or 0.0
    compute = metrics.get("compute_residency_pct") or 0.0
    mte2 = metrics.get("mte2_residency_pct") or 0.0
    mte3 = metrics.get("mte3_residency_pct") or 0.0
    vec = metrics.get("v_residency_pct") or 0.0
    scalar = metrics.get("scalar_residency_pct") or 0.0

    if overlap == "no_overlap" and compute_idle >= 30:
        return (
            "no_overlap",
            "insufficient_supply_or_overlap",
            0.50,
            (
                f"compute/MTE overlap < 10% with {compute_idle:.0f}% compute idle; check supply/ordering"
            ),
        )
    if overlap == "partial_overlap" and compute_idle >= 30:
        return (
            "partial_overlap",
            "insufficient_supply_or_overlap",
            0.45,
            (
                f"compute/MTE overlap {100.0 * (metrics.get('compute_mte_overlap_fraction') or 0):.0f}% "
                f"with {compute_idle:.0f}% compute idle"
            ),
        )
    if mte2 >= 70 and compute < 50:
        return (
            "mte2_stall",
            "inefficient_mte",
            0.50,
            f"MTE2 residency {mte2:.0f}% while compute {compute:.0f}%",
        )
    if mte3 >= 70 and compute < 50:
        return (
            "mte3_stall",
            "inefficient_mte",
            0.50,
            f"MTE3 residency {mte3:.0f}% while compute {compute:.0f}%",
        )
    if vec >= 75:
        return (
            "compute_bound",
            "inefficient_vector",
            0.50,
            f"Vector residency {vec:.0f}%",
        )
    if scalar >= 40 and scalar >= max(mte2, mte3, vec) + 10:
        return (
            "scalar_loading",
            "inefficient_vector",
            0.35,
            (
                f"scalar residency {scalar:.0f}%; residency alone cannot separate compute from wait"
            ),
        )
    return (
        "balanced",
        "mixed_unknown",
        0.30,
        "trace shows no dominant overlap/residency signal",
    )


def _simulator_actions(simulator: dict) -> list[str]:
    """Ranked next actions grounded in measured gaps/waits/hotspots."""
    metrics = (simulator or {}).get("metrics") or {}
    actions: list[str] = []
    hotspots = (metrics.get("hotspots") or {}).get("instructions") or []
    if hotspots:
        top = hotspots[0]
        if str(top.get("instruction", "")).startswith("BAR"):
            actions.append(
                "全流水 BAR 是热点：核对每轮 PipeBarrier<PIPE_ALL>；仅对真实依赖改用定向 "
                "SetFlag/WaitFlag，并合并相邻搬运（先保证 Buffer 生命周期与精度）"
            )
    for pair in (metrics.get("sync_pairs") or [])[:2]:
        actions.append(
            f"同步链 {pair['producer']}->{pair['consumer']} flag {pair['flag_id']}："
            f"{pair['count']} 次 wait / {pair['total_us']:.2f}us；检查该事件是否逐块复用同一 Buffer"
        )
    gaps = (metrics.get("gaps") or {}).get("compute") or {}
    if gaps.get("pct_of_span", 0) >= 25:
        top_gap = (gaps.get("top") or [{}])[0]
        during = top_gap.get("during_us") or {}
        if during.get("MTE2", 0) > 0:
            actions.append(
                "最大计算 gap 内 MTE2 仍在搬运："
                "优先评估 Ping/Pong 预取，而不是继续加大 tile"
            )
        else:
            actions.append(
                "最大计算 gap 内 MTE2 空闲："
                "优先查上游同步/标量发射与依赖，而不是加搬运带宽"
            )
    return actions[:4]


# ---------------------------------------------------------------------------
# Pipeline fallback
# ---------------------------------------------------------------------------


def _dig(data, key: str):
    if isinstance(data, dict) and key in data:
        return data[key]
    return None


def _find_pipeline(work_dir: Path) -> tuple[dict | None, str | None, str | None]:
    candidates = [
        work_dir / "evaluation_results.json",
        work_dir.parent / "evaluation_results.json",
    ]
    candidates.extend(sorted(work_dir.rglob("evaluation_results.json"))[:8])
    for path in candidates:
        if not path.is_file():
            continue
        try:
            data = _load_json(path)
        except (OSError, ValueError, json.JSONDecodeError):
            continue
        if not isinstance(data, dict):
            continue
        lookups = [
            (("evolved", "pipeline"), "evolved.pipeline"),
            (("pipeline",), "pipeline"),
            (("profiling_analysis",), "profiling_analysis"),
            (("ops_profiling_result", "pipeline"), "ops_profiling_result.pipeline"),
        ]
        for keys, label in lookups:
            value = data
            for key in keys:
                value = _dig(value, key)
            if isinstance(value, dict) and value:
                has_ratio = any(
                    isinstance(v, (int, float)) and v
                    for k, v in value.items()
                    if k in RATIO_FIELDS or k.startswith(("aic_", "aiv_"))
                )
                if has_ratio:
                    return value, label, str(path)
    return None, None, None


def _classify_pipeline_simple(pipeline: dict) -> tuple[str, float, str]:
    def pct(key: str) -> float:
        value = pipeline.get(key)
        try:
            number = float(value)
        except (TypeError, ValueError):
            return 0.0
        if 0.0 <= number <= 1.0:
            number *= 100.0
        return number

    mte2, mte3 = pct("aiv_mte2_ratio"), pct("aiv_mte3_ratio")
    vec, scalar = pct("aiv_vec_ratio"), pct("aiv_scalar_ratio")
    if max(mte2, mte3) > 30:
        return (
            ("mte2_stall" if mte2 >= mte3 else "mte3_stall"),
            0.30,
            "pipeline ratio fallback",
        )
    if vec > 70:
        return "compute_bound", 0.30, "pipeline ratio fallback"
    if scalar > 20:
        return "scalar_loading", 0.25, "pipeline ratio fallback"
    return "balanced", 0.25, "pipeline ratios show no dominant pipe"


def _build_from_pipeline(
    pipeline: dict,
    pipeline_key: str,
    pipeline_path: str,
    op_name: str,
    wm_path: str | None,
) -> dict:
    synthesis = None
    try:
        wm_scripts = HERE.parent.parent / "ascendc-evolution-world-model" / "scripts"
        if str(wm_scripts) not in sys.path:
            sys.path.insert(0, str(wm_scripts))
        from profiling_evidence import (  # type: ignore
            synthesize_analysis_from_pipeline,
            extract_profiling_evidence,
        )

        synthesis = synthesize_analysis_from_pipeline(pipeline)
        extracted = extract_profiling_evidence({"profiling_analysis": synthesis}) or {}
    except Exception:  # noqa: BLE001 - fallback must stay stdlib-only
        synthesis = None
        extracted = {}

    if extracted:
        raw = extracted.get("bottleneck_type")
        suggested = list(extracted.get("suggested_strategies") or [])
        anti = list(extracted.get("anti_strategies") or [])
        diagnosis = "mixed_unknown"
        confidence = 0.30
        note = "pipeline ratio fallback"
        metrics = dict(synthesis or {})
    else:
        raw, confidence, note = _classify_pipeline_simple(pipeline)
        diagnosis = "mixed_unknown"
        suggested = STRATEGY_MAP.get(_legal_bottleneck(raw), {}).get("suggested", [])
        anti = STRATEGY_MAP.get(_legal_bottleneck(raw), {}).get("anti", [])
        metrics = dict(pipeline)

    bottleneck = _legal_bottleneck(raw)
    diagnosis = {
        "mte2_stall": "inefficient_mte",
        "mte3_stall": "inefficient_mte",
        "compute_bound": "inefficient_cube",
        "scalar_loading": "inefficient_vector",
        "scalar_compute": "inefficient_vector",
        "no_overlap": "insufficient_supply_or_overlap",
        "partial_overlap": "insufficient_supply_or_overlap",
    }.get(bottleneck, "mixed_unknown")
    hw_params = None
    if wm_path:
        try:
            hw_params = _load_json(Path(wm_path)).get("hw_params")
        except (OSError, ValueError, json.JSONDecodeError):
            hw_params = None

    return {
        "bottleneck_type": bottleneck,
        "raw_bottleneck": raw,
        "d_class_pct": 0.0,
        "c_class_pct": 0.0,
        "d_class_semantics": "not derived from pipeline ratios; kept at 0",
        "c_class_semantics": "not derived from pipeline ratios; kept at 0",
        "imbalance_ratio": None,
        "suggested_strategies": suggested,
        "anti_strategies": anti,
        "pattern_type": "pipeline_ratio_synthesis",
        "overlap_status": "unknown",
        "dominant_subtype": bottleneck,
        "dma_efficiency": {
            "mte2_short_pct": None,
            "mte3_short_pct": None,
            "source": "pipeline ratios (no transfer-size histogram)",
        },
        "evidence_source": "evaluation_results.pipeline",
        "synthesis_source": "pipeline_csv_fallback",
        "evidence_quality": "fallback",
        "component_diagnosis": diagnosis,
        "confidence": confidence,
        "diagnosis_note": note,
        "metrics": metrics,
        "candidate_actions": ACTION_MAP.get(diagnosis, ACTION_MAP["mixed_unknown"]),
        "trace": {
            "available": False,
            "reason": "no op_summary and no Chrome trace; fell back to evaluation_results pipeline",
        },
        "roofline": {
            "available": False,
            "reason": "no calibrated per-op work terms (FLOP/byte); do not invent a bound",
        },
        "provenance": {
            "source": "evaluation_results.pipeline",
            "pipeline_path": pipeline_path,
            "pipeline_key": pipeline_key,
            "op_name": op_name,
            "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        },
        "hw_params": hw_params,
    }


# ---------------------------------------------------------------------------
# Evidence assembly
# ---------------------------------------------------------------------------


def build_evidence(
    path: Path | None,
    op_name: str,
    wm_path: str | None = None,
    kernels: list[str] | None = None,
    trace_paths: list[Path] | None = None,
    engine: str = "auto",
    core: int = 0,
    timestamp_unit: str | None = None,
    work_dir: Path | None = None,
    trace_ignored: list[str] | None = None,
) -> dict:
    kernels = kernels or []
    hw_params = None
    if wm_path:
        try:
            hw_params = _load_json(Path(wm_path)).get("hw_params")
        except (OSError, ValueError, json.JSONDecodeError):
            hw_params = None

    def common(
        trace: dict, provenance: dict, metrics: dict, pattern: str, source: str
    ) -> dict:
        return {
            "hw_params": hw_params,
            "trace": trace,
            "provenance": provenance,
            "metrics": metrics,
            "pattern_type": pattern,
            "synthesis_source": source,
            "roofline": {
                "available": False,
                "reason": "no calibrated per-op work terms (FLOP/byte); do not invent a bound",
            },
        }

    # 1) op_summary CSV
    if path is not None:
        rows, fields, selection = _parse_rows(path, op_name, kernels)
        if not rows:
            raise RuntimeError(f"no valid rows in {path}")
        metrics = _aggregate(rows)
        raw, diagnosis, confidence, note = _classify(metrics)
        trace_info = {
            "available": False,
            "reason": "no parseable Chrome trace discovered under work-dir (op_summary/pipeline used)",
        }
        synthesis_source = "ops_profile_pipeline"
        pattern = "op_summary_pipe_ratio"

        # 2) enrich with trace when available
        if trace_paths:
            trace_info = _analyze_traces(
                trace_paths, engine, core, timestamp_unit, trace_ignored or []
            )
            if trace_info.get("available"):
                trace_raw, trace_diag, trace_conf, trace_note = _classify_trace(
                    trace_info
                )
                simulator = trace_info.get("simulator") or {}
                simulator_ok = bool(
                    (simulator.get("metrics") or {}).get("representative", {}).get("ok")
                )
                if simulator_ok:
                    # A representative simulator run gives causal gap/wait evidence;
                    # it outranks CSV pipe-ratio thresholds, which can mislabel a
                    # busy compute pipe as wait-dominated. Keep CSV raw for audit.
                    csv_raw = raw
                    raw, diagnosis, note = trace_raw, trace_diag, trace_note
                    trace_info.setdefault("metrics", {})["csv_raw_bottleneck"] = csv_raw
                elif raw in {
                    "balanced",
                    "unknown",
                    "near_optimal",
                } and trace_raw not in {"balanced", "near_optimal"}:
                    raw, diagnosis, note = trace_raw, trace_diag, trace_note
                confidence = min(0.70, max(confidence, trace_conf))
                if trace_info.get("engine") == "msopprof-sim" and (
                    trace_info.get("simulator") or {}
                ).get("classification"):
                    synthesis_source = "ops_profile_pipeline+msopprof_sim"
                    pattern = "op_summary+msopprof_sim_causal"
                else:
                    synthesis_source = "ops_profile_pipeline+trace"
                    pattern = "op_summary+trace_instruction_residency"
        simulator = trace_info.get("simulator") if trace_info.get("available") else None
        is_sim = bool(simulator and simulator.get("classification"))
        strategy = STRATEGY_MAP.get(
            _legal_bottleneck(raw), STRATEGY_MAP["near_optimal"]
        )
        trace_payload = trace_info
        evidence = {
            "bottleneck_type": _legal_bottleneck(raw),
            "raw_bottleneck": raw,
            "csv_raw_bottleneck": (trace_info.get("metrics") or {}).get(
                "csv_raw_bottleneck"
            ),
            "d_class_pct": 0.0,
            "c_class_pct": 0.0,
            "d_class_semantics": "requires causal bubble classification; kept at 0",
            "c_class_semantics": "scalar residency cannot separate compute from wait; kept at 0",
            "imbalance_ratio": None,
            "suggested_strategies": strategy["suggested"],
            "anti_strategies": strategy["anti"],
            "overlap_status": (
                trace_info.get("overlap_status")
                if trace_info.get("available")
                else (
                    "wait_dominated"
                    if (metrics.get("wait_ratio") or 0) >= 0.30
                    else "unknown"
                )
            ),
            "dominant_subtype": _legal_bottleneck(raw),
            "dma_efficiency": {
                "mte2_short_pct": None,
                "mte3_short_pct": None,
                "mte2_residency_pct": (trace_info.get("metrics") or {}).get(
                    "mte2_residency_pct"
                ),
                "mte3_residency_pct": (trace_info.get("metrics") or {}).get(
                    "mte3_residency_pct"
                ),
                "source": (
                    "trace residency (no transfer-size histogram)"
                    if trace_info.get("available")
                    else "op_summary (no short-transfer histogram)"
                ),
            },
            "evidence_source": (
                "ops-profile-pipeline/msopprof_sim"
                if is_sim
                else "ops-profile-pipeline/op_summary"
            ),
            "evidence_quality": (
                "simulator+op_summary"
                if is_sim
                else (
                    "trace+op_summary" if trace_info.get("available") else "op_summary"
                )
            ),
            "component_diagnosis": diagnosis,
            "confidence": confidence,
            "diagnosis_note": note,
            "candidate_actions": ACTION_MAP.get(diagnosis, ACTION_MAP["mixed_unknown"])
            + (_simulator_actions(simulator) if is_sim else []),
            "simulator": simulator,
            "causal_chain": (simulator or {}).get("causal_chain") if is_sim else None,
            "limitations": (simulator or {}).get("limitations") if is_sim else None,
            **common(
                trace_payload,
                _provenance_csv(path, fields, rows, op_name, selection),
                metrics,
                pattern,
                synthesis_source,
            ),
        }
        return evidence

    # 3) trace-only
    if trace_paths:
        trace_info = _analyze_traces(
            trace_paths, engine, core, timestamp_unit, trace_ignored or []
        )
        if trace_info.get("available"):
            raw, diagnosis, confidence, note = _classify_trace(trace_info)
            simulator = trace_info.get("simulator")
            is_sim = bool(simulator and simulator.get("classification"))
            strategy = STRATEGY_MAP.get(
                _legal_bottleneck(raw), STRATEGY_MAP["near_optimal"]
            )
            return {
                "bottleneck_type": _legal_bottleneck(raw),
                "raw_bottleneck": raw,
                "d_class_pct": 0.0,
                "c_class_pct": 0.0,
                "d_class_semantics": "requires causal bubble classification; kept at 0",
                "c_class_semantics": "scalar residency cannot separate compute from wait; kept at 0",
                "imbalance_ratio": None,
                "suggested_strategies": strategy["suggested"],
                "anti_strategies": strategy["anti"],
                "overlap_status": trace_info.get("overlap_status"),
                "dominant_subtype": _legal_bottleneck(raw),
                "dma_efficiency": {
                    "mte2_short_pct": None,
                    "mte3_short_pct": None,
                    "mte2_residency_pct": (trace_info.get("metrics") or {}).get(
                        "mte2_residency_pct"
                    ),
                    "mte3_residency_pct": (trace_info.get("metrics") or {}).get(
                        "mte3_residency_pct"
                    ),
                    "source": "trace residency (no transfer-size histogram)",
                },
                "evidence_source": (
                    "ops-profile-pipeline/msopprof_sim"
                    if is_sim
                    else "ops-profile-pipeline/trace"
                ),
                "evidence_quality": "simulator_trace" if is_sim else "trace_only",
                "component_diagnosis": diagnosis,
                "confidence": confidence,
                "diagnosis_note": note,
                "candidate_actions": ACTION_MAP.get(
                    diagnosis, ACTION_MAP["mixed_unknown"]
                )
                + (_simulator_actions(simulator) if is_sim else []),
                "simulator": simulator,
                "causal_chain": (simulator or {}).get("causal_chain")
                if is_sim
                else None,
                "limitations": (simulator or {}).get("limitations") if is_sim else None,
                **common(
                    trace_info,
                    {
                        "source": "ops-profile-pipeline/trace",
                        "trace_paths": [str(p) for p in trace_paths],
                        "engine": engine,
                        "core": core,
                        "op_name": op_name,
                        "generated_at": datetime.now(timezone.utc).strftime(
                            "%Y-%m-%dT%H:%M:%SZ"
                        ),
                    },
                    {},
                    "msopprof_sim_causal" if is_sim else "trace_instruction_residency",
                    "ops_profile_msopprof_sim" if is_sim else "ops_profile_trace",
                ),
            }
        trace_reason = trace_info.get("reason")

    # 4) pipeline fallback
    search_dir = work_dir or (path.parent if path else None)
    pipeline, pipeline_key, pipeline_path = (
        _find_pipeline(search_dir) if search_dir else (None, None, None)
    )
    if pipeline is not None:
        return _build_from_pipeline(
            pipeline, pipeline_key or "", pipeline_path or "", op_name, wm_path
        )

    detail = (
        trace_reason
        if trace_paths
        else "no op_summary, no trace, no non-empty pipeline"
    )
    raise RuntimeError(detail)


def _fmt(value, digits: int = 2) -> str:
    return "未采集" if value is None else f"{float(value):.{digits}f}"


def render_simulator_report(evidence: dict, op_name: str, output: Path) -> str:
    """Fixed four-section Markdown report (msagent op-simulator contract)."""
    simulator = evidence.get("simulator") or {}
    metrics = simulator.get("metrics") or {}
    trace = evidence.get("trace") or {}
    hw = evidence.get("hw_params") or {}
    unit = simulator.get("unit") or (trace.get("metrics") or {}).get("unit") or "us"
    busy = metrics.get("busy") or {}
    compute = metrics.get("compute") or {}
    gaps = (metrics.get("gaps") or {}).get("compute") or {}
    waits = metrics.get("waits") or {}
    overlap = metrics.get("overlap") or {}
    head_tail = metrics.get("head_tail") or {}
    pairs = metrics.get("sync_pairs") or []
    hotspots = (metrics.get("hotspots") or {}).get("instructions") or []
    code = metrics.get("code") or {}
    representative = metrics.get("representative") or {}
    sources = [item.get("path", "") for item in (trace.get("sources") or [])]
    # Compact labels for tables; the full paths stay in section 1.
    source_labels = [f"{Path(path).parent.name}/{Path(path).name}" for path in sources]
    source_label = ", ".join(source_labels) or "未采集"
    instr_source = (metrics.get("hotspots") or {}).get("source") or "未采集"
    available = bool(simulator)

    lines = [
        f"# 深度 Profiling 分析报告：{op_name}",
        "",
        "## 1. 算子基本信息",
        "",
        "| 字段 | 内容 |",
        "|---|---|",
        f"| 模式 | {'msopprof simulator' if available else 'op_summary / trace（未采集 simulator）'} |",
        f"| 算子名 / 目标对象 | {op_name} |",
        f"| 芯片 | {hw.get('chip_model') or '未提供'} |",
        f"| 分析核心 | core {trace.get('core', '未提供')} |",
        f"| 时间单位 | {unit} |",
        f"| 代表 case | {'是' if representative.get('ok') else '否（启动/排空占比高，结论不外推）'}"
        " |",
        f"| span / 头尾占比 | {_fmt(simulator.get('span'))} {unit} / {_fmt(head_tail.get('head_tail_pct'))}% |",
        f"| 主要产物 | {', '.join(sources) if sources else '未采集'} |",
        f"| 热点来源 | {instr_source} |",
        f"| 代码热点 | {code.get('source') or code.get('reason') or '未采集'} |",
        "",
        "数据来源：msopprof simulator 单核 trace、`core*_instr_exe.csv`、`core*_code_exe.csv`。"
        "驻留与重叠是代理指标，不是 PMU 服务时间或独占 stall。",
        "",
    ]
    if evidence.get("limitations"):
        lines.extend(
            ["限制：", ""] + [f"- {item}" for item in evidence["limitations"]] + [""]
        )

    # -- key data ---------------------------------------------------------
    rows = []
    if compute:
        rows.append(
            (
                "计算流水覆盖",
                f"{compute.get('pipe')} {_fmt(compute.get('coverage_pct'), 1)}%",
                "计算真正驻留的时间占比",
                source_label,
            )
        )
    for pipe in ("MTE2", "MTE3"):
        if pipe in busy:
            rows.append(
                (
                    f"{pipe} 覆盖",
                    f"{_fmt(busy[pipe].get('coverage_pct'), 1)}%",
                    f"{pipe} 驻留占比",
                    source_label,
                )
            )
    rows.append(
        (
            "计算内部空泡",
            f"{_fmt(gaps.get('pct_of_span'), 1)}% span / max {_fmt(gaps.get('max_us'))}{unit}",
            "同一条计算流水相邻区间之间的可观察 gap",
            source_label,
        )
    )
    rows.append(
        (
            "计算/MTE 重叠",
            f"{_fmt(100.0 * (overlap.get('compute_mte_fraction') or 0.0), 1)}% of compute",
            "计算区间与任一 MTE 区间的交集",
            source_label,
        )
    )
    rows.append(
        (
            "同步等待",
            f"{_fmt(waits.get('pct_of_span'), 1)}% span（与执行区间可重叠，不可相加）",
            "WAIT_FLAG/BAR 区间并集",
            source_label,
        )
    )
    if pairs:
        top = pairs[0]
        rows.append(
            (
                "最大同步链",
                f"{top['producer']}->{top['consumer']} flag {top['flag_id']}："
                f"{top['count']} 次 / {_fmt(top['total_us'])}{unit}",
                "按事件 ID 聚合的显式等待",
                source_label,
            )
        )
    if hotspots:
        top = hotspots[0]
        rows.append(
            (
                "最大指令热点",
                f"{top['instruction']}/{top['pipe']}：{_fmt(top['running_us'])}{unit}，{top['call_count']} 次",
                "跨所选 core 的 lane 求和，不是算子总耗时；并行 lane 可超过 span",
                instr_source,
            )
        )
    lines.extend(
        [
            "## 2. 关键数据 TOP5",
            "",
            "| 排名 | 指标/对象 | 数值/现象 | 意义 | 数据来源 |",
            "|---|---|---|---|---|",
        ]
    )
    if not rows:
        lines.append("| - | 未采集 | 未采集 | 未采集 | 未采集 |")
    for index, (name, value, meaning, source) in enumerate(rows[:5], 1):
        lines.append(f"| {index} | {name} | {value} | {meaning} | {source} |")
    lines.append("")

    # -- bottleneck -------------------------------------------------------
    lines.extend(
        [
            "## 3. 核心瓶颈 TOP5",
            "",
            "| 排名 | 瓶颈结论 | 判断依据 | 影响 | 数据来源 |",
            "|---|---|---|---|---|",
        ]
    )
    evidence_lines = evidence.get("causal_chain") or []
    conclusions = [
        (
            evidence.get("bottleneck_type"),
            evidence.get("component_diagnosis"),
            evidence.get("diagnosis_note"),
        )
    ]
    for item in evidence_lines:
        conclusions.append((item, item, "见因果链；不能由驻留单独证明独占 stall"))
    if gaps.get("top"):
        top = gaps["top"][0]
        during = (
            ", ".join(
                f"{k} {v:.2f}{unit}" for k, v in (top.get("during_us") or {}).items()
            )
            or "无其他流水"
        )
        conclusions.append(
            (
                "计算空泡区间",
                f"[{top['start']:.2f}, {top['end']:.2f}]{unit}，gap 内：{during}",
                "空泡内其他流水的活动是供应/依赖线索，不是唯一根因",
            )
        )
    for index, (conclusion, basis, impact) in enumerate(conclusions[:5], 1):
        lines.append(
            f"| {index} | {conclusion or '证据不足'} | {basis or '未提供'} | {impact or '未提供'} | "
            f"{source_label} |"
        )
    lines.append("")

    # -- actions ----------------------------------------------------------
    actions = [item for item in (evidence.get("candidate_actions") or []) if item]
    lines.extend(
        [
            "## 4. 优化建议 TOP5",
            "",
            "| 排名 | 建议 | 对应瓶颈 | 预期收益/目的 | 前提/来源 |",
            "|---|---|---|---|---|",
        ]
    )
    if not actions:
        lines.append("| - | 证据不足，暂不给出优化建议 | 未提供 | 未提供 | 未提供 |")
    for index, action in enumerate(actions[:5], 1):
        lines.append(
            f"| {index} | {action} | {evidence.get('bottleneck_type')} | "
            "待验证：减少对应空泡/等待或指令代价 | "
            f"{', '.join(evidence.get('suggested_strategies') or []) or '未提供'} |"
        )
    lines.extend(
        [
            "",
            "> 以上为待验证实验，不是实测收益。"
            "每轮只改变一个可解释的设计点，并保持精度契约；"
            "仿真变化不能直接当作上板加速比。",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="op_summary/trace/pipeline -> lingxi-evo profiling_evidence"
    )
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--op-name", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--wm-path", default=None)
    parser.add_argument(
        "--kernel", action="append", default=[], help="exact op/kernel name filter"
    )
    parser.add_argument(
        "--trace",
        action="append",
        type=Path,
        default=[],
        help="explicit Chrome trace file",
    )
    parser.add_argument(
        "--engine", choices=("auto", "cann", "tilelang", "msopprof-sim"), default="auto"
    )
    parser.add_argument("--core", type=int, default=0)
    parser.add_argument("--timestamp-unit", choices=("us", "ns", "cycle"), default=None)
    parser.add_argument(
        "--report",
        type=Path,
        default=None,
        help="Markdown report path (default: <output dir>/deep_profiling_report.md)",
    )
    args = parser.parse_args(argv)

    work_dir = Path(args.work_dir).expanduser().resolve()
    try:
        csv_path = _find_op_summary(work_dir)
        if args.trace:
            trace_paths = [p.expanduser().resolve() for p in args.trace]
            engine = (
                args.engine if args.engine != "auto" else _infer_engine(trace_paths)
            )
            ignored: list[str] = []
            trace_core = _infer_core(trace_paths, args.core)
        else:
            trace_paths, engine, ignored, trace_core = _discover_traces(
                work_dir, args.core
            )
        if trace_paths and engine is None:
            engine = _infer_engine(trace_paths)
        if trace_paths and engine is None:
            raise RuntimeError("cannot infer trace engine; pass --engine cann|tilelang")

        evidence = build_evidence(
            csv_path,
            args.op_name,
            args.wm_path,
            kernels=args.kernel,
            trace_paths=trace_paths,
            engine=engine or "auto",
            core=trace_core,
            timestamp_unit=args.timestamp_unit,
            work_dir=work_dir,
            trace_ignored=ignored,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"[ERROR] deep profiling failed: {exc}", file=sys.stderr)
        return 1

    output = Path(args.output).expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(
            {
                "profiling_evidence": evidence,
                "source_csv": str(csv_path) if csv_path else None,
                "source_trace": [str(p) for p in trace_paths],
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    report_path = (
        args.report.expanduser()
        if args.report
        else output.parent / "deep_profiling_report.md"
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        render_simulator_report(evidence, args.op_name, output), encoding="utf-8"
    )
    print(
        f"[分析] deep profiling: {evidence['bottleneck_type']} "
        f"({evidence['component_diagnosis']}, confidence={evidence['confidence']:.2f}, "
        f"trace={evidence.get('trace', {}).get('available')}, "
        f"source={evidence.get('synthesis_source')})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
