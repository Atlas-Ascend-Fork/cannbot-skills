#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Deterministic msprof op_summary CSV analyzer and pattern micro-card router for A2 (DAV_2201).

Parses real Ascend 910B op_summary*.csv files, distinguishes true scalar/serial bottlenecks
from wait-inclusive scalar_ratio on healthy MIX kernels (using work-pipe ratios), evaluates
optional L2 workspace budget & deterministic-vs-nondeterministic mode symmetry, and routes
directly to the relevant references/patterns/*.md micro-cards and probes.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path
from typing import Any

COMPUTE_TASK_TYPES = {"MIX_AIC", "MIX_AIV", "AI_CORE", "AI_VECTOR_CORE"}
DEFAULT_L2_BYTES = 192 * 1024 * 1024  # 192 MiB typical Ascend 910B L2
AIC_WORK_KEYS = (
    "aic_mac_ratio",
    "aic_fixpipe_ratio",
    "aic_mte1_ratio",
    "aic_mte2_ratio",
)
AIV_WORK_KEYS = (
    "aiv_vec_ratio",
    "aiv_mte2_ratio",
    "aiv_mte3_ratio",
)
PIPE_METRIC_KEYS = (
    *AIC_WORK_KEYS,
    "aic_scalar_ratio",
    *AIV_WORK_KEYS,
    "aiv_scalar_ratio",
)
ICACHE_METRIC_KEYS = ("aic_icache_miss_rate", "aiv_icache_miss_rate")


def _has_numeric(row: dict[str, str], *keys: str) -> bool:
    for k in keys:
        val = row.get(k)
        if val is not None and str(val).strip() not in ("", "N/A", "NA", "-"):
            try:
                float(str(val).strip())
                return True
            except ValueError:
                continue
    return False


def _parse_float(row: dict[str, str], *keys: str) -> float:
    for k in keys:
        val = row.get(k)
        if val is not None and str(val).strip() not in ("", "N/A", "NA", "-"):
            try:
                return float(str(val).strip())
            except ValueError:
                continue
    return 0.0


def _parse_int(row: dict[str, str], *keys: str) -> int:
    return int(round(_parse_float(row, *keys)))


def find_summary_csvs(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    if not path.is_dir():
        raise FileNotFoundError(f"profile path not found: {path}")
    csvs = sorted(path.rglob("op_summary*.csv"))
    if not csvs:
        raise FileNotFoundError(f"no op_summary*.csv found under: {path}")
    return csvs


def load_steady_metrics(path: Path, op_name_filter: str = "") -> dict[str, Any]:
    """Extract steady-state median kernel metrics from op_summary CSV(s)."""
    csvs = find_summary_csvs(path)
    candidates: list[dict[str, Any]] = []
    flt = op_name_filter.lower().strip()

    for csv_path in csvs:
        with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                task_type = (row.get("Task Type") or "").strip()
                if task_type and task_type not in COMPUTE_TASK_TYPES:
                    continue
                op_name = (row.get("Op Name") or "").strip()
                op_type = (row.get("OP Type") or "").strip()
                if flt and flt not in op_name.lower() and flt not in op_type.lower():
                    continue
                dur = _parse_float(row, "Task Duration(us)", "Duration(us)")
                if dur <= 0:
                    continue
                candidates.append(
                    {
                        "csv": str(csv_path),
                        "op_name": op_name or op_type or "unknown",
                        "op_type": op_type or op_name or "unknown",
                        "task_type": task_type or "UNKNOWN",
                        "duration_us": dur,
                        "block_num": _parse_int(row, "Block Num"),
                        "mix_block_num": _parse_int(row, "Mix Block Num"),
                        "aicore_time_us": _parse_float(row, "aicore_time(us)"),
                        "aiv_time_us": _parse_float(row, "aiv_time(us)"),
                        "aic_mac_ratio": _parse_float(row, "aic_mac_ratio"),
                        "aic_fixpipe_ratio": _parse_float(row, "aic_fixpipe_ratio"),
                        "aic_mte1_ratio": _parse_float(row, "aic_mte1_ratio"),
                        "aic_mte2_ratio": _parse_float(row, "aic_mte2_ratio"),
                        "aic_scalar_ratio": _parse_float(row, "aic_scalar_ratio"),
                        "aiv_vec_ratio": _parse_float(row, "aiv_vec_ratio"),
                        "aiv_mte2_ratio": _parse_float(row, "aiv_mte2_ratio"),
                        "aiv_mte3_ratio": _parse_float(row, "aiv_mte3_ratio"),
                        "aiv_scalar_ratio": _parse_float(row, "aiv_scalar_ratio"),
                        "aic_icache_miss_rate": _parse_float(
                            row, "aic_icache_miss_rate"
                        ),
                        "aiv_icache_miss_rate": _parse_float(
                            row, "aiv_icache_miss_rate"
                        ),
                        "present_keys": {
                            k: _has_numeric(row, k)
                            for k in (*PIPE_METRIC_KEYS, *ICACHE_METRIC_KEYS)
                        },
                    }
                )

    if not candidates:
        raise ValueError(
            f"no matching AI_CORE/MIX/AIV rows found in {path} (filter={op_name_filter!r})"
        )

    # Group by (op_type, task_type) and pick the group with highest total duration if no filter narrowed to one
    by_group: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for c in candidates:
        by_group.setdefault((c["op_type"], c["task_type"]), []).append(c)
    dominant_key = max(
        by_group, key=lambda k: sum(x["duration_us"] for x in by_group[k])
    )
    rows = by_group[dominant_key]

    # Skip first warmup row when >= 3 rows are present
    steady = rows[1:] if len(rows) >= 3 else rows

    def med(field: str) -> float:
        vals = []
        for r in steady:
            if field not in r["present_keys"] or r["present_keys"][field]:
                vals.append(r[field])
        if not vals:
            return 0.0
        return round(float(statistics.median(vals)), 4)

    present_pipe_keys = []
    for k in PIPE_METRIC_KEYS:
        if any(r["present_keys"][k] for r in steady):
            present_pipe_keys.append(k)
    present_icache_keys = []
    for k in ICACHE_METRIC_KEYS:
        if any(r["present_keys"][k] for r in steady):
            present_icache_keys.append(k)
    present_set = set(present_pipe_keys)

    aic_mac = med("aic_mac_ratio")
    aic_fix = med("aic_fixpipe_ratio")
    aic_mte1 = med("aic_mte1_ratio")
    aic_mte2 = med("aic_mte2_ratio")
    aic_scalar = med("aic_scalar_ratio")
    aiv_vec = med("aiv_vec_ratio")
    aiv_mte2 = med("aiv_mte2_ratio")
    aiv_mte3 = med("aiv_mte3_ratio")
    aiv_scalar = med("aiv_scalar_ratio")
    aic_icache = med("aic_icache_miss_rate")
    aiv_icache = med("aiv_icache_miss_rate")
    has_pipe_metrics = bool(present_pipe_keys)
    has_icache_metrics = bool(present_icache_keys)

    aic_work_max = round(max(aic_mac, aic_fix, aic_mte1, aic_mte2), 4)
    aiv_work_max = round(max(aiv_vec, aiv_mte2, aiv_mte3), 4)
    work_max_pipe = round(max(aic_work_max, aiv_work_max), 4)
    aiv_dma_sum = round(aiv_mte2 + aiv_mte3, 4)

    has_fix_and_mac = (
        "aic_fixpipe_ratio" in present_set and "aic_mac_ratio" in present_set
    )
    has_aiv_work = any(k in present_set for k in AIV_WORK_KEYS)
    has_aic_work = any(k in present_set for k in AIC_WORK_KEYS)

    return {
        "op_type": dominant_key[0],
        "task_type": dominant_key[1],
        "sample_count": len(steady),
        "total_rows_seen": len(rows),
        "duration_us": round(
            float(statistics.median(r["duration_us"] for r in steady)), 2
        ),
        "block_num": int(round(statistics.median(r["block_num"] for r in steady))),
        "mix_block_num": int(
            round(statistics.median(r["mix_block_num"] for r in steady))
        ),
        "aic_mac_ratio": aic_mac,
        "aic_fixpipe_ratio": aic_fix,
        "aic_mte1_ratio": aic_mte1,
        "aic_mte2_ratio": aic_mte2,
        "aic_scalar_ratio": aic_scalar,
        "aiv_vec_ratio": aiv_vec,
        "aiv_mte2_ratio": aiv_mte2,
        "aiv_mte3_ratio": aiv_mte3,
        "aiv_scalar_ratio": aiv_scalar,
        "aic_icache_miss_rate": aic_icache,
        "aiv_icache_miss_rate": aiv_icache,
        "has_pipe_metrics": has_pipe_metrics,
        "has_icache_metrics": has_icache_metrics,
        "present_pipe_keys": present_pipe_keys,
        "present_icache_keys": present_icache_keys,
        "aic_work_max": aic_work_max,
        "aiv_work_max": aiv_work_max,
        "work_max_pipe": work_max_pipe,
        "aiv_dma_sum": aiv_dma_sum,
        "fixpipe_to_mac_ratio": round(aic_fix / max(aic_mac, 1e-4), 2)
        if (has_fix_and_mac and (aic_fix > 0 or aic_mac > 0))
        else 0.0,
        "aiv_scalar_to_work_ratio": round(aiv_scalar / max(aiv_work_max, 1e-4), 2)
        if ("aiv_scalar_ratio" in present_set and has_aiv_work and aiv_scalar > 0)
        else 0.0,
        "aic_scalar_to_work_ratio": round(aic_scalar / max(aic_work_max, 1e-4), 2)
        if ("aic_scalar_ratio" in present_set and has_aic_work and aic_scalar > 0)
        else 0.0,
    }


def diagnose_metrics(
    metrics: dict[str, Any],
    *,
    expected_cores: int | None = None,
    workspace_bytes: int | None = None,
    l2_bytes: int = DEFAULT_L2_BYTES,
    det_us: float | None = None,
    nondet_us: float | None = None,
    det_symmetry_limit: float = 1.5,
    bound: str | None = None,
) -> dict[str, Any]:
    """Classify structural performance symptoms from calibrated A2 work-pipe metrics."""
    symptoms: list[dict[str, Any]] = []

    def add(code: str, severity: str, reason: str, card: str, probe: str) -> None:
        symptoms.append(
            {
                "code": code,
                "severity": severity,
                "reason": reason,
                "pattern_card": card,
                "probe": probe,
            }
        )

    task_type = metrics["task_type"]
    is_mix = task_type in ("MIX_AIC", "MIX_AIV")
    is_cube_or_mix = is_mix or task_type == "AI_CORE"
    is_vec_or_mix = is_mix or task_type == "AI_VECTOR_CORE"
    dur = float(metrics["duration_us"])
    blk = int(metrics["block_num"])
    if "present_pipe_keys" in metrics:
        present = set(metrics["present_pipe_keys"])
    elif metrics.get("has_pipe_metrics", True):
        present = set(PIPE_METRIC_KEYS)
    else:
        present = set()
    if "present_icache_keys" in metrics:
        icache_present = set(metrics["present_icache_keys"])
    elif metrics.get("has_icache_metrics", True):
        icache_present = set(ICACHE_METRIC_KEYS)
    else:
        icache_present = set()
    has_pipe = bool(present)

    def has_cols(*cols: str) -> bool:
        return all(c in present for c in cols)

    def has_any_cols(*cols: str) -> bool:
        return any(c in present for c in cols)

    # Default expected cores on 910B3 when not explicitly overridden
    if expected_cores is None:
        expected_cores = 20 if is_cube_or_mix else 40

    # 1. Underutilized cores (ignore tiny micro-kernels < 100 us)
    if dur >= 100.0 and blk > 0 and blk < int(0.75 * expected_cores):
        add(
            "UNDERUTILIZED_CORES",
            "P0",
            (
                f"Block Num={blk} < 75% of expected {expected_cores} cores (duration={dur} us); "
                "split inner/chunk axes across all cores"
            ),
            "references/patterns/cv_multislot_pipeline.md",
            "references/probes/cv_pipeline_overlap_probe.asc",
        )

    # 2. Fixpipe-dominated / crushed MAC on Cube/MIX (requires both aic_fixpipe_ratio and aic_mac_ratio)
    if (
        is_cube_or_mix
        and has_cols("aic_fixpipe_ratio", "aic_mac_ratio")
        and (
            (metrics["aic_fixpipe_ratio"] >= 0.25 and metrics["aic_mac_ratio"] < 0.12)
            or (
                metrics["aic_fixpipe_ratio"] >= 0.25
                and metrics["fixpipe_to_mac_ratio"] >= 3.5
                and metrics["aic_mac_ratio"] < 0.18
            )
            or (
                metrics["aic_fixpipe_ratio"] >= 0.12
                and metrics["fixpipe_to_mac_ratio"] >= 3.0
                and metrics["aic_mac_ratio"] < 0.08
            )
        )
    ):
        add(
            "FIXPIPE_DOMINATED_LOW_MAC",
            "P0",
            (
                f"aic_fixpipe={metrics['aic_fixpipe_ratio']:.3f} vs aic_mac={metrics['aic_mac_ratio']:.3f} "
                f"(ratio={metrics['fixpipe_to_mac_ratio']:.1f}x); check serialized L0/PipeBarrier<PIPE_M>, "
                "per-chunk GM atomic Fixpipe, missing 512B base/dstStride alignment "
                "(fixpipe_512b_alignment_probe.asc), "
                "missing multi-step L0C accum/F322F16 quant, or tiny Cube offload to AIV"
            ),
            "references/patterns/cube_l0_serial_and_atomic.md",
            "references/probes/l0_serial_barrier_and_atomic_accum_probe.asc",
        )

    # 3. True AIV scalar dominance (distinguished from healthy cross-core wait using work-pipe check!)
    mac_known_for_aiv = (not is_cube_or_mix) or has_cols("aic_mac_ratio")
    if (
        has_cols("aiv_scalar_ratio")
        and has_any_cols(*AIV_WORK_KEYS)
        and mac_known_for_aiv
        and metrics["aiv_scalar_ratio"] >= 0.35
        and metrics["aiv_scalar_to_work_ratio"] >= 2.0
        and (
            (
                metrics["aiv_work_max"] < 0.25
                and ((not is_cube_or_mix) or metrics["aic_mac_ratio"] < 0.20)
            )
            or (
                has_cols("aiv_vec_ratio")
                and metrics["aiv_scalar_ratio"] >= 0.50
                and metrics["aiv_work_max"] < 0.35
                and metrics["aiv_vec_ratio"] < 0.15
                and ((not is_cube_or_mix) or metrics["aic_mac_ratio"] < 0.12)
            )
        )
    ):
        add(
            "AIV_SCALAR_DOMINATED",
            "P0",
            (
                f"aiv_scalar={metrics['aiv_scalar_ratio']:.3f} dominates aiv_work_max={metrics['aiv_work_max']:.3f} "
                f"({metrics['aiv_scalar_to_work_ratio']:.1f}x) while aic_mac={metrics['aic_mac_ratio']:.3f} is low; "
                "eliminate per-row scalar loops, Level-2 ReduceSum/Max, and 1x index scans"
            ),
            "references/patterns/aiv_scalar_and_reduction.md",
            "references/probes/sorted_unique_span_scan_probe.asc",
        )

    # 4. True AIC scalar / high-level Matmul or serial L0 stall
    if (
        is_cube_or_mix
        and has_cols("aic_scalar_ratio", "aic_mac_ratio")
        and ((not is_mix) or has_any_cols(*AIV_WORK_KEYS))
        and metrics["aic_scalar_ratio"] >= 0.35
        and metrics["aic_mac_ratio"] < 0.15
        and metrics["work_max_pipe"] < 0.30
    ):
        add(
            "AIC_SCALAR_OR_SERIAL_STALL",
            "P0",
            (
                f"aic_scalar={metrics['aic_scalar_ratio']:.3f} with crushed aic_mac={metrics['aic_mac_ratio']:.3f} "
                f"and low work_max_pipe={metrics['work_max_pipe']:.3f}; replace per-tile MatmulImpl::IterateAll/End "
                "or serialized L0 barriers with direct ND2NZ+LoadData+Mmad+Fixpipe ping-pong"
            ),
            "references/patterns/cube_l0_serial_and_atomic.md",
            "references/probes/matmul_hl_vs_lowlevel_probe.asc",
        )

    # 4b. I-Cache thrashing on AIV or AIC (DAV_2201 small L1 I-Cache cliff)
    aiv_ic = (
        float(metrics.get("aiv_icache_miss_rate", 0.0))
        if "aiv_icache_miss_rate" in icache_present
        else 0.0
    )
    aic_ic = (
        float(metrics.get("aic_icache_miss_rate", 0.0))
        if "aic_icache_miss_rate" in icache_present
        else 0.0
    )
    max_ic = max(aiv_ic, aic_ic)
    if icache_present and dur >= 100.0 and max_ic >= 0.005:
        sev = "P0" if max_ic >= 0.01 else "P1"
        add(
            "ICACHE_THRASHING",
            sev,
            (
                f"icache_miss_rate elevated (aiv={aiv_ic:.4f}, aic={aic_ic:.4f}); "
                "hot loop exceeded DAV_2201 L1 I-Cache — deduplicate inlined branches/prefetch copies "
                "and check readelf -sW"
            ),
            "references/patterns/cv_multislot_pipeline.md",
            "references/probes/cv_pipeline_overlap_probe.asc",
        )

    # 5. Severe global pipeline bubble (require primary compute pipe columns for active core types)
    bubble_cols_present = (
        has_pipe
        and ((not is_cube_or_mix) or has_cols("aic_mac_ratio"))
        and ((not is_vec_or_mix) or has_cols("aiv_vec_ratio"))
    )
    if bubble_cols_present and dur >= 100.0 and metrics["work_max_pipe"] < 0.25:
        add(
            "SEVERE_PIPELINE_BUBBLE",
            "P0",
            (
                f"work_max_pipe={metrics['work_max_pipe']:.3f} < 0.25 (duration={dur} us); "
                "both AIC and AIV compute/DMA pipes are mostly idle — check S=1 lockstep or inner-loop SyncAll"
            ),
            "references/patterns/cv_multislot_pipeline.md",
            "references/probes/cv_batched_ring_probe.asc",
        )

    # 5b. Crushed Cube compute utilization on compute-bound kernels (requires aic_mac_ratio)
    if (
        is_cube_or_mix
        and has_cols("aic_mac_ratio")
        and str(bound or "").lower() == "compute"
        and dur >= 100.0
        and metrics["aic_mac_ratio"] < 0.15
    ):
        add(
            "CRUSHED_COMPUTE_UTILIZATION",
            "P0",
            (
                f"Roofline-classified compute-bound kernel has crushed aic_mac={metrics['aic_mac_ratio']:.3f} < 0.15 "
                f"(duration={dur} us, work_max_pipe={metrics['work_max_pipe']:.3f}); eliminate legacy per-chunk "
                "serial barriers, high-level Matmul wrappers, or tiny-tile L1/L0 reload loops"
            ),
            "references/patterns/cube_l0_serial_and_atomic.md",
            "references/probes/l0_serial_barrier_and_atomic_accum_probe.asc",
        )

    # 6. Sparse / uncoalesced AIV DMA bound (requires aiv_vec_ratio and at least one AIV DMA column)
    if (
        has_cols("aiv_vec_ratio")
        and has_any_cols("aiv_mte2_ratio", "aiv_mte3_ratio")
        and (
            (metrics["aiv_dma_sum"] >= 0.55 and metrics["aiv_vec_ratio"] < 0.25)
            or (metrics["aiv_dma_sum"] >= 0.50 and metrics["aiv_vec_ratio"] < 0.20)
        )
    ):
        add(
            "AIV_DMA_BOUND",
            "P1",
            (
                f"aiv_mte2+mte3={metrics['aiv_dma_sum']:.3f} >= 0.55 with low aiv_vec={metrics['aiv_vec_ratio']:.3f}; "
                "batch 8-16 KB source DMA, merge contiguous spans/super-tasks, and use compact active rowList"
            ),
            "references/patterns/sparse_dma_and_l2_budget.md",
            "references/probes/sparse_dma_batch_probe.asc",
        )

    # 7. L2 workspace overflow budget check
    if workspace_bytes is not None and float(l2_bytes) > 0:
        ws_f = float(workspace_bytes)
        l2_f = float(l2_bytes)
        ratio = ws_f / l2_f
        if ratio > 1.0:
            add(
                "L2_WORKSPACE_OVERFLOW",
                "P0",
                (
                    f"workspace={ws_f / (1024 * 1024):.1f} MiB exceeds "
                    f"L2={l2_f / (1024 * 1024):.1f} MiB ({ratio:.2f}x); "
                    "switch to chunk-level ring slots (<0.5x L2), downcast Fixpipe, or target-outer L2 order"
                ),
                "references/patterns/sparse_dma_and_l2_budget.md",
                "references/probes/l2_traversal_locality_probe.asc",
            )
        elif ratio > 0.5:
            add(
                "L2_WORKSPACE_PRESSURE",
                "P1",
                (
                    f"workspace={ws_f / (1024 * 1024):.1f} MiB > 50% of "
                    f"L2={l2_f / (1024 * 1024):.1f} MiB "
                    f"({ratio:.2f}x); risk of L2 thrashing alongside inputs/outputs"
                ),
                "references/patterns/sparse_dma_and_l2_budget.md",
                "references/probes/l2_traversal_locality_probe.asc",
            )

    # 8. Deterministic vs non-deterministic mode symmetry check
    det_ratio = None
    if det_us is not None and nondet_us is not None and float(nondet_us) > 0:
        det_f = float(det_us)
        nondet_f = float(nondet_us)
        det_ratio = round(det_f / nondet_f, 2)
        if det_ratio > det_symmetry_limit:
            add(
                "DET_MODE_ASYMMETRY",
                "P0",
                (
                    f"deterministic={det_f:.2f} us vs non-deterministic={nondet_f:.2f} us "
                    f"({det_ratio:.2f}x > {det_symmetry_limit:.2f}x limit); apply sorted-unique fast path, "
                    "int32 fixed-point commutative atomic, or compact/direct-downcast det tiling"
                ),
                "references/patterns/deterministic_and_mode_symmetry.md",
                "references/probes/sorted_unique_span_scan_probe.asc",
            )

    # 9. Informational note when PMU PipeUtilization columns are absent/partial or 910B wait-inclusive scalar_ratio
    expected_core_cols = []
    if is_cube_or_mix:
        expected_core_cols.extend(["aic_mac_ratio", "aic_fixpipe_ratio"])
    if is_vec_or_mix:
        expected_core_cols.append("aiv_vec_ratio")
    missing_core_cols = [c for c in expected_core_cols if c not in present]
    if not has_pipe:
        add(
            "MISSING_PIPE_UTILIZATION_METRICS",
            "INFO",
            (
                "CSV lacks populated PipeUtilization PMU columns; pipe-ratio symptom rules were skipped "
                "(re-collect with --aic-metrics=PipeUtilization for pipe diagnosis)"
            ),
            "references/patterns/cv_multislot_pipeline.md",
            "references/probes/cv_pipeline_overlap_probe.asc",
        )
    elif missing_core_cols:
        add(
            "PARTIAL_PIPE_UTILIZATION_METRICS",
            "INFO",
            (
                f"CSV missing or N/A for key PMU columns {missing_core_cols}; "
                "rules depending on absent columns were skipped to avoid zero-fallback false positives"
            ),
            "references/patterns/cv_multislot_pipeline.md",
            "references/probes/cv_pipeline_overlap_probe.asc",
        )
    p0_list = [s for s in symptoms if s["severity"] == "P0"]
    if (
        has_pipe
        and not p0_list
        and (
            ("aic_scalar_ratio" in present and metrics["aic_scalar_ratio"] >= 0.45)
            or ("aiv_scalar_ratio" in present and metrics["aiv_scalar_ratio"] >= 0.45)
        )
    ):
        add(
            "SCALAR_INCLUDES_WAIT_NOTE",
            "INFO",
            (
                f"High scalar_ratio (aic={metrics['aic_scalar_ratio']:.3f}, aiv={metrics['aiv_scalar_ratio']:.3f}) "
                f"coexists with healthy active work pipes (work_max_pipe={metrics['work_max_pipe']:.3f}, "
                f"aic_mac={metrics['aic_mac_ratio']:.3f}, aiv_vec={metrics['aiv_vec_ratio']:.3f}); "
                "on 910B msprof, scalar_ratio includes WaitFlag/CrossCoreWaitFlag wait cycles"
            ),
            "references/patterns/aiv_scalar_and_reduction.md",
            "references/probes/cv_batched_ring_probe.asc",
        )

    p0_codes = [s["code"] for s in symptoms if s["severity"] == "P0"]
    p1_codes = [s["code"] for s in symptoms if s["severity"] == "P1"]
    routed_cards = sorted(
        {s["pattern_card"] for s in symptoms if s["severity"] in ("P0", "P1")}
    )
    routed_probes = sorted(
        {s["probe"] for s in symptoms if s["severity"] in ("P0", "P1")}
    )

    return {
        "health_status": "STRUCTURAL_GAP"
        if p0_codes
        else ("TUNABLE" if p1_codes else "HEALTHY"),
        "has_pipe_metrics": has_pipe,
        "present_pipe_keys": sorted(present),
        "metrics": metrics,
        "workspace_bytes": workspace_bytes,
        "l2_bytes": l2_bytes,
        "det_to_nondet_ratio": det_ratio,
        "p0_symptoms": p0_codes,
        "p1_symptoms": p1_codes,
        "routed_pattern_cards": routed_cards,
        "routed_probes": routed_probes,
        "symptoms": symptoms,
    }


def render_markdown(diag: dict[str, Any]) -> str:
    m = diag["metrics"]
    lines = [
        "# A2 msprof Structural Diagnosis & Pattern Routing",
        "",
        f"- Op: `{m['op_type']}` (`{m['task_type']}`), steady samples: `{m['sample_count']}`",
        f"- Median Duration: `{m['duration_us']} us`, Block Num: `{m['block_num']}` (Mix: `{m['mix_block_num']}`)",
        (
            f"- Active Work Pipes: `work_max_pipe={m['work_max_pipe']:.3f}`, "
            f"`aic_mac={m['aic_mac_ratio']:.3f}`, `aic_fixpipe={m['aic_fixpipe_ratio']:.3f}`, "
            f"`aiv_vec={m['aiv_vec_ratio']:.3f}`, `aiv_dma={m['aiv_dma_sum']:.3f}`"
        ),
        (
            f"- Scalar (wait-inclusive on 910B): `aic_scalar={m['aic_scalar_ratio']:.3f}`, "
            f"`aiv_scalar={m['aiv_scalar_ratio']:.3f}`"
        ),
        (
            f"- Health Status: **`{diag['health_status']}`** "
            f"(`P0={len(diag['p0_symptoms'])}`, `P1={len(diag['p1_symptoms'])}`)"
        ),
        "",
    ]
    if diag["symptoms"]:
        lines.append("| Severity | Symptom | Diagnosis | Routed Pattern Card |")
        lines.append("|---|---|---|---|")
        for s in diag["symptoms"]:
            lines.append(
                f"| `{s['severity']}` | `{s['code']}` | {s['reason']} | `{s['pattern_card']}` |"
            )
    if diag["routed_pattern_cards"]:
        lines.extend(["", "## Next Micro-Cards to Load (Read ONLY These)"])
        for c in diag["routed_pattern_cards"]:
            lines.append(f"- `{c}`")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Analyze A2 msprof op_summary CSV and route to pattern micro-cards."
    )
    ap.add_argument("profile", help="Path to op_summary*.csv or PROF_* directory")
    ap.add_argument(
        "--op-name",
        default="",
        help="Optional case-insensitive substring filter on Op Name / OP Type",
    )
    ap.add_argument(
        "--expected-cores",
        type=int,
        default=None,
        help="Expected core count (default: 20 MIX/AIC, 40 AIV)",
    )
    ap.add_argument(
        "--workspace-bytes",
        type=int,
        default=None,
        help="Total kernel workspace bytes across active cores",
    )
    ap.add_argument(
        "--l2-bytes",
        type=int,
        default=DEFAULT_L2_BYTES,
        help="On-chip L2 capacity in bytes (default 192 MiB)",
    )
    ap.add_argument(
        "--det-csv",
        default="",
        help="Optional deterministic-mode op_summary CSV for mode-symmetry check",
    )
    ap.add_argument(
        "--nondet-csv",
        default="",
        help="Optional non-deterministic-mode op_summary CSV for mode-symmetry check",
    )
    ap.add_argument(
        "--det-limit",
        type=float,
        default=1.5,
        help="Max allowed det/nondet latency ratio (default 1.5)",
    )
    ap.add_argument(
        "--bound",
        choices=("", "compute", "memory"),
        default="",
        help="Optional Roofline bound class ('compute' or 'memory') to catch crushed Cube utilization",
    )
    ap.add_argument("--format", choices=("json", "md", "both"), default="json")
    ap.add_argument("--out", default="", help="Optional output file path")
    ap.add_argument(
        "--fail-on-p0",
        action="store_true",
        help="Exit 1 if any P0 structural symptom is detected",
    )
    args = ap.parse_args(argv)

    metrics = load_steady_metrics(Path(args.profile), args.op_name)
    det_us = (
        load_steady_metrics(Path(args.det_csv), args.op_name)["duration_us"]
        if args.det_csv
        else None
    )
    nondet_us = (
        load_steady_metrics(Path(args.nondet_csv), args.op_name)["duration_us"]
        if args.nondet_csv
        else None
    )

    diag = diagnose_metrics(
        metrics,
        expected_cores=args.expected_cores,
        workspace_bytes=args.workspace_bytes,
        l2_bytes=args.l2_bytes,
        det_us=det_us,
        nondet_us=nondet_us,
        det_symmetry_limit=args.det_limit,
        bound=args.bound or None,
    )

    json_text = json.dumps(diag, ensure_ascii=False, indent=2)
    md_text = render_markdown(diag)
    if args.out:
        out_p = Path(args.out)
        if args.format == "both":
            out_p.with_suffix(".json").write_text(json_text + "\n", encoding="utf-8")
            out_p.with_suffix(".md").write_text(md_text, encoding="utf-8")
        elif args.format == "json":
            out_p.write_text(json_text + "\n", encoding="utf-8")
        else:
            out_p.write_text(md_text, encoding="utf-8")
    else:
        if args.format in ("json", "both"):
            print(json_text)
        if args.format == "md":
            print(md_text, end="")

    if args.fail_on_p0 and diag["p0_symptoms"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
