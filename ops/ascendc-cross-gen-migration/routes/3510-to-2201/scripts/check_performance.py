# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


"""Recompute a frozen per-case performance policy after full precision validation."""

import argparse
import csv
import hashlib
import json
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
import re
from statistics import median

from torch_reference import require_910b
from diagnose_profile import DEFAULT_L2_BYTES, diagnose_metrics, load_steady_metrics

SCALE_REGIMES = {"tiny_or_decode", "short", "long"}
DEFAULT_EFFICIENCY = {
    "long": Fraction(4, 5),  # 0.80 (compute-bound default)
    "short": Fraction(1, 2),  # 0.50
    "tiny_or_decode": Fraction(1, 2),  # 0.50
}
DEFAULT_LONG_MEMORY_EFFICIENCY = Fraction(7, 10)  # 0.70 (910B3 STREAM ~77.8%)
NON_EXEC_DECISIONS = {
    "proposed",
    "planned",
    "recommended",
    "analysis_only",
    "review_only",
    "not_executed",
    "skipped",
    "deferred",
}


def default_efficiency_for(regime, bound):
    if regime == "long" and bound == "memory":
        return DEFAULT_LONG_MEMORY_EFFICIENCY
    return DEFAULT_EFFICIENCY[regime]


def _has_positive_timing(val):
    if isinstance(val, (int, float, Decimal)) and not isinstance(val, bool):
        return val > 0
    if isinstance(val, dict) and val:
        return all(
            isinstance(v, (int, float, Decimal)) and not isinstance(v, bool) and v > 0
            for v in val.values()
        )
    return False


def _is_executed_round(item):
    if not isinstance(item, dict):
        return False
    if (
        item.get("executed") is False
        or item.get("read_only") is True
        or item.get("analysis_only") is True
    ):
        return False
    dec = str(item.get("decision") or item.get("status") or "").strip().lower()
    if dec in NON_EXEC_DECISIONS:
        return False
    return _has_positive_timing(item.get("before_us")) and _has_positive_timing(
        item.get("after_us")
    )


def _round_gain_pct(item):
    gp = item.get("gain_pct")
    if isinstance(gp, (int, float, Decimal)) and not isinstance(gp, bool):
        return float(gp)
    b_us = item.get("before_us")
    a_us = item.get("after_us")
    if (
        isinstance(b_us, (int, float, Decimal))
        and not isinstance(b_us, bool)
        and isinstance(a_us, (int, float, Decimal))
        and not isinstance(a_us, bool)
        and b_us > 0
    ):
        return (float(b_us) - float(a_us)) / float(b_us) * 100.0
    return None


def require(ok, why):
    if not ok:
        raise ValueError(why)


def unique(pairs):
    result = dict(pairs)
    require(len(result) == len(pairs), "duplicate key")
    return result


def read(path):
    return json.loads(path.read_bytes(), object_pairs_hook=unique, parse_float=Decimal)


def positive(v):
    require(
        type(v) in (Decimal, int)
        and Decimal(v).is_finite()
        and v > 0
        and -30 <= Decimal(v).as_tuple().exponent <= 30,
        "expected positive finite number",
    )
    return Fraction(v)


def non_negative(v):
    require(
        type(v) in (Decimal, int)
        and Decimal(v).is_finite()
        and v >= 0
        and -30 <= Decimal(v).as_tuple().exponent <= 30,
        "expected non-negative finite number",
    )
    return Fraction(v)


def sha(v):
    require(
        isinstance(v, str) and re.fullmatch("[0-9a-f]{64}", v) and len(set(v)) > 1,
        "invalid digest",
    )
    return v


def file_at(root, info):
    require(not Path(info["file"]).is_absolute(), "expected path within this run")
    p = (root / info["file"]).resolve(strict=True)
    require(
        p.is_relative_to(root.resolve()) and p.is_file() and p.stat().st_size,
        "missing local evidence",
    )
    h = hashlib.sha256()
    with p.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    require(h.hexdigest() == sha(info["sha256"]), f"changed evidence {p.name}")
    return p


def text_fields(d, *fields):
    for f in fields:
        require(isinstance(d.get(f), str) and d[f].strip(), f"missing {f}")


def hardware(root, info, arch):
    spec = read(file_at(root, info))
    require(
        spec["arch"] == arch and spec["kind"] == "theoretical",
        "wrong chip or rate class",
    )
    text_fields(spec, "soc", "scope", "source")
    file_at(root, spec["evidence"])
    return spec


def peak(spec, resource):
    prefix, _, unit = resource.partition(":")
    require(prefix in {"hbm", "l2", "cube", "vector"} and unit, "unresolved bottleneck")
    return positive(spec["rates"][resource])


def scaled_floor(phases, source, target):
    """Critical path partition. Never add overlapping pipe utilization counters."""
    require(isinstance(phases, list) and phases, "missing source critical path")
    cursor = Fraction(0)
    projected = Fraction(0)
    for p in phases:
        text_fields(p, "bound", "basis")
        require(
            type(p["start_us"]) in (int, Decimal) and p["start_us"] == cursor,
            "gap or overlap in source path",
        )
        finish = positive(p["end_us"])
        require(finish > cursor, "non-positive interval")
        k = p["bound"]
        projected += (finish - cursor) * peak(source, k) / peak(target, k)
        cursor = finish
    return cursor / projected


def torch_verdict(root, model, spec, base_us, us):
    """Evaluate unified Roofline physical efficiency (T_ideal / T_actual) for a torch-mode case.

    Speedup (base_us / us) is reported as a reference metric and does not gate pass/fail.
    """
    regime = model.get("scale_regime")
    require(regime in SCALE_REGIMES, "missing or invalid scale_regime")

    flops = non_negative(model["useful_flops"])
    t_compute = Fraction(0)
    mfu = None
    if flops > 0:
        kind = model["engine"]
        require(
            isinstance(kind, str) and kind.startswith(("cube:", "vector:")),
            "use matching FLOP engine",
        )
        rate = peak(spec, kind)
        t_compute = flops * 1_000_000 / rate
        mfu = t_compute / us
        require(
            mfu <= 1,
            "MFU exceeds 1: check dimensions, dtype, units, and timing boundary",
        )

    bw_key = model["bandwidth"]
    require(isinstance(bw_key, str) and bw_key.startswith("hbm:"), "HBM rate required")
    hbm_bytes = positive(model["hbm_bytes"])
    theo_bw = peak(spec, bw_key)
    t_memory = hbm_bytes * 1_000_000 / theo_bw
    bw_util = t_memory / us
    require(
        bw_util <= 1,
        "effective HBM bandwidth exceeds theoretical peak: "
        "working set may fit in L2 cache or hbm_bytes is inflated",
    )
    achieved_bw = hbm_bytes * 1_000_000 / us

    t_ideal = max(t_compute, t_memory)
    require(t_ideal > 0, "non-positive theoretical time")
    bound = "compute" if t_compute >= t_memory else "memory"
    efficiency = t_ideal / us

    default_floor = default_efficiency_for(regime, bound)
    eff_floor = (
        positive(model["min_efficiency"])
        if "min_efficiency" in model
        else default_floor
    )
    require(eff_floor <= 1, "invalid min_efficiency")
    probe_eff = None
    if "probe_efficiency" in model:
        probe_eff = positive(model["probe_efficiency"])
        require(probe_eff <= 1, "invalid probe_efficiency")
        min_probe_ratio = Fraction(13, 20) if regime == "long" else Fraction(9, 20)
        require(
            eff_floor >= probe_eff * min_probe_ratio,
            f"min_efficiency discounts probe_efficiency below {float(min_probe_ratio):.2f}x ({regime}); "
            "optimize kernel or document additive per-stage bound",
        )
    if eff_floor < default_floor:
        text_fields(model, "efficiency_basis")
        require(
            "efficiency_evidence" in model,
            "missing efficiency_evidence for adjusted min_efficiency",
        )
        file_at(root, model["efficiency_evidence"])
        if eff_floor * 2 < default_floor:
            require(
                "optimization_evidence" in model,
                "missing optimization_evidence for min_efficiency below half of regime default",
            )
            opt_path = file_at(root, model["optimization_evidence"])
            require(
                opt_path.suffix.lower() == ".json",
                "optimization_evidence must be a .json file containing executed rounds",
            )
            opt_data = read(opt_path)
            require(
                isinstance(opt_data, dict),
                "optimization_evidence must be a JSON object with a rounds list",
            )
            require(
                opt_data.get("read_only") is not True
                and opt_data.get("analysis_only") is not True,
                "read-only or analysis-only optimization_evidence cannot justify deep min_efficiency adjustment",
            )
            rounds = opt_data.get("rounds")
            require(
                isinstance(rounds, list),
                "optimization_evidence.rounds must be a list of measured round objects",
            )
            exec_rounds = [r for r in rounds if _is_executed_round(r)]
            require(
                len(exec_rounds) >= 3,
                "deep min_efficiency adjustment requires at least 3 structural optimization rounds "
                "with real measured positive before_us and after_us",
            )
            has_pivot = any(
                str(r.get("tier", "")).lower()
                in ("structural_pivot", "tier1_structural", "pivot")
                for r in exec_rounds
            )
            consec_micro = 0
            max_consec_micro = 0
            for r in exec_rounds:
                gp = _round_gain_pct(r)
                if gp is not None and gp < 15.0:
                    consec_micro += 1
                    max_consec_micro = max(max_consec_micro, consec_micro)
                else:
                    consec_micro = 0
            pivot_waiver = str(opt_data.get("pivot_waiver_reason") or "").strip()
            if max_consec_micro >= 2 and not has_pivot and not pivot_waiver:
                require(
                    False,
                    "stagnation detected (>=2 consecutive rounds <15% gain) without an "
                    "architectural pivot (tier='structural_pivot') or pivot_waiver_reason",
                )

    speed = base_us / us
    verdict = dict(
        scale_regime=regime,
        bound=bound,
        t_compute_us=float(t_compute),
        t_memory_us=float(t_memory),
        t_ideal_us=float(t_ideal),
        efficiency=float(efficiency),
        min_efficiency=float(eff_floor),
        default_min_efficiency=float(default_floor),
        achieved_bw_gbs=float(achieved_bw / 1_000_000_000),
        bw_util=float(bw_util),
        speedup=float(speed),
        passed=efficiency >= eff_floor,
    )
    if mfu is not None:
        verdict["mfu"] = float(mfu)
    if probe_eff is not None:
        verdict["probe_efficiency"] = float(probe_eff)
    if eff_floor < default_floor:
        verdict["efficiency_basis"] = model["efficiency_basis"]
    return verdict


def device_time(path, op, device):
    with path.open(encoding="utf-8-sig", newline="") as f:
        data = list(csv.DictReader(f))
    require(
        len(data) == 20
        and all(r["Stream ID"] for r in data)
        and len({r["Stream ID"] for r in data}) == 1,
        "need ten warmup/target pairs on one stream",
    )
    require(
        all(r["Op Name"] == op and r["Device_id"] == str(device) for r in data),
        "wrong task or device",
    )
    starts = [positive(Decimal(r["Task Start Time(us)"])) for r in data]
    require(all(a < b for a, b in zip(starts, starts[1:])), "invalid task order")
    times = [positive(Decimal(r["Task Duration(us)"])) for r in data]
    return median(times[1::2])


def pair_times(record):
    rows = record["samples"]
    require(len(rows) == 20, "incomplete paired run")
    values = {"torch": [], "migrated": []}
    for i, row in enumerate(rows):
        group = i // 2
        role = ("torch", "migrated")[(group + i) % 2]
        require(row["role"] == role and row["group"] == group, "wrong pair order")
        values[role].append(positive(row["us"]))
    return median(values["torch"]), median(values["migrated"])


def evaluate(root, plan, plan_hash, package, report):
    cfg = plan["benchmark"]
    mode = cfg["mode"]
    require(
        isinstance(cfg["cases"], dict) and isinstance(report["cases"], dict),
        "invalid cases",
    )
    require(
        plan["mode"] == "full" and plan["performance"] is True, "full plan required"
    )
    require(
        mode in ("a5", "torch") and report["mode"] == mode, "changed benchmark mode"
    )
    require(
        report["plan_sha256"] == plan_hash and report["package_sha256"] == package,
        "wrong plan or package",
    )
    require(
        report["functional_gaps"] == [] and report["unresolved_failures"] == [],
        "incomplete functionality or unresolved correctness failure",
    )
    require(report["operator"] == cfg["operator"], "wrong operator")
    text_fields(cfg, "operator")
    text_fields(report, "cann", "driver", "soc")
    ids = [c["id"] for c in plan["cases"] if "performance" in c["groups"]]
    require(
        ids
        and len(ids) == len(set(ids))
        and set(ids) == set(report["cases"]) == set(cfg["cases"]),
        "performance scope differs from frozen plan",
    )
    file_at(root, cfg["interface_review"])
    target = hardware(root, cfg["target"], 2201)
    require(report["soc"] == target["soc"], "wrong target SKU")
    if mode == "a5":
        source = hardware(root, cfg["source"], 3510)
        text_fields(report, "a5_cann", "a5_driver")
        require(
            report["a5_soc"] == source["soc"] and source["scope"] == target["scope"],
            "incompatible source SKU or scope",
        )
        require(sha(cfg["source_sha256"]) == report["source_sha256"], "source changed")
        require(
            sha(report["a5_package_sha256"]) == cfg["a5_package_sha256"] != package,
            "wrong source binary",
        )
    else:
        require_910b(target["soc"])
        file_at(root, cfg["reference"])
        text_fields(cfg, "torch", "torch_npu")
        regimes = set()
        for key in ids:
            reg = cfg["cases"][key].get("scale_regime")
            require(reg in SCALE_REGIMES, f"missing or invalid scale_regime for {key}")
            regimes.add(reg)
        require(
            "short" in regimes
            or str(cfg.get("no_short_sequence_reason") or "").strip(),
            "missing short-sequence performance case (tiny_or_decode does not replace short)",
        )
        require(
            "long" in regimes or str(cfg.get("no_long_sequence_reason") or "").strip(),
            "missing long-sequence performance case",
        )
    results = []
    used = set()
    for key in ids:
        e, c = report["cases"][key], cfg["cases"][key]
        require(
            e["reference_correct"] is True and e["candidate_correct"] is True,
            "unverified data",
        )
        require(
            sha(c["input_sha256"]) == e["input_sha256"] == e["reference_input_sha256"],
            "input mismatch",
        )
        file_at(root, e["profile"])
        if mode == "a5":
            file_at(root, c["analysis"])
            text_fields(c, "a5_task", "migrated_task")
            floor = scaled_floor(c["phases"], source, target)
            times = []
            for role in ("a5", "migrated"):
                trace = e[role]
                require(trace["op"] == c[role + "_task"], "unexpected kernel")
                path = file_at(root, trace)
                require(trace["sha256"] not in used, "trace reused")
                used.add(trace["sha256"])
                times.append(device_time(path, trace["op"], trace["device"]))
            a, b = times
            verdict = dict(
                ratio=float(a / b), minimum=float(floor), passed=a / b >= floor
            )
        else:
            file_at(root, c["cost_evidence"])
            rec = read(file_at(root, e["paired"]))
            require(e["paired"]["sha256"] not in used, "timings reused")
            used.add(e["paired"]["sha256"])
            require(
                rec["input_sha256"] == c["input_sha256"]
                and rec["device"] == target["soc"]
                and rec["reference_sha256"] == cfg["reference"]["sha256"],
                "reference mismatch",
            )
            require(
                rec["ops"] == c["ops"]
                and len(rec["ops"]) >= 2
                and all(op.startswith("aten.") for op in rec["ops"]),
                "operator list changed",
            )
            require(
                (rec["torch"], rec["torch_npu"]) == (cfg["torch"], cfg["torch_npu"]),
                "framework changed",
            )
            a, b = pair_times(rec)
            verdict = torch_verdict(root, c, target, a, b)
        # Optional msprof op_summary structural health inspection
        explicit_msprof = bool(e.get("msprof_csv")) or bool(
            str(e.get("msprof_op_name") or "").strip()
        )
        prof_info = e.get("msprof_csv") or e["profile"]
        prof_path = file_at(root, prof_info)
        structural_health = None
        if prof_path.suffix.lower() == ".csv":
            with prof_path.open("r", encoding="utf-8-sig") as _fh:
                head_line = _fh.readline()
            if "Task Duration(us)" in head_line and "Task Type" in head_line:
                m_steady = load_steady_metrics(
                    prof_path, str(e.get("msprof_op_name") or "")
                )
                structural_health = diagnose_metrics(
                    m_steady,
                    workspace_bytes=c.get("workspace_bytes"),
                    l2_bytes=c.get("l2_bytes", DEFAULT_L2_BYTES),
                    bound=verdict.get("bound"),
                )
            elif explicit_msprof:
                require(
                    False,
                    f"explicit msprof CSV for {key} missing Task Duration(us) or Task Type column",
                )
        elif explicit_msprof:
            require(
                False,
                f"explicit msprof_csv/msprof_op_name for {key} requires a .csv profile file",
            )
        if structural_health is not None:
            verdict["structural_health"] = {
                "health_status": structural_health["health_status"],
                "has_pipe_metrics": structural_health["has_pipe_metrics"],
                "p0_symptoms": structural_health["p0_symptoms"],
                "p1_symptoms": structural_health["p1_symptoms"],
                "routed_pattern_cards": structural_health["routed_pattern_cards"],
            }
            if (
                mode == "torch"
                and verdict["min_efficiency"] < verdict["default_min_efficiency"]
                and structural_health["p0_symptoms"]
                and not str(c.get("p0_symptom_waiver") or "").strip()
            ):
                require(
                    False,
                    f"cannot pass lowered min_efficiency for {key} while unresolved P0 msprof "
                    f"symptoms remain: {structural_health['p0_symptoms']}",
                )
        results.append(
            dict(id=key, reference_us=float(a), migrated_us=float(b), **verdict)
        )

    # Deterministic vs non-deterministic mode-symmetry gate across matched performance pairs
    case_by_id = {c["id"]: c for c in plan["cases"]}
    res_by_id = {r["id"]: r for r in results}
    det_pairs = {}
    for key in ids:
        inp = case_by_id[key].get("inputs") or {}
        if isinstance(inp, dict) and isinstance(inp.get("deterministic"), bool):
            base_inp = {k: v for k, v in inp.items() if k != "deterministic"}
            sig = (
                case_by_id[key].get("seed"),
                json.dumps(base_inp, sort_keys=True, allow_nan=False, default=str),
            )
            det_pairs.setdefault(sig, {})[inp["deterministic"]] = key
    mode_symmetry = []
    det_limit = float(cfg.get("det_symmetry_max_ratio", 1.5))
    sym_ok = True
    for pair in det_pairs.values():
        if False in pair and True in pair:
            nd_id, d_id = pair[False], pair[True]
            nd_us = res_by_id[nd_id]["migrated_us"]
            d_us = res_by_id[d_id]["migrated_us"]
            ratio = round(d_us / nd_us, 3) if nd_us > 0 else 0.0
            waiver = str(
                cfg["cases"][d_id].get("det_asymmetry_reason")
                or cfg.get("det_asymmetry_reason")
                or ""
            ).strip()
            passed_pair = (ratio <= det_limit) or bool(waiver)
            if not passed_pair:
                sym_ok = False
            mode_symmetry.append(
                {
                    "nondet_case": nd_id,
                    "det_case": d_id,
                    "nondet_us": nd_us,
                    "det_us": d_us,
                    "det_to_nondet_ratio": ratio,
                    "max_ratio": det_limit,
                    "passed": passed_pair,
                    **({"det_asymmetry_reason": waiver} if waiver else {}),
                }
            )
    # Inspect optional perf_handoff.json & optimization_evidence for Stage-5 static-lint & closure enforcement
    handoff_data = None
    handoff_path = None
    if isinstance(cfg.get("perf_handoff"), dict):
        handoff_path = file_at(root, cfg["perf_handoff"])
    elif (root / "perf_handoff.json").is_file():
        handoff_path = root / "perf_handoff.json"
    if handoff_path is not None:
        handoff_data = read(handoff_path)
        require(
            isinstance(handoff_data, dict),
            f"invalid perf_handoff.json (expected JSON object): {handoff_path.name}",
        )

    unwaived_lint_high = 0
    unwaived_lint_rules = []
    if isinstance(handoff_data, dict) and isinstance(
        handoff_data.get("static_lint"), dict
    ):
        sl = handoff_data["static_lint"]
        unwaived_lint_high = int(sl.get("high", 0) or 0)
        unwaived_lint_rules = sorted(
            {
                str(f.get("rule"))
                for f in sl.get("findings", [])
                if isinstance(f, dict)
                and not f.get("waived")
                and f.get("severity") == "high"
            }
        )

    if mode == "torch" and unwaived_lint_high > 0:
        for r in results:
            if r["min_efficiency"] < r["default_min_efficiency"]:
                require(
                    False,
                    f"cannot pass lowered min_efficiency for {r['id']} while unwaived high static "
                    f"anti-patterns remain in perf_handoff.json: {unwaived_lint_rules or unwaived_lint_high}",
                )

    out_obj = dict(
        mode=mode,
        plan_sha256=plan_hash,
        package_sha256=package,
        cases=results,
        target="met" if (all(r["passed"] for r in results) and sym_ok) else "not-met",
    )
    if mode_symmetry:
        out_obj["mode_symmetry"] = mode_symmetry

    # Stage-5 optimization closure metadata (emitted when target is not-met or unresolved P0 symptoms exist)
    unresolved_p0 = sorted(
        {
            sym
            for r in results
            for sym in (r.get("structural_health") or {}).get("p0_symptoms", [])
        }
    )
    if mode == "torch" and (out_obj["target"] == "not-met" or unresolved_p0):
        opt_sources = []
        for key in ids:
            oe = cfg["cases"][key].get("optimization_evidence")
            if isinstance(oe, dict):
                try:
                    opt_sources.append(file_at(root, oe))
                except Exception:
                    pass
        for cand in (
            root / "optimization_evidence.json",
            root / "perf" / "optimization_evidence.json",
        ):
            if cand.is_file() and cand not in opt_sources:
                opt_sources.append(cand)

        subagent_done = False
        no_subagent_reason = ""
        opt_rounds = 0
        proposed_only_rounds = 0
        has_pivot = False
        pivot_waiver = ""
        for op_p in opt_sources:
            if op_p.suffix.lower() != ".json":
                continue
            try:
                od = read(op_p)
            except Exception:
                continue
            if not isinstance(od, dict):
                continue
            if od.get("read_only") is True or od.get("analysis_only") is True:
                rds_ro = od.get("rounds")
                if isinstance(rds_ro, list):
                    proposed_only_rounds = max(proposed_only_rounds, len(rds_ro))
                continue
            if (
                od.get("subagent_handoff_executed") is True
                or od.get("stage5_subagent_executed") is True
            ):
                subagent_done = True
            if str(od.get("no_subagent_reason") or "").strip():
                no_subagent_reason = str(od["no_subagent_reason"]).strip()
            if str(od.get("pivot_waiver_reason") or "").strip():
                pivot_waiver = str(od["pivot_waiver_reason"]).strip()
            rds = od.get("rounds")
            if isinstance(rds, list):
                exec_items = [item for item in rds if _is_executed_round(item)]
                opt_rounds = max(opt_rounds, len(exec_items))
                proposed_only_rounds = max(
                    proposed_only_rounds, len(rds) - len(exec_items)
                )
                if any(
                    str(item.get("tier", "")).lower()
                    in ("structural_pivot", "tier1_structural", "pivot")
                    for item in exec_items
                ):
                    has_pivot = True

        handoff_present = handoff_path is not None
        closed = handoff_present and (
            (subagent_done and opt_rounds >= 1)
            or (
                bool(no_subagent_reason)
                and opt_rounds >= 3
                and (has_pivot or bool(pivot_waiver))
            )
        )
        closure = {
            "status": "CLOSED" if closed else "OPEN_OPTIMIZATION_REQUIRED",
            "handoff_present": handoff_present,
            "subagent_handoff_executed": subagent_done,
            "optimization_rounds": opt_rounds,
            "proposed_only_rounds": proposed_only_rounds,
            "unresolved_p0_symptoms": unresolved_p0,
            "unwaived_static_lint_high": unwaived_lint_high,
        }
        if not closed:
            closure["action_required"] = (
                "DO NOT proceed to Stage 6 DELIVERY=INCOMPLETE yet: run prepare_perf_handoff.py to generate "
                "perf_handoff.json and invoke a CODE-EDITING foreground clean-context Stage-5 optimization subagent "
                "(run_in_background=false; read-only paper reviews with after_us=null do NOT close Stage 5) to modify "
                "kernel/host code on a git branch, rebuild, and measure >=1 real before_us/after_us round targeting "
                "unresolved P0 symptoms and high static lint findings "
                "(or document no_subagent_reason with >=3 measured "
                "structural rounds including a Tier-1 pivot), then rebuild and re-verify."
            )
        out_obj["stage5_closure"] = closure
    return out_obj


def floor_ledger_path(root, package):
    """Locate payload-keyed ledger blocking floor-lowering re-freezes on an unchanged package."""
    installed = read(root / "installed.json")
    identity = [installed.get("objects"), installed.get("libraries"), package]
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    parent = root.parent
    if parent.name in (".migration-build", ".migration-evidence"):
        base = parent / "perf-floor-ledger"
    elif (Path.cwd() / ".migration-build").is_dir():
        base = Path.cwd() / ".migration-build" / "perf-floor-ledger"
    else:
        return None
    return base / f"{key}.json"


def check_floors(root, package, output):
    """Block lowering min_efficiency on the exact same package after a not-met verdict."""
    if output.get("mode") != "torch":
        return
    ledger_file = floor_ledger_path(root, package)
    if ledger_file is None or not ledger_file.exists():
        return
    prev = read(ledger_file)
    prev_cases = prev.get("case_floors", {})
    prev_regime_mins = prev.get("regime_min_floors", prev.get("regime_floors", {}))
    prev_regime_maxs = prev.get("regime_max_floors", prev.get("regime_floors", {}))
    cur_regime_mins = {}
    cur_regime_maxs = {}
    for row in output.get("cases", []):
        cid = row["id"]
        regime = row["scale_regime"]
        cur_floor = Decimal(str(row["min_efficiency"]))
        if cid in prev_cases:
            require(
                cur_floor >= Decimal(str(prev_cases[cid])),
                f"cannot lower min_efficiency for {cid} on an unchanged package "
                "after not-met; optimize and rebuild first",
            )
        if regime not in cur_regime_mins or cur_floor < cur_regime_mins[regime]:
            cur_regime_mins[regime] = cur_floor
        if regime not in cur_regime_maxs or cur_floor > cur_regime_maxs[regime]:
            cur_regime_maxs[regime] = cur_floor
    for regime, prev_min in prev_regime_mins.items():
        if regime in cur_regime_mins:
            require(
                cur_regime_mins[regime] >= Decimal(str(prev_min)),
                f"cannot lower {regime} min_efficiency on an unchanged package "
                "after not-met; optimize and rebuild first",
            )
    for regime, prev_max in prev_regime_maxs.items():
        if regime in cur_regime_maxs:
            require(
                cur_regime_maxs[regime] >= Decimal(str(prev_max)),
                f"cannot lower {regime} min_efficiency on an unchanged package "
                "after not-met; optimize and rebuild first",
            )


def record_floors(root, package, output):
    """Persist not-met floors for an unchanged package after all checks complete."""
    if output.get("mode") != "torch" or output.get("target") != "not-met":
        return
    ledger_file = floor_ledger_path(root, package)
    if ledger_file is None:
        return
    prev = read(ledger_file) if ledger_file.exists() else {}
    case_floors = dict(prev.get("case_floors", {}))
    regime_min_floors = dict(
        prev.get("regime_min_floors", prev.get("regime_floors", {}))
    )
    regime_max_floors = dict(
        prev.get("regime_max_floors", prev.get("regime_floors", {}))
    )
    run_failed_by_regime = {}
    for row in output.get("cases", []):
        if not row.get("passed"):
            cid = row["id"]
            regime = row["scale_regime"]
            f_dec = Decimal(str(row["min_efficiency"]))
            if cid not in case_floors or f_dec > Decimal(str(case_floors[cid])):
                case_floors[cid] = str(f_dec)
            run_failed_by_regime.setdefault(regime, []).append(f_dec)
    for regime, flist in run_failed_by_regime.items():
        r_min = min(flist)
        r_max = max(flist)
        if regime not in regime_min_floors or r_min > Decimal(
            str(regime_min_floors[regime])
        ):
            regime_min_floors[regime] = str(r_min)
        if regime not in regime_max_floors or r_max > Decimal(
            str(regime_max_floors[regime])
        ):
            regime_max_floors[regime] = str(r_max)
    ledger_file.parent.mkdir(parents=True, exist_ok=True)
    ledger_file.write_text(
        json.dumps(
            {
                "package_sha256": package,
                "case_floors": case_floors,
                "regime_floors": regime_min_floors,
                "regime_min_floors": regime_min_floors,
                "regime_max_floors": regime_max_floors,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )


def check_and_record_floors(root, package, output):
    """Backward-compatible wrapper validating and recording package floor ledger."""
    check_floors(root, package, output)
    record_floors(root, package, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument(
        "--require-stage5-closure",
        action="store_true",
        help=(
            "Block (exit 2) Stage-6 delivery if target=not-met or P0 symptoms remain "
            "without closed Stage-5 handoff/optimization"
        ),
    )
    args = parser.parse_args()
    try:
        root = args.run.resolve(strict=True)
        from check_artifacts import digest
        from cycle import protect

        audit = protect(root)
        receipts = (read(p) for p in root.glob("perf-*.json"))
        frozen = digest(root / "measurements.json")
        require(
            any(
                r.get("accuracy") == audit
                and r.get("measurements_sha256") == frozen
                and r.get("package") == read(root / "installed.json")["package_sha256"]
                for r in receipts
            ),
            "missing guarded performance run",
        )
        plan = root / "plan.json"
        pkg = read(root / "installed.json")["package_sha256"]
        output = evaluate(
            root,
            read(plan),
            audit["plan_sha256"],
            pkg,
            read(root / "measurements.json"),
        )
        check_floors(root, pkg, output)
        if args.require_stage5_closure:
            closure = output.get("stage5_closure")
            if isinstance(closure, dict) and closure.get("status") != "CLOSED":
                require(
                    False,
                    "Stage-5 optimization loop is not closed before Stage-6 delivery: "
                    f"handoff_present={closure.get('handoff_present')}, "
                    f"subagent_handoff_executed={closure.get('subagent_handoff_executed')}, "
                    f"optimization_rounds={closure.get('optimization_rounds')}, "
                    f"unresolved_p0={closure.get('unresolved_p0_symptoms')}",
                )
        require(
            audit == protect(root) and digest(root / "measurements.json") == frozen,
            "evidence changed during review",
        )
        record_floors(root, pkg, output)
    except (
        OSError,
        KeyError,
        ValueError,
        TypeError,
        AttributeError,
        ArithmeticError,
        RuntimeError,
        csv.Error,
    ) as exc:
        output = dict(target="blocked", reason=str(exc))
    print(
        json.dumps(
            output,
            ensure_ascii=False,
            allow_nan=False,
            default=lambda v: float(v) if isinstance(v, Decimal) else str(v),
        )
    )
    return {"met": 0, "not-met": 1, "blocked": 2}[output["target"]]


if __name__ == "__main__":
    raise SystemExit(main())
