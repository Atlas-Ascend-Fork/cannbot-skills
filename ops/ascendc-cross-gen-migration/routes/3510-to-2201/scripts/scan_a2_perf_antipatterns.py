#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Static performance anti-pattern scanner for Ascend A2 (DAV_2201) arch22 kernels.

Catches structural performance killers early (at Stage 2 / Stage 5) before costly
full-package rebuild cycles:
  - A2-PERF-01 (high):   PipeBarrier<PIPE_M> or serialized MTE1->M->FIX inside a loop with Mmad
  - A2-PERF-02 (high):   High-level Matmul::IterateAll / End inside an inner loop
  - A2-PERF-03 (high):   Per-chunk SetAtomicAdd + Fixpipe to GM inside a loop
  - A2-PERF-04 (high):   Global SyncAll inside a loop body
  - A2-PERF-05 (medium): Level-2 ReduceSum/ReduceMax inside a loop body
  - A2-PERF-06 (medium): PipeBarrier<PIPE_V> inside a nested loop (depth >= 2)
  - A2-PERF-07 (medium): Hardcoded disabled optimization flag (e.g. enableOptimized* = 0)
  - A2-PERF-08 (high):   Illegal PipeBarrier<PIPE_S>() on DAV_2201 (non-waivable; triggers 0x10 illegal instruction)
  - A2-PERF-09 (high):   Per-row Nd2NzParams(nValue = 1) inside a loop (3.3x slower than direct DataCopyParams)
  - A2-PERF-10 (high):   Fixpipe writing directly to raw workspace without 512B base alignment (3.0x-5.4x stall cliff)
  - A2-PERF-11 (high):   REWRITE_A2_NATIVE arch22 kernel shelling legacy parent header (non-waivable)
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

SOURCE_SUFFIXES = {".h", ".hpp", ".c", ".cc", ".cpp", ".cxx", ".asc"}

RULE_META: dict[str, dict[str, str]] = {
    "A2-PERF-01": {
        "severity": "high",
        "title": "Serialized L0/Mmad pipeline inside loop (PipeBarrier<PIPE_M> or S=1 back-to-back wait)",
        "pattern_card": "references/patterns/cube_l0_serial_and_atomic.md",
        "probe": "references/probes/l0_serial_barrier_and_atomic_accum_probe.asc",
    },
    "A2-PERF-02": {
        "severity": "high",
        "title": "High-level Matmul::IterateAll()/End() called inside loop (per-tile scalar tax)",
        "pattern_card": "references/patterns/cube_l0_serial_and_atomic.md",
        "probe": "references/probes/matmul_hl_vs_lowlevel_probe.asc",
    },
    "A2-PERF-03": {
        "severity": "high",
        "title": "SetAtomicAdd + Fixpipe inside loop (evaluate on-chip L0C/UB accumulation before single writeback)",
        "pattern_card": "references/patterns/cube_l0_serial_and_atomic.md",
        "probe": "references/probes/l0_serial_barrier_and_atomic_accum_probe.asc",
    },
    "A2-PERF-04": {
        "severity": "high",
        "title": "Global SyncAll inside loop body (breaks multi-slot CV overlap / causes O(tasks*W) stall)",
        "pattern_card": "references/patterns/cv_multislot_pipeline.md",
        "probe": "references/probes/crosscore_counter_cost_probe.asc",
    },
    "A2-PERF-05": {
        "severity": "medium",
        "title": "Level-2 ReduceSum/ReduceMax inside loop (implicit V_S/S_V scalar sync tax)",
        "pattern_card": "references/patterns/aiv_scalar_and_reduction.md",
        "probe": "references/probes/level2_reduce_sync_probe.asc",
    },
    "A2-PERF-06": {
        "severity": "medium",
        "title": "PipeBarrier<PIPE_V> inside nested loop (evaluate hoisting across independent rows)",
        "pattern_card": "references/patterns/aiv_scalar_and_reduction.md",
        "probe": "references/probes/vec_sync_reduce_probe.asc",
    },
    "A2-PERF-07": {
        "severity": "medium",
        "title": "Hardcoded disabled optimization switch (e.g. enableOptimized* = 0 / false)",
        "pattern_card": "references/patterns/sparse_dma_and_l2_budget.md",
        "probe": "references/probes/l2_traversal_locality_probe.asc",
    },
    "A2-PERF-08": {
        "severity": "high",
        "title": "Illegal PipeBarrier<PIPE_S>() on DAV_2201 (raises 0x10 illegal instruction exception)",
        "pattern_card": "references/patterns/aiv_scalar_and_reduction.md",
        "probe": "references/probes/vec_sync_reduce_probe.asc",
    },
    "A2-PERF-09": {
        "severity": "high",
        "title": "Per-row Nd2NzParams(nValue=1) inside loop (use DataCopyParams{D/16,1,0,N-1} direct gather)",
        "pattern_card": "references/patterns/sparse_dma_and_l2_budget.md",
        "probe": "references/probes/sparse_l1_nz_direct_gather_probe.asc",
    },
    "A2-PERF-10": {
        "severity": "high",
        "title": "Fixpipe writing workspace without 512B base alignment (3.0x-5.4x Fixpipe stall cliff)",
        "pattern_card": "references/patterns/sparse_dma_and_l2_budget.md",
        "probe": "references/probes/fixpipe_512b_alignment_probe.asc",
    },
    "A2-PERF-11": {
        "severity": "high",
        "title": (
            "REWRITE_A2_NATIVE arch22 kernel wraps legacy parent header containing "
            "high-severity serial/atomic anti-patterns"
        ),
        "pattern_card": "references/patterns/architecture_keep_vs_rewrite.md",
        "probe": "references/probes/l0_serial_barrier_and_atomic_accum_probe.asc",
    },
}

SEVERITY_RANK = {"none": 99, "high": 2, "medium": 1}
NON_WAIVABLE_RULES = {"A2-PERF-08", "A2-PERF-11"}
REWRITE_PROBE_WAIVER_RULES = {
    "A2-PERF-01",
    "A2-PERF-02",
    "A2-PERF-03",
    "A2-PERF-04",
    "A2-PERF-09",
    "A2-PERF-10",
}
LEGACY_SERIAL_RULES = {"A2-PERF-01", "A2-PERF-02", "A2-PERF-03", "A2-PERF-04"}
WS_ALIGN512_RE = re.compile(
    r"(?:511\w*\s*\)\s*&\s*~|&\s*~\s*(?:static_cast<[^>]+>\s*\(\s*)?511"
    r"|AlignUp\w*\s*\([^)]*512|512[uU]?L*\s*\)\s*\*\s*512)"
)
PARENT_INCLUDE_RE = re.compile(r'^\s*#\s*include\s*"(\.\./[^"]+)"', re.MULTILINE)
LOCAL_INCLUDE_RE = re.compile(r'^\s*#\s*include\s*"([^"]+)"', re.MULTILINE)


def strip_comments_and_strings(text: str) -> str:
    """Replace C/C++ comments and string literals with spaces while preserving newlines."""
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        nxt = text[i + 1] if i + 1 < n else ""
        if ch == "/" and nxt == "/":
            out.append("  ")
            i += 2
            while i < n and text[i] != "\n":
                out.append(" ")
                i += 1
        elif ch == "/" and nxt == "*":
            out.append("  ")
            i += 2
            while i < n:
                if text[i] == "*" and i + 1 < n and text[i + 1] == "/":
                    out.append("  ")
                    i += 2
                    break
                out.append("\n" if text[i] == "\n" else " ")
                i += 1
        elif ch in ('"', "'"):
            if ch == "'":
                prev_ch = text[i - 1] if i > 0 else ""
                next_ch = text[i + 1] if i + 1 < n else ""
                prefix_start = i - 2
                is_u8_prefix = i >= 2 and text[prefix_start:i] == "u8"
                hex_digits = "0123456789abcdefABCDEF"
                if prev_ch in hex_digits and next_ch in hex_digits and not is_u8_prefix:
                    out.append(ch)
                    i += 1
                    continue
            quote = ch
            out.append(" ")
            i += 1
            while i < n:
                c = text[i]
                if c == "\\" and i + 1 < n:
                    out.append("\n" if text[i + 1] == "\n" else "  ")
                    i += 2
                    continue
                out.append("\n" if c == "\n" else " ")
                i += 1
                if c == quote:
                    break
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def find_loop_blocks(clean: str) -> list[dict[str, Any]]:
    """Locate brace-delimited for/while loop spans with nesting depth and line bounds."""
    line_starts = [0]
    for idx, ch in enumerate(clean):
        if ch == "\n":
            line_starts.append(idx + 1)

    def offset_to_line(pos: int) -> int:
        lo, hi = 0, len(line_starts) - 1
        while lo <= hi:
            mid = (lo + hi) // 2
            if line_starts[mid] <= pos:
                lo = mid + 1
            else:
                hi = mid - 1
        return hi + 1

    loops: list[dict[str, Any]] = []
    kw_re = re.compile(r"\b(?:for|while)\s*\(")
    n = len(clean)
    for m in kw_re.finditer(clean):
        # Walk balanced (...) of loop header
        p = m.end() - 1
        depth = 0
        while p < n:
            if clean[p] == "(":
                depth += 1
            elif clean[p] == ")":
                depth -= 1
                if depth == 0:
                    p += 1
                    break
            p += 1
        while p < n and clean[p].isspace():
            p += 1
        if p >= n or clean[p] != "{":
            continue
        body_start = p
        bdepth = 0
        while p < n:
            if clean[p] == "{":
                bdepth += 1
            elif clean[p] == "}":
                bdepth -= 1
                if bdepth == 0:
                    body_end = p + 1
                    loops.append(
                        {
                            "start": body_start,
                            "end": body_end,
                            "start_line": offset_to_line(m.start()),
                            "end_line": offset_to_line(body_end),
                            "body": clean[body_start:body_end],
                        }
                    )
                    break
            p += 1

    for lp in loops:
        lp["depth"] = sum(
            1
            for other in loops
            if other["start"] <= lp["start"] and other["end"] >= lp["end"]
        )
    return loops


def line_number_at(text: str, offset: int) -> int:
    return text.count("\n", 0, offset) + 1


def scan_file(
    path: Path, rel: str, *, assume_root_ws_align512: bool = False
) -> list[dict[str, Any]]:
    raw = path.read_text(encoding="utf-8", errors="ignore")
    clean = strip_comments_and_strings(raw)
    raw_lines = raw.splitlines()
    findings: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, int]] = set()

    def add(rule: str, line: int, detail: str) -> None:
        key = (rule, line)
        if key in seen_keys:
            return
        seen_keys.add(key)
        meta = RULE_META[rule]
        snippet = raw_lines[line - 1].strip() if 1 <= line <= len(raw_lines) else ""
        findings.append(
            {
                "rule": rule,
                "severity": meta["severity"],
                "file": rel,
                "line": line,
                "title": meta["title"],
                "detail": detail,
                "snippet": snippet[:160],
                "pattern_card": meta["pattern_card"],
                "probe": meta["probe"],
            }
        )

    loops = find_loop_blocks(clean)

    # Check helper functions outside loops too for serialized Mmad wrappers
    mmad_barrier_re = re.compile(
        r"(?:\bPipeBarrier\s*<\s*PIPE_M\s*>\s*\(|\b(?:PIPE_BARRIER|pipe_barrier)\s*\(\s*PIPE_M\s*\))"
    )
    mmad_call_re = re.compile(r"\bMmad\s*\(")
    serial_back_edge_re = re.compile(
        r"(?:"
        r"SetFlag\s*<\s*HardEvent::(M_MTE1|FIX_M)\s*>\s*\(([^)]+)\)\s*;\s*"
        r"WaitFlag\s*<\s*HardEvent::\1\s*>\s*\(\s*\2\s*\)\s*;"
        r"|"
        r"set_flag\s*\(\s*(PIPE_M\s*,\s*PIPE_MTE1|PIPE_FIX\s*,\s*PIPE_M)\s*,\s*([^)]+)\)\s*;\s*"
        r"wait_flag\s*\(\s*\3\s*,\s*\4\s*\)\s*;"
        r")"
    )
    serial_mte2_mte1_re = re.compile(
        r"(?:"
        r"SetFlag\s*<\s*HardEvent::MTE2_MTE1\s*>\s*\(([^)]+)\)\s*;\s*"
        r"WaitFlag\s*<\s*HardEvent::MTE2_MTE1\s*>\s*\(\s*\1\s*\)\s*;"
        r"|"
        r"set_flag\s*\(\s*PIPE_MTE2\s*,\s*PIPE_MTE1\s*,\s*([^)]+)\)\s*;\s*"
        r"wait_flag\s*\(\s*PIPE_MTE2\s*,\s*PIPE_MTE1\s*,\s*\2\s*\)\s*;"
        r")"
    )
    serial_m_fix_re = re.compile(
        r"(?:"
        r"SetFlag\s*<\s*HardEvent::M_FIX\s*>\s*\(([^)]+)\)\s*;\s*"
        r"WaitFlag\s*<\s*HardEvent::M_FIX\s*>\s*\(\s*\1\s*\)\s*;"
        r"|"
        r"set_flag\s*\(\s*PIPE_M\s*,\s*PIPE_FIX\s*,\s*([^)]+)\)\s*;\s*"
        r"wait_flag\s*\(\s*PIPE_M\s*,\s*PIPE_FIX\s*,\s*\2\s*\)\s*;"
        r")"
    )
    hl_matmul_re = re.compile(
        r"(?:\.|->)\s*(?:IterateAll|Iterate|End)\s*(?:<[^>]*>)?\s*\("
    )
    atomic_add_re = re.compile(r"\bSetAtomicAdd\s*<")
    fixpipe_re = re.compile(r"\bFixpipe\s*(?:<[^>]*>)?\s*\(")
    syncall_re = re.compile(r"\bSyncAll\s*(?:<[^>]*>)?\s*\(")
    level2_reduce_re = re.compile(r"(?:AscendC::)?\b(?:ReduceSum|ReduceMax)\s*<")
    pipe_v_barrier_re = re.compile(
        r"(?:\bPipeBarrier\s*<\s*PIPE_V\s*>\s*\(|\b(?:PIPE_BARRIER|pipe_barrier)\s*\(\s*PIPE_V\s*\))"
    )
    disabled_opt_re = re.compile(
        r"\b(enableOptimized\w*|useOptimized\w*|enableFast\w*)\s*=\s*(0[uU]?|false)\b"
    )
    pipe_s_barrier_re = re.compile(
        r"(?:\bPipeBarrier\s*<\s*PIPE_S\s*>\s*\(|\b(?:PIPE_BARRIER|pipe_barrier)\s*\(\s*PIPE_S\s*\))"
    )
    nd2nz_n1_re = re.compile(r"\.nValue\s*=\s*1[uU]?\b")
    nd2nz_type_re = re.compile(r"\bNd2NzParams\b")
    datacopy_re = re.compile(r"\bDataCopy\s*(?:<[^>]*>)?\s*\(")
    ws_align512_re = WS_ALIGN512_RE
    ws_ref_re = re.compile(r"\b(?:workspace|userWorkspace|GetUserWorkspace)\b")

    # A2-PERF-01: File-level serialized Mmad helper (including helper-wrapped PipeBarrier<PIPE_M>() in the same file)
    file_has_mmad = bool(mmad_call_re.search(clean))
    if file_has_mmad:
        for bm in mmad_barrier_re.finditer(clean):
            add(
                "A2-PERF-01",
                line_number_at(clean, bm.start()),
                "PipeBarrier<PIPE_M>() in Cube/Mmad file serializes Cube L0 pipeline (even when wrapped in a helper)",
            )

    for m1 in serial_back_edge_re.finditer(clean):
        window_start = max(0, m1.start() - 1200)
        window_end = min(len(clean), m1.end() + 800)
        if mmad_call_re.search(clean[window_start:window_end]):
            add(
                "A2-PERF-01",
                line_number_at(clean, m1.start()),
                "Back-to-back SetFlag+WaitFlag on backward reuse edge (M_MTE1/FIX_M) forces S=1 L0 serialization",
            )

    for mf in serial_mte2_mte1_re.finditer(clean):
        window_start = max(0, mf.start() - 800)
        window_end = min(len(clean), mf.end() + 1800)
        win = clean[window_start:window_end]
        if mmad_call_re.search(win):
            chain_note = (
                " (chained with immediate M_FIX wait)"
                if serial_m_fix_re.search(win)
                else ""
            )
            add(
                "A2-PERF-01",
                line_number_at(clean, mf.start()),
                "Back-to-back SetFlag+WaitFlag<MTE2_MTE1> near Mmad serializes L1->L0 Cube pipeline "
                f"with zero prefetch overlap{chain_note}",
            )

    # Loop-scoped checks (use innermost loop spans to avoid duplicate reports per nesting level)
    innermost_first = sorted(loops, key=lambda x: (x["end"] - x["start"]))
    for lp in innermost_first:
        body = lp["body"]
        base_off = lp["start"]

        # A2-PERF-02: High-level Matmul IterateAll/End in loop
        if re.search(r"(?:\.|->)\s*IterateAll\s*(?:<[^>]*>)?\s*\(", body) or (
            re.search(r"(?:\.|->)\s*SetSingleShape\s*\(", body)
            and hl_matmul_re.search(body)
        ):
            m = hl_matmul_re.search(body)
            if m:
                add(
                    "A2-PERF-02",
                    line_number_at(clean, base_off + m.start()),
                    "High-level Matmul IterateAll/End inside loop triggers high aic_scalar overhead",
                )

        # A2-PERF-03: SetAtomicAdd + Fixpipe inside loop
        am = atomic_add_re.search(body)
        if am and fixpipe_re.search(body):
            add(
                "A2-PERF-03",
                line_number_at(clean, base_off + am.start()),
                "SetAtomicAdd paired with Fixpipe inside loop; verify whether same-core chunks can accumulate in L0C",
            )

        # A2-PERF-04: SyncAll inside loop
        sm = syncall_re.search(body)
        if sm:
            add(
                "A2-PERF-04",
                line_number_at(clean, base_off + sm.start()),
                "SyncAll inside loop forces repeated cross-core barriers across iterations",
            )

        # A2-PERF-05: Level-2 ReduceSum/ReduceMax inside loop
        rm = level2_reduce_re.search(body)
        if rm:
            add(
                "A2-PERF-05",
                line_number_at(clean, base_off + rm.start()),
                "Level-2 ReduceSum/ReduceMax inside loop emits implicit V_S/S_V scalar sync per call",
            )

        # A2-PERF-06: PipeBarrier<PIPE_V> inside nested loop (depth >= 2)
        if lp["depth"] >= 2:
            pm = pipe_v_barrier_re.search(body)
            if pm:
                add(
                    "A2-PERF-06",
                    line_number_at(clean, base_off + pm.start()),
                    f"PipeBarrier<PIPE_V>() inside nested loop (depth={lp['depth']}); hoist if rows are independent",
                )

    # A2-PERF-07: Hardcoded disabled optimization flags
    for dm in disabled_opt_re.finditer(clean):
        add(
            "A2-PERF-07",
            line_number_at(clean, dm.start()),
            f"Hardcoded disabled optimization switch `{dm.group(1)} = {dm.group(2)}`",
        )

    # A2-PERF-08: Illegal PipeBarrier<PIPE_S>() on DAV_2201
    for ps in pipe_s_barrier_re.finditer(clean):
        add(
            "A2-PERF-08",
            line_number_at(clean, ps.start()),
            "PipeBarrier<PIPE_S>() is an illegal instruction (0x10) on DAV_2201; use S_V/V_S/S_MTE* events",
        )

    # A2-PERF-09: Per-row Nd2NzParams(nValue=1) inside loop
    if nd2nz_type_re.search(clean):
        for lp in innermost_first:
            body = lp["body"]
            if datacopy_re.search(body) and nd2nz_n1_re.search(body):
                m9 = nd2nz_n1_re.search(body)
                add(
                    "A2-PERF-09",
                    line_number_at(clean, lp["start"] + m9.start()),
                    "Per-row Nd2NzParams(nValue=1) inside loop; use direct DataCopyParams{D/16,1,0,N-1} (~3.3x faster)",
                )

    # A2-PERF-10: Fixpipe + workspace usage without 512B base alignment
    fm10 = fixpipe_re.search(clean)
    if (
        fm10
        and ws_ref_re.search(clean)
        and not assume_root_ws_align512
        and not ws_align512_re.search(clean)
    ):
        add(
            "A2-PERF-10",
            line_number_at(clean, fm10.start()),
            "Fixpipe used with workspace without 512B base alignment ((ws+511)&~511); "
            "GetUserWorkspace only guarantees 32B",
        )

    return findings


def scan_rewrite_legacy_includes(
    fpath: Path, rel: str, *, scan_root: Path
) -> list[dict[str, Any]]:
    """Detect arch22 files under REWRITE_A2_NATIVE shelling legacy parent headers with high serial/atomic rules."""
    parts_lower = [pt.lower() for pt in fpath.parts]
    if "arch22" not in parts_lower and scan_root.name.lower() != "arch22":
        return []
    raw = fpath.read_text(encoding="utf-8", errors="ignore")
    raw_lines = raw.splitlines()
    findings: list[dict[str, Any]] = []
    seen_lines: set[int] = set()
    for m in PARENT_INCLUDE_RE.finditer(raw):
        inc_rel = m.group(1)
        line_no = raw.count("\n", 0, m.start()) + 1
        if line_no in seen_lines:
            continue
        raw_line = (
            raw_lines[line_no - 1].lstrip() if 1 <= line_no <= len(raw_lines) else ""
        )
        if raw_line.startswith("//") or raw_line.startswith("/*"):
            continue
        inc_path = (fpath.parent / inc_rel).resolve()
        if not inc_path.is_file():
            continue
        inc_parts = [pt.lower() for pt in inc_path.parts]
        if "arch22" in inc_parts or "arch35" in inc_parts:
            continue
        # Multi-hop BFS (depth <= 4, max 32 files) across legacy headers included from parent
        to_check = [inc_path]
        visited = {inc_path}
        queue = [(inc_path, 0)]
        while queue and len(to_check) < 32:
            cur_p, depth = queue.pop(0)
            if depth >= 4:
                continue
            try:
                cur_raw = cur_p.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            for lm in LOCAL_INCLUDE_RE.finditer(cur_raw):
                cand = (cur_p.parent / lm.group(1)).resolve()
                if cand.is_file() and cand not in visited and len(to_check) < 32:
                    cparts = [pt.lower() for pt in cand.parts]
                    if "arch35" not in cparts and "arch22" not in cparts:
                        visited.add(cand)
                        to_check.append(cand)
                        queue.append((cand, depth + 1))
        bad_rules: set[str] = set()
        bad_files: list[str] = []
        for cp in to_check:
            sub_hits = []
            for h in scan_file(cp, cp.name):
                if h["rule"] in LEGACY_SERIAL_RULES:
                    sub_hits.append(h)
            if sub_hits:
                bad_rules.update(h["rule"] for h in sub_hits)
                bad_files.append(cp.name)
        if bad_rules:
            seen_lines.add(line_no)
            meta = RULE_META["A2-PERF-11"]
            findings.append(
                {
                    "rule": "A2-PERF-11",
                    "severity": meta["severity"],
                    "file": rel,
                    "line": line_no,
                    "title": meta["title"],
                    "detail": (
                        f"REWRITE_A2_NATIVE kernel includes legacy header `{inc_rel}` carrying unfixed "
                        f"{sorted(bad_rules)} in {bad_files[:3]}; implement an A2-native kernel "
                        "instead of wrapping legacy serial modules"
                    ),
                    "snippet": raw_lines[line_no - 1].strip()[:160]
                    if 1 <= line_no <= len(raw_lines)
                    else "",
                    "pattern_card": meta["pattern_card"],
                    "probe": meta["probe"],
                }
            )
    # Relocated-legacy-module check: moving/copying a legacy serial module into arch22/ (e.g. arch22/basic_modules/)
    # still violates REWRITE_A2_NATIVE if it retains full-chain Mmad serialization or matches legacy modules.
    arch22_idx = next((i for i, pt in enumerate(parts_lower) if pt == "arch22"), None)
    if arch22_idx is not None:
        sub_start = arch22_idx + 1
        sub_after_arch22 = parts_lower[sub_start:-1]
        in_legacy_subdir = any(
            d in {"basic_modules", "cube_modules", "legacy", "common_modules"}
            or d.startswith("basic_")
            for d in sub_after_arch22
        )
        parent_idx = len(parts_lower) - 1 - arch22_idx
        op_kernel_root = (
            fpath.parents[parent_idx] if parent_idx < len(fpath.parents) else None
        )
        sibling_match = False
        if op_kernel_root is not None and op_kernel_root.is_dir():
            arch35_dir = op_kernel_root / "arch35"
            if arch35_dir.is_dir():
                for cand in arch35_dir.rglob(fpath.name):
                    if cand.is_file():
                        sibling_match = True
                        break
        if in_legacy_subdir or sibling_match:
            self_serial = []
            for h in scan_file(fpath, rel):
                if h["rule"] in LEGACY_SERIAL_RULES:
                    self_serial.append(h)
            if self_serial:
                meta = RULE_META["A2-PERF-11"]
                first_hit = self_serial[0]
                findings.append(
                    {
                        "rule": "A2-PERF-11",
                        "severity": meta["severity"],
                        "file": rel,
                        "line": first_hit["line"],
                        "title": meta["title"],
                        "detail": (
                            f"REWRITE_A2_NATIVE arch22 file `{rel}` appears to be a relocated/copied legacy module "
                            f"carrying unfixed {sorted({h['rule'] for h in self_serial})}; "
                            "rewrite as an A2-native kernel "
                            "instead of moving legacy serial modules under arch22/"
                        ),
                        "snippet": first_hit["snippet"],
                        "pattern_card": meta["pattern_card"],
                        "probe": meta["probe"],
                    }
                )
    return findings


def load_waivers(path: Path | None) -> list[dict[str, str]]:
    if not path:
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict) and "waivers" in data:
        data = data["waivers"]
    if not isinstance(data, list):
        raise ValueError("waivers JSON must be a list or {'waivers': [...]}")
    out: list[dict[str, str]] = []
    for item in data:
        if (
            not isinstance(item, dict)
            or not item.get("rule")
            or not str(item.get("reason", "")).strip()
        ):
            raise ValueError("each waiver requires non-empty 'rule' and 'reason'")
        out.append(
            {
                "rule": str(item["rule"]),
                "file": str(item.get("file", "")),
                "reason": str(item["reason"]).strip(),
                "probe_evidence": str(item.get("probe_evidence", "")).strip(),
            }
        )
    return out


def match_waiver(
    finding: dict[str, Any],
    waivers: list[dict[str, str]],
    *,
    arch_strategy: str = "",
) -> dict[str, str] | None:
    if finding["rule"] in NON_WAIVABLE_RULES:
        return None
    for w in waivers:
        if w["rule"] != finding["rule"]:
            continue
        if (
            not w["file"]
            or finding["file"].endswith(w["file"])
            or w["file"] in finding["file"]
        ):
            if (
                arch_strategy == "REWRITE_A2_NATIVE"
                and finding["rule"] in REWRITE_PROBE_WAIVER_RULES
                and not w.get("probe_evidence")
            ):
                continue
            return w
    return None


def scan_directory(
    root: Path,
    *,
    exclude: str = "",
    waivers: list[dict[str, str]] | None = None,
    arch_strategy: str = "",
) -> tuple[list[str], list[dict[str, Any]]]:
    root = root.resolve()
    excl = re.compile(exclude) if exclude else None
    wlist = waivers or []
    if root.is_file():
        files = [root]
        base = root.parent
    else:
        files = sorted(
            p
            for p in root.rglob("*")
            if p.is_file() and p.suffix.lower() in SOURCE_SUFFIXES
        )
        base = root

    active: list[tuple[Path, str]] = []
    for fpath in files:
        rel = fpath.relative_to(base).as_posix()
        if excl and excl.search(rel):
            continue
        active.append((fpath, rel))

    # Multi-file A2-PERF-10 check: if entry .cpp in the scanned root aligns workspace to 512B,
    # do not false-positive on sibling headers receiving the aligned pointer.
    root_has_ws_align512 = False
    if len(active) > 1:
        for fpath, _ in active:
            clean = strip_comments_and_strings(
                fpath.read_text(encoding="utf-8", errors="ignore")
            )
            if WS_ALIGN512_RE.search(clean) and re.search(
                r"\b(?:workspace|userWorkspace|GetUserWorkspace)\b", clean
            ):
                root_has_ws_align512 = True
                break

    all_findings: list[dict[str, Any]] = []
    target_files: list[str] = []
    for fpath, rel in active:
        target_files.append(rel)
        items = scan_file(fpath, rel, assume_root_ws_align512=root_has_ws_align512)
        if arch_strategy == "REWRITE_A2_NATIVE":
            items.extend(scan_rewrite_legacy_includes(fpath, rel, scan_root=root))
        for item in items:
            w = match_waiver(item, wlist, arch_strategy=arch_strategy)
            if w:
                item["waived"] = True
                item["waiver_reason"] = w["reason"]
                if w.get("probe_evidence"):
                    item["waiver_probe_evidence"] = w["probe_evidence"]
            else:
                item["waived"] = False
            all_findings.append(item)
    return target_files, all_findings


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# A2 Performance Anti-Pattern Static Scan",
        "",
        f"- Root: `{report['root']}`",
        f"- Files scanned: `{report['files_scanned']}`",
        f"- Unwaived findings: `high={report['counts']['high']}`, `medium={report['counts']['medium']}`",
        f"- Waived findings: `{report['counts']['waived']}`",
        f"- Status: `{report['status']}`",
        "",
    ]
    if report["findings"]:
        lines.append("| Rule | Severity | File:Line | Detail | Pattern Card |")
        lines.append("|---|---|---|---|---|")
        for f in report["findings"]:
            tag = f"{f['severity']} (waived)" if f.get("waived") else f["severity"]
            lines.append(
                f"| `{f['rule']}` | {tag} | `{f['file']}:{f['line']}` | {f['detail']} | `{f['pattern_card']}` |"
            )
    else:
        lines.append("No A2 performance anti-patterns detected.")
    if report["routed_pattern_cards"]:
        lines.extend(["", "## Routed Pattern Cards"])
        for c in report["routed_pattern_cards"]:
            lines.append(f"- `{c}`")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Static performance anti-pattern linter for A2 (DAV_2201) kernels."
    )
    ap.add_argument(
        "--root",
        required=True,
        help="File or directory to scan (e.g. op_kernel/arch22 or op root)",
    )
    ap.add_argument(
        "--exclude",
        default="",
        help="Optional regex of relative paths to exclude (e.g. '(^|/)arch35/')",
    )
    ap.add_argument(
        "--waivers", default="", help="Optional JSON file of signed waivers"
    )
    ap.add_argument(
        "--arch-strategy",
        choices=("", "REWRITE_A2_NATIVE", "ADAPT_IN_PLACE"),
        default="",
        help=(
            "Optional GATE-1 ARCH_STRATEGY; REWRITE_A2_NATIVE enforces "
            "A2-PERF-11 anti-shelling and probe_evidence waivers"
        ),
    )
    ap.add_argument(
        "--fail-on",
        choices=("none", "high", "medium"),
        default="none",
        help="Return exit code 1 if unwaived findings at or above severity exist",
    )
    ap.add_argument("--format", choices=("json", "md", "both"), default="json")
    ap.add_argument(
        "--out",
        default="",
        help="Optional output path prefix (without extension for 'both')",
    )
    args = ap.parse_args(argv)

    root = Path(args.root).resolve()
    if not root.exists():
        print(f"error: root not found: {root}", file=sys.stderr)
        return 2

    waivers = load_waivers(Path(args.waivers)) if args.waivers else []
    target_files, all_findings = scan_directory(
        root, exclude=args.exclude, waivers=waivers, arch_strategy=args.arch_strategy
    )
    scanned = len(target_files)

    unwaived_high = 0
    unwaived_med = 0
    for x in all_findings:
        if not x["waived"] and x["severity"] == "high":
            unwaived_high += 1
        elif not x["waived"] and x["severity"] == "medium":
            unwaived_med += 1
    waived_cnt = sum(1 for x in all_findings if x["waived"])

    fail_rank = SEVERITY_RANK[args.fail_on]
    failed = any(
        not x["waived"] and SEVERITY_RANK[x["severity"]] >= fail_rank
        for x in all_findings
    )

    routed_cards = sorted({x["pattern_card"] for x in all_findings if not x["waived"]})
    routed_probes = sorted({x["probe"] for x in all_findings if not x["waived"]})

    report = {
        "root": str(root),
        "arch_strategy": args.arch_strategy or None,
        "files_scanned": scanned,
        "status": "FAIL" if failed else "PASS",
        "counts": {"high": unwaived_high, "medium": unwaived_med, "waived": waived_cnt},
        "routed_pattern_cards": routed_cards,
        "routed_probes": routed_probes,
        "findings": all_findings,
    }

    json_text = json.dumps(report, ensure_ascii=False, indent=2)
    md_text = render_markdown(report)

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

    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
