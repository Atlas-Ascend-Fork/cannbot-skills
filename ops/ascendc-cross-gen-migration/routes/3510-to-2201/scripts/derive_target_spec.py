#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Derive and unit-validate target_spec.json directly from CANN platform_config/<SoC>.ini.

Prevents unit-scale mistakes (e.g. GFLOP/s vs FLOP/s) before freezing a performance plan.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys

FLOP_RATE_BOUNDS = (1e12, 1e17)  # 1 TFLOP/s .. 100 PFLOP/s in FLOP/s
BW_RATE_BOUNDS = (1e10, 1e15)  # 10 GB/s .. 1 PB/s in B/s


def find_soc_ini(soc: str) -> Path:
    cann = os.environ.get("ASCEND_HOME_PATH") or os.environ.get("ASCEND_TOOLKIT_HOME")
    if not cann:
        raise ValueError(
            "ASCEND_HOME_PATH / ASCEND_TOOLKIT_HOME is not set; source <cann>/set_env.sh first"
        )
    base = Path(cann)
    for pattern in (
        f"*-linux/data/platform_config/{soc}.ini",
        f"**/platform_config/{soc}.ini",
    ):
        hits = sorted(base.glob(pattern))
        if hits:
            return hits[0]
    raise ValueError(f"cannot locate platform_config/{soc}.ini under ASCEND_HOME_PATH")


def parse_ini(path: Path) -> dict:
    kv = {}
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line or line.startswith(("#", ";", "[")) or "=" not in line:
            continue
        k, v = line.split("=", 1)
        kv[k.strip()] = v.strip()
    return kv


def derive_rates(soc: str, ini_path: Path | None = None) -> dict:
    path = ini_path or find_soc_ini(soc)
    kv = parse_ini(path)
    arch = int(kv.get("NpuArch", "0"))
    cube_cnt = int(kv.get("cube_core_cnt") or kv.get("ai_core_cnt") or 0)
    vec_cnt = int(kv.get("vector_core_cnt") or kv.get("ai_core_cnt") or 0)
    cube_freq_mhz = float(kv.get("cube_freq") or kv.get("aic_freq") or 0)
    m = int(kv.get("cube_m_size", "16"))
    n = int(kv.get("cube_n_size", "16"))
    k = int(kv.get("cube_k_size", "16"))
    if arch <= 0 or cube_cnt <= 0 or cube_freq_mhz <= 0:
        raise ValueError(
            f"incomplete hardware fields in {path.name}: arch={arch}, cube={cube_cnt}, freq={cube_freq_mhz}"
        )

    cube_fp16 = float(cube_cnt * (m * n * k * 2) * cube_freq_mhz * 1e6)
    rates = {
        "cube:fp16": cube_fp16,
        "cube:bf16": cube_fp16,
    }
    if vec_cnt > 0:
        vec_freq_mhz = float(kv.get("vec_freq") or kv.get("aiv_freq") or cube_freq_mhz)
        rates["vector:fp32"] = float(vec_cnt * 64 * 2 * vec_freq_mhz * 1e6)
        rates["vector:fp16"] = float(vec_cnt * 128 * 2 * vec_freq_mhz * 1e6)

    evidence_lines = [
        f"SoC: {soc}",
        f"NpuArch: {arch}",
        f"Config file: platform_config/{path.name} (sha256={hashlib.sha256(path.read_bytes()).hexdigest()})",
        f"cube_core_cnt={cube_cnt}, vector_core_cnt={vec_cnt}, cube_freq={cube_freq_mhz:g} MHz",
        (
            f"cube_fractal={m}x{n}x{k}, ub_size={kv.get('ub_size', 'unknown')} B, "
            f"l1_size={kv.get('l1_size', 'unknown')} B, l2_size={kv.get('l2_size', 'unknown')} B"
        ),
        (
            f"cube:fp16 = {cube_cnt} * ({m}*{n}*{k}*2) * {cube_freq_mhz:g}e6 = "
            f"{cube_fp16:.1f} FLOP/s ({cube_fp16 / 1e12:.3f} TFLOP/s)"
        ),
        f"cube:bf16 = {cube_fp16:.1f} FLOP/s ({cube_fp16 / 1e12:.3f} TFLOP/s)",
    ]
    if "vector:fp32" in rates:
        v32 = rates["vector:fp32"]
        v16 = rates["vector:fp16"]
        evidence_lines.append(
            f"vector:fp32 = {v32:.1f} FLOP/s ({v32 / 1e12:.3f} TFLOP/s)"
        )
        evidence_lines.append(
            f"vector:fp16 = {v16:.1f} FLOP/s ({v16 / 1e12:.3f} TFLOP/s)"
        )

    return {
        "arch": arch,
        "kind": "theoretical",
        "soc": soc,
        "scope": f"single {soc} device, {cube_cnt} Cube / {vec_cnt} Vector cores, theoretical dense peak (FLOP/s)",
        "source": f"CANN platform_config/{path.name} theoretical peak formula",
        "rates": rates,
        "evidence_text": "\n".join(evidence_lines) + "\n",
    }


def validate_spec_dict(spec: dict) -> list[str]:
    issues = []
    if spec.get("kind") != "theoretical":
        issues.append("kind must be 'theoretical'")
    rates = spec.get("rates")
    if not isinstance(rates, dict) or not rates:
        return ["missing or empty rates"]
    for key, val in rates.items():
        if not isinstance(val, (int, float)) or isinstance(val, bool) or val <= 0:
            issues.append(f"rate '{key}' must be a positive number, got {val!r}")
            continue
        prefix = key.partition(":")[0]
        if prefix in ("cube", "vector"):
            lo, hi = FLOP_RATE_BOUNDS
            if not (lo <= val <= hi):
                issues.append(
                    f"rate '{key}'={val:g} is outside expected FLOP/s range [{lo:g}, {hi:g}] "
                    f"(check TFLOP/s or GFLOP/s -> FLOP/s unit conversion)"
                )
        elif prefix in ("hbm", "l2"):
            lo, hi = BW_RATE_BOUNDS
            if not (lo <= val <= hi):
                issues.append(
                    f"rate '{key}'={val:g} is outside expected B/s range [{lo:g}, {hi:g}] "
                    f"(check GB/s or TB/s -> B/s unit conversion)"
                )
    return issues


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--soc", help="Concrete SoC name, e.g. Ascend910B3 (auto-detected if omitted)"
    )
    ap.add_argument("--ini", type=Path, help="Optional explicit path to <SoC>.ini")
    ap.add_argument(
        "--out-dir",
        type=Path,
        help="Write target_spec.json and target_spec_evidence.txt here",
    )
    ap.add_argument(
        "--hbm-gbps",
        type=float,
        help="Optional documented HBM bandwidth in GB/s (written as B/s)",
    )
    ap.add_argument(
        "--validate",
        type=Path,
        help="Validate an existing target_spec.json for unit sanity",
    )
    args = ap.parse_args()

    if args.validate:
        spec = json.loads(args.validate.read_text(encoding="utf-8"))
        issues = validate_spec_dict(spec)
        if issues:
            for msg in issues:
                print(f"INVALID: {msg}", file=sys.stderr)
            return 2
        print(
            f"OK: {args.validate} ({spec.get('soc')}, rates={list(spec.get('rates', {}).keys())})"
        )
        return 0

    soc = args.soc
    if not soc:
        import torch  # noqa: F401
        import torch_npu  # noqa: F401

        soc = torch.npu.get_device_name(torch.npu.current_device())
    if not re.fullmatch(r"Ascend[A-Za-z0-9_-]+", soc):
        raise ValueError(f"unexpected SoC name: {soc!r}")

    derived = derive_rates(soc, args.ini)
    if args.hbm_gbps is not None:
        if args.hbm_gbps <= 0:
            raise ValueError("--hbm-gbps must be positive")
        bw = float(args.hbm_gbps) * 1e9
        derived["rates"]["hbm:read"] = bw
        derived["rates"]["hbm:write"] = bw
        derived["evidence_text"] += (
            f"hbm:read/write = {args.hbm_gbps:g} GB/s = {bw:.1f} B/s "
            "(user-supplied from official datasheet)\n"
        )

    evidence_text = derived.pop("evidence_text")
    issues = validate_spec_dict(derived)
    if issues:
        raise ValueError("; ".join(issues))

    if args.out_dir:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        ev_file = args.out_dir / "target_spec_evidence.txt"
        ev_file.write_text(evidence_text, encoding="utf-8")
        ev_sha = hashlib.sha256(ev_file.read_bytes()).hexdigest()
        derived["evidence"] = {"file": ev_file.name, "sha256": ev_sha}
        spec_file = args.out_dir / "target_spec.json"
        spec_file.write_text(
            json.dumps(derived, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        print(f"wrote {spec_file} and {ev_file}")
    else:
        print(json.dumps(derived, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, OSError, KeyError) as exc:
        print(f"BLOCKED: {exc}", file=sys.stderr)
        raise SystemExit(2)
