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
# op_summary_to_unified.py
#
# 把 msprof `op_summary_*.csv` 转成 perf_diff_compare.py 可直接消费的统一格式：
#   {"schema_version":1,"source":"msprof-op_summary","cases":[
#       {"case","shape","dtype","asc_us","ref_us":null,"valid":true,
#        "spread_over_median","sample_count"}, ...]}
#
# 用于“源码工程无 model.py / *_perf_cases.jsonl”时的 aclnn 微基准 fallback：
# 基准只跑目标算子，`--op-type` 可按 OP Type 子串过滤（如 Sigmoid），避免混入其它 kernel。
#
# Usage:
#   python3 op_summary_to_unified.py --input <out_dir|file|csv> --output <unified.json> \
#       --label baseline [--op-type Sigmoid] [--op-name aclnnSigmoid]
# ----------------------------------------------------------------------------------------------------------

import argparse
import csv
import glob
import json
import re
import statistics
import sys
from pathlib import Path

DTYPE_MAP = {
    "FLOAT": "float32",
    "FLOAT32": "float32",
    "FLOAT16": "float16",
    "DT_BF16": "bfloat16",
    "BFLOAT16": "bfloat16",
    "DOUBLE": "float64",
    "FLOAT64": "float64",
    "INT8": "int8",
    "UINT8": "uint8",
    "BOOL": "bool",
    "INT16": "int16",
    "UINT16": "uint16",
    "INT32": "int32",
    "UINT32": "uint32",
    "INT64": "int64",
    "UINT64": "uint64",
}


def norm_dtype(s):
    s = (s or "").strip().strip('"')
    return DTYPE_MAP.get(s.upper(), s.lower() or "?")


def norm_shape(s):
    s = (s or "").strip().strip('"')
    return re.sub(r"\s+", "", s) or "?"


def iter_files(inputs):
    for raw in inputs:
        p = Path(raw)
        if p.is_dir():
            for f in sorted(p.rglob("op_summary*.csv")):
                yield f
        elif any(ch in raw for ch in "*?["):
            for f in sorted(glob.glob(raw, recursive=True)):
                yield Path(f)
        elif p.is_file():
            yield p
        else:
            raise SystemExit(f"[ERROR] 输入不存在: {raw}")


def pick_col(fieldnames, *cands):
    lower = {c.lower(): c for c in fieldnames}
    for cand in cands:
        if cand.lower() in lower:
            return lower[cand.lower()]
    for c in fieldnames:
        for cand in cands:
            if cand.lower() in c.lower():
                return c
    return None


def matches(val, pats):
    if not pats:
        return True
    v = val or ""
    return any(p.lower() in v.lower() for p in pats)


def main():
    ap = argparse.ArgumentParser(
        description="msprof op_summary -> unified cases[] JSON"
    )
    ap.add_argument(
        "--input",
        action="append",
        nargs="+",
        required=True,
        help="op_summary*.csv / 目录 / glob，可多次",
    )
    ap.add_argument("--output", required=True)
    ap.add_argument("--label", default="")
    ap.add_argument(
        "--op-type",
        action="append",
        default=[],
        help="OP Type 子串过滤（可多次）；缺省包含全部行",
    )
    ap.add_argument(
        "--op-name", action="append", default=[], help="Op Name 子串过滤（可多次）"
    )
    args = ap.parse_args()

    files = []
    for grp in args.input:
        files.extend(iter_files(grp))
    if not files:
        raise SystemExit("[ERROR] 没有匹配到 op_summary*.csv")

    agg = {}
    n_rows = 0
    n_used = 0
    for f in files:
        with open(f, newline="", encoding="utf-8-sig") as fh:
            reader = csv.DictReader(fh)
            if not reader.fieldnames:
                print(f"[WARN] {f} 无表头，跳过", file=sys.stderr)
                continue
            c_op = pick_col(reader.fieldnames, "OP Type", "Op Type")
            c_name = pick_col(reader.fieldnames, "Op Name")
            c_dur = pick_col(reader.fieldnames, "Task Duration(us)", "Task Duration")
            c_dt = pick_col(reader.fieldnames, "Input Data Types", "Input Data Type")
            c_shape = pick_col(reader.fieldnames, "Input Shapes")
            if not (c_dur and c_dt and c_shape):
                print(
                    f"[WARN] {f} 缺少 Task Duration/Input Data Types/Input Shapes，跳过",
                    file=sys.stderr,
                )
                continue
            for row in reader:
                n_rows += 1
                if not matches(row.get(c_op, ""), args.op_type):
                    continue
                if not matches(row.get(c_name, ""), args.op_name):
                    continue
                try:
                    dur = float(str(row[c_dur]).strip())
                except (TypeError, ValueError):
                    continue
                dt = norm_dtype(row.get(c_dt, ""))
                shp = norm_shape(row.get(c_shape, ""))
                agg.setdefault((dt, shp), []).append(dur)
                n_used += 1

    if not agg:
        raise SystemExit("[ERROR] 过滤后没有有效样本（检查 --op-type / --op-name）")

    cases = []
    for (dt, shp), vals in sorted(agg.items()):
        vals.sort()
        med = statistics.median(vals)
        # 用 IQR/中位数 作为稳健波动（min-max 易被首帧冷启动污染，单轮时会被误判不稳定）
        if med and len(vals) >= 4:
            q1, _, q3 = statistics.quantiles(vals, n=4, method="inclusive")
            spread = (q3 - q1) / med
        else:
            spread = (vals[-1] - vals[0]) / med if med else None
        cases.append(
            {
                "case": f"{dt}:{shp}",
                "shape": shp,
                "dtype": dt,
                "asc_us": round(med, 4),
                "ref_us": None,
                "valid": True,
                "spread_over_median": round(spread, 4) if spread is not None else None,
                "sample_count": len(vals),
            }
        )

    doc = {
        "schema_version": 1,
        "source": "msprof-op_summary",
        "label": args.label,
        "files": [str(f) for f in files],
        "cases": cases,
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[INFO] {out}: {len(cases)} cases, 使用 {n_used}/{n_rows} 行, {len(files)} 文件"
    )


if __name__ == "__main__":
    main()
