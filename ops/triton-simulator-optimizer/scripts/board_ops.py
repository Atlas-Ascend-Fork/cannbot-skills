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
"""C0-C2：分析对象、上板数据、芯片规格与 IR 重放。"""

import argparse
import csv
import glob
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

# ===== select_analysis_target =====
"""Step 0 分析对象确定：kernel 占比排序 + 降级选择 + kernel_verdicts 消费。

输入：parse_board.py --json 的上板结果（同一 case 采集的全部 kernel）。
规则（triton-simulator-optimizer Step 0 固化）：
  1. 只分析一个 kernel、一个 case；
  2. 按 task_duration_us 占比降序取 top-1；
  3. 若 top-1 在 kernel_verdicts.json 登记为 exhausted（既往轮次已判定无可优化
     空间），顺延至下一排名，依次类推；
  4. 选择依据（排序 + 占比 + 降级原因）全量落盘 analysis_target.json，主报告
     「分析对象与选择依据」一节只能引用本产物，禁止手工转录数字。

kernel_verdicts.json 格式（agent 在每轮报告结论后更新，本脚本只读）：
  {"<kernel>": {"status": "exhausted|optimizable|pending",
                "evidence": "...", "round": "opt_iter_N", "code_md5": "..."}}

用法：
  python3 select_analysis_target.py --board-json <parse_board.json> \
      --case <case标识> [--verdicts kernel_verdicts.json] [--out analysis_target.json] \
      [--code-md5 <当前代码10位前缀或完整MD5> | --code-file <当前代码文件>]

退出码：0=选定；2=输入缺失 / 无有效 kernel / 全部 exhausted。
仅依赖 Python 标准库。
"""


def load_json(path, what):
    if not path or not os.path.isfile(path):
        sys.exit(f"[select_analysis_target] 缺少{what}: {path}")
    try:
        with open(path) as f:
            return json.load(f)
    except Exception as e:
        sys.exit(f"[select_analysis_target] {what} 解析失败: {e}")


def _normalize_code_md5(value):
    """接受现有 10 位前缀及完整 MD5；拒绝把任意字符串当作代码指纹。"""
    if not isinstance(value, str):
        raise ValueError("代码 MD5 必须是字符串")
    normalized = value.lower()
    if len(normalized) not in (10, 32) or not re.fullmatch(r"[0-9a-f]+", normalized):
        raise ValueError("代码 MD5 必须是 10 位前缀或 32 位完整十六进制值")
    return normalized


def _same_code_md5(recorded, current):
    return (
        current.startswith(recorded)
        if len(recorded) <= len(current)
        else recorded.startswith(current)
    )


def select_analysis_target_main():
    ap = argparse.ArgumentParser(
        description="Step 0 分析对象确定（kernel 排序 + 降级）"
    )
    ap.add_argument("--board-json", required=True, help="parse_board.py --json 产物")
    ap.add_argument("--case", required=True, help="case 标识（选择依据登记用）")
    ap.add_argument(
        "--verdicts",
        default=None,
        help="kernel_verdicts.json（exhausted 仅对同代码指纹生效）",
    )
    ap.add_argument("--out", default=None, help="analysis_target.json 输出路径")
    fingerprint = ap.add_mutually_exclusive_group()
    fingerprint.add_argument(
        "--code-md5", help="当前代码 MD5 的 10 位前缀或 32 位完整值"
    )
    fingerprint.add_argument(
        "--code-file", help="当前代码文件；在本地计算 MD5，避免手抄"
    )
    a = ap.parse_args()
    current_md5 = None
    if a.code_md5:
        try:
            current_md5 = _normalize_code_md5(a.code_md5)
        except ValueError as e:
            ap.error(f"--code-md5 无效: {e}")
    elif a.code_file:
        if not os.path.isfile(a.code_file):
            ap.error(f"--code-file 不是可读文件: {a.code_file}")
        try:
            with open(a.code_file, "rb") as f:
                current_md5 = hashlib.md5(f.read(), usedforsecurity=False).hexdigest()
        except OSError as e:
            ap.error(f"--code-file 读取失败: {e}")

    board = load_json(a.board_json, "board JSON")
    kernels = board.get("kernels") or []
    total = board.get("total_us") or 0
    if not kernels:
        sys.exit("[select_analysis_target] board JSON 无 kernels")

    verdicts = load_json(a.verdicts, "verdicts JSON") if a.verdicts else {}
    if not isinstance(verdicts, dict):
        sys.exit("[select_analysis_target] verdicts JSON 顶层必须是对象")

    ranking = []
    for k in kernels:
        name = k.get("op_name")
        dur = k.get("task_duration_us")
        valid = bool(k.get("valid", True))
        share = (dur / total * 100) if (dur and total) else None
        ranking.append(
            {
                "kernel": name,
                "dur_us": dur,
                "share_pct": share,
                "valid": valid,
                "validity_ratio": k.get("validity_ratio"),
            }
        )
    ranking.sort(key=lambda r: -(r["dur_us"] or 0))

    selected, skips, exhausted_ignored = None, [], []
    for r in ranking:
        if not r["valid"] or not r["dur_us"]:
            skips.append(
                {
                    "kernel": r["kernel"],
                    "reason": "invalid或无时长",
                    "validity_ratio": r["validity_ratio"],
                }
            )
            continue
        v = verdicts.get(r["kernel"])
        if not isinstance(v, dict):
            v = None
        if v and v.get("status") == "exhausted":
            recorded_md5 = None
            try:
                recorded_md5 = _normalize_code_md5(v.get("code_md5"))
            except ValueError:
                pass
            ignore_reason = None
            if current_md5 is None:
                ignore_reason = "未提供当前代码指纹，旧 exhausted 不生效且不顺延"
            elif recorded_md5 is None:
                ignore_reason = "exhausted 缺有效 code_md5，无法证明与当前代码相同"
            elif not _same_code_md5(recorded_md5, current_md5):
                ignore_reason = "code_md5 与当前代码不一致，旧 exhausted 不生效且不顺延"
            if ignore_reason:
                exhausted_ignored.append(
                    {
                        "kernel": r["kernel"],
                        "reason": ignore_reason,
                        "recorded_code_md5": v.get("code_md5"),
                        "current_code_md5": current_md5,
                    }
                )
            else:
                skips.append(
                    {
                        "kernel": r["kernel"],
                        "reason": "verdicts 登记 exhausted（同当前 code_md5）",
                        "evidence": v.get("evidence", ""),
                        "round": v.get("round", ""),
                        "code_md5": recorded_md5,
                    }
                )
                continue
        selected = r
        break

    out = {
        "case": a.case,
        "board_json": os.path.abspath(a.board_json),
        "total_us": total,
        "ranking": ranking,
        "skipped": skips,
        "exhausted_ignored": exhausted_ignored,
        "current_code_md5": current_md5,
        "current_code_file": os.path.abspath(a.code_file) if a.code_file else None,
        "verdicts_file": os.path.abspath(a.verdicts) if a.verdicts else None,
    }
    if not selected:
        out["kernel"] = None
        out["note"] = "无可用 kernel（全部 invalid 或 exhausted）"
        rc = 2
    else:
        out["kernel"] = selected["kernel"]
        out["dur_us"] = selected["dur_us"]
        out["share_pct"] = selected["share_pct"]
        out["note"] = (
            "top-1" if not skips else f"降级选择：{len(skips)} 个更高排名 kernel 被跳过"
        )
        if exhausted_ignored:
            out["note"] += (
                f"；{len(exhausted_ignored)} 个旧 exhausted 因指纹不足或不一致未用于顺延"
            )
        rc = 0

    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=1)
        print(f"[json] {a.out}")
    print(
        f"[select_analysis_target] case={a.case} kernel={out['kernel']} "
        f"share={out.get('share_pct')} total_us={total} skips={len(skips)}"
    )
    sys.exit(rc)


# ===== parse_board =====
"""Parse msprof `op` (board mode) output for a multi-kernel Triton operator.

Layout (CANN 9.1.0, Ascend910):
    <out>/OPPROF_<ts>_<id>/<KERNEL_NAME>/0/<Metric>_<ts>.csv

Per kernel: Task Duration(us), Block Dim, per-core-type pipe ratios
(mean/max/min over active cores), resource-conflict ratios, L2 hit rate.
含有效性闸：mean(aic_time)/TaskDuration 或 mean(aiv_time)/TaskDuration > 1.1 → 标记 invalid。

usage: parse_board.py <board_dir> [--json out.json] [--quiet]
"""

PIPE_CUBE = [
    "aic_cube_ratio",
    "aic_mte1_ratio",
    "aic_mte2_ratio",
    "aic_mte3_ratio",
    "aic_fixpipe_ratio",
    "aic_scalar_ratio",
]
PIPE_VEC = ["aiv_vec_ratio", "aiv_mte2_ratio", "aiv_mte3_ratio", "aiv_scalar_ratio"]
TIME_COLS = [
    "aic_time(us)",
    "aic_scalar_single_time(us)",
    "aic_scalar_dual_time(us)",
    "aic_scalar_wait_time(us)",
    "aiv_time(us)",
    "aiv_mte2_active_bw(GB/s)",
    "aiv_mte3_active_bw(GB/s)",
]
# 冲突列：910B(A3) 为 total/bankgroup/bank/resc/mte；A5 改为 stu/ldu/sfu
# （metric_csv_header.h resourceConflictForA5_ 无 total 列）——两侧列名取并集，
# 实测文件只存在其中一组，缺失列自然落 None
CFLT = [
    "aiv_vec_total_cflt_ratio",
    "aiv_vec_bankgroup_cflt_ratio",
    "aiv_vec_bank_cflt_ratio",
    "aiv_vec_resc_cflt_ratio",
    "aiv_vec_mte_cflt_ratio",
    "aiv_vec_stu_cflt_ratio",
    "aiv_vec_ldu_cflt_ratio",
    "aiv_vec_sfu_cflt_ratio",
]
# L2 命中列：910B 为 total_hit_rate；A5 无 total 列，只有 read/write_hit_rate
# （metric_csv_header.h l2CacheForA5_）——同样取并集
L2 = [
    "aic_total_hit_rate(%)",
    "aiv_total_hit_rate(%)",
    "aic_read_hit_rate(%)",
    "aic_write_hit_rate(%)",
    "aiv_read_hit_rate(%)",
    "aiv_write_hit_rate(%)",
]


def _num(v):
    try:
        f = float(v)
        return f if f == f else None
    except (TypeError, ValueError):
        return None


def read_csv(path):
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        lines = [ln.rstrip("\n") for ln in fh if ln.strip()]
    if not lines:
        return [], []
    hdr = [h.strip() for h in lines[0].split(",")]
    rows = []
    for ln in lines[1:]:
        cells = ln.split(",")
        rows.append(
            {hdr[i]: cells[i].strip() for i in range(min(len(hdr), len(cells)))}
        )
    return hdr, rows


def stat(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return {"mean": None, "max": None, "min": None}
    return {"mean": sum(vals) / len(vals), "max": max(vals), "min": min(vals)}


def _metric(kdir, name):
    """CANN 9.1.0: <Metric>_<ts>.csv；CANN 9.0.0 扁平布局: <Metric>.csv"""
    hits = glob.glob(os.path.join(kdir, f"{name}_*.csv"))
    return (
        hits[0] if hits else (glob.glob(os.path.join(kdir, f"{name}.csv")) or [None])[0]
    )


def parse_kernel(kdir):
    """解析单个 kernel 目录 -> row dict；无数据返回 None。

    kdir 兼容两种形态：9.1.0 的 OPPROF_*/<kernel>/0/ 与 9.0.0 的扁平 OPPROF_*/
    （后者 kernel 名取自 OpBasicInfo.csv 的 Op Name 列）。
    """
    rec = {"dir": kdir, "op_name": os.path.basename(os.path.dirname(kdir))}
    # OpBasicInfo
    ob = _metric(kdir, "OpBasicInfo")
    if not ob:
        return None
    _, rows = read_csv(ob)
    if not rows:
        return None
    r0 = rows[0]
    rec["op_name"] = r0.get("Op Name") or rec["op_name"]
    rec["op_type"] = r0.get("Op Type", "")
    rec["task_duration_us"] = _num(r0.get("Task Duration(us)"))
    rec["block_dim"] = r0.get("Block Dim", "NA")
    rec["mix_block_dim"] = r0.get("Mix Block Dim", "NA")
    # OpBasicInfo 的频率列是数值 MHz；Rated Freq 缺失必须保留为 None，不能当成已排除降频。
    rec["freq"] = _num(r0.get("Current Freq"))
    rec["rated_freq"] = _num(r0.get("Rated Freq"))
    if rec["task_duration_us"] is None or rec["task_duration_us"] <= 0:
        return None
    # PipeUtilization
    pu = _metric(kdir, "PipeUtilization")
    cube_rows, vec_rows = [], []
    if pu:
        _, rows = read_csv(pu)
        for r in rows:
            sub = r.get("sub_block_id", "")
            if sub.startswith("cube"):
                cube_rows.append(r)
            elif sub.startswith("vector"):
                vec_rows.append(r)
    rec["n_cube_cores"] = len(cube_rows)
    rec["n_vec_cores"] = len(vec_rows)
    # 逐核时间数组（msopprof occupancy.cpp z-score+sigmoid 核间离群判定的输入，
    # board_side_issues.py 消费）：core 名取 block_id/sub_block_id 原始值

    def _core_key(r):
        return f"{r.get('block_id', '?')}.{r.get('sub_block_id', '?')}"

    rec["cube_core_time_us"] = [
        {"core": _core_key(r), "time_us": _num(r.get("aic_time(us)"))}
        for r in cube_rows
        if _num(r.get("aic_time(us)")) is not None
    ]
    rec["vec_core_time_us"] = [
        {"core": _core_key(r), "time_us": _num(r.get("aiv_time(us)"))}
        for r in vec_rows
        if _num(r.get("aiv_time(us)")) is not None
    ]
    # 活跃核判定：time>0 或任一 pipe ratio 非 NA（个别采集 time 记 0 但 ratio 有效，如 vector 型 gate）

    def _active(rows, cols):
        out = []
        for r in rows:
            if (_num(r.get("aic_time(us)")) or 0) > 0 or (
                _num(r.get("aiv_time(us)")) or 0
            ) > 0:
                out.append(r)
                continue
            if any(_num(r.get(c)) is not None for c in cols):
                out.append(r)
        return out

    cube_act = _active(cube_rows, PIPE_CUBE)
    vec_act = _active(vec_rows, PIPE_VEC)
    rec["n_cube_active"] = len(cube_act)
    rec["n_vec_active"] = len(vec_act)

    def agg(rows, cols, side):
        out = {}
        for c in cols:
            out[c] = stat([_num(r.get(c)) for r in rows])
        return out

    rec["cube"] = agg(
        cube_act, PIPE_CUBE + [c for c in TIME_COLS if c.startswith("aic")], "cube"
    )
    rec["vec"] = agg(
        vec_act, PIPE_VEC + [c for c in TIME_COLS if c.startswith("aiv")], "vec"
    )
    rec["cube_time_us"] = {
        "mean": rec["cube"]["aic_time(us)"]["mean"],
        "max": rec["cube"]["aic_time(us)"]["max"],
    }
    rec["vec_time_us"] = {
        "mean": rec["vec"]["aiv_time(us)"]["mean"],
        "max": rec["vec"]["aiv_time(us)"]["max"],
    }
    # 核间不均衡（活跃核 time min->max）
    rec["cube_spread_us"] = {
        "min": rec["cube"]["aic_time(us)"]["min"],
        "max": rec["cube"]["aic_time(us)"]["max"],
    }
    # ResourceConflictRatio
    rc = _metric(kdir, "ResourceConflictRatio")
    cflt = {}
    if rc:
        _, rows = read_csv(rc)
        for c in CFLT:
            vals = [_num(r.get(c)) for r in rows]
            vals = [v for v in vals if v is not None]
            cflt[c] = max(vals) if vals else None
    rec["conflict_max"] = cflt
    # L2Cache
    l2f = _metric(kdir, "L2Cache")
    l2 = {}
    rec["l2_core_hit_rate"] = {"C": [], "V": []}
    if l2f:
        _, rows = read_csv(l2f)
        for c in L2:
            side_rows = [
                r
                for r in rows
                if (r.get("sub_block_id", "").startswith("cube")) == c.startswith("aic")
            ]
            l2[c] = {
                "mean": stat([_num(r.get(c)) for r in side_rows])["mean"],
                "min": stat([_num(r.get(c)) for r in side_rows])["min"],
            }
        # 逐核命中率数组（occupancy z-score 输入；total 列缺失时退 read/write 均值
        # 并标注口径——A5 无 total 列）
        for side, is_cube in (("C", True), ("V", False)):
            side_rows = [
                r
                for r in rows
                if r.get("sub_block_id", "").startswith("cube") == is_cube
            ]
            pfx = "aic" if is_cube else "aiv"
            for r in side_rows:
                v = _num(r.get(f"{pfx}_total_hit_rate(%)"))
                src = "total"
                if v is None:
                    rv = [_num(r.get(f"{pfx}_{k}_hit_rate(%)")) for k in ("read", "write")]  # fmt: skip
                    rv = [x for x in rv if x is not None]
                    if rv:
                        v, src = sum(rv) / len(rv), "read/write均值(非total口径)"
                if v is not None:
                    rec["l2_core_hit_rate"][side].append(
                        {"core": _core_key(r), "hit_rate": v, "src": src}
                    )
    rec["l2_hit"] = l2
    # 有效性闸
    dur = rec["task_duration_us"]
    checks = []
    for t in (rec["cube_time_us"]["mean"], rec["vec_time_us"]["mean"]):
        if t:
            checks.append(t / dur)
    rec["validity_ratio"] = max(checks) if checks else None
    rec["valid"] = rec["validity_ratio"] is not None and rec["validity_ratio"] <= 1.1
    return rec


def parse_board_main():
    ap = argparse.ArgumentParser()
    ap.add_argument("board_dir")
    ap.add_argument("--json", default=None)
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()
    kddirs = sorted(glob.glob(os.path.join(args.board_dir, "OPPROF_*", "*", "0")))
    if not kddirs:  # CANN 9.0.0 扁平布局：每个 OPPROF_* 目录即一次 op 采集
        kddirs = sorted(glob.glob(os.path.join(args.board_dir, "OPPROF_*")))
    kernels = []
    for kd in kddirs:
        try:
            rec = parse_kernel(kd)
        except Exception as e:
            print(f"[warn] parse fail {kd}: {e}", file=sys.stderr)
            rec = None
        if rec is None:
            kernels.append(
                {
                    "dir": kd,
                    "op_name": os.path.basename(kd.rstrip("/")),
                    "task_duration_us": None,
                    "valid": False,
                }
            )
        else:
            kernels.append(rec)
    total = sum(k["task_duration_us"] for k in kernels if k.get("task_duration_us"))
    out = {"board_dir": args.board_dir, "total_us": total, "kernels": kernels}
    if args.json:
        with open(args.json, "w") as f:
            json.dump(out, f, indent=1)
        if not args.quiet:
            print(f"[json] {args.json}")
    if not args.quiet:
        for k in kernels:
            dur = k.get("task_duration_us")
            v = (
                ""
                if k.get("valid", True)
                else "  ✗INVALID(x%.1f)" % (k.get("validity_ratio") or 0)
            )
            print(f"  {k['op_name']:40s} {dur if dur else float('nan'):10.1f} us{v}")
        print(f"  {'TOTAL':40s} {total:10.1f} us")


# ===== board_roofline =====
"""board_roofline.py — 上板 Roofline 两级 bound 判定。

判定逻辑逐行移植 msopprof 仓 roofline.cpp GenerateAdvice()（2026-11 源码核对，
与 MindStudio Insight 的 advice 输出同源）：

  L1（屋顶级）: usageRatio = 实际性能点 / 屋顶 > 0.8
      → memory bound / compute bound（点在屋顶哪侧）
      实际点: verticalPoint   = fops / duration_us / 1e6        (TOPS/s)
              horizontalPoint = fops / dataVolume_bytes         (ops/B)
      屋顶:  highPullThroughPoint = min(theoryTfops, horizontalPoint × bandwidth_TBs)
      类型:  horizontalPoint > theoryTfops / bandwidth → compute bound，否则 memory bound
      （源码 RoofLineAnalysis：verticalPoint 超屋顶或点位于斜线上方 → NA）
  L2（pipe 级，L1 未达 0.8 时）: 取全 pipe 活跃占比最大值（PipeUtilization.csv，% 口径）
      maxRatio < 80%              → latency bound: pipeline caused
      maxRatio pipe 名含 MTE      → latency bound: memory caused
      否则                        → latency bound: compute caused

当前流程数据源：
  OpBasicInfo.csv            Task Duration(us)
  PipeUtilization.csv        aic_cube/mte1/mte2/mte3/fixpipe_ratio、aiv_vec/mte2/mte3_ratio

L1 需要同一次采集的 FLOP 与 dataVolume；当前流程不采集或拼接 dataVolume，因此 L1 固定
标为 data_unavailable，只执行 L2 pipe 分支并显式标注原因。--chip-spec 仅保留接口兼容，
不会使缺少 dataVolume 的 L1 恢复判定。

用法：
  python3 board_roofline.py <OPPROF_*/kernel/0 目录 | 含 OPPROF_* 的上级目录>
          [--chip-spec chip_spec.json] [--json out.json]
仅依赖 Python 标准库。
"""


# L1/L2 阈值（roofline.cpp: boundThreshold=0.8f, pipeThreshold=80.0f）
BOUND_THRESHOLD = 0.8
PIPE_THRESHOLD = 80.0

# L2 判定的 pipe 集合（CSV 列名 → 官方 pipe 名；SCALAR 不参与——
# 官方 pipeLineRatio_ 来自 storage access 的搬运/计算 pipe 表，无标量队列）
PIPE_COLS = {
    "aic_cube_ratio": "CUBE",
    "aic_mte1_ratio": "MTE1",
    "aic_mte2_ratio": "MTE2",
    "aic_mte3_ratio": "MTE3",
    "aic_fixpipe_ratio": "FIXP",
    "aiv_vec_ratio": "VECTOR",
    # A5 vector 侧 MTE 与 cube 侧同名不同列
    "aiv_mte2_ratio": "MTE2",
    "aiv_mte3_ratio": "MTE3",
}
FOPS_COLS = ("aic_cube_fops", "aiv_vec_fops")


def _read_csv(path):
    with open(path, newline="", encoding="utf-8", errors="replace") as fh:
        return list(csv.DictReader(fh))


def analyze_kernel(kdir, chip):
    """单 kernel 两级判定。chip = chip_spec.py --json 的 dict 或 None。"""
    rec = {"dir": kdir, "op_name": os.path.basename(os.path.dirname(kdir.rstrip("/")))}
    ob = _metric(kdir, "OpBasicInfo")
    if not ob:
        return {**rec, "error": "无 OpBasicInfo.csv"}
    rows = _read_csv(ob)
    if not rows:
        return {**rec, "error": "OpBasicInfo.csv 空"}
    r0 = rows[0]
    rec["op_name"] = r0.get("Op Name") or rec["op_name"]
    dur = _num(r0.get("Task Duration(us)"))
    if not dur or dur <= 0:
        return {**rec, "error": "Task Duration 缺失或非正"}
    rec["task_duration_us"] = dur

    # ── L2 输入：pipe 活跃占比（per-core 行，按官方 max 聚合跨核取最大）──
    pipe_max = {}
    pu = _metric(kdir, "PipeUtilization")
    if pu:
        for row in _read_csv(pu):
            for col, pname in PIPE_COLS.items():
                v = _num(row.get(col))
                if v is None:
                    continue
                # 同名 pipe 跨侧/跨核取最大（roofline.cpp SetPipeLineRatio 同款）
                pipe_max[pname] = max(pipe_max.get(pname, 0.0), v)

    # ── L1 输入：fops / dataVolume / 理论屋顶 ──
    fops = 0.0
    fops_ok = False
    au = _metric(kdir, "ArithmeticUtilization")
    if au:
        for row in _read_csv(au):
            vals = [_num(row.get(c)) for c in FOPS_COLS]
            vals = [v for v in vals if v is not None]
            if vals:
                fops += sum(vals)
                fops_ok = True
    # L1 需要同一次采集的 FLOP 与 dataVolume。当前流程只保留 IR 搬运冗余判定，
    # 不把不同采集的数据拼成 Roofline 输入，因此仅执行下方 L2 pipe 分支。
    data_vol = 0.0

    theory_tfops = None
    bw_tbs = None
    if chip:
        peaks = [
            chip.get("cube_peak_tflops_fp16_bf16_dense"),
            chip.get("vector_tflops_fp32"),
        ]
        peaks = [p for p in peaks if p]
        if peaks:
            theory_tfops = sum(peaks)  # 源码: cube+vector 两侧 theory 相加
        pv = chip.get("pipe_view") or {}
        ddr = [
            d["aggregate_tbs"]
            for k, d in pv.items()
            if d.get("hbm_shared") and d.get("aggregate_tbs")
        ]
        if ddr:
            bw_tbs = min(ddr)  # HBM 共享链路取较窄侧（chip_spec 口径）

    # ── L1 判定 ──
    l1 = {"status": "data_unavailable", "reason": None}
    if not fops_ok or fops <= 0:
        l1["reason"] = "ArithmeticUtilization.csv 缺 fops（需 Default 采集）"
    elif data_vol <= 0:
        l1["reason"] = "缺少同采集 dataVolume，L1 不判定；仅执行 L2 pipe 分支"
    elif theory_tfops is None or bw_tbs is None:
        l1["reason"] = "缺理论屋顶（--chip-spec 未给或缺 cube/vector 峰值、DDR 带宽）"
    else:
        vertical = fops / dur / 1e6  # TOPS/s
        horizontal = fops / data_vol  # ops/B
        high_pull = min(theory_tfops, horizontal * bw_tbs)
        l1.update(
            {
                "vertical_tops": round(vertical, 6),
                "horizontal_ops_per_byte": round(horizontal, 4),
                "theory_tfops": theory_tfops,
                "bandwidth_tbs": bw_tbs,
                "high_pull_tops": round(high_pull, 6),
            }
        )
        if vertical > theory_tfops or abs(vertical - theory_tfops) < 1e-12:
            l1.update({"status": "NA", "reason": "实际点不低于理论屋顶（口径外）"})
        elif horizontal < theory_tfops / bw_tbs and horizontal * bw_tbs < vertical:
            l1.update({"status": "NA", "reason": "实际点位于带宽斜线上方（口径外）"})
        elif high_pull <= 0:
            l1.update({"status": "NA", "reason": "屋顶为 0"})
        else:
            usage = vertical / high_pull
            bound_type = (
                "compute bound"
                if horizontal > theory_tfops / bw_tbs
                else "memory bound"
            )
            l1.update(
                {
                    "status": "ok",
                    "usage_ratio": round(usage, 4),
                    "bound_type": bound_type,
                    "verdict": bound_type if usage > BOUND_THRESHOLD else None,
                }
            )

    # ── L2 判定（L1 判出 bound 时不需要；否则走 pipe 级分支）──
    l2 = None
    if l1.get("verdict"):
        verdict = l1["verdict"]
        level = "L1"
    else:
        level = "L2"
        if not pipe_max:
            verdict = "数据不足"
            l2 = {"reason": "PipeUtilization.csv 无 pipe 占比"}
        else:
            top_pipe = max(pipe_max, key=pipe_max.get)
            top_ratio = pipe_max[top_pipe]
            if top_ratio < PIPE_THRESHOLD:
                verdict = "latency bound: pipeline caused"
            elif "MTE" in top_pipe:
                verdict = "latency bound: memory caused"
            else:
                verdict = "latency bound: compute caused"
            l2 = {
                "max_pipe": top_pipe,
                "max_ratio_pct": round(top_ratio, 2),
                "pipe_max_pct": {
                    p: round(v, 2)
                    for p, v in sorted(pipe_max.items(), key=lambda kv: -kv[1])
                },
            }

    rec.update(
        {
            # verdict 仅为旧消费者保留；它不是本流程 board_bound，更不能替代仿真 bound_pipe。
            "verdict": verdict,
            "raw_roofline_advice": verdict,
            "verdict_semantics": "仅为 roofline.cpp 原始建议（raw_roofline_advice），非 board_bound/仿真 bound",
            "verdict_level": level,
            "l1_roofline": l1,
            "l2_pipe": l2,
            "scope": (
                "判定逻辑移植 msopprof roofline.cpp GenerateAdvice；"
                "L1 屋顶简化为主 HBM 一条（官方迭代多条带宽屋顶取 usage 最大者，"
                "简化口径 usage 只会偏小不偏大——判 bound 保守）"
                if level == "L1"
                else "L1 屋顶数据不可用时的 pipe 级判定（与官方无屋顶分支同源）"
            ),
        }
    )
    return rec


def find_kernel_dirs(path):
    if os.path.exists(os.path.join(path, "OpBasicInfo.csv")) or glob.glob(
        os.path.join(path, "OpBasicInfo_*.csv")
    ):
        return [path]
    hits = sorted(glob.glob(os.path.join(path, "OPPROF_*", "*", "0")))
    if not hits:
        hits = sorted(glob.glob(os.path.join(path, "OPPROF_*")))
    return [d for d in hits if glob.glob(os.path.join(d, "OpBasicInfo*.csv"))]


def board_roofline_main():
    ap = argparse.ArgumentParser(
        description="上板 Roofline 两级 bound 判定（移植 msopprof roofline.cpp）"
    )
    ap.add_argument("path", help="OPPROF_*/kernel/0 目录或含 OPPROF_* 的上级目录")
    ap.add_argument("--chip-spec", help="chip_spec.py --json 的输出文件路径")
    ap.add_argument("--json", help="结果落 JSON 文件")
    args = ap.parse_args()

    chip = None
    if args.chip_spec:
        with open(args.chip_spec, encoding="utf-8") as fh:
            chip = json.load(fh)

    kdirs = find_kernel_dirs(args.path)
    if not kdirs:
        sys.exit(f"[roofline] 未找到 kernel 采集目录: {args.path}")

    results = []
    for kd in kdirs:
        r = analyze_kernel(kd, chip)
        results.append(r)
        if r.get("error"):
            print(f"  {r['op_name']:<40s} ✗ {r['error']}")
            continue
        print(f"  {r['op_name']:<40s} {r['verdict']:<32s} [{r['verdict_level']}]")
        if r["verdict_level"] == "L1":
            l1 = r["l1_roofline"]
            print(
                f"    usageRatio={l1['usage_ratio']}  实际点 "
                f"{l1['vertical_tops']} TOPS/s @ {l1['horizontal_ops_per_byte']} ops/B"
                f"  屋顶 {l1['high_pull_tops']} TOPS/s"
            )
        else:
            l2 = r.get("l2") or {}
            if l2.get("max_pipe"):
                print(f"    最大 pipe 占比: {l2['max_pipe']} {l2['max_ratio_pct']}%")
            if r["l1_roofline"].get("reason"):
                print(f"    （L1 不可用: {r['l1_roofline']['reason']}）")

    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(
                {
                    "source": "board_roofline",
                    "thresholds": {
                        "bound": BOUND_THRESHOLD,
                        "pipe_pct": PIPE_THRESHOLD,
                    },
                    "kernels": results,
                },
                fh,
                ensure_ascii=False,
                indent=1,
            )
        print(f"[json] {args.json}")


# ===== board_side_issues =====
"""board 附带问题判定（triton-simulator-optimizer 主报告 §3 区块数据源）。

把 parse_board.py 的原始信号翻译成「附带问题」命中行（判定阈值内置可调）：
  负载不均衡  spread_max / spread_mean > 1.5（cube 或 vec 侧 time）
  核间离群    z-score+sigmoid > 0.6（msopprof occupancy.cpp 官方口径：
              逐核 time/L2命中率 z-score 标准化 → sigmoid 归一，命中率取反，
              点名离群核——比 max/mean 抗噪声，两者互补）
  Bank 冲突   aiv_vec_total_cflt_ratio > 0.10（含 bankgroup/bank/resc/mte 明细）；
              A5 无 total 列 → 退取 stu/ldu/sfu 最大值并标注口径
  L2 低命中   aic 或 aiv total_hit_rate < 80%；A5 无 total 列 → 退取 read/write
              hit_rate 并标注口径
  活跃核不足  n_active < Block Dim（grid/分核配置问题，部分核空转）
  降频        Current Freq < Rated Freq

用法：
  python3 board_side_issues.py --board-json board.json [--json out.json] [--md out.md]
阈值可用 --thresholds '{"imbalance":1.5,"bank":0.10,"l2":80,"occupancy":0.6}' 覆盖。

退出码：0=无命中；3=有命中（命中项进主报告总表附带问题区块，不构成归因依据）。
"""

DEFAULT_TH = {"imbalance": 1.5, "bank": 0.10, "l2": 80.0, "occupancy": 0.6}

SUGGESTION = {
    "负载不均衡": "核间 tiling/主尾块分配/核数调整（board-bound-analysis.md 解决方案列）",
    "核间离群": "点名核的逐核数据复查（任务量/L2 命中/指令数），配合 Occupancy 视图",
    "Bank冲突": "UB 地址布局/stride/padding 调整；记录 padding 占用",
    "L2低命中": "按流式/复用访问分别设计 CacheMode/切分；不预设一律驻留或旁路",
    "活跃核不足": "检查 grid 配置/分核逻辑——发射核数低于物理核数，部分核空转",
    "降频": "环境与功耗排查；性能数据按实际频率口径折算",
}


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def occupancy_outliers(items, value_key, invert=False, th=0.6):
    """msopprof occupancy.cpp 官方核间离群判定（逐行移植）：
    z = (x - mean) / std → sigmoid(z)（命中率类 invert=True 时 sigmoid(-z)，
    低命中才是问题）；score > th（官方 ReportThresholds=0.6）判离群核。
    返回 [(core, value, score)] 按 score 降序。
    """
    vals = [num(it.get(value_key)) for it in items]
    pairs = [(it.get("core", "?"), v) for it, v in zip(items, vals) if v is not None]
    if len(pairs) < 2:
        return []
    xs = [v for _, v in pairs]
    mean = sum(xs) / len(xs)
    var = sum((x - mean) ** 2 for x in xs) / len(xs)
    if var == 0:
        return []
    std_inv = 1.0 / math.sqrt(var)
    out = []
    for core, x in pairs:
        z = (x - mean) * std_inv
        score = 1.0 / (1.0 + math.exp(z if invert else -z))
        if score > th:
            out.append((core, x, round(score, 3)))
    return sorted(out, key=lambda t: -t[2])


def frequency_check(k):
    """返回降频判定及覆盖状态；任一频率缺失/非法时都明确为 not_covered。"""
    current_raw = k.get("freq") if k.get("freq") is not None else k.get("Current Freq")
    rated_raw = (
        k.get("rated_freq") if k.get("rated_freq") is not None else k.get("Rated Freq")
    )
    current, rated = num(current_raw), num(rated_raw)
    result = {"kernel": k.get("op_name"), "current_freq": current, "rated_freq": rated}
    missing = []
    if current is None or current <= 0:
        missing.append("Current Freq")
    if rated is None or rated <= 0:
        missing.append("Rated Freq")
    if missing:
        result.update(
            {
                "covered": False,
                "status": "not_covered",
                "reason": f"{'、'.join(missing)} 缺失或无效，降频检查未覆盖",
            }
        )
    else:
        result.update(
            {
                "covered": True,
                "status": "downclocked" if current < rated else "ok",
                "reason": None,
            }
        )
    return result


def check_kernel(k, th):
    issues = []
    for side, tkey in (("cube", "cube_time_us"), ("vec", "vec_time_us")):
        t = k.get(tkey) or {}
        mean, mx = num(t.get("mean")), num(t.get("max"))
        if mean and mx and mean > 0 and mx / mean > th["imbalance"]:
            issues.append(
                {
                    "type": "负载不均衡",
                    "side": side,
                    "data": f"{side}_time mean={mean:.1f} max={mx:.1f} us，"
                    f"max/mean={mx / mean:.2f} > {th['imbalance']}",
                    "severity": "high" if mx / mean > 2 else "medium",
                }
            )
    # 核间离群（官方 occupancy z-score+sigmoid 口径，点名离群核；
    # 与 max/mean 负载不均衡互补——max/mean 看比值，z-score 看统计离群）
    for side, arr_key in (("cube", "cube_core_time_us"), ("vec", "vec_core_time_us")):
        hits = occupancy_outliers(k.get(arr_key) or [], "time_us", th=th["occupancy"])
        if hits:
            brief = ", ".join(f"{c}={v:.1f}us(s={s})" for c, v, s in hits[:6])
            issues.append(
                {
                    "type": "核间离群",
                    "side": side,
                    "data": f"{side} 逐核 time z-score+sigmoid>{th['occupancy']}：{brief}"
                    + (" …" if len(hits) > 6 else ""),
                    "severity": "medium",
                }
            )
    l2cores = k.get("l2_core_hit_rate") or {}
    for side, sd in (("C", "C"), ("V", "V")):
        arr = l2cores.get(sd) or []
        hits = occupancy_outliers(arr, "hit_rate", invert=True, th=th["occupancy"])
        if hits:
            srcs = {it.get("src") for it in arr}
            note = "（含非 total 口径）" if len(srcs) > 1 or "total" not in srcs else ""
            brief = ", ".join(f"{c}={v:.1f}%(s={s})" for c, v, s in hits[:6])
            issues.append(
                {
                    "type": "核间离群",
                    "side": side,
                    "data": f"{side} 侧逐核 L2 命中率离群（低命中）{note}：{brief}"
                    + (" …" if len(hits) > 6 else ""),
                    "severity": "medium",
                }
            )
    cflt = k.get("conflict_max") or {}
    total = num(cflt.get("aiv_vec_total_cflt_ratio"))
    if total is not None and total > th["bank"]:
        detail = {
            c: cflt.get(c)
            for c in (
                "aiv_vec_bankgroup_cflt_ratio",
                "aiv_vec_bank_cflt_ratio",
                "aiv_vec_resc_cflt_ratio",
                "aiv_vec_mte_cflt_ratio",
            )
            if cflt.get(c)
        }
        issues.append(
            {
                "type": "Bank冲突",
                "data": f"vec_total_cflt={total:.3f} > {th['bank']}（{detail}）",
                "severity": "medium",
            }
        )
    else:
        # A5 无 total 列（resourceConflictForA5_ 仅 stu/ldu/sfu）——取三者最大值，
        # 标注「A5 列，非 total 口径」
        a5 = {
            c: num(cflt.get(c))
            for c in (
                "aiv_vec_stu_cflt_ratio",
                "aiv_vec_ldu_cflt_ratio",
                "aiv_vec_sfu_cflt_ratio",
            )
        }
        a5 = {c: v for c, v in a5.items() if v is not None}
        if a5 and max(a5.values()) > th["bank"]:
            top = max(a5, key=a5.get)
            issues.append(
                {
                    "type": "Bank冲突",
                    "data": f"{top}={a5[top]:.3f} > {th['bank']}"
                    f"（A5 列，无 total 口径；全部: {a5}）",
                    "severity": "medium",
                }
            )
    l2 = k.get("l2_hit") or {}
    for side, total_col, a5_cols in (
        (
            "C",
            "aic_total_hit_rate(%)",
            ("aic_read_hit_rate(%)", "aic_write_hit_rate(%)"),
        ),
        (
            "V",
            "aiv_total_hit_rate(%)",
            ("aiv_read_hit_rate(%)", "aiv_write_hit_rate(%)"),
        ),
    ):
        v = num((l2.get(total_col) or {}).get("mean"))
        if v is not None:
            if v < th["l2"]:
                issues.append(
                    {
                        "type": "L2低命中",
                        "side": side,
                        "data": f"{side} 侧 L2 hit {v:.1f}% < {th['l2']}%",
                        "severity": "medium",
                    }
                )
            continue
        for col in a5_cols:  # total 缺失才落 read/write（A5 无 total 列）
            v = num((l2.get(col) or {}).get("mean"))
            if v is not None and v < th["l2"]:
                issues.append(
                    {
                        "type": "L2低命中",
                        "side": side,
                        "data": f"{side} 侧 {col}={v:.1f}% < {th['l2']}%"
                        "（A5 列，非 total 口径）",
                        "severity": "medium",
                    }
                )
    bd = num(k.get("block_dim"))
    if bd:

        def side_has_activity(side):
            timing = k.get(f"{side}_time_us") or {}
            if any((num(timing.get(key)) or 0) > 0 for key in ("mean", "max")):
                return True
            if any(
                (num(item.get("time_us")) or 0) > 0
                for item in (k.get(f"{side}_core_time_us") or [])
            ):
                return True
            return any(
                (num(value.get("mean")) or 0) > 0
                for value in (k.get(side) or {}).values()
                if isinstance(value, dict)
            )

        for side, nkey in (("cube", "n_cube_active"), ("vec", "n_vec_active")):
            na = num(k.get(nkey))
            # vector-only / cube-only kernel 的不适用侧没有计时与 pipe 计数，
            # n_*_active=0 不是“核空转”，禁止形成伪阳性。
            if na == 0 and not side_has_activity(side):
                continue
            if na is not None and na < bd:
                issues.append(
                    {
                        "type": "活跃核不足",
                        "side": side,
                        "data": f"{side} 活跃 {int(na)}/{int(bd)} 核（Block Dim={int(bd)}）",
                        "severity": "high",
                    }
                )
    freq = frequency_check(k)
    if freq["status"] == "downclocked":
        issues.append(
            {
                "type": "降频",
                "data": f"Current Freq={freq['current_freq']:g} < "
                f"Rated Freq={freq['rated_freq']:g} MHz",
                "severity": "medium",
            }
        )
    return issues


def board_side_issues_main():
    ap = argparse.ArgumentParser(description="board 附带问题判定")
    ap.add_argument("--board-json", required=True)
    ap.add_argument("--thresholds", default="{}")
    ap.add_argument("--json")
    ap.add_argument("--md")
    a = ap.parse_args()
    if not os.path.exists(a.board_json):
        sys.exit(f"[side_issues] 文件不存在: {a.board_json}")
    th = dict(DEFAULT_TH, **json.loads(a.thresholds))
    with open(a.board_json, encoding="utf-8") as f:
        board = json.load(f)
    out = []
    frequency_checks = []
    for k in board.get("kernels", []):
        if not k.get("valid", True):
            continue
        frequency_checks.append(frequency_check(k))
        for it in check_kernel(k, th):
            it["kernel"] = k.get("op_name")
            it["suggestion"] = SUGGESTION[it["type"]]
            out.append(it)
    md = [
        "# board 附带问题判定",
        "",
        "| kernel | 问题 | 数据 | 级别 | 建议方向 |",
        "|---|---|---|---|---|",
    ]
    for it in out:
        md.append(
            f"| {it['kernel']} | {it['type']}{'(' + it['side'] + ')' if it.get('side') else ''} | "
            f"{it['data']} | {it['severity']} | {it['suggestion']} |"
        )
    if not out:
        md.append("| — | 无命中 | 已覆盖检查均未命中；不代表未覆盖项已通过 | — | — |")
    for check in frequency_checks:
        if not check["covered"]:
            md.append(
                f"| {check['kernel']} | 降频（未覆盖） | {check['reason']} | 未判定 | "
                "补充同次 OpBasicInfo.csv 的 Current Freq / Rated Freq 后重跑 |"
            )
    txt = "\n".join(md)
    print(txt)
    if a.md:
        with open(a.md, "w", encoding="utf-8") as f:
            f.write(txt + "\n")
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(
                {"thresholds": th, "issues": out, "frequency_checks": frequency_checks},
                f,
                ensure_ascii=False,
                indent=1,
            )
    sys.exit(3 if out else 0)


# ===== detect_soc =====
"""探测当前机器 SOC 型号（供采集/分析脚本自适应，避免硬编码）。

判定顺序：
  1. torch_npu.npu.get_device_name(0)（ACL aclrtGetSocName 的封装，驱动权威值，
     如 Ascend910_9372 / Ascend910B1 / Ascend910B4）
  2. 报错退出（npu-smi 只报 "Ascend910" 泛名，无法区分 9372/B1/B4 变体，
     禁止猜测——宁可失败也不给错型号）

用法：python3 detect_soc.py    # stdout 输出 SOC 型号字符串
"""


def detect():
    try:
        import torch  # noqa
        import torch_npu  # noqa

        name = torch_npu.npu.get_device_name(0)
        if name and name.startswith("Ascend"):
            return name
    except Exception as e:
        print(f"[detect_soc] torch_npu 探测失败: {e}", file=sys.stderr)
    return None


# ===== chip_spec =====
"""读取当前机器 SOC 的平台配置（$ASCEND_HOME_PATH/{arm64-linux,aarch64-linux,x86_64-linux}/data/platform_config/<soc>.ini），
输出关键硬件规格与推导的算力峰值。

用途：让 roofline/MFU 分析用本机真实规格，不硬编码。
  python3 chip_spec.py            # 打印规格 + 推导峰值
  python3 chip_spec.py --json     # 机器可读 JSON

推导公式（cube 稠密峰值，与 triton-mfu-analyzer/peak_calib.py 口径一致）：
  peak_TFLOPS(fp16/bf16) = 2 * cube_m * cube_n * cube_k * cube_core_cnt * cube_freq(MHz) / 1e6
"""


def detect_soc():
    try:
        import torch
        import torch_npu  # noqa

        return torch_npu.npu.get_device_name(0)
    except Exception:
        return os.environ.get("SOC_VERSION")


def load_ini(path):
    """返回 (flat, sections)。

    flat: 跨节合并的键值（同名字段先出现者优先）——SoCInfo/AICoreSpec/DtypeMKN
          等字段在各节唯一，可安全平铺。
    sections: {节名: {k: v}}——*MemoryRates 各节有同名字段但取值不同
          （如 ddr_rate 在 AICoreMemoryRates=31、VectorCoreMemoryRates=16，
          单位均为 B/cycle/核），必须按节读取，禁止平铺覆盖。
    """
    flat, sections = {}, {}
    cur = ""
    for ln in open(path, encoding="utf-8", errors="replace"):
        ln = ln.strip()
        if not ln or ln.startswith("#"):
            continue
        if ln.startswith("["):
            cur = ln.strip("[]").strip()
            sections.setdefault(cur, {})
            continue
        if "=" in ln:
            k, v = ln.split("=", 1)
            k, v = k.strip(), v.strip()
            flat.setdefault(k, v)
            sections.setdefault(cur, {})[k] = v
    return flat, sections


def chip_spec_main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true")
    ap.add_argument(
        "--soc", default=None, help="指定 SOC 版本（缺省自动探测当前计算卡）"
    )
    a = ap.parse_args()
    soc = a.soc or detect_soc()
    if not soc:
        sys.exit("[chip_spec] 无法确定 SOC（torch_npu 不可用且 SOC_VERSION 未设置）")
    home = os.environ.get("ASCEND_HOME_PATH")
    if not home:
        sys.exit("[chip_spec] ASCEND_HOME_PATH 未设置（先 source set_env.sh）")
    ini = None
    for arch in ("arm64-linux", "aarch64-linux", "x86_64-linux"):
        p = os.path.join(home, arch, "data", "platform_config", f"{soc}.ini")
        if os.path.exists(p):
            ini = p
            break
    if not ini:
        sys.exit(
            f"[chip_spec] 未找到 {soc} 的 platform_config（ASCEND_HOME_PATH={home}）"
        )
    kv, sections = load_ini(ini)

    def g(k):
        return int(kv.get(k, 0) or 0)

    aic_sec, vec_sec = "AICoreMemoryRates", "VectorCoreMemoryRates"

    def rg(sec, k):
        return int(sections.get(sec, {}).get(k, 0) or 0)  # 按节读 rate

    # 各搬运路径理论带宽：rate(B/cycle/核) × 频率 × 核数聚合。
    # rate 按所属节读取并乘以对应侧核数（AICoreMemoryRates→cube 核，VectorCoreMemoryRates→vector 核），
    # 禁止跨节平铺——两节同名字段取值不同（如 ddr_rate: AIC=31 / Vector=16）。
    rate_paths = {  # ini字段: (说明, 所属节, 聚合核数键)
        "l1_to_l0_a_rate": ("L1→L0A", aic_sec, "cube"),
        "l1_to_l0_b_rate": ("L1→L0B", aic_sec, "cube"),
        "l0_c_to_ub_rate": ("L0C→UB", aic_sec, "cube"),
        "l1_to_ub_rate": ("L1→UB", aic_sec, "cube"),
        "ub_to_l1_rate": ("UB→L1", aic_sec, "cube"),
        "ub_to_l2_rate": ("UB→L2", vec_sec, "vec"),
        "ub_to_ddr_rate": ("UB→DDR", vec_sec, "vec"),
        "l2_read_rate": ("L2读", aic_sec, "cube"),
        "l2_write_rate": ("L2写", aic_sec, "cube"),
    }
    # HBM 双侧各自展示（同名 ddr_rate 两节取值不同）
    ddr_sides = [("DDR(HBM·C侧)", aic_sec, "cube"), ("DDR(HBM·V侧)", vec_sec, "vec")]
    cube_cores, vec_cores, freq = (
        g("cube_core_cnt"),
        g("vector_core_cnt"),
        g("cube_freq"),
    )
    m, n, k = g("cube_m_size"), g("cube_n_size"), g("cube_k_size")
    peak = (
        2 * m * n * k * cube_cores * freq / 1e6
        if all([m, n, k, cube_cores, freq])
        else None
    )
    out = {
        "soc": soc,
        "ini": ini,
        "ai_core_cnt": g("ai_core_cnt"),
        "cube_core_cnt": cube_cores,
        "vector_core_cnt": vec_cores,
        "cube_freq_mhz": freq,
        "cube_mnk": [m, n, k],
        "ub_size": g("ub_size"),
        "l1_size": g("l1_size"),
        "l0_a_size": g("l0_a_size"),
        "l0_b_size": g("l0_b_size"),
        "l0_c_size": g("l0_c_size"),
        "l2_size": g("l2_size"),
        "memory_size": g("memory_size"),
        "cube_peak_tflops_fp16_bf16_dense": round(peak, 2) if peak else None,
        "pipe_bandwidth_gbs": {},
        "int8_cube_tops": None,
        "vector_tflops_fp32": None,
    }
    # 搬运带宽
    ncore = {"cube": cube_cores, "vec": vec_cores}
    for field, (label, sec, ck) in rate_paths.items():
        r = rg(sec, field)
        if r and freq:
            out["pipe_bandwidth_gbs"][label] = {
                "rate_b_per_cycle": r,
                "per_core_gbs": round(r * freq / 1e3, 1),
                "aggregate_tbs": round(r * freq / 1e3 * ncore[ck] / 1e3, 2),
            }
    for label, sec, ck in ddr_sides:
        r = rg(sec, "ddr_rate")
        if r and freq:
            out["pipe_bandwidth_gbs"][label] = {
                "rate_b_per_cycle": r,
                "per_core_gbs": round(r * freq / 1e3, 1),
                "aggregate_tbs": round(r * freq / 1e3 * ncore[ck] / 1e3, 2),
            }
    # pipe 视角带宽/算力映射（profiling pipe 名 ← ini 速率字段）
    # MTE2:GM→片上  MTE1:L1→L0A/B  MTE3:UB→L2/GM  FIXP:L0C→UB  CUBE/VECTOR:算力
    # 跨 GM 边界的 pipe 取瓶颈端（本侧 ddr_rate=HBM 方向锚点）
    # pipe 视角带宽，按 C(cube)/V(vector) 侧拆分——split 架构下两侧各有 MTE2/MTE3；
    # MTE1(L1→L0) 与 FIXP(L0C→UB) 仅 cube 侧（vector 无 L0/L0C）；
    # 凡跨 GM 的路径共享同一条 HBM（两侧 ddr_rate 不同：AIC 侧/V 侧各自聚合），
    # 芯片级 HBM 物理上限对两侧流量合并封顶（不分侧叠加）。
    pipe_map = [  # (pipe, 侧, 路径, [ini字段], 所属节, 聚合核数键, 是否HBM共享)
        ("MTE1", "C", "L1→L0A/B 装载", ["l1_to_l0_a_rate"], aic_sec, "cube", False),
        ("FIXP", "C", "L0C→UB 搬出", ["l0_c_to_ub_rate"], aic_sec, "cube", False),
        ("MTE2", "C", "GM→L1 装载", ["ddr_rate"], aic_sec, "cube", True),
        ("MTE3", "C", "L1→GM 写回", ["ddr_rate"], aic_sec, "cube", True),
        ("MTE2", "V", "GM→UB 装载", ["ddr_rate"], vec_sec, "vec", True),
        ("MTE3", "V", "UB→GM 写回", ["ddr_rate"], vec_sec, "vec", True),
    ]
    out["pipe_view"] = {}
    for pipe, side, desc, fields, sec, ck, hbm_shared in pipe_map:
        vals = [rg(sec, f) for f in fields if rg(sec, f)]
        if not vals or not freq:
            continue
        r = min(vals)  # 瓶颈链路（跨边界取窄端）
        key = f"{pipe}({side})"
        out["pipe_view"][key] = {
            "desc": desc,
            "rate_b_per_cycle": r,
            "per_core_gbs": round(r * freq / 1e3, 1),
            "aggregate_tbs": round(r * freq / 1e3 * ncore[ck] / 1e3, 2),
            "hbm_shared": hbm_shared,
        }
    # int8 cube 峰值（DtypeMKN: DT_INT8=m,k,n）
    mkn = (kv.get("DT_INT8") or "").split(",")
    if len(mkn) == 3 and cube_cores and freq:
        im, ik, in_ = (int(x) for x in mkn)
        out["int8_cube_tops"] = round(2 * im * ik * in_ * cube_cores * freq / 1e6, 1)
    # vector fp32（vec_calc_size lanes × FMA(2) × vec核 × 频率）——lane 口径为假设
    vcs = g("vec_calc_size")
    if vcs and vec_cores and freq:
        out["vector_tflops_fp32"] = round(vcs * 2 * vec_cores * freq / 1e6, 1)
    if a.json:
        print(json.dumps(out, ensure_ascii=False, indent=1))
    else:
        print(f"SOC={soc}  ini={ini}")
        print(
            f"  核数: ai={out['ai_core_cnt']} cube={cube_cores} vector={vec_cores}  freq={freq}MHz"
        )
        print(
            f"  存储: UB={out['ub_size'] // 1024}KB L1={out['l1_size'] // 1024}KB "
            f"L0A/B={out['l0_a_size'] // 1024}KB L0C={out['l0_c_size'] // 1024}KB "
            f"L2={out['l2_size'] // 1024 // 1024}MB HBM={out['memory_size'] // 1024**3}GB"
        )
        if peak:
            print(
                f"  cube 稠密峰值(fp16/bf16): {peak:.1f} TFLOPS  (2×{m}×{n}×{k}×{cube_cores}×{freq}M)"
            )
        if out["int8_cube_tops"]:
            print(
                f"  cube INT8 峰值: {out['int8_cube_tops']} TOPS  |  "
                f"vector(fp32,FMA): {out['vector_tflops_fp32']} TFLOPS(假设)"
            )
        print("  各 pipe 理论带宽（按 C/V 侧拆分；标 ★ 的共享同一条 HBM）:")
        for pipe, d in out["pipe_view"].items():
            tag = " ★HBM共享" if d.get("hbm_shared") else ""
            print(
                f"    {pipe:<10} {d['desc']:<16} 每核 {d['per_core_gbs']:>7.1f} GB/s → "
                f"聚合 {d['aggregate_tbs']:>6.2f} TB/s{tag}"
            )
        hb = [d for d in out["pipe_view"].values() if d.get("hbm_shared")]
        if hb:
            cap = min(d["aggregate_tbs"] for d in hb)
            print(
                f"    ※ 标★的 C/V 各侧 GM 流量共享同一条 HBM 物理链路（两侧合并封顶 ≈{cap} TB/s，"
                f"取各侧路径聚合的较窄者，不分侧叠加；芯片级 HBM 标称上限以白皮书为准）"
            )
        print("  搬运路径理论带宽（rate B/cycle × 频率 × 核数，明细）:")
        for label, d in out["pipe_bandwidth_gbs"].items():
            print(
                f"    {label:<10} {d['rate_b_per_cycle']:>4} B/cyc → "
                f"每核 {d['per_core_gbs']:>7.1f} GB/s → 聚合 {d['aggregate_tbs']:>6.2f} TB/s"
            )


# ===== ir_replay =====
"""C2 IR 重放：在 run_and_extract.sh 产物上补齐双流水分析证据。

输入目录来自 triton-latency-optimizer/scripts/run_and_extract.sh。每个 kernel
优先使用实际交给 bishengir-compile 的 <kernel>_bishengir_input.mlir；仅旧采集
缺少该文件时才回退 <kernel>_ttadapter.mlir。

产物：
  <kernel>_last_pass.mlir.full / <kernel>_last_pass_mb.mlir.full  全量 dump
  <kernel>_last_pass.mlir / <kernel>_last_pass_mb.mlir            最后一段 IR
  <kernel>_pass_diff.txt                                          双流水 pass 证据
  ir_replay.json                                                  逐 kernel 成功/失败原因

用法：
  python3 ir_replay.py --ir-dump <ir_dump> [--kernel K] [--force]
                       [--skip-pass-diff] [--json ir_replay.json]

退出码：0=所选 kernel 的必需重放均成功；1=存在失败；2=输入或编译器不可用。
仅依赖 Python 标准库；不执行上板、仿真或报告生成。
"""

HERE = os.path.dirname(os.path.abspath(__file__))
DIFF_PASS = os.path.join(HERE, "diff_pass.sh")
DUAL_PIPE_PASSES = ("hivm-mark-multi-buffer", "cv-pipelining")


_BISHENGIR_REL = "backends/ascend/bishengir/bin/bishengir-compile"


def _triton_backend_compiler():
    """当前 Python 环境里 triton 包自带的编译器——真实编译就是用它。

    必须优先于 PATH：CANN 包也会装一份 bishengir-compile，两者版本号可能相同但
    构建日期与 pass 集合不同，用错会让 IR 重放结果与真实编译不一致，归因失真。
    """
    try:
        import triton  # noqa: PLC0415
    except Exception:
        return None
    candidate = Path(triton.__file__).resolve().parent / _BISHENGIR_REL
    return str(candidate) if candidate.is_file() else None


def find_bishengir_compile(explicit=None):
    """定位 bishengir-compile。

    优先级：显式 --bishengir-compile > 环境变量 > 当前 triton 包自带 > sys.prefix 下
    各 python 安装 > PATH。**PATH 放最后**：PATH 里通常是 CANN 自带编译期，与真实
    编译所用 Triton-Ascend 那份不是同一构建。
    """
    candidates = [
        explicit,
        os.environ.get("BISHENGIR_COMPILE"),
        _triton_backend_compiler(),
    ]
    patterns = (
        os.path.join(sys.prefix, "lib/python*/site-packages/triton", _BISHENGIR_REL),
        "/usr/local/python*/lib/python*/site-packages/triton/" + _BISHENGIR_REL,
    )
    for pattern in patterns:
        candidates.extend(sorted(glob.glob(pattern)))
    candidates.append(shutil.which("bishengir-compile"))
    return next(
        (
            os.path.abspath(p)
            for p in candidates
            if p and os.path.isfile(p) and os.access(p, os.X_OK)
        ),
        None,
    )


def select_ir_input(ir_dump, kernel):
    """返回 (实际编译输入, 来源)；不得优先选择旧 ttadapter 语法文件。"""
    normalized = os.path.join(ir_dump, f"{kernel}_bishengir_input.mlir")
    if os.path.isfile(normalized):
        return normalized, "bishengir_input"
    adapter = os.path.join(ir_dump, f"{kernel}_ttadapter.mlir")
    if os.path.isfile(adapter):
        return adapter, "ttadapter_fallback"
    return None, "missing"


def resolve_kernel_input(ir_dump, kernel):
    """原名优先定位输入；仅当原名无输入时才回退去 _mix_aic/_mix_aiv 的别名。

    返回 (实际使用的 kernel 名, 输入路径, 来源)。不得无条件 strip 后缀——
    run_and_extract.sh 的 KERNEL_NAME 来自 func 名，本身可能带 _mix_aic，
    无条件 strip 会把存在的输入变成 missing。
    """
    ir_input, source = select_ir_input(ir_dump, kernel)
    if ir_input:
        return kernel, ir_input, source
    alias = kernel.replace("_mix_aic", "").replace("_mix_aiv", "")
    if alias != kernel:
        ir_input, source = select_ir_input(ir_dump, alias)
        if ir_input:
            return alias, ir_input, source + "_via_alias"
    return kernel, None, "missing"


def file_md5(path):
    digest = hashlib.md5(usedforsecurity=False)
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_replay_meta(output, ir_input, target):
    """重放成功后落指纹 sidecar：复用判定只认它，不认文件存在本身。"""
    meta = {
        "input": os.path.abspath(ir_input),
        "input_md5": file_md5(ir_input),
        "target": target,
    }
    with open(output + ".replay_meta.json", "w", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=2)
    return meta


def reusable_output(output, ir_input, target, require_full=True):
    """复用硬条件：产物(+全量 dump)与指纹 sidecar 齐全，且输入 md5/target 未变。

    代码指纹变更（输入文件内容变化）→ 输入 md5 变 → 强制重放，
    与 SKILL「指纹变更 IR 全部重采、禁止复用历史快照」一致；无 sidecar 的
    旧产物一律不复用（安全方向）。
    """
    if not os.path.isfile(output):
        return False
    if require_full and not os.path.isfile(output + ".full"):
        return False
    try:
        with open(output + ".replay_meta.json", encoding="utf-8") as fh:
            meta = json.load(fh)
    except (OSError, ValueError):
        return False
    return (
        meta.get("input") == os.path.abspath(ir_input)
        and meta.get("input_md5") == file_md5(ir_input)
        and meta.get("target") == target
    )


def detect_dump_flag(bishengir):
    """与 run_and_extract.sh 保持同一优先级，返回 (flag, 帮助/错误文本)。"""
    if os.environ.get("BISHENGIR_PRINT_IR_FLAG"):
        return os.environ["BISHENGIR_PRINT_IR_FLAG"], "environment override"
    proc = subprocess.run([bishengir, "--help"], capture_output=True, text=True)
    help_text = (proc.stdout or "") + (proc.stderr or "")
    for flag in (
        "--mlir-print-ir-after-all",
        "--bishengir-print-ir-after=hivm-inject-sync",
        "--print-after-all",
    ):
        if flag.split("=", 1)[0] in help_text:
            return flag, help_text
    return None, help_text


def replay_last_pass(
    bishengir, ir_input, out_mlir, multibuffer=True, target=None, dump_flag=None
):
    """重放一个 kernel，始终保留全量日志，并返回结构化成功/失败原因。"""
    target = (
        target
        or os.environ.get("BISHENGIR_TARGET")
        or os.environ.get("SOC_VERSION")
        or "Ascend910_9372"
    )
    dump_flag = dump_flag or detect_dump_flag(bishengir)[0]
    result = {
        "ok": False,
        "input": os.path.abspath(ir_input),
        "output": os.path.abspath(out_mlir),
        "full_output": os.path.abspath(out_mlir + ".full"),
        "multibuffer": multibuffer,
        "target": target,
        "returncode": None,
        "reason": None,
    }
    if not dump_flag:
        result["reason"] = "bishengir-compile 不支持已知 IR dump 选项"
        return result
    cmd = [
        bishengir,
        f"--target={target}",
        f"--enable-auto-multi-buffer={'True' if multibuffer else 'False'}",
        "--enable-auto-bind-sub-block=True",
        "--enable-hfusion-compile=true",
        "--enable-hivm-compile=true",
        "--enable-triton-kernel-compile=true",
        dump_flag,
        "--mlir-print-debuginfo",
        os.path.basename(ir_input),
    ]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        cwd=os.path.dirname(os.path.abspath(ir_input)),
    )
    text = (proc.stdout or "") + (proc.stderr or "")
    result["returncode"] = proc.returncode
    result["command"] = cmd
    with open(out_mlir + ".full", "w", encoding="utf-8") as fh:
        fh.write(text)
    if proc.returncode != 0:
        result["reason"] = (
            f"bishengir-compile 退出码 {proc.returncode}: {text.strip()[-500:]}"
        )
        return result
    if "bishengir-print-ir-after" in dump_flag:
        if not text.strip():
            result["reason"] = "编译成功但直接 IR 输出为空"
            return result
        with open(out_mlir, "w", encoding="utf-8") as fh:
            fh.write(text)
        result["ok"] = True
        result["input_md5"] = write_replay_meta(out_mlir, ir_input, target)["input_md5"]
        return result
    lines = text.splitlines(keepends=True)
    last = next(
        (i for i in range(len(lines) - 1, -1, -1) if "IR Dump After" in lines[i]), None
    )
    if last is not None:
        with open(out_mlir, "w", encoding="utf-8") as fh:
            fh.write("".join(lines[last:]))
        result["ok"] = True
        result["input_md5"] = write_replay_meta(out_mlir, ir_input, target)["input_md5"]
        return result
    if text.strip():
        # 某些编译器版本仅打印一段 IR，没有标准标记；保留原文但明确口径。
        with open(out_mlir, "w", encoding="utf-8") as fh:
            fh.write(text)
        result["ok"] = True
        result["reason"] = (
            "编译成功，但输出无 IR Dump After 标记，last_pass 保存完整输出"
        )
        result["input_md5"] = write_replay_meta(out_mlir, ir_input, target)["input_md5"]
        return result
    result["reason"] = "编译成功但未产生任何 IR 输出"
    return result


def run_pass_diff(ir_input, out_txt, bishengir, target):
    """对同一实际编译输入执行双流水 pass 切片，失败原因写入结果与文件。"""
    env = dict(os.environ)
    env.update(
        {
            "BISHENGIR_COMPILE": bishengir,
            "BISHENGIR_TARGET": target,
            "SOC_VERSION": target,
        }
    )
    sections = []
    returncodes = {}
    for pass_name in DUAL_PIPE_PASSES:
        proc = subprocess.run(
            ["bash", DIFF_PASS, ir_input, pass_name],
            capture_output=True,
            text=True,
            env=env,
        )
        returncodes[pass_name] = proc.returncode
        sections.append(
            f"===== pass={pass_name}\n{(proc.stdout or '')}{(proc.stderr or '')}"
        )
    with open(out_txt, "w", encoding="utf-8") as fh:
        fh.write("\n".join(sections))
    failed = {name: rc for name, rc in returncodes.items() if rc != 0}
    result = {
        "ok": not failed,
        "output": os.path.abspath(out_txt),
        "returncodes": returncodes,
        "reason": f"pass diff 非零退出: {failed}" if failed else None,
    }
    if result["ok"]:
        # 失败产物不写 sidecar —— 下次运行强制重跑，失败不会被复用固化。
        result["input_md5"] = write_replay_meta(out_txt, ir_input, target)["input_md5"]
    return result


def discover_kernels(ir_dump):
    names = set()
    for suffix in ("_bishengir_input.mlir", "_ttadapter.mlir"):
        for path in glob.glob(os.path.join(ir_dump, f"*{suffix}")):
            names.add(os.path.basename(path)[: -len(suffix)])
    return sorted(names)


def ir_replay_main():
    parser = argparse.ArgumentParser(
        description="C2 同指纹 IR 多缓冲重放与 pass 证据采集"
    )
    parser.add_argument(
        "--ir-dump", required=True, help="run_and_extract.sh 的 IR_OUTPUT_DIR"
    )
    parser.add_argument(
        "--kernel", action="append", help="只处理指定 kernel；可重复，缺省处理全部"
    )
    parser.add_argument(
        "--bishengir-compile", help="编译器路径；缺省从环境/PATH/安装目录探测"
    )
    parser.add_argument(
        "--target", help="BISHENGIR_TARGET；缺省读环境，再回退 Ascend910_9372"
    )
    parser.add_argument(
        "--force", action="store_true", help="覆盖已有重放与 pass diff 产物"
    )
    parser.add_argument(
        "--skip-pass-diff", action="store_true", help="仅重放，不执行 pass diff"
    )
    parser.add_argument("--json", help="状态 JSON；缺省 <ir-dump>/ir_replay.json")
    args = parser.parse_args()

    ir_dump = os.path.abspath(args.ir_dump)
    if not os.path.isdir(ir_dump):
        parser.error(f"IR 目录不存在: {ir_dump}")
    kernels = args.kernel or discover_kernels(ir_dump)
    if not kernels:
        parser.error("未发现 *_bishengir_input.mlir 或 *_ttadapter.mlir")
    bishengir = find_bishengir_compile(args.bishengir_compile)
    bishengir_version = ""
    if bishengir:
        try:
            _v = subprocess.run(
                [bishengir, "--version"], capture_output=True, text=True, timeout=30
            )
            bishengir_version = (_v.stdout or _v.stderr).strip().splitlines()[0][:200]
        except Exception:
            bishengir_version = ""
    target = (
        args.target
        or os.environ.get("BISHENGIR_TARGET")
        or os.environ.get("SOC_VERSION")
        or "Ascend910_9372"
    )
    result = {
        "ir_dump": ir_dump,
        "target": target,
        "bishengir_compile": bishengir,
        "bishengir_version": bishengir_version,
        "passes": list(DUAL_PIPE_PASSES),
        "kernels": {},
        "ok": False,
    }
    if not bishengir:
        result["error"] = (
            "未找到可执行 bishengir-compile；请激活 Triton-Ascend 环境或显式传 --bishengir-compile"
        )
    else:
        dump_flag, help_text = detect_dump_flag(bishengir)
        result["dump_flag"] = dump_flag
        if not dump_flag:
            result["error"] = (
                f"编译器无可用 IR dump 选项；帮助输出摘要: {help_text[-500:]}"
            )

    if not result.get("error"):
        for kernel in dict.fromkeys(kernels):
            kernel, ir_input, source = resolve_kernel_input(ir_dump, kernel)
            item = {"input": ir_input, "input_source": source, "ok": False}
            result["kernels"][kernel] = item
            if not ir_input:
                item["error"] = "缺少实际编译输入及 ttadapter 回退文件"
                continue
            replay_specs = (
                ("off", False, f"{kernel}_last_pass.mlir"),
                ("mb", True, f"{kernel}_last_pass_mb.mlir"),
            )
            for label, enabled, filename in replay_specs:
                output = os.path.join(ir_dump, filename)
                if not args.force and reusable_output(output, ir_input, target):
                    item[label] = {
                        "ok": True,
                        "reused": True,
                        "output": os.path.abspath(output),
                        "full_output": os.path.abspath(output + ".full"),
                        "input_md5": file_md5(ir_input),
                    }
                    continue
                item[label] = replay_last_pass(
                    bishengir, ir_input, output, enabled, target, dump_flag
                )
            if not args.skip_pass_diff:
                diff_output = os.path.join(ir_dump, f"{kernel}_pass_diff.txt")
                if not args.force and reusable_output(
                    diff_output, ir_input, target, require_full=False
                ):
                    item["pass_diff"] = {
                        "ok": True,
                        "reused": True,
                        "output": os.path.abspath(diff_output),
                        "input_md5": file_md5(ir_input),
                    }
                else:
                    item["pass_diff"] = run_pass_diff(
                        ir_input, diff_output, bishengir, target
                    )
            item["ok"] = bool(
                item.get("off", {}).get("ok")
                and item.get("mb", {}).get("ok")
                and item.get("pass_diff", {}).get("ok", True)
            )
            print(
                f"[ir_replay] {kernel}: {'OK' if item['ok'] else 'FAIL'} input={source}",
                flush=True,
            )
        result["ok"] = all(item["ok"] for item in result["kernels"].values())

    output_json = (
        os.path.abspath(args.json)
        if args.json
        else os.path.join(ir_dump, "ir_replay.json")
    )
    with open(output_json, "w", encoding="utf-8") as fh:
        json.dump(result, fh, ensure_ascii=False, indent=2)
    print(f"[ir_replay] status: {output_json}", flush=True)
    if result.get("error"):
        print(f"[ir_replay] ERROR: {result['error']}", file=sys.stderr)
        return 2
    return 0 if result["ok"] else 1


def detect_soc_main():
    ap = argparse.ArgumentParser(
        prog="profiling.py collect soc",
        description="探测 SOC 型号（优先 --soc，其次环境变量 SOC_VERSION，最后 torch_npu）",
    )
    ap.add_argument(
        "--soc", default=None, help="显式指定 SOC 规范名（优先于环境变量与自动探测）"
    )
    a = ap.parse_args()
    soc = a.soc or os.environ.get("SOC_VERSION") or detect()
    if not soc:
        print(
            "[detect_soc] 无法确定 SOC 型号（torch_npu 不可用或返回非法值）——"
            "请显式设置 SOC_VERSION 环境变量或传 --soc",
            file=sys.stderr,
        )
        return 1
    print(soc)
    return 0
