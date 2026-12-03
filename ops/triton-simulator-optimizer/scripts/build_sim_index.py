#!/usr/bin/env python3
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""组装 sim_index.json：真实 workload ↔ simulator 产物的总清单。

供 triton-simulator-optimizer「采集流程」步骤 6 使用：聚合 dispatch 矩阵、典型 case 选择记录、
每 kernel 采集目录的 collection_meta、capture verdict 与四类产物判据，产出按轮次分节的总清单。
清单即交付物——调用方（解析/诊断方）按 collections[] 做解析与跨轮/跨 kernel 对比。

用法:
    python3 build_sim_index.py --workdir <roundsN> [--tag roundN] [--soc <SOC_VERSION>]
                               [--matrix p] [--selection p] [--output sim_index.json]
    roundsN 缺省推导 roundN；legacy 目录缺省 sim 并警告。

产物结构:
    {"op", "impl", "task", "soc_version", "updated_at",
     "rounds": {"round1": {"summary": {...}, "collections": [ ... ]}, "round2": {...}}}
"""

import argparse
import datetime
import glob
import hashlib
import json
import os
import sys
from pathlib import Path

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from cann_env import FINGERPRINT_PREFIX, cann_version_tag  # noqa: E402


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def detect_cann_version() -> str:
    """CANN 版本指纹：与 collect.sh / dispatch_probe.py 同一实现（见 cann_env）。"""
    return cann_version_tag()


def _artifact_side(path: str):
    """从真实 OPPROF coreN.cubecore*/coreN.veccore* 路径识别核侧。"""
    import re

    for part in re.split(r"[/\\]", path):
        if re.search(r"(?:^|\.)cubecore\d+(?:_|$)", part):
            return "cube"
        if re.search(r"(?:^|\.)veccore\d+(?:_|$)", part):
            return "vector"
    return None


def find_artifacts(out_dir: str):
    """定位四类非空产物，并分别证明 Cube/Vector 两侧 CSV 齐全。

    返回值保持原有四元组，供旧调用方使用；逐侧信息由 find_per_side_csv 获取。
    无法识别核侧的旧/异常布局不会被算作任一侧，按失败安全处理。
    """
    found = {"instr": None, "code": None, "trace": None, "visualize": None}
    for root, _, files in os.walk(out_dir):
        for fn in sorted(files):
            p = os.path.join(root, fn)
            if os.path.getsize(p) == 0:
                continue
            if "_instr_exe" in fn and fn.endswith(".csv") and found["instr"] is None:
                found["instr"] = p
            if "_code_exe" in fn and fn.endswith(".csv") and found["code"] is None:
                found["code"] = p
            if fn == "trace.json" and found["trace"] is None:
                found["trace"] = p
            if fn == "visualize_data.bin" and found["visualize"] is None:
                found["visualize"] = p
    return found["instr"], found["code"], found["trace"], found["visualize"]


def find_per_side_csv(out_dir: str) -> dict:
    """逐侧采集产物；present=False 表示该侧根本没有核目录（纯 V/C 算子）。"""
    sides = {
        side: {"instr": None, "code": None, "present": False}
        for side in ("cube", "vector")
    }
    # present 只看核目录是否存在：纯 V/C 算子没有对侧目录，才是 absent
    for dirpath, _, _ in os.walk(out_dir):
        if "cubecore" in dirpath:
            sides["cube"]["present"] = True
        elif "veccore" in dirpath:
            sides["vector"]["present"] = True
    for root, dirs, files in os.walk(out_dir):
        for fn in sorted(files):
            if not fn.endswith(".csv") or (
                "_instr_exe" not in fn and "_code_exe" not in fn
            ):
                continue
            p = os.path.join(root, fn)
            if os.path.getsize(p) == 0:
                continue
            side = _artifact_side(p)
            if side is None:
                continue
            sides[side]["present"] = True
            kind = "instr" if "_instr_exe" in fn else "code"
            if sides[side][kind] is None:
                sides[side][kind] = p
    return {
        side: {
            **paths,
            "complete": bool(paths["instr"] and paths["code"]),
        }
        for side, paths in sides.items()
    }


def load_json(path):
    if path and os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return None


def capture_complete(cap) -> bool:
    """完整采集采用 fail-closed：显式中断、缺 DONE 或矛盾状态均不可交接。"""
    if not isinstance(cap, dict) or cap.get("verdict") != "complete":
        return False
    if cap.get("mode") == "partial":
        return False
    if "partial" in cap and cap.get("partial") is not False:
        return False
    # 即使其它字段声称 complete，显式否定信号也优先；字段存在但值非法同样不放行。
    if "done_seen" in cap and cap.get("done_seen") is not True:
        return False
    if "window_interrupted" in cap and cap.get("window_interrupted") is not False:
        return False
    if "hard_cap_hit" in cap and cap.get("hard_cap_hit") is not False:
        return False
    if cap.get("failure_reason") not in (None, ""):
        return False
    if "artifacts_complete" in cap or "execution_complete" in cap:
        return (
            cap.get("artifacts_complete") is True
            and cap.get("execution_complete") is True
        )
    return cap.get("mode") == "full"


def capture_side_csv_complete(cap) -> bool:
    """存在的侧必须完整；absent 侧（纯 V/C 算子）不算缺失。"""
    if not isinstance(cap, dict) or "per_side_csv" not in cap:
        return True
    sides = cap.get("per_side_csv")
    if not isinstance(sides, dict):
        return False
    present = 0
    for side in ("cube", "vector"):
        entry = sides.get(side)
        if not isinstance(entry, dict):
            return False
        if entry.get("present") is False:
            continue
        present += 1
        if entry.get("complete") is not True:
            return False
    return present > 0


def _valid_disk_source(source, dispatch_path, kernel) -> list[str]:
    """disk-only 记录必须能从采集时 meta 恢复标准 workload/dispatch 映射。"""
    errors = []
    if not isinstance(source, dict):
        errors.append("collection_meta 缺少 source_workload")
        source = {}
    case_idx = source.get("case_idx")
    if not isinstance(case_idx, int) or isinstance(case_idx, bool) or case_idx < 1:
        errors.append("source case_idx 缺失或无效")
    workload = source.get("workload")
    if not isinstance(workload, dict) or not workload:
        errors.append("source workload 缺失或为空")
    elif (
        not isinstance(workload.get("total_numel"), int)
        or isinstance(workload.get("total_numel"), bool)
        or workload.get("total_numel") < 0
    ):
        errors.append("source workload.total_numel 缺失或无效")
    if (
        not isinstance(dispatch_path, list)
        or not dispatch_path
        or any(not isinstance(k, str) or not k for k in dispatch_path)
    ):
        errors.append("dispatch_path 缺失或无效")
    elif kernel not in dispatch_path:
        errors.append(f"dispatch_path 不含目标 kernel {kernel}")
    return errors


def resolve_round_tag(workdir: str, tag=None) -> str:
    """roundsN 目录默认使用 roundN；legacy 目录保留 sim 并显式告警。"""
    import re

    match = re.fullmatch(
        r"rounds([1-9][0-9]*)", os.path.basename(os.path.abspath(workdir))
    )
    if match:
        expected = f"round{match.group(1)}"
        if tag and tag != expected:
            raise ValueError(
                f"轮目录 {os.path.basename(workdir)} 与 tag {tag} 不一致，应为 {expected}"
            )
        return expected
    if tag:
        return tag
    print("[WARN] 非 roundsN 目录未显式传 --tag，沿用 legacy tag=sim", file=sys.stderr)
    return "sim"


def build_round(
    workdir: str, tag: str, matrix: dict, selection: dict, soc_version: str
) -> dict:
    kernels = selection.get("kernels", {}) if selection else {}
    collections = []

    def make_entry(kernel, rec):
        out_dir = os.path.join(workdir, f"{tag}__{kernel}")
        # 固化格式：采集日志归档于 log/ 子目录（log/<tag>__<kernel>.log）
        log = os.path.join(workdir, "log", f"{tag}__{kernel}.log")
        instr, code, trace, visualize = (
            find_artifacts(out_dir) if os.path.isdir(out_dir) else (None,) * 4
        )
        per_side = (
            find_per_side_csv(out_dir)
            if os.path.isdir(out_dir)
            else {
                side: {"instr": None, "code": None, "complete": False}
                for side in ("cube", "vector")
            }
        )
        side_csv_ok = bool(
            (per_side["cube"]["complete"] or per_side["vector"]["complete"])
        ) and all(
            per_side[side]["complete"]
            for side in ("cube", "vector")
            if per_side[side]["present"]
        )
        csv_ok = bool(instr and code) and side_csv_ok
        cap_path = os.path.join(out_dir, "capture_status.json")
        cap = load_json(cap_path) if os.path.exists(cap_path) else None

        spec_hash = None
        if rec is None:
            source = None
            dispatch_path = []
            sim_mode, verified, sim_workload = None, None, None
            driver = driver_shrunk = None
        else:
            source = rec.get("source")
            dispatch_path = rec.get("dispatch_path", [])
            shrunk = rec.get("shrunk")
            sim_mode = rec.get("active_driver")
            verified = shrunk.get("verified") if shrunk else None
            sim_workload = (
                shrunk.get("workload") if (shrunk and shrunk.get("verified")) else None
            )
            driver = rec.get("driver")
            driver_shrunk = rec.get("driver_shrunk")
            # 收缩规格语义指纹（跨轮对比性依据；复用同一 spec → 指纹相同 → 可比）。
            # 先从 selection 推导，随后被采集时点真值（collection_meta）覆盖
            shrunk = rec.get("shrunk") or {}
            spec_hash = shrunk.get("spec_hash")
            if spec_hash is None and shrunk.get("spec"):
                payload = json.dumps(
                    {
                        "case_idx": shrunk["spec"].get("case_idx"),
                        "overrides": shrunk["spec"].get("overrides"),
                    },
                    sort_keys=True,
                    ensure_ascii=False,
                )
                spec_hash = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
        meta_path = os.path.join(out_dir, "collection_meta.json")
        meta = load_json(meta_path) if os.path.exists(meta_path) else None
        provenance_errors = []
        if rec is None:
            raw_source = (meta or {}).get("source_workload")
            if isinstance(raw_source, dict) and "workload" in raw_source:
                source = dict(raw_source)
                source.setdefault(
                    "case_idx",
                    (meta or {}).get("source_case_idx", (meta or {}).get("case_idx")),
                )
            elif isinstance(raw_source, dict):
                source = {
                    "case_idx": (meta or {}).get(
                        "source_case_idx", (meta or {}).get("case_idx")
                    ),
                    "workload": raw_source,
                }
            dispatch_path = (meta or {}).get("dispatch_path")
            provenance_errors = _valid_disk_source(source, dispatch_path, kernel)
        # 采集时点真值优先：collection_meta 记录该次采集实际使用的驱动/规格，
        # 覆盖 selection 的当前状态（selection 可能已被后续轮次更新）
        if meta:
            if meta.get("sim_mode"):
                sim_mode = meta["sim_mode"]
            if meta.get("sim_mode") == "real":
                verified = None
                sim_workload = None  # 真实 case 原样，无收缩副本
                spec_hash = None  # 真实采集无收缩规格
            elif meta.get("sim_mode") == "shrunk":
                verified = meta.get("shrunk_verified")
                sim_workload = (
                    meta.get("shrunk_workload") if meta.get("shrunk_verified") else None
                )
                if "shrunk_spec_hash" in meta:
                    spec_hash = meta.get("shrunk_spec_hash")
                elif meta.get("shrunk_spec"):
                    # 早期轮次无 hash 键：从记录的 spec 内容补算（case_idx + overrides 语义指纹）
                    payload = json.dumps(
                        {
                            "case_idx": meta["shrunk_spec"].get("case_idx"),
                            "overrides": meta["shrunk_spec"].get("overrides"),
                        },
                        sort_keys=True,
                        ensure_ascii=False,
                    )
                    spec_hash = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
        complete = bool(
            instr
            and code
            and trace
            and visualize
            and side_csv_ok
            and capture_complete(cap)
            and capture_side_csv_complete(cap)
        )
        if rec is not None and rec.get("status") == "untriggered":
            status = "not_triggered"
        elif complete and not provenance_errors:
            status = "collected"
        else:
            status = "failed" if os.path.isdir(out_dir) else "pending"
        capture = (
            {
                "mode": cap.get("mode"),
                "verdict": cap.get("verdict"),
                "partial": bool(cap.get("partial", cap.get("mode") == "partial")),
                "timeout_sec": cap.get("timeout_sec"),
                "cann_version": cap.get("cann_version"),
            }
            if cap
            else None
        )
        # 可选字段只在源状态中存在时透传，避免把旧格式变成“字段存在但为 null”的新格式。
        if cap:
            for field in (
                "strategy",
                "window_interrupted",
                "done_seen",
                "artifacts_complete",
                "execution_complete",
                "failure_reason",
                "parse_wait",
                "parse_wait_seconds",
                "per_side_csv",
                "marker_seen",
                "marker_wait_seconds",
                "window_elapsed_seconds",
                "window_trigger",
                "hard_cap_hit",
                "soc_version",
            ):
                if field in cap:
                    capture[field] = cap[field]

        entry = {
            "kernel": kernel,
            "status": status,
            "dispatch_path": dispatch_path,
            "source_workload": source,
            "sim_workload": {
                "mode": sim_mode,
                "verified": verified,
                "workload": sim_workload,
            },
            "capture": capture,
            "shrink_spec_hash": spec_hash,
            "driver": driver,
            "driver_shrunk": driver_shrunk,
            "artifacts": {
                "out_dir": f"{tag}__{kernel}" if os.path.isdir(out_dir) else None,
                "log": os.path.relpath(log, workdir).replace(os.sep, "/")
                if os.path.exists(log)
                else None,
                "instr_csv": os.path.relpath(instr, workdir).replace(os.sep, "/")
                if instr
                else None,
                "code_csv": os.path.relpath(code, workdir).replace(os.sep, "/")
                if code
                else None,
                "trace_json": os.path.relpath(trace, workdir).replace(os.sep, "/")
                if trace
                else None,
                "visualize_data": os.path.relpath(visualize, workdir).replace(
                    os.sep, "/"
                )
                if visualize
                else None,
                "capture_status": os.path.relpath(cap_path, workdir).replace(
                    os.sep, "/"
                )
                if cap
                else None,
                "csv_ok": csv_ok,
                "per_side_csv": {
                    side: {
                        "instr_csv": (
                            os.path.relpath(per_side[side]["instr"], workdir).replace(
                                os.sep, "/"
                            )
                            if per_side[side]["instr"]
                            else None
                        ),
                        "code_csv": (
                            os.path.relpath(per_side[side]["code"], workdir).replace(
                                os.sep, "/"
                            )
                            if per_side[side]["code"]
                            else None
                        ),
                        "present": per_side[side]["present"],
                        "complete": per_side[side]["complete"],
                    }
                    for side in ("cube", "vector")
                },
                "collection_meta": meta,
            },
        }
        if provenance_errors:
            entry["provenance_errors"] = provenance_errors
        return entry

    for kernel, rec in kernels.items():
        collections.append(make_entry(kernel, rec))

    # 磁盘上有采集目录但不在 selection 中的 kernel（如手工 collect）也纳入清单；
    # 但无 collection_meta 且不在 selection 的目录视为历史遗留（如旧会话的 mini 几何产物），
    # 跳过并记录，避免污染本轮清单
    known = set(kernels.keys())
    skipped_disk = []
    for d in sorted(glob.glob(os.path.join(workdir, f"{tag}__*"))):
        if not os.path.isdir(d):
            continue
        kernel = os.path.basename(d)[len(tag) + 2:]  # fmt: skip
        if not kernel or kernel in known:
            continue
        if os.path.exists(os.path.join(d, "collection_meta.json")):
            collections.append(make_entry(kernel, None))
        else:
            skipped_disk.append(os.path.basename(d))

    if not collections and skipped_disk:
        print(
            f"[WARN] 本轮清单为空：磁盘上有 {len(skipped_disk)} 个采集目录缺少 "
            "collection_meta.json，未纳入 sim_index"
            "（collect.sh 需带 --meta 才能进入清单）: " + ", ".join(skipped_disk[:5]),
            file=sys.stderr,
        )

    collected = sum(1 for c in collections if c["status"] == "collected")
    failed = sum(1 for c in collections if c["status"] == "failed")
    not_triggered = sum(1 for c in collections if c["status"] == "not_triggered")
    pending = sum(1 for c in collections if c["status"] == "pending")
    partial = sum(1 for c in collections if (c.get("capture") or {}).get("partial"))
    round_out = {
        "summary": {
            "kernels_total": len(collections),
            "collected": collected,
            "failed": failed,
            "not_triggered": not_triggered,
            "pending": pending,
            "partial_capture": partial,
        },
        "soc_version": soc_version,
        "collections": collections,
    }
    if skipped_disk:
        round_out["skipped_disk_dirs"] = skipped_disk
    # 环境指纹（跨轮对比性依据）：优先选择记录，其次 matrix.probe_env；
    # CANN 优先采用采集时 capture，SOC 采用本轮采集参数。
    probe_env = (matrix or {}).get("probe_env") or {}
    round_out["env"] = {
        "impl_sha256": (selection or {}).get("impl_sha256")
        or probe_env.get("impl_sha256"),
        "task_sha256": (selection or {}).get("task_sha256")
        or probe_env.get("task_sha256"),
        "task_json_sha256": (
            (selection or {}).get("task_json_sha256")
            or probe_env.get("task_json_sha256")
        ),
        "cann_version": next(
            (
                c["capture"]["cann_version"]
                for c in collections
                if (c.get("capture") or {}).get("cann_version")
            ),
            probe_env.get("cann_version") or detect_cann_version(),
        ),
        "soc_version": (
            soc_version
            or (matrix or {}).get("soc_version")
            or probe_env.get("soc_version")
        ),
    }
    return round_out


def _env_fingerprint_error(field, value):
    """required 环境指纹必须存在且可识别；单 case JSON 哨兵是合法值。"""
    import re

    if field.endswith("_sha256"):
        if field == "task_json_sha256" and value == "not-applicable":
            return None
        if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
            return "缺失或无效"
        return None
    if (
        not isinstance(value, str)
        or not value.strip()
        or value.strip().lower() == "unknown"
    ):
        return "缺失或未知"
    if field == "cann_version" and not re.fullmatch(
        re.escape(FINGERPRINT_PREFIX) + r"[0-9a-f]{64}", value
    ):
        return "缺少安装元数据指纹（旧目录名指纹不可复用）"
    return None


def compute_comparability(index: dict):
    """跨轮对比要求完整环境指纹、仿真模式和 shrunk spec 均可比。

    返回 {kernel: {rounds, comparable, reasons}}；不足两轮时返回 None。
    real 的 shrink_spec_hash=None 合法；缺失/unknown 不再以 None==None 误判可比。
    """
    rounds = index.get("rounds", {})
    if len(rounds) < 2:
        return None
    by_kernel = {}
    for tag, rnd in rounds.items():
        for c in rnd.get("collections", []):
            if c.get("status") != "collected":
                continue
            by_kernel.setdefault(c["kernel"], []).append((tag, c))

    def environment(tag):
        rnd = rounds[tag]
        env = dict(rnd.get("env") or {})
        if not env.get("soc_version"):
            env["soc_version"] = rnd.get("soc_version")
        return env

    out = {}
    for k, entries in by_kernel.items():
        if len(entries) < 2:
            continue
        reasons = []
        base_tag, base = entries[0]
        base_env = environment(base_tag)
        base_mode = (base.get("sim_workload") or {}).get("mode")
        for tag, c in entries[1:]:
            env = environment(tag)
            for field in (
                "impl_sha256",
                "task_sha256",
                "task_json_sha256",
                "cann_version",
                "soc_version",
            ):
                base_value, value = base_env.get(field), env.get(field)
                base_error = _env_fingerprint_error(field, base_value)
                value_error = _env_fingerprint_error(field, value)
                if base_error:
                    reasons.append(f"{field} {base_error}（{base_tag}）")
                if value_error:
                    reasons.append(f"{field} {value_error}（{tag}）")
                if not base_error and not value_error and base_value != value:
                    reasons.append(f"{field} 不一致（{base_tag} vs {tag}）")

            mode = (c.get("sim_workload") or {}).get("mode")
            for entry_tag, entry_mode, entry in (
                (base_tag, base_mode, base),
                (tag, mode, c),
            ):
                spec = entry.get("shrink_spec_hash")
                if entry_mode not in {"real", "shrunk"}:
                    reasons.append(f"仿真模式缺失或未知（{entry_tag}）")
                elif entry_mode == "shrunk" and not spec:
                    reasons.append(f"shrunk_spec_hash 缺失（{entry_tag}）")
                elif entry_mode == "real" and spec not in (None, ""):
                    reasons.append(f"real 采集含异常 shrink_spec_hash（{entry_tag}）")
            if base_mode in {"real", "shrunk"} and mode in {"real", "shrunk"}:
                if base_mode != mode:
                    reasons.append(f"仿真模式不一致（{base_tag} vs {tag}）")
                elif mode == "shrunk" and (
                    base.get("shrink_spec_hash")
                    and c.get("shrink_spec_hash")
                    and base.get("shrink_spec_hash") != c.get("shrink_spec_hash")
                ):
                    reasons.append(f"shrink_spec_hash 不一致（{base_tag} vs {tag}）")
        out[k] = {
            "rounds": [t for t, _ in entries],
            "comparable": not reasons,
            "reasons": reasons,
        }
    return out or None


def main() -> int:
    p = argparse.ArgumentParser(
        description="组装 sim_index.json（workload ↔ simulator 产物总清单）"
    )
    p.add_argument("--workdir", required=True, help="采集工作目录")
    p.add_argument(
        "--tag",
        default=None,
        help="本轮采集标记（roundsN 缺省推导 roundN；legacy 缺省 sim）",
    )
    p.add_argument(
        "--matrix",
        default=None,
        help="sim_dispatch_matrix.json（缺省取 <workdir>/ 下默认名）",
    )
    p.add_argument(
        "--selection",
        default=None,
        help="sim_selection.json（缺省取 <workdir>/ 下默认名）",
    )
    p.add_argument(
        "--output", default=None, help="清单输出路径（缺省 <workdir>/sim_index.json）"
    )
    p.add_argument(
        "--soc",
        default=os.environ.get("SOC_VERSION", ""),
        help="仿真芯片（缺省取环境变量）",
    )
    args = p.parse_args()

    workdir = os.path.abspath(args.workdir)
    try:
        tag = resolve_round_tag(workdir, args.tag)
    except ValueError as e:
        p.error(str(e))
    matrix_path = args.matrix or os.path.join(workdir, "sim_dispatch_matrix.json")
    selection_path = args.selection or os.path.join(workdir, "sim_selection.json")
    output_path = args.output or os.path.join(workdir, "sim_index.json")

    matrix = load_json(matrix_path)
    selection = load_json(selection_path)

    index = load_json(output_path) or {
        "op": (selection or matrix or {}).get("op"),
        "impl": (selection or {}).get("impl") or (matrix or {}).get("impl"),
        "task": (selection or {}).get("task") or (matrix or {}).get("task"),
    }
    index.setdefault("rounds", {})
    index["rounds"][tag] = build_round(workdir, tag, matrix, selection, args.soc)
    index["updated_at"] = datetime.datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
    # 跨轮对比强制校验 impl/task/同名 JSON/CANN/SOC、仿真模式与 shrink spec；
    # 必需指纹缺失、unknown 或不一致均不可比。
    comp = compute_comparability(index)
    if comp is not None:
        index["comparability"] = comp
        for k, v in comp.items():
            if not v["comparable"]:
                print(
                    f"[WARN] {k}: 跨轮数据不可比（{'；'.join(v['reasons'])}）",
                    file=sys.stderr,
                )

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(index, f, ensure_ascii=False, indent=2)
        f.write("\n")

    r = index["rounds"][tag]["summary"]
    print(
        f"[完成] sim_index.json 已更新（tag={tag}）: "
        f"collected={r['collected']} failed={r['failed']} "
        f"not_triggered={r['not_triggered']} pending={r['pending']} → {output_path}"
    )
    # 采集未完成（存在 failed/pending/not_triggered 之外的缺口）不算失败——清单如实记录状态
    return 0


if __name__ == "__main__":
    sys.exit(main())
