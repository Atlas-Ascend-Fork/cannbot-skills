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
"""报告与采集产物归档校验。"""

import argparse
import glob
import hashlib
import json
import os
import re
import sys

# ===== check_archive =====
"""迭代归档规范校验器（triton-simulator-optimizer skill §5.1 的执行器，skill 自包含）。

用法: python3 <skill>/scripts/profiling.py archive check <算子工作目录>
      python3 <skill>/scripts/profiling.py archive import-simulator <算子工作目录> \
          output/opt_iter_N --round roundN [--copy]
退出码: 0=通过; 1=存在违规
规则: profiling 轮次须含 log/manifest/profiling 报告与指纹链；普通 collections 查目录存在性，
Simulator collections 另查整轮清单、路径边界、软链、capture、四类产物和代码 SHA-256。
manifest 含 "profiling_flow": false 的迭代仅查基础文件与 collections。
本脚本不依赖编排层任何文件——由 skill 在归档步骤末尾自动调用。
"""

# §5 模板固定顶层节集——报告节结构照模板，禁止发明。
# 判据：顶层号 ∈ TOP_SECS 且无字母后缀 → 放行（含层级子节 4.1/1.2/2.5.1）；
# 字母后缀伪节号（4.5b/2.5b，冒充模板节的兄弟号）与未知顶层号（9.x）拦截。
TOP_SECS = {"1", "2", "3", "4", "5", "6", "7"}

# 主报告（总表结构）固定七节
MAIN_SECS = (
    "## 1. 分析对象与环境",
    "## 2. 数据采集清单",
    "## 3. 总表",
    "## 4. 根因清单",
    "## 5. 优化建议",
    "## 6. 循环状态",
    "## 7. 证据附录",
)
# 子报告 A：双流水报告（空泡维度）固定节
DUAL_PIPELINE_SECS = ("一、收敛判定", "二、未掩盖根因", "三、不可实现项")
# 子报告 B：草图分析报告（冗余 + 峰值缺口）固定节
SKETCH_ANALYSIS_SECS = ("一、搬运", "二、计算", "三、流水线汇总", "四、峰值缺口对拍")
# 总表免责声明星标——pipe 占比仅供参考，不构成归因依据
REFONLY_MARK = "仅供参考"


def report_kind(path):
    """按文件名判定报告类型：main / dual_pipeline / sketch_analysis / resource_audit(legacy)。"""
    base = os.path.basename(path)
    if base == "dual_pipeline_report.md":
        return "dual_pipeline"
    if base == "sketch_analysis_report.md":
        return "sketch_analysis"
    if base == "resource_audit_report.md":
        return "resource_audit"
    return "main"


def section(txt, head, stops):
    """提取 head 节至下一个 stops 标题之间的正文（用于节内容级校验）。"""
    i = txt.find(head)
    if i < 0:
        return ""
    rest = txt[i + len(head):]  # fmt: skip
    cut = len(rest)
    for s in stops:
        j = rest.find(s)
        if j >= 0:
            cut = min(cut, j)
    return rest[:cut]


def md5(p):
    with open(p, "rb") as f:
        return hashlib.md5(f.read(), usedforsecurity=False).hexdigest()[:10]


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _inside(root, path):
    try:
        return os.path.commonpath(
            [os.path.abspath(root), os.path.abspath(path)]
        ) == os.path.abspath(root)
    except ValueError:
        return False


def _safe_path(root, relative, label, allow_registered_symlink=False):
    """清单路径只能引用 root 内部；登记的 Simulator 软链另行核验真实目标。"""
    if (
        not isinstance(relative, str)
        or not relative
        or os.path.isabs(relative)
        or re.match(r"^[A-Za-z]:[\\/]", relative)
    ):
        raise ValueError(f"{label} 必须是 root 内的相对路径: {relative!r}")
    normalized = os.path.normpath(relative)
    if normalized == "." or normalized == ".." or normalized.startswith(f"..{os.sep}"):
        raise ValueError(f"{label} 路径越界: {relative}")
    path = os.path.abspath(os.path.join(root, normalized))
    if not _inside(root, path) or (
        not allow_registered_symlink
        and not _inside(os.path.realpath(root), os.path.realpath(path))
    ):
        raise ValueError(f"{label} 路径越界: {relative}")
    return path


def _iteration_code(iter_dir):
    for name in ("optimized_code.py", "code.py", "generated_code.py"):
        path = os.path.join(iter_dir, name)
        if os.path.isfile(path):
            return path
    return None


def _artifact_file(round_dir, out_dir, relative, label, errors, nonempty=True):
    try:
        path = _safe_path(round_dir, relative, label)
        if not os.path.isfile(path):
            errors.append(f"{label} 缺失: {relative}")
        elif nonempty and os.path.getsize(path) == 0:
            errors.append(f"{label} 为空: {relative}")
        elif not _inside(os.path.realpath(out_dir), os.path.realpath(path)):
            errors.append(f"{label} 不在本 collection 目录内: {relative}")
    except ValueError as e:
        errors.append(str(e))


def _capture_per_side_complete(capture):
    """存在的侧必须完整；absent 侧（纯 V/C 算子）不算缺失。"""
    if not isinstance(capture, dict) or "per_side_csv" not in capture:
        return True  # 旧格式：逐侧完整性由磁盘产物检查兜底
    per_side = capture.get("per_side_csv")
    if not isinstance(per_side, dict):
        return False
    present = 0
    for side in ("cube", "vector"):
        entry = per_side.get(side)
        if not isinstance(entry, dict):
            return False
        if entry.get("present") is False:
            continue
        present += 1
        if entry.get("complete") is not True:
            return False
    return present > 0


def _capture_complete(capture):
    """完整采集采用 fail-closed：显式中断、缺 DONE 或矛盾状态均不可交接。"""
    if not isinstance(capture, dict) or capture.get("verdict") != "complete":
        return False
    if capture.get("mode") == "partial":
        return False
    if "partial" in capture and capture.get("partial") is not False:
        return False
    # 即使其它字段声称 complete，显式否定信号也优先；字段存在但值非法同样不放行。
    if "done_seen" in capture and capture.get("done_seen") is not True:
        return False
    if (
        "window_interrupted" in capture
        and capture.get("window_interrupted") is not False
    ):
        return False
    if "hard_cap_hit" in capture and capture.get("hard_cap_hit") is not False:
        return False
    if capture.get("failure_reason") not in (None, ""):
        return False
    if not _capture_per_side_complete(capture):
        return False
    if "artifacts_complete" in capture or "execution_complete" in capture:
        # 两个完整性断言必须同时为 true；done_seen/window_interrupted 已在上方交叉核验。
        return (
            capture.get("artifacts_complete") is True
            and capture.get("execution_complete") is True
        )
    return capture.get("mode") == "full"


def validate_simulator_round(round_dir, tag, code_file=None):
    """验证整轮清单、采集完整性及当前代码指纹，返回 (errors, round_data)。"""
    errors = []
    if not os.path.isdir(round_dir):
        return [f"Simulator 轮目录缺失: {round_dir}"], None
    index_path = os.path.join(round_dir, "sim_index.json")
    try:
        with open(index_path, encoding="utf-8") as f:
            index = json.load(f)
        round_data = index["rounds"][tag]
        collections = round_data["collections"]
        if not isinstance(collections, list):
            raise TypeError("collections 不是数组")
    except (OSError, ValueError, KeyError, TypeError) as e:
        return [f"{tag}: sim_index.json 缺少对应轮次或格式无效: {e}"], None

    env = round_data.get("env") or {}
    if not isinstance(env, dict):
        errors.append(f"{tag}: env 必须是对象")
        env = {}
    impl_sha256 = env.get("impl_sha256")
    if not isinstance(impl_sha256, str) or not re.fullmatch(
        r"[0-9a-f]{64}", impl_sha256
    ):
        errors.append(f"{tag}: env.impl_sha256 缺失或格式无效")
    if code_file and impl_sha256 and sha256_file(code_file) != impl_sha256:
        errors.append(f"{tag}: Simulator impl_sha256 与本轮归档代码 SHA-256 不一致")

    seen = set()
    collected_count = 0
    for pos, collection in enumerate(collections):
        label = f"{tag}/collections[{pos}]"
        if not isinstance(collection, dict):
            errors.append(f"{label}: 不是对象")
            continue
        kernel = collection.get("kernel")
        status = collection.get("status")
        if status in {"failed", "pending"}:
            errors.append(f"{label}({kernel}): status={status}，禁止交接")
        elif status not in {"collected", "not_triggered"}:
            errors.append(f"{label}({kernel}): 未知 status={status!r}")
        if status != "collected":
            continue
        collected_count += 1
        if not isinstance(kernel, str) or not kernel or kernel in seen:
            errors.append(f"{label}: collected kernel 缺失或重复: {kernel!r}")
            continue
        seen.add(kernel)
        label = f"{tag}/{kernel}"
        artifacts = collection.get("artifacts") or {}
        if not isinstance(artifacts, dict):
            errors.append(f"{label}: artifacts 必须是对象")
            continue
        expected_out = f"{tag}__{kernel}"
        if artifacts.get("out_dir") != expected_out:
            errors.append(f"{label}: artifacts.out_dir 应为 {expected_out}")
            continue
        try:
            out_dir = _safe_path(round_dir, expected_out, f"{label}.out_dir")
        except ValueError as e:
            errors.append(str(e))
            continue
        if not os.path.isdir(out_dir):
            errors.append(f"{label}: 采集目录缺失 {expected_out}")
            continue
        capture = collection.get("capture") or {}
        if not _capture_complete(capture):
            errors.append(
                f"{label}: capture 未同时证明产物完整与执行完整，或是 partial 采集"
            )
        capture_rel = f"{expected_out}/capture_status.json"
        if artifacts.get("capture_status") != capture_rel:
            errors.append(f"{label}: artifacts.capture_status 应为 {capture_rel}")
        _artifact_file(
            round_dir, out_dir, capture_rel, f"{label}.capture_status", errors
        )
        try:
            with open(os.path.join(round_dir, capture_rel), encoding="utf-8") as f:
                actual_capture = json.load(f)
            if not _capture_complete(actual_capture):
                errors.append(
                    f"{label}: 磁盘 capture_status.json 未同时证明产物完整与执行完整，或是 partial 采集"
                )
        except (OSError, ValueError) as e:
            errors.append(f"{label}: capture_status.json 解析失败: {e}")
        # 双侧 CSV 是 collected 的必备证据；旧清单缺 per_side_csv 时失败安全，不能只看兼容展示字段。
        per_side = artifacts.get("per_side_csv")
        if not isinstance(per_side, dict):
            errors.append(f"{label}: artifacts.per_side_csv 缺失或不是对象")
        else:
            for side in ("cube", "vector"):
                side_data = per_side.get(side)
                side_label = f"{label}.per_side_csv.{side}"
                if not isinstance(side_data, dict):
                    errors.append(f"{side_label} 缺失或不是对象")
                    continue
                if side_data.get("complete") is not True:
                    errors.append(f"{side_label}.complete 必须为 true")
                for field in ("instr_csv", "code_csv"):
                    _artifact_file(
                        round_dir,
                        out_dir,
                        side_data.get(field),
                        f"{side_label}.{field}",
                        errors,
                    )
        for field in ("instr_csv", "code_csv", "trace_json", "visualize_data"):
            _artifact_file(
                round_dir, out_dir, artifacts.get(field), f"{label}.{field}", errors
            )
        expected_log = f"log/{expected_out}.log"
        if artifacts.get("log") != expected_log:
            errors.append(f"{label}: artifacts.log 应为 {expected_log}")
        try:
            log_path = _safe_path(round_dir, expected_log, f"{label}.log")
            if not os.path.isfile(log_path):
                errors.append(f"{label}: 采集日志缺失 {expected_log}")
        except ValueError as e:
            errors.append(str(e))
    if not collected_count:
        errors.append(f"{tag}: 没有 collected collection，空轮禁止交接")
    return errors, round_data


def _simulator_entry(iter_dir, tag, link_mode, impl_sha256, code_md5):
    number = tag[len("round"):]  # fmt: skip
    round_dir = f"rounds{number}"
    path = f"profiling/collections/simulator/{round_dir}"
    return {
        "kind": "simulator",
        "round": tag,
        "path": path,
        "source_path": f"simulator/{round_dir}",
        "sim_index": f"{path}/sim_index.json",
        "link_mode": link_mode,
        "impl_sha256": impl_sha256,
        "code_state_md5": code_md5,
    }


def validate_simulator_collection(workdir, iter_dir, entry, code_file):
    """archive check 的 Simulator 登记项强校验；copy 模式允许脱离源目录自包含。"""
    errors = []
    tag = entry.get("round", "?")
    if not isinstance(tag, str) or not re.fullmatch(r"round[1-9][0-9]*", tag):
        return [f"Simulator collection round 无效: {tag!r}"]
    expected = _simulator_entry(
        iter_dir,
        tag,
        entry.get("link_mode"),
        entry.get("impl_sha256"),
        entry.get("code_state_md5"),
    )
    for field in ("kind", "path", "source_path", "sim_index", "link_mode"):
        if entry.get(field) != expected[field]:
            errors.append(
                f"{tag}: collections.{field} 应为 {expected[field]!r}，实际 {entry.get(field)!r}"
            )
    if entry.get("link_mode") not in {"link", "copy"}:
        errors.append(f"{tag}: link_mode 必须为 link 或 copy")
        return errors
    try:
        collection_dir = _safe_path(
            iter_dir,
            entry.get("path"),
            f"{tag}.path",
            allow_registered_symlink=entry["link_mode"] == "link",
        )
        if not os.path.isdir(collection_dir):
            errors.append(
                f"{tag}: Simulator 采集目录缺失或软链断裂 {entry.get('path')}"
            )
            return errors
        if entry["link_mode"] == "link":
            source_dir = _safe_path(
                workdir, entry.get("source_path"), f"{tag}.source_path"
            )
            if not os.path.islink(collection_dir):
                errors.append(f"{tag}: link_mode=link 但目标不是软链")
            elif os.path.realpath(collection_dir) != os.path.realpath(source_dir):
                errors.append(f"{tag}: 软链目标与 source_path 不一致")
        elif os.path.islink(collection_dir):
            errors.append(f"{tag}: link_mode=copy 但目标是软链")
    except ValueError as e:
        errors.append(str(e))
        return errors
    round_errors, round_data = validate_simulator_round(collection_dir, tag, code_file)
    errors.extend(round_errors)
    if round_data:
        actual_sha = (round_data.get("env") or {}).get("impl_sha256")
        if entry.get("impl_sha256") != actual_sha:
            errors.append(f"{tag}: collections.impl_sha256 与 sim_index.json 不一致")
    if code_file and entry.get("code_state_md5") != md5(code_file):
        errors.append(f"{tag}: collections.code_state_md5 与本轮代码不一致")
    return errors


def import_simulator_main():
    """整轮导入 Simulator 产物并登记 manifest；默认相对软链，--copy 为自包含副本。"""
    ap = argparse.ArgumentParser(description=import_simulator_main.__doc__)
    ap.add_argument("workdir", help="算子工作目录")
    ap.add_argument("iter_dir", help="output/opt_iter_N（也兼容 output/iter_N）")
    ap.add_argument(
        "--round", required=True, help="Simulator 轮次 roundN，对应 simulator/roundsN"
    )
    ap.add_argument(
        "--copy", action="store_true", help="复制整轮产物；默认创建相对软链"
    )
    args = ap.parse_args()
    workdir = os.path.abspath(args.workdir)
    iter_dir = os.path.abspath(
        args.iter_dir
        if os.path.isabs(args.iter_dir)
        else os.path.join(workdir, args.iter_dir)
    )
    link_mode = "copy" if args.copy else "link"
    try:
        if not re.fullmatch(r"round[1-9][0-9]*", args.round):
            raise ValueError("--round 必须为 roundN（N 为正整数）")
        if (
            not _inside(os.path.join(workdir, "output"), iter_dir)
            or os.path.dirname(iter_dir) != os.path.join(workdir, "output")
            or not re.fullmatch(
                r"(?:opt_)?iter_[1-9][0-9]*", os.path.basename(iter_dir)
            )
        ):
            raise ValueError(
                "iter_dir 必须直接位于 <workdir>/output/ 下且命名为 opt_iter_N 或 iter_N"
            )
        if not os.path.isdir(iter_dir):
            raise ValueError(f"迭代目录不存在: {iter_dir}")
        manifest_path = os.path.join(iter_dir, "manifest.json")
        with open(manifest_path, encoding="utf-8") as f:
            manifest = json.load(f)
        if not isinstance(manifest, dict):
            raise ValueError("manifest.json 顶层必须是对象")
        code_file = _iteration_code(iter_dir)
        if not code_file:
            raise ValueError(
                "迭代目录缺 optimized_code.py / code.py / generated_code.py"
            )
        code = manifest.get("code") or {}
        if not isinstance(code, dict) or not code.get("md5"):
            raise ValueError("manifest.code.md5 缺失")
        if code["md5"] != md5(code_file):
            raise ValueError("manifest.code.md5 与本轮代码不一致")
        number = args.round[len("round"):]  # fmt: skip
        source_dir = os.path.join(workdir, "simulator", f"rounds{number}")
        errors, round_data = validate_simulator_round(source_dir, args.round, code_file)
        if errors:
            for error in errors:
                print("ERROR:", error)
            return 1
        impl_sha256 = round_data["env"]["impl_sha256"]
        entry = _simulator_entry(
            iter_dir, args.round, link_mode, impl_sha256, md5(code_file)
        )
        collections = manifest.setdefault("collections", [])
        if not isinstance(collections, list) or any(
            not isinstance(c, dict) for c in collections
        ):
            raise ValueError("manifest.collections 必须是对象数组")
        matches = [
            c
            for c in collections
            if c.get("kind") == "simulator" and c.get("round") == args.round
        ]
        if len(matches) > 1:
            raise ValueError(f"manifest 中 {args.round} 登记重复")
        previous = matches[0] if matches else None
        if any(
            c.get("path") == entry["path"] and c is not previous for c in collections
        ):
            raise ValueError(f"目标路径已被其他 collection 登记: {entry['path']}")
        if previous and previous.get("path") != entry["path"]:
            raise ValueError(
                f"已有 {args.round} 登记路径不一致: {previous.get('path')}"
            )
        if previous and previous.get("link_mode") != link_mode:
            raise ValueError(
                "已有登记的 link_mode 不同；请先人工清理旧交接，禁止自动覆盖"
            )
        destination = os.path.join(iter_dir, *entry["path"].split("/"))
        created = False
        if os.path.lexists(destination):
            if not previous:
                raise ValueError(f"目标已存在但未登记，禁止自动覆盖: {destination}")
        else:
            os.makedirs(os.path.dirname(destination), exist_ok=True)
            temporary = f"{destination}.importing-{os.getpid()}"
            if os.path.lexists(temporary):
                raise ValueError(f"临时交接路径已存在: {temporary}")
            try:
                if args.copy:
                    import shutil

                    shutil.copytree(source_dir, temporary)
                else:
                    relative_source = os.path.relpath(
                        source_dir, os.path.dirname(destination)
                    )
                    os.symlink(relative_source, temporary, target_is_directory=True)
                os.replace(temporary, destination)
                created = True
                if not args.copy:
                    # 软链交接也要立刻校验链接目标：悬空链或指向 workdir 外一律中止
                    target = os.path.realpath(destination)
                    if not os.path.exists(target):
                        raise ValueError(
                            f"软链目标不存在（悬空链），拒绝登记: {destination} -> {target}"
                        )
                    if not _inside(os.path.realpath(workdir), target):
                        raise ValueError(
                            f"软链目标越出 workdir 边界，拒绝登记: {destination} -> {target}"
                        )
            finally:
                if os.path.lexists(temporary):
                    if os.path.islink(temporary) or os.path.isfile(temporary):
                        os.unlink(temporary)
                    else:
                        import shutil

                        shutil.rmtree(temporary)
        errors, _ = validate_simulator_round(destination, args.round, code_file)
        if errors:
            if created:
                if os.path.islink(destination):
                    os.unlink(destination)
                else:
                    import shutil

                    shutil.rmtree(destination)
            for error in errors:
                print("ERROR:", error)
            return 1
        if previous:
            previous.update(entry)
        else:
            collections.append(entry)
        temporary_manifest = f"{manifest_path}.tmp"
        with open(temporary_manifest, "w", encoding="utf-8") as f:
            json.dump(manifest, f, ensure_ascii=False, indent=2)
            f.write("\n")
        os.replace(temporary_manifest, manifest_path)
        print(
            json.dumps(
                {
                    "status": "ok",
                    "round": args.round,
                    "path": entry["path"],
                    "link_mode": link_mode,
                    "impl_sha256": impl_sha256,
                },
                ensure_ascii=False,
            )
        )
        return 0
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as e:
        print(f"ERROR: Simulator 交接失败: {e}", file=sys.stderr)
        return 1


PROFILING_REQUIRED_FIELDS = (
    "iter",
    "code",
    "verify",
    "benchmark",
    "geomean",
    "verdict",
    "profiling_flow",
    "analysis_target",
    "profiling_reports",
    "collections",
)
REQUIRED_REPORTS = {
    "main": "profiling/final_report.md",
    "dual_pipeline": "profiling/dual_pipeline_report.md",
    "sketch_analysis": "profiling/sketch_analysis_report.md",
}


def _path_key(path):
    """登记路径双向匹配时统一分隔符与 Windows 大小写，不改变原始 file 字符串。"""
    return os.path.normcase(os.path.normpath(path))


def _validate_analysis_target(iter_dir, target):
    """profiling 轮次必须登记并落盘同一 case/kernel 的 analysis_target.json。"""
    errors = []
    if not isinstance(target, dict):
        return ["manifest.analysis_target 必须是对象（含 case、kernel、path）"]
    for field in ("case", "kernel"):
        if not isinstance(target.get(field), str) or not target.get(field):
            errors.append(f"manifest.analysis_target.{field} 缺失或无效")
    if "path" in target and "file" in target and target["path"] != target["file"]:
        errors.append("manifest.analysis_target.path 与兼容字段 file 不一致")
        return errors
    relative = target.get("path", target.get("file"))
    if not isinstance(relative, str) or not relative:
        return errors + ["manifest.analysis_target.path 必须指向 analysis_target.json"]
    try:
        path = _safe_path(iter_dir, relative, "analysis_target.path")
        if not os.path.isfile(path) or os.path.getsize(path) == 0:
            errors.append(f"analysis_target.json 缺失或为空: {relative}")
            return errors
        with open(path, encoding="utf-8") as f:
            actual = json.load(f)
        if not isinstance(actual, dict):
            errors.append(f"analysis_target.json 顶层必须是对象: {relative}")
            return errors
        for field in ("case", "kernel"):
            if actual.get(field) != target.get(field):
                errors.append(f"analysis_target.json 的 {field} 与 manifest 不一致")
    except (OSError, ValueError) as e:
        errors.append(f"analysis_target 校验失败: {e}")
    return errors


def _validate_profiling_reports(
    iter_dir, actual_reports, entries, code_file, profiling_enabled
):
    """报告登记与磁盘文件双向闭合，并核验路径、类型和当前代码指纹。"""
    errors = []
    if not isinstance(entries, list):
        return ["manifest.profiling_reports 必须是对象数组"]
    actual_by_key = {_path_key(os.path.relpath(path, iter_dir)): path for path in actual_reports}  # fmt: skip
    registered = set()
    for pos, entry in enumerate(entries):
        label = f"profiling_reports[{pos}]"
        if not isinstance(entry, dict):
            errors.append(f"{label} 必须是对象")
            continue
        relative = entry.get("file")
        try:
            path = _safe_path(iter_dir, relative, f"{label}.file")
        except ValueError as e:
            errors.append(str(e))
            continue
        key = _path_key(relative)
        if key in registered:
            errors.append(f"{label}.file 重复登记: {relative}")
        registered.add(key)
        if not os.path.isfile(path):
            errors.append(f"manifest 声明的报告不存在或不是文件: {relative}")
            continue
        actual_path = actual_by_key.get(key)
        if actual_path is None:
            errors.append(
                f"{label}.file 不是 profiling/ 下实际 *_report.md: {relative}"
            )
            continue
        actual_kind = report_kind(actual_path)
        if entry.get("kind") != actual_kind:
            errors.append(
                f"{label}.kind={entry.get('kind')!r} 与实际报告 kind={actual_kind!r} 不匹配"
            )
        if not code_file:
            errors.append(f"{label}.code_state_md5 无法校验：本轮代码文件缺失")
        elif entry.get("code_state_md5") != md5(code_file):
            errors.append(f"{label}.code_state_md5 与当前代码 md5 不一致")

    for key, path in actual_by_key.items():
        if key not in registered:
            relative = os.path.relpath(path, iter_dir)
            errors.append(
                f"{relative} 未登记进 manifest profiling_reports"
                f"（须含 file + kind={report_kind(path)} + code_state_md5）"
            )
    if profiling_enabled:
        for kind, relative in REQUIRED_REPORTS.items():
            if _path_key(relative) not in actual_by_key:
                errors.append(f"一主两子报告缺失: {relative}（kind={kind}）")
        main_name = _path_key(REQUIRED_REPORTS["main"])
        for key, path in actual_by_key.items():
            if report_kind(path) == "main" and key != main_name:
                errors.append(
                    f"主报告必须使用 {REQUIRED_REPORTS['main']}: {os.path.relpath(path, iter_dir)}"
                )
    return errors


def check_archive_main():
    ap = argparse.ArgumentParser()
    ap.add_argument("workdir")
    a = ap.parse_args()
    out = os.path.join(a.workdir, "output")
    iters = sorted(
        d
        for d in glob.glob(os.path.join(out, "iter_*"))
        + glob.glob(os.path.join(out, "opt_iter_*"))
        if os.path.isdir(d)
    )
    if not iters:
        print("FAIL: 无迭代目录")
        return 1
    errs, warns = [], []
    for d in iters:
        name = os.path.basename(d)
        mf = os.path.join(d, "manifest.json")
        m = None
        if not os.path.exists(mf):
            errs.append(f"{name}: manifest.json 缺失")
        else:
            try:
                with open(mf, encoding="utf-8") as f:
                    m = json.load(f)
                if not isinstance(m, dict):
                    raise ValueError("manifest.json 顶层必须是对象")
                for k in ("iter", "code"):
                    if k not in m:
                        errs.append(f"{name}: manifest 缺字段 {k}")
            except Exception as e:
                m = None
                errs.append(f"{name}: manifest 解析失败 {e}")
        # 只有显式 profiling_flow=false 才能走非 profiling 兼容路径；缺字段按 profiling 严格校验。
        profiling_enabled = not (m is not None and m.get("profiling_flow") is False)
        if m is not None and profiling_enabled:
            for k in PROFILING_REQUIRED_FIELDS:
                if k not in m:
                    errs.append(f"{name}: profiling manifest 缺字段 {k}")
                elif m[k] is None:
                    errs.append(f"{name}: profiling manifest 字段 {k} 不得为 null")
            if m.get("profiling_flow") is not True:
                errs.append(f"{name}: profiling_flow 必须显式为 true 或 false")

        code = _iteration_code(d)
        code_meta = m.get("code") if m is not None else None
        if code_meta is not None and not isinstance(code_meta, dict):
            errs.append(f"{name}: manifest.code 必须是对象")
            code_meta = None
        current_md5 = None
        if code:
            try:
                current_md5 = md5(code)
            except OSError as e:
                errs.append(f"{name}: 当前代码读取失败 {e}")
        if (
            code
            and current_md5
            and isinstance(code_meta, dict)
            and code_meta.get("md5")
            and current_md5 != code_meta["md5"]
        ):
            errs.append(f"{name}: 代码 md5 与 manifest 不一致")
        if m is not None and profiling_enabled:
            if not code or not current_md5:
                errs.append(
                    f"{name}: profiling 轮次缺当前代码文件 optimized_code.py/code.py/generated_code.py"
                )
            if isinstance(code_meta, dict):
                for field in ("file", "md5"):
                    if not isinstance(code_meta.get(field), str) or not code_meta.get(
                        field
                    ):
                        errs.append(f"{name}: manifest.code.{field} 缺失或无效")
                if code and code_meta.get("file"):
                    try:
                        declared_code = _safe_path(d, code_meta["file"], "code.file")
                        if not os.path.isfile(declared_code):
                            errs.append(
                                f"{name}: manifest.code.file 不存在: {code_meta['file']}"
                            )
                        elif os.path.realpath(declared_code) != os.path.realpath(code):
                            errs.append(f"{name}: manifest.code.file 未指向当前代码")
                    except ValueError as e:
                        errs.append(f"{name}: {e}")
            if "analysis_target" in m:
                errs.extend(
                    f"{name}: {error}"
                    for error in _validate_analysis_target(d, m.get("analysis_target"))
                )
        lg = os.path.join(d, "log.md")
        if not os.path.exists(lg):
            errs.append(f"{name}: log.md 缺失")
        elif code:
            with open(lg, encoding="utf-8") as f:
                log_text = f.read()
            lm = re.search(r"代码指纹[:：]\s*([0-9a-f]{10})", log_text)
            if lm and lm.group(1) != md5(code):
                errs.append(f"{name}: log.md 指纹与代码不一致")
        for j in ("verify/verify_result.json", "verify/perf_result.json"):
            if not os.path.exists(os.path.join(d, j)):
                warns.append(f"{name}: {j} 缺失")
        reports = (
            []
            if m is not None and m.get("profiling_flow") is False
            else glob.glob(os.path.join(d, "profiling", "*_report.md"))
        )
        for r in reports:
            try:
                with open(r, encoding="utf-8") as f:
                    txt = f.read()
            except (OSError, UnicodeError) as e:
                errs.append(f"{name}/profiling/{os.path.basename(r)}: 报告读取失败 {e}")
                continue
            kind = report_kind(r)
            if kind == "resource_audit":
                # legacy（已被 sketch_analysis_report.md 吸收）：按变量走模板（一/二/三）
                for sec in ("一、搬运", "二、计算", "三、总账"):
                    if sec not in txt:
                        errs.append(
                            f"{name}/profiling/resource_audit_report.md: "
                            f"缺审计节「{sec}」（按变量走模板，见 channel-traffic-audit 产出模板）"
                        )
                continue
            if kind == "dual_pipeline":
                for sec in DUAL_PIPELINE_SECS:
                    if sec not in txt:
                        errs.append(
                            f"{name}/profiling/dual_pipeline_report.md: "
                            f"缺节「{sec}」（子报告 A 固定节）"
                        )
                continue
            if kind == "sketch_analysis":
                for sec in SKETCH_ANALYSIS_SECS:
                    if sec not in txt:
                        errs.append(
                            f"{name}/profiling/sketch_analysis_report.md: "
                            f"缺节「{sec}」（子报告 B 固定节）"
                        )
                # 一/二节禁空占位：节内必须有数据表行或具名失败块。
                for head, nxt in (
                    ("一、搬运", "二、计算"),
                    ("二、计算", "三、流水线汇总"),
                ):
                    body = section(txt, head, [nxt, "## 三", "## 四"])
                    has_table = any(
                        (
                            line.strip().startswith("|")
                            and line.strip().endswith("|")
                            and not set(line) <= set("|-: ")
                        )
                        for line in body.splitlines()
                    )
                    has_fail = "sketch traffic" in body and any(
                        w in body for w in ("失败", "未跑", "缺")
                    )
                    if not (has_table or has_fail):
                        errs.append(
                            f"{name}/profiling/sketch_analysis_report.md: "
                            f"「{head}」空占位——须有数据表（variable_traffic 产物）"
                            f"或具名失败块（sketch traffic + 失败原因），见 SKILL 分析层 A3"
                        )
                continue
            # 主报告：固定七节 + 总表免责声明星标
            for sec in MAIN_SECS:
                if sec not in txt:
                    errs.append(
                        f"{name}/profiling/{os.path.basename(r)}: 缺章节「{sec}」"
                    )
            # 报告纪律：§5 建议行须逐项关联 §4 根因编号（R#），无关联 = 建议无判定依据
            if "## 5. 优化建议" in txt and "## 4. 根因清单" in txt:
                sec5 = section(txt, "## 5. 优化建议", ["## 6."])
                rows5 = [
                    line
                    for line in sec5.splitlines()
                    if line.strip().startswith("|") and not set(line) <= set("|-: ")
                ]
                orphan = [line for line in rows5[1:] if not re.search(r"R\d", line)]
                if rows5[1:] and orphan:
                    warns.append(
                        f"{name}/profiling/{os.path.basename(r)}: §5 有 "
                        f"{len(orphan)} 行建议未关联根因编号（R#）——建议必须与根因逐项对应"
                    )
            if "## 3. 总表" in txt and REFONLY_MARK not in txt:
                errs.append(
                    f"{name}/profiling/{os.path.basename(r)}: "
                    f"总表缺「{REFONLY_MARK}」免责标注——pipe 占比不构成归因依据"
                )
            for line in txt.splitlines():
                mh = re.match(r"^#{2,3}\s+(\d+(?:\.\d+)*)([a-z]*)[\s\.、．]", line)
                if mh and (mh.group(2) or mh.group(1).split(".")[0] not in TOP_SECS):
                    errs.append(
                        f"{name}/profiling/{os.path.basename(r)}: "
                        f"自造章节号「{mh.group(1)}{mh.group(2)}」——节结构照模板固定节集"
                        f"（{sorted(TOP_SECS)}）；层级子节放行，字母后缀伪节号与未知顶层号拦截，"
                        f"内容放不进模板时找归属的规定产物"
                    )
        # 双向闭合：磁盘报告必须登记，登记项必须安全、存在且与类型/当前代码指纹一致。
        if m is not None:
            errs.extend(
                f"{name}: {error}"
                for error in _validate_profiling_reports(
                    d, reports, m.get("profiling_reports", []), code, profiling_enabled
                )
            )
            collections = m.get("collections", [])
            if not isinstance(collections, list):
                errs.append(f"{name}: manifest.collections 必须是数组")
                collections = []
            if profiling_enabled and not collections:
                errs.append(f"{name}: profiling 轮次 manifest.collections 不能为空")
            for c in collections:
                if not isinstance(c, dict):
                    errs.append(f"{name}: collections 存在非对象条目")
                    continue
                if c.get("kind") == "simulator":
                    errs.extend(
                        f"{name}: {error}"
                        for error in validate_simulator_collection(
                            a.workdir, d, c, code
                        )
                    )
                    continue
                try:
                    collection_dir = _safe_path(d, c.get("path"), "collections.path")
                    if not os.path.isdir(collection_dir):
                        errs.append(
                            f"{name}: collections 采集目录缺失 {c.get('path')}（只增不删）"
                        )
                except ValueError as e:
                    errs.append(f"{name}: {e}")
    for e in errs:
        print("ERROR:", e)
    for w in warns:
        print("WARN :", w)
    ok = not errs
    print(
        f"\n[check_archive] {len(iters)} 个迭代目录，{len(errs)} 错误 / {len(warns)} 警告 → {'PASS' if ok else 'FAIL'}"
    )
    return 0 if ok else 1
