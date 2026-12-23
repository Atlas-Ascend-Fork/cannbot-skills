#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""提取 CANN 配置与明确映射；不改 profile，不运行设备或仿真工作负载。"""

import argparse
import configparser
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import yaml

KNOWN = {
    "libUtility.so": "3e6bc9071ca89d76f22f8845537bdeb9aac900c0f8ee9966c8ffe4c883ee13b5",
    "libpem_davinci.so": "4ef872e31df7cb240e136ab0355ff67ed2dfc05b0c66efe44c3064cc4d115fc3",
}
SOC_FILES = (
    "soc_md.cfg",
    "parameter/TopologyAndIDMap.cfg",
    "parameter/daw.cfg",
    "parameter/msd.cfg",
    "parameter/hbmsystem.ini",
    "parameter/hbm3_8000M.ini",
    "parameter/bridge_cfg.ini",
    "parameter/L2Buf.csv",
    "parameter/hha.conf",
)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def numeric_fields(text):
    values = {}
    for line in text.splitlines():
        match = re.fullmatch(r"\s*(\w+)\s*=\s*([0-9.]+)\s*;?\s*", line.split("#")[0])
        if match:
            values[match[1]] = float(match[2])
    return values


def fixpipe_rates(mte, l2_write_rate):
    """已核验版本的普通单目标费率；返回源、目的字节和元素口径。"""
    result = {}
    for destination, field in (
        ("L1", "fixp_wr_l1_bandwidth"),
        ("UB", "fixp_wr_ub_bandwidth"),
        ("GM", "fixp_wr_out_bandwidth"),
    ):
        modes = {}
        for mode, width in (("NoQuant", 4), ("F322F16", 2), ("F322BF16", 2)):
            local_elements = min(
                mte["fixp_pre_out_bandwidth"] // 4,
                mte["fixp_rd_l0c_bandwidth"] // 4,
                mte["compute_resource_parsim"],
                mte[field] // width,
            )
            elements = (
                min(local_elements, l2_write_rate / width)
                if destination == "GM"
                else local_elements
            )
            modes[mode] = dict(
                elements_per_cycle=elements,
                source_bytes_per_cycle=elements * 4,
                destination_bytes_per_cycle=elements * width,
                local_source_bytes_per_cycle=local_elements * 4,
            )
        result[destination] = dict(
            modes=modes,
            calibrated=False,
            scope="普通单目标；GM 按用户约定统一写 L2，UB 双目标另按实际分片计量",
            consumer="PemMteFixpUegn::get_bandwidth@0x12bf9d0",
            fields={
                key: mte[key]
                for key in (
                    "fixp_rd_l0c_bandwidth",
                    "fixp_pre_out_bandwidth",
                    field,
                    "compute_resource_parsim",
                )
            },
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cann-root", type=Path, required=True)
    parser.add_argument("--soc", default="Ascend950DT")
    parser.add_argument("--sku", default="Ascend950DT_9581")
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--runtime-json", type=Path)
    parser.add_argument("--initialized-timing", type=Path)
    parser.add_argument(
        "--check", action="store_true", help="已明确映射值不符或运行配置不符时返回非零"
    )
    parser.add_argument(
        "--platform-only",
        action="store_true",
        help="只核对 INI，不编译或调用配置 getter",
    )
    args = parser.parse_args()
    if args.platform_only and (args.runtime_json or args.initialized_timing):
        parser.error("--platform-only 不能比较运行配置或初始化参数")
    for name in (args.soc, args.sku):
        if not re.fullmatch(r"[A-Za-z0-9_]+", name):
            parser.error("SoC 和 SKU 必须是单个字母数字下划线标识")
    if not args.sku.startswith(args.soc + "_"):
        parser.error("SKU 前缀必须对应所选 SoC alias")
    root, profile, out = (
        args.cann_root.resolve(),
        args.profile.resolve(),
        args.out.resolve(),
    )
    # 目标目录不能覆盖输入或本技能，保留原始来源可重复核验。
    skill_dir = Path(__file__).resolve().parents[2]
    protected = [root, skill_dir, profile]
    if args.runtime_json:
        protected.append(args.runtime_json.resolve())
    if args.initialized_timing:
        protected.append(args.initialized_timing.resolve())
    if out.is_relative_to("/tmp") or any(
        out == p or out in p.parents or p in out.parents for p in protected
    ):
        parser.error("--out 必须独立于包、技能和输入文件")
    out.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, TMPDIR=str(out), TMP=str(out), TEMP=str(out))
    lib = root / "x86_64-linux/simulator/dav_3510/camodel"
    platform_file = root / "x86_64-linux/data/platform_config" / f"{args.sku}.ini"
    libraries = (
        []
        if args.platform_only
        else [
            lib / name
            for name in (
                "libUtility.so",
                "libpem_davinci.so",
                "libcommon.so",
                "liblpddrsim.so",
                "libmemsys.so",
            )
        ]
    )
    for path in [profile, platform_file, *libraries]:
        if not path.is_file():
            parser.error(f"缺少输入文件：{path}")
    env["LD_LIBRARY_PATH"] = os.pathsep.join(
        (str(lib), str(root / "x86_64-linux/lib64"))
    )
    provenance = {
        str(p): {"sha256": sha(p), "bytes": p.stat().st_size}
        for p in [profile, platform_file, *libraries]
    }
    known_libraries = not args.platform_only and all(
        provenance[str(lib / k)]["sha256"] == v for k, v in KNOWN.items()
    )
    known = args.soc == "Ascend950DT" and known_libraries

    def save(name, value):
        (out / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")

    selected, configs, runtime_match = {}, {}, None
    if not args.platform_only:
        compiler = [
            "g++",
            "-std=c++17",
            "-D_GLIBCXX_USE_CXX11_ABI=0",
            "-O2",
            str(Path(__file__).with_name("select_config.cpp")),
            "-ldl",
            "-Wl,--no-as-needed",
            "-L" + str(lib),
            "-L" + str(root / "x86_64-linux/lib64"),
            "-lUtility",
            "-lcommon",
            "-lHISI_CHI_IF",
            "-lc_sec",
            "-l:libz.so.1",
            "-Wl,--allow-shlib-undefined",
            "-o",
            str(out / "select_config"),
        ]
        result = subprocess.run(
            compiler, cwd=out, env=env, capture_output=True, text=True
        )
        (out / "compile.log").write_text(result.stdout + result.stderr)
        if result.returncode:
            raise RuntimeError(
                "getter 编译失败，参见 compile.log；请检查安装路径和 ABI"
            )
        result = subprocess.run(
            [str(out / "select_config"), str(lib / "libUtility.so"), args.soc],
            cwd=out,
            env=env,
            capture_output=True,
            text=True,
        )
        (out / "getter.log").write_text(result.stderr)
        if result.returncode:
            raise RuntimeError(
                f"getter 返回 {result.returncode}，请核对 CANN 版本和 ABI。仅核对 INI 可换新输出目录并加 --platform-only"
            )
        selected = json.loads(result.stdout)
        save("selected.json", selected)
        if args.runtime_json:
            runtime = args.runtime_json.resolve()
            runtime_match = selected == json.loads(runtime.read_text())
            provenance[str(runtime)] = {
                "sha256": sha(runtime),
                "bytes": runtime.stat().st_size,
            }
        directory = out / "soc_config"
        directory.mkdir(exist_ok=True)
        for name in SOC_FILES:
            logical = name if name.endswith("hha.conf") else "./" + name
            target = directory / Path(name).name
            result = subprocess.run(
                [
                    str(out / "select_config"),
                    str(lib / "libUtility.so"),
                    args.soc,
                    logical,
                    str(target),
                ],
                cwd=out,
                env=env,
                text=True,
                capture_output=True,
            )
            (directory / (target.name + ".log")).write_text(
                result.stdout + result.stderr
            )
            if result.returncode:
                raise RuntimeError(f"读取 {logical} 失败，参见 {target.name}.log")
            configs[name] = {"file": str(target), "sha256": sha(target)}
            if not target.read_text().strip():
                if args.soc == "Ascend950PR":
                    configs[name]["available"] = False
                    continue
                raise RuntimeError(f"空 SoC 配置：{logical}")

    ini = configparser.ConfigParser(interpolation=None, strict=False)
    ini.optionxform = str
    ini.read(platform_file, encoding="utf-8-sig")
    platform = {
        key: dict(ini[key])
        for key in (
            "SoCInfo",
            "AICoreSpec",
            "AICoreMemoryRates",
            "VectorCoreSpec",
            "VectorCoreMemoryRates",
        )
    }
    save("platform.json", platform)
    hardware = yaml.safe_load(profile.read_text())
    comparisons = []

    def compare(path, candidate, source, scope, *, required=False):
        current = hardware
        for key in path:
            if isinstance(current, dict) and key in current:
                current = current[key]
            elif (
                isinstance(current, list)
                and isinstance(key, int)
                and 0 <= key < len(current)
            ):
                current = current[key]
            else:
                if not required:
                    return
                current = None
                break
        comparisons.append(
            dict(
                path=path,
                current=current,
                candidate=candidate,
                matched=current == candidate,
                source=source,
                scope=scope,
            )
        )

    compare(
        ["clock_ghz"],
        int(ini["AICoreSpec"]["cube_freq"]) / 1000,
        "INI:cube_freq/1000",
        "平台 AIC 频率配置",
    )
    compare(
        ["usedCoreNum"],
        int(ini["SoCInfo"]["cube_core_cnt"]),
        "INI:cube_core_cnt",
        "平台 AIC 数量",
    )
    compare(
        ["compute", "vec", "aiv_per_aic"],
        int(ini["SoCInfo"]["vector_core_cnt"]) / int(ini["SoCInfo"]["cube_core_cnt"]),
        "INI:vector_core_cnt/cube_core_cnt",
        "每 AIC 的 AIV 数量",
    )
    compare(
        ["l2_size_mb"],
        int(ini["SoCInfo"]["l2_size"]) / 2**20,
        "INI:l2_size/2**20",
        "平台总容量 MiB",
    )
    for i, memory in enumerate(hardware.get("memories", [])):
        section = selected.get(memory["name"], {})
        if known and "total_size" in section and memory["name"] != "GM":
            compare(
                ["memories", i, "size_kb"],
                section["total_size"] / 1024,
                f"DT:{memory['name']}.total_size/1024",
                "局部存储总 KiB；UB 可用量另列",
            )
    routes = {
        ("GM", "L1"): ("AICoreMemoryRates", "ddr_rate"),
        ("GM", "UB"): ("VectorCoreMemoryRates", "ddr_rate"),
        ("L1", "L0A"): ("AICoreMemoryRates", "l1_to_l0_a_rate"),
        ("L1", "L0B"): ("AICoreMemoryRates", "l1_to_l0_b_rate"),
        ("UB", "L1"): ("AICoreMemoryRates", "ub_to_l1_rate"),
    }
    for i, route in enumerate(hardware.get("mov_routes", [])):
        source = routes.get((route["src"], route["dst"]))
        if source:
            section, key = source
            compare(
                ["mov_routes", i, "bw"],
                int(ini[section][key]),
                f"INI:{section}.{key}",
                "固定路由口径；不是独立内部端口或整机共享速率",
            )
    candidates = {
        "qualification": "包内默认/候选值；不自动对应模型边界",
        "BIU": selected.get("BIU", {}),
        "MTE": selected.get("MTE", {}),
        "UB": selected.get("UB", {}),
        "CCU": selected.get("CCU", {}),
        "L2CACHE": selected.get("L2CACHE", {}),
    }
    derived = {"known_consumption_mapping": known, "silicon_calibrated": False}
    known_fixpipe = args.soc in ("Ascend950DT", "Ascend950PR") and known_libraries
    derived["known_fixpipe_mapping"] = known_fixpipe
    if known_fixpipe:
        mte = selected["MTE"]
        l2_write = int(ini["AICoreMemoryRates"]["l2_write_rate"])
        rates = fixpipe_rates(mte, l2_write)
        derived["fixpipe"] = rates
        derived["l0c_to_l1"] = rates["L1"]
        for index, route in enumerate(hardware.get("mov_routes", [])):
            destination = route["dst"]
            if (
                route["src"] != "L0C"
                or route.get("pipe") != "FIX"
                or destination not in rates
            ):
                continue
            modes = rates[destination]["modes"]
            compare(
                ["mov_routes", index, "bw"],
                modes["NoQuant"]["source_bytes_per_cycle"],
                f"CANN FIX {destination} NoQuant formula",
                "单目标源字节/周期",
                required=True,
            )
            for pair, mode in (
                ("fp32->fp32", "NoQuant"),
                ("int32->int32", "NoQuant"),
                ("fp32->fp16", "F322F16"),
                ("fp32->bf16", "F322BF16"),
            ):
                if mode == "NoQuant" and pair not in route.get("bw_by_dtype", {}):
                    continue
                compare(
                    ["mov_routes", index, "bw_by_dtype", pair],
                    modes[mode]["source_bytes_per_cycle"],
                    f"CANN FIX {destination} {mode} formula",
                    "单目标源字节/周期",
                    required=mode in route.get("fixpipe_modes", ()),
                )
        fix_plans = (
            (hardware.get("pipeline_execution") or {})
            .get("pipes", {})
            .get("FIX", {})
            .get("fixpipe_service", {})
            .get("plans", {})
        )
        for key, plan in fix_plans.items():
            path = [
                "pipeline_execution",
                "pipes",
                "FIX",
                "fixpipe_service",
                "plans",
                key,
            ]
            expected = {
                "FIX/read": (mte["fixp_rd_l0c_bandwidth"], "source"),
                "FIX/convert": (
                    min(
                        mte["fixp_pre_out_bandwidth"] // 4,
                        mte["compute_resource_parsim"],
                    ),
                    "elements",
                ),
            }
            destination = key.split("/")[0]
            role = "prefix" if destination == "GM" else "receiver"
            if destination == "GM":
                expected.update(
                    {
                        "FIX/OUT_write": (mte["fixp_wr_out_bandwidth"], "destination"),
                        "FIX/L2_write": (l2_write, "destination"),
                    }
                )
            else:
                name, field = (
                    ("FIX/L1_write", "fixp_wr_l1_bandwidth")
                    if destination == "L1"
                    else ("FIX/receive", "fixp_wr_ub_bandwidth")
                )
                expected[name] = mte[field], "destination"
            for name, (rate, basis) in expected.items():
                part = "prefix" if name in ("FIX/read", "FIX/convert") else role
                stages = plan.get(part, {}).get("stages", [])
                index = next(
                    (i for i, stage in enumerate(stages) if stage["name"] == name),
                    len(stages),
                )
                compare(
                    path + [part, "stages", index, "rate"],
                    rate,
                    "CANN " + name,
                    basis + " / cycle",
                    required=True,
                )
                current_basis = (
                    stages[index].get("basis", "source")
                    if index < len(stages)
                    else None
                )
                comparisons.append(
                    dict(
                        path=path + [part, "stages", index, "basis"],
                        current=current_basis,
                        candidate=basis,
                        matched=current_basis == basis,
                        source="CANN " + name,
                        scope="服务工作量口径",
                    )
                )
    if known:
        biu = selected["BIU"]
        tags = biu["rob_depth"] * 512 // biu["tag_bandwith"]
        derived["tag"] = {
            "count": tags,
            "bytes": biu["tag_bandwith"],
            "accounting_window_bytes": tags * biu["tag_bandwith"],
            "scope": "同一 AIC/两 AIV 核组，归还于 MTE 接收成功；不是物理 SRAM",
        }
        for pipe in ("MTE2_AIC", "MTE2_AIV"):
            for field, value in (
                ("tag_count", tags),
                ("tag_bytes", biu["tag_bandwith"]),
            ):
                compare(
                    ["pipeline_execution", "pipes", pipe, "gm_read", field],
                    value,
                    "本版 PemBrif 消费公式和 DT.BIU",
                    "核组共享 tag 记账",
                )
        hha = numeric_fields((directory / "hha.conf").read_text())
        line = 2 ** int(hha["p_dirCacheLineLogSize"])
        derived["directory"] = {
            "line_bytes": line,
            "sector_bytes": line / int(hha["p_sectorNumPerCacheLine"]),
            "note": "不能据目录行大小证明每次 miss 整行 fill",
        }
    if args.initialized_timing:
        timing_file = args.initialized_timing.resolve()
        provenance[str(timing_file)] = {
            "sha256": sha(timing_file),
            "bytes": timing_file.stat().st_size,
        }
        timing = numeric_fields(timing_file.read_text())
        candidates["supplied_initialization"] = timing
        if (
            known
            and {"RL", "WCK2DFI_RATIO_float", "NUM_GROUPS"} <= timing.keys()
            and timing["NUM_GROUPS"] > 1
        ):
            import math

            derived["local_cas_formula_ticks"] = timing["RL"] + math.ceil(
                32 / timing["WCK2DFI_RATIO_float"]
            )
            derived["local_cas_note"] = (
                "局部分支计算；不等于端到端请求延迟；初始化文件身份需与实际包/运行对应"
            )
    save(
        "manifest.json",
        dict(
            cann_root=str(root),
            soc=args.soc,
            sku=args.sku,
            files=provenance,
            soc_files=configs,
        ),
    )
    save("candidates.json", candidates)
    save("derivations.json", derived)
    save("comparisons.json", comparisons)
    if not comparisons:
        raise ValueError("所选 profile 没有可与当前配置比对的字段")
    mismatches = [r for r in comparisons if not r["matched"]]
    summary = dict(
        mode="platform_only" if args.platform_only else "getter",
        known_consumption_mapping=known,
        known_fixpipe_mapping=known_fixpipe,
        comparisons=len(comparisons),
        mismatches=len(mismatches),
        runtime_json_match=runtime_match,
        numerical_profile_written=False,
        silicon_calibrated=False,
    )
    save("summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False))
    return 1 if args.check and (mismatches or runtime_match is False) else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (
        OSError,
        ValueError,
        KeyError,
        RuntimeError,
        subprocess.CalledProcessError,
    ) as exc:
        print(f"提取失败：{exc}", file=sys.stderr)
        sys.exit(2)
