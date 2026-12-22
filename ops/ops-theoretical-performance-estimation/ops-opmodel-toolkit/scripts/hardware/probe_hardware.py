#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""只读识别目标硬件、CANN 组件版本和完整 SoC／SKU，向标准输出报告。"""

import argparse
import configparser
import ctypes
import hashlib
import json
import math
import os
import re
import signal
import subprocess
import sys
from pathlib import Path

if __name__ == "__main__":
    sys.dont_write_bytecode = True

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readonly_guard import ProbeBoundaryError, install_readonly_guard, safe_path


TOKEN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.+~-]{0,127}\Z")
CANN_ENV = ("ASCEND_HOME_PATH", "ASCEND_TOOLKIT_HOME", "ASCEND_CANN_PACKAGE_PATH")
MAX_FILE_BYTES = 2 * 1024 * 1024


def token(value):
    return value if isinstance(value, str) and TOKEN.fullmatch(value) else None


def read_text(path):
    path = safe_path(path)
    if path.stat().st_size > MAX_FILE_BYTES:
        raise ProbeBoundaryError("input_file_too_large")
    return path.read_text(encoding="utf-8-sig")


def error_code(exc):
    if isinstance(exc, ProbeBoundaryError):
        return str(exc)
    if isinstance(exc, PermissionError):
        return "permission_denied"
    if isinstance(exc, FileNotFoundError):
        return "not_found"
    return "unreadable_or_unsupported"


def platform_folders(root):
    """按布局发现平台配置，不把主机架构、目录版本名当成芯片信息。"""
    arches = sorted(p for p in root.iterdir() if p.name.endswith("-linux"))
    relative = [
        Path("data/platform_config"),
        Path("conf/platform_config"),
        Path("compiler/data/platform_config"),
    ]
    relative += [
        p.relative_to(root) / tail
        for p in arches
        for tail in ("data/platform_config", "compiler/data/platform_config")
    ]
    found = []
    for rel in relative:
        path = safe_path(root / rel)
        if path.is_dir():
            found.append((rel.as_posix(), path))
    return found


def package_root(value):
    path = safe_path(value)
    if path.name.endswith("-linux"):
        path = safe_path(path.parent)
    if path.is_dir() and platform_folders(path):
        return path
    return None


def discover_packages(explicit=(), search=(), environ=None, bases=None):
    """去重真实安装根；版本号不参与选择顺序。"""
    environ = os.environ if environ is None else environ
    roots, priorities, diagnostics = {}, {}, []
    for value in (*explicit, *search):
        safe_path(value)

    def add(value, source):
        try:
            root = package_root(value)
            if root is not None:
                key = str(root)
                roots.setdefault(key, root)
                priorities.setdefault(key, set()).add(source)
                return True
            diagnostics.append({"source": source, "code": "package_layout_not_found"})
        except (OSError, ValueError) as exc:
            diagnostics.append({"source": source, "code": error_code(exc)})
        return False

    def scan(value, depth):
        try:
            path = safe_path(value)
            if not path.is_dir():
                return
            if platform_folders(path):
                add(path, "discovered")
            elif depth:
                for child in sorted(path.iterdir())[:128]:
                    scan(child, depth - 1)
        except (OSError, ValueError) as exc:
            diagnostics.append({"source": "discovery", "code": error_code(exc)})

    if explicit:
        for value in explicit:
            add(value, "explicit")
    else:
        for key in CANN_ENV:
            if environ.get(key):
                add(environ[key], "environment")
        locations = list(search) + list(
            bases
            if bases is not None
            else (Path("/usr/local/Ascend"), Path.home() / "Ascend")
        )
        for value in locations:
            try:
                base = safe_path(value)
                if not base.is_dir():
                    continue
                # 默认安装入口只是线索；最终保存真实根的内容身份。
                for entry in ("cann", "ascend-toolkit/latest"):
                    try:
                        candidate = safe_path(base / entry)
                        if candidate.exists():
                            add(candidate, "installation_entry")
                    except (OSError, ValueError) as exc:
                        diagnostics.append(
                            {"source": "installation_entry", "code": error_code(exc)}
                        )
                scan(base, 2)
            except (OSError, ValueError) as exc:
                diagnostics.append({"source": "discovery", "code": error_code(exc)})

    ordered = list(roots.values())
    selected = None
    source = "none"
    for priority in ("explicit", "environment", "installation_entry", "discovered"):
        candidates = []
        for index, root in enumerate(ordered):
            if priority in priorities[str(root)]:
                candidates.append(index)
        if candidates:
            source = priority
            if len(candidates) == 1:
                selected = candidates[0]
            break
    selection = {
        "status": "selected"
        if selected is not None
        else ("ambiguous" if ordered else "not_found"),
        "source": source,
        "package_id": f"cann-{selected + 1}" if selected is not None else None,
    }
    required_source = "explicit" if explicit else "environment"
    if any(d["source"] == required_source for d in diagnostics):
        selection = {"status": "invalid", "source": required_source, "package_id": None}
    return ordered, selection, diagnostics


def component_versions(root):
    """逐组件保留版本原文和来源；不同组件的不同版本不当作包损坏。"""
    arches = [p.name for p in root.iterdir() if p.name.endswith("-linux")]
    layouts = {
        "toolkit": [
            "version.info",
            "ascend_toolkit_install.info",
            "share/info/cann/version.info",
        ]
        + [f"{a}/ascend_toolkit_install.info" for a in arches],
        "runtime": ["share/info/runtime/version.info", "runtime/version.info"]
        + [f"{a}/runtime/version.info" for a in arches],
        "compiler": [
            "share/info/bisheng-compiler/version.info",
            "compiler/version.info",
        ],
    }
    result, conflicts, diagnostics = {}, [], []
    all_versions = set()
    for component, files in layouts.items():
        records = []
        for relative in files:
            try:
                path = safe_path(root / relative)
                if not path.is_file():
                    continue
                text = read_text(path)
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                for line in text.splitlines():
                    match = re.match(
                        r"\s*(version|cann_version|package_version)\s*[:=]\s*(.*?)\s*$",
                        line,
                        re.IGNORECASE,
                    )
                    if match:
                        value = token(match[2].strip('"'))
                        records.append(
                            {
                                "value": value,
                                "source": relative,
                                "key": match[1],
                                "sha256": digest,
                            }
                        )
            except (OSError, ValueError, UnicodeError) as exc:
                diagnostics.append({"component": component, "code": error_code(exc)})
        result[component] = records
        versions = {r["value"] for r in records if r["value"]}
        all_versions.update(versions)
        if len(versions) > 1:
            conflicts.append(component)
    return {
        "components": result,
        "conflicting_components": conflicts,
        "component_versions_differ": len(all_versions) > 1,
        "diagnostics": diagnostics,
    }


def number(cfg, section, key):
    try:
        value = cfg[section][key].strip()
        return int(value, 16 if value.lower().startswith("0x") else 10)
    except (KeyError, ValueError):
        return None


def ini_values(path):
    cfg = configparser.ConfigParser(interpolation=None)
    cfg.read_string(read_text(path))

    def value(section, key):
        return number(cfg, section, key)

    return {
        "aic_count": value("SoCInfo", "ai_core_cnt"),
        "cube_count": value("SoCInfo", "cube_core_cnt"),
        "aiv_count": value("SoCInfo", "vector_core_cnt"),
        "aic_frequency_mhz": value("AICoreSpec", "cube_freq"),
        "aiv_frequency_mhz": (
            value("VectorCoreSpec", "vector_freq")
            or value("VectorCoreSpec", "vec_freq")
        ),
        "memory_declared_bytes": value("SoCInfo", "memory_size"),
        "memory_bandwidth_raw": value("SoCInfo", "memory_bandwidth"),
        "l2_bytes": value("SoCInfo", "l2_size"),
        "l1_bytes": value("AICoreSpec", "l1_size"),
        "l0a_bytes": value("AICoreSpec", "l0_a_size"),
        "l0b_bytes": value("AICoreSpec", "l0_b_size"),
        "l0c_bytes": value("AICoreSpec", "l0_c_size"),
        "ub_usable_bytes": value("VectorCoreSpec", "ub_size"),
        "gm_l1_bytes_per_source_cycle_per_aic": value("AICoreMemoryRates", "ddr_rate"),
        "gm_ub_bytes_per_source_cycle_per_aiv": value(
            "VectorCoreMemoryRates", "ddr_rate"
        ),
        "aic_l2_read_rate_raw": value("AICoreMemoryRates", "l2_read_rate"),
        "aic_l2_write_rate_raw": value("AICoreMemoryRates", "l2_write_rate"),
        "aiv_l2_read_rate_raw": value("VectorCoreMemoryRates", "l2_read_rate"),
        "aiv_l2_write_rate_raw": value("VectorCoreMemoryRates", "l2_write_rate"),
    }


def match_ini(root, soc):
    """只做完整标识匹配；相同核数／频率不能替代 SKU。"""
    if not token(soc):
        return {"status": "target_unknown", "candidates": []}
    candidates, invalid = [], False
    for relative, folder in platform_folders(root):
        for path in sorted(folder.glob("*.ini")):
            if path.stem.casefold() != soc.casefold():
                continue
            try:
                source = relative + "/" + path.name
                path = safe_path(path)
                values = ini_values(path)
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                candidates.append(
                    {"source": source, "sha256": digest, "values": values}
                )
            except (OSError, ValueError, configparser.Error, UnicodeError):
                invalid = True
    hashes = {c["sha256"] for c in candidates}
    status = (
        "invalid"
        if invalid
        else (
            "matched" if len(hashes) == 1 else ("ambiguous" if hashes else "not_found")
        )
    )
    required = ("aic_count", "cube_count", "aiv_count", "aic_frequency_mhz")
    missing = [
        field
        for field in required
        if candidates
        and (
            candidates[0]["values"][field] is None
            or candidates[0]["values"][field] <= 0
        )
    ]
    if status == "matched" and missing:
        status = "incomplete"
    return {"status": status, "candidates": candidates, "missing_fields": missing}


def compare_device(devices, expected):
    mismatches, unverified = [], []
    for index, device in enumerate(devices):
        for field in ("aic_count", "aiv_count", "aic_frequency_mhz"):
            actual = device.get(field)
            declared = expected.get(field)
            if actual is None or declared is None:
                unverified.append({"device_index": index, "field": field})
            elif actual != declared:
                mismatches.append(
                    {
                        "device_index": index,
                        "field": field,
                        "device": actual,
                        "ini": declared,
                    }
                )
    return {
        "status": "different"
        if mismatches
        else ("checked" if devices else "not_observed"),
        "mismatches": mismatches,
        "unverified": unverified,
    }


def positive_rate(value):
    return type(value) in (int, float) and value > 0 and math.isfinite(value)


def shared_service_rates(
    soc, expected, *, hardware=None, sku_matches=False, l2_per_group_estimate=False
):
    """报告整卡带宽的条件候选与 YAML 差值。"""
    aic_mhz = expected.get("aic_frequency_mhz")
    aiv_mhz = expected.get("aiv_frequency_mhz")
    groups = expected.get("cube_count")
    clock = (
        hardware.get("clock_ghz")
        if hardware is not None
        else aic_mhz / 1000
        if positive_rate(aic_mhz)
        else None
    )
    services = (hardware or {}).get("shared_services", {})
    if not isinstance(services, dict):
        raise ProbeBoundaryError("profile_invalid")
    # 先按完整目标匹配 INI，换算假设仅适用于已约定该口径的 950 SKU。
    series_950 = (
        re.fullmatch(r"Ascend950(?:PR|DT)_[A-Za-z0-9]+", soc, re.IGNORECASE) is not None
    )
    report = {
        "clock_ghz": clock if positive_rate(clock) else None,
        "unit": "B/model_cycle",
        "differences": [],
    }

    def compare_direction(tier, direction, profile, candidate_gb_s, reason):
        candidate = (
            candidate_gb_s / clock
            if candidate_gb_s is not None and positive_rate(clock)
            else None
        )
        field = "bandwidth" if direction == "read" else "write_bandwidth"
        actual = profile.get(field)
        inherited = direction == "write" and actual is None
        if inherited:
            actual = profile.get("bandwidth")
        delta = None
        if reason == "available":
            if candidate is None:
                reason = "missing_model_clock"
            elif hardware is None:
                reason = "no_profile"
            elif not sku_matches:
                reason = "sku_unverified"
            elif not positive_rate(actual):
                reason = "profile_rate_unavailable"
            else:
                delta = actual - candidate
                if math.isclose(actual, candidate, rel_tol=1e-6):
                    reason = "matches_candidate"
                else:
                    reason = "differs_from_candidate"
                    report["differences"].append(
                        {
                            "field": f"shared_services.{tier}.{field}",
                            "profile": actual,
                            "candidate": candidate,
                            "delta": delta,
                        }
                    )
        return {
            "status": reason,
            "candidate_GB_s": candidate_gb_s,
            "candidate_B_per_model_cycle": candidate,
            "profile_B_per_model_cycle": actual if positive_rate(actual) else None,
            "profile_read_fallback": inherited and positive_rate(actual),
            "delta_B_per_model_cycle": delta,
        }

    hbm = expected.get("memory_bandwidth_raw")
    hbm_candidate = hbm if series_950 and positive_rate(hbm) else None
    hbm_status = (
        "available"
        if hbm_candidate is not None
        else "missing_ini_field"
        if not positive_rate(hbm)
        else "unit_unverified"
    )
    hbm_profile = services.get("HBM", {})
    l2_profile = services.get("L2", {})
    if not isinstance(hbm_profile, dict) or not isinstance(l2_profile, dict):
        raise ProbeBoundaryError("profile_invalid")
    report["HBM"] = {
        "ini_raw": {"SoCInfo.memory_bandwidth": hbm},
        "assumption": "decimal_GB_s_shared_read_write"
        if hbm_candidate is not None
        else None,
    }
    report["L2"] = {
        "ini_raw": {},
        "assumption": "one_L2_port_rate_per_cube_group"
        if l2_per_group_estimate and series_950
        else None,
    }
    for tier, profile in (("HBM", hbm_profile), ("L2", l2_profile)):
        qualification = profile.get("qualification")
        report[tier]["profile_source"] = (
            qualification
            if qualification in ("calibrated", "hypothesis")
            else "source_declared"
            if profile.get("source")
            else "unspecified"
            if profile
            else "missing"
        )
    for direction in ("read", "write"):
        report["HBM"][direction] = compare_direction(
            "HBM", direction, hbm_profile, hbm_candidate, hbm_status
        )
        aic_rate = expected.get(f"aic_l2_{direction}_rate_raw")
        aiv_rate = expected.get(f"aiv_l2_{direction}_rate_raw")
        report["L2"]["ini_raw"][f"AICoreMemoryRates.l2_{direction}_rate"] = aic_rate
        report["L2"]["ini_raw"][f"VectorCoreMemoryRates.l2_{direction}_rate"] = aiv_rate
        candidate = None
        if not l2_per_group_estimate:
            status = "estimate_not_requested"
        elif not series_950:
            status = "group_policy_unavailable"
        elif not all(
            map(positive_rate, (aic_rate, aiv_rate, aic_mhz, aiv_mhz, groups))
        ):
            status = "missing_ini_field"
        elif aic_rate * aic_mhz != aiv_rate * aiv_mhz:
            status = "different_port_rates"
        else:
            status = "available"
            candidate = groups * aic_rate * aic_mhz / 1000
        report["L2"][direction] = compare_direction(
            "L2", direction, l2_profile, candidate, status
        )
    return report


def compare_profile(path, soc, expected, *, l2_per_group_estimate=False):
    """读取已有 YAML，比较直接映射和条件带宽候选。"""
    import yaml

    text = read_text(path)
    hw = yaml.safe_load(text)
    if not isinstance(hw, dict):
        raise ProbeBoundaryError("profile_invalid")
    # 来源注释是声明证据，不是由目录或文件名前缀反推的芯片身份。
    declared = {
        m.casefold(): m
        for line in text.splitlines()
        if line.lstrip().startswith("#")
        for m in re.findall(
            r"platform_config/([A-Za-z0-9_.+-]+)\.ini", line, re.IGNORECASE
        )
    }
    declared_soc = next(iter(declared.values())) if len(declared) == 1 else None
    sku_status = (
        "matched"
        if declared_soc and declared_soc.casefold() == soc.casefold()
        else ("different" if declared_soc else "unknown")
    )
    checks = [
        ("usedCoreNum", hw.get("usedCoreNum"), expected.get("aic_count")),
        (
            "clock_ghz",
            hw.get("clock_ghz"),
            expected["aic_frequency_mhz"] / 1000
            if expected.get("aic_frequency_mhz") is not None
            else None,
        ),
        (
            "l2_size_mb[MiB]",
            hw.get("l2_size_mb"),
            expected["l2_bytes"] / (2**20)
            if expected.get("l2_bytes") is not None
            else None,
        ),
    ]
    cube, vector = expected.get("cube_count"), expected.get("aiv_count")
    checks.append(
        (
            "aiv_per_aic",
            hw.get("compute", {}).get("vec", {}).get("aiv_per_aic"),
            vector / cube if cube and vector is not None else None,
        )
    )
    routes = {(r.get("src"), r.get("dst")): r for r in hw.get("mov_routes", [])}
    clock = hw.get("clock_ghz")
    for key, field in [
        (("GM", "L1"), "gm_l1_bytes_per_source_cycle_per_aic"),
        (("GM", "UB"), "gm_ub_bytes_per_source_cycle_per_aiv"),
    ]:
        route = routes.get(key, {})
        actual = route.get("bw_tiers", {}).get("HBM", route.get("bw"))
        source_clock = expected.get(
            "aic_frequency_mhz" if key == ("GM", "L1") else "aiv_frequency_mhz"
        )
        source_rate = expected.get(field)
        mapped = (
            source_rate * source_clock / (clock * 1000)
            if (
                source_rate is not None
                and source_clock
                and isinstance(clock, (int, float))
                and clock > 0
            )
            else None
        )
        checks.append(
            (
                "GM->L1[B/model_cycle/AIC]"
                if key == ("GM", "L1")
                else "GM->UB[B/model_cycle/AIV]",
                actual,
                mapped,
            )
        )
    differences, unknown = [], []
    for field, actual, wanted in checks:
        if not isinstance(actual, (int, float)) or wanted is None:
            unknown.append(field)
        elif actual != wanted:
            differences.append({"field": field, "profile": actual, "ini": wanted})
    bandwidth = shared_service_rates(
        soc,
        expected,
        hardware=hw,
        sku_matches=sku_status == "matched",
        l2_per_group_estimate=l2_per_group_estimate,
    )
    for tier in ("HBM", "L2"):
        for direction in ("read", "write"):
            if bandwidth[tier][direction]["status"] == "profile_rate_unavailable":
                field = "bandwidth" if direction == "read" else "write_bandwidth"
                unknown.append(f"shared_services.{tier}.{field}")
    # 用户可以传任意独立 profile，文件所在目录不能证明其校准或发布身份。
    return {
        "status": "different"
        if differences or bandwidth["differences"] or sku_status == "different"
        else ("matched" if sku_status == "matched" and not unknown else "unknown"),
        "sku_check": sku_status,
        "declared_soc": declared_soc,
        "declared_soc_status": "ambiguous" if len(declared) > 1 else sku_status,
        "differences": differences,
        "unverified": unknown + ["UB_total_vs_available"],
        "shared_service_rates": bandwidth,
    }


def driver_files(root=None, packages=(), environ=None):
    environ = os.environ if environ is None else environ
    locations = (
        [root]
        if root
        else [environ.get("ASCEND_DRIVER_PATH"), "/usr/local/Ascend/driver"]
    )
    found = {}
    for value in locations:
        if not value:
            continue
        base = safe_path(value)
        candidate = {}
        for relative in ("lib64/driver", "lib64", "lib64/common", ""):
            folder = safe_path(base / relative)
            for key, name in (
                ("hal", "libascend_hal.so"),
                ("dsmi", "libdrvdsmi_host.so"),
                ("c_sec", "libc_sec.so"),
            ):
                path = safe_path(folder / name)
                if path.is_file():
                    candidate.setdefault(key, str(path))
        for key, name in (
            ("hal_header", "ascend_hal.h"),
            ("dsmi_header", "dsmi_common_interface.h"),
        ):
            path = safe_path(base / "include" / name)
            if path.is_file():
                candidate.setdefault(key, str(path))
        version_file = safe_path(base / "version.info")
        if version_file.is_file():
            versions = []
            text = read_text(version_file)
            digest = hashlib.sha256(version_file.read_bytes()).hexdigest()
            for line in text.splitlines():
                match = re.match(r"\s*([A-Za-z_]*[Vv]ersion)\s*=\s*(\S+)\s*$", line)
                if match and token(match[2]):
                    versions.append(
                        {
                            "key": match[1],
                            "value": match[2],
                            "source": "version.info",
                            "sha256": digest,
                        }
                    )
            candidate["versions"] = versions
        # 一次查询固定一个驱动入口，不从另一安装根补库、头文件或版本。
        if any(key in candidate for key in ("hal", "dsmi", "versions")):
            found = candidate
            break
    if "hal_header" not in found:
        for package in packages:
            for arch in sorted(package.iterdir()):
                if arch.name.endswith("-linux"):
                    path = safe_path(arch / "pkg_inc/driver/ascend_hal_base.h")
                    if path.is_file():
                        found["hal_header"] = str(path)
                        break
            if "hal_header" in found:
                break
    return found


def find_query_command(environ=None):
    environ = os.environ if environ is None else environ
    for entry in environ.get("PATH", os.defpath).split(os.pathsep):
        try:
            path = safe_path(Path(entry or ".") / "npu-smi")
            if path.is_file() and os.access(path, os.X_OK):
                return str(path)
        except (OSError, ValueError):
            continue
    return None


def parse_cli_output(text):
    """只接收可明确识别的字段；完整 SoC 以外的产品名回退给驱动查询。"""
    try:
        parsed = json.loads(text)
        entries = parsed.get("devices", []) if isinstance(parsed, dict) else []
        if entries and len(entries) <= 64:
            devices = []
            for index, item in enumerate(entries):
                soc = token(item.get("soc_version") or item.get("soc"))
                if not soc:
                    return None
                device = {"index": index, "soc": soc}
                for key in (
                    "aic_count",
                    "aiv_count",
                    "aic_frequency_mhz",
                    "aiv_frequency_mhz",
                ):
                    value = item.get(key)
                    device[key] = (
                        value if isinstance(value, int) and 0 < value < 10**6 else None
                    )
                devices.append(device)
            return devices
    except (ValueError, TypeError, AttributeError):
        pass
    labels = re.findall(
        r"(?im)^\s*(?:soc[_ ]*(?:version|name)|chip[_ ]*name|芯片(?:名称|型号))\s*[:=]\s*([A-Za-z0-9_.+-]+)\s*$",
        text,
    )
    single_device = re.search(r"(?im)^\s*(?:device|npu)[_ ]*count\s*[:=]\s*1\s*$", text)
    if single_device and len(labels) == 1 and token(labels[0]):
        return [
            {
                "index": 0,
                "soc": labels[0],
                "aic_count": None,
                "aiv_count": None,
                "aic_frequency_mhz": None,
                "aiv_frequency_mhz": None,
            }
        ]
    return None


def _header_text(path):
    return re.sub(r"/\*.*?\*/|//[^\n]*", "", read_text(path), flags=re.DOTALL)


def _verify_prototypes(header, prototypes, code):
    """只接受已实现的公开 C 参数布局；未知签名不尝试调用。"""
    for name, parameters in prototypes.items():
        match = re.search(
            r"\b(?:drvError_t|int)\s+" + name + r"\s*\(([^;{}]*)\)\s*;", header
        )
        arguments = match[1].split(",") if match else []
        if len(arguments) != len(parameters) or any(
            not re.fullmatch(pattern, argument.strip())
            for pattern, argument in zip(parameters, arguments)
        ):
            raise ProbeBoundaryError(code)


def _enum_values(header, name):
    match = re.search(r"\benum\s*\{([^{}]*)\}\s*" + name + r"\s*;", header)
    values, current = {}, -1
    if match:
        for entry in match[1].split(","):
            item = re.fullmatch(
                r"\s*(\w+)\s*(?:=\s*(0x[0-9a-fA-F]+|[0-9]+))?\s*", entry
            )
            if not item:
                break
            current = int(item[2], 0) if item[2] else current + 1
            values[item[1]] = current
    return values


def _load_hal(files):
    header = _header_text(files["hal_header"])
    uint = r"uint32_t(?:\s+\w+)?"
    uint_pointer = r"uint32_t\s*\*\s*\w*"
    _verify_prototypes(
        header,
        {
            "drvGetDevNum": [uint_pointer],
            "drvGetDevIDs": [uint_pointer, uint],
            "halGetSocVersion": [uint, r"char\s*\*\s*\w*", uint],
            "halGetDeviceInfo": [
                uint,
                r"int32_t(?:\s+\w+)?",
                r"int32_t(?:\s+\w+)?",
                r"int64_t\s*\*\s*\w*",
            ],
        },
        "hal_abi_not_verified",
    )
    modules, kinds = (
        _enum_values(header, "DEV_MODULE_TYPE"),
        _enum_values(header, "DEV_INFO_TYPE"),
    )
    if (
        modules.get("MODULE_TYPE_AICORE"),
        modules.get("MODULE_TYPE_VECTOR_CORE"),
        kinds.get("INFO_TYPE_CORE_NUM"),
        kinds.get("INFO_TYPE_FREQUE"),
    ) != (4, 7, 3, 4):
        raise ProbeBoundaryError("hal_query_enums_not_verified")
    if files.get("c_sec"):
        ctypes.CDLL(files["c_sec"], mode=ctypes.RTLD_GLOBAL)
    hal = ctypes.CDLL(files["hal"], mode=ctypes.RTLD_GLOBAL)
    for name, args in (
        ("drvGetDevNum", [ctypes.POINTER(ctypes.c_uint32)]),
        ("drvGetDevIDs", [ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint32]),
        (
            "halGetSocVersion",
            [ctypes.c_uint32, ctypes.POINTER(ctypes.c_char), ctypes.c_uint32],
        ),
        (
            "halGetDeviceInfo",
            [
                ctypes.c_uint32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.POINTER(ctypes.c_int64),
            ],
        ),
    ):
        function = getattr(hal, name)
        function.argtypes, function.restype = args, ctypes.c_int
    return hal


def _hal_devices(files):
    hal = _load_hal(files)
    count = ctypes.c_uint32()
    if hal.drvGetDevNum(ctypes.byref(count)) != 0:
        raise ProbeBoundaryError("hal_device_query_failed")
    if not 0 < count.value <= 64:
        raise ProbeBoundaryError("no_visible_devices")
    ids = (ctypes.c_uint32 * count.value)()
    if hal.drvGetDevIDs(ids, count.value) != 0:
        raise ProbeBoundaryError("hal_device_list_failed")
    devices = []
    for index, device_id in enumerate(ids):
        buffer = ctypes.create_string_buffer(256)
        if hal.halGetSocVersion(device_id, buffer, len(buffer)) != 0:
            raise ProbeBoundaryError("hal_soc_query_failed")
        soc = token(buffer.value.decode("ascii", errors="replace"))
        if not soc:
            raise ProbeBoundaryError("hal_soc_unrecognized")
        device = {"index": index, "soc": soc}
        for key, module, kind in (
            ("aic_count", 4, 3),
            ("aiv_count", 7, 3),
            ("aic_frequency_mhz", 4, 4),
            ("aiv_frequency_mhz", 7, 4),
        ):
            value = ctypes.c_int64()
            rc = hal.halGetDeviceInfo(device_id, module, kind, ctypes.byref(value))
            device[key] = value.value if rc == 0 and 0 < value.value < 10**6 else None
        devices.append(device)
    return devices


def _dsmi_devices(files):
    header = _header_text(files["dsmi_header"])
    structure = re.search(r"\bstruct\s+dsmi_chip_info_stru\s*\{([^{}]*)\}\s*;", header)
    fields = r"\s*".join(
        r"(?:unsigned\s+)?char\s+" + name + r"\[\s*MAX_CHIP_NAME\s*\]\s*;"
        for name in ("chip_type", "chip_name", "chip_ver")
    )
    if (
        not re.search(r"#define\s+MAX_CHIP_NAME\s+32\b", header)
        or not structure
        or not re.fullmatch(r"\s*" + fields + r"\s*", structure[1])
    ):
        raise ProbeBoundaryError("dsmi_abi_not_verified")
    _verify_prototypes(
        header,
        {
            "dsmi_get_device_count": [r"int\s*\*\s*\w*"],
            "dsmi_list_device": [
                r"int\s*\*\s*\w*|int\s+\w+\s*\[\s*\]",
                r"int(?:\s+\w+)?",
            ],
            "dsmi_get_chip_info": [
                r"int(?:\s+\w+)?",
                r"struct\s+dsmi_chip_info_stru\s*\*\s*\w*",
            ],
        },
        "dsmi_abi_not_verified",
    )
    if files.get("c_sec"):
        ctypes.CDLL(files["c_sec"], mode=ctypes.RTLD_GLOBAL)
    if files.get("hal"):
        ctypes.CDLL(files["hal"], mode=ctypes.RTLD_GLOBAL)
    dsmi = ctypes.CDLL(files["dsmi"])

    class Chip(ctypes.Structure):
        _fields_ = [
            (name, ctypes.c_char * 32)
            for name in ("chip_type", "chip_name", "chip_ver")
        ]

    dsmi.dsmi_get_device_count.argtypes = [ctypes.POINTER(ctypes.c_int)]
    dsmi.dsmi_get_device_count.restype = ctypes.c_int
    dsmi.dsmi_list_device.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
    dsmi.dsmi_list_device.restype = ctypes.c_int
    dsmi.dsmi_get_chip_info.argtypes = [ctypes.c_int, ctypes.POINTER(Chip)]
    dsmi.dsmi_get_chip_info.restype = ctypes.c_int
    count = ctypes.c_int()
    if (
        dsmi.dsmi_get_device_count(ctypes.byref(count)) != 0
        or not 0 < count.value <= 64
    ):
        raise ProbeBoundaryError("dsmi_device_query_failed")
    ids = (ctypes.c_int * count.value)()
    if dsmi.dsmi_list_device(ids, count.value) != 0:
        raise ProbeBoundaryError("dsmi_device_list_failed")
    devices = []
    for index, device_id in enumerate(ids):
        chip = Chip()
        if dsmi.dsmi_get_chip_info(device_id, ctypes.byref(chip)) != 0:
            raise ProbeBoundaryError("dsmi_soc_query_failed")
        soc = token((chip.chip_type + chip.chip_name).decode("ascii", errors="replace"))
        if not soc:
            raise ProbeBoundaryError("dsmi_soc_unrecognized")
        devices.append(
            {
                "index": index,
                "soc": soc,
                "aic_count": None,
                "aiv_count": None,
                "aic_frequency_mhz": None,
                "aiv_frequency_mhz": None,
            }
        )
    return devices


def worker_main(backend, payload):
    """内部入口：先隔离，再调用固定查询命令／公开查询 API。"""
    try:
        guard = install_readonly_guard()
        if backend == "cli":
            executable = str(safe_path(payload["executable"]))
            timeout = payload["timeout"]
            help_result = subprocess.run(
                [executable, "-h"],
                input="",
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            if help_result.returncode != 0 or not re.search(
                r"\binfo\b", help_result.stdout + help_result.stderr
            ):
                raise ProbeBoundaryError("cli_query_not_supported")
            result = subprocess.run(
                [executable, "info"],
                input="",
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            devices = (
                parse_cli_output(result.stdout) if result.returncode == 0 else None
            )
            if not devices:
                raise ProbeBoundaryError("cli_soc_unrecognized")
        elif backend == "hal":
            devices = _hal_devices(payload["files"])
        elif backend == "dsmi":
            devices = _dsmi_devices(payload["files"])
        else:
            raise ProbeBoundaryError("unknown_backend")
        return {
            "status": "ok",
            "backend": backend,
            "scope": "visible_devices",
            "devices": devices,
            "guard": guard,
        }
    except subprocess.TimeoutExpired:
        return {"status": "unavailable", "code": "query_timeout"}
    except (OSError, ValueError, AttributeError, KeyError) as exc:
        return {"status": "unavailable", "code": error_code(exc)}


def run_worker(backend, payload, timeout):
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    # 避免外部动态库、Python 启动钩子在隔离建立前运行。
    for key in (
        "LD_PRELOAD",
        "LD_AUDIT",
        "LD_LIBRARY_PATH",
        "PYTHONPATH",
        "PYTHONHOME",
    ):
        env.pop(key, None)
    command = [
        sys.executable,
        "-I",
        "-S",
        "-B",
        str(Path(__file__).resolve()),
        "--_worker",
        backend,
    ]
    process = subprocess.Popen(
        command,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
        start_new_session=True,
    )
    try:
        stdout, _ = process.communicate(json.dumps(payload), timeout=timeout * 3 + 1)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.communicate()
        return {"status": "unavailable", "code": "query_timeout"}
    try:
        result = json.loads(stdout)
        if (
            process.returncode == 0
            and isinstance(result, dict)
            and result.get("status") in ("ok", "unavailable")
        ):
            return result
    except (ValueError, TypeError):
        pass
    return {"status": "unavailable", "code": "query_worker_failed"}


def query_devices(files, executable=None, timeout=5, runner=None):
    runner = run_worker if runner is None else runner
    attempts, partial = [], None
    for backend in ("cli", "hal", "dsmi"):
        missing = (
            ("cli_not_found" if not executable else None)
            if backend == "cli"
            else (
                backend + "_library_not_found"
                if not files.get(backend)
                else (
                    backend + "_header_not_found"
                    if not files.get(backend + "_header")
                    else None
                )
            )
        )
        if missing:
            attempts.append(
                {"backend": backend, "status": "unavailable", "code": missing}
            )
            continue
        payload = (
            {"executable": executable, "timeout": timeout}
            if backend == "cli"
            else {"files": files}
        )
        result = runner(backend, payload, timeout)
        names = {s.casefold() for s in files.get("soc_names", [])}
        if result["status"] == "ok" and backend in ("cli", "dsmi") and names:
            socs = [d["soc"].casefold() for d in result.get("devices", [])]
            if not socs or any(
                s not in names or any(n.startswith(s + "_") for n in names)
                for s in socs
            ):
                result = dict(
                    result, status="partial", code="reported_soc_not_qualified"
                )
                partial = result
        attempts.append(
            {"backend": backend, "status": result["status"], "code": result.get("code")}
        )
        if result["status"] == "ok":
            result["attempts"] = attempts
            return result
    if partial is not None:
        return dict(partial, attempts=attempts)
    return {
        "status": "unavailable",
        "scope": "visible_devices",
        "devices": [],
        "attempts": attempts,
        "code": "device_query_unavailable",
    }


def collect_report(
    *,
    cann_roots=(),
    search_roots=(),
    offline=False,
    soc=None,
    device=None,
    hardware_profile=None,
    driver_root=None,
    timeout=5,
    environ=None,
    bases=None,
    query=None,
    l2_per_group_estimate=False,
):
    for path in (
        *cann_roots,
        *search_roots,
        *([driver_root] if driver_root else []),
        *([hardware_profile] if hardware_profile else []),
    ):
        safe_path(path)
    if soc and not token(soc):
        raise ProbeBoundaryError("invalid_soc_identifier")
    roots, selection, diagnostics = discover_packages(
        cann_roots, search_roots, environ, bases
    )
    try:
        files = driver_files(driver_root, roots, environ)
    except (OSError, ValueError) as exc:
        files = {}
        diagnostics.append({"source": "driver_discovery", "code": error_code(exc)})
    files["soc_names"] = sorted(
        {
            p.stem
            for root in roots
            for _, folder in platform_folders(root)
            for p in folder.glob("*.ini")
            if token(p.stem)
        }
    )
    if offline:
        observed = {
            "status": "not_requested",
            "scope": "visible_devices",
            "devices": [],
        }
    else:
        query = query_devices if query is None else query
        observed = query(files, find_query_command(environ), timeout)
    devices = observed.get("devices", [])
    if device is not None and (device < 0 or device >= len(devices)):
        raise ProbeBoundaryError("device_index_not_visible")
    target, source = token(soc), "user" if soc else "device"
    if soc and not target:
        raise ProbeBoundaryError("invalid_soc_identifier")
    if not target and observed["status"] == "ok":
        if device is not None:
            if device < 0 or device >= len(devices):
                raise ProbeBoundaryError("device_index_not_visible")
            target = devices[device]["soc"]
        elif len({d["soc"].casefold() for d in devices}) == 1:
            target = devices[0]["soc"]
    report = {
        "status": "needs_input",
        "target": {"soc": target, "source": source},
        "device_query": observed,
        "driver_versions": files.get("versions", []),
        "package_selection": selection,
        "packages": [],
        "diagnostics": diagnostics,
    }
    chosen = None
    for index, root in enumerate(roots, 1):
        package = {
            "id": f"cann-{index}",
            "versions": component_versions(root),
            "sku_match": match_ini(root, target),
        }
        report["packages"].append(package)
        if selection["package_id"] == package["id"]:
            chosen = package
    if chosen and chosen["sku_match"]["status"] == "matched":
        expected = chosen["sku_match"]["candidates"][0]["values"]
        target_soc = (target or "").casefold()
        relevant = [d for d in devices if d["soc"].casefold() == target_soc]
        if device is not None:
            relevant = [d for d in relevant if d["index"] == device]
        checked = compare_device(relevant, expected)
        report["device_consistency"] = checked
        toolkit = chosen["versions"]["components"]["toolkit"]
        if not chosen["versions"]["conflicting_components"] and any(
            v["value"] for v in toolkit
        ):
            report["status"] = (
                "matched" if checked["status"] != "different" else "conflict"
            )
        if hardware_profile:
            expected = dict(expected)
            aiv_clocks = {d.get("aiv_frequency_mhz") for d in relevant}
            if (
                not expected.get("aiv_frequency_mhz")
                and len(aiv_clocks) == 1
                and None not in aiv_clocks
            ):
                expected["aiv_frequency_mhz"] = next(iter(aiv_clocks))
                report["comparison_context"] = {"aiv_clock_source": "device_query"}
            report["hardware_profile"] = compare_profile(
                hardware_profile,
                target,
                expected,
                l2_per_group_estimate=l2_per_group_estimate,
            )
            if report["hardware_profile"]["status"] != "matched":
                report["status"] = "needs_review"
        else:
            report["shared_service_rates"] = shared_service_rates(
                target, expected, l2_per_group_estimate=l2_per_group_estimate
            )
    return report


def main(argv=None):
    class SafeParser(argparse.ArgumentParser):
        def error(self, message):
            print(json.dumps({"status": "error", "code": "invalid_arguments"}))
            raise SystemExit(2)

    parser = SafeParser(description=__doc__)
    parser.add_argument(
        "--cann-root", action="append", default=[], help="显式 CANN 根，可重复指定"
    )
    parser.add_argument(
        "--search-root", action="append", default=[], help="额外安装搜索根，可重复指定"
    )
    parser.add_argument("--driver-root", help="显式驱动根，仅供本地发现查询库")
    parser.add_argument(
        "--offline", action="store_true", help="仅检查包和目标 SKU，不查询设备"
    )
    parser.add_argument("--soc", help="用户指定的完整目标 SoC／SKU，支持跨机器建模")
    parser.add_argument("--device", type=int, help="当前环境可见设备的报告序号")
    parser.add_argument("--hardware-profile", help="可选的已有硬件 YAML，只读比较")
    parser.add_argument(
        "--l2-per-group-estimate",
        action="store_true",
        help="950 L2 读写分别按每核组一份 INI 端口速率估算",
    )
    parser.add_argument(
        "--timeout", type=float, default=5, help="查询超时秒数，范围为 0.1～30"
    )
    args = parser.parse_args(argv)
    if not 0.1 <= args.timeout <= 30:
        parser.error("查询超时必须在 0.1～30 秒之间")
    try:
        report = collect_report(
            cann_roots=args.cann_root,
            search_roots=args.search_root,
            offline=args.offline,
            soc=args.soc,
            device=args.device,
            hardware_profile=args.hardware_profile,
            driver_root=args.driver_root,
            timeout=args.timeout,
            l2_per_group_estimate=args.l2_per_group_estimate,
        )
    except Exception as exc:
        report = {"status": "error", "code": error_code(exc)}
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["status"] == "matched" else 1


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--_worker":
        try:
            output = worker_main(sys.argv[2], json.load(sys.stdin))
        except (OSError, ValueError):
            output = {"status": "unavailable", "code": "query_worker_input_invalid"}
        print(json.dumps(output, ensure_ascii=False))
    else:
        raise SystemExit(main())
