# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""硬件只读探测、版本来源和精确 SKU 匹配的行为验收。"""

import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest
import yaml


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts/hardware"
spec = importlib.util.spec_from_file_location(
    "new_hardware_probe", SCRIPTS / "probe_hardware.py"
)
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)

SOC = "ExampleChip_Alpha"


def make_package(
    root,
    *,
    version="release-future",
    runtime=None,
    layout="x86_64-linux/data/platform_config",
    soc=SOC,
):
    folder = root / layout
    folder.mkdir(parents=True)
    metadata = root / "ascend_toolkit_install.info"
    metadata.write_text(f"version={version}\n")
    if runtime:
        path = root / "share/info/runtime/version.info"
        path.parent.mkdir(parents=True)
        path.write_text(f"Version={runtime}\n")
    (folder / f"{soc}.ini").write_text("""[SoCInfo]
ai_core_cnt=12
cube_core_cnt=12
vector_core_cnt=24
memory_size=21474836480
l2_size=100663296
[AICoreSpec]
cube_freq=1200
l1_size=524288
l0_a_size=65536
l0_b_size=65536
l0_c_size=262144
[AICoreMemoryRates]
ddr_rate=48
[VectorCoreSpec]
vector_freq=1200
ub_size=253952
[VectorCoreMemoryRates]
ddr_rate=24
""")
    return root


def device(soc=SOC, *, index=0, aic=12):
    return {
        "index": index,
        "soc": soc,
        "aic_count": aic,
        "aiv_count": 24,
        "aic_frequency_mhz": 1200,
        "aiv_frequency_mhz": 1200,
    }


def observed(*devices):
    return {
        "status": "ok",
        "backend": "hal",
        "scope": "visible_devices",
        "devices": list(devices),
    }


def report(package, *, offline=True, soc=SOC, **kwargs):
    return probe.collect_report(
        cann_roots=[package],
        offline=offline,
        soc=soc,
        environ={"PATH": ""},
        driver_root=package / "empty-driver",
        **kwargs,
    )


@pytest.mark.parametrize("version", ["6.7.RC2", "8.4.0-beta.7", "release-future"])
@pytest.mark.parametrize(
    "layout",
    [
        "x86_64-linux/data/platform_config",
        "aarch64-linux/data/platform_config",
        "conf/platform_config",
    ],
)
def test_versions_and_architecture_layouts_are_not_pinned(tmp_path, version, layout):
    package = make_package(
        tmp_path / "opaque-directory", version=version, layout=layout
    )
    result = report(package)
    assert result["status"] == "matched"
    records = result["packages"][0]["versions"]["components"]["toolkit"]
    assert records[0]["value"] == version
    assert (
        result["packages"][0]["sku_match"]["candidates"][0]["values"]["aic_count"] == 12
    )
    assert str(tmp_path) not in json.dumps(result)


def test_components_keep_distinct_versions_and_conflicts_are_component_local(tmp_path):
    package = make_package(
        tmp_path / "package", version="toolkit-next", runtime="runtime-prior"
    )
    result = report(package)
    versions = result["packages"][0]["versions"]
    assert result["status"] == "matched"
    assert versions["component_versions_differ"]
    assert versions["conflicting_components"] == []
    (package / "version.info").write_text("Version=toolkit-conflicting\n")
    result = report(package)
    assert result["status"] == "needs_input"
    assert result["packages"][0]["versions"]["conflicting_components"] == ["toolkit"]


def test_missing_version_is_unknown_not_inferred_from_directory_name(tmp_path):
    package = make_package(tmp_path / "cann-99.0")
    (package / "ascend_toolkit_install.info").unlink()
    result = report(package)
    assert result["packages"][0]["sku_match"]["status"] == "matched"
    assert result["packages"][0]["versions"]["components"]["toolkit"] == []
    assert result["status"] == "needs_input"


def test_aliases_deduplicate_but_multiple_versions_do_not_choose_highest(tmp_path):
    a = make_package(tmp_path / "opaque-A", version="1.0")
    b = make_package(tmp_path / "opaque-B", version="99.0")
    roots, selection, _ = probe.discover_packages(
        search=[tmp_path], environ={}, bases=[]
    )
    assert set(roots) == {a, b}
    assert selection["status"] == "ambiguous"
    toolkit = tmp_path / "ascend-toolkit"
    toolkit.mkdir()
    (toolkit / "latest").symlink_to(a, target_is_directory=True)
    (tmp_path / "cann").symlink_to(a, target_is_directory=True)
    roots, selection, _ = probe.discover_packages(
        search=[tmp_path], environ={}, bases=[]
    )
    assert len(roots) == 2
    assert roots[int(selection["package_id"].split("-")[-1]) - 1] == a
    assert selection["source"] == "installation_entry"
    roots, selection, _ = probe.discover_packages(
        [b], [tmp_path], {"ASCEND_HOME_PATH": str(a)}, []
    )
    assert roots == [b] and selection["source"] == "explicit"


def test_active_environment_conflict_or_invalid_root_is_not_silently_replaced(tmp_path):
    a = make_package(tmp_path / "A")
    b = make_package(tmp_path / "B")
    _, selection, _ = probe.discover_packages(
        search=[tmp_path],
        bases=[],
        environ={"ASCEND_HOME_PATH": str(a), "ASCEND_TOOLKIT_HOME": str(b)},
    )
    assert selection["status"] == "ambiguous"
    _, selection, diagnostics = probe.discover_packages(
        search=[tmp_path],
        bases=[],
        environ={"ASCEND_HOME_PATH": str(tmp_path / "missing")},
    )
    assert selection["status"] == "invalid" and selection["package_id"] is None
    assert diagnostics


def test_discovery_keeps_safe_siblings_and_invalid_explicit_input_remains_visible(
    tmp_path,
):
    (tmp_path / "A-forbidden").symlink_to("/tmp/never-read", target_is_directory=True)
    package = make_package(tmp_path / "Z-package")
    roots, selection, diagnostics = probe.discover_packages(
        search=[tmp_path], environ={}, bases=[]
    )
    assert roots == [package] and selection["status"] == "selected"
    assert any(d["code"] == "forbidden_temporary_path" for d in diagnostics)
    _, selection, _ = probe.discover_packages(
        [package, tmp_path / "missing"], environ={}, bases=[]
    )
    assert selection["status"] == "invalid" and selection["source"] == "explicit"


def test_driver_discovery_does_not_mix_libraries_headers_or_versions_across_roots(
    tmp_path, monkeypatch
):
    active, fallback = tmp_path / "active-driver", tmp_path / "other-driver"
    for root, version in ((active, "driver-active"), (fallback, "driver-other")):
        (root / "lib64/driver").mkdir(parents=True)
        (root / "include").mkdir()
        (root / "version.info").write_text(f"Version={version}\n")
    (active / "lib64/driver/libascend_hal.so").touch()
    (fallback / "lib64/driver/libdrvdsmi_host.so").touch()
    (fallback / "include/ascend_hal.h").touch()
    original = probe.safe_path

    def redirect_standard_root(value):
        return (
            fallback
            if os.fspath(value) == "/usr/local/Ascend/driver"
            else original(value)
        )

    monkeypatch.setattr(probe, "safe_path", redirect_standard_root)
    files = probe.driver_files(environ={"ASCEND_DRIVER_PATH": str(active)})
    assert files["hal"] == str(active / "lib64/driver/libascend_hal.so")
    assert "dsmi" not in files and "hal_header" not in files
    assert files["versions"][0]["value"] == "driver-active"
    assert files["versions"][0]["source"] == "version.info"
    assert len(files["versions"][0]["sha256"]) == 64


def test_exact_sku_does_not_fall_back_to_same_chip_or_equal_core_counts(tmp_path):
    package = make_package(tmp_path / "package", soc="ExampleChip_Beta")
    result = report(
        package, offline=False, soc=None, query=lambda *a: observed(device())
    )
    assert result["target"]["soc"] == SOC
    assert result["packages"][0]["sku_match"]["status"] == "not_found"
    assert result["status"] == "needs_input"


def test_conflicting_duplicate_ini_requires_resolution(tmp_path):
    package = make_package(tmp_path / "package")
    second = package / "conf/platform_config"
    second.mkdir(parents=True)
    source = package / "x86_64-linux/data/platform_config" / f"{SOC}.ini"
    (second / source.name).write_text(
        source.read_text().replace("ddr_rate=48", "ddr_rate=47")
    )
    assert report(package)["packages"][0]["sku_match"]["status"] == "ambiguous"


def test_unknown_ini_fields_do_not_claim_a_usable_hardware_match(tmp_path):
    package = make_package(tmp_path / "package")
    ini = package / "x86_64-linux/data/platform_config" / f"{SOC}.ini"
    ini.write_text("[FutureLayout]\nnew_core_count=12\n")
    result = report(package)
    assert result["status"] == "needs_input"
    assert result["packages"][0]["sku_match"]["status"] == "incomplete"
    assert "aic_count" in result["packages"][0]["sku_match"]["missing_fields"]


def test_device_mismatch_and_multiple_models_do_not_pass(tmp_path):
    package = make_package(tmp_path / "package")
    result = report(
        package, offline=False, soc=None, query=lambda *a: observed(device(aic=11))
    )
    assert result["status"] == "conflict"
    assert result["device_consistency"]["mismatches"][0]["field"] == "aic_count"
    devices = observed(device(), device("OtherChip_Beta", index=1))
    assert (
        report(package, offline=False, soc=None, query=lambda *a: devices)["target"][
            "soc"
        ]
        is None
    )
    result = report(
        package, offline=False, soc=None, device=0, query=lambda *a: devices
    )
    assert result["target"]["soc"] == SOC and result["status"] == "matched"


def test_explicit_remote_target_and_offline_mode_do_not_invent_live_facts(tmp_path):
    package = make_package(tmp_path / "package")

    def forbidden_query(*args):
        raise AssertionError("offline must not query devices")

    result = report(package, query=forbidden_query)
    assert result["status"] == "matched"
    assert result["device_query"]["devices"] == []
    assert result["device_consistency"]["status"] == "not_observed"
    result = report(
        package, offline=False, query=lambda *a: observed(device("OtherChip_Beta"))
    )
    assert result["status"] == "matched" and result["target"]["source"] == "user"
    assert result["device_consistency"]["status"] == "not_observed"


def make_profile(path, *, soc=SOC):
    text = yaml.safe_dump(
        {
            "usedCoreNum": 12,
            "clock_ghz": 1.2,
            "l2_size_mb": 96,
            "compute": {"vec": {"aiv_per_aic": 2}},
            "mov_routes": [
                {"src": "GM", "dst": "L1", "bw": 48},
                {"src": "GM", "dst": "UB", "bw": 24},
            ],
        }
    )
    path.write_text(f"# 来源：data/platform_config/{soc}.ini\n" + text)
    return path


def test_profile_compares_sku_rates_units_and_does_not_modify_files(tmp_path):
    package = make_package(tmp_path / "package")
    profile = make_profile(tmp_path / "profile.yaml")
    original = profile.read_bytes()
    result = report(package, hardware_profile=profile)
    assert result["status"] == "matched"
    assert profile.read_bytes() == original
    profile.write_text(profile.read_text().replace(SOC, "ExampleChip_Beta"))
    result = report(package, hardware_profile=profile)
    assert result["status"] == "needs_review"
    assert result["hardware_profile"]["sku_check"] == "different"
    profile = make_profile(profile)
    profile.write_text(profile.read_text().replace("bw: 24", "bw: 30"))
    result = report(package, hardware_profile=profile)
    assert (
        result["hardware_profile"]["differences"][-1]["field"]
        == "GM->UB[B/model_cycle/AIV]"
    )


def package_with_bandwidth(tmp_path, soc, *, hbm=1600, aiv_read=100, aiv_write=90):
    package = make_package(tmp_path / "package", soc=soc)
    ini = package / "x86_64-linux/data/platform_config" / f"{soc}.ini"
    text = ini.read_text().replace(
        "[AICoreMemoryRates]\n",
        "[AICoreMemoryRates]\nl2_read_rate=100\nl2_write_rate=90\n",
    )
    text += f"l2_read_rate={aiv_read}\nl2_write_rate={aiv_write}\n"
    if hbm is not None:
        text = text.replace("[SoCInfo]\n", f"[SoCInfo]\nmemory_bandwidth={hbm}\n")
    ini.write_text(text)
    return package


def test_950_profile_reports_candidate_and_directional_differences(tmp_path):
    soc = "Ascend950PR_9579"
    package = package_with_bandwidth(tmp_path, soc)
    profile = make_profile(tmp_path / "profile.yaml", soc=soc)
    with profile.open("a") as stream:
        stream.write(
            "shared_services:\n  HBM: {bandwidth: 1333.333}\n"
            "  L2: {bandwidth: 1200, write_bandwidth: 2160}\n"
        )
    original = profile.read_bytes()
    result = report(package, soc=soc, hardware_profile=profile)
    rates = result["hardware_profile"]["shared_service_rates"]
    assert result["status"] == "matched"
    assert rates["HBM"]["ini_raw"]["SoCInfo.memory_bandwidth"] == 1600
    assert rates["HBM"]["read"]["candidate_B_per_model_cycle"] == pytest.approx(
        1600 / 1.2
    )
    assert rates["HBM"]["write"]["profile_read_fallback"]
    assert rates["L2"]["read"]["status"] == "estimate_not_requested"
    result = report(
        package, soc=soc, hardware_profile=profile, l2_per_group_estimate=True
    )
    rates = result["hardware_profile"]["shared_service_rates"]
    assert result["status"] == "needs_review"
    assert rates["L2"]["read"]["candidate_GB_s"] == 1440
    assert rates["L2"]["read"]["status"] == "matches_candidate"
    assert rates["L2"]["write"]["candidate_B_per_model_cycle"] == 1080
    assert rates["differences"] == [
        {
            "field": "shared_services.L2.write_bandwidth",
            "profile": 2160,
            "candidate": 1080,
            "delta": 1080,
        },
    ]
    assert profile.read_bytes() == original
    profile.write_text(profile.read_text().replace("clock_ghz: 1.2", "clock_ghz: 1.5"))
    result = report(
        package, soc=soc, hardware_profile=profile, l2_per_group_estimate=True
    )
    rates = result["hardware_profile"]["shared_service_rates"]
    assert rates["HBM"]["read"]["candidate_B_per_model_cycle"] == pytest.approx(
        1600 / 1.5
    )
    assert rates["L2"]["read"]["candidate_B_per_model_cycle"] == 960


def test_950_missing_and_unequal_ini_rates_are_not_used_for_estimates(tmp_path):
    soc = "Ascend950DT_9584"
    package = package_with_bandwidth(tmp_path, soc, hbm=None, aiv_read=80)
    result = report(package, soc=soc, l2_per_group_estimate=True)
    rates = result["shared_service_rates"]
    assert rates["HBM"]["read"]["status"] == "missing_ini_field"
    assert rates["L2"]["read"]["status"] == "different_port_rates"
    assert rates["L2"]["read"]["candidate_GB_s"] is None
    assert rates["L2"]["write"]["candidate_B_per_model_cycle"] == 1080
    assert rates["L2"]["write"]["status"] == "no_profile"


def test_shared_bandwidth_comparison_requires_profile_sku(tmp_path):
    soc = "Ascend950DT_9581"
    package = package_with_bandwidth(tmp_path, soc, hbm=4000)
    profile = make_profile(tmp_path / "profile.yaml", soc=soc)
    profile.write_text(
        profile.read_text().split("\n", 1)[1]
        + "shared_services: {HBM: {bandwidth: 3200}, L2: {bandwidth: 1000}}\n"
    )
    result = report(
        package, soc=soc, hardware_profile=profile, l2_per_group_estimate=True
    )
    profile_report = result["hardware_profile"]
    rates = profile_report["shared_service_rates"]
    assert result["status"] == "needs_review"
    assert profile_report["declared_soc_status"] == "unknown"
    assert rates["HBM"]["read"]["candidate_GB_s"] == 4000
    assert rates["HBM"]["read"]["status"] == "sku_unverified"
    assert rates["L2"]["read"]["status"] == "sku_unverified"
    assert rates["differences"] == []


def test_unmapped_family_reports_raw_bandwidth_without_conversion(tmp_path):
    package = package_with_bandwidth(tmp_path, SOC)
    rates = report(package, l2_per_group_estimate=True)["shared_service_rates"]
    assert rates["HBM"]["ini_raw"]["SoCInfo.memory_bandwidth"] == 1600
    assert rates["HBM"]["read"]["status"] == "unit_unverified"
    assert rates["L2"]["read"]["status"] == "group_policy_unavailable"


def test_absent_vector_clock_is_unverified_and_can_use_observed_rated_clock(tmp_path):
    package = make_package(tmp_path / "package")
    ini = package / "x86_64-linux/data/platform_config" / f"{SOC}.ini"
    ini.write_text(ini.read_text().replace("vector_freq=1200\n", ""))
    profile = make_profile(tmp_path / "profile.yaml")
    result = report(package, hardware_profile=profile)
    assert result["status"] == "needs_review"
    assert "GM->UB[B/model_cycle/AIV]" in result["hardware_profile"]["unverified"]
    result = report(
        package,
        offline=False,
        soc=None,
        hardware_profile=profile,
        query=lambda *a: observed(device()),
    )
    assert result["status"] == "matched"
    assert result["comparison_context"]["aiv_clock_source"] == "device_query"


def test_query_falls_back_in_order_and_exposes_only_classified_errors():
    seen = []

    def runner(backend, payload, timeout):
        seen.append(backend)
        return (
            observed(device())
            if backend == "hal"
            else {"status": "unavailable", "code": "cli_soc_unrecognized"}
        )

    result = probe.query_devices(
        {"hal": "internal", "hal_header": "internal"},
        executable="internal",
        runner=runner,
    )
    assert seen == ["cli", "hal"] and result["status"] == "ok"
    seen.clear()
    result = probe.query_devices(
        {"dsmi": "internal", "dsmi_header": "internal"}, runner=runner
    )
    assert seen == ["dsmi"] and result["status"] == "unavailable"


def test_generic_cli_product_name_falls_back_instead_of_passing_as_full_sku():
    seen = []

    def runner(backend, payload, timeout):
        seen.append(backend)
        return (
            observed(device("ExampleChip")) if backend == "cli" else observed(device())
        )

    files = {
        "hal": "internal",
        "hal_header": "internal",
        "soc_names": ["ExampleChip", SOC],
    }
    result = probe.query_devices(files, "internal", runner=runner)
    assert seen == ["cli", "hal"]
    assert result["devices"][0]["soc"] == SOC
    assert result["attempts"][0]["status"] == "partial"
    result = probe.query_devices({"soc_names": [SOC]}, "internal", runner=runner)
    assert result["status"] == "partial"


def test_cli_parser_drops_non_allowlisted_data_and_ambiguous_text():
    raw = {"devices": [dict(device(), serial="private", path="/private/machine/root")]}
    result = probe.parse_cli_output(json.dumps(raw))
    assert result == [device()]
    assert probe.parse_cli_output(f"Soc Version: {SOC}\n") is None
    assert (
        probe.parse_cli_output(f"Device count: 1\nSoc Version: {SOC}\n")[0]["soc"]
        == SOC
    )
    assert probe.parse_cli_output("unknown vendor format") is None


@pytest.mark.parametrize(
    "option", ["cann_roots", "search_roots", "driver_root", "hardware_profile"]
)
def test_system_temporary_inputs_are_rejected_before_query_or_resolution(
    monkeypatch, option
):
    touched = []
    monkeypatch.setattr(probe, "package_root", lambda *a: touched.append("probe"))
    kwargs = {
        option: ["/tmp/never-read"] if option.endswith("roots") else "/tmp/never-read"
    }
    with pytest.raises(ValueError, match="forbidden_temporary_path"):
        probe.collect_report(query=lambda *a: touched.append("query"), **kwargs)
    assert touched == []


def test_symlink_into_system_temporary_directory_is_rejected_without_reading(
    tmp_path, monkeypatch
):
    alias = tmp_path / "alias"
    alias.symlink_to("/tmp/never-read")
    original = Path.lstat

    def checked(path, *args, **kwargs):
        assert path != Path("/tmp") and Path("/tmp") not in path.parents
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "lstat", checked)
    with pytest.raises(ValueError, match="forbidden_temporary_path"):
        probe.safe_path(alias)


def test_cli_stdout_is_json_and_does_not_echo_private_input_paths(tmp_path, capsys):
    package = make_package(tmp_path / "private-install")
    assert probe.main(["--offline", "--cann-root", str(package), "--soc", SOC]) == 0
    output = capsys.readouterr()
    assert str(tmp_path) not in output.out and not output.err
    assert json.loads(output.out)["status"] == "matched"
    assert (
        probe.main(["--offline", "--cann-root", str(tmp_path / "absent"), "--soc", SOC])
        == 1
    )
    output = capsys.readouterr()
    assert str(tmp_path) not in output.out
    with pytest.raises(SystemExit):
        probe.main(["--unrecognized", str(tmp_path)])
    output = capsys.readouterr()
    assert json.loads(output.out)["code"] == "invalid_arguments"
    assert str(tmp_path) not in output.out + output.err


def test_worker_guard_rejects_file_writes_but_preserves_read_access(tmp_path):
    existing, new = tmp_path / "existing.txt", tmp_path / "new.txt"
    existing.write_text("unchanged")
    code = f"""
import sys,json
sys.path.insert(0,{str(SCRIPTS)!r})
from readonly_guard import install_readonly_guard, ProbeBoundaryError
from pathlib import Path
try:
    install_readonly_guard()
except ProbeBoundaryError as exc:
    print(json.dumps({{"unsupported":str(exc)}}))
    raise SystemExit(77)
assert Path({str(existing)!r}).read_text()=="unchanged"
for name in [{str(existing)!r},{str(new)!r}]:
    try:
        Path(name).write_text("forbidden")
    except PermissionError:
        continue
    raise AssertionError("write was allowed")
print(json.dumps({{"blocked":True}}))
"""
    result = subprocess.run(
        [sys.executable, "-I", "-S", "-B", "-c", code],
        capture_output=True,
        text=True,
        timeout=10,
    )
    if result.returncode == 77:
        pytest.skip(json.loads(result.stdout)["unsupported"])
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["blocked"]
    assert existing.read_text() == "unchanged" and not new.exists()


def test_guard_failure_never_runs_vendor_commands(monkeypatch):
    monkeypatch.setattr(
        probe,
        "install_readonly_guard",
        lambda: (_ for _ in ()).throw(
            probe.ProbeBoundaryError("read_only_guard_unavailable")
        ),
    )
    monkeypatch.setattr(
        probe.subprocess, "run", lambda *a, **k: pytest.fail("unsafe fallback")
    )
    result = probe.worker_main("cli", {"executable": "unused"})
    assert result == {"status": "unavailable", "code": "read_only_guard_unavailable"}


@pytest.mark.parametrize("slow", [False, True])
def test_real_worker_cli_allowlist_timeout_and_redaction(tmp_path, slow):
    # 让命令和返回数据都含空格与引号，验证参数及路径不会被 Shell 解释。
    folder = tmp_path / "test user's devices"
    folder.mkdir()
    executable = folder / "npu-smi"
    shutil.copyfile(ROOT / "tests/fixtures/npu_smi.py", executable)
    executable.chmod(0o700)
    response = {"devices": [dict(device(), serial="private", path=str(folder))]}
    executable.with_suffix(".json").write_text(
        json.dumps({"slow": slow, "response": response}), encoding="utf-8"
    )
    result = probe.run_worker(
        "cli", {"executable": str(executable), "timeout": 0.2}, 0.2
    )
    if result.get("code", "").startswith("read_only_guard_"):
        pytest.skip(result["code"])
    if slow:
        assert result == {"status": "unavailable", "code": "query_timeout"}
    else:
        assert result["status"] == "ok" and result["devices"] == [device()]
    assert str(tmp_path) not in json.dumps(result) and "private" not in json.dumps(
        result
    )


def test_hung_native_worker_is_killed_without_returning_raw_output(monkeypatch):
    process = SimpleNamespace(pid=43210)
    calls = []

    def communicate(*args, **kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            raise subprocess.TimeoutExpired("private-path", 1)
        return "private-output", "private-error"

    process.communicate = communicate
    monkeypatch.setattr(probe.subprocess, "Popen", lambda *a, **k: process)
    killed = []
    monkeypatch.setattr(probe.os, "killpg", lambda *args: killed.append(args))
    assert probe.run_worker("hal", {"files": {}}, 0.1) == {
        "status": "unavailable",
        "code": "query_timeout",
    }
    assert killed == [(43210, probe.signal.SIGKILL)]


def test_native_worker_checks_abi_before_loading_driver_libraries(
    tmp_path, monkeypatch
):
    header = tmp_path / "unknown.h"
    header.write_text("int halGetDeviceInfo(int device, int *value);")
    monkeypatch.setattr(
        probe.ctypes, "CDLL", lambda *a, **k: pytest.fail("unverified ABI")
    )
    with pytest.raises(ValueError, match="hal_abi_not_verified"):
        probe._load_hal({"hal_header": str(header), "hal": "unused"})


def test_hal_verifies_all_signatures_and_query_enumerations(tmp_path, monkeypatch):
    header = tmp_path / "hal.h"
    valid = """
typedef enum {MODULE_TYPE_SYSTEM=0, MODULE_TYPE_AICORE=4,
MODULE_TYPE_VECTOR_CORE=7} DEV_MODULE_TYPE;
typedef enum {INFO_TYPE_CORE_NUM=3, INFO_TYPE_FREQUE=4} DEV_INFO_TYPE;
drvError_t drvGetDevNum(uint32_t* count);
drvError_t drvGetDevIDs(uint32_t* devices, uint32_t count);
drvError_t halGetSocVersion(uint32_t id, char* soc, uint32_t size);
drvError_t halGetDeviceInfo(uint32_t id, int32_t module, int32_t type, int64_t* value);
"""
    functions = {
        name: lambda *a: 0
        for name in (
            "drvGetDevNum",
            "drvGetDevIDs",
            "halGetSocVersion",
            "halGetDeviceInfo",
        )
    }
    loads = []
    monkeypatch.setattr(
        probe.ctypes,
        "CDLL",
        lambda *a, **k: (loads.append(a), SimpleNamespace(**functions))[1],
    )
    header.write_text(valid)
    probe._load_hal({"hal_header": header, "hal": "not-loaded"})
    assert len(loads) == 1
    for changed, code in [
        (
            valid.replace("uint32_t* devices", "uint64_t* devices"),
            "hal_abi_not_verified",
        ),
        (valid.replace("CORE=7", "CORE=8"), "hal_query_enums_not_verified"),
    ]:
        loads.clear()
        header.write_text(changed)
        with pytest.raises(ValueError, match=code):
            probe._load_hal({"hal_header": header, "hal": "not-loaded"})
        assert loads == []


def test_dsmi_rejects_changed_structure_before_loading_native_code(
    tmp_path, monkeypatch
):
    header = tmp_path / "dsmi.h"
    header.write_text("""#define MAX_CHIP_NAME 32
struct dsmi_chip_info_stru { unsigned char chip_type[MAX_CHIP_NAME];
unsigned char chip_name[MAX_CHIP_NAME]; unsigned char chip_ver[MAX_CHIP_NAME]; int extra; };
""")
    monkeypatch.setattr(
        probe.ctypes, "CDLL", lambda *a, **k: pytest.fail("unverified ABI")
    )
    with pytest.raises(ValueError, match="dsmi_abi_not_verified"):
        probe._dsmi_devices({"dsmi_header": header, "dsmi": "unused"})


def test_generate_then_check_ini_without_simulator(tmp_path):
    soc = "Ascend950DT_9581"
    package = package_with_bandwidth(tmp_path, soc)
    ini = package / "x86_64-linux/data/platform_config" / f"{soc}.ini"
    text = f"[version]\nSoC_version={soc}\n" + ini.read_text()
    text = text.replace("vector_freq", "vec_freq").replace(
        "cube_freq=1200", "cube_freq=1200\nub_size=253952"
    )
    text = text.replace(
        "ddr_rate=48",
        "ddr_rate=48\nl1_to_l0_a_rate=128\nl1_to_l0_b_rate=128\n"
        "ub_to_l1_rate=64\nl0_c_to_ub_rate=128",
    )
    ini.write_text(text + "ddr_write_rate=64\n")
    profiles = tmp_path / "profiles"
    cmd = [
        sys.executable,
        "-IB",
        SCRIPTS / "generate_950_profiles.py",
        ini.parent,
        profiles,
    ]
    subprocess.run(cmd, check=True)
    assert len(list(profiles.glob("*.yaml"))) == 2
    profile = profiles / "ascend_950DT_9581_detailed.yaml"
    assert (
        report(package, soc=soc, hardware_profile=profile, l2_per_group_estimate=True)[
            "status"
        ]
        == "matched"
    )
    cmd = [
        sys.executable,
        "-IB",
        SCRIPTS / "extract_cann.py",
        "--platform-only",
        "--check",
        "--cann-root",
        package,
        "--profile",
        profile,
        "--out",
    ]
    out = tmp_path / "ini"
    subprocess.run([*cmd, out], check=True)
    summary = json.loads((out / "summary.json").read_text())
    assert summary["comparisons"] == 9 and summary["mismatches"] == 0
    assert (
        not summary["known_consumption_mapping"] and not summary["silicon_calibrated"]
    )
    assert not (out / "select_config").exists()
    assert subprocess.run([*cmd, out], capture_output=True).returncode != 0
    profile.write_text(profile.read_text().replace("clock_ghz: 1.2", "clock_ghz: 1.4"))
    assert subprocess.run([*cmd, tmp_path / "changed"]).returncode == 1
    assert ini.read_text() == text + "ddr_write_rate=64\n"
