# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN 'AS IS' BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

"""``dist_contract.py`` 的单元测试：schema、旧格式归一、默认值解析。"""

import json

import pytest

import dist_contract


def _nested_schema():
    return {
        "world_size": 2,
        "backend": "hccl",
        "roles": ["ep"],
        "capacity": {"mode": "fixed", "receive_capacity_factor": "world_size"},
        "delivery": {
            "single_launch_required": True,
            "max_kernel_launches": 1,
            "mode": "fused",
        },
        "test": {
            "harness": "fused",
            "accuracy": {
                "standard": "eco",
                "outputs": [{"index": 0, "role": "float"}, {"index": 1, "role": "int"}],
            },
            "perf": {
                "clock": "npu_event",
                "warmup": 5,
                "iterations": 50,
                "reduction": "rank_max",
                "target_speedup": 1.2,
            },
            "invariants": ["counts_sum", "outputs_finite"],
            "launch": {"max_kernel_launches": 1, "check": "runtime"},
        },
        "env": {"HCCL_CONNECT_TIMEOUT": "600", "MOE_SAVED_RECOMPUTE": "1"},
    }


def _legacy_forward():
    """与存量 level5 任务一致的扁平格式（前向：1 个 launch）。"""
    return {
        "world_size": 2,
        "num_experts": 16,
        "hidden_size": 2048,
        "ffn_size": 768,
        "max_tokens_per_rank": 512,
        "top_k": 8,
        "activation": "swiglu",
        "dtype": "bfloat16",
        "backend": "hccl",
        "nproc_per_node": 2,
        "max_kernel_launches": 1,
        "reference": "torch",
        "baselines": {"torch": True},
        "heap_size_gb": 0,
        "enable_moonep": False,
        "receive_capacity_factor": None,
        "token_transport": "store",
        "fc1_recompute": False,
        "ash_engine": "mte",
    }


def _assert_errors(data, *substrings):
    errors = dist_contract.validate_dist_metadata(data, source="x.json")
    assert errors, "应当校验失败"
    text = "\n".join(errors)
    for substring in substrings:
        assert substring in text


def test_nested_schema_parses():
    contract = dist_contract.parse_dist_contract(_nested_schema(), source="a.json")
    assert contract.world_size == 2
    assert contract.backend == "hccl"
    assert contract.delivery.single_launch_required is True
    assert contract.delivery.max_kernel_launches == 1
    assert contract.delivery.mode == "fused"
    assert contract.test.accuracy.standard == "eco"
    assert [out.role for out in contract.test.accuracy.outputs] == ["float", "int"]
    assert contract.test.perf.target_speedup == pytest.approx(1.2)
    assert contract.env == {"HCCL_CONNECT_TIMEOUT": "600", "MOE_SAVED_RECOMPUTE": "1"}


def test_minimal_contract_uses_documented_defaults():
    contract = dist_contract.parse_dist_contract({"world_size": 1})
    assert contract.backend == dist_contract.DEFAULT_BACKEND
    assert contract.delivery == dist_contract.DeliveryContract()
    assert contract.test.harness == "fused"
    assert contract.test.accuracy.standard == "eco"
    assert [out.role for out in contract.test.accuracy.outputs] == ["float"]
    assert contract.test.perf.warmup == 5
    assert contract.test.perf.iterations == 50
    # 前向任务的缺省时钟是 npu_event（反向任务由 resolve_test_config 取 host_wall）
    assert dist_contract.resolve_test_config(contract)["perf"]["clock"] == "npu_event"
    assert contract.test.perf.reduction == "rank_max"
    assert contract.test.invariants == ()
    assert contract.test.launch.max_kernel_launches is None
    assert contract.test.launch.check == "runtime"
    assert contract.env == {}
    assert contract.roles == ("ep",)


def test_legacy_flat_single_launch_normalizes_to_fused():
    contract = dist_contract.parse_dist_contract(_legacy_forward(), source="fwd.json")
    assert contract.delivery.single_launch_required is True
    assert contract.delivery.max_kernel_launches == 1
    assert contract.delivery.mode == "fused"
    assert contract.topology["num_experts"] == 16
    assert contract.topology["top_k"] == 8
    assert contract.topology["nproc_per_node"] == 2
    assert contract.test.launch.max_kernel_launches == 1


def test_legacy_flat_multi_launch_normalizes_to_multi_kernel():
    data = _legacy_forward()
    data["max_kernel_launches"] = 2
    contract = dist_contract.parse_dist_contract(data)
    assert contract.delivery.single_launch_required is False
    assert contract.delivery.max_kernel_launches == 2
    assert contract.delivery.mode == "multi_kernel"


def test_missing_world_size_is_rejected():
    _assert_errors({"backend": "hccl"}, "world_size")


@pytest.mark.parametrize("value", [0, -1, "2", 2.0, True, None])
def test_world_size_must_be_positive_int(value):
    _assert_errors({"world_size": value}, "world_size")


def test_unknown_backend_is_rejected():
    _assert_errors({"world_size": 1, "backend": "nccl"}, "backend")


def test_bad_delivery_mode_is_rejected():
    data = _nested_schema()
    data["delivery"]["mode"] = "single_kernel"
    _assert_errors(data, "delivery.mode")


def test_single_launch_requires_exactly_one_launch():
    data = _nested_schema()
    data["delivery"]["max_kernel_launches"] = 2
    _assert_errors(data, "single_launch_required=true")


def test_single_launch_requires_fused_mode():
    data = _nested_schema()
    data["delivery"]["mode"] = "host_orchestrated"
    _assert_errors(data, "delivery.mode")


def test_nested_and_flat_launch_counts_must_agree():
    data = _nested_schema()
    data["max_kernel_launches"] = 2
    _assert_errors(data, "不一致")


def test_accuracy_standard_must_be_eco():
    data = _nested_schema()
    data["test"]["accuracy"]["standard"] = "manual-tolerance"
    _assert_errors(data, "test.accuracy.standard")


def test_output_role_is_enumerated():
    data = _nested_schema()
    data["test"]["accuracy"]["outputs"][0]["role"] = "fp32"
    _assert_errors(data, "outputs[0].role")


def test_output_index_must_be_unique():
    data = _nested_schema()
    data["test"]["accuracy"]["outputs"][1]["index"] = 0
    _assert_errors(data, "重复的 index")


def test_output_role_is_required():
    data = _nested_schema()
    del data["test"]["accuracy"]["outputs"][0]["role"]
    _assert_errors(data, "outputs[0].role", "缺少 role")


@pytest.mark.parametrize("warmup", [-1, 1.5, "5"])
def test_warmup_must_be_non_negative_int(warmup):
    data = _nested_schema()
    data["test"]["perf"]["warmup"] = warmup
    _assert_errors(data, "test.perf.warmup")


@pytest.mark.parametrize("iterations", [0, -5, "50"])
def test_iterations_must_be_positive_int(iterations):
    data = _nested_schema()
    data["test"]["perf"]["iterations"] = iterations
    _assert_errors(data, "test.perf.iterations")


@pytest.mark.parametrize("clock", ["cpu_timer", ""])
def test_unknown_clock_is_rejected(clock):
    data = _nested_schema()
    data["test"]["perf"]["clock"] = clock
    _assert_errors(data, "test.perf.clock")


@pytest.mark.parametrize("target", [0, -1.0, "1", True])
def test_target_speedup_must_be_positive_number_or_null(target):
    data = _nested_schema()
    data["test"]["perf"]["target_speedup"] = target
    _assert_errors(data, "test.perf.target_speedup")


def test_unknown_invariant_is_rejected():
    data = _nested_schema()
    data["test"]["invariants"] = ["counts_sum", "no_duplicate_tokens"]
    _assert_errors(data, "test.invariants")


def test_launch_check_is_enumerated():
    data = _nested_schema()
    data["test"]["launch"]["check"] = "profiler"
    _assert_errors(data, "test.launch.check")


def test_test_launch_must_agree_with_delivery():
    data = _nested_schema()
    data["test"]["launch"]["max_kernel_launches"] = 2
    _assert_errors(data, "test.launch.max_kernel_launches", "不一致")


def test_env_key_whitelist():
    data = _nested_schema()
    data["env"]["ASCEND_RT_VISIBLE_DEVICES"] = "0,1"
    _assert_errors(data, "env.ASCEND_RT_VISIBLE_DEVICES", "白名单")


def test_env_values_must_be_scalar():
    data = _nested_schema()
    data["env"]["HCCL_BUFFSIZE"] = {"nested": 1}
    _assert_errors(data, "env.HCCL_BUFFSIZE")


def test_capacity_mode_is_enumerated():
    data = _nested_schema()
    data["capacity"]["mode"] = "elastic"
    _assert_errors(data, "capacity.mode")


@pytest.mark.parametrize("factor", [0, -1, ""])
def test_capacity_factor_must_be_positive(factor):
    data = _nested_schema()
    data["capacity"]["receive_capacity_factor"] = factor
    _assert_errors(data, "capacity.receive_capacity_factor")


def test_top_k_must_not_exceed_num_experts():
    data = _legacy_forward()
    data["top_k"] = 17
    _assert_errors(data, "top_k")


def test_nproc_must_equal_world_size():
    data = _legacy_forward()
    data["nproc_per_node"] = 4
    _assert_errors(data, "nproc_per_node")


def test_topology_dtype_is_enumerated():
    data = _legacy_forward()
    data["dtype"] = "float8"
    _assert_errors(data, "dtype")


def test_topology_positive_int_fields():
    data = _legacy_forward()
    data["hidden_size"] = 0
    _assert_errors(data, "hidden_size")


def test_validate_accepts_non_dict():
    errors = dist_contract.validate_dist_metadata([1, 2])
    assert errors and "顶层" in errors[0]


def test_parse_raises_with_aggregated_errors():
    with pytest.raises(dist_contract.DistContractError) as excinfo:
        dist_contract.parse_dist_contract({"world_size": 0, "backend": "nccl"})
    assert "world_size" in str(excinfo.value)
    assert "backend" in str(excinfo.value)
    assert len(excinfo.value.errors) >= 2


def test_dist_path_for(tmp_path):
    task = tmp_path / "0_Op.py"
    task.write_text("class Model: pass\n", encoding="utf-8")
    assert dist_contract.dist_path_for(str(task)) is None

    dist = tmp_path / "0_Op_dist.json"
    dist.write_text("{}", encoding="utf-8")
    assert dist_contract.dist_path_for(str(task)) == str(dist)
    assert dist_contract.dist_path_for(str(dist)) is None


def test_load_dist_contract(tmp_path):
    dist = tmp_path / "op_dist.json"
    dist.write_text(json.dumps(_nested_schema()), encoding="utf-8")
    contract = dist_contract.load_dist_contract(str(dist))
    assert contract.source == "op_dist.json"
    assert contract.delivery.mode == "fused"


def test_load_missing_file_raises(tmp_path):
    with pytest.raises(dist_contract.DistContractError):
        dist_contract.load_dist_contract(str(tmp_path / "missing_dist.json"))


def test_load_bad_json_raises(tmp_path):
    dist = tmp_path / "bad_dist.json"
    dist.write_text("{not json", encoding="utf-8")
    with pytest.raises(dist_contract.DistContractError) as excinfo:
        dist_contract.load_dist_contract(str(dist))
    assert "JSON" in str(excinfo.value)


def test_resolve_test_config_default_target_is_baseline_relative():
    config = dist_contract.resolve_test_config(
        dist_contract.parse_dist_contract({"world_size": 2})
    )
    assert config["perf"]["target_speedup"] == 1.0
    assert config["perf"]["threshold_source"] == "default:baseline-relative"
    assert config["accuracy"]["standard"] == "eco"
    assert config["accuracy"]["outputs"] == [{"index": 0, "role": "float"}]


def test_resolve_test_config_task_override_marks_source():
    config = dist_contract.resolve_test_config(
        dist_contract.parse_dist_contract(_nested_schema())
    )
    assert config["perf"]["target_speedup"] == pytest.approx(1.2)
    assert config["perf"]["threshold_source"] == "task"
    assert config["invariants"] == ["counts_sum", "outputs_finite"]
    assert config["launch"] == {"max_kernel_launches": 1, "check": "runtime"}


def test_top_level_accuracy_is_forbidden():
    """旧 schema v1 的 fwd/bwd 容差字段不得回流。"""
    data = _nested_schema()
    data["accuracy"] = {"fwd": [4e-2, 4e-2], "bwd": [2e-2, 1e-2], "compare": "fp32"}
    _assert_errors(data, "accuracy", "test")


def test_top_level_perf_is_forbidden():
    data = _nested_schema()
    data["perf"] = {"reduce": "rank_max", "baselines": ["torch"]}
    _assert_errors(data, "perf", "test")


def test_accuracy_tolerance_keys_are_forbidden():
    data = _nested_schema()
    data["test"]["accuracy"]["rtol"] = 1e-3
    _assert_errors(data, "test.accuracy.rtol", "未知字段")


def test_unknown_test_section_is_forbidden():
    data = _nested_schema()
    data["test"]["timeout_s"] = 60
    _assert_errors(data, "test.timeout_s", "未知字段")


def test_unknown_delivery_field_is_forbidden():
    data = _nested_schema()
    data["delivery"]["launch_timeout_s"] = 30
    _assert_errors(data, "delivery.launch_timeout_s", "未知字段")


def test_delivery_contract_for_precheck():
    contract = dist_contract.parse_dist_contract(_legacy_forward())
    assert dist_contract.delivery_contract(contract) == {
        "single_launch_required": True,
        "max_kernel_launches": 1,
        "mode": "fused",
    }


def test_find_dist_contract(tmp_path):
    assert dist_contract.find_dist_contract(str(tmp_path)) is None
    (tmp_path / "a_dist.json").write_text("{}", encoding="utf-8")
    assert dist_contract.find_dist_contract(str(tmp_path)) == str(tmp_path / "a_dist.json")


def test_find_dist_contract_rejects_multiple(tmp_path):
    (tmp_path / "a_dist.json").write_text("{}", encoding="utf-8")
    (tmp_path / "b_dist.json").write_text("{}", encoding="utf-8")
    with pytest.raises(dist_contract.DistContractError) as excinfo:
        dist_contract.find_dist_contract(str(tmp_path))
    assert "多个" in str(excinfo.value)


def test_outputs_must_be_a_list_and_never_crash():
    """非数组 outputs 只能报结构化错误，不能抛 TypeError 绕过 DistContractError 分支。"""
    data = _nested_schema()
    data["test"]["accuracy"]["outputs"] = 1
    errors = dist_contract.validate_dist_metadata(data)
    assert any("必须为非空数组" in item for item in errors)
    with pytest.raises(dist_contract.DistContractError):
        dist_contract.parse_dist_contract(data)


def test_default_clock_is_host_wall_for_backward_tasks():
    """反向任务按文档默认 host_wall；前向仍是 npu_event。"""
    forward = _nested_schema()
    forward["test"]["perf"].pop("clock", None)
    contract = dist_contract.parse_dist_contract(forward)
    assert dist_contract.resolve_test_config(contract)["perf"]["clock"] == (
        dist_contract.DEFAULT_CLOCK
    )

    backward = _nested_schema()
    backward["test"]["perf"].pop("clock", None)
    backward["backward"] = True
    contract = dist_contract.parse_dist_contract(backward)
    assert dist_contract.resolve_test_config(contract)["perf"]["clock"] == "host_wall"
