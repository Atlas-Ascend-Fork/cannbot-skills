# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

"""``fused_common`` 的任务装载与输入工具测试。"""

import types

import fused_common


def _touch(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("", encoding="utf-8")
    return path


def test_resolve_sibling_accepts_plain_and_torch_suffix(tmp_path):
    _touch(tmp_path / "0_Op_torch.json")
    assert fused_common.resolve_sibling(str(tmp_path), "0_Op", ".json") == str(
        tmp_path / "0_Op_torch.json")
    assert fused_common.resolve_sibling(str(tmp_path), "0_Op_torch", ".json") == str(
        tmp_path / "0_Op_torch.json")


def test_resolve_sibling_prefers_plain_name(tmp_path):
    _touch(tmp_path / "0_Op.json")
    _touch(tmp_path / "0_Op_torch.json")
    assert fused_common.resolve_sibling(str(tmp_path), "0_Op", ".json") == str(
        tmp_path / "0_Op.json")


def test_resolve_sibling_returns_none_when_absent(tmp_path):
    assert fused_common.resolve_sibling(str(tmp_path), "0_Op", ".json") is None


def test_dist_contract_path_finds_sidecar(tmp_path):
    _touch(tmp_path / "0_Op_torch_dist.json")
    assert fused_common.dist_contract_path(str(tmp_path), "0_Op") == str(
        tmp_path / "0_Op_torch_dist.json")


def test_parse_cases_all_and_ranges():
    assert fused_common.parse_cases("all", 5) == [0, 1, 2, 3, 4]
    assert fused_common.parse_cases("0-2,4", 5) == [0, 1, 2, 4]
    assert fused_common.parse_cases("", 3) == [0, 1, 2]


def test_parse_cases_drops_out_of_range_indices():
    assert fused_common.parse_cases("1,9,-1", 3) == [1]


def test_as_output_list_normalizes_scalar_and_sequence():
    assert fused_common.as_output_list(3) == [3]
    assert fused_common.as_output_list((1, 2)) == [1, 2]
    assert fused_common.as_output_list([1]) == [1]


def test_load_task_cases_prefers_groups():
    mod = types.SimpleNamespace(
        get_input_groups=lambda: [[1, 2], [3, 4]],
        get_inputs=lambda: [9],
    )
    assert fused_common.load_task_cases(mod) == [[1, 2], [3, 4]]


def test_load_task_cases_falls_back_to_single_group():
    mod = types.SimpleNamespace(get_inputs=lambda: [9, 8])
    assert fused_common.load_task_cases(mod) == [[9, 8]]


def test_resolve_output_roles_uses_declarations_and_float_default():
    declared = [{"index": 2, "role": "int"}, {"index": 0, "role": "bool"}]
    assert fused_common.resolve_output_roles(declared, 4) == [
        "bool", "float", "int", "float"]
    assert fused_common.resolve_output_roles(None, 2) == ["float", "float"]


def test_resolve_output_roles_ignores_out_of_range_index():
    assert fused_common.resolve_output_roles([{"index": 7, "role": "int"}], 2) == [
        "float", "float"]


def test_module_sha256_reads_file(tmp_path):
    module_path = _touch(tmp_path / "impl.py")
    assert fused_common.module_sha256(types.SimpleNamespace(__file__=str(module_path))) == (
        fused_common.sha256_file(str(module_path)))
    assert fused_common.module_sha256(types.SimpleNamespace()) == ""


def test_write_and_load_json_round_trip(tmp_path):
    path = tmp_path / "nested" / "result.json"
    fused_common.write_json(str(path), {"ok": True, "名字": "值"})
    assert fused_common.load_json(str(path)) == {"ok": True, "名字": "值"}


def test_clone_inputs_preserves_shared_storage_between_overlapping_views():
    import torch

    base = torch.arange(10, dtype=torch.float32)
    out = fused_common.clone_inputs([base[2:6], base[4:8]])
    assert out[0].untyped_storage().data_ptr() == out[1].untyped_storage().data_ptr()
    out[0][2] = 99.0  # 与原输入重叠位置共享
    assert out[1][0].item() == 99.0
    assert base[4].item() == 4.0  # 原输入未被改写


def test_clone_inputs_handles_tuples_and_non_contiguous_views():
    import torch

    base = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    a = base.t()
    cloned = fused_common.clone_inputs([a])[0]
    assert cloned.shape == a.shape and cloned.stride() == a.stride()
    pair = fused_common.clone_inputs((base[0], base[0][1:3]))
    assert pair[0].untyped_storage().data_ptr() == pair[1].untyped_storage().data_ptr()


def test_load_models_prefers_model_new_and_keeps_model_compat():
    import torch

    class _Base:
        def __init__(self, scale):
            self.scale = scale

        def __call__(self, x):
            return x * self.scale

    class _Impl:
        def __init__(self, scale):
            self.scale = scale

    base = types.SimpleNamespace(
        Model=_Base, get_init_inputs=lambda: [1.0])
    impl_new = types.SimpleNamespace(
        ModelNew=_Impl, get_init_inputs=lambda: [2.0])
    _, new_model = fused_common.load_models(base, impl_new)
    assert isinstance(new_model, _Impl) and new_model.scale == 2.0
    impl_old = types.SimpleNamespace(
        Model=_Base, get_init_inputs=lambda: [3.0])
    _, old_model = fused_common.load_models(base, impl_old)
    assert isinstance(old_model, _Base) and old_model.scale == 3.0
    assert torch


def test_apply_task_binding_merges_task_identity(tmp_path):
    import hashlib
    import json

    op = tmp_path / "work"
    (op / "output").mkdir(parents=True)
    task_text = "# task"
    (op / "tiny.py").write_text(task_text, encoding="utf-8")
    torch_sha = hashlib.sha256(task_text.encode()).hexdigest()
    (op / "output" / ".baseline_anchor.json").write_text(json.dumps({
        "op_name": "tiny", "torch_sha256": torch_sha,
        "input_sha256": torch_sha,
    }), encoding="utf-8")
    result = {"passed_cases": 1}
    fused_common.apply_task_binding(str(op), "tiny", result)
    assert result["passed_cases"] == 1
    assert result.get("input_sha256") == hashlib.sha256(task_text.encode()).hexdigest()
