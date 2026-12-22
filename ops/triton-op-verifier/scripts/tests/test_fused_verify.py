# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

"""``fused_verify`` 的比对、不变量、跨 rank 汇总与失败即停语义。

全部在 CPU 上执行；进程组用同构替身，不触碰 HCCL/torch_npu。
"""

import os
import types

import pytest
import torch

import fused_common
import fused_verify


class _FakeGroup:
    def __init__(self, world_size=1, payloads=None):
        self._world_size = world_size
        self.payloads = payloads

    def get_rank(self):
        return 0

    def get_world_size(self):
        return self._world_size

    def all_gather_object(self, out, obj):
        if self.payloads is None:
            out[:] = [obj] * self.get_world_size()
        else:
            out[:] = list(self.payloads)

    def destroy_process_group(self):
        return None


def _cfg(outputs=None, invariants=()):
    return {
        "harness": "fused",
        "accuracy": {"standard": "eco", "outputs": outputs or []},
        "perf": {"clock": "npu_event", "warmup": 5, "iterations": 50,
                 "reduction": "rank_max", "target_speedup": 1.0,
                 "threshold_source": "default:baseline-relative"},
        "invariants": list(invariants),
        "launch": {"max_kernel_launches": None, "check": "static"},
    }


class _ScaleModel:
    def __init__(self, scale=1.0, dtype=None):
        self.scale = scale
        self.dtype = dtype

    def __call__(self, x):
        out = x * self.scale
        if self.dtype is not None:
            if self.dtype == torch.bool:
                out = out > 0
            else:
                out = out.to(self.dtype)
        return out


def _task_module(cases, scale=1.0, dtype=None, stats=None):
    def get_init_inputs():
        return [scale, dtype]

    def get_input_groups():
        return cases

    namespace = types.SimpleNamespace(Model=_ScaleModel)
    namespace.get_init_inputs = get_init_inputs
    namespace.get_input_groups = get_input_groups
    if stats is not None:
        namespace.get_dist_invariants = lambda: stats
    return namespace


class _Args:
    op_name = "0_Op"
    cases = "all"
    impl_name = "triton_ascend_impl"


def test_single_rank_group_is_identity():
    group = fused_verify._SingleRankGroup()
    out = [None]
    group.all_gather_object(out, {"status": "PASS"})
    assert out == [{"status": "PASS"}]
    assert group.get_world_size() == 1


def test_outputs_finite_flags_nan_and_ignores_integer():
    good = torch.tensor([1.0, 2.0])
    bad = torch.tensor([1.0, float("nan")])
    ints = torch.tensor([1, 2], dtype=torch.int32)
    assert fused_verify._check_outputs_finite([good, ints]) == []
    assert fused_verify._check_outputs_finite([bad]) == ["out[0] 含 NaN/Inf"]


def test_counts_sum_accepts_matching_totals():
    errors = []
    fused_verify._check_counts_sum(
        {"send_counts": torch.tensor([4, 4]), "num_tokens": 4, "top_k": 2}, errors)
    assert errors == []


def test_counts_sum_reports_mismatch():
    errors = []
    fused_verify._check_counts_sum(
        {"send_counts": torch.tensor([3, 4]), "num_tokens": 4, "top_k": 2}, errors)
    assert "counts_sum 违反" in errors[0]


def test_counts_sum_requires_stat_keys():
    errors = []
    fused_verify._check_counts_sum({"send_counts": [1]}, errors)
    assert "send_counts/num_tokens/top_k" in errors[0]


def test_counts_all_ranks_equal_accepts_uniform_counts():
    errors = []
    fused_verify._check_counts_all_ranks_equal(
        {"send_counts": [4, 4]}, errors, _FakeGroup(2), 2)
    assert errors == []


def test_counts_all_ranks_equal_reports_rank_difference():
    errors = []
    group = _FakeGroup(2, payloads=[
        {"has_counts": True, "counts": [4, 4]},
        {"has_counts": True, "counts": [5, 3]},
    ])
    fused_verify._check_counts_all_ranks_equal(
        {"send_counts": [4, 4]}, errors, group, 2)
    assert "rank0=[4, 4] rank1=[5, 3]" in errors[0]


def test_counts_all_ranks_equal_aligns_when_one_rank_lacks_counts():
    """缺席的 rank 也必须参与集合调用，否则 gather 两侧对不齐。"""
    errors = []
    calls = []

    class _Recorder(_FakeGroup):
        def all_gather_object(self, out, obj):
            calls.append(dict(obj))
            super().all_gather_object(out, obj)

    group = _Recorder(2)
    fused_verify._check_counts_all_ranks_equal(None, errors, group, 2, "no stats")
    assert len(calls) == 1, "缺 counts 也必须在同一轮 gather 里"
    assert calls[0]["has_counts"] is False
    assert "缺失 rank: [0, 1]" in errors[0]


def test_invariants_require_stats_provider():
    errors = fused_verify.check_invariants(
        ["counts_sum"], [], types.SimpleNamespace(), types.SimpleNamespace(),
        _FakeGroup(), 1)
    assert "get_dist_invariants()" in errors[0]


def test_invariants_collective_counts_runs_even_without_stats():
    """stats 为 None 时 counts_all_ranks_equal 也必须进 gather 对齐。"""
    calls = []

    class _Recorder(_FakeGroup):
        def all_gather_object(self, out, obj):
            calls.append(dict(obj))
            super().all_gather_object(out, obj)

    errors = fused_verify.check_invariants(
        ["counts_all_ranks_equal"], [], types.SimpleNamespace(),
        types.SimpleNamespace(), _Recorder(2), 2)
    assert len(calls) == 1, "缺 stats 的 rank 也必须进入集合调用"
    assert calls[0]["has_counts"] is False
    assert any("get_dist_invariants()" in e for e in errors)


def test_run_verify_rank_lacking_stats_still_aligns_collective():
    """run_verify 层：仅 rank1 的 get_dist_invariants 返回 None 时，两侧集合调用顺序必须一致，不能出现 KeyError: status / Connection closed。"""
    cases = [[torch.tensor([1.0])]]

    class _Group(_FakeGroup):
        def __init__(self, world_size=2):
            super().__init__(world_size)
            self.phase = 0
            self.payloads_seen = []

        def all_gather_object(self, out, obj):
            self.phase += 1
            self.payloads_seen.append(dict(obj))
            if self.phase == 1:
                # 前向 ready 汇总：两个 rank 都成功 ready
                out[:] = [{"ready": True}, {"ready": True}]
            elif self.phase == 2:
                # counts gather：对端 rank1 无 stats -> has_counts=False
                out[:] = [dict(obj), {"has_counts": False, "counts": None}]
            else:
                out[:] = [obj] * self.get_world_size()

    # 本 rank 的 get_dist_invariants() 返回 None（rank1 的实测表现）
    no_stats = types.SimpleNamespace(
        Model=_ScaleModel,
        get_init_inputs=lambda: [1.0, None],
        get_input_groups=lambda: cases,
        get_dist_invariants=lambda: None,
    )
    group = _Group(2)
    result, ok = fused_verify.run_verify(
        _Args(), group, "cpu", _task_module(cases), no_stats,
        _cfg(invariants=["counts_all_ranks_equal"]))
    assert not ok
    assert result["cases"][0]["status"] == "FAIL"
    # 本 rank 与对端都在缺失名单里；关键是不越序进入状态汇总
    assert "缺失 rank: [0, 1]" in result["cases"][0]["error"]
    assert "KeyError" not in result["cases"][0]["error"]
    # 集合调用顺序一致：ready -> counts gather -> case 状态汇总
    assert group.phase >= 3
    assert "has_counts" in group.payloads_seen[1]
    assert "status" in group.payloads_seen[2]


def test_invariants_run_fixed_set_only():
    impl = types.SimpleNamespace(get_dist_invariants=lambda: {
        "send_counts": [4, 4], "num_tokens": 4, "top_k": 2})
    errors = fused_verify.check_invariants(
        ["counts_sum", "outputs_finite"], [torch.tensor([1.0])], impl, impl,
        _FakeGroup(), 1)
    assert errors == []


def test_compare_outputs_uses_declared_roles():
    golden = torch.tensor([1.0, 2.0])
    near = torch.tensor([1.0, 2.0 + 1e-4])
    far = torch.tensor([1.0, 3.0])
    ok, worst, ratio, errors = fused_verify._compare_outputs([golden], [near], ["float"])
    assert ok and ratio == 1.0 and errors == []
    assert worst < 1e-3
    ok, _, _, errors = fused_verify._compare_outputs([golden], [far], ["float"])
    assert not ok and "out[0]" in errors[0]


def test_compare_outputs_int_role_is_strict():
    golden = torch.tensor([1, 2], dtype=torch.int32)
    actual = torch.tensor([1, 3], dtype=torch.int32)
    ok, _, _, errors = fused_verify._compare_outputs([golden], [actual], ["int"])
    assert not ok and errors


def test_compare_outputs_bool_role_is_strict():
    golden = torch.tensor([True, False])
    actual = torch.tensor([True, True])
    ok, _, _, errors = fused_verify._compare_outputs([golden], [actual], ["bool"])
    assert not ok and errors


def test_compare_outputs_rejects_count_mismatch():
    ok, worst, ratio, errors = fused_verify._compare_outputs(
        [torch.tensor([1.0])], [torch.tensor([1.0]), torch.tensor([1.0])], ["float"])
    assert not ok and worst == float("inf")
    assert ratio == 0.0
    assert "输出个数不一致" in errors[0]


def test_run_verify_passes_identical_impl():
    cases = [[torch.tensor([1.0, 2.0])], [torch.tensor([3.0])]]
    base = _task_module(cases)
    result, ok = fused_verify.run_verify(
        _Args(), _FakeGroup(), "cpu", base, base, _cfg())
    assert ok
    assert result["total_cases"] == 2
    assert result["passed_cases"] == 2
    assert result["failed_cases"] == 0
    assert result["harness"] == "fused"
    assert result["accuracy_standard"] == "eco-open-source"
    assert result["golden_device_used"] == "npu"
    assert result["cases"][0]["per_rank"][0]["status"] == "PASS"


def test_run_verify_failure_aborts_remaining_cases():
    cases = [[torch.tensor([1.0])], [torch.tensor([2.0])]]
    base = _task_module(cases)
    impl = _task_module(cases, scale=2.0)
    result, ok = fused_verify.run_verify(
        _Args(), _FakeGroup(), "cpu", base, impl, _cfg())
    assert not ok
    assert result["failed_cases"] == 2
    assert result["cases"][0]["status"] == "FAIL"
    assert result["cases"][1]["status"] == "SKIPPED"
    assert "前序 case" in result["failures"][1]["error"]


def test_run_verify_applies_int_role():
    cases = [[torch.tensor([1.0, 2.0])]]
    base = _task_module(cases, dtype=torch.int32)
    impl = _task_module(cases, scale=1.0, dtype=torch.int32)
    _result, ok = fused_verify.run_verify(
        _Args(), _FakeGroup(), "cpu", base, impl,
        _cfg(outputs=[{"index": 0, "role": "int"}]))
    assert ok


def test_run_verify_invariant_failure_marks_case_failed():
    cases = [[torch.tensor([1.0])]]
    stats = {"send_counts": [1], "num_tokens": 4, "top_k": 2}
    base = _task_module(cases)
    impl = _task_module(cases, stats=stats)
    result, ok = fused_verify.run_verify(
        _Args(), _FakeGroup(), "cpu", base, impl, _cfg(invariants=["counts_sum"]))
    assert not ok
    assert "counts_sum 违反" in result["cases"][0]["error"]


def test_run_verify_rejects_empty_case_selection():
    cases = [[torch.tensor([1.0])]]
    base = _task_module(cases)
    args = _Args()
    args.cases = "5"
    with pytest.raises(RuntimeError, match="未选中"):
        fused_verify.run_verify(args, _FakeGroup(), "cpu", base, base, _cfg())


def test_resolve_contract_rejects_world_size_mismatch(tmp_path):
    (tmp_path / "0_Op_dist.json").write_text('{"world_size": 2}', encoding="utf-8")
    with pytest.raises(RuntimeError, match="world_size"):
        fused_verify._resolve_contract(str(tmp_path), "0_Op", 4)


def test_resolve_contract_requires_sidecar(tmp_path):
    with pytest.raises(RuntimeError, match="找不到"):
        fused_verify._resolve_contract(str(tmp_path), "0_Op", 1)


def test_resolve_contract_returns_resolved_config(tmp_path):
    (tmp_path / "0_Op_dist.json").write_text(
        '{"world_size": 2, "test": {"invariants": ["outputs_finite"]}}', encoding="utf-8")
    contract, path = fused_verify._resolve_contract(str(tmp_path), "0_Op", 2)
    assert contract.world_size == 2
    assert path.endswith("0_Op_dist.json")
    assert "outputs_finite" in contract.test.invariants


def test_dist_group_wraps_module_level_accessors():
    """torch.distributed 没有 .world_size/.rank，必须走 get_world_size()/get_rank()。"""

    class _FakeDist:
        def get_rank(self):
            return 1

        def get_world_size(self):
            return 4

        def all_gather_object(self, out, obj):
            out[:] = [obj] * 4

    group = fused_common.DistGroup(_FakeDist())
    assert group.get_rank() == 1
    assert group.get_world_size() == 4
    assert not hasattr(group, "world_size")


def test_apply_contract_env_only_fills_missing_keys(monkeypatch):
    """契约 env 白名单不能覆盖用户在外部显式设置的值。"""
    monkeypatch.delenv("HCCL_CONNECT_TIMEOUT", raising=False)
    contract = types.SimpleNamespace(env={"HCCL_CONNECT_TIMEOUT": 15, "KEEP": True})
    fused_common.apply_contract_env(contract)
    assert os.environ["HCCL_CONNECT_TIMEOUT"] == "15"
    assert os.environ["KEEP"] == "1"
    monkeypatch.setenv("HCCL_CONNECT_TIMEOUT", "99")
    fused_common.apply_contract_env(contract)
    assert os.environ["HCCL_CONNECT_TIMEOUT"] == "99"


def test_run_verify_reports_one_based_case_ids():
    cases = [[torch.tensor([1.0])], [torch.tensor([2.0])]]
    base = _task_module(cases)
    impl = _task_module(cases, scale=2.0)
    result, ok = fused_verify.run_verify(
        _Args(), _FakeGroup(), "cpu", base, impl, _cfg())
    assert not ok
    assert [case["case_idx"] for case in result["cases"]] == [1, 2]


def test_forward_error_skips_collective_invariants_on_other_ranks():
    """某 rank forward 提前抛异常时，其余 rank 不能卡在集合不变量上。"""
    calls = []

    class _Recorder(_FakeGroup):
        def __init__(self, world_size=1):
            super().__init__(world_size)
            self.phase = 0

        def all_gather_object(self, out, obj):
            self.phase += 1
            calls.append(dict(obj))
            if self.phase == 1:
                out[:] = [{"ready": True}, {"ready": False}]
            else:
                out[:] = [obj] * self.get_world_size()


    def boom(self, x):
        raise KeyError("status")

    class _BoomModel:
        def __init__(self, scale=1.0, dtype=None):
            pass

        def __call__(self, x):
            raise KeyError("status")

    cases = [[torch.tensor([1.0])]]
    base = _task_module(cases)
    impl = _task_module(cases)
    impl.Model = _BoomModel
    # 另起一个 2-rank 组：rank0 正常 ready，rank1 在 forward 前失败

    class _Group(_Recorder):
        def get_world_size(self):
            return 2
    group = _Group(2)
    result, ok = fused_verify.run_verify(
        _Args(), group, "cpu", base, impl, _cfg(invariants=["counts_sum"]))
    assert not ok
    assert result["cases"][0]["status"] == "ERROR"
    assert any("ready" in call for call in calls)


def test_run_verify_preserves_shared_storage_for_impl_alias_check():
    base_t = torch.arange(10, dtype=torch.float32)
    shared = base_t[2:6]
    view = base_t[4:8]

    class _Golden:
        def __init__(self, scale=1.0, dtype=None):
            pass

        def __call__(self, a, b):
            a[2] = 99.0
            return b

    class _Impl:
        def __init__(self, scale=1.0, dtype=None):
            pass

        def __call__(self, a, b):
            return b  # 漏写 a[2] 的共享写

    base = _task_module([[shared, view]])
    base.Model = _Golden
    impl = _task_module([[shared, view]])
    impl.Model = _Impl
    result, ok = fused_verify.run_verify(
        _Args(), _FakeGroup(), "cpu", base, impl, _cfg())
    assert not ok
