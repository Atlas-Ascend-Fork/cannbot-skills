# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

"""``fused_bench`` 的计时协议、统计、加速比分类与 launch 计数。

计时协议用注入的假 timer / event，全部在 CPU 上执行。
"""

import types

import pytest
import torch

import fused_bench
import fused_common


class _FakeEvent:
    def __init__(self, elapsed=2.5):
        self.elapsed = elapsed

    def record(self, stream):
        return None

    def synchronize(self):
        return None

    def elapsed_time(self, other):
        return self.elapsed


def _cfg(warmup=1, iterations=3, clock="host_wall", target=1.0, max_launch=None):
    return {
        "harness": "fused",
        "accuracy": {"standard": "eco", "outputs": []},
        "perf": {
            "clock": clock, "warmup": warmup, "iterations": iterations,
            "reduction": "rank_max", "target_speedup": target,
            "threshold_source": "default:baseline-relative",
        },
        "invariants": [],
        "launch": {"max_kernel_launches": max_launch, "check": "runtime"},
    }


class _Args:
    def __init__(self, cases="all", stage="fused", check_launch_count=False,
                 clock=None, warmup=None, iterations=None, output=None):
        self.op_name = "0_Op"
        self.verify_dir = "/tmp"
        self.cases = cases
        self.stage = stage
        self.check_launch_count = check_launch_count
        self.clock = clock
        self.warmup = warmup
        self.iterations = iterations
        self.output = output


def _task_module(cases, scale=1.0, kernel_names=None):
    class _Model:
        def __init__(self, factor):
            self.factor = factor

        def __call__(self, x):
            return x * self.factor

    def get_init_inputs():
        return [scale]

    def get_input_groups():
        return cases

    namespace = types.SimpleNamespace(Model=_Model)
    namespace.get_init_inputs = get_init_inputs
    namespace.get_input_groups = get_input_groups
    if kernel_names is not None:
        namespace.DIST_KERNEL_NAMES = kernel_names
    return namespace


class _FakeRunner:
    """按调用次序交替返回 candidate=5ms / baseline=10ms。"""

    def __init__(self, spec, *, device, group):
        self.spec = spec
        self.group = group
        self.calls = 0
        self.fail_on_call = None

    def measure(self, fn):
        self.calls += 1
        if self.fail_on_call is not None and self.calls == self.fail_on_call:
            raise RuntimeError("boom")
        fn()
        median = 5.0 if self.calls % 2 else 10.0
        stats = {"min": median, "max": median, "mean": median,
                 "median": median, "p95": median}
        return {"samples_ms": [median], "local_samples_ms": [median],
                "stats": stats, "local_stats": stats,
                "raw_stats": stats, "raw_local_stats": stats}

    def _rank_reduce(self, value_ms):
        return value_ms

    def reduce_launch_count(self, value):
        # 计数不再复用计时归约策略，测试替身单独提供 MAX 语义
        return float(value)


@pytest.mark.parametrize("field,value", [("warmup", -1), ("iterations", 0)])
def test_timing_spec_rejects_invalid_counts(field, value):
    kwargs = {"warmup": 5, "iterations": 50, field: value}
    with pytest.raises(ValueError):
        fused_bench.TimingSpec(**kwargs)


@pytest.mark.parametrize("clock", ["", "cpu", "cuda"])
def test_timing_spec_rejects_unknown_clock(clock):
    with pytest.raises(ValueError, match="clock"):
        fused_bench.TimingSpec(clock=clock)


def test_timing_spec_as_dict_is_serializable():
    spec = fused_bench.TimingSpec(warmup=2, iterations=7, clock="npu_event")
    assert spec.as_dict() == {
        "warmup": 2, "iterations": 7, "clock": "npu_event", "reduction": "rank_max"}


def test_summarize_samples_matches_baseline_statistics():
    stats = fused_bench.summarize_samples([1.0, 2.0, 3.0, 100.0])
    assert stats == {"min": 1.0, "max": 100.0, "mean": 26.5,
                     "median": 2.5, "p95": 100.0}


def test_summarize_samples_rejects_empty():
    with pytest.raises(ValueError, match="计时样本"):
        fused_bench.summarize_samples([])


def _timer_from(values):
    iterator = iter(values)
    return lambda: next(iterator)


def test_host_wall_measures_and_reduces_per_iteration():
    spec = fused_bench.TimingSpec(warmup=1, iterations=2, clock="host_wall")
    calls = {"count": 0}

    def fn():
        calls["count"] += 1

    timer = _timer_from([0.0, 0.001, 1.0, 1.002])
    runner = fused_bench.TimingRunner(
        spec, device="cpu", group=fused_common.SingleRankGroup(),
        synchronize=lambda: None, device_synchronize=lambda: None, timer=timer)
    result = runner.measure(fn)
    assert calls["count"] == 3
    assert result["samples_ms"] == pytest.approx([1.0, 2.0])
    assert result["local_samples_ms"] == pytest.approx([1.0, 2.0])
    assert result["stats"]["median"] == 1.5


def test_npu_event_clock_collects_event_elapsed_time():
    spec = fused_bench.TimingSpec(warmup=0, iterations=2, clock="npu_event")
    runner = fused_bench.TimingRunner(
        spec, device="cpu", group=fused_common.SingleRankGroup(),
        synchronize=lambda: None, event_factory=_FakeEvent,
        stream_factory=lambda: None)
    result = runner.measure(lambda: None)
    assert result["samples_ms"] == [2.5, 2.5]


def test_rank_reduce_is_identity_for_single_rank():
    runner = fused_bench.TimingRunner(
        fused_bench.TimingSpec(), device="cpu",
        group=fused_common.SingleRankGroup(),
        synchronize=lambda: None, device_synchronize=lambda: None)
    assert runner._rank_reduce(3.5) == 3.5


def test_case_speedup_handles_zero_and_abnormal_values():
    assert fused_bench._case_speedup({"median": 10.0}, {"median": 5.0}) == 2.0
    assert fused_bench._case_speedup({"median": 10.0}, {"median": 0.0}) == float("inf")
    assert fused_bench._case_speedup({"median": 0.0}, {"median": 0.0}) is None


def test_count_kernel_launches_matches_symbol_substrings(tmp_path):
    csv_path = tmp_path / "kernel_details.csv"
    csv_path.write_text(
        "Name,Type\nmega_moe_fwd_kernel,moe\nother_kernel,other\n"
        "mega_moe_fwd_kernel_2,moe\n",
        encoding="utf-8",
    )
    assert fused_bench.count_kernel_launches(str(csv_path), ["mega_moe_fwd_kernel"]) == 2
    assert fused_bench.count_kernel_launches(str(csv_path), ["absent"]) == 0


def test_count_kernel_launches_requires_names(tmp_path):
    csv_path = tmp_path / "kernel_details.csv"
    csv_path.write_text("Name\nkernel\n", encoding="utf-8")
    with pytest.raises(ValueError, match="kernel_names"):
        fused_bench.count_kernel_launches(str(csv_path), [])


def test_kernel_names_for_requires_declared_symbols():
    assert fused_bench.kernel_names_for(
        types.SimpleNamespace(DIST_KERNEL_NAMES=("k1", "k2"))) == ("k1", "k2")
    with pytest.raises(RuntimeError, match="DIST_KERNEL_NAMES"):
        fused_bench.kernel_names_for(types.SimpleNamespace())
    with pytest.raises(RuntimeError, match="非空字符串"):
        fused_bench.kernel_names_for(types.SimpleNamespace(DIST_KERNEL_NAMES=[""]))


def test_kernel_csv_candidates_finds_profiler_output(tmp_path):
    nested = tmp_path / "run" / "ASCEND_PROFILER_OUTPUT"
    nested.mkdir(parents=True)
    (nested / "kernel_details.csv").write_text("Name\nk\n", encoding="utf-8")
    assert fused_bench._kernel_csv_candidates(str(tmp_path)) == [
        str(nested / "kernel_details.csv")]


def test_run_bench_reports_geomean_and_target(monkeypatch):
    monkeypatch.setattr(fused_bench, "TimingRunner", _FakeRunner)
    cases = [[torch.tensor([1.0])], [torch.tensor([2.0])]]
    base = _task_module(cases)
    result, state = fused_bench.run_bench(
        _Args(), fused_common.SingleRankGroup(), "cpu", base, base, _cfg())
    assert not state["failed"] and not state["contract_conflict"]
    assert result["total_cases"] == 2
    assert result["speedup_vs_torch"] == 2.0
    assert result["thresholds"]["target_reached"] is True
    assert result["thresholds"]["threshold_source"] == "default:baseline-relative"
    assert result["per_shape_results"][0]["per_rank"][0]["rank"] == 0
    assert result["per_shape_results"][0]["implementation_stats"]["median"] == 5.0


def test_run_bench_marks_failure_and_skips_remaining(monkeypatch):
    runner = _FakeRunner
    monkeypatch.setattr(fused_bench, "TimingRunner", runner)
    base = _task_module([[torch.tensor([1.0])], [torch.tensor([2.0])]])

    def broken_init(self, spec, *, device, group):
        _FakeRunner.__init__(self, spec, device=device, group=group)
        self.fail_on_call = 1

    monkeypatch.setattr(fused_bench, "TimingRunner", type(
        "BrokenRunner", (_FakeRunner,), {"__init__": broken_init}))
    result, state = fused_bench.run_bench(
        _Args(), fused_common.SingleRankGroup(), "cpu", base, base, _cfg())
    assert state["failed"]
    assert result["failed_cases"] == 2  # FAIL + SKIPPED 均不计入 passed
    assert result["per_shape_results"][1]["status"] == "skipped"
    assert "未执行" in result["per_shape_results"][1]["error_msg"]


def test_run_bench_multi_kernel_stage_enforces_floor(monkeypatch):
    class SlowRunner(_FakeRunner):
        def measure(self, fn):
            self.calls += 1
            fn()
            median = 20.0 if self.calls % 2 else 10.0
            stats = {"min": median, "max": median, "mean": median,
                     "median": median, "p95": median}
            return {"samples_ms": [median], "local_samples_ms": [median],
                    "stats": stats, "local_stats": stats,
                    "raw_stats": stats, "raw_local_stats": stats}

    monkeypatch.setattr(fused_bench, "TimingRunner", SlowRunner)
    base = _task_module([[torch.tensor([1.0])]])
    result, state = fused_bench.run_bench(
        _Args(stage="multi_kernel"), fused_common.SingleRankGroup(),
        "cpu", base, base, _cfg())
    assert state["contract_conflict"]
    assert result["contract_conflict"]
    assert result["speedup_vs_torch"] == 0.5


def test_run_bench_launch_count_over_max_is_a_conflict(monkeypatch, tmp_path):
    monkeypatch.setattr(fused_bench, "TimingRunner", _FakeRunner)
    csv_path = tmp_path / "kernel_details.csv"
    csv_path.write_text("Name\nk\na\n", encoding="utf-8")
    monkeypatch.setattr(fused_bench, "_profile_kernel_launches",
                        lambda fn, profile_dir: str(csv_path))
    base = _task_module([[torch.tensor([1.0])]], kernel_names=("k", "a"))
    result, state = fused_bench.run_bench(
        _Args(check_launch_count=True), fused_common.SingleRankGroup(),
        "cpu", base, base, _cfg(max_launch=1))
    assert state["launch_mismatch"]
    assert result["per_shape_results"][0]["launch_count"] == 2


def test_run_bench_launch_count_requires_declaration(monkeypatch, tmp_path):
    monkeypatch.setattr(fused_bench, "TimingRunner", _FakeRunner)
    csv_path = tmp_path / "kernel_details.csv"
    csv_path.write_text("Name\nk\n", encoding="utf-8")
    monkeypatch.setattr(fused_bench, "_profile_kernel_launches",
                        lambda fn, profile_dir: str(csv_path))
    base = _task_module([[torch.tensor([1.0])]], kernel_names=("k",))
    result, state = fused_bench.run_bench(
        _Args(check_launch_count=True), fused_common.SingleRankGroup(),
        "cpu", base, base, _cfg(max_launch=None))
    assert state["launch_mismatch"]
    assert "max_kernel_launches" in result["contract_conflict_reason"]


def test_rank_mean_maps_to_a_real_reduce_op():
    """ReduceOp 没有 MEAN：映射到不存在的成员会在启动归约前 AttributeError。"""
    name = fused_bench.REDUCTION_TO_TORCH["rank_mean"]
    assert hasattr(torch.distributed.ReduceOp, name), name


def test_summarize_samples_keeps_raw_precision_by_default():
    """判定必须用未舍入中位数：先舍入会把 0.9298 的比值洗成 1.0。"""
    base = fused_bench.summarize_samples([0.0106] * 50)
    cand = fused_bench.summarize_samples([0.0114] * 50)
    assert base["median"] / cand["median"] < 0.95
    assert fused_bench.rounded_stats(base)["median"] == 0.011


def test_host_wall_synchronizes_each_round():
    """host_wall 每轮起点都要同步 + barrier，否则各 rank 起跑时差计入耗时。"""
    spec = fused_bench.TimingSpec(warmup=0, iterations=3, clock="host_wall")
    synced = {"count": 0}
    timer = _timer_from([0.0, 0.001, 1.0, 1.001, 2.0, 2.001])
    runner = fused_bench.TimingRunner(
        spec, device="cpu", group=fused_common.SingleRankGroup(),
        synchronize=lambda: synced.__setitem__("count", synced["count"] + 1),
        device_synchronize=lambda: None, timer=timer)
    runner.measure(lambda: None)
    assert synced["count"] == 4  # 预热后一次 + 每轮起点一次


def test_launch_count_uses_rank_max_not_timing_reduction():
    """计时策略是 rank_min 时，计数仍须按 MAX 归约，否则 1/3 次启动被放行。"""

    class _TwoRankGroup(fused_common.SingleRankGroup):
        def get_world_size(self):
            return 2

        def all_reduce(self, tensor, op=None, group=None):
            if op is torch.distributed.ReduceOp.MAX:
                tensor[0] = 3.0
            elif op is torch.distributed.ReduceOp.MIN:
                tensor[0] = 1.0

    spec = fused_bench.TimingSpec(reduction="rank_min")
    runner = fused_bench.TimingRunner(
        spec, device="cpu", group=_TwoRankGroup(),
        synchronize=lambda: None, device_synchronize=lambda: None)
    assert runner.reduce_launch_count(3) == 3.0


def test_launch_count_zero_matches_is_a_conflict(monkeypatch, tmp_path):
    """完全没命中 DIST_KERNEL_NAMES 说明没有有效计数证据，不能判通过。"""
    monkeypatch.setattr(fused_bench, "TimingRunner", _FakeRunner)
    csv_path = tmp_path / "kernel_details.csv"
    csv_path.write_text("Name\nother\nanother\n", encoding="utf-8")
    monkeypatch.setattr(fused_bench, "_profile_kernel_launches",
                        lambda fn, profile_dir: str(csv_path))
    base = _task_module([[torch.tensor([1.0])]], kernel_names=("k",))
    result, state = fused_bench.run_bench(
        _Args(check_launch_count=True), fused_common.SingleRankGroup(),
        "cpu", base, base, _cfg(max_launch=1))
    assert state["launch_mismatch"]
    assert "未命中" in result["contract_conflict_reason"]


def test_launch_count_is_collected_for_every_case(monkeypatch, tmp_path):
    """逐 case 采集：首个 case 合规、第二个超限时必须被发现。"""
    monkeypatch.setattr(fused_bench, "TimingRunner", _FakeRunner)
    profiles = [0]

    def fake_profile(fn, profile_dir):
        profiles[0] += 1
        path = tmp_path / f"k{profiles[0]}.csv"
        body = "Name\nk\nk\n" if profiles[0] > 1 else "Name\nk\n"
        path.write_text(body, encoding="utf-8")
        return str(path)

    monkeypatch.setattr(fused_bench, "_profile_kernel_launches", fake_profile)
    base = _task_module(
        [[torch.tensor([1.0])], [torch.tensor([2.0])]], kernel_names=("k",))
    result, state = fused_bench.run_bench(
        _Args(check_launch_count=True), fused_common.SingleRankGroup(),
        "cpu", base, base, _cfg(max_launch=1))
    assert profiles[0] == 2, "每个 case 都要单独计时启动数"
    assert state["launch_mismatch"]
    assert "case 2" in result["contract_conflict_reason"]


def test_run_bench_reports_one_based_case_ids(monkeypatch):
    monkeypatch.setattr(fused_bench, "TimingRunner", _FakeRunner)
    base = _task_module([[torch.tensor([1.0])], [torch.tensor([2.0])]])
    result, _state = fused_bench.run_bench(
        _Args(), fused_common.SingleRankGroup(), "cpu", base, base, _cfg())
    assert [row["case_idx"] for row in result["per_shape_results"]] == [1, 2]


def test_contract_conflict_flag_matches_launch_mismatch(monkeypatch, tmp_path):
    monkeypatch.setattr(fused_bench, "TimingRunner", _FakeRunner)
    csv_path = tmp_path / "kernel_details.csv"
    csv_path.write_text("Name\nk\nk\n", encoding="utf-8")
    monkeypatch.setattr(fused_bench, "_profile_kernel_launches",
                        lambda fn, profile_dir: str(csv_path))
    base = _task_module([[torch.tensor([1.0])]], kernel_names=("k",))
    result, state = fused_bench.run_bench(
        _Args(check_launch_count=True), fused_common.SingleRankGroup(),
        "cpu", base, base, _cfg(max_launch=1))
    assert state["launch_mismatch"] and result["contract_conflict"]
    assert state["contract_conflict"]


def test_world_size_comes_from_group(monkeypatch):
    monkeypatch.setattr(fused_bench, "TimingRunner", _FakeRunner)
    base = _task_module([[torch.tensor([1.0])]])
    result, _state = fused_bench.run_bench(
        _Args(), fused_common.SingleRankGroup(), "cpu", base, base, _cfg())
    assert result["world_size"] == 1


def test_profile_dir_is_isolated_per_case(monkeypatch, tmp_path):
    monkeypatch.setattr(fused_bench, "TimingRunner", _FakeRunner)
    seen = []

    def fake_profile(fn, profile_dir):
        seen.append(profile_dir)
        path = tmp_path / f"k{len(seen)}.csv"
        path.write_text("Name\nk\n", encoding="utf-8")
        return str(path)

    monkeypatch.setattr(fused_bench, "_profile_kernel_launches", fake_profile)
    base = _task_module([[torch.tensor([1.0])], [torch.tensor([2.0])]],
                        kernel_names=("k",))
    args = _Args(check_launch_count=True, output=str(tmp_path / "perf_result.json"))
    fused_bench.run_bench(args, fused_common.SingleRankGroup(), "cpu", base, base,
                          _cfg(max_launch=1))
    assert len(seen) == 2 and len(set(seen)) == 2
    assert "case1" in seen[0] and "case2" in seen[1]
