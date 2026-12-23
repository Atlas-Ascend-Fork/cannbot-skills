# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

"""``accuracy.py`` 的单元测试：阈值单源、两项 AND、严格角色、与旧实现 parity。

全部用例只用 CPU torch，不需要 NPU / triton。
"""

import random

import accuracy
import eco_limits
import pytest
import torch
import verify


def _bf16(values):
    return torch.tensor(values, dtype=torch.bfloat16)


def test_identical_tensor_passes():
    x = _bf16([0.5, -1.25, 3.0])
    result = accuracy.compare_tensor(x, x.clone(), role="float")
    assert result.ok
    assert result.matched_ratio == pytest.approx(1.0)
    assert result.violation_count == 0


def test_bf16_within_tolerance_passes():
    golden = _bf16([1.0, 2.0, 100.0])
    # bf16: rtol=2^-6=0.015625, atol=0.015625
    actual = _bf16([1.01, 2.02, 101.0])
    assert accuracy.compare_tensor(golden, actual, role="float").ok


def test_bf16_beyond_tolerance_fails():
    golden = _bf16([1.0])
    actual = _bf16([1.1])
    result = accuracy.compare_tensor(golden, actual, role="float")
    assert not result.ok
    assert result.matched_ratio == pytest.approx(0.0)
    assert "matched_ratio" in result.error


def test_matched_ratio_allows_up_to_one_percent():
    n = 1000
    golden = torch.ones(n, dtype=torch.bfloat16)
    actual = golden.clone()
    # 10 个元素失配（1.0%），其余严格相等 → 匹配率 0.99，应通过
    actual[:10] = 2.0
    result = accuracy.compare_tensor(golden, actual, role="float")
    assert result.ok
    assert result.matched_ratio == pytest.approx(0.99)


def test_matched_ratio_over_one_percent_fails():
    n = 1000
    golden = torch.ones(n, dtype=torch.bfloat16)
    actual = golden.clone()
    actual[:11] = 2.0
    result = accuracy.compare_tensor(golden, actual, role="float")
    assert not result.ok
    assert result.matched_ratio == pytest.approx(0.989)


def test_elementwise_cap_and_matched_ratio_are_and():
    """999/1000 匹配（比例达标），但第 1000 个元素超过绝对上限 → 仍失败。"""
    n = 1000
    golden = torch.ones(n, dtype=torch.bfloat16)
    actual = golden.clone()
    actual[-1] = 50.0  # diff=49 > bf16 lim_const=1.0
    result = accuracy.compare_tensor(golden, actual, role="float")
    assert not result.ok
    assert result.matched_ratio == pytest.approx(0.999)
    assert result.violation_count == 1
    assert result.metrics["checks"]["matched_ratio"] is True
    assert result.metrics["checks"]["max_abs_error"] is False


def test_integer_requires_exact_equality():
    golden = torch.tensor([1, 2, 3], dtype=torch.int32)
    actual = torch.tensor([1, 2, 3], dtype=torch.int32)
    assert accuracy.compare_tensor(golden, actual, role="int").ok
    result = accuracy.compare_tensor(golden, torch.tensor([1, 2, 4], dtype=torch.int32), role="int")
    assert not result.ok
    assert result.violation_count == 1


INT64_MIN = -(2 ** 63)
INT64_MAX = 2 ** 63 - 1


def test_int64_extreme_difference_is_not_silently_passed():
    """int64 相减会溢出的两端边界也必须判失配（不能因 abs() 回绕放行）。"""
    golden = torch.tensor([0], dtype=torch.int64)
    actual = torch.tensor([INT64_MIN], dtype=torch.int64)
    result = accuracy.compare_tensor(golden, actual, role="int")
    assert not result.ok
    assert result.violation_count == 1
    assert result.metrics["max_abs_diff"] == 2 ** 63

    swapped = accuracy.compare_tensor(actual, golden, role="int")
    assert not swapped.ok
    assert swapped.violation_count == 1
    assert swapped.metrics["max_abs_diff"] == 2 ** 63


def test_int64_min_max_both_directions():
    """int64 两端（INT64_MIN / INT64_MAX）之间及其自身比较的边界回归。"""
    lo = torch.tensor([INT64_MIN], dtype=torch.int64)
    hi = torch.tensor([INT64_MAX], dtype=torch.int64)
    result = accuracy.compare_tensor(lo, hi, role="int")
    assert not result.ok
    assert result.violation_count == 1
    assert result.metrics["max_abs_diff"] == 2 ** 64 - 1
    swapped = accuracy.compare_tensor(hi, lo, role="int")
    assert not swapped.ok
    assert swapped.violation_count == 1
    assert swapped.metrics["max_abs_diff"] == 2 ** 64 - 1

    same_lo = accuracy.compare_tensor(lo, lo.clone(), role="int")
    assert same_lo.ok and same_lo.violation_count == 0
    same_hi = accuracy.compare_tensor(hi, hi.clone(), role="int")
    assert same_hi.ok and same_hi.violation_count == 0


def test_int64_mixed_mismatch_counts_each_element():
    """混合含边界与相等元素的场景：失配数按逐元素不等统计。"""
    golden = torch.tensor([INT64_MIN, 0, 1], dtype=torch.int64)
    actual = torch.tensor([INT64_MAX, 0, 1], dtype=torch.int64)
    result = accuracy.compare_tensor(golden, actual, role="int")
    assert not result.ok
    assert result.violation_count == 1
    assert result.metrics["max_abs_diff"] == 2 ** 64 - 1
    assert result.matched_ratio == pytest.approx(2 / 3)


def test_bool_requires_exact_equality():
    golden = torch.tensor([True, False, True])
    assert accuracy.compare_tensor(golden, golden.clone(), role="bool").ok
    assert not accuracy.compare_tensor(golden, torch.tensor([True, True, True]), role="bool").ok


def test_role_type_mismatch_is_rejected():
    with pytest.raises(ValueError):
        accuracy.compare_tensor(torch.ones(3), torch.ones(3), role="int")
    with pytest.raises(ValueError):
        accuracy.compare_tensor(torch.ones(3), torch.ones(3), role="bool")
    with pytest.raises(ValueError):
        accuracy.compare_tensor(torch.ones(3), torch.ones(3), role="unknown")


def test_shape_mismatch_fails_without_raising():
    result = accuracy.compare_tensor(torch.zeros(2, 3), torch.zeros(6), role="float")
    assert not result.ok
    assert "shape" in result.error


def test_nan_is_a_failure():
    golden = _bf16([1.0, float("nan")])
    result = accuracy.compare_tensor(golden, golden.clone(), role="float")
    assert not result.ok
    assert "非有限值" in result.error


def test_all_nan_is_a_failure():
    golden = torch.full((4,), float("nan"), dtype=torch.bfloat16)
    result = accuracy.compare_tensor(golden, golden.clone(), role="float")
    assert not result.ok
    assert result.total == 0


def test_strict_requires_full_match():
    n = 1000
    golden = torch.ones(n, dtype=torch.bfloat16)
    actual = golden.clone()
    actual[0] = 2.0  # 匹配率 0.999，eco 默认通过，strict 不通过
    assert accuracy.compare_tensor(golden, actual, role="float").ok
    assert not accuracy.compare_tensor(golden, actual, role="float", strict=True).ok
    assert (
        accuracy.compare_tensor(golden, actual, role="float", strict=True)
        .metrics["required_matched_ratio"]
        == 1.0
    )


def test_fp32_threshold_is_stricter_than_bf16():
    golden = torch.tensor([1.0, 1.0], dtype=torch.float32)
    # fp32: atol=2^-16≈1.53e-5, rtol=2^-10≈9.77e-4
    assert accuracy.compare_tensor(golden, torch.tensor([1.0005, 1.0005]), role="float").ok
    assert not accuracy.compare_tensor(golden, torch.tensor([1.001, 1.001]), role="float").ok


def test_unsupported_dtype_raises():
    golden = torch.zeros(2, dtype=torch.int8)
    with pytest.raises(accuracy.UnsupportedDtypeError):
        accuracy.compare_tensor(golden, golden.clone(), role="float")


def test_thresholds_come_from_eco_limits(monkeypatch):
    """accuracy 不持有阈值副本：改 eco_limits 的 ECO_TOLS 即生效。"""
    golden = torch.tensor([1.0], dtype=torch.float32)
    actual = torch.tensor([2.0], dtype=torch.float32)
    assert not accuracy.compare_tensor(golden, actual, role="float").ok

    monkeypatch.setitem(eco_limits.ECO_TOLS, "float32", (10.0, 10.0, 100.0))
    assert accuracy.compare_tensor(golden, actual, role="float").ok


def _legacy_eco(golden, actual, data_type):
    """抽取前 verify.py 内联实现的逐字复刻，作为 parity 基准。"""
    rtol, atol, _lim_const = eco_limits.get_eco_tols(data_type)
    golden_f = golden.to(torch.float64)
    actual_f = actual.to(torch.float64)
    abs_diff = (actual_f - golden_f).abs()
    abs_golden = golden_f.abs()
    mixed_bound = atol + rtol * abs_golden
    matched_mask = abs_diff <= mixed_bound
    total = matched_mask.numel()
    matched_ratio = float(matched_mask.sum()) / total if total else 1.0
    limit = eco_limits.elementwise_limit(abs_golden, data_type)
    over_count = int((abs_diff > limit).sum())
    ok = matched_ratio >= eco_limits.REQUIRED_MATCHED_RATIO and over_count == 0
    return ok, matched_ratio, over_count


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("scale", [1.0, 10.0, 1000.0])
@pytest.mark.parametrize("seed", range(3))
def test_parity_with_legacy_eco_implementation(dtype, scale, seed):
    rng = random.Random(seed)
    n = 512
    golden = (torch.rand(n, dtype=torch.float32) * scale).to(dtype)
    # 构造含精确相等、微扰、大扰动三类元素
    actual = golden.clone().to(torch.float32)
    for i in range(n):
        bucket = rng.randrange(3)
        if bucket == 0:
            continue
        if bucket == 1:
            actual[i] = actual[i] + 1e-2 * scale
        else:
            actual[i] = actual[i] + 0.5 * scale
    actual = actual.to(dtype)
    legacy_ok, legacy_ratio, legacy_over = _legacy_eco(golden, actual, dtype)
    result = accuracy.compare_tensor(golden, actual, role="float")
    assert result.ok == legacy_ok
    assert result.matched_ratio == pytest.approx(legacy_ratio, rel=1e-12)
    assert result.violation_count == legacy_over


def test_verify_delegates_to_accuracy():
    golden = torch.rand(4096, dtype=torch.float32)
    actual = golden + 1e-3 * torch.rand(4096)
    legacy_ok, legacy_metrics, legacy_arrays = verify._eco_metrics(golden, actual, torch.float32)
    ok, metrics, arrays = accuracy.eco_metrics(golden, actual, torch.float32)
    assert legacy_ok == ok
    assert legacy_metrics == metrics
    assert torch.equal(legacy_arrays["abs_diff"], arrays["abs_diff"])
    assert torch.equal(legacy_arrays["limit"], arrays["limit"])


def test_assert_close_raises_accuracy_error():
    assert accuracy.assert_close(torch.zeros(2), torch.zeros(2), role="float").ok
    with pytest.raises(accuracy.AccuracyError):
        accuracy.assert_close(torch.zeros(2), torch.ones(2), role="float")
    with pytest.raises(verify.AccuracyError):
        golden = torch.zeros(2, dtype=torch.int32)
        accuracy.assert_close(golden, golden + 1, role="int")
