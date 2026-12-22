# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

"""精度判定的唯一实现（单卡 verify.py 与多卡 fused_verify.py 共用）。

阈值表本身仍是 ``eco_limits.py`` 的内容；本模块只负责把表应用到张量上，
避免“融合算子一套阈值、单卡一套阈值”的双源问题。

对外接口：

- ``compare_tensor(golden, actual, *, role, strict=False)``：纯函数式判定，
  返回 :class:`ComparisonResult`，不抛异常（便于多卡侧逐 case 汇总）。
- ``assert_close(...)``：判定失败时抛 :class:`AccuracyError`。
- ``eco_metrics(golden, actual, data_type)``：verify.py 内部复用的
  ``(is_pass, metrics, arrays)`` 三元组，行为与抽取前一致。
- ``format_eco_error(golden, actual, metrics, arrays)``：失败详情文本。

判定口径（role="float"，eco 标准）：

    |actual - golden| <= atol + rtol*|golden|  的通过率 >= 0.99
    且所有元素 |actual - golden| <= max(lim_const, 32*ULP(|golden|), atol + rtol*|golden|)

role="int"/"bool" 要求逐元素严格相等（不做 dtype 提升）。
"""

from dataclasses import dataclass, field
from typing import Any

import torch
from eco_limits import (
    ECO_TOLS,
    REQUIRED_MATCHED_RATIO,
    ULP_FACTOR,
    eco_supports,
    elementwise_limit,
    get_eco_tols,
)

ROLE_FLOAT = "float"
ROLE_INT = "int"
ROLE_BOOL = "bool"
VALID_ROLES = (ROLE_FLOAT, ROLE_INT, ROLE_BOOL)


class AccuracyError(AssertionError):
    """精度判定失败异常，附带结构化 metrics 便于下游统计。"""

    def __init__(self, message, metrics=None):
        super().__init__(message)
        self.metrics = metrics or {}


class UnsupportedDtypeError(AccuracyError):
    """role="float" 但 dtype 不在 eco 阈值表覆盖范围内。"""


@dataclass
class ComparisonResult:
    """单张量比对的结论。不持有张量，可直接序列化进结果 JSON。"""

    ok: bool
    role: str
    dtype: str
    total: int
    matched_ratio: float = 1.0
    max_abs_error: float = 0.0
    violation_count: int = 0
    error: str = ""
    metrics: dict[str, Any] = field(default_factory=dict)

    def raise_if_failed(self):
        if not self.ok:
            raise AccuracyError(self.error or "精度判定失败", self.metrics)
        return self


def _is_integer_dtype(dtype):
    return dtype in (
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
        torch.uint8,
    )


def _dtype_name(dtype):
    return str(dtype).replace("torch.", "").lower()


def _flatten(tensor):
    return tensor.detach().reshape(-1)


def _max_abs_mismatch(g, a, mismatch):
    """失配元素的最大绝对差；用 Python 大整数算，避免 int64 差值溢出。"""
    bad_g = g[mismatch].to(torch.int64).cpu().tolist()
    bad_a = a[mismatch].to(torch.int64).cpu().tolist()
    return max(abs(int(x) - int(y)) for x, y in zip(bad_g, bad_a))


def _compare_exact(golden, actual, role):
    """整型 / 布尔：逐元素严格相等。"""
    g = _flatten(golden)
    a = _flatten(actual)
    total = int(g.numel())
    if total == 0:
        return ComparisonResult(True, role, _dtype_name(golden.dtype), 0)
    # 直接逐元素不等比较（torch.ne），不经过差值运算，避免 int64 相减溢出：
    # 0 - INT64_MIN 会在 int64 下回绕，abs(INT64_MIN) 仍为负数，diff > 0 会漏判。
    mismatch = a != g
    violation = int(mismatch.sum().item())
    max_abs_diff = _max_abs_mismatch(g, a, mismatch) if violation else 0
    metrics = {
        "standard": "exact",
        "role": role,
        "out_dtype": _dtype_name(golden.dtype),
        "violation_count": violation,
        "total_finite": total,
        "max_abs_diff": max_abs_diff,
        "checks": {"exact": violation == 0},
    }
    error = ""
    if violation:
        error = (
            f"验证失败[{role} 严格相等]: {violation}/{total} 元素不一致，"
            f"max_abs_diff={metrics['max_abs_diff']}"
        )
    return ComparisonResult(
        ok=violation == 0,
        role=role,
        dtype=metrics["out_dtype"],
        total=total,
        matched_ratio=1.0 - violation / total,
        max_abs_error=float(metrics["max_abs_diff"]),
        violation_count=violation,
        error=error,
        metrics=metrics,
    )


def _compare_float_eco(golden, actual, role, strict):
    """浮点：eco 标准（混合容差通过率 + 逐元素绝对上限，两项 AND）。"""
    # 与 verify.py 保持一致：实现侧先对齐到金标 dtype，再升 float64 计算
    g = golden.detach().float().to(torch.float64)
    a = actual.detach().to(golden.dtype).float().to(torch.float64)
    total_all = int(g.numel())
    if total_all == 0:
        return ComparisonResult(True, role, _dtype_name(golden.dtype), 0)

    g = g.reshape(-1)
    a = a.reshape(-1)
    finite_mask = torch.isfinite(g) & torch.isfinite(a)
    nonfinite = int(total_all - finite_mask.sum().item())
    total = int(finite_mask.sum().item())
    if total == 0:
        metrics = {
            "standard": "eco-open-source",
            "role": role,
            "out_dtype": _dtype_name(golden.dtype),
            "nonfinite_count": nonfinite,
            "total_finite": 0,
            "checks": {"finite": False},
        }
        return ComparisonResult(
            ok=False,
            role=role,
            dtype=metrics["out_dtype"],
            total=0,
            error=f"验证失败[生态开源精度标准]: 无非有限值可比（nonfinite={nonfinite}/{total_all}）",
            metrics=metrics,
        )

    g = g[finite_mask]
    a = a[finite_mask]
    data_type = _dtype_name(golden.dtype)
    is_pass, metrics, arrays = eco_metrics(g, a, data_type)
    if strict:
        metrics["required_matched_ratio"] = 1.0
        metrics["checks"]["matched_ratio"] = metrics["matched_ratio"] >= 1.0
        is_pass = bool(
            metrics["checks"]["matched_ratio"] and metrics["checks"]["max_abs_error"]
        )

    error = ""
    if not is_pass:
        error = format_eco_error(g, a, metrics, arrays)
    if nonfinite and is_pass:
        # 有限的配对全部通过，但存在非有限值：仍是失败，单独点名。
        is_pass = False
        error = (
            f"验证失败[生态开源精度标准]: 存在 {nonfinite}/{total_all} 个非有限值"
            f"（NaN/Inf），无法全部比对"
        )
    return ComparisonResult(
        ok=is_pass,
        role=role,
        dtype=data_type,
        total=total,
        matched_ratio=float(metrics.get("matched_ratio", 0.0)),
        max_abs_error=float(metrics.get("max_abs_error", 0.0)),
        violation_count=int(metrics.get("max_abs_error_violation_count", 0)),
        error=error,
        metrics=metrics,
    )


def compare_tensor(golden, actual, *, role=ROLE_FLOAT, strict=False):
    """比对一对张量，返回 :class:`ComparisonResult`（不抛精度异常）。

    Args:
        golden: 金标张量。
        actual: 实现输出张量。
        role: ``"float"`` / ``"int"`` / ``"bool"``，由任务 ``_dist.json`` 声明。
        strict: 仅对 ``role="float"`` 生效；为 True 时匹配率要求 1.0（排查档）。
    """
    if role not in VALID_ROLES:
        raise ValueError(f"role 必须是 {VALID_ROLES} 之一，收到 {role!r}")

    if tuple(golden.shape) != tuple(actual.shape):
        error = (
            f"shape 不一致: golden={tuple(golden.shape)}, actual={tuple(actual.shape)}"
        )
        metrics = {
            "standard": "n/a",
            "role": role,
            "out_dtype": _dtype_name(golden.dtype),
            "checks": {"shape": False},
        }
        return ComparisonResult(
            ok=False,
            role=role,
            dtype=metrics["out_dtype"],
            total=int(golden.numel()),
            error=error,
            metrics=metrics,
        )

    if role == ROLE_BOOL:
        if golden.dtype != torch.bool or actual.dtype != torch.bool:
            raise ValueError(
                f"role=bool 要求两侧均为 bool，收到 {golden.dtype} / {actual.dtype}"
            )
        return _compare_exact(golden, actual, ROLE_BOOL)
    if role == ROLE_INT:
        if not (_is_integer_dtype(golden.dtype) and _is_integer_dtype(actual.dtype)):
            raise ValueError(
                f"role=int 要求两侧均为整型，收到 {golden.dtype} / {actual.dtype}"
            )
        return _compare_exact(golden, actual, ROLE_INT)

    if not eco_supports(golden.dtype):
        raise UnsupportedDtypeError(
            f"dtype={golden.dtype} 不在生态标准阈值表覆盖范围内"
            f"（支持: {', '.join(sorted(ECO_TOLS))}）",
            {"standard": "eco-open-source", "out_dtype": _dtype_name(golden.dtype)},
        )
    return _compare_float_eco(golden, actual, ROLE_FLOAT, strict)


def assert_close(golden, actual, *, role=ROLE_FLOAT, strict=False):
    """``compare_tensor`` 的抛异常版本，失败时 raise :class:`AccuracyError`。"""
    return compare_tensor(golden, actual, role=role, strict=strict).raise_if_failed()


def eco_metrics(golden, actual, data_type):
    """生态标准的指标与中间张量：``(is_pass, metrics, arrays)``。

    verify.py 的 ``_eco_metrics`` 直接复用本函数；``arrays`` 仅用于失败详情，
    不进入结果 JSON。
    """
    rtol, atol, lim_const = get_eco_tols(data_type)
    golden_f = golden.to(torch.float64)
    actual_f = actual.to(torch.float64)
    abs_diff = (actual_f - golden_f).abs()
    abs_golden = golden_f.abs()
    mixed_bound = atol + rtol * abs_golden
    matched_mask = abs_diff <= mixed_bound
    total = matched_mask.numel()
    matched_ratio = float(matched_mask.sum()) / total if total else 1.0
    limit = elementwise_limit(abs_golden, data_type)
    over_mask = abs_diff > limit
    over_count = int(over_mask.sum())
    ratio_ok = matched_ratio >= REQUIRED_MATCHED_RATIO
    metrics = {
        "standard": "eco-open-source",
        "out_dtype": str(data_type),
        "atol": atol,
        "rtol": rtol,
        "max_abs_error_limit": lim_const,
        "ulp_factor": ULP_FACTOR,
        "matched_ratio": matched_ratio,
        "required_matched_ratio": REQUIRED_MATCHED_RATIO,
        "max_abs_error": float(abs_diff.max()) if total else 0.0,
        "max_abs_golden": float(abs_golden.max()) if total else 0.0,
        "max_abs_error_violation_count": over_count,
        "total_finite": total,
        "checks": {"matched_ratio": ratio_ok, "max_abs_error": over_count == 0},
    }
    return (
        (ratio_ok and over_count == 0),
        metrics,
        {"abs_diff": abs_diff, "limit": limit, "matched_mask": matched_mask},
    )


def format_eco_error(golden, actual, metrics, arrays):
    """构造生态标准的报错信息，含前若干个越限位置。"""
    checks = metrics.get("checks", {})
    msg = (
        f"验证失败[生态开源精度标准] dtype={metrics.get('out_dtype')}: "
        f"matched_ratio={metrics.get('matched_ratio'):.6f} "
        f"(req>={metrics.get('required_matched_ratio')}, ok={checks.get('matched_ratio')}), "
        f"max_abs_error={metrics.get('max_abs_error'):.6e} "
        f"(逐元素上限=max(常数{metrics.get('max_abs_error_limit'):.3e}, 32*ULP, atol+rtol*|golden|), "
        f"越限={metrics.get('max_abs_error_violation_count')}"
        f"/{metrics.get('total_finite')}, ok={checks.get('max_abs_error')})\n"
    )
    over = torch.where(arrays.get("abs_diff") > arrays.get("limit"))[0]
    show = min(10, len(over))
    if show:
        msg += f"前 {show} 个越限位置:\n"
    for i in range(show):
        idx = int(over[i])
        msg += (
            f"  位置[{idx}]: framework={float(golden[idx]):.6e}, "
            f"impl={float(actual[idx]):.6e}, "
            f"|diff|={float(arrays.get('abs_diff')[idx]):.6e} "
            f"(允许<={float(arrays.get('limit')[idx]):.6e})\n"
        )
    return msg
