# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

"""多卡 / 融合算子的 ``_dist.json`` 契约。

拓扑与交付契约只放在任务旁的 ``{op}_dist.json``，任务 ``.py`` 保持自包含。
本模块负责三件事：

1. **schema 校验**：``validate_dist_metadata(data)`` 返回错误清单（不抛异常）；
2. **归一**：把嵌套 ``delivery`` 与旧版扁平 ``max_kernel_launches`` 统一成
   :class:`DistContract`，供 fused_verify / fused_bench 使用；
3. **默认值**：测试段缺省值（warmup=5、iterations=50、median 相对口径 1.0 等）。

只做纯数据校验，不 import torch / triton。
"""

from dataclasses import dataclass, field
from typing import Any

DIST_SUFFIX = "_dist.json"

DEFAULT_BACKEND = "hccl"
DEFAULT_DELIVERY_MODE = "host_orchestrated"
DEFAULT_HARNESS = "fused"
DEFAULT_ACCURACY_STANDARD = "eco"
DEFAULT_CLOCK = "npu_event"
DEFAULT_REDUCTION = "rank_max"
DEFAULT_WARMUP = 5
DEFAULT_ITERATIONS = 50
DEFAULT_TARGET_SPEEDUP = 1.0
DEFAULT_THRESHOLD_SOURCE = "default:baseline-relative"
DEFAULT_LAUNCH_CHECK = "runtime"

VALID_BACKENDS = ("hccl", "lccl")
VALID_DELIVERY_MODES = ("host_orchestrated", "fused", "multi_kernel")
VALID_CAPACITY_MODES = ("fixed", "dynamic")
VALID_ACCURACY_STANDARDS = ("eco",)
VALID_OUTPUT_ROLES = ("float", "int", "bool")
VALID_HARNESSES = ("fused", "host")
VALID_CLOCKS = ("npu_event", "host_wall")
VALID_REDUCTIONS = ("rank_max", "rank_min", "rank_mean")
VALID_INVARIANTS = ("counts_sum", "counts_all_ranks_equal", "outputs_finite")
VALID_LAUNCH_CHECKS = ("static", "runtime", "both")

# 任务可覆盖的环境变量白名单：只允许通信/融合相关旋钮，防止任意环境注入。
ALLOWED_ENV_KEYS = frozenset({
    "HCCL_CONNECT_TIMEOUT",
    "HCCL_EXEC_TIMEOUT",
    "HCCL_BUFFSIZE",
    "HCCL_OP_EXPANSION_MODE",
    "HCCL_INTRA_PCIE_ENABLE",
    "HCCL_INTRA_ROCE_ENABLE",
    "MOE_SAVED_RECOMPUTE",
    "MOE_DISABLE_SHMEM",
    "MOE_HEAP_SIZE_GB",
})

# 扁平拓扑字段（只校验、不改写）；其余键作为扩展原样保留。
_TOPOLOGY_POSITIVE_INTS = ("num_experts", "hidden_size", "ffn_size", "max_tokens_per_rank")
_TOPOLOGY_DTYPES = ("float16", "bfloat16", "float32")

_MISSING = object()


class DistContractError(AssertionError):
    """``_dist.json`` 缺失必填字段、类型错误或自相矛盾。"""

    def __init__(self, message, errors=None):
        super().__init__(message)
        self.errors = list(errors or [])


@dataclass(frozen=True)
class DeliveryContract:
    single_launch_required: bool = False
    max_kernel_launches: int | None = None
    mode: str = DEFAULT_DELIVERY_MODE


@dataclass(frozen=True)
class OutputContract:
    index: int = 0
    role: str = "float"


@dataclass(frozen=True)
class AccuracyContract:
    standard: str = DEFAULT_ACCURACY_STANDARD
    outputs: tuple[OutputContract, ...] = (OutputContract(),)


@dataclass(frozen=True)
class PerfContract:
    clock: str = DEFAULT_CLOCK
    warmup: int = DEFAULT_WARMUP
    iterations: int = DEFAULT_ITERATIONS
    reduction: str = DEFAULT_REDUCTION
    target_speedup: float | None = None


@dataclass(frozen=True)
class LaunchContract:
    max_kernel_launches: int | None = None
    check: str = DEFAULT_LAUNCH_CHECK


@dataclass(frozen=True)
class TestContract:
    harness: str = DEFAULT_HARNESS
    accuracy: AccuracyContract = field(default_factory=AccuracyContract)
    perf: PerfContract = field(default_factory=PerfContract)
    invariants: tuple[str, ...] = ()
    launch: LaunchContract = field(default_factory=LaunchContract)


@dataclass(frozen=True)
class DistContract:
    world_size: int
    backend: str = DEFAULT_BACKEND
    roles: tuple[str, ...] = ("ep",)
    capacity: dict[str, Any] = field(default_factory=dict)
    delivery: DeliveryContract = field(default_factory=DeliveryContract)
    test: TestContract = field(default_factory=TestContract)
    env: dict[str, Any] = field(default_factory=dict)
    topology: dict[str, Any] = field(default_factory=dict)
    raw: dict[str, Any] = field(default_factory=dict)
    source: str = "<memory>"


def dist_path_for(task_path: str) -> str | None:
    """返回 ``{op}_dist.json`` 的路径；任务没有该文件时返回 ``None``。"""
    import os

    path = os.path.abspath(task_path)
    stem, ext = os.path.splitext(path)
    if ext != ".py":
        return None
    candidate = f"{stem}{DIST_SUFFIX}"
    return candidate if os.path.isfile(candidate) else None


def find_dist_contract(directory: str) -> str | None:
    """在工作目录中查找唯一的 ``*_dist.json``；不存在返回 ``None``。

    多于一个时抛 :class:`DistContractError`：无法判断该用哪份拓扑。
    """
    import glob
    import os

    matches = sorted(glob.glob(os.path.join(directory, f"*{DIST_SUFFIX}")))
    if not matches:
        return None
    if len(matches) > 1:
        raise DistContractError(
            f"{directory}: 存在多个 *{DIST_SUFFIX}（{', '.join(map(os.path.basename, matches))}），"
            "无法确定任务拓扑",
            errors=[f"multiple dist files: {', '.join(map(os.path.basename, matches))}"],
        )
    return matches[0]


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _check_positive_int(errors, name: str, value, *, allow_null=False) -> None:
    if value is None and allow_null:
        return
    if not _is_int(value) or value < 1:
        errors.append(f"{name}: 必须为正整数{'(或 null)' if allow_null else ''}，收到 {value!r}")


def _check_enum(errors, name: str, value, allowed) -> None:
    if value not in allowed:
        errors.append(f"{name}: 必须为 {', '.join(map(repr, allowed))} 之一，收到 {value!r}")


def _check_nonempty_str(errors, name: str, value) -> None:
    if not isinstance(value, str) or not value:
        errors.append(f"{name}: 必须为非空字符串，收到 {value!r}")


def _validate_env(errors, env) -> None:
    if not isinstance(env, dict):
        errors.append(f"env: 必须为对象，收到 {type(env).__name__}")
        return
    for key, value in env.items():
        if key not in ALLOWED_ENV_KEYS:
            errors.append(
                f"env.{key}: 不在白名单内（允许: {', '.join(sorted(ALLOWED_ENV_KEYS))}）"
            )
        elif not isinstance(value, (str, int, float, bool)):
            errors.append(f"env.{key}: 值必须为标量，收到 {type(value).__name__}")


def _validate_capacity(errors, capacity) -> None:
    if not isinstance(capacity, dict):
        errors.append(f"capacity: 必须为对象，收到 {type(capacity).__name__}")
        return
    if "mode" in capacity:
        _check_enum(errors, "capacity.mode", capacity["mode"], VALID_CAPACITY_MODES)
    factor = capacity.get("receive_capacity_factor", _MISSING)
    if factor is _MISSING or factor is None:
        return
    if isinstance(factor, str):
        if not factor:
            errors.append("capacity.receive_capacity_factor: 字符串不能为空")
        return
    if not _is_number(factor) or factor <= 0:
        errors.append(
            "capacity.receive_capacity_factor: 必须为正数、非空字符串或 null，"
            f"收到 {factor!r}"
        )


def _resolve_delivery(errors, raw) -> DeliveryContract:
    delivery = raw.get("delivery", _MISSING)
    legacy_max = raw.get("max_kernel_launches", _MISSING)

    if delivery is _MISSING:
        if legacy_max is _MISSING:
            return DeliveryContract()
        _check_positive_int(errors, "max_kernel_launches", legacy_max, allow_null=True)
        if isinstance(legacy_max, int) and not isinstance(legacy_max, bool):
            return DeliveryContract(
                single_launch_required=legacy_max == 1,
                max_kernel_launches=legacy_max,
                mode="fused" if legacy_max == 1 else "multi_kernel",
            )
        return DeliveryContract()

    if not isinstance(delivery, dict):
        errors.append(f"delivery: 必须为对象，收到 {type(delivery).__name__}")
        return DeliveryContract()

    for key in set(delivery) - {"single_launch_required", "max_kernel_launches", "mode"}:
        errors.append(f"delivery.{key}: 未知字段")

    single = delivery.get("single_launch_required", False)
    if not isinstance(single, bool):
        errors.append(f"delivery.single_launch_required: 必须为布尔，收到 {single!r}")
        single = False

    max_launch = delivery.get("max_kernel_launches", _MISSING)
    if max_launch is _MISSING:
        max_launch = 1 if single else None
    _check_positive_int(errors, "delivery.max_kernel_launches", max_launch, allow_null=True)
    if single and max_launch != 1:
        errors.append(
            "delivery: single_launch_required=true 时 max_kernel_launches 必须为 1，"
            f"收到 {max_launch!r}"
        )

    mode = delivery.get("mode", _MISSING)
    if mode is _MISSING:
        mode = "fused" if single else DEFAULT_DELIVERY_MODE
    _check_enum(errors, "delivery.mode", mode, VALID_DELIVERY_MODES)
    if single and mode != "fused":
        errors.append(
            f"delivery.mode: single_launch_required=true 时 mode 必须为 'fused'，收到 {mode!r}"
        )

    if legacy_max is not _MISSING and legacy_max != max_launch:
        errors.append(
            "max_kernel_launches: 与 delivery.max_kernel_launches 不一致"
            f"（{legacy_max!r} vs {max_launch!r}）"
        )

    return DeliveryContract(
        single_launch_required=single,
        max_kernel_launches=max_launch,
        mode=mode,
    )


def _validate_outputs(errors, outputs) -> None:
    if not isinstance(outputs, list) or not outputs:
        errors.append(f"test.accuracy.outputs: 必须为非空数组，收到 {outputs!r}")
        return
    seen = set()
    for i, item in enumerate(outputs):
        where = f"test.accuracy.outputs[{i}]"
        if not isinstance(item, dict):
            errors.append(f"{where}: 必须为对象，收到 {type(item).__name__}")
            continue
        index = item.get("index", _MISSING)
        if index is _MISSING:
            errors.append(f"{where}.index: 缺少 index")
        elif not _is_int(index) or index < 0:
            errors.append(f"{where}.index: 必须为非负整数，收到 {index!r}")
        elif index in seen:
            errors.append(f"{where}.index: 重复的 index={index}")
        else:
            seen.add(index)
        if "role" not in item:
            errors.append(f"{where}.role: 缺少 role")
        else:
            _check_enum(errors, f"{where}.role", item["role"], VALID_OUTPUT_ROLES)


def _validate_test(errors, test, delivery) -> TestContract:
    if not isinstance(test, dict):
        errors.append(f"test: 必须为对象，收到 {type(test).__name__}")
        return TestContract()

    for key in set(test) - {"harness", "accuracy", "perf", "invariants", "launch"}:
        errors.append(f"test.{key}: 未知字段")

    harness = test.get("harness", DEFAULT_HARNESS)
    _check_enum(errors, "test.harness", harness, VALID_HARNESSES)

    accuracy = test.get("accuracy", {})
    if not isinstance(accuracy, dict):
        errors.append(f"test.accuracy: 必须为对象，收到 {type(accuracy).__name__}")
        accuracy = {}
    for key in set(accuracy) - {"standard", "outputs"}:
        errors.append(
            f"test.accuracy.{key}: 未知字段（精度口径只由 standard 决定，不接受容差参数）"
        )
    standard = accuracy.get("standard", DEFAULT_ACCURACY_STANDARD)
    _check_enum(errors, "test.accuracy.standard", standard, VALID_ACCURACY_STANDARDS)
    outputs = accuracy.get("outputs")
    if outputs is not None:
        _validate_outputs(errors, outputs)
    if isinstance(outputs, list):
        # 非列表时 _validate_outputs 已记录类型错误，这里不能再遍历原值，
        # 否则 TypeError 会绕过 validate_task 的 DistContractError 分支。
        output_contracts = tuple(
            OutputContract(index=item["index"], role=item["role"])
            for item in outputs
            if isinstance(item, dict)
            and _is_int(item.get("index"))
            and item["index"] >= 0
            and item.get("role") in VALID_OUTPUT_ROLES
        )
    else:
        output_contracts = (OutputContract(),)

    perf = test.get("perf", {})
    if not isinstance(perf, dict):
        errors.append(f"test.perf: 必须为对象，收到 {type(perf).__name__}")
        perf = {}
    for key in set(perf) - {"clock", "warmup", "iterations", "reduction", "target_speedup"}:
        errors.append(f"test.perf.{key}: 未知字段")
    # 缺省时钟按任务形态决定（前向 npu_event / 反向 host_wall），见 _default_clock
    clock = perf.get("clock")
    if clock is not None:
        _check_enum(errors, "test.perf.clock", clock, VALID_CLOCKS)
    reduction = perf.get("reduction", DEFAULT_REDUCTION)
    _check_enum(errors, "test.perf.reduction", reduction, VALID_REDUCTIONS)
    warmup = perf.get("warmup", DEFAULT_WARMUP)
    if not _is_int(warmup) or warmup < 0:
        errors.append(f"test.perf.warmup: 必须为非负整数，收到 {warmup!r}")
    iterations = perf.get("iterations", DEFAULT_ITERATIONS)
    _check_positive_int(errors, "test.perf.iterations", iterations)
    target = perf.get("target_speedup")
    if target is not None and (not _is_number(target) or target <= 0):
        errors.append(f"test.perf.target_speedup: 必须为正数或 null，收到 {target!r}")

    invariants = test.get("invariants", [])
    if not isinstance(invariants, list):
        errors.append(f"test.invariants: 必须为数组，收到 {type(invariants).__name__}")
        invariants = []
    for name in invariants:
        _check_enum(errors, "test.invariants[]", name, VALID_INVARIANTS)

    launch = test.get("launch", {})
    if not isinstance(launch, dict):
        errors.append(f"test.launch: 必须为对象，收到 {type(launch).__name__}")
        launch = {}
    for key in set(launch) - {"max_kernel_launches", "check"}:
        errors.append(f"test.launch.{key}: 未知字段")
    max_launch = launch.get("max_kernel_launches", _MISSING)
    if max_launch is _MISSING:
        max_launch = delivery.max_kernel_launches
    _check_positive_int(errors, "test.launch.max_kernel_launches", max_launch, allow_null=True)
    if (
        delivery.max_kernel_launches is not None
        and max_launch is not None
        and max_launch != delivery.max_kernel_launches
    ):
        errors.append(
            "test.launch.max_kernel_launches: 与 delivery.max_kernel_launches 不一致"
            f"（{max_launch!r} vs {delivery.max_kernel_launches!r}）"
        )
    check = launch.get("check", DEFAULT_LAUNCH_CHECK)
    _check_enum(errors, "test.launch.check", check, VALID_LAUNCH_CHECKS)

    return TestContract(
        harness=harness,
        accuracy=AccuracyContract(standard=standard, outputs=output_contracts),
        perf=PerfContract(
            clock=clock,
            warmup=warmup if _is_int(warmup) and warmup >= 0 else DEFAULT_WARMUP,
            iterations=(
                iterations
                if _is_int(iterations) and iterations >= 1
                else DEFAULT_ITERATIONS
            ),
            reduction=reduction,
            target_speedup=float(target) if _is_number(target) else None,
        ),
        invariants=tuple(invariants),
        launch=LaunchContract(
            max_kernel_launches=(
                max_launch if _is_int(max_launch) and max_launch >= 1 else None
            ),
            check=check,
        ),
    )


def _validate_topology(errors, raw) -> None:
    for key in _TOPOLOGY_POSITIVE_INTS:
        if key in raw:
            _check_positive_int(errors, key, raw[key])
    if "top_k" in raw:
        _check_positive_int(errors, "top_k", raw["top_k"])
        num_experts = raw.get("num_experts")
        if _is_int(num_experts) and _is_int(raw["top_k"]) and raw["top_k"] > num_experts:
            errors.append(
                f"top_k: 不能大于 num_experts（{raw['top_k']} > {num_experts}）"
            )
    if "dtype" in raw:
        _check_enum(errors, "dtype", raw["dtype"], _TOPOLOGY_DTYPES)
    if "nproc_per_node" in raw:
        _check_positive_int(errors, "nproc_per_node", raw["nproc_per_node"])
        if _is_int(raw["nproc_per_node"]) and raw["nproc_per_node"] != raw.get("world_size"):
            errors.append(
                "nproc_per_node: 必须等于 world_size"
                f"（{raw['nproc_per_node']} vs {raw.get('world_size')!r}）"
            )
    factor = raw.get("receive_capacity_factor")
    if factor is not None and not (isinstance(factor, str) or _is_number(factor)):
        errors.append(
            f"receive_capacity_factor: 必须为字符串、数字或 null，收到 {factor!r}"
        )


def validate_dist_metadata(data, *, source: str = "<memory>") -> list[str]:
    """校验 ``_dist.json`` 内容，返回错误清单；空清单表示通过。"""
    if not isinstance(data, dict):
        return [f"{source}: 顶层必须为对象，收到 {type(data).__name__}"]

    errors: list[str] = []
    for legacy_key in ("accuracy", "perf"):
        if legacy_key in data:
            errors.append(
                f"{legacy_key}: 顶层不再接受该字段；"
                f"精度/性能口径统一放在 test 段（见 test.accuracy / test.perf）"
            )
    if "world_size" not in data:
        errors.append("world_size: 缺少必填字段")
    else:
        _check_positive_int(errors, "world_size", data["world_size"])

    if "backend" in data:
        _check_enum(errors, "backend", data["backend"], VALID_BACKENDS)

    if "roles" in data:
        roles = data["roles"]
        if not isinstance(roles, list) or not roles:
            errors.append(f"roles: 必须为非空数组，收到 {roles!r}")
        else:
            for role in roles:
                if not isinstance(role, str) or not role:
                    errors.append(f"roles[]: 必须为非空字符串，收到 {role!r}")

    if "capacity" in data:
        _validate_capacity(errors, data["capacity"])
    if "env" in data:
        _validate_env(errors, data["env"])

    delivery = _resolve_delivery(errors, data)
    if "test" in data:
        _validate_test(errors, data["test"], delivery)
    _validate_topology(errors, data)

    return [f"{source}: {msg}" for msg in errors]


def _build_contract(data, *, source: str) -> DistContract:
    errors: list[str] = []
    delivery = _resolve_delivery(errors, data)
    test = _validate_test(errors, data.get("test", {}), delivery)
    topology = {
        key: value
        for key, value in data.items()
        if key
        not in {
            "world_size",
            "backend",
            "roles",
            "capacity",
            "delivery",
            "test",
            "env",
        }
    }
    capacity = dict(data.get("capacity") or {})
    if "receive_capacity_factor" in topology:
        capacity.setdefault("receive_capacity_factor", topology["receive_capacity_factor"])
    return DistContract(
        world_size=data["world_size"],
        backend=data.get("backend", DEFAULT_BACKEND),
        roles=tuple(data.get("roles", ("ep",))),
        capacity=capacity,
        delivery=delivery,
        test=test,
        env=dict(data.get("env") or {}),
        topology=topology,
        raw=dict(data),
        source=source,
    )


def parse_dist_contract(data, *, source: str = "<memory>") -> DistContract:
    """校验并归一 ``_dist.json``；有错误时抛 :class:`DistContractError`。"""
    errors = validate_dist_metadata(data, source=source)
    if errors:
        raise DistContractError("\n".join(errors), errors=errors)
    return _build_contract(data, source=source)


def load_dist_contract(path: str) -> DistContract:
    """从文件加载 ``_dist.json``。"""
    import json
    import os

    if not os.path.isfile(path):
        raise DistContractError(f"文件不存在: {path}")
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except json.JSONDecodeError as exc:
        raise DistContractError(
            f"{path}: JSON 解析失败: {exc}", errors=[f"{path}: JSON 解析失败: {exc}"]
        ) from exc
    return parse_dist_contract(data, source=os.path.basename(path))


def _default_clock(contract: DistContract) -> str:
    """按任务形态取默认计时时钟：反向（整步）用 host_wall，前向用 npu_event。"""
    raw = contract.raw if isinstance(contract.raw, dict) else {}
    if raw.get("backward") or raw.get("outputs_grad") or raw.get("grad_outputs"):
        return "host_wall"
    roles = [item.role for item in contract.test.accuracy.outputs]
    if any("grad" in str(role) for role in roles):
        return "host_wall"
    return DEFAULT_CLOCK


def resolve_test_config(contract: DistContract) -> dict[str, Any]:
    """测试段的有效配置：任务覆盖优先，其余用文档默认值。"""
    perf = contract.test.perf
    # 反向任务要把 host 调度耗时算进来，前向只看 kernel 时间；
    # 任务没显式写 test.perf.clock 时按任务是否产出梯度取默认值。
    clock = perf.clock if perf.clock in VALID_CLOCKS else _default_clock(contract)
    if perf.target_speedup is not None:
        target = perf.target_speedup
        threshold_source = "task"
    else:
        target = DEFAULT_TARGET_SPEEDUP
        threshold_source = DEFAULT_THRESHOLD_SOURCE
    return {
        "harness": contract.test.harness,
        "accuracy": {
            "standard": contract.test.accuracy.standard,
            "outputs": [
                {"index": item.index, "role": item.role}
                for item in contract.test.accuracy.outputs
            ],
        },
        "perf": {
            "clock": clock,
            "warmup": perf.warmup,
            "iterations": perf.iterations,
            "reduction": perf.reduction,
            "target_speedup": target,
            "threshold_source": threshold_source,
        },
        "invariants": list(contract.test.invariants),
        "launch": {
            "max_kernel_launches": contract.test.launch.max_kernel_launches,
            "check": contract.test.launch.check,
        },
    }


def delivery_contract(contract: DistContract) -> dict[str, Any]:
    """``delivery`` 段的有效值（供 precheck.json 使用）。"""
    return {
        "single_launch_required": contract.delivery.single_launch_required,
        "max_kernel_launches": contract.delivery.max_kernel_launches,
        "mode": contract.delivery.mode,
    }
