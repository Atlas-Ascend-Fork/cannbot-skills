#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""只读核对任务侧 JSON 证据；不运行模型，也不推导执行正确性。"""

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import sys


LEGACY_MODES = ("evaluate", "tune", "explore")
CONTEXT = (
    "case",
    "hardware",
    "implementation",
    "cost",
    "policy",
    "scope",
    "cache",
    "clock_ghz",
)


class RecordError(ValueError):
    """记录结构、引用或明确值不满足交接契约。"""


def require(condition, message):
    if not condition:
        raise RecordError(message)


def mapping(value, where):
    require(isinstance(value, dict), f"{where} 必须为对象")
    return value


def sequence(value, where):
    require(isinstance(value, list), f"{where} 必须为列表")
    return value


def number(value, where, *, positive=False, integer=False):
    require(
        type(value) in (int, float)
        and math.isfinite(value)
        and (value > 0 if positive else value >= 0),
        f"{where} 必须为非负有限数",
    )
    if integer:
        require(type(value) is int, f"{where} 必须为整数")
    return value


def same(left, right):
    """禁止 JSON 中 true 与 1 被当成同一项证据。"""
    return json.dumps(left, sort_keys=True, allow_nan=False) == json.dumps(
        right, sort_keys=True, allow_nan=False
    )


def check_stream_profile(profile, reader, ctx):
    """核对已登记的实际请求和可消费的返回值，全程离线。"""
    from accel_model.plugins.vfmodel.stream_adapter import RUNTIME_LIBRARIES

    observed = mapping(reader.get(profile.get("provenance")), "VFModel 预测结果")
    proof = mapping(observed.get("provenance"), "VFModel 预测来源")
    inputs = mapping(reader.get(profile.get("request")), "VFModel 请求输入")
    require(
        set(inputs) == {"request", "binding", "runtime", "accept_estimated"},
        "VFModel 请求身份字段不完整",
    )
    request = mapping(inputs["request"], "VFModel request")
    require(
        request.get("schema") == "opmodel.vf-instruction-stream/2"
        and request.get("operation") == "predict"
        and request.get("scope") == proof.get("scope") == "single_vf_full",
        "VFModel 单次调用范围不匹配",
    )
    require(
        request.get("mode", "strict") == "strict"
        and request.get("timing_backend", "finite_queue") == "finite_queue"
        and isinstance(proof.get("model"), str)
        and proof["model"],
        "VFModel 评分模型或模式缺失",
    )
    require(
        profile["kind"] == "service"
        and profile["unit"] == "cycles"
        and proof.get("metric") == "rv_full_cycles"
        and proof.get("measured") is False,
        "VFModel 计费口径错误",
    )
    cycles = number(
        observed.get("cycles"), "VFModel 可用周期", positive=True, integer=True
    )
    require(same(cycles, profile["value"]), "VFModel 返回周期与计费不符")
    for field in ("program_sha256", "runtime", "library"):
        value = proof.get(field)
        require(
            isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value),
            f"VFModel 缺少 {field} 指纹",
        )
    domain = profile["applies_to"]
    family = request.get("target_family")
    require(
        family in ("950", "960")
        and family == proof.get("target_family") == domain.get("target_family"),
        "VFModel 请求、返回与实际调用的目标系列不匹配",
    )
    require(
        request.get("require_family_specific", False) is False
        and proof.get("model_scope") == domain.get("model_scope") == "generic"
        and proof.get("model") == domain.get("timing_model") == "rv-hybrid-local-v1",
        "VFModel 通用时序模型不能提供系列专属证据",
    )
    program = mapping(request.get("program"), "VFModel program")
    words = sequence(program.get("words"), "VFModel 指令字")
    require(
        words
        and all(
            isinstance(word, str) and re.fullmatch("0x[0-9a-fA-F]{8}", word)
            for word in words
        ),
        "VFModel 请求需要规范化的 32 位指令字",
    )
    code = b"".join(int(word, 16).to_bytes(4, "little") for word in words)
    require(
        hashlib.sha256(code).hexdigest() == proof["program_sha256"],
        "VFModel 指令字内容与摘要不符",
    )
    require(
        {"hardware", "implementation", "shape", "dtype"} <= domain.keys()
        and isinstance(domain["shape"], list)
        and all(type(n) is int and n >= 0 for n in domain["shape"])
        and isinstance(domain["dtype"], str)
        and domain["dtype"]
        and domain["hardware"]
        and domain["implementation"] == program.get("sha256") == proof["program_sha256"]
        and domain["hardware"] == ctx["hardware"],
        "VFModel 实现或调用域不匹配",
    )
    require(
        inputs["runtime"] == proof["runtime"]
        and RUNTIME_LIBRARIES.get(proof["runtime"]) == proof["library"],
        "VFModel 评分运行包或原生库与当前发布清单不符",
    )
    if "hardware_signature" in domain or "hardware_signature" in proof:
        signature = domain.get("hardware_signature")
        require(
            isinstance(signature, str)
            and re.fullmatch("sha256:[0-9a-f]{64}", signature)
            and signature == proof.get("hardware_signature"),
            "VFModel 整图硬件指纹不匹配",
        )
        require(
            number(proof.get("clock_ghz"), "VFModel 整图时钟", positive=True)
            == ctx["clock_ghz"],
            "VFModel 整图时钟不匹配",
        )
    encoded = json.dumps(
        inputs, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()
    require(
        hashlib.sha256(encoded).hexdigest()
        == proof.get("request_key")
        == domain.get("request_key"),
        "VFModel 请求指纹不匹配",
    )
    accepted = inputs["accept_estimated"]
    status = proof.get("status")
    require(
        type(accepted) is bool
        and (
            status == "conditional_prediction"
            or (status == "estimated_prediction" and accepted)
        ),
        "VFModel 状态未获接受",
    )
    require(
        same(inputs["binding"], proof.get("binding")), "VFModel 返回的调用绑定不匹配"
    )
    if inputs["binding"] is not None:
        binding = mapping(inputs["binding"], "VFModel 调用绑定")
        fields = {"target_family", "shape", "dtype", "ub_offsets"}
        if "tensors" in binding:
            fields.update(
                ("tensors", "ub_bytes", "ub_reserved_bytes", "controls", "effects")
            )
            require("search" in proof, "逐调用 VFModel 缺少候选账本")
        require(set(binding) == fields, "VFModel 系列绑定字段不完整")
        for key, value in binding.items():
            require(same(value, domain.get(key)), f"VFModel 调用绑定不匹配 {key}")

    if "search" in proof or "search_sha256" in domain:
        search = mapping(proof.get("search"), "VFModel 搜索账本")
        digest = hashlib.sha256(
            json.dumps(
                search, sort_keys=True, separators=(",", ":"), allow_nan=False
            ).encode()
        ).hexdigest()
        require(
            digest == domain.get("search_sha256") == proof.get("search_sha256"),
            "VFModel 搜索账本指纹不匹配",
        )
        records = sequence(search.get("records"), "VFModel 候选记录")
        scores = [r for r in records if r.get("status") == "evaluated"]
        require(
            scores
            and all(type(r.get("cycles")) is int and r["cycles"] > 0 for r in scores)
            and min(r["cycles"] for r in scores) == search.get("best_cycles") == cycles
            and search.get("winner_key") == proof["request_key"]
            and any(
                r["request_key"] == proof["request_key"]
                and r["program_sha256"] == proof["program_sha256"]
                and r["cycles"] == cycles
                and r["prediction_status"] == status
                for r in scores
            ),
            "VFModel 赢家与成功评分的最低周期不符",
        )
        winner = mapping(proof.get("winner"), "VFModel 冻结赢家")
        require(
            all(
                same(winner.get(k), inputs[k])
                for k in ("request", "binding", "accept_estimated")
            )
            and same(winner.get("proxies", []), proof.get("proxies")),
            "VFModel 赢家绑定或代理证据不符",
        )
        if "tensors" in (inputs.get("binding") or {}):
            from accel_model.model.vf.workflow import validate_artifact

            try:
                validate_artifact(winner)
            except (KeyError, TypeError, ValueError) as error:
                raise RecordError(f"VFModel 无法重建冻结指令流: {error}") from error


def check_compiled_profile(profile, reader, ctx):
    from accel_model.model.vf.compiled import validate_artifact

    evidence = mapping(reader.get(profile["provenance"]), "编译 VF 预测")
    proof = mapping(evidence.get("provenance"), "编译 VF 证据")
    artifact = mapping(proof.get("artifact"), "编译 VF 制品")
    try:
        validate_artifact(artifact)
    except ValueError as error:
        raise RecordError(f"编译 VF 制品未通过校验: {error}") from error
    prediction = artifact["prediction"]
    raw = prediction["provenance"]
    domain = profile["applies_to"]
    require(
        profile["kind"] == "service"
        and profile["unit"] == "cycles"
        and type(prediction["cycles"]) is int
        and prediction["cycles"] > 0
        and prediction["cycles"] == evidence["cycles"] == profile["value"],
        "编译 VF 周期或计费范围不匹配",
    )
    require(
        proof["request_key"] == domain["request_key"] == artifact["sha256"]
        and raw["program_sha256"] == proof["program_sha256"] == domain["implementation"]
        and raw["model"] == domain["timing_model"]
        and raw["timing_backend"] == domain["timing_backend"]
        and domain["hardware"] == ctx["hardware"]
        and proof["clock_ghz"] == ctx["clock_ghz"]
        and artifact["hardware_signature"]
        == proof["hardware_signature"]
        == domain["hardware_signature"]
        and same(artifact["binding"], proof["binding"])
        and all(
            same(value, domain.get(key)) for key, value in artifact["binding"].items()
        )
        and all(
            same(value, proof.get(key))
            for key, value in raw.items()
            if key != "request_key"
        ),
        "编译 VF 与实际调用、硬件或计时来源不匹配",
    )


def load_json(raw):
    def bad(value):
        raise RecordError(f"JSON 含非法数值 {value}")

    def unique(pairs):
        result = {}
        for key, value in pairs:
            require(key not in result, f"JSON 重复字段 {key}")
            result[key] = value
        return result

    return json.loads(raw, parse_constant=bad, object_pairs_hook=unique)


def allowed_path(root, path):
    result = (root / path).resolve()
    require(result == root or root in result.parents, "证据路径超出显式任务根目录")
    require(Path("/tmp") not in (result, *result.parents), "不允许读取系统临时目录")
    return result


class Reader:
    def __init__(self, root, artifacts):
        self.root = root.resolve()
        self.artifacts = mapping(artifacts, "artifacts")
        self.raw = {}
        self.documents = {}
        for key, item in self.artifacts.items():
            mapping(item, f"artifacts.{key}")
            require(isinstance(item.get("path"), str), f"{key} 缺少 path")
            require(
                isinstance(item.get("sha256"), str) and len(item["sha256"]) == 64,
                f"{key} 缺少 SHA256",
            )
            path = allowed_path(self.root, item["path"])
            data = path.read_bytes()
            require(
                hashlib.sha256(data).hexdigest() == item["sha256"],
                f"{key} 内容身份已变化",
            )
            self.raw[key] = data

    def get(self, ref):
        mapping(ref, "证据引用")
        require(
            set(ref) == {"artifact", "pointer"}, "证据引用只接受 artifact 和 pointer"
        )
        key, pointer = ref["artifact"], ref["pointer"]
        require(isinstance(key, str) and key in self.raw, "引用了未登记制品")
        require(
            isinstance(pointer, str) and (not pointer or pointer.startswith("/")),
            "非法 JSON Pointer",
        )
        if key not in self.documents:
            self.documents[key] = load_json(self.raw[key])
        value = self.documents[key]
        for part in pointer.split("/")[1:] if pointer else ():
            # RFC 6901；未知转义不能悄悄命中另一个字段。
            tail = part.replace("~0", "").replace("~1", "")
            require("~" not in tail, "非法 JSON Pointer 转义")
            part = part.replace("~1", "/").replace("~0", "~")
            if isinstance(value, list):
                require(
                    part.isdigit() and (part == "0" or not part.startswith("0")),
                    "非法数组索引",
                )
                index = int(part)
                require(index < len(value), "JSON Pointer 数组越界")
                value = value[index]
            else:
                require(
                    isinstance(value, dict) and part in value,
                    f"JSON Pointer 不存在：{pointer}",
                )
                value = value[part]
        return value


class Audit:
    def __init__(self):
        self.diagnostics = []
        self.checks = []
        self.balance = []
        self.balance_keys = set()

    def note(self, code, message):
        self.diagnostics.append(dict(level="unverified", code=code, message=message))

    def context(self, actual, expected, where):
        mapping(actual, where)
        for key in CONTEXT:
            require(
                key in actual and same(actual[key], expected[key]),
                f"{where}.{key} 与任务不一致",
            )

    def run(self, doc, root):
        mapping(doc, "记录")
        version = doc.get("schema_version")
        require(type(version) is int and version in (1, 2), "不支持的证据版本")
        task = mapping(doc.get("task"), "task")
        if version == 1:
            mode = task.get("mode")
            require(mode in LEGACY_MODES, "未知历史记录范围")
        else:
            require(
                "mode" not in task or task["mode"] in ("evaluate", "tune"),
                "当前记录只显式约束固定评估或族内寻优",
            )
            mode = task.get("mode", "structure")
        require(
            task.get("entrypoint", "model-opt") in ("model-opt", "theory-opt"),
            "评估记录需要 model-opt 入口",
        )
        require(
            isinstance(task.get("objective"), str) and task["objective"].strip(),
            "缺少目标说明",
        )
        changes = sequence(task.get("allowed_changes", []), "allowed_changes")
        require(
            all(isinstance(x, str) and x for x in changes)
            and len(changes) == len(set(changes)),
            "非法可调字段",
        )
        require(mode != "evaluate" or not changes, "固定评估不能声明可调字段")
        ctx = mapping(doc.get("context"), "context")
        for key in CONTEXT:
            require(key in ctx, f"缺少 context.{key}")
            if ctx[key] is None:
                self.note("context_unknown", f"{key} 未提供；不能宣称对应身份已验证")
            elif key != "clock_ghz":
                require(
                    isinstance(ctx[key], str) and ctx[key],
                    f"{key} 必须为非空身份／口径",
                )
        if ctx["clock_ghz"] is not None:
            number(ctx["clock_ghz"], "clock_ghz", positive=True)
        reader = Reader(root, doc.get("artifacts"))
        result = mapping(reader.get(doc["result"]), "result")
        self.context(result.get("context"), ctx, "result.context")
        cycles = number(result.get("cycles"), "result.cycles")
        require(
            result.get("complete") is True and result.get("feasible") is True,
            "最终结果未完成或不可行",
        )
        if result.get("backend") != "simpy":
            self.note("backend", "最终值未绑定 SimPy；保留初筛／条件结果")
        if ctx["scope"] != "all_cores_shared":
            self.note("scope", "未声明全核共享范围；不提升为完整全核资格")
        if result.get("us") is not None:
            require(ctx["clock_ghz"] is not None, "微秒换算缺少时钟")
            number(result["us"], "result.us")
            require(
                math.isclose(
                    result["us"],
                    cycles / (ctx["clock_ghz"] * 1000),
                    rel_tol=1e-9,
                    abs_tol=1e-9,
                ),
                "周期／微秒不一致",
            )
        self.check_evidence(doc, reader, ctx)
        self.check_costs(doc, reader, ctx)
        self.check_search(doc, reader, mode, ctx, changes)
        for ref in sequence(doc.get("balance", []), "balance"):
            self.check_balance(mapping(reader.get(ref), "balance"), ctx)
        if not doc.get("balance"):
            self.note("balance_missing", "未提供逐阶段核负载，均衡未验证")
        self.check_trace(doc, reader, cycles, ctx)
        for ref in sequence(doc.get("deliveries", []), "deliveries"):
            delivered = mapping(reader.get(ref), "delivery")
            self.context(delivered.get("context"), ctx, "delivery.context")
            require(same(delivered.get("cycles"), cycles), "交付耗时与最终结果不一致")
        coverage = sequence(doc.get("coverage", []), "coverage")
        seen = set()
        for row in coverage:
            mapping(row, "coverage row")
            require(
                isinstance(row.get("id"), str) and row["id"] not in seen,
                "覆盖项 ID 缺失或重复",
            )
            seen.add(row["id"])
            require(
                row.get("status") in ("modeled", "unknown", "excluded"),
                "未知工作覆盖状态",
            )
            if row["status"] != "modeled":
                require(bool(row.get("reason")), "未覆盖工作必须说明原因")
                self.note(
                    "work_coverage", f"{row['id']}: {row['status']}；{row['reason']}"
                )
        if not coverage:
            self.note(
                "work_coverage", "缺完整语义工作清单；不能由局部图推断完整算子覆盖"
            )
        self.note(
            "semantic_boundary",
            "工作清单的语义完整性及适配正确性仍需人工／独立参考核对",
        )
        return dict(
            mode=mode,
            cycles=cycles,
            record_status="consistent",
            evidence_checks=self.checks,
            balance=self.balance,
            diagnostics=self.diagnostics,
            qualification="conditional",
            summary="记录一致；仅核对所提供证据，不证明设备正确性或全局最优",
        )

    def check_evidence(self, doc, reader, ctx):
        names = set()
        for row in sequence(doc.get("checks", []), "checks"):
            mapping(row, "check")
            name = row.get("name")
            require(
                isinstance(name, str) and name and name not in names,
                "检查名称缺失或重复",
            )
            names.add(name)
            require(type(row.get("applicable")) is bool, "检查缺 applicable")
            if not row["applicable"]:
                require(
                    isinstance(row.get("reason"), str) and row["reason"],
                    "不适用需语义依据",
                )
                self.checks.append(
                    dict(name=name, status="not_applicable", reason=row["reason"])
                )
            elif row.get("evidence") is None:
                self.checks.append(dict(name=name, status="unverified"))
                self.note("check_missing", f"{name} 缺实际执行证据")
            else:
                expected = row.get("expected", True)
                require(
                    expected is True or expected in ("passed", "valid", "complete"),
                    "检查只接受明确成功值",
                )
                require(
                    same(reader.get(row["evidence"]), expected),
                    f"{name} 执行证据未通过",
                )
                if row.get("context") is None:
                    self.note("check_unbound", f"{name} 的通过记录缺少执行上下文绑定")
                    status = "unverified"
                else:
                    self.context(
                        reader.get(row["context"]), ctx, f"check.{name}.context"
                    )
                    status = "reported_pass"
                self.checks.append(
                    dict(name=name, status=status, evidence=row["evidence"])
                )
        for name in ("capacity", "dependencies", "workload", "resources_released"):
            if name not in names:
                self.note("check_missing", f"{name} 未登记，不能推断已检查")

    def check_costs(self, doc, reader, ctx):
        charged = set()
        ids = set()
        costs = sequence(doc.get("costs", []), "costs")
        for row in costs:
            mapping(row, "cost")
            name = row.get("id")
            require(
                isinstance(name, str) and name and name not in ids, "成本 ID 缺失或重复"
            )
            ids.add(name)
            covers = sequence(row.get("covers"), "cost.covers")
            require(
                bool(covers) and all(isinstance(x, str) and x for x in covers),
                "成本需列明实际计费工作 ID",
            )
            require(
                len(covers) == len(set(covers)) and not charged.intersection(covers),
                "同一工作重复计费",
            )
            charged.update(covers)
            if row.get("profile") is None:
                self.note("cost_unknown", f"{name} 无成本证据")
                continue
            profile = mapping(reader.get(row["profile"]), "cost.profile")
            source = profile.get("source")
            require(
                source
                in (
                    "vfmodel_stream",
                    "vfmodel_compiled",
                    "analytic",
                    "compiled",
                    "assumed",
                    "unknown",
                    "measured",
                ),
                "未知成本来源",
            )
            require(
                profile.get("kind") in ("service", "scope"),
                "成本必须区分 service/scope",
            )
            require(profile.get("unit") in ("cycles", "ns", "us"), "未知成本单位")
            if source != "unknown":
                number(profile.get("value"), "cost.value")
            if source in ("assumed", "unknown"):
                self.note("cost_assumed", f"{name} 为假设／未知成本")
            actual = mapping(row.get("invocation"), "cost.invocation")
            domain = mapping(profile.get("applies_to"), "cost.applies_to")
            if not domain:
                self.note("cost_domain", f"{name} 成本适用域未说明")
            for key, value in domain.items():
                if (
                    key == "hardware"
                    and not same(actual.get(key), value)
                    and row.get("hardware_migration")
                ):
                    self.note(
                        "hardware_migration",
                        f"{name} 跨硬件成本迁移：{row['hardware_migration']}",
                    )
                else:
                    require(
                        key in actual and same(actual[key], value),
                        f"{name} 超出成本适用域 {key}",
                    )
            if "hardware" in actual:
                require(
                    same(actual["hardware"], ctx["hardware"]),
                    f"{name} 调用硬件与任务不一致",
                )
            if source == "vfmodel_compiled":
                check_compiled_profile(profile, reader, ctx)
            if source == "vfmodel_stream":
                check_stream_profile(profile, reader, ctx)
            if source in ("measured", "compiled"):
                if not all(
                    key in domain for key in ("hardware", "implementation")
                ) or not profile.get("provenance"):
                    self.note("cost_provenance", f"{name} 缺实现／硬件／编译或采样来源")
            includes = sequence(profile.get("includes", []), "cost.includes")
            if profile["kind"] == "service":
                require(
                    not set(includes).intersection({"waiting", "transfer"}),
                    "纯服务不能包含等待／搬运",
                )
            elif not row.get("boundary_note"):
                self.note("scope_boundary", f"{name} 复合区间缺边界说明")
        if not costs:
            self.note("cost_coverage", "未提供成本覆盖；不推断向量／控制成本为零")

    def check_search(self, doc, reader, mode, ctx, allowed):
        ref = doc.get("search")
        if ref is None:
            require(mode == "evaluate", "寻优模式缺实际搜索记录")
            return
        search = mapping(reader.get(ref), "search")
        self.context(search.get("context"), ctx, "search.context")
        require(
            (mode == "structure" and "mode" not in search)
            or (mode != "structure" and search.get("mode") == mode),
            "搜索模式与任务不一致",
        )
        require(type(search.get("executed")) is bool, "搜索缺 executed")
        for field in ("evaluated", "backend_calls", "cache_hits"):
            if field in search:
                number(search[field], "search." + field, integer=True)
                require(
                    mode != "evaluate" or search[field] == 0,
                    "固定评估的搜索计数必须为零",
                )
        if "evaluation_accounting" in search:
            require(
                search["evaluation_accounting"] == "one_backend_call_or_cache_hit",
                "未知搜索计账口径",
            )
            require(
                all(
                    field in search
                    for field in ("evaluated", "backend_calls", "cache_hits")
                ),
                "完整评价计账缺少评分、后端调用或缓存命中数",
            )
            require(
                search["evaluated"] == search["backend_calls"] + search["cache_hits"],
                "完整评价评分数与后端调用／缓存命中数不一致",
            )
        if mode == "evaluate":
            require(
                search["executed"] is False and not search.get("changes"),
                "固定评估不能执行搜索／改变参数",
            )
            for family in sequence(search.get("families", []), "search.families"):
                mapping(family, "family")
                require(
                    number(family.get("evaluated"), "family.evaluated", integer=True)
                    == 0,
                    "固定评估的实现族搜索计数必须为零",
                )
            return
        require(search["executed"] is True, "寻优模式未执行搜索")
        number(search.get("evaluated"), "search.evaluated", positive=True, integer=True)
        for change in sequence(search.get("changes"), "search.changes"):
            mapping(change, "change")
            require(change.get("field") in allowed, "搜索越过允许变化范围")
            require(change.get("kind") in ("parameter", "structure"), "未知变化类别")
            require(
                mode != "tune" or change["kind"] == "parameter", "参数模式越界改结构"
            )
        families = sequence(search.get("families"), "search.families")
        require(bool(families), "缺实现族搜索覆盖")
        names = set()
        for family in families:
            mapping(family, "family")
            name = family.get("id")
            require(
                isinstance(name, str) and name and name not in names,
                "实现族 ID 缺失或重复",
            )
            names.add(name)
            number(family.get("evaluated"), "family.evaluated", integer=True)
            if family["evaluated"] == 0:
                self.note("family_unsearched", f"{family.get('id')} 未实际评分")
        require(
            sum(f["evaluated"] for f in families) == search["evaluated"],
            "族内与总体评分数量不一致",
        )
        if mode == "tune":
            require(len(families) == 1, "参数模式不能比较多个实现族")
        if mode in ("explore", "structure"):
            require(bool(search.get("structure_exploration")), "缺实际结构探索依据")
        if not search.get("stop_reason") or "uncovered" not in search:
            self.note("search_coverage", "缺停止原因或未覆盖空间")

    def check_balance(self, row, ctx):
        self.context(row.get("context"), ctx, "balance.context")
        stage, engine = row.get("stage"), row.get("engine")
        require(
            isinstance(stage, str) and stage and isinstance(engine, str) and engine,
            "分核需声明阶段／执行单元类型",
        )
        require((stage, engine) not in self.balance_keys, "重复的阶段／执行单元负载")
        self.balance_keys.add((stage, engine))
        available = sequence(row.get("available_units"), "available_units")
        require(
            available
            and all(isinstance(x, str) and x for x in available)
            and len(available) == len(set(available)),
            "可用物理单元重复或缺失",
        )
        cores = sequence(row.get("cores"), "cores")
        seen, resources, finishes, active = set(), {}, [], 0
        for core in cores:
            mapping(core, "core")
            owner = core.get("id")
            require(
                isinstance(owner, str) and owner in available and owner not in seen,
                "未知／重复 owner",
            )
            seen.add(owner)
            tasks = number(core.get("tasks"), "tasks", integer=True)
            active += bool(tasks)
            service = mapping(core.get("service_cycles", {}), "service_cycles")
            for pipe, cycles in service.items():
                number(cycles, f"{pipe}.cycles")
                require(tasks > 0 or cycles == 0, "无任务核却声明服务负载")
                resources.setdefault(pipe, []).append(cycles)
            if tasks and core.get("work_finish") is not None:
                finishes.append(number(core["work_finish"], "work_finish"))
        ratios = {}
        if row.get("load_basis") == "service_cycles":
            for pipe, values in resources.items():
                ratios[pipe] = (
                    max(values) * len(available) / sum(values) if sum(values) else None
                )
        else:
            self.note(
                "service_unknown",
                f"{stage}/{engine} 不是可分离服务周期，不计算服务失衡",
            )
        if row.get("demand_model") != "pipes":
            self.note("scalar_demand", f"{stage}/{engine} 未证明使用完整多资源成本")
        if active < len(available) and not row.get("idle_reason"):
            self.note("idle_units", f"{stage}/{engine} 存在未解释的空闲单元")
        if not resources:
            self.note("demand_missing", f"{stage}/{engine} 缺各流水线服务量")
        spread = None
        if len(finishes) == active and active and row.get("finish_basis") == "work":
            spread = max(finishes) - min(finishes)
        else:
            self.note(
                "finish_unknown",
                f"{stage}/{engine} 未提供全部工作完成时刻，不能用共同 barrier 代替",
            )
        atoms = row.get("atoms")
        granularity = None
        if atoms is not None:
            sequence(atoms, "atoms")
            atom_ids, atom_resources = set(), {}
            for atom in atoms:
                mapping(atom, "atom")
                atom_id = atom.get("id")
                require(
                    isinstance(atom_id, str) and atom_id and atom_id not in atom_ids,
                    "原子 ID 缺失或重复",
                )
                atom_ids.add(atom_id)
                for pipe, cycles in mapping(
                    atom.get("service_cycles"), "atom.service_cycles"
                ).items():
                    atom_resources.setdefault(pipe, []).append(
                        number(cycles, f"atom.{pipe}")
                    )
            require(
                row.get("load_basis") == "service_cycles",
                "原子需求须与核负载同为服务周期",
            )
            granularity = {}
            for pipe in sorted(set(atom_resources) | set(resources)):
                values = atom_resources.get(pipe, [])
                total = sum(resources.get(pipe, []))
                require(
                    math.isclose(sum(values), total, rel_tol=1e-9, abs_tol=1e-9),
                    f"{pipe} 原子与核负载总量不守恒",
                )
                mean = total / len(available)
                granularity[pipe] = dict(
                    max_atom=max(values, default=0),
                    mean_per_unit=mean,
                    max_atom_over_mean=max(values, default=0) / mean if mean else None,
                )
        self.balance.append(
            dict(
                stage=stage,
                engine=engine,
                available=len(available),
                active=active,
                coverage=active / len(available),
                service_imbalance=ratios,
                work_finish_spread=spread,
                atom_granularity=granularity,
            )
        )

    def check_trace(self, doc, reader, cycles, ctx):
        trace = doc.get("trace")
        if trace is None:
            self.note("trace_missing", "无最终时间线绑定")
            return
        mapping(trace, "trace")
        if trace.get("context") is not None:
            self.context(reader.get(trace["context"]), ctx, "trace.context")
        else:
            self.note(
                "trace_unbound", "trace 未绑定执行上下文；相同末时刻不证明同一执行"
            )
        events = sequence(reader.get(trace["events"]), "trace.events")
        require(trace.get("unit") in ("cycles", "us"), "trace 必须声明 cycles/us")
        scale = 1
        if trace["unit"] == "us":
            require(ctx["clock_ghz"] is not None, "trace 微秒换算缺时钟")
            scale = ctx["clock_ghz"] * 1000
        endpoints = []
        for event in events:
            mapping(event, "event")
            # Chrome Trace 的 metadata 不是时间事件。
            if trace.get("format") == "chrome" and event.get("ph") != "X":
                continue
            start = number(event.get(trace.get("start_field", "start")), "event.start")
            if "duration_field" in trace:
                end = start + number(
                    event.get(trace["duration_field"]), "event.duration"
                )
            else:
                end = number(event.get(trace.get("end_field", "end")), "event.end")
            require(end >= start, "trace 时间区间反向")
            endpoints.append(end)
        origin = number(trace.get("window_start", 0), "trace.window_start")
        require(endpoints or cycles == 0, "非零耗时无 trace 事件")
        require(
            math.isclose(
                (max(endpoints, default=origin) - origin) * scale,
                cycles,
                rel_tol=1e-9,
                abs_tol=1e-9,
            ),
            "trace 末事件与完整耗时不一致",
        )


def check_document(document, root):
    audit = Audit()
    try:
        return audit.run(document, Path(root))
    except (
        RecordError,
        OSError,
        UnicodeError,
        json.JSONDecodeError,
        KeyError,
        TypeError,
        ValueError,
        OverflowError,
    ) as exc:
        return dict(
            record_status="invalid",
            qualification="not_established",
            evidence_checks=audit.checks,
            balance=audit.balance,
            diagnostics=[
                *audit.diagnostics,
                dict(level="error", code="invalid_record", message=str(exc)),
            ],
            summary="证据记录存在错误；不能作为已完成交付",
        )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("record", type=Path, help="任务 JSON；不执行其中的命令")
    parser.add_argument(
        "--root", type=Path, help="显式证据根目录，默认任务文件所在目录"
    )
    args = parser.parse_args(argv)
    try:
        root = (args.root or args.record.parent).resolve()
        path = allowed_path(root, args.record.resolve())
        result = check_document(load_json(path.read_bytes()), root)
    except (RecordError, OSError, UnicodeError, json.JSONDecodeError) as exc:
        print(
            json.dumps(
                dict(record_status="invalid", summary=str(exc)), ensure_ascii=False
            )
        )
        return 2
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    return 1 if result["record_status"] == "invalid" else 0


if __name__ == "__main__":
    sys.exit(main())
