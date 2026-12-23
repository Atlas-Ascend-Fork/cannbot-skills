# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""声明式物理模型的有界分核编排；复用框架构造、分配、执行及校验。

不接受逐算子分配器、物理映射函数或评价回调。参数域来自现有 search.yaml，
语义、原子和物理程序来自现有定义；不证明任意算子的语义或成本准确性。
"""

from collections import Counter, defaultdict
from copy import deepcopy
import importlib.util
import json
from pathlib import Path

import yaml

from accel_model.kernel.core.implementation_cost import cost_hardware_signature
from accel_model.kernel.operator_layout import definition_path, search_path
from accel_model.kernel.resources.topology import load_hardware_topology
from accel_model.model.case.config import load_config
from accel_model.model.case.operator_bundle import load_operator_semantic
from accel_model.model.case.scenario import scenario_identity
from accel_model.model.graph.schema.semantic import semantic_signature
from accel_model.model.graph.schema.workload import load_workload
from accel_model.model.identity import stable_identity
from accel_model.model.physical import evaluate
from accel_model.model.physical.compile import compile_config
from accel_model.model.physical.expr import resolve
from accel_model.model.split import EvaluationResult, load_operator
from accel_model.model.split.model.ir import freeze
from accel_model.model.split.operator.lowering import serialize_assignment
from accel_model.model.split.operator.demand import task_demand
from accel_model.model.split.evaluation.protocol import candidate_signature
from accel_model.model.split.schedule.pipeline import run_assignment_pipeline
from accel_model.model.validation import validate_case
from accel_model.model.vf.compiled import (
    hardware_signature as compiled_hardware_signature,
)
from accel_model.optimize.construction import (
    iter_parameter_points,
    parameter_space_size,
)
from accel_model.optimize.dag.hooks import candidates, tiles_dim
from accel_model.optimize.split.space import GridSeeder

# 沿用框架的完整排名及其并列规则；此任务工具不定义第二套目标函数。
from accel_model.optimize.split.engine import _build_candidate, _sort_key


_spec = importlib.util.spec_from_file_location(
    "_theory_balance_budget", Path(__file__).with_name("balance_search.py")
)
_budget_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_budget_module)
SearchBudget = _budget_module.SearchBudget
BudgetExhausted = _budget_module.BudgetExhausted

_reuse_spec = importlib.util.spec_from_file_location(
    "_theory_result_reuse", Path(__file__).with_name("result_reuse.py")
)
_reuse_module = importlib.util.module_from_spec(_reuse_spec)
_reuse_spec.loader.exec_module(_reuse_module)
CacheError = _reuse_module.CacheError


class UnsupportedModel(ValueError):
    """模型尚不能走无逐算子回调的公共物理路径。"""


def _json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False))


def _safe_path(path):
    path = Path(path).absolute()
    if path.is_relative_to("/tmp") or path.resolve().is_relative_to("/tmp"):
        raise ValueError("禁止系统临时目录")
    return path.resolve()


def _context(cfg):
    topology = load_hardware_topology(cfg["hardware"])
    return dict(
        params=cfg["params"],
        hardware=dict(groups=topology.groups, aiv_per_aic=topology.aiv_per_aic),
        task={},
        index={},
        loop={},
    )


def _check_model(root, cfg):
    if not cfg["operator"].get("physical_execution"):
        raise UnsupportedModel("缺少 physical_execution；逻辑共享入口不能冒充物理全核")
    if cfg["operator"]["physical_execution"]["execution"]["memory_service"] != "shared":
        raise UnsupportedModel("需要模型显式声明 shared；适配器不替换搬运模型")
    if cfg["params"].get("_vfmodel"):
        raise UnsupportedModel(
            "旧外部 VF 配置已下线，原生 vec.vfmodel 使用 vfmodel_stream 绑定"
        )
    if not Path(definition_path(root, "split.yaml")).is_file():
        raise UnsupportedModel("需要声明式 split.yaml；不导入逐算子分配 hook")


def _instruction_fields(body):
    """仅扫描声明的 VF 成本来源，不展开循环或推断实际执行次数。"""
    for node in body:
        for kind in ("move", "mmad", "vec"):
            if kind in node:
                yield node[kind]
        for section, key in (("loop", "body"), ("if", "then")):
            if section in node:
                yield from _instruction_fields(node[section][key])


def _stream_specs(cfg):
    for name, stage in (cfg["operator"].get("dag") or {}).items():
        if name != "dtypes":
            for leaf in _instruction_fields(stage.get("body", [])):
                spec = leaf.get("vfmodel")
                if isinstance(spec, dict) and spec.get("model") == "vfmodel_stream":
                    yield spec
                elif (
                    spec is None
                    and "numeric" in leaf
                    and (
                        "cycles" not in leaf
                        or leaf["numeric"].get("operation") == "program"
                    )
                ):
                    yield {"model": "vfmodel_stream"}


def _source_identity(root, cfg):
    paths = [
        Path(definition_path(root, name))
        for name in (
            "operator.yaml",
            "dag.yaml",
            "split.yaml",
            "workload.yaml",
            "semantic.yaml",
            "costs.yaml",
        )
    ]
    paths.append(Path(search_path(root)))
    paths = [_safe_path(p) for p in paths]
    identity = dict(
        hardware=cfg["hardware"],
        documents={p.name: p.read_text() for p in paths if p.is_file()},
    )
    if any(_stream_specs(cfg)):
        from accel_model.plugins.vfmodel.stream_adapter import (
            SCHEMA,
            PredictionError,
            host_runtime,
        )

        try:
            runtime = host_runtime()
            from accel_model.model.vf.stream_binding import RULESET

            identity["vf_runtime"] = dict(
                ruleset=RULESET,
                request_schema=SCHEMA,
                manifest=runtime.manifest_sha256,
                library=runtime.verify(),
            )
        except PredictionError as error:
            # 失效的运行包不能命中先前的周期。实际评价会保留预测器的拒绝原因。
            identity["vf_runtime"] = dict(unavailable=str(error))
    return stable_identity(identity)


def inspect_capabilities(root, parameters, strategy):
    """现有发现器给出可生成方向；声明式参数路径仍独立核对，不外推支持。"""
    from accel_model.optimize.graph.global_search.discovery import discover_sites
    from accel_model.optimize.graph.global_search.discovery_native import NativeSeed
    from accel_model.optimize.graph.global_search.search_limits import (
        ConstructionBudgetExceeded,
    )

    spec = dict(
        mechanisms=["partition", "placement", "split_k"],
        cores=[strategy["ncores"]],
        partition_rules=["contiguous", "balanced_greedy", "balanced_round"],
    )
    try:
        sites, records = discover_sites(NativeSeed(str(root), parameters), spec)
    except (ValueError, ConstructionBudgetExceeded) as exc:
        return dict(
            status="discovery_unavailable", reason=str(exc), sites={}, records=[]
        )
    return dict(
        status="discovered",
        sites=sites,
        records=records,
        limitation="发现器结果不证明已执行；参数与分核实际覆盖以搜索账本为准",
    )


def parameter_domain(root, cfg, *, limit=4096):
    """只解释现有 parameter_space；候选值及有限组合由框架生成。"""
    path = Path(search_path(root))
    spec = yaml.safe_load(path.read_text()) if path.is_file() else {}
    dimensions = []
    for entry in (spec or {}).get("parameter_space", []):
        if not {"name", "role", "tiles", "cands"} <= set(entry):
            raise ValueError("parameter_space 缺少现有框架要求的 name/role/tiles/cands")
        name = entry["name"]
        if name not in cfg["params"]:
            raise ValueError(f"候选参数没有固定起点: {name}")
        values = tuple(candidates(entry, tiles_dim(entry, cfg["params"])))
        dimensions.append((name, values))
    size = parameter_space_size(dimensions, limit=limit)
    return tuple(dimensions), size


def _case_binding(root, cfg):
    """冻结参数化语义、声明的必需输入及实际执行场景。"""
    semantic_path = Path(definition_path(root, "semantic.yaml"))
    workload_path = Path(definition_path(root, "workload.yaml"))
    if not semantic_path.is_file() or not workload_path.is_file():
        return None
    graph, registry = load_operator_semantic(root, cfg["params"])
    required = load_workload(workload_path)["parameters"]["required"]
    return dict(
        semantic=semantic_signature(graph, registry),
        required_inputs=stable_identity(
            {name: cfg["params"][name] for name in required}
        ),
        execution_scenario=scenario_identity(cfg["operator"].get("execution_scenario")),
    )


def _assignment_rows(assignment):
    return Counter(
        (core.core_id, stable_identity(task.to_mapping()))
        for core in assignment.cores
        for task in core.tasks
    )


def _events(model, streams):
    events = []
    for unit, stream in zip(model["units"], streams):
        hardware_signature = None
        for instruction in stream:
            event = dict(
                engine=unit["name"],
                program=unit["program"],
                group=unit["engine"]["group"],
                kind=unit["engine"]["kind"],
                lane=unit["engine"]["lane"],
                stage=instruction.stage,
                name=instruction.name,
                instruction_id=instruction.dag_id,
                pipe=instruction.pipe,
                op=instruction.op,
                start=instruction.start,
                end=instruction.end,
                service_cycles=instruction.cycles,
                bytes=instruction.data_bytes,
                macs=instruction.mac_ops,
            )
            prediction = getattr(instruction, "vf_stream_prediction", None)
            if prediction is not None:
                if hardware_signature is None:
                    hardware_signature = cost_hardware_signature(
                        unit["config"]["hardware"]
                    )
                event["vf_hardware_signature"] = hardware_signature
                event["vf_target_family"] = unit["config"]["hardware"]["compute"][
                    "vec"
                ]["target_family"]
                event["vf_stream_prediction"] = dict(
                    cycles=instruction.cycles, provenance=prediction
                )
            compiled = getattr(instruction, "vf_compiled_prediction", None)
            if compiled is not None:
                event["vf_hardware_signature"] = compiled_hardware_signature(
                    unit["config"]["hardware"]
                )
                event["vf_target_family"] = unit["config"]["hardware"]["compute"][
                    "vec"
                ]["target_family"]
                event["vf_compiled_prediction"] = dict(
                    cycles=instruction.cycles, provenance=compiled
                )
            events.append(event)
    return events


def _stream_requests(cfg, events):
    """按实际运行包和策略关联已执行的请求，每份指令流只保存一次。"""
    observed = {
        event["vf_stream_prediction"]["provenance"]["request_key"]: event[
            "vf_stream_prediction"
        ]["provenance"]["runtime"]
        for event in events
        if "vf_stream_prediction" in event
    }
    if not observed:
        return {}
    from accel_model.plugins.vfmodel.stream_adapter import digest

    request_fields = ("request", "binding", "accept_estimated")
    requests = {}
    for event in events:
        proof = event.get("vf_stream_prediction", {}).get("provenance", {})
        winner = proof.get("winner")
        if winner is not None:
            inputs = {key: winner[key] for key in request_fields}
            inputs["runtime"] = proof["runtime"]
            if digest(inputs) != proof["request_key"]:
                raise ValueError("VFModel 搜索赢家与已执行请求不符")
            requests[proof["request_key"]] = inputs
    for runtime in set(observed.values()):
        for spec in _stream_specs(cfg):
            artifact = spec.get("artifact")
            if artifact is None:
                continue
            inputs = {key: artifact[key] for key in request_fields}
            inputs["runtime"] = runtime
            key = digest(inputs)
            if key in observed:
                requests.setdefault(key, inputs)
    if requests.keys() != observed.keys():
        raise ValueError("实际 VFModel 预测缺少对应的冻结请求")
    return requests


def balance_evidence(model, events, available_groups):
    """读取同次实际指令；逐阶段保留空闲核和 lane，不参与分配或评分。"""
    topology = load_hardware_topology(model["config"]["hardware"])
    groups = available_groups
    reports = []
    for name, program in model["physical_execution"]["programs"].items():
        kind = program["placement"]["kind"]
        controls = set(program.get("non_commands", []))
        for stage in program["stages"]:
            # AIV 所有硬件 lane 均进入分母；固定 lane 限制另列，不隐藏空闲。
            engines = []
            for group in range(groups):
                engines.extend(e for e in topology.engines(group) if e.kind == kind)
            rows = []
            for engine in engines:
                selected = [
                    e
                    for e in events
                    if e["engine"] == engine.key
                    and e["stage"] == stage
                    and e["program"] == name
                ]
                # 复用模型已声明的控制锚点；不按指令名称或耗时猜测同步。
                work = [e for e in selected if e["instruction_id"] not in controls]
                load, work_load, control_load = (
                    defaultdict(float),
                    defaultdict(float),
                    defaultdict(float),
                )
                for event in selected:
                    load[event["pipe"]] += event["service_cycles"]
                    target = (
                        control_load
                        if event["instruction_id"] in controls
                        else work_load
                    )
                    target[event["pipe"]] += event["service_cycles"]
                rows.append(
                    dict(
                        engine=engine.key,
                        group=engine.group,
                        lane=engine.lane,
                        instructions=len(selected),
                        service_cycles=dict(load),
                        work_instructions=len(work),
                        control_instructions=len(selected) - len(work),
                        work_service_cycles=dict(work_load),
                        control_service_cycles=dict(control_load),
                        finished=max((e["end"] for e in work), default=None),
                        execution_finished=max((e["end"] for e in selected), default=0),
                    )
                )
            resources = sorted({r for row in rows for r in row["work_service_cycles"]})
            ratios = {}
            for resource in resources:
                values = [row["work_service_cycles"].get(resource, 0) for row in rows]
                mean = sum(values) / len(values) if values else 0
                ratios[resource] = max(values) / mean if mean else None
            finished = [r["finished"] for r in rows if r["work_instructions"]]
            reports.append(
                dict(
                    program=name,
                    stage=stage,
                    kind=kind,
                    units=rows,
                    available=len(rows),
                    active=len(finished),
                    imbalance=ratios,
                    tail_cycles=max(finished) - min(finished) if finished else None,
                    placement=program["placement"],
                    work_basis="按 program.non_commands 排除控制锚点；其他实际指令计为工作",
                    service_source="工作指令的冻结服务需求；控制服务另列，非实测，不含事件跨度中的等待",
                )
            )
    return reports


class PhysicalEvaluator:
    """一个共用适配器；所有任务、owner、依赖及资源由 compile_config 构建。"""

    engine = "simpy_shared"

    def __init__(
        self, root, cfg, strategy, observations, *, available_groups=None, reuse=None
    ):
        self.root, self.cfg = root, deepcopy(cfg)
        self.strategy, self.observations = deepcopy(strategy), observations
        self.plan = None
        self.available_groups = available_groups or strategy["ncores"]
        self.reuse = reuse

    def _result(self, assignment, raw=None):
        cores = []
        for core_id in range(assignment.ncores):
            physical = [
                c
                for c in (raw or {}).get("cores", [])
                if c["engine"]["group"] == core_id
            ]
            core = next((c for c in assignment.cores if c.core_id == core_id), None)
            busy = defaultdict(float)
            for item in physical:
                for pipe, cycles in item["pipe_latency_sum"].items():
                    busy[pipe] += cycles
            cores.append(
                dict(
                    core_id=core_id,
                    tasks=len(core.tasks) if core else 0,
                    time=max((c["cycles"] for c in physical), default=0),
                    pipe_busy=dict(busy),
                    feasible=raw is not None,
                )
            )
        heavy = max(cores, key=lambda c: c["time"])
        return EvaluationResult(
            (raw or {}).get("total", 0),
            heavy["core_id"],
            freeze(heavy["pipe_busy"]),
            raw is not None,
            cores=freeze(cores).values,
            ncores=assignment.ncores,
            engine=self.engine,
            model="declarative_physical_execution",
            cache_model="shared_estimated",
            scheduler_model="physical_shared_simpy",
            parameter_source="frozen_model",
        )

    def prepare(self, assignment):
        self.cfg["operator"]["run"]["split_strategy"] = deepcopy(self.strategy)
        try:
            if assignment.ncores > self.available_groups:
                raise ValueError("候选核数超过本次固定运行配额")
            self.plan = compile_config(self.root, self.cfg)
            model = self.plan.materialize()
            # task_metadata 是报告附加字段，不得影响任务身份的比较。
            original_fields = set()
            for core in assignment.cores:
                for task in core.tasks:
                    original_fields.update(task)
            actual = Counter(
                (
                    u["engine"]["group"],
                    stable_identity(
                        {k: v for k, v in t.items() if k in original_fields}
                    ),
                )
                for u in model["units"]
                for g in u["task_groups"]
                for t in g
            )
            if actual != _assignment_rows(assignment):
                raise ValueError("物理执行与搜索 Assignment 不一致")
        except (ValueError, KeyError) as exc:
            self.observations.append(
                dict(
                    strategy=self.strategy,
                    params=self.cfg["params"],
                    status="preparation_rejected",
                    error=f"{type(exc).__name__}: {exc}",
                    backend_attempted=False,
                )
            )
            return self._result(assignment)
        return self.reuse.lookup(self, assignment) if self.reuse is not None else None

    def evaluate(self, assignment):
        from accel_model.kernel.core.errors import DeadlockError
        from accel_model.kernel.resources.capacity import CapacityError

        if self.plan is None:
            raise RuntimeError("评价前必须编译物理计划")
        model = self.plan.materialize()
        try:
            raw, streams = evaluate(model, "simpy", True)
            checks = validate_case(self.root, model, {"simpy": raw}, {"simpy": streams})
        except (ValueError, CapacityError, DeadlockError) as exc:
            self.observations.append(
                dict(
                    strategy=self.strategy,
                    params=self.cfg["params"],
                    status="execution_rejected",
                    error=f"{type(exc).__name__}: {exc}",
                    backend_attempted=True,
                )
            )
            return self._result(assignment)
        events = _events(model, streams)
        from accel_model.app.report.exporter import physical_trace

        hooks = load_operator(str(self.root))
        atoms = defaultdict(float)
        for core in assignment.cores:
            for task in core.tasks:
                atom = (
                    hooks.spec.constraints.atom_key(task)
                    if self.strategy.get("granularity") == "unit"
                    else task.task_id
                )
                atoms[stable_identity(atom)] += task_demand(
                    hooks, task, self.cfg["params"]
                ).compute
        mean = sum(atoms.values()) / self.available_groups
        evidence = dict(
            strategy=self.strategy,
            params=self.cfg["params"],
            status="evaluated",
            backend_attempted=True,
            plan_signature=self.plan.signature,
            cycles=raw["total"],
            scope="all_physical_engines",
            checks=checks,
            result=raw,
            assignment=serialize_assignment(assignment),
            events=events,
            balance=balance_evidence(model, events, self.available_groups),
            atom_limit=dict(
                task_cost_source="声明式 task_cost；当前 YAML 无 pipe_costs 字段",
                scope="available_physical_groups",
                available_groups=self.available_groups,
                atoms=dict(atoms),
                max_atom=max(atoms.values(), default=0),
                mean_per_group=mean,
                max_atom_over_mean=max(atoms.values()) / mean if mean else None,
            ),
        )
        self.observations.append(evidence)
        self.evidence = evidence
        self.trace = physical_trace(
            model["units"], streams, model["hardware_profile"]["clock_ghz"]
        )
        result = self._result(assignment, raw)
        if self.reuse is not None:
            self.reuse.publish(self, assignment, result)
        return result


def _feedback(evidence):
    if evidence is None:
        return [
            "固定点无有效结果；其他候选仅在声明范围和剩余预算内尝试，保留停止或失败原因"
        ]
    reasons = []
    if any(b["active"] < b["available"] for b in evidence["balance"]):
        reasons.append("存在未活动物理单元；尝试声明域内其他粒度／lane 参数")
    if any(
        v is not None and v > 1
        for b in evidence["balance"]
        for v in b["imbalance"].values()
    ):
        reasons.append("存在资源需求偏载；调用其他适用规则及现有邻域")
    if any(b["tail_cycles"] for b in evidence["balance"]):
        reasons.append("存在实际完成拖尾；复核声明范围内替代候选，不推断唯一等待原因")
    if (
        evidence["atom_limit"]["max_atom_over_mean"]
        and evidence["atom_limit"]["max_atom_over_mean"] > 1
    ):
        reasons.append("最大不可拆原子超过平均需求；保留语义限制，禁止强拆")
    return reasons or ["当前指标均衡；剩余声明参数域尚未比较完整耗时"]


def _coverage_comparison(selected, observations):
    if selected is None:
        return []
    result = []
    for row in selected["balance"]:
        alternatives = []
        for observation in observations:
            if observation["status"] != "evaluated":
                continue
            if any(
                b["program"] == row["program"]
                and b["stage"] == row["stage"]
                and b["kind"] == row["kind"]
                and b["active"] == row["available"]
                for b in observation["balance"]
            ):
                alternatives.append(observation)
        full = min(alternatives, key=lambda r: r["cycles"]) if alternatives else None
        result.append(
            dict(
                program=row["program"],
                stage=row["stage"],
                kind=row["kind"],
                active=row["active"],
                available=row["available"],
                status="full"
                if row["active"] == row["available"]
                else "compared"
                if full
                else "unresolved_or_constrained",
                best_full_coverage=None
                if full is None
                else dict(
                    cycles=full["cycles"],
                    plan_signature=full["plan_signature"],
                    instructions=len(full["events"]),
                    bytes=sum(e["bytes"] for e in full["events"]),
                    macs=full["result"]["macs"],
                ),
                selected=dict(
                    cycles=selected["cycles"],
                    instructions=len(selected["events"]),
                    bytes=sum(e["bytes"] for e in selected["events"]),
                    macs=selected["result"]["macs"],
                ),
                reason="按完整耗时及框架并列规则选优；全配额替代的实际工作列在同一记录"
                if full
                else "未取得全配额有效替代；结合原子、声明映射或预算说明，不能宣称均衡完成",
            )
        )
    return result


def write_evidence(output, selected, summary, plan):
    """投影到已有只读检查契约，不再次执行或提高原始证据资格。"""
    import hashlib

    checker_spec = importlib.util.spec_from_file_location(
        "_theory_auto_check", Path(__file__).with_name("check_evidence.py")
    )
    checker = importlib.util.module_from_spec(checker_spec)
    checker_spec.loader.exec_module(checker)
    model = plan.materialize()
    mode = summary["mode"]
    if mode == "tune" and not summary["search_executed"]:
        return
    context = dict(
        case=summary["case_identity"],
        hardware=stable_identity(model["config"]["hardware"]),
        implementation=plan.signature,
        cost=summary["source_identity"],
        policy=stable_identity(selected["strategy"]),
        scope="all_cores_shared",
        cache=model["execution_contract"]["memory_service"],
        clock_ghz=model["hardware_profile"]["clock_ghz"],
    )
    balance = []
    for row in selected["balance"]:
        balance.append(
            dict(
                context=context,
                stage=row["program"] + "/" + row["stage"],
                engine=row["kind"],
                available_units=[c["engine"] for c in row["units"]],
                cores=[
                    dict(
                        id=c["engine"],
                        tasks=c["work_instructions"],
                        service_cycles=c["work_service_cycles"],
                        work_finish=c["finished"],
                    )
                    for c in row["units"]
                ],
                task_count_basis="实际工作指令数，排除 program.non_commands 控制锚点；逻辑任务数见 result.json 的 assignment",
                work_basis=row["work_basis"],
                load_basis="service_cycles",
                finish_basis="work",
                demand_model="scalar",
                idle_reason="见原始 balance 的声明放置、atom_limit 及 summary 的全配额对照，未解决项继续保留",
            )
        )
    changes = [] if mode == "evaluate" else ["assignment", *summary["parameter_names"]]
    backend_calls = sum(
        r["confirmed_calls"] or 0
        for r in summary["budget"]["records"]
        if r["label"].startswith("round")
    )
    cache_hits = sum(
        r["label"].startswith("round")
        for r in summary["budget"].get("reuse_records", [])
    )
    count = backend_calls + cache_hits
    profiles, costs = [], []
    requests = _stream_requests(model["config"], selected["events"])
    for index, event in enumerate(selected["events"]):
        invocation = dict(
            hardware=context["hardware"],
            implementation=plan.signature,
            event=index,
            engine=event["engine"],
            stage=event["stage"],
            instruction=event["instruction_id"],
        )
        profile = dict(
            source="unknown",
            kind="service",
            unit="cycles",
            value=event["service_cycles"],
            applies_to=invocation,
            provenance="冻结的既有指令成本；本轮未审查或校准原始来源",
        )
        if "vf_stream_prediction" in event:
            prediction = event["vf_stream_prediction"]["provenance"]
            key = prediction["request_key"]
            binding = requests[key]["binding"]
            invocation.update(
                implementation=prediction["program_sha256"],
                request_key=key,
                target_family=event["vf_target_family"],
                timing_model=prediction["model"],
                model_scope=prediction["model_scope"],
                hardware_signature=event["vf_hardware_signature"],
                shape=binding["shape"],
                dtype=binding["dtype"],
                ub_offsets=binding["ub_offsets"],
            )
            invocation.update(binding)
            if "search_sha256" in prediction:
                invocation["search_sha256"] = prediction["search_sha256"]
            profile.update(
                source="vfmodel_stream",
                request=dict(
                    artifact="projection", pointer=f"/vf_stream_requests/{key}"
                ),
                provenance=dict(
                    artifact="result", pointer=f"/events/{index}/vf_stream_prediction"
                ),
            )
        if "vf_compiled_prediction" in event:
            proof = event["vf_compiled_prediction"]["provenance"]
            invocation.update(
                proof["binding"],
                implementation=proof["program_sha256"],
                request_key=proof["request_key"],
                hardware_signature=event["vf_hardware_signature"],
                timing_model=proof["model"],
                timing_backend=proof["timing_backend"],
            )
            profile.update(
                source="vfmodel_compiled",
                provenance=dict(
                    artifact="result", pointer=f"/events/{index}/vf_compiled_prediction"
                ),
            )
        profiles.append(profile)
        costs.append(
            dict(
                id=f"event{index}",
                covers=[f"event{index}"],
                profile=dict(artifact="projection", pointer=f"/profiles/{index}"),
                invocation=invocation,
            )
        )
    search_coverage = summary.get("search_coverage") or {}
    uncovered = [*summary["limitations"]]
    uncovered.extend(
        f"参数点 {item['point']} 因 {item['reason']} 停止；未覆盖候选见 coverage.unchecked_candidates"
        for item in search_coverage.get("point_stop_reasons", [])
    )
    uncovered.extend(
        f"参数点 {item['point']} 的局部邻域未核实：{item['reason']}"
        for item in search_coverage.get("unverified_neighborhoods", [])
    )
    uncovered.extend(
        f"参数点 {item['point']} 的同 case 身份未核实：{item['reason']}"
        for item in search_coverage.get("unverified_points", [])
    )
    projection = dict(
        context=context,
        scope_note="原始 scope=all_physical_engines；实际声明 shared 且全物理程序同一事件队列，交接归一化为 all_cores_shared",
        result=dict(
            context=context,
            cycles=selected["cycles"],
            complete=True,
            feasible=True,
            backend="simpy",
        ),
        balance=balance,
        profiles=profiles,
        search=dict(
            context=context,
            mode=mode,
            executed=summary["search_executed"],
            evaluated=count,
            backend_calls=backend_calls,
            cache_hits=cache_hits,
            evaluation_accounting="one_backend_call_or_cache_hit",
            changes=[
                dict(field=f, kind="parameter") for f in summary["actual_changes"]
            ],
            families=[dict(id=summary["source_identity"], evaluated=count)]
            if count
            else [],
            stop_reason=summary["stop_reason"],
            coverage=summary.get("search_coverage"),
            uncovered=uncovered,
        ),
    )
    if requests:
        projection["vf_stream_requests"] = requests
    _json(output / "projection.json", projection)
    artifacts = {
        name: dict(
            path=name + ".json",
            sha256=hashlib.sha256((output / (name + ".json")).read_bytes()).hexdigest(),
        )
        for name in ("projection", "result", "summary", "trace", "plan", "observations")
    }
    if (output / "reuse_origin").is_dir():
        for path in sorted((output / "reuse_origin").glob("*.json")):
            artifacts["reuse_origin_" + path.stem] = dict(
                path=str(path.relative_to(output)),
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            )

    def ref(name, pointer):
        return dict(artifact=name, pointer=pointer)

    checks = []
    for name, field in [
        ("dependencies", "instructions_complete"),
        ("resources_released", "resources_released"),
        ("workload", "assignment_coverage"),
    ]:
        checks.append(
            dict(
                name=name,
                applicable=True,
                evidence=ref("result", "/result/validation/" + field),
                context=ref("projection", "/context"),
            )
        )
    for name in ("capacity", "semantic", "numeric_execution"):
        passed = selected["checks"].get(name, {}).get("passed")
        checks.append(
            dict(
                name=name,
                applicable=True,
                **(
                    dict(
                        evidence=ref("result", "/checks/" + name + "/passed"),
                        context=ref("projection", "/context"),
                    )
                    if passed
                    else dict(
                        reason="该独立验证门未通过或未声明；不由资源完成或数值样本推定"
                    )
                ),
            )
        )
    checks.append(
        dict(name="device", applicable=False, reason="本轮冻结成本，无设备或编译校准")
    )
    record = dict(
        schema_version=2,
        task=dict(
            mode=mode,
            objective="声明实现族内的自动分核与完整物理评估",
            allowed_changes=changes,
        ),
        context=context,
        artifacts=artifacts,
        result=ref("projection", "/result"),
        search=ref("projection", "/search"),
        checks=checks,
        costs=costs,
        balance=[ref("projection", f"/balance/{i}") for i in range(len(balance))],
        coverage=[
            dict(id="declared_physical_model", status="modeled"),
            dict(
                id="original_operator_equivalence",
                status="unknown",
                reason="需独立核对完整语义；不由配置加载推定",
            ),
        ],
        trace=dict(
            events=ref("trace", "/traceEvents"),
            context=ref("projection", "/context"),
            unit="cycles",
            format="chrome",
            start_field="ts",
            duration_field="dur",
            window_start=0,
        ),
    )
    audit = checker.check_document(record, output)
    _json(output / "record.json", record)
    _json(output / "audit.json", audit)
    if audit["record_status"] != "consistent":
        raise ValueError(f"自动分核交接记录未通过检查: {audit['diagnostics'][-1]}")


def _run_auto_partition(
    operator_dir,
    output_dir,
    *,
    mode,
    parameters=None,
    experiment=None,
    budget=None,
    space_limit=4096,
    cache_dir=None,
):
    """从声明生成参数候选并调用现有分核搜索，不接收算子专用回调。

    此工具仅处理当前声明实现族，上层工作流负责跨族比较。
    """
    if mode not in ("evaluate", "tune"):
        raise ValueError("分核子任务只支持 evaluate 或 tune")
    root, output = _safe_path(operator_dir), _safe_path(output_dir)
    if output == root or root.is_relative_to(output):
        raise ValueError("输出目录不能覆盖模型目录")
    if output.exists() and any(output.iterdir()):
        raise ValueError("输出目录须为空；本入口不恢复旧搜索，防止旧结果混入")
    output.mkdir(parents=True, exist_ok=True)
    budget = budget or SearchBudget()
    try:
        initial = load_config(str(root), parameter_overrides=parameters or {})
        _check_model(root, initial)
        hooks = load_operator(str(root))
        dimensions, size = (
            ((), 1)
            if mode == "evaluate"
            else parameter_domain(root, initial, limit=space_limit)
        )
        initial_case = _case_binding(root, initial) if dimensions else None
    except (ValueError, KeyError) as exc:
        _json(
            output / "summary.json",
            dict(
                status="unsupported"
                if isinstance(exc, UnsupportedModel)
                else "invalid_input",
                error=str(exc),
                mode=mode,
                budget=budget.snapshot(),
            ),
        )
        raise
    identity = _source_identity(root, initial)
    strategy = resolve(initial["operator"]["run"]["split_strategy"], _context(initial))
    strategy.setdefault("ncores", load_hardware_topology(initial["hardware"]).groups)
    case_identity = stable_identity(
        dict(
            source=identity,
            parameters=initial["params"],
            available_groups=strategy["ncores"],
        )
    )
    reuse = (
        None
        if cache_dir is None
        else _reuse_module.ReuseStore(
            cache_dir,
            model_root=root,
            output=output,
            case=case_identity,
            source=identity,
            seal=write_evidence,
        )
    )
    remaining = budget.remaining if reuse is None else budget.visit_remaining
    observations, searches, preparations = [], [], []
    try:
        fixed = run_assignment_pipeline(strategy, hooks, initial["params"]).assignment
    except ValueError as exc:
        _json(
            output / "summary.json",
            dict(
                status="assignment_rejected",
                error=str(exc),
                mode=mode,
                budget=budget.snapshot(),
                source_identity=identity,
            ),
        )
        raise
    initial_evaluator = PhysicalEvaluator(
        root, initial, strategy, observations, reuse=reuse
    )
    baseline_row = None

    def evaluate_once(evaluator, assignment, label, *, final=False):
        if not final and not remaining():
            raise BudgetExhausted("候选访问额度不足或搜索软时限到达")
        result = evaluator.prepare(assignment)
        if result is None:
            return budget.call(
                label, lambda: evaluator.evaluate(assignment), final=final
            )
        if getattr(evaluator, "evidence", {}).get("cache_hit"):
            budget.record_reuse(label, evaluator.evidence["reuse"], final=final)
        return result

    stop_reason = (
        "fixed_evaluation" if mode == "evaluate" else "declared_space_exhausted"
    )
    initial_stopped = False
    try:
        baseline_result = evaluate_once(
            initial_evaluator, fixed, "fixed/start", final=mode == "evaluate"
        )
    except BudgetExhausted as exc:
        initial_stopped = True
        stop_reason = "task_budget_or_deadline"
        observations.append(
            dict(
                label="fixed/start",
                strategy=strategy,
                params=initial["params"],
                status="budget_skipped",
                reason=str(exc),
                backend_attempted=False,
            )
        )
    else:
        if baseline_result.feasible:
            baseline_row = _build_candidate(
                strategy,
                candidate_signature(strategy),
                fixed,
                None,
                baseline_result,
                hooks,
                initial["params"],
                level="exact",
            )
    geometry = iter_parameter_points(dimensions, limit=space_limit)
    evaluated_points = set()
    best = None
    if mode == "evaluate":
        capabilities = dict(status="not_requested", reason="固定评估不启动发现或搜索")
    elif initial_stopped or not remaining():
        capabilities = dict(status="not_started", reason="初始评价后预算或软时限已耗尽")
    else:
        capabilities = inspect_capabilities(root, parameters or {}, strategy)

    def search_point(point, round_index):
        nonlocal best
        point = dict(point)
        key = stable_identity(point)
        if key in evaluated_points:
            return
        evaluated_points.add(key)
        try:
            cfg = load_config(
                str(root), parameter_overrides=dict(parameters or {}, **point)
            )
        except (ValueError, KeyError, ArithmeticError) as exc:
            preparations.append(
                dict(point=point, status="parameter_rejected", error=str(exc))
            )
            return
        if _source_identity(root, cfg) != identity:
            raise ValueError("搜索期间模型／硬件／成本源发生变化，拒绝混排")
        _check_model(root, cfg)
        if stable_identity(cfg["params"]) != stable_identity(initial["params"]):
            if initial_case is None:
                preparations.append(
                    dict(
                        point=point,
                        status="case_unverified",
                        reason="缺少语义或工作量声明，无法核对不同参数点的输入",
                    )
                )
                return
            try:
                candidate_case = _case_binding(root, cfg)
            except (ValueError, KeyError, ArithmeticError) as exc:
                preparations.append(
                    dict(point=point, status="parameter_rejected", error=str(exc))
                )
                return
            if candidate_case != initial_case:
                changed = [
                    name
                    for name in initial_case
                    if candidate_case.get(name) != initial_case[name]
                ]
                preparations.append(
                    dict(
                        point=point,
                        status="case_changed",
                        changed=changed,
                        reason="候选改变已冻结的输入或语义，仅允许同 case 候选进入排序",
                    )
                )
                return
        current = resolve(cfg["operator"]["run"]["split_strategy"], _context(cfg))
        pinned = current.get("rule") == "by_field"
        exp = (
            deepcopy(experiment)
            if experiment is not None
            else dict(
                ncores=strategy["ncores"],
                strategy=dict(
                    rule="by_field"
                    if pinned
                    else ["contiguous", "balanced_greedy", "balanced_round"],
                    granularity=current.get("granularity", "unit"),
                    hit_policy=current.get("hit_policy", "all_miss"),
                ),
                search=dict(local=False if pinned else dict(max_neighbors=6)),
            )
        )
        exp.setdefault("ncores", strategy["ncores"])
        # 每个参数点都重新派生任务；保留顺序等原始约束，不沿用父点任务。
        exp["strategy"] = dict(current, **exp.get("strategy", {}))
        exp["strategy"].pop("ncores", None)
        exp.setdefault("search", {}).setdefault("budget", 12)
        accepted = []
        seeds = GridSeeder().seeds(exp, hooks)
        # 只在模型确实声明了混合分核时要求相关搜索能力。
        if experiment is None and getattr(
            hooks.spec.task_space, "hybrid_split_k", None
        ):
            from accel_model.optimize.split.space import hybrid_seeds

            seeds = [
                *hybrid_seeds(
                    hooks, cfg["params"], dict(current, ncores=exp["ncores"])
                ),
                *seeds,
            ]
        for seed in seeds:
            # field 是固定的 owner 字段，由 GridSeeder 展开的策略维之外传入。
            if seed.get("rule") == "by_field" and "field" in exp["strategy"]:
                seed["field"] = exp["strategy"]["field"]
            try:
                run_assignment_pipeline(seed, hooks, cfg["params"])
            except ValueError as exc:
                preparations.append(
                    dict(
                        point=point,
                        strategy=seed,
                        status="assignment_rejected",
                        error=str(exc),
                    )
                )
            else:
                accepted.append(seed)
        if not accepted:
            return

        class ValidSeeds:
            def seeds(self, exp, hooks):
                return iter(accepted)

        found = _budget_module.run_split_search(
            str(root),
            exp,
            cfg,
            hooks,
            cfg["params"],
            budget=budget,
            evaluator_factory=lambda s: PhysicalEvaluator(
                root,
                cfg,
                s,
                observations,
                available_groups=strategy["ncores"],
                reuse=reuse,
            ),
            label=f"round{round_index}/{key}",
            mode=mode,
            seeder=ValidSeeds(),
        )
        searches.append(
            dict(
                point=point,
                round=round_index,
                ledger=found["ledger"].records,
                coverage=found["ledger"].coverage(),
                interrupted=found["interrupted"],
                unverified_neighborhood=found["unverified_neighborhood"],
            )
        )
        rows = [r for r in found["rows"] if r["feasible"] and r.get("adoptable", True)]
        if rows:
            # 同口径合并各点框架排名；包括最重核、方差等既有并列规则。
            winner = rows[0]
            if best is None or _sort_key(winner) < _sort_key(best[0]):
                best = (winner, cfg)
        if found["interrupted"]:
            raise BudgetExhausted("保留已完成候选，停止启动后续搜索")

    feedback = _feedback(getattr(initial_evaluator, "evidence", None))
    if mode != "evaluate" and not initial_stopped:
        try:
            if not remaining():
                raise BudgetExhausted("候选访问额度不足")
            budget.begin_round("先评价固定参数域中的当前点，检查覆盖和残余拖尾")
            start = tuple((name, initial["params"][name]) for name, _ in dimensions)
            search_point(start, 1)
            if size > 1 or dimensions:
                if not remaining():
                    raise BudgetExhausted("候选访问额度不足")
                budget.begin_round("；".join(feedback))
                for point in geometry:
                    if not remaining():
                        stop_reason = "task_budget_or_deadline"
                        break
                    search_point(point, 2)
        except BudgetExhausted:
            stop_reason = "task_budget_or_deadline"
    geometry_complete = mode == "evaluate" or all(
        stable_identity(dict(p)) in evaluated_points
        for p in iter_parameter_points(dimensions, limit=space_limit)
    )
    point_stops, unchecked, unverified_neighborhoods = [], [], []
    for search in searches:
        location = dict(point=search["point"], round=search["round"])
        processed = {
            row["candidate_id"]
            for row in search["ledger"]
            if row["status"] in ("evaluated", "infeasible", "invalid_contract")
        }
        pending = {}
        for row in search["ledger"]:
            key = row["candidate_id"]
            if key not in processed and row["status"] in (
                "budget_skipped",
                "heuristic_unchecked",
                "interrupted",
            ):
                pending.setdefault(
                    key,
                    dict(
                        location,
                        candidate_id=key,
                        status=row["status"],
                        stage=row["stage"],
                    ),
                )
        unchecked.extend(pending.values())
        reason = search["coverage"]["stop_reason"]
        if reason and (pending or reason not in ("budget", "patience")):
            point_stops.append(dict(location, reason=reason))
        if search["unverified_neighborhood"]:
            unverified_neighborhoods.append(
                dict(location, reason=search["unverified_neighborhood"])
            )
    unverified_points = [
        dict(point=r["point"], reason=r["reason"])
        for r in preparations
        if r["status"] == "case_unverified"
    ]
    if stop_reason == "declared_space_exhausted" and (
        point_stops or unchecked or unverified_points
    ):
        stop_reason = "point_search_incomplete"
    search_coverage = dict(
        requested=mode != "evaluate",
        geometry_complete=geometry_complete,
        complete=mode != "evaluate"
        and geometry_complete
        and stop_reason == "declared_space_exhausted",
        point_stop_reasons=point_stops,
        unchecked_candidates=unchecked,
        unverified_neighborhoods=unverified_neighborhoods,
        unverified_points=unverified_points,
    )
    selected = None
    final_evaluator = initial_evaluator
    initial_valid = getattr(initial_evaluator, "evidence", None)
    if best is not None and (
        initial_valid is None or _sort_key(best[0]) < _sort_key(baseline_row)
    ):
        winner, cfg = best
        assignment = run_assignment_pipeline(
            winner["strategy"], hooks, cfg["params"]
        ).assignment
        final_evaluator = PhysicalEvaluator(
            root,
            cfg,
            winner["strategy"],
            observations,
            available_groups=strategy["ncores"],
            reuse=reuse,
        )
        evaluate_once(final_evaluator, assignment, "selected/final", final=True)
    if _source_identity(root, initial) != identity:
        raise ValueError("复核时模型源已变化，结果不能封存")
    if hasattr(final_evaluator, "evidence"):
        selected = final_evaluator.evidence
        _json(
            output / "plan.json",
            dict(
                document=final_evaluator.plan.document,
                signature=final_evaluator.plan.signature,
            ),
        )
        _json(output / "result.json", selected)
        _json(
            output / "trace.json",
            dict(final_evaluator.trace, plan_signature=selected["plan_signature"]),
        )
        if selected.get("cache_hit"):
            reuse.export_origin(output, final_evaluator)
    valid = [r for r in observations if r["status"] == "evaluated"]
    actual_changes = []
    if mode != "evaluate":
        actual_changes = [
            name
            for name, _ in dimensions
            if any(r["params"][name] != initial["params"][name] for r in valid)
        ]
        if any(
            stable_identity(r["assignment"])
            != stable_identity(serialize_assignment(fixed))
            for r in valid
        ):
            actual_changes.insert(0, "assignment")
    summary = dict(
        mode=mode,
        status="completed" if selected else "no_valid_result",
        selected_cycles=selected["cycles"] if selected else None,
        selected_parameters=selected["params"] if selected else None,
        selected_strategy=selected["strategy"] if selected else None,
        scope="all_physical_engines",
        qualification="conditional",
        search_executed=any(
            (r["confirmed_calls"] or 0) > 0 and r["label"].startswith("round")
            for r in budget.records
        )
        or any(r["label"].startswith("round") for r in budget.reuses),
        reuse=dict(enabled=False) if reuse is None else reuse.snapshot(),
        declared_geometry_count=size,
        parameter_names=[name for name, _ in dimensions],
        evaluated_geometry_count=len(evaluated_points),
        budget=budget.snapshot(),
        source_identity=identity,
        case_identity=case_identity,
        capabilities=capabilities,
        feedback=feedback,
        stop_reason=stop_reason,
        actual_changes=actual_changes,
        coverage_comparison=_coverage_comparison(selected, observations),
        adaptation=dict(
            case_partitioner=0,
            case_physical_mapper=0,
            case_evaluation_callback=0,
            preassigned_ownership=strategy.get("rule") == "by_field",
            scope="本入口的适配要求；已有定义是否预设 owner 仍须审查",
        ),
        geometry_complete=geometry_complete,
        search_coverage=search_coverage,
        structure_exploration_complete=False,
        limitations=[
            "VF／搬运成本未校准",
            "声明式 task_cost 为标量；不宣称多资源分配",
            "物理 lane 仅按声明映射；未声明参数的 placement 方向未搜索",
            "参数域与现有相邻核邻域内的条件优选，不证明全局最优",
        ],
        searches=searches,
        preparation_rejections=preparations,
    )
    summary["task_status"] = (
        "no_valid_result"
        if selected is None
        else "fixed_evaluated"
        if mode == "evaluate"
        else "bounded_parameter_search"
        if summary["search_executed"]
        else "search_not_started"
    )
    _json(output / "observations.json", observations)
    _json(output / "summary.json", summary)
    if selected is not None:
        write_evidence(output, selected, summary, final_evaluator.plan)
    return summary


def run_auto_partition(
    operator_dir,
    output_dir,
    *,
    mode="tune",
    parameters=None,
    experiment=None,
    budget=None,
    space_limit=4096,
    cache_dir=None,
):
    """显式 cache_dir 只复用完整评价；新输出目录不表示恢复旧搜索进度。"""
    budget = budget or SearchBudget()
    if mode == "reduction":
        from accel_model.optimize.graph.global_search.discovery_native import NativeSeed
        from accel_model.optimize.graph.global_search.pipeline_search import (
            search_native_reductions,
        )

        if cache_dir is not None:
            raise ValueError("归约结构搜索使用独立物化和回放，不支持分核评价缓存")
        seed = NativeSeed(str(_safe_path(operator_dir)), parameters or {})
        _check_model(Path(seed.source), seed.config())
        budget.begin_round(
            "比较原方案、跨核部分状态及联合发射和缓冲，按全核完整耗时排名"
        )
        return search_native_reductions(
            seed,
            output_dir,
            budget=space_limit,
            discovery=experiment,
            backend_budget=budget,
        )
    try:
        return _run_auto_partition(
            operator_dir,
            output_dir,
            mode=mode,
            parameters=parameters,
            experiment=experiment,
            budget=budget,
            space_limit=space_limit,
            cache_dir=cache_dir,
        )
    except CacheError as error:
        output = _safe_path(output_dir)
        _json(
            output / "summary.json",
            dict(
                status="invalid_cache",
                mode=mode,
                error=str(error),
                budget=budget.snapshot(),
            ),
        )
        raise


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="声明式物理模型的自动分核接入")
    parser.add_argument("operator_dir")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--mode", choices=["evaluate", "tune", "reduction"], default="tune"
    )
    parser.add_argument(
        "--parameters", default="{}", help="本次原始输入参数的 JSON 对象"
    )
    parser.add_argument("--cache-dir", help="显式复用完整物理评价；不恢复搜索进度")
    parser.add_argument(
        "--reduction-budget", type=int, default=12, help="归约结构候选预算，含基线"
    )
    args = parser.parse_args()
    try:
        result = run_auto_partition(
            args.operator_dir,
            args.output_dir,
            mode=args.mode,
            parameters=json.loads(args.parameters),
            cache_dir=args.cache_dir,
            **(
                {"space_limit": args.reduction_budget}
                if args.mode == "reduction"
                else {}
            ),
        )
    except ImportError as exc:
        parser.error(
            f"分核所需接口无法加载，请核对当前环境并运行 check_interfaces.py: {exc}"
        )
    print(
        json.dumps(
            {k: result[k] for k in ("status", "selected_cycles", "scope")},
            ensure_ascii=False,
        )
    )
    raise SystemExit(0 if result["status"] == "completed" else 1)
