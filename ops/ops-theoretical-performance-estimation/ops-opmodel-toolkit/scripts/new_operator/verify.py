#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""检查用户算子的调度、任务覆盖与 trace，见 references/new-operator/validation.md。

声明式 workload 通过 --scenarios 提供实际输入、预期组数和每组任务数。
默认验收单组多 task 和多组场景。语义只能单组时，另传 --single-group-only
和非空的 --reason。旧布局可省略场景文件，默认使用单组 16 task 和两组各 8 task。

逐场景核对请求、任务计划、实际覆盖、指令处理及资源归还。trace 核对实际
执行区间与已声明的依赖就绪时刻。各组指令数差异作为诊断输出。
"""

import argparse
import importlib
import inspect
import json
import math
import os
import sys
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path
from uuid import uuid4

import simpy
import yaml
from accel_model.kernel.operator_layout import definition_dir, definition_path


SKILL = Path(__file__).resolve().parents[2]
TASK_COUNTS = {"num_groups", "num_tasks", "group_ntasks"}


def _validate_operator_path(operator_dir):
    """Reject operator paths that would access the forbidden /tmp tree."""
    path = Path(os.path.abspath(operator_dir))
    forbidden = Path("/tmp")
    if path == forbidden or forbidden in path.parents:
        raise ValueError("operator_dir must not be under /tmp")
    resolved = Path(os.path.realpath(path))
    if resolved == forbidden or forbidden in resolved.parents:
        raise ValueError("operator_dir must not resolve under /tmp")
    return str(path)


def _new_trace_path():
    workspace = os.environ.get("OPMODEL_WORKSPACE")
    if not workspace:
        raise ValueError("请设置 OPMODEL_WORKSPACE 指向用户工作区")
    base = Path(_validate_operator_path(workspace)).resolve()
    trace_dir = base / ("verify-" + uuid4().hex)
    if trace_dir.is_relative_to(SKILL):
        raise ValueError("请在 Skill 之外指定工作区")
    trace_dir.mkdir(parents=True)
    return str(trace_dir / "trace.json")


def _try_derive_workload(op_dir, params, cfg=None):
    """Try to import and call the operator's workload.derive() if present.

    Returns updated params dict, or original if no workload module.
    """
    op_dir = os.path.abspath(op_dir)
    op_name = os.path.basename(op_dir)
    try:
        mod = importlib.import_module(f"{op_name}.workload")
    except ModuleNotFoundError as exc:
        if exc.name in (op_name, f"{op_name}.workload"):
            return params
        raise
    if hasattr(mod, "derive"):
        signature = inspect.signature(mod.derive)
        overrides = (
            mod.derive(params, cfg=cfg)
            if "cfg" in signature.parameters
            else mod.derive(params)
        )
        if isinstance(overrides, dict):
            params.update(overrides)
    return params


def _apply_scenario_overrides(op_dir, cfg, overrides, *, counts_from_shape=False):
    """Apply a test scenario and reject workload derivation that erases it."""
    params = cfg["params"]
    inputs = {
        name: value
        for name, value in overrides.items()
        if not counts_from_shape or name not in TASK_COUNTS
    }
    params.update(deepcopy(inputs))
    _try_derive_workload(op_dir, params, cfg=cfg)
    workload_path = definition_path(op_dir, "workload.yaml")
    if workload_path.is_file():
        from accel_model.model.case import rederive_yaml_workload

        params.update(rederive_yaml_workload(op_dir, params, cfg=cfg))
    for key in ("num_groups", "num_tasks"):
        if key in overrides and params.get(key) != overrides[key]:
            raise ValueError(
                f"验收场景未生效：{key} 请求 {overrides[key]}，"
                f"workload.derive 后为 {params.get(key)}"
            )
    return params


def _scenario_expectations(params, requested):
    """显式请求独立于派生计划；未声明变长组时要求每组 num_tasks 项。"""
    groups = requested.get("num_groups", params.get("num_groups", 1))
    tasks = requested.get("num_tasks", params["num_tasks"])
    for name, value in (("num_groups", groups), ("num_tasks", tasks)):
        if type(value) is not int or value < 1:
            raise ValueError(f"验收场景 {name} 必须是正整数")
    counts = requested.get("group_ntasks")
    if counts is None:
        counts = [tasks] * groups
    elif (
        not isinstance(counts, (list, tuple))
        or len(counts) != groups
        or any(type(value) is not int or value < 0 for value in counts)
    ):
        raise ValueError(
            "验收场景 group_ntasks 必须为长度等于 num_groups 的非负整数列表"
        )
    return dict(num_groups=groups, num_tasks=tasks, group_ntasks=list(counts))


def _run_scenario(op_dir, overrides, *, counts_from_shape=False):
    """Run one simulation scenario. Returns (passed, details_dict)."""
    from accel_model.model.case import load_config
    from accel_model.kernel.pipeline.builder import PipelineBuilder

    cfg = load_config(op_dir)
    cfg["operator"]["_op_dir"] = op_dir

    # 请求快照不能被 workload 对列表等可变参数的原地修改覆盖。
    requested = deepcopy(overrides)
    params = _apply_scenario_overrides(
        op_dir, cfg, overrides, counts_from_shape=counts_from_shape
    )
    requested = _scenario_expectations(params, requested)

    env = simpy.Environment()
    builder = PipelineBuilder(env, cfg)
    sched = builder.build()
    total_cycles = sched.run()

    details = {
        "total_cycles": total_cycles,
        "num_instructions": len(sched._processes),
        "num_completed": len(sched.completed),
        "num_issue_completed": len(sched.issue_completed),
        "num_control_completed": len(sched.control_completed),
        "num_skipped": len(sched.skipped),
        "buffer_leaks": [],
        "group_completion": {},
        "effective_num_groups": params["num_groups"],
        "effective_num_tasks": params["num_tasks"],
        "requested_num_groups": requested["num_groups"],
        "requested_num_tasks": requested["num_tasks"],
        "requested_group_ntasks": requested["group_ntasks"],
        "planned_num_groups": builder.task_plan.num_groups,
        "planned_num_tasks": builder.task_plan.num_tasks,
        "planned_group_ntasks": list(builder.task_plan.group_ntasks),
    }
    details["plan_matches_request"] = (
        details["planned_num_groups"] == details["requested_num_groups"]
        and details["planned_num_tasks"] == details["requested_num_tasks"]
        and details["planned_group_ntasks"] == details["requested_group_ntasks"]
    )

    # run() 已统一断言执行、控制、合法跳过及资源归还；不另设完成口径。
    details["all_completed"] = True
    details["num_processed"] = sum(
        details[key]
        for key in (
            "num_completed",
            "num_issue_completed",
            "num_control_completed",
            "num_skipped",
        )
    )

    # Check 2: all buffer pools used==0
    for name, pool in builder.buf_mgr._pools.items():
        if pool.used != 0:
            details["buffer_leaks"].append((name, pool.used))
    details["buffers_clean"] = len(details["buffer_leaks"]) == 0

    # 覆盖域来自验收请求，不由已经裁剪过的 task_plan.work 反推。
    per_group, per_group_skipped = Counter(), Counter()
    tasks, unattributed = set(), []
    for instructions, counts in (
        (sched.completed, per_group),
        (sched.skipped, per_group_skipped),
    ):
        for instr in instructions:
            group, ptid = getattr(instr, "group", None), getattr(instr, "ptid", None)
            if type(group) is not int or type(ptid) is not int:
                unattributed.append(instr.name)
                continue
            counts[group] += 1
            tasks.add((group, ptid))
    expected_tasks = {
        (group, ptid)
        for group, count in enumerate(requested["group_ntasks"])
        for ptid in range(count)
    }
    expected_groups = set(range(requested["num_groups"]))
    actual_groups = {group for group, _ in tasks}
    processed_groups = per_group + per_group_skipped
    details["group_completion"] = dict(per_group)
    details["group_skipped"] = dict(per_group_skipped)
    missing = sorted(expected_tasks - tasks)
    unexpected = sorted(tasks - expected_tasks)
    details["missing_tasks"] = [list(task) for task in missing]
    details["unexpected_tasks"] = [list(task) for task in unexpected]
    details["unattributed_instructions"] = unattributed
    details["tasks_covered"] = tasks == expected_tasks and not unattributed
    details["missing_groups"] = sorted(expected_groups - actual_groups)
    details["unexpected_groups"] = sorted(actual_groups - expected_groups)
    details["groups_present"] = actual_groups == expected_groups
    details["actual_group_ids"] = sorted(actual_groups)
    details["actual_num_groups"] = len(actual_groups)
    details["actual_group_ntasks"] = dict.fromkeys(sorted(expected_groups), 0)
    details["actual_group_ntasks"].update(Counter(group for group, _ in tasks))
    # 保留旧均衡字段供诊断；合法条件分支和变长任务不要求组间指令数相等。
    num_phases = len(cfg["operator"]["pipeline"]["phases"])
    tolerance = 2 * (num_phases - 1)  # fill + drain
    if processed_groups:
        diff = max(processed_groups.values()) - min(processed_groups.values())
        details["groups_balanced"] = diff <= tolerance
    else:
        details["groups_balanced"] = True

    passed = (
        details["all_completed"]
        and details["buffers_clean"]
        and details["plan_matches_request"]
        and details["tasks_covered"]
        and details["groups_present"]
    )
    return passed, details


def _dependency_events(instr):
    """复用实际等待事件，保留 done、partial、read_done 和发射资格的区别。"""
    events = list(instr.deps)
    if instr.issue_ready_event is not None:
        events.append(instr.issue_ready_event)
    if instr.prev_on_pipe is not None:
        previous = instr.prev_on_pipe
        events.append(
            previous.accept_event
            if instr.execution_runtime is not None
            else previous.done_event
        )
    return tuple(dict.fromkeys(event for event in events if event is not None))


def _observe_dependency_times(sched):
    """只观察事件，不推进环境或改变依赖；用回调记录真实就绪时刻。"""
    requirements = {}
    for instr, _ in sched._processes:
        requirements[id(instr)] = _dependency_events(instr)
    ready = {}
    for event in {event for events in requirements.values() for event in events}:
        if event.processed:
            ready[event] = sched.env.now
        else:
            event.callbacks.append(
                lambda fired: ready.__setitem__(fired, fired.env.now)
            )
    return requirements, ready


_TRACE_ID_FIELDS = ("op", "stage", "tid", "group", "ptid", "dag_id", "loop_coordinates")


def _trace_key(event):
    args = event.get("args", {})
    if not isinstance(args, dict) or "op" not in args:
        return None
    return json.dumps(
        [
            event.get("cat"),
            event.get("name"),
            {key: args[key] for key in _TRACE_ID_FIELDS if key in args},
        ],
        sort_keys=True,
    )


def _valid_cycle(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def _same_cycle(left, right):
    return math.isclose(left, right, rel_tol=1e-12, abs_tol=1e-9)


def _inspect_execution_trace(trace_data, sched, pipe_order, requirements, ready):
    """核对本次真实执行与导出区间；不推断未声明的算法依赖或数值等价。"""
    from accel_model.app.report.exporter import _shape_args, _display_name
    from accel_model.kernel.core.pipeline_execution import execution_trace

    errors, spans, execution = [], [], []
    auxiliary = {"issue_gate", "issue_backpressure", "control_state", "slot"}
    auxiliary.update(
        e["cat"] for e in execution_trace(sched.completed) if e.get("ph") == "X"
    )
    for event in trace_data.get("traceEvents", []):
        if event.get("ph") != "X":
            continue
        if not _valid_cycle(event.get("ts")) or not _valid_cycle(event.get("dur")):
            errors.append(f"invalid interval time: {event.get('name')}")
            continue
        spans.append(event)
        if event.get("cat") in pipe_order:
            execution.append(event)
        elif event.get("cat") not in auxiliary:
            errors.append(f"unrecognized interval category: {event.get('cat')}")

    def order(event):
        return event["ts"], str(event.get("cat")), str(event.get("name"))

    raw_first = min(spans, key=lambda event: event["ts"]) if spans else None
    first_cycle = min((e["ts"] for e in execution), default=None)
    first = [e for e in execution if e["ts"] == first_cycle]
    first.sort(key=order)
    expected = defaultdict(list)
    for instr in sched.completed:
        args = _shape_args(instr)
        key = _trace_key(
            dict(cat=instr.pipe, name=_display_name(instr.name, args), args=args)
        )
        expected[key].append(instr)
    for event in sorted(execution, key=order):
        candidates = expected.get(_trace_key(event), [])
        if not candidates:
            errors.append(
                f"execution event cannot map to an instruction: {event.get('name')}"
            )
            continue
        position = next(
            (
                index
                for index, item in enumerate(candidates)
                if _same_cycle(item.start, event["ts"])
                and _same_cycle(item.end, event["ts"] + event["dur"])
            ),
            0,
        )
        instr = candidates.pop(position)
        for dependency in requirements[id(instr)]:
            cycle = ready.get(dependency)
            if cycle is None or (
                event["ts"] < cycle and not _same_cycle(event["ts"], cycle)
            ):
                errors.append(
                    f"dependency not ready: {instr.name}, start={event['ts']}, ready={cycle}"
                )
        if not (
            _same_cycle(instr.start, event["ts"])
            and _same_cycle(instr.end, event["ts"] + event["dur"])
        ):
            errors.append(f"execution interval differs from scheduler: {instr.name}")
    missing = sum(len(items) for items in expected.values())
    if missing:
        errors.append(f"missing execution events: {missing}")
    if not execution:
        errors.append(
            "no execution events in trace; auxiliary intervals cannot prove execution"
        )

    def summary(event):
        return {key: event.get(key) for key in ("name", "cat", "ts", "dur")}

    raw_detail = repr(summary(raw_first)) if raw_first else "(none)"
    first_names = ", ".join(str(e.get("name")) for e in first) or "(none)"
    detail = f"first raw interval={raw_detail}; first execution events=[{first_names}]"
    if errors:
        detail += "; " + "; ".join(errors[:10])
    return not errors, dict(
        first_event=first_names,
        detail=detail,
        first_raw_event=summary(raw_first) if raw_first else None,
        first_execution_events=[summary(e) for e in first],
        errors=errors,
    )


def _check_trace_first_event(op_dir, overrides, *, counts_from_shape=False):
    """运行、保留 trace 并检查真实执行身份与依赖；返回通过状态和诊断。"""
    from accel_model.model.case import load_config
    from accel_model.kernel.pipeline.builder import PipelineBuilder
    from accel_model.kernel.resources.pipeline import build_pipe_order
    from accel_model.app.report.exporter import export

    cfg = load_config(op_dir)
    cfg["operator"]["_op_dir"] = op_dir
    _apply_scenario_overrides(
        op_dir, cfg, overrides, counts_from_shape=counts_from_shape
    )

    env = simpy.Environment()
    builder = PipelineBuilder(env, cfg)
    sched = builder.build()
    requirements, ready = _observe_dependency_times(sched)
    total_cycles = sched.run()

    # Retain each run's evidence, including failed first-event checks.
    trace_path = _new_trace_path()
    print(f"  trace: {trace_path}")
    hw = cfg["hardware"]
    pipe_order = build_pipe_order(hw)
    export(sched, trace_path, total_cycles, pipe_order)

    with open(trace_path) as f:
        trace_data = json.load(f)

    passed, details = _inspect_execution_trace(
        trace_data, sched, pipe_order, requirements, ready
    )
    details["trace_path"] = trace_path
    return passed, details


def _exception_details(exc):
    details = dict(exception=str(exc), exception_type=type(exc).__name__)
    if getattr(exc, "diagnostics", None) is not None:
        details["diagnostics"] = exc.diagnostics
    return details


def _single_group_trace_scenario(op_dir, workload_path, scenarios):
    """核对声明式单组例外，返回一个实际请求多个 task 的 trace 场景。"""
    from accel_model.model.case import load_config
    from accel_model.model.graph.schema.workload import load_workload

    if load_config(op_dir)["params"].get("num_groups", 1) != 1:
        raise ValueError("--single-group-only 仅适用于默认 num_groups=1 的算子")
    parameters = load_workload(workload_path)["parameters"]
    inputs = (set(parameters["required"]) | set(parameters["defaults"])) - TASK_COUNTS
    trace_scenario = None
    for name, overrides in scenarios:
        if overrides.get("num_groups") != 1 or "num_tasks" not in overrides:
            raise ValueError(f"{name}: 单组例外须显式给出 num_groups=1 和 num_tasks")
        if inputs and not inputs.intersection(overrides):
            raise ValueError(f"{name}: 请提供声明式 workload 的实际输入参数")
        counts = _scenario_expectations(overrides, overrides)["group_ntasks"]
        if counts[0] > 1 and trace_scenario is None:
            trace_scenario = overrides
    if trace_scenario is None:
        raise ValueError("单组例外至少需要一个单组多 task 场景")
    return trace_scenario


def verify_operator(
    operator_dir, scenarios=None, *, single_group_only=False, reason=None
):
    """Run acceptance verification on an operator.

    Args:
        operator_dir: path to the user model
        scenarios: list of (name, override dict) pairs. Declarative workloads
                   require real input parameters and expected task counts.
                   Legacy layouts may omit the list to use the synthetic cases.
        single_group_only: skip the multi-group case for an operator that cannot
                           represent more than one group by source/model semantics
        reason: required source/model evidence for single_group_only

    Returns:
        list of (scenario_name, passed, details) tuples
    """
    op_dir = _validate_operator_path(operator_dir)
    # 可选的用户 workload 模块按模型包名导入，已安装的框架优先。
    if os.path.dirname(op_dir) not in sys.path:
        sys.path.append(os.path.dirname(op_dir))

    if single_group_only:
        if not reason or not reason.strip():
            raise ValueError("--single-group-only 需要非空 --reason")
    elif reason is not None:
        raise ValueError("--reason 只能与 --single-group-only 一起使用")

    workload_path = definition_path(op_dir, "workload.yaml")
    declarative = definition_dir(op_dir) != Path(op_dir) and workload_path.is_file()
    if scenarios is not None:
        if not scenarios:
            raise ValueError("显式 scenarios 不能为空")
        if single_group_only:
            if not declarative:
                raise ValueError(
                    "旧布局的显式 scenarios 与 --single-group-only 不能同时使用"
                )
            trace_overrides = _single_group_trace_scenario(
                op_dir, workload_path, scenarios
            )
        else:
            trace_overrides = next(
                (
                    overrides
                    for _, overrides in scenarios
                    if overrides.get("num_groups", 0) >= 2
                ),
                None,
            )
            if trace_overrides is None:
                raise ValueError(
                    "显式 scenarios 必须包含 num_groups>=2 的多 group 验收场景"
                )
    else:
        if declarative:
            raise ValueError(
                "声明式 workload 的 group/task 由 shape 派生；"
                "请用 --scenarios 提供含 shape 与预期数量的场景"
            )
        # Read base params to get shape for workload derivation
        op_yaml_path = definition_path(op_dir, "operator.yaml")
        with open(op_yaml_path) as f:
            op_cfg = yaml.safe_load(f)
        base_params = op_cfg.get("params", {})
        if single_group_only and base_params.get("num_groups") != 1:
            raise ValueError("--single-group-only 仅适用于默认 num_groups=1 的算子")
        shape_keys = {
            k: v
            for k, v in base_params.items()
            if k in ("B", "S", "H", "D", "M", "N", "dSize")
        }

        # Always test single-group with high task count
        scenarios = [
            ("single_group_16tasks", {"num_groups": 1, "num_tasks": 16, **shape_keys}),
        ]

        if not single_group_only:
            scenarios.append(
                (
                    "multi_group_2x8tasks",
                    {"num_groups": 2, "num_tasks": 8, **shape_keys},
                )
            )
        trace_overrides = scenarios[-1][1]

    if single_group_only:
        print(f"  [exception] multi-group test skipped: {reason.strip()}")

    counts_from_shape = declarative and single_group_only
    results = []
    for name, overrides in scenarios:
        print(f"\n=== Scenario: {name} ===")
        print(f"  overrides: {overrides}")
        try:
            passed, details = _run_scenario(
                op_dir, overrides, counts_from_shape=counts_from_shape
            )
            results.append((name, passed, details))

            print(
                f"  all_completed:   {details['all_completed']}  "
                f"processed={details['num_processed']}/{details['num_instructions']}"
            )
            print(f"  execution_completed: {details['num_completed']}")
            print(f"  issue_completed: {details['num_issue_completed']}")
            print(f"  control_completed: {details['num_control_completed']}")
            print(
                f"  skipped: {details['num_skipped']}  processed: {details['num_processed']}"
            )
            print(
                f"  buffers_clean:   {details['buffers_clean']}  "
                f"leaks={details['buffer_leaks']}"
            )
            print(
                f"  groups_balanced: {details['groups_balanced']} (diagnostic only)  "
                f"per_group={details['group_completion']}"
            )
            print(
                f"  groups_present:  {details['groups_present']}  "
                f"missing={details['missing_groups']} unexpected={details['unexpected_groups']}"
            )
            print(
                f"  tasks_covered:   {details['tasks_covered']}  "
                f"missing={details['missing_tasks']} unexpected={details['unexpected_tasks']} "
                f"unattributed={details['unattributed_instructions']}"
            )
            print(
                f"  effective_shape: groups={details['effective_num_groups']} "
                f"tasks={details['effective_num_tasks']}"
            )
            print(
                f"  requested_shape: groups={details['requested_num_groups']} "
                f"tasks={details['requested_num_tasks']}"
            )
            print(
                f"  planned_shape:   groups={details['planned_num_groups']} "
                f"tasks={details['planned_num_tasks']} matches_request={details['plan_matches_request']}"
            )
            print(
                f"  actual_groups:   {details['actual_group_ids']} count={details['actual_num_groups']}"
            )
            print(
                f"  group_task_counts: requested={details['requested_group_ntasks']} "
                f"planned={details['planned_group_ntasks']} actual={details['actual_group_ntasks']}"
            )
            print(f"  total_cycles:    {details['total_cycles']}")

            if not passed:
                if details["buffer_leaks"]:
                    print(
                        "  ** buffer leak — check acquire/release pairing "
                        "(pitfalls A.4)"
                    )
                if not details["plan_matches_request"]:
                    print("  ** task plan differs from requested acceptance scenario")
                if not details["groups_present"]:
                    print(
                        "  ** expected group IDs are missing from completed instructions"
                    )
        except Exception as e:
            print(f"  EXCEPTION: {e}")
            results.append((name, False, _exception_details(e)))

    # 使用多组场景，或单组例外中实际请求多个 task 的场景。
    print("\n=== Trace first-event check ===")
    try:
        trace_passed, details = _check_trace_first_event(
            op_dir, trace_overrides, counts_from_shape=counts_from_shape
        )
        print(f"  {details['detail']}")
        if not trace_passed:
            print("  ** execution trace check failed; inspect retained evidence")
        results.append(("trace_first_event", trace_passed, details))
    except Exception as e:
        print(f"  EXCEPTION: {e}")
        results.append(("trace_first_event", False, _exception_details(e)))

    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operator_dir")
    parser.add_argument(
        "--single-group-only",
        action="store_true",
        help="显式声明算子语义不支持多 group",
    )
    parser.add_argument("--reason", help="单 group 例外的源码或模型语义依据")
    parser.add_argument("--scenarios", help="YAML 场景列表，每项含 name 和 overrides")
    args = parser.parse_args()

    try:
        operator_dir = _validate_operator_path(args.operator_dir)
        if not os.path.isdir(operator_dir):
            parser.error(f"{operator_dir} is not a directory")
        scenarios = None
        if args.scenarios:
            path = Path(_validate_operator_path(args.scenarios))
            raw = yaml.safe_load(path.read_text())
            if not isinstance(raw, list) or not all(
                isinstance(item, dict)
                and set(item) == {"name", "overrides"}
                and isinstance(item["name"], str)
                and item["name"]
                and isinstance(item["overrides"], dict)
                for item in raw
            ):
                raise ValueError("--scenarios 需要 [{name, overrides}, ...]")
            scenarios = [(item["name"], item["overrides"]) for item in raw]
        results = verify_operator(
            operator_dir,
            scenarios=scenarios,
            single_group_only=args.single_group_only,
            reason=args.reason,
        )
    except ValueError as exc:
        parser.error(str(exc))

    print(f"\n{'=' * 50}")
    all_passed = all(p for _, p, _ in results)
    for name, passed, _ in results:
        status = "PASS" if passed else "FAIL"
        print(f"  {status}: {name}")

    sys.exit(0 if all_passed else 1)


if __name__ == "__main__":
    main()
