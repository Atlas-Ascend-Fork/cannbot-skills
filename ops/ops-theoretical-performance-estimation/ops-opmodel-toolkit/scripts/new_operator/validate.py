#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""算子 DAG 与 YAML 的 D2 结构校验。

运行 python validate.py <operator_dir>，核对信号、handoff、pool、分配、
控制声明、阶段、参数及搬运路由。validate_operator() 返回定位到检查项的
错误列表，空列表表示通过。数值与调度验收由各自的入口执行。
"""

import argparse
import os
import re
import yaml
from accel_model.kernel.config_core import hardware_yaml_path, validate_operator_config
from accel_model.kernel.operator_layout import definition_path


class ValidationError(Exception):
    """Single validation failure with location context."""


def _load_yaml(path):
    with open(path) as f:
        return yaml.safe_load(f)


def _walk_dag_nodes(nodes):
    """Yield each node in the DAG tree."""
    for node in nodes:
        yield node
        for key in ("loop", "if"):
            if key in node:
                inner = node[key]
                if isinstance(inner, dict):
                    for sub in ("body", "then"):
                        if sub in inner and isinstance(inner[sub], list):
                            yield from _walk_dag_nodes(inner[sub])


def _loop_local_backpressure_pools(body):
    """Pools produced (``pool``) and consumed (``use_pools``) in one loop.

    A single-slot loop pool is safe in this pattern because the next acquire
    waits until every declared consumer of the current iteration completes.
    """
    safe = set()
    for node in body:
        if "loop" not in node or not isinstance(node["loop"], dict):
            continue
        loop_body = node["loop"].get("body", [])
        acquired, consumed = set(), set()
        for sub in _walk_dag_nodes(loop_body):
            for leaf_key in ("move", "mmad", "vec"):
                leaf = sub.get(leaf_key)
                if isinstance(leaf, dict):
                    if leaf.get("pool"):
                        acquired.add(leaf["pool"])
                    for ref in leaf.get("use_pools", []):
                        consumed.add(ref.get("pool") if isinstance(ref, dict) else ref)
        safe |= acquired & consumed
        safe |= _loop_local_backpressure_pools(loop_body)
    return safe


def _find_loops(nodes, parent_loops=None):
    """Return list of (loop_dim, has_pool) for each loop node.

    has_pool = True if any instruction inside the loop body uses a pool.
    """
    parent_loops = parent_loops or []
    results = []
    for node in nodes:
        if "loop" in node:
            loop_cfg = node["loop"]
            dim = loop_cfg.get("dim", "?")
            body = loop_cfg.get("body", [])
            has_pool = _body_uses_pool(body)
            results.append((dim, has_pool))
            # recurse into nested loops
            results.extend(_find_loops(body, parent_loops + [dim]))
    return results


def _body_uses_pool(nodes):
    """Check if any leaf node in the subtree uses ``pool`` or ``use_pools``."""
    for node in _walk_dag_nodes(nodes):
        for leaf_key in ("move", "mmad", "vec"):
            if leaf_key in node:
                leaf = node[leaf_key]
                if isinstance(leaf, dict):
                    if "pool" in leaf or "use_pools" in leaf:
                        return True
    return False


def _collect_move_mem_pairs(dag_cfg):
    """Extract all (src_mem, dst_mem) pairs from move nodes in all stages."""
    pairs = set()
    for sname, scfg in dag_cfg.items():
        if sname == "dtypes":
            continue
        if not isinstance(scfg, dict):
            continue
        body = scfg.get("body", [])
        for node in _walk_dag_nodes(body):
            if "move" in node:
                move = node["move"]
                if isinstance(move, dict):
                    src = move.get("src", {})
                    dst = move.get("dst", {})
                    if isinstance(src, dict) and isinstance(dst, dict):
                        pairs.add((src.get("mem"), dst.get("mem")))
    return pairs


def _collect_param_refs(dag_cfg):
    """Collect all variable names referenced in {expr: ...} across all stages."""
    refs = set()
    # 函数白名单与 dag.expr._FUNCTIONS 保持同步（动态读取，防 drift；
    # 读不到时回退硬编码集合）
    try:
        from accel_model.kernel.dag.expr import _FUNCTIONS

        _func_names = set(_FUNCTIONS)
    except Exception:
        _func_names = {"ceil", "floor", "abs", "max", "min", "select", "bit"}
    _keywords = {"and", "or", "not", "True", "False"}
    var_re = re.compile(r"\b([a-zA-Z_]\w*)\b")

    for sname, scfg in dag_cfg.items():
        if sname == "dtypes":
            continue
        if not isinstance(scfg, dict):
            continue
        body = scfg.get("body", [])

        def _extract(node):
            for key, val in node.items() if isinstance(node, dict) else []:
                if key in ("move", "mmad", "vec") and isinstance(val, dict):
                    for field in ("size", "shape", "cycles", "tag", "accumulate"):
                        items = val.get(field, [])
                        if not isinstance(items, list):
                            items = [items]
                        for item in items:
                            if isinstance(item, dict) and "expr" in item:
                                refs.update(
                                    t
                                    for t in var_re.findall(str(item["expr"]))
                                    if t not in _func_names
                                    and t not in _keywords
                                    and not t.isdigit()
                                )

                    def _new_refs(obj):
                        if isinstance(obj, list):
                            for child in obj:
                                _new_refs(child)
                        elif isinstance(obj, dict):
                            if "expr" in obj:
                                expr = re.sub(
                                    r"'[^']*'|\"[^\"]*\"", "", str(obj["expr"])
                                )
                                refs.update(
                                    t
                                    for t in var_re.findall(expr)
                                    if t not in _func_names
                                    and t not in _keywords
                                    and not t.isdigit()
                                )
                            else:
                                for child in obj.values():
                                    _new_refs(child)

                    for field in ("part", "region", "use_pools"):
                        _new_refs(val.get(field))
                elif key in ("loop", "if") and isinstance(val, dict):
                    if "expr" in val:
                        expr_val = val["expr"]
                        if isinstance(expr_val, dict) and "expr" in expr_val:
                            refs.update(
                                t
                                for t in var_re.findall(str(expr_val["expr"]))
                                if t not in _func_names
                                and t not in _keywords
                                and not t.isdigit()
                            )
                    if "range" in val:
                        range_val = val["range"]
                        if isinstance(range_val, dict) and "expr" in range_val:
                            refs.update(
                                t
                                for t in var_re.findall(str(range_val["expr"]))
                                if t not in _func_names
                                and t not in _keywords
                                and not t.isdigit()
                            )
                        elif isinstance(range_val, str):
                            refs.add(range_val)
                    for sub in ("body", "then"):
                        if sub in val and isinstance(val[sub], list):
                            for child in val[sub]:
                                _extract(child)
                elif key == "skip_if" and isinstance(val, dict):
                    if "expr" in val and isinstance(val["expr"], dict):
                        refs.update(
                            t
                            for t in var_re.findall(str(val["expr"]["expr"]))
                            if t not in _func_names
                            and t not in _keywords
                            and not t.isdigit()
                        )

        for node in body:
            _extract(node)
    return refs


def _get_dag_stages(dag_cfg):
    """Return {stage_name: stage_config} excluding 'dtypes'."""
    if set(dag_cfg) != {"task_graph", "kernels"}:
        raise ValueError("dag.yaml requires exactly task_graph and kernels")
    return dag_cfg["kernels"]


def validate_operator(operator_dir, hardware_dir=None):
    """Run all 8 validation checks on an operator directory.

    Returns list of ValidationError. Empty list = pass.
    Does not raise; caller decides how to handle.
    """
    errors = []

    op_yaml_path = definition_path(operator_dir, "operator.yaml")
    dag_yaml_path = definition_path(operator_dir, "dag.yaml")

    if not os.path.exists(op_yaml_path):
        errors.append(ValidationError(f"operator.yaml not found: {op_yaml_path}"))
        return errors

    op_cfg = _load_yaml(op_yaml_path)
    try:
        validate_operator_config(op_cfg)
    except ValueError as exc:
        return [ValidationError(str(exc))]
    if not os.path.isfile(dag_yaml_path):
        return [ValidationError(f"缺少固定定义 {dag_yaml_path}，本工具只检查 DAG YAML")]
    dag_cfg = _load_yaml(dag_yaml_path)
    if not isinstance(dag_cfg, dict) or not dag_cfg.get("kernels"):
        return [ValidationError("dag.yaml 缺少有效 kernels")]

    # Load hardware YAML
    hw_name = op_cfg.get("hardware", "")
    if hardware_dir:
        hw_path = os.path.join(hardware_dir, f"{hw_name}.yaml")
    else:
        try:
            hw_path = hardware_yaml_path(hw_name)
        except (OSError, TypeError) as exc:
            return [ValidationError(f"硬件配置不可用: {exc}")]

    hw_cfg = _load_yaml(hw_path)

    op_pipeline = op_cfg.get("pipeline", {})
    phases = op_pipeline.get("phases", [])
    dataflow = op_pipeline.get("dataflow", [])
    buffers = op_cfg.get("buffers", [])
    params = op_cfg.get("params", {})
    if op_cfg.get("init"):
        errors.append(
            ValidationError("顶层 init 已停用；请把组首操作放入首个 task 的 stage")
        )
    try:
        from accel_model.model.case import load_config

        params = load_config(operator_dir, hardware_path=hw_path)["params"]
        dag_stages = _get_dag_stages(dag_cfg)
    except (OSError, ValueError, KeyError) as exc:
        errors.append(ValidationError(f"固定定义加载失败: {exc}"))
        return errors

    from accel_model.kernel.dag.control_flow import validate_control_body

    for stage, declaration in dag_stages.items():
        if stage != "dtypes" and isinstance(declaration, dict):
            try:
                validate_control_body(
                    declaration.get("body", ()),
                    location=f"{dag_yaml_path}:{stage}.body",
                )
            except ValueError as exc:
                errors.append(ValidationError(f"[Check 10] {exc}"))
    dag_cfg = dag_stages

    # Flatten all stage names from phases
    all_stage_names = set()
    for phase in phases:
        for sname in phase:
            all_stage_names.add(sname)

    # ── Check 1: dag signals names ⊆ dataflow output names ──
    dataflow_outputs = set()
    dataflow_inputs = set()
    for edge in dataflow:
        if type(edge.get("handoff", True)) is not bool:
            errors.append(ValidationError("dataflow.handoff must be a boolean"))
        dataflow_outputs.add(edge["output"])
        dataflow_inputs.add(edge["input"])

    for sname, scfg in dag_stages.items():
        if not isinstance(scfg, dict):
            continue
        signals = scfg.get("signals", {})
        for sig_name, ref in signals.items():
            if sig_name not in dataflow_outputs:
                errors.append(
                    ValidationError(
                        f"[Check 1] Stage '{sname}' signals: '{sig_name}' "
                        f"not found in any dataflow edge's 'output' field. "
                        f"Known outputs: {sorted(dataflow_outputs)}"
                    )
                )

    # ── Check 2: dag inputs names ⊆ dataflow input names ──
    for sname, scfg in dag_stages.items():
        if not isinstance(scfg, dict):
            continue
        inputs_decl = scfg.get("inputs", [])
        if isinstance(inputs_decl, str):
            inputs_decl = [inputs_decl]
        for inp_name in inputs_decl:
            if inp_name not in dataflow_inputs:
                errors.append(
                    ValidationError(
                        f"[Check 2] Stage '{sname}' inputs: '{inp_name}' "
                        f"not found in any dataflow edge's 'input' field. "
                        f"Known inputs: {sorted(dataflow_inputs)}"
                    )
                )

        # Check 2b: `after` gate signals on leaf nodes must also be declared inputs
        body = scfg.get("body", [])
        for node in _walk_dag_nodes(body):
            for leaf_key in ("move", "mmad", "vec"):
                leaf = node.get(leaf_key)
                if isinstance(leaf, dict):
                    for sig in leaf.get("after", []):
                        if sig not in dataflow_inputs:
                            errors.append(
                                ValidationError(
                                    f"[Check 2] Stage '{sname}' node `after: [{sig}]` "
                                    f"references a signal not in any dataflow edge's "
                                    f"'input' field. Known inputs: {sorted(dataflow_inputs)}"
                                )
                            )

    # ── Check 2c: 每次 handoff 生产都必须有可注册的输出锚点 ──
    # 可选标签并不必然缺席：若生产者在某分支中运行，同分支标签也必然出现。
    # 使用词法分支/循环路径做保守蕴含检查，不求解条件表达式。循环可能零次，
    # 不能把任意循环中的标签视作恒在。此检查只证明交接登记，不证明数据覆盖。
    connected = {
        (edge.get("from"), edge.get("output"))
        for edge in op_cfg.get("pipeline", {}).get("dataflow", [])
        if edge.get("handoff", True) is not False
    }
    for sname, scfg in dag_stages.items():
        if not isinstance(scfg, dict):
            continue
        occurrences = []

        def collect(nodes, guards=frozenset()):
            for node in nodes:
                if not isinstance(node, dict):
                    continue
                if isinstance(node.get("if"), dict):
                    collect(node["if"].get("then", []), guards | {("if", id(node))})
                elif isinstance(node.get("loop"), dict):
                    collect(node["loop"].get("body", []), guards | {("loop", id(node))})
                else:
                    for kind in ("move", "mmad", "vec"):
                        leaf = node.get(kind)
                        if isinstance(leaf, dict):
                            occurrences.append((leaf, guards))

        collect(scfg.get("body", []))
        anchors, optional_pools = {}, set()
        for name, ref in scfg.get("signals", {}).items():
            if (
                (sname, name) not in connected
                or not isinstance(ref, str)
                or not ref.startswith("$")
            ):
                continue
            label = ref[1:-1] if ref.endswith("?") else ref[1:]
            matches = [
                (leaf, guards)
                for leaf, guards in occurrences
                if leaf.get("id") == label
            ]
            pools = {leaf.get("pool") for leaf, _ in matches}
            for pool in pools - {None}:
                if ref.endswith("?"):
                    optional_pools.add(pool)
                # 同名标签可能被无 pool 或其他 pool 的节点覆盖，不能拿它证明归还。
                if pools == {pool}:
                    anchors.setdefault(pool, []).extend(guards for _, guards in matches)
        for pool in optional_pools:
            writers = [
                (leaf, guards)
                for leaf, guards in occurrences
                if leaf.get("pool") == pool
            ]
            uncovered = [
                leaf.get("id", "<unnamed>")
                for leaf, guards in writers
                if not any(path <= guards for path in anchors.get(pool, []))
            ]
            if uncovered:
                errors.append(
                    ValidationError(
                        f"[Check 2c] Stage '{sname}': handoff pool '{pool}' 的生产路径"
                        f"无法保证注册匹配的交接信号，可能池泄漏；未覆盖生产者 {uncovered}。"
                        "请在生产者所在分支提供对应 pool 的信号锚点。"
                    )
                )

    # ── Check 3 (removed 2026-07): "stage with loop + in token chain → must have
    # self-loop". Per-pipe strict in-order (scheduler step 1b: prev done_event
    # before buffer acquire) makes cross-task pool-slot acquire order strictly
    # program-order, so self-loop edges are no longer mandatory (pitfalls A.1
    # DAG section; verified on quant_sparse_mla with all self-loops removed,
    # num_groups=6, identical timing). Check numbers 4-8 kept stable. ──

    # ── Check 4: every pool referenced in dag.yaml is declared in buffers ──
    declared_buffers = {b["name"] for b in buffers}
    for sname, scfg in dag_stages.items():
        if not isinstance(scfg, dict):
            continue
        body = scfg.get("body", [])
        for node in _walk_dag_nodes(body):
            for leaf_key in ("move", "mmad", "vec"):
                if leaf_key in node:
                    leaf = node[leaf_key]
                    if isinstance(leaf, dict):
                        pool = leaf.get("pool")
                        if pool and pool not in declared_buffers:
                            errors.append(
                                ValidationError(
                                    f"[Check 4] Stage '{sname}': pool '{pool}' "
                                    f"not declared in operator.yaml buffers. "
                                    f"Declared: {sorted(declared_buffers)}"
                                )
                            )
                        for rp in leaf.get("use_pools", []):
                            rp_pool = rp.get("pool") if isinstance(rp, dict) else rp
                            if (
                                not isinstance(rp_pool, str)
                                or rp_pool not in declared_buffers
                            ):
                                errors.append(
                                    ValidationError(
                                        f"[Check 4] Stage '{sname}': use_pools '{rp}' "
                                        f"not declared in operator.yaml buffers. "
                                        f"Declared: {sorted(declared_buffers)}"
                                    )
                                )

    # Also check pools config in dag stages references declared buffers
    for sname, scfg in dag_stages.items():
        if not isinstance(scfg, dict):
            continue
        pools_cfg = scfg.get("pools", {})
        for pool_name in pools_cfg:
            if pool_name not in declared_buffers:
                errors.append(
                    ValidationError(
                        f"[Check 4] Stage '{sname}' pools config: pool '{pool_name}' "
                        f"not declared in operator.yaml buffers."
                    )
                )

    # ── Check 5: pools.scope vs buffers.slots sanity ──
    # 'task' 是跨 task handoff pool 的文档标签：框架从 dataflow 自动识别 handoff pool
    # 并把其声明 scope 覆盖为 'handoff'（dag/pools.py _eff_scope），故声明值仅供人读。
    valid_scopes = {"loop", "loop_hold", "stage", "group_resident", "resident", "task"}
    for sname, scfg in dag_stages.items():
        if not isinstance(scfg, dict):
            continue
        pools_cfg = scfg.get("pools", {})
        for pool_name, pcfg in pools_cfg.items():
            scope = pcfg.get("scope", "")
            if scope not in valid_scopes:
                errors.append(
                    ValidationError(
                        f"[Check 5] Stage '{sname}' pool '{pool_name}': "
                        f"invalid scope '{scope}'. Valid: {sorted(valid_scopes)}"
                    )
                )

    buf_slots = {}
    for buf in buffers:
        try:
            value = buf.get("slots", 1)
            if (
                type(value) is int
                and value > 0
                and "slots_" + buf["name"] not in params
            ):
                buf_slots[buf["name"]] = value
            else:
                # 表达式、搜索覆盖和非法值均交由对应版本解析，不自行推断槽位。
                try:
                    from accel_model.kernel.dag.lifetime import buffer_slots
                except ImportError as exc:
                    return [
                        ValidationError(
                            f"该模型需要当前安装包缺少的 buffer_slots 接口: {exc}"
                        )
                    ]
                buf_slots[buf["name"]] = buffer_slots(buf, params)
        except (ValueError, KeyError) as exc:
            errors.append(ValidationError(f"[Check 5] {exc}"))

    for sname, scfg in dag_stages.items():
        if not isinstance(scfg, dict):
            continue
        pools_cfg = scfg.get("pools", {})
        for pool_name, pcfg in pools_cfg.items():
            scope = pcfg.get("scope", "")
            slots = buf_slots.get(pool_name, 0)
            if scope == "loop" and slots < 2:
                # 单槽 loop pool 仅当同一循环体内有生产者和全部消费者时安全；
                # 下轮 acquire 等本轮全部 use_pools 消费完成，无跨迭代依赖环。
                if pool_name not in _loop_local_backpressure_pools(
                    scfg.get("body", [])
                ):
                    errors.append(
                        ValidationError(
                            f"[Check 5] Stage '{sname}' pool '{pool_name}': "
                            f"scope='loop' expects slots>=2, got {slots}. "
                            f"Single-slot loop pool is only safe when acquired and "
                            f"released within the same loop body (backpressure)."
                        )
                    )
            if scope == "group_resident" and slots < 1:
                errors.append(
                    ValidationError(
                        f"[Check 5] Stage '{sname}' pool '{pool_name}': "
                        f"scope='group_resident' expects slots>=1, got {slots}. "
                        f"slots=1 for exclusive (serial) groups; slots>=2 for group-level pingpong."
                    )
                )

    # ── Check 6: dataflow from/to stages ∈ phases ──
    for i, edge in enumerate(dataflow):
        from_stage = edge.get("from", "")
        to_stage = edge.get("to", "")
        if from_stage not in all_stage_names:
            errors.append(
                ValidationError(
                    f"[Check 6] dataflow[{i}]: from='{from_stage}' "
                    f"not in any phase. Known stages: {sorted(all_stage_names)}"
                )
            )
        if to_stage not in all_stage_names:
            errors.append(
                ValidationError(
                    f"[Check 6] dataflow[{i}]: to='{to_stage}' "
                    f"not in any phase. Known stages: {sorted(all_stage_names)}"
                )
            )

    # ── Check 6b: aiv_share_exempt stages ∈ phases ──
    exempt = op_pipeline.get("aiv_share_exempt", []) or []
    for sname in exempt:
        if sname not in all_stage_names:
            errors.append(
                ValidationError(
                    f"[Check 6b] aiv_share_exempt: '{sname}' "
                    f"not in any phase. Known stages: {sorted(all_stage_names)}"
                )
            )

    # 物理程序只为自己执行的阶段注入参数，不应让其他阶段借用同名参数。
    programs = op_cfg.get("physical_execution", {}).get("programs", {}).values()
    builtin_ctx = {"ptid", "group", "is_last_task", "is_last_in_group"}
    for name, stage in dag_stages.items():
        if name == "dtypes" or not isinstance(stage, dict):
            continue
        bindings = [
            set(program.get("parameters", {}))
            for program in programs
            if name in program["stages"]
        ]
        local = set.intersection(*bindings) if bindings else set()
        dims = {
            node["loop"]["dim"]
            for node in _walk_dag_nodes(stage.get("body", []))
            if "loop" in node and "dim" in node["loop"]
        }
        refs = _collect_param_refs({name: stage})
        missing = refs - set(params) - builtin_ctx - dims - local
        if missing:
            errors.append(
                ValidationError(
                    f"[Check 7] {name} 引用未声明参数 {sorted(missing)}，请核对阶段绑定和模型参数"
                )
            )

    # ── Check 8: mov_routes cover all move src→dst in dag.yaml ──
    known_routes = set()
    for route in hw_cfg.get("mov_routes", []):
        known_routes.add((route["src"], route["dst"]))

    move_pairs = _collect_move_mem_pairs(dag_cfg)
    for src_mem, dst_mem in move_pairs:
        if (src_mem, dst_mem) not in known_routes:
            errors.append(
                ValidationError(
                    f"[Check 8] dag.yaml has move {src_mem}→{dst_mem} "
                    f"but no mov_route in hardware YAML. "
                    f"Known routes: {sorted(known_routes)}"
                )
            )

    try:
        from accel_model.kernel.dag.storage_binding import storage_allocations

        storage_allocations(
            dict(operator={**op_cfg, "dag": dag_cfg}, params=params, hardware=hw_cfg)
        )
    except (ValueError, TypeError, KeyError) as exc:
        errors.append(ValidationError(f"[Check 9] buffer allocation: {exc}"))

    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operator_dir", help="用户算子目录")
    parser.add_argument("hardware_dir", nargs="?", help="可选的独立硬件 YAML 目录")
    args = parser.parse_args()
    operator_dir = os.path.abspath(args.operator_dir)
    if not os.path.isdir(operator_dir):
        parser.error(f"不是算子目录: {operator_dir}")
    try:
        errors = validate_operator(operator_dir, args.hardware_dir)
    except (OSError, ValueError, TypeError, KeyError, yaml.YAMLError) as exc:
        parser.error(str(exc))
    name = os.path.basename(operator_dir)
    if not errors:
        print(f"PASS: {name} — all checks passed")
        return 0
    print(f"FAIL: {name} — {len(errors)} error(s):")
    for error in errors:
        print(f"  {error}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
