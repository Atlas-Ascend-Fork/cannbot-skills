#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""逐边时序断言 checker —— 程序化验证 dataflow 依赖在 trace 中成立（替代肉眼抽查）。

用法:
  python check_deps.py <operator_dir> [--trace <path>] [--params <path>]

  默认读 <op>/output/trace.json + <op>/output/params.json（运行时保存的
  effective params——derive 后的位图/group_ntasks，守卫求值用）。

原理（复刻框架接线规则，只读使用不修改）：
  - 每条 dataflow 边 {from, output, to, input, offset}：
    生产锚点 = dag[from].signals[output] 的 $label → trace 事件按
    (stage, group, ptid, dag_id) 精确匹配（标注由 dag/compiler.py 注入）；
    消费锚点 = dag[to] body 里 after: 显式引用该 input 的指令；无显式 after
    → 批量注入回退（该 stage 该 (g,ptid) 最早 ts 事件，近似首指令，报告标注）
  - 锚点在 if 分支里 → 用 dag.expr 按当次 params 逐 (g,ptid) 求值守卫，
    不成立则该指令不存在 → 该边该 task SKIP
  - 断言：consumer.ts ≥ producer.end；生产缺失+消费存在 → FAIL（未门控消费）
  - gap = consumer.ts − producer.end 的分布（min/p50/max）：≈0 精确咬合；
    恒 ≫0 = 从不绑定（冗余边候选，喂"注释边重跑对拍"消融实验）

出口码：0 = 全 PASS（SKIP 不算失败）；1 = 有违例。
"""

import argparse
import json
import os
import sys
from itertools import chain

import yaml

from accel_model.kernel.dag.expr import eval_expr
from accel_model.kernel.operator_layout import definition_path


# ── 静态：dag 结构解析 ──


def _find_leaves(body, guards=()):
    """递归收集叶子指令：[(node_kind, leaf_dict, 外层 if 守卫元组)]。"""
    out = []
    for node in body:
        if not isinstance(node, dict):
            continue
        if "loop" in node:
            out.extend(_find_leaves(node["loop"].get("body", []), guards))
        elif "if" in node:
            cond = node["if"].get("expr")
            out.extend(_find_leaves(node["if"].get("then", []), guards + (cond,)))
        else:
            for kind in ("move", "mmad", "vec"):
                if kind in node and isinstance(node[kind], dict):
                    out.append((kind, node[kind], guards))
    return out


def _guard_holds(guards, ctx):
    """所有外层 if 守卫在 (g,ptid) 下成立 → 该指令存在。

    守卫引用 loop 变量等不可求值时按"存在"处理（保守：照常断言）。
    """
    for g in guards:
        expr = g.get("expr") if isinstance(g, dict) else g
        try:
            if not eval_expr(expr, ctx):
                return False
        except Exception:
            pass  # 不可求值（loop dim 等）→ 保守存在
    return True


def build_edge_models(op_dir):
    """从 operator.yaml + dag.yaml 推导每条 dataflow 边的锚点模型。"""
    with open(definition_path(op_dir, "operator.yaml"), encoding="utf-8") as f:
        op_cfg = yaml.safe_load(f)
    dag_path = definition_path(op_dir, "dag.yaml")
    with open(dag_path, encoding="utf-8") as f:
        dag_cfg = yaml.safe_load(f)
    if set(dag_cfg) != {"task_graph", "kernels"}:
        raise ValueError("dag.yaml requires exactly task_graph and kernels")
    dag_stages = dag_cfg["kernels"]

    models = []
    for edge in op_cfg.get("pipeline", {}).get("dataflow", []):
        frm, out_name = edge["from"], edge["output"]
        to, in_name = edge["to"], edge["input"]
        # 生产锚点：signals $label（尾 ? = 可选信号，剥离开 label）
        label = None
        optional = False
        sig = dag_stages.get(frm, {}).get("signals", {})
        ref = sig.get(out_name)
        if isinstance(ref, str) and ref.startswith("$"):
            optional = ref.endswith("?")
            label = ref[1:-1] if optional else ref[1:]
        prod_leaves = []
        if label:
            for kind, leaf, guards in _find_leaves(dag_stages[frm].get("body", [])):
                if leaf.get("id") == label:
                    prod_leaves.append(guards)
        # 消费锚点：after 显式引用
        cons_ids = []
        cons_guards = {}
        for kind, leaf, guards in _find_leaves(dag_stages.get(to, {}).get("body", [])):
            if in_name in (leaf.get("after") or []):
                cid = leaf.get("id")
                cons_ids.append(cid)
                cons_guards.setdefault(cid, []).append(guards)
        models.append(
            {
                "edge": edge,
                "prod_stage": frm,
                "prod_label": label,
                "prod_optional": optional,
                "prod_guards": prod_leaves,
                "cons_stage": to,
                "cons_ids": cons_ids,
                "cons_guards": cons_guards,
                # 无显式 after → 框架批量注入首指令（近似：该 stage 最早 ts 事件）
                "cons_batch_fallback": not cons_ids,
            }
        )
    return models


# ── 动态：trace 事件索引与断言 ──


def load_events(trace_path):
    with open(trace_path, encoding="utf-8") as f:
        doc = json.load(f)
    evs = [e for e in doc["traceEvents"] if e.get("ph") == "X"]
    if not evs:
        raise ValueError("trace 无实际指令区间")
    if not any("ptid" in e.get("args", {}) for e in evs):
        raise SystemExit(
            "trace 无归因字段（args.group/ptid/dag_id）——请用含标注层的"
            "同一模型和 case 重新导出带归因的 trace"
        )
    idx = {}
    for e in evs:
        a = e.get("args", {})
        key = (a.get("stage"), a.get("group"), a.get("ptid"))
        if key[0] is None or key[1] is None or key[2] is None:
            continue
        idx.setdefault(key, []).append(e)
    if not idx:
        raise ValueError("trace 缺少阶段、组或任务信息")
    return idx


def _resolve_src(edge, g, t, group_ntasks):
    """builder._gather 同规则：offset 回退 + cross_group 组边界续边。"""
    offset = edge.get("offset", 0)
    src_g, src_t = g, t - offset
    if src_t < 0:
        if edge.get("cross_group") and g > 0:
            src_g = g - 1
            src_t += group_ntasks[src_g]
        else:
            return None
    if src_g >= len(group_ntasks) or not (0 <= src_t < group_ntasks[src_g]):
        return None
    return src_g, src_t


def check(op_dir, trace_path, params_path):
    with open(params_path, encoding="utf-8") as f:
        params = json.load(f)
    params = (
        params.get("critical_core_params") or params.get("effective_params") or params
    )
    num_groups = int(params["num_groups"])
    group_ntasks = params.get("group_ntasks") or [int(params["num_tasks"])] * num_groups
    total_tasks = sum(group_ntasks)

    models = build_edge_models(op_dir)
    idx = load_events(trace_path)

    all_ok = True
    verified = holds = 0
    print(f"{'edge':<34}{'PASS':>7}{'SKIP':>6}{'FAIL':>6}  gap cyc (min/p50/max)")
    for m in models:
        edge = m["edge"]
        name = f"{m['prod_stage']}.{edge['output']}→{m['cons_stage']}.{edge['input']}"
        n_pass = n_skip = 0
        violations = []
        gaps = []
        for g in range(num_groups):
            for t in range(group_ntasks[g]):
                src = _resolve_src(edge, g, t, group_ntasks)
                if src is None:
                    continue
                src_g, src_t = src
                base_ctx = dict(params)
                is_last_task = (
                    g == num_groups - 1
                    and t == group_ntasks[g] - 1
                    and sum(group_ntasks[:g]) + t == total_tasks - 1
                )
                pctx = {
                    **base_ctx,
                    "ptid": src_t,
                    "group": src_g,
                    "is_last_in_group": src_t == group_ntasks[src_g] - 1,
                    "is_last_task": False,
                }
                cctx = {
                    **base_ctx,
                    "ptid": t,
                    "group": g,
                    "is_last_in_group": t == group_ntasks[g] - 1,
                    "is_last_task": is_last_task,
                }
                prod_exists = any(_guard_holds(gs, pctx) for gs in m["prod_guards"])
                if m["cons_batch_fallback"]:
                    cons_exists = True  # 批量注入恒有锚点（首指令）
                else:
                    cons_exists = any(
                        any(_guard_holds(gs, cctx) for gs in m["cons_guards"][cid])
                        for cid in m["cons_ids"]
                    )
                if not cons_exists:
                    n_skip += 1  # 消费分支不存在（如 ori task 的 kv_gm）
                    continue
                if not prod_exists:
                    if m.get("prod_optional"):
                        n_skip += 1  # 可选信号（$label?）缺席=阶段不发生
                        continue
                    violations.append(
                        (g, t, "生产锚点不存在（未门控消费！）", None, None)
                    )
                    continue
                prod_evs = [
                    e
                    for e in idx.get((m["prod_stage"], src_g, src_t), [])
                    if e.get("args", {}).get("dag_id") == m["prod_label"]
                ]
                if not prod_evs:
                    violations.append((g, t, "trace 中找不到生产锚点事件", None, None))
                    continue
                prod_end = max(e["ts"] + e["dur"] for e in prod_evs)
                cons_all = idx.get((m["cons_stage"], g, t), [])
                if m["cons_batch_fallback"]:
                    cons_evs = cons_all  # 近似：最早 ts = 首指令
                else:
                    cons_evs = [
                        e
                        for e in cons_all
                        if e.get("args", {}).get("dag_id") in set(m["cons_ids"])
                    ]
                if not cons_evs:
                    violations.append((g, t, "trace 中找不到消费锚点事件", None, None))
                    continue
                cons_ts = min(e["ts"] for e in cons_evs)
                gap = cons_ts - prod_end
                gaps.append(gap)
                if cons_ts < prod_end:
                    violations.append((g, t, "消费早于生产完成", prod_end, cons_ts))
                else:
                    n_pass += 1
        verified += n_pass
        gaps.sort()
        gap_s = f"{gaps[0]}/{gaps[len(gaps) // 2]}/{gaps[-1]}" if gaps else "-"
        status = "FAIL" if violations else ""
        if violations:
            all_ok = False
        print(
            f"{name:<34}{n_pass:>7}{n_skip:>6}{len(violations):>6}  {gap_s}  {status}"
        )
        for g, t, msg, prod_end, cons_ts in violations[:5]:
            detail = (
                f"producer_end={prod_end} consumer_ts={cons_ts}"
                if prod_end is not None
                else msg
            )
            print(f"    ✗ g{g}/t{t}: {msg}  {detail if prod_end is not None else ''}")
    # 版本保留依赖使用实际指令完成时刻；同一条指令可保留多个区域。
    events = list(chain.from_iterable(idx.values()))
    timeline = {
        event["args"]["storage_event"]: event
        for event in events
        if "storage_event" in event.get("args", {})
    }
    for event in events:
        for edge in event.get("args", {}).get("buffer_hold_dependencies", ()):
            holds += 1
            source = timeline.get(edge["source"])
            if source is None or source["ts"] + source["dur"] > event["ts"]:
                all_ok = False
                print(
                    f"  ✗ {edge['pool']}[{edge['slot']}]: {edge['reason']} {edge['source']}"
                )
    print()
    if not all_ok:
        print("FAIL：存在依赖违例（见上）")
    elif not verified and not holds:
        print("SKIP：本次没有可核验的 dataflow 或版本保留依赖")
    else:
        print(
            f"PASS：已核验 dataflow {verified} 项、版本保留 {holds} 项，跳过项仍未验证"
        )
    return all_ok


def main():
    ap = argparse.ArgumentParser(description="逐边时序断言 checker")
    ap.add_argument("op_dir", help="算子目录")
    ap.add_argument(
        "--trace", default=None, help="trace.json 路径（默认 <op>/output/trace.json）"
    )
    ap.add_argument(
        "--params",
        default=None,
        help="params.json 路径（默认 <op>/output/params.json）",
    )
    args = ap.parse_args()
    trace = args.trace or os.path.join(args.op_dir, "output", "trace.json")
    params = args.params or os.path.join(args.op_dir, "output", "params.json")
    for p in (trace, params):
        if not os.path.isfile(p):
            raise SystemExit(f"文件不存在: {p}")
    ok = check(args.op_dir, trace, params)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
