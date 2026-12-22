# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""任务侧预算与现有搜索入口适配；不生成任务、不实现分配或评分算法。

以 Python 导入使用。声明式任务优先经 auto_partition 共用适配；扩展任务提供
合法 SplitSpec、真实 lowering 和单次全核评价器；
搜索算法、邻域、约束和排名仍由 opmodel 执行。接口边界见分核均衡说明。
"""

from copy import deepcopy
import math
import time


class BudgetExhausted(RuntimeError):
    """停止启动新评价，保留已经产生的证据。"""


def _positive(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} 必须为正整数")
    return value


class SearchBudget:
    """一次任务共用的调用账本，最终复核预留量不借给搜索。

    call 的函数须恰好调用一次后端；run_joint_search 的批次使用可证的调用上界。
    失败批次无法确认实际调用数时保守扣减全部预留量，另列不确定数，不能冒充实测。
    seconds 是软时限：到期后不启动新搜索，已在执行的调用不被中断，复核仍可运行。
    """

    def __init__(
        self, total=128, reserve=8, max_rounds=2, seconds=None, *, clock=time.monotonic
    ):
        self.total = _positive(total, "total")
        self.reserve = _positive(reserve, "reserve")
        if reserve >= total:
            raise ValueError("reserve 必须小于 total")
        self.max_rounds = _positive(max_rounds, "max_rounds")
        if seconds is not None and (
            type(seconds) not in (int, float)
            or not math.isfinite(seconds)
            or seconds <= 0
        ):
            raise ValueError("seconds 必须为正有限数")
        self.clock, self.started, self.seconds = clock, clock(), seconds
        self.records, self.rounds, self.reuses = [], [], []

    @property
    def charged(self):
        return sum(row["charged"] for row in self.records)

    def remaining(self, *, final=False):
        if (
            not final
            and self.seconds is not None
            and self.clock() - self.started >= self.seconds
        ):
            return 0
        # 已发生的最终复核不应被二次预留；常规用法先搜索、后复核。
        final_spent = sum(row["charged"] for row in self.records if row["final"])
        reserved = 0 if final else max(0, self.reserve - final_spent)
        return max(0, self.total - self.charged - reserved)

    def begin_round(self, reason):
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("反馈轮次必须给出依据")
        if len(self.rounds) >= self.max_rounds or not self.remaining():
            raise BudgetExhausted("反馈轮次、调用预算或搜索软时限已到达")
        self.rounds.append(dict(index=len(self.rounds) + 1, reason=reason))

    def record_reuse(self, label, evidence, *, final=False):
        self.reuses.append(dict(label=label, final=final, **deepcopy(evidence)))

    def visit_remaining(self):
        """复用仍占候选访问额度；真实后端预算保持独立，冷热重复访问范围一致。"""
        final_spent = sum(row["charged"] for row in self.records if row["final"])
        final_spent += sum(row["final"] for row in self.reuses)
        return min(
            self.remaining(),
            max(
                0,
                self.total
                - self.charged
                - len(self.reuses)
                - max(0, self.reserve - final_spent),
            ),
        )

    def _reserve(self, label, count, final):
        _positive(count, "调用预留量")
        if not isinstance(label, str) or not label.strip():
            raise ValueError("调用必须有证据标识")
        if count > self.remaining(final=final):
            raise BudgetExhausted("调用预算不足或搜索软时限到达")
        row = dict(
            label=label,
            final=final,
            charged=count,
            confirmed_calls=None,
            status="running",
            elapsed_seconds=0,
        )
        self.records.append(row)
        return row

    def call(self, label, function, *, final=False):
        row = self._reserve(label, 1, final)
        # 此接口只包围一次真正的后端调用，异常也算一次尝试。
        row["confirmed_calls"] = 1
        started = self.clock()
        try:
            result = function()
        except BaseException as error:
            row.update(status="failed", error=f"{type(error).__name__}: {error}")
            raise
        else:
            row["status"] = "completed"
            return result
        finally:
            row["elapsed_seconds"] = self.clock() - started

    def snapshot(self):
        return deepcopy(
            dict(
                total=self.total,
                reserve=self.reserve,
                max_rounds=self.max_rounds,
                seconds=self.seconds,
                elapsed_seconds=self.clock() - self.started,
                charged_calls=self.charged,
                confirmed_calls=sum(
                    row["confirmed_calls"] or 0 for row in self.records
                ),
                unresolved_reserved_calls=sum(
                    row["charged"]
                    for row in self.records
                    if row["confirmed_calls"] is None
                ),
                cache_hits=len(self.reuses),
                reuse_records=self.reuses,
                evaluation_visits=sum(
                    row["confirmed_calls"] or 0 for row in self.records
                )
                + len(self.reuses),
                search_visit_remaining=self.visit_remaining(),
                search_remaining=self.remaining(),
                final_remaining=self.remaining(final=True),
                rounds=self.rounds,
                records=self.records,
            )
        )


def run_split_search(
    op_dir,
    experiment,
    cfg,
    hooks,
    params,
    *,
    budget,
    evaluator_factory,
    label,
    mode,
    ledger=None,
    seeder=None,
):
    """复用公共分核搜索；未命中的 evaluator.evaluate 是一轮完整共享仿真。

    不开放内部 refine/verify，避免绕过统一账本。最终复核由调用方通过 budget.call
    显式执行；本函数不将独立核、标量或 Replay 的结果提升为最终全核评价。
    每次调用独立使用框架缓存，任务须在新几何下重建 hooks/params/evaluator。
    prepare 可返回已核对身份的完整评价；其复用次数另记，不充作后端调用。
    """
    from accel_model.optimize.split.engine import search, _build_candidate, _sort_key
    from accel_model.optimize.ledger import SearchLedger
    from accel_model.model.split.evaluation.protocol import (
        EvaluationCache,
        candidate_signature,
    )
    from accel_model.model.split.schedule.pipeline import annotate_memory
    from accel_model.optimize.split.space import GridSeeder, Seeder

    if mode != "tune":
        raise ValueError(f"当前模式为 {mode!r}，分核搜索需要 tune")
    if not budget.rounds:
        raise ValueError("搜索前须 begin_round 登记粒度／映射依据")
    exp = deepcopy(experiment)
    options = exp.setdefault("search", {})
    if (
        options.get("refine_engine") is not None
        or options.get("coarse_engine", "replay") != "replay"
    ):
        raise ValueError("此适配只支持一次完整共享评价；精评／复核必须单独计入预算")
    allowed = budget.visit_remaining()
    options["budget"] = min(
        _positive(options.get("budget", max(1, allowed)), "search.budget"), allowed
    )
    journal = ledger if ledger is not None else SearchLedger("theory_opt_split")
    first_record = len(journal.records)
    observations = []
    cache = EvaluationCache()
    source = seeder if seeder is not None else GridSeeder()
    if not isinstance(source, Seeder):
        raise TypeError("seeder 必须实现 seeds(exp, hooks)")
    seed_ids = {}
    unverified_neighborhood = None

    class RecordingSeeds:
        def seeds(self, exp, hooks):
            for strategy in source.seeds(exp, hooks):
                seed_ids.setdefault(candidate_signature(strategy), None)
                yield strategy

    class MeteredEvaluator:
        engine = "simpy_shared"

        def __init__(self, strategy):
            self.strategy = deepcopy(strategy)
            self.inner = evaluator_factory(deepcopy(strategy))
            if getattr(self.inner, "engine", None) != "simpy_shared":
                raise ValueError("需要显式 simpy_shared 单次全核评价器")

        def evaluate(self, assignment):
            key = candidate_signature(self.strategy)
            try:
                # 准备与缓存查找之前使用相同的候选访问额度。
                if not budget.visit_remaining():
                    raise BudgetExhausted("候选访问额度不足或搜索软时限到达")
                prepare = getattr(self.inner, "prepare", None)
                result = prepare(assignment) if prepare is not None else None
                if result is None:
                    result = budget.call(
                        f"{label}/{key}", lambda: self.inner.evaluate(assignment)
                    )
                elif getattr(self.inner, "evidence", {}).get("cache_hit"):
                    budget.record_reuse(f"{label}/{key}", self.inner.evidence["reuse"])
            except BudgetExhausted as exc:
                journal.record(key, "interrupted", stage="exact", error=exc)
                raise
            if result.engine != "simpy_shared":
                raise ValueError("评价结果不属于共享全核范围")
            observations.append(
                dict(strategy=self.strategy, assignment=assignment, evaluation=result)
            )
            return result

    try:
        recorded = RecordingSeeds()
        if not allowed:
            for _ in recorded.seeds(exp, hooks):
                pass
            raise BudgetExhausted("没有可用搜索预算")
        rows = search(
            op_dir,
            exp,
            cfg,
            hooks,
            params,
            evaluator_factory=MeteredEvaluator,
            verify_simpy=False,
            ledger=journal,
            cache=cache,
            seeder=recorded,
        )
    except BudgetExhausted:
        # 公共搜索异常退出时没有返回候选列表。只还原已完成的评价，继续使用
        # 框架的候选字段与排序（含局部性并列规则），不启动新的后端调用。
        rows = []
        for observation in observations:
            strategy = observation["strategy"]
            assignment = observation["assignment"]
            _, l2_stats = annotate_memory(assignment, strategy, hooks, params)
            rows.append(
                _build_candidate(
                    strategy,
                    candidate_signature(strategy),
                    assignment,
                    l2_stats,
                    observation["evaluation"],
                    hooks,
                    params,
                    level="exact",
                )
            )
        rows.sort(key=_sort_key)
        journal.stop_reason = "task_budget_or_deadline"
        recorded_ids = {row["candidate_id"] for row in journal.records[first_record:]}
        for key in seed_ids:
            if key not in recorded_ids:
                journal.record(key, "budget_skipped", stage="generation")
        if options.get("local") not in (None, False) and any(
            r["feasible"] for r in rows
        ):
            unverified_neighborhood = "公共分核搜索中断时未返回剩余局部队列"
    return dict(
        rows=rows,
        observations=observations,
        ledger=journal,
        cache_hits=cache.hits,
        cache_misses=cache.misses,
        budget=budget.snapshot(),
        interrupted=journal.stop_reason == "task_budget_or_deadline",
        unverified_neighborhood=unverified_neighborhood,
    )


def run_joint_search(
    cfg,
    hooks,
    shape,
    *,
    budget,
    label,
    mode,
    phase_candidates,
    parameter_candidates,
    issue_policies=("default",),
    max_evaluations=16,
    top_k=3,
):
    """复用已有 phases×参数/slots×发射策略搜索，显式计算 Replay 与原生复核。

    一候选最多一次 Replay 加一次原生复核；准备失败不冒充后端调用。
    指定软时限时按单候选批次调用公共入口，当前候选的复核可结束，不启动下一候选。
    全核范围取决于 cfg 的真实入口，不能由本适配器名称推断物理全核支持。
    """
    from accel_model.optimize.dag.search import joint_search

    if mode != "tune":
        raise ValueError(f"当前模式为 {mode!r}，分核搜索需要 tune")
    if not budget.rounds:
        raise ValueError("搜索前须 begin_round 登记粒度／映射依据")
    phases, parameters, policies = (
        list(phase_candidates),
        list(parameter_candidates),
        tuple(issue_policies),
    )
    declared = len(phases) * len(parameters) * len(policies)
    if not declared:
        raise ValueError("流水搜索空间不能为空")
    _positive(top_k, "top_k")
    count = min(
        _positive(max_evaluations, "max_evaluations"), declared, budget.remaining() // 2
    )
    if not count:
        raise BudgetExhausted("不足以预留 Replay 与原生复核调用")

    def run_batch(batch_phases, batch_parameters, batch_policies, size, batch_label):
        row = budget._reserve(batch_label, size * 2, False)
        started = budget.clock()
        try:
            result = joint_search(
                deepcopy(cfg),
                hooks,
                deepcopy(shape),
                phase_candidates=batch_phases,
                parameter_candidates=batch_parameters,
                issue_policies=batch_policies,
                max_evaluations=size,
                top_k=top_k,
                native_top_k=min(top_k, size),
                audit_native_failures=False,
            )
            actual = sum(bool(r.get("attempted")) for r in result["ledger"]["records"])
            if actual > row["charged"]:
                raise RuntimeError("公共搜索调用契约已变化，实际调用超过预留上界")
            row.update(charged=actual, confirmed_calls=actual, status="completed")
            return result
        except BaseException as error:
            row.update(
                status="failed_unknown_calls", error=f"{type(error).__name__}: {error}"
            )
            raise
        finally:
            row["elapsed_seconds"] = budget.clock() - started

    if budget.seconds is None:
        return run_batch(phases, parameters, policies, count, label)

    from collections import Counter
    from accel_model.optimize.ledger import SearchLedger

    # 零评价调用仅复用公共入口的空间展开、参数校验与候选 ID，不执行准备或后端。
    result = joint_search(
        deepcopy(cfg),
        hooks,
        deepcopy(shape),
        phase_candidates=phases,
        parameter_candidates=parameters,
        issue_policies=policies,
        max_evaluations=0,
        top_k=top_k,
        native_top_k=0,
        audit_native_failures=False,
    )
    journal = SearchLedger("declared_joint_space", declared)
    ranked, completed = [], 0
    for index, candidate in enumerate(result["audit"]):
        if index >= count:
            journal.stop_reason = "budget"
            break
        if budget.remaining() < 2:
            journal.stop_reason = "task_budget_or_deadline"
            break
        try:
            batch = run_batch(
                [candidate["phases"]],
                [candidate["requested_params"]],
                [candidate["issue_policy"]],
                1,
                f"{label}/{index}",
            )
        except BudgetExhausted:
            journal.stop_reason = "task_budget_or_deadline"
            break
        result["audit"][index] = dict(batch["audit"][0], candidate_id=index)
        ranked.extend(dict(row, candidate_id=index) for row in batch["rows"])
        journal.records.extend(
            dict(row, candidate_id=str(index)) for row in batch["ledger"]["records"]
        )
        completed += 1
    for candidate in result["audit"][completed:]:
        journal.record(str(candidate["candidate_id"]), "budget_skipped", stage="exact")
    # 仅合并公共入口的完整结果，沿用 joint_search 的 (cycles, candidate_id) 并列规则。
    result["rows"] = sorted(
        ranked, key=lambda row: (row["cycles"], row["candidate_id"])
    )[:top_k]
    result["coverage"] = dict(
        declared=declared,
        evaluated=completed,
        by_status=dict(Counter(row["status"] for row in result["audit"])),
        complete=completed == declared,
    )
    result["ledger"] = dict(records=journal.records, coverage=journal.coverage())
    return result
