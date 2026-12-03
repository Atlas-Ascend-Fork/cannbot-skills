---
name: catlass-op-test
description: CATLASS 算子六阶段开发工作流的 05 算子验证。分别执行当前模板的完整精度与性能验收、所有模板闭环后的算子整体验收；工作流内泛化用例与覆盖分析属于 V1。触发：模板或算子处于 validation，或 complete 需复核证据时。
---

# 05 算子验证

## 阶段说明

| 作用域 | 输入与处理 | 输出 |
|---|---|---|
| 模板级 | 当前模板设计、实现与共享契约；验收该模板全部精度及性能必测项 | 按 [模板验收记录](templates/template_validation.md.template) 填写 `docs/validation/<模板ID>/current.md`，准出归档为不可变 `Vxx.md` 快照 |
| 算子级 | 全部当前有效模板已闭环；生成或复用统一交付构建，验收完整算子 | 统一交付产物及按 [算子验收记录](templates/validation.md.template) 生成的 `docs/validation/operator/current.md`，准出归档为不可变 `Vxx.md` 快照 |

仅咨询验证或性能验收方法时，读取对应方法及适用口径后说明，无需启动设备实验。

## 全程约束

- 04 的快速精度不能替代完整 V1；V1 有效且通过后才能采集性能，未实现模板不能记为通过。
- 通过正式入口检查模板命中，不绕过选择器；整体验收使用同一最终交付构建，不拼接模板历史结果。
- 05 提供实测证据，06 决定候选取舍。
- `validation_rules.md` 按本页链接取对应小节。一次读取本步所需原文，已取得的证据和规则直接使用。

## 进入路由

从执行流程步骤 1 开始。按 `docs/workflow.json` 选定作用域和任务，取证据引用的本轮小节；只在缺项、绑定变化或失败时展开相关记录和日志。

| 当前状态与任务 | 本轮先读 |
|---|---|
| 模板 `validation / null`，常规或修复 | 当前模板本轮验收记录及交付构建。进入 V1 再读冻结接口、标杆、精度策略、总入口及本模板范围和边界；有候选或回退任务才查对应轮次。 |
| 模板 `validation / null`，`task.kind=supplement` 优先 | 从 `task.record` 定位[指定对象](references/validation_rules.md#指定对象补证)、原轮次和该对象的正式证据。`task.missing` 记录申请项，实际首测按步骤 1 判定。 |
| 算子 `validation / null` | 从 G1 核对有效模板清单、全部完成证据引用、统一构建及 `docs/validation/operator/current.md` 本轮工作稿。整体 V1 再读取全部有效模板设计。 |
| 模板或算子 `complete / null` | 只复核选定作用域的 `evidence.completion`、实际绑定和未决任务。直接按步骤 4 读取对应完成条件；失效按根因重开。 |

## 执行流程

本批工作稿由阶段和作用域确定：模板使用 `docs/validation/<模板ID>/current.md`，整体验收使用 `docs/validation/operator/current.md`。补证记录本批实际测量及其对应的原始证据，`task.record` 保留跨阶段任务来源；准出由统一脚本生成不可变 `Vxx.md` 快照并以现有证据字段绑定。已有 v2 工作稿缺失时按显式证据或任务引用恢复，无法定位则报告缺失，不猜测最新批次。

需要交接前置问题、放弃候选或重新选择补证对象时，记录证据并提前进入[准出路由](#准出路由)。
统一交付构建和补证构建在步骤 3 按已验收源码与配置准备。需修改实现或构建配置时交 04。

| 顺序 | 必做动作 | 完成标志 |
|---|---|---|
| 1 | 核对[实际绑定](references/validation_rules.md#验收证据的有效性)。进入或恢复性能采样时，给入口命令传 `--sampling-request <实际绑定请求>`，按[采样前校验结果](references/performance_validation.md#采样前校验)执行 V1 或 V2。 | 需测试进入步骤 2；仅补记录进入步骤 3；`complete` 进入步骤 4；前置失效按根因提前交接 |
| 2 | 根据首测一次取齐本步方法。V1 读取完整[全量用例设计](references/full_case_validation.md)及其要求的覆盖指南，有泛化需求再读[泛化模式](references/generalization_mode.md)。V2 读取完整[性能验收](references/performance_validation.md)和本次必测项的目标与采样条件。 | 当前方法和证据齐备即进入步骤 3；后续测试到执行时再取资料 |
| 3 | 准备构建并执行[模板验收 T1–T3](references/validation_rules.md#模板级验收与失败交接)或[整体验收 G1–G4](references/validation_rules.md#算子级整体验收)。新实现、首次整体验收或交付构建变化完整执行；有效证据按规则复用。启动 V1 和每次开始或恢复 V2 采样时，执行[采样前校验](references/performance_validation.md#采样前校验)。失败按[运行失败分类](references/validation_rules.md#运行失败分类)处理，缺测不判为性能未达标 | T3 或 G4 完成后执行步骤 4；需跨阶段时提前交接；无法继续时按入口重试规则询问并保留当前任务 |
| 4 | 准出校验：调用 `scripts/validate_validation.py`，明确作用域、模板 ID（模板级）、workflow、验收文档及[出口目的](references/validation_rules.md#准出校验类型)；补证核对指定对象与任务，常规性能交接核对完整测试证据，关闭模板执行[模板完成校验](references/validation_rules.md#模板完成校验)，关闭算子核对整体完成条件 | 当前为 `validation` 且仅有记录或测试缺项时回步骤 2–3 补齐；其余按校验结果进入[准出路由](#准出路由) |

## 准出路由

按步骤 4 的校验结果判定；提前交接只核对对应原因与证据。
`candidate_failed` 只核对失败交接所需身份与证据；未执行的测试如实标记，不补造通过记录。
当前为完成状态且证据失效时，优先执行 `complete_evidence_invalid`，在同一次转移中按根因设置返回状态。补证任务完成优先返回原轮次，不套用当前采用版本的完成出口。
补证发现 baseline 自身缺陷时，先按[基线修复](references/validation_rules.md#基线修复)终止旧比较并转换任务，再走对应根因出口；修复版本完成验证后须交 06 建立新基线。

| 结果条件 | 处理策略 | 转移事件 | 下一状态 |
|---|---|---|---|
| 指定补证版本丢失或不可重建，需另选对象或改变调优决策 | 保留对象身份、原轮次及不可重建依据，交 [06 算子调优](../catlass-op-perf-tune/SKILL.md) 重新决定；操作和环境故障原地处理 | `optimization_decision_required` | 当前模板 `optimization / null` |
| 被测对象为本模板已登记候选，候选自身失败且需放弃 | 保存模板/候选 ID、失败版本及证据，交回 [06 算子调优](../catlass-op-perf-tune/SKILL.md)；不要求失败候选通过 V1/V2，不讨论其性能 | `candidate_failed` | 当前模板 `optimization / null` |
| 模板或公共实现、工程构建配置错误，需继续修复 | 记录复现与首个失败证据，交回 [04 算子开发](../catlass-op-develop/SKILL.md)；修复后重做完整 V1，再做 V2；仅构建执行故障在本阶段处理 | `implementation_problem` | 受影响模板 `implementation / implementation_problem` |
| 模板精度错误（输出与 golden 数值不一致），需定向定位 | 记录复现与首个失败证据，交回 [04 算子开发](../catlass-op-develop/SKILL.md)；修复后重做完整 V1，再做 V2 | `precision_problem` | 当前模板 `implementation / precision_debug` |
| 模板设计错误，需修正方案且划分不变 | 记录复现、失败依据和影响范围，交回 [03 方案设计](../catlass-op-design/SKILL.md)，随后重新开发、验证 | `design_problem` | 当前模板 `design / design_problem` |
| 需拆分、合并模板或调整范围分配、选择规则 | 记录原因与受影响输入，交算子级 [03 方案设计](../catlass-op-design/SKILL.md) 按[影响范围](../catlass-op-design/references/template_partition.md#重新划分与影响范围)重新划分 | `template_repartition_required` | 算子 `design / null`，暂停模板调度 |
| 共享标杆或精度策略错误 | 记录问题与受影响范围，交回 [02 标杆生成](../catlass-op-reference/SKILL.md) 重新验收 | `reference_problem` | 算子 `reference / reference_problem` |
| 已冻结的接口或家族语义有误 | 记录问题与受影响范围，交回 [01 接口确认](../catlass-op-interface/SKILL.md) 重新验收 | `interface_problem` | 算子 `interface / interface_problem` |
| 指定对象补证完成，原轮次仍有效 | 将对象角色、版本与补证结果交回 [06 算子调优](../catlass-op-perf-tune/SKILL.md) 的原轮次，继续原待处理动作 | `performance_review` | 当前模板 `optimization / null` |
| 基线修复版本完整 V1 通过、V2 采样完整 | 携修复任务、原版本及新证据交 [06 算子调优](../catlass-op-perf-tune/SKILL.md) 建立新 baseline，不恢复旧比较 | `performance_review` | 当前模板 `optimization / null` |
| 常规验收的当前模板 V1 通过且 V2 完整，未达标或有待处理结果 | 将本轮结果及候选/回退关联交给 [06 算子调优](../catlass-op-perf-tune/SKILL.md)，由其建立基线或决定取舍 | `performance_review` | 当前模板 `optimization / null` |
| 整体 V1 通过且 V2 完整，某模板性能未达标 | 用本批统一构建的 V1/V2 一次重开全部未达标模板并交给 [06 算子调优](../catlass-op-perf-tune/SKILL.md)；不建立算子级候选池，分支闭环后重新整体验收 | 算子级 `performance_review`，`affected` 列出未达标模板 ID | 算子 `template_execution / null`，相关模板 `optimization / null` |
| 当前模板通过统一模板完成校验 | 关闭当前模板，返回入口继续调度或收口 | 模板级 `validation_accepted` | 当前模板 `complete / null` |
| 全部有效模板闭环且整体 V1/V2 通过 | 保存最终交付构建与整体证据的对应关系，完成算子验收 | 算子级 `validation_accepted` | 算子 `complete / null` |
| 恢复的完成状态证据有效，版本、依赖和验收条件未变且决策闭合 | 结束本轮记录复核，不重复运行 V1/V2 | 不转移 | 保持对应作用域 `complete / null` |
| 完成状态的证据失效 | 按[证据规则](references/validation_rules.md#验收证据的有效性)绑定根因及影响范围，一次撤销完成结论并交接所属阶段 | 对应作用域 `complete_evidence_invalid` | 根因对应的共享或模板状态；仅证据或记录缺失进入对应作用域 `validation / null` |

通过统一脚本执行状态转移。整体验收发现模板设计、实现或精度问题时，以本次失败记录对已完成模板执行 `complete_evidence_invalid` 并指定根因；共享问题使用算子级出口。
同名事件必须区分作用域，模板验收通过不能写成算子完成。

## 泛化模式

六阶段工程需要泛化用例或覆盖评估时，按[泛化模式](references/generalization_mode.md)生成用例和覆盖设计，再回到 V1 完成冻结核验；
独立于六阶段的测试任务才执行独立泛化模式，后端不可用时只生成用例与覆盖设计，不宣告 V1 通过。
