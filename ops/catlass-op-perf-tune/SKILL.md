---
name: catlass-op-perf-tune
description: CATLASS 算子调优，支持无 workflow 的已有 kernel/profiler 分析及六阶段工作流的 06 算子调优。分析性能瓶颈，比较优化前后证据并决定保留或回退。触发：用户要求分析或优化已有 kernel，或当前模板处于 optimization 时。
---

# 06 算子调优

## 阶段说明

06 根据 05 的正式证据决定当前模板的优化方案、保留或回退。实验和决策写入 `docs/optimization/<模板ID>/current.md`，准出生成不可变 `Rxx.md` 快照；正式测量引用已绑定的验证快照。

## 独立使用

没有 workflow、用户只要求对已有 kernel 和 profiler 结果调优时，可独立执行：一次只改一个变量，保留前后测量和回退点，输出报告到用户指定路径；不写 `docs/workflow.json`、不创建候选与阶段记录。
独立使用先核对实际源码、输入、精度与测量条件，缺少必要验证时只给待验证判断；下文的 05 正式回执、状态路由和工作流准出校验仅用于六阶段模式。
需要候选登记、模板隔离和正式复验时，先按 [01 接口确认](../catlass-op-interface/SKILL.md#既有工程接入)登记基线，再按实际缺失证据进入对应阶段。

## 全程约束

- 每个模板独立管理 baseline、候选和决策。公共组件须能隔离各模板的选择，无法隔离的修改不得合入。
- 精度有效后才比较同一目标输入的完整调用收益，检查其它全部必测项是否退化。保持冻结接口与精度策略，不跨用例或模板合并收益。
- 先闭合本轮待办，再选新候选。03 负责语言无关的设计及模板重划分，04 修改或恢复实现，05 提供正式复验。

## 进入路由

| 当前状态 | 处理策略 |
|---|---|
| 模板 `optimization / null` | 从执行流程步骤 1 开始。已确认停止的模板等用户明确恢复。 |

## 执行流程

工作稿由阶段和模板确定；恢复按工作稿及显式任务、证据引用核对原轮次，不按快照编号推断当前工作。`task.record` 保留跨阶段任务来源，不用作工作稿指针。

本轮已选定候选且版本未变时，从步骤 5 核对已记录的交接信息。补证、失败和回退先走步骤 1，准备交接时把缺少的证据段、对应规则和事件输入一次取齐。按锚点或轮次取原文，仅在定位失败、绑定冲突或涉及其它模板时扩大查阅范围。

| 步骤 | 执行动作 | 完成后 |
|---|---|---|
| 1 | 首次从 05 已通过的完整 V1 和全部必测项 V2 建立 baseline；性能可未达标。恢复时按[本轮处理规则](references/optimization_guide.md#处理本轮任务)核对任务、实际版本和对应正式或失败证据。 | 有交接或待关闭模板走 5；只有 baseline 有效、性能未达标且无待办才走 2。 |
| 2 | 选定未达标用例，按[验证瓶颈](references/optimization_guide.md#验证瓶颈)核实指标和流水依赖。 | 依据充分走 3；需修复或补正式证据走 5；诊断受阻按入口重试规则处理。 |
| 3 | 按[管理候选池](references/optimization_guide.md#管理候选池)更新逐用例收益、成本和状态。baseline 改变时重评全部未终结候选。 | 走 4。 |
| 4 | 按[选择本轮方案](references/optimization_guide.md#选择本轮方案)比较当前 baseline 和目标下的全部 active 候选，包括早期登记项。 | 选定候选或全部目标无可行方案走 5；改选目标回 2。 |
| 5 | 核对任务、实际版本和证据。已选候选按[候选交接](references/optimization_guide.md#候选交接)办理交接。失败交接核对失败证据；关闭时按 05 的[模板完成校验](../catlass-op-test/references/validation_rules.md#模板完成校验)逐项核对当前构建。只有旧构建采样的用例仍需补证。 | 按下表交接；未满足出口条件回 1 处理缺项。 |

## 准出路由

| 结果条件 | 转移事件 | 下一状态 |
|---|---|---|
| 候选改变算法、数据流、资源方案（含已验收的 workspace 布局）或同步方案 | `performance_candidate` | 模板 [03](../catlass-op-design/SKILL.md) `design / performance_optimize` |
| 资源布局、数据流和同步方案均沿用已验收设计，仅改变实现写法 | `implementation_candidate` | 模板 [04](../catlass-op-develop/SKILL.md) `implementation / null` |
| 恢复 baseline 符合当前划分，设计、源码或构建配置有实际差异 | `optimization_revert` | 模板 04 `implementation / null` |
| 候选或回退需改变模板范围、集合或选择规则，优先按[影响范围](../catlass-op-design/references/template_partition.md#重新划分与影响范围)保留各模板的任务和结论 | `template_repartition_required` | 算子 03 `design / null`，暂停模板调度 |
| 接口或家族语义错误 | `interface_problem` | 算子 [01](../catlass-op-interface/SKILL.md) `interface / interface_problem` |
| 共享标杆或精度策略错误 | `reference_problem` | 算子 [02](../catlass-op-reference/SKILL.md) `reference / reference_problem` |
| 模板设计错误且划分有效 | `design_problem` | 模板 03 `design / design_problem` |
| 构建、调用或实现错误 | `implementation_problem` | 模板 04 `implementation / implementation_problem` |
| 输出精度需定位修复 | `precision_problem` | 模板 04 `implementation / precision_debug` |
| 仅缺已验收对象的构建或正式证据，或测量不足。按[指定对象补证](../catlass-op-test/references/validation_rules.md#指定对象补证)绑定角色、版本、缺项和原轮次 | `validation_required` | 模板 [05](../catlass-op-test/SKILL.md) `validation / null`，补齐返回原轮次 |
| 当前版本全部必测项达标且通过统一模板完成校验 | 模板级 `validation_accepted` | 模板 `complete / null`，交入口调度，算子整体验收由 05 执行 |
| 全部未达标项均无可行候选 | 不转移，弹窗询问是否停止 | 模板保持 `optimization / null`，记录未达标项和用户决定。有新方向或证据再继续，用户确认停止后等明确恢复。 |

按工作流入口的状态更新接口执行对应事件，绑定模板和影响范围。候选已淘汰时按本轮实际改动决定是否恢复。
