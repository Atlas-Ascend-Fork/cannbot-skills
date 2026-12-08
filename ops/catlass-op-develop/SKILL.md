---
name: catlass-op-develop
description: CATLASS 算子开发，支持无 workflow 的既有设计实现及六阶段工作流的 04 算子开发。按设计和实现语言逐 Stage 实现、构建和快速精度验证。触发：用户要求为既有设计生成或修改代码，或当前模板处于 implementation 且设计校验通过时。
---

# 04 算子开发

## 阶段说明

| 输入 | 本阶段处理 | 输出 |
|---|---|---|
| 已评审的设计总入口 `docs/design.md` 及当前模板六章设计、已验收的接口/标杆/精度策略、当前模板 `stage=implementation` | 按当前模板逐 Stage 实现、构建、设计一致性检查和快速精度验证 | 代码和构建产物、设计到实现的映射及验证记录 |

仅咨询开发或精度定位方法时，先按问题明确的语言读取[实现路由](references/implementation_guide.md#实现语言与路由)，结合公共定位规则说明，无需初始化工程或启动设备测试。

## 独立使用

没有 workflow、用户只要求为既有设计生成或修改代码时，可按已给出设计和资料完成实现与构建，不写 `docs/workflow.json`、不创建阶段记录；仍需遵守本阶段的设计一致性、构建和快速精度核对要求。
独立使用从用户提供的设计与源码路径继续，按已确认语言、架构和版本读取实现资料；下文的状态路由、固定记录路径和工作流准出校验仅用于六阶段模式。
需要阶段状态、模板隔离或回退跟踪时，先按 [01 接口确认](../catlass-op-interface/SKILL.md#既有工程接入)登记基线。

## 全程约束

- 正式实现遵守已验收设计及其并行、流水或串行适用条件；临时切片也不另写偏离设计的路径，跨 AIC/AIV 通知和本地 pipe 完成条件分别闭合。
- 当前语言、架构和目标版本的工具链、API、源码及编译器行为是依据。资料不匹配时只能作为候选，不能用其它语言或架构兜底；
  资料未覆盖某组合不等于不支持，不据此缩小冻结范围，也不替代当前算子的构建和精度验证。
- 只验收当前模板，共用代码不能代替各模板验证；回退仅恢复本任务相关修改，不整仓覆盖其它模板进展。
  公共组件须隔离各模板不同的保留/回退选择，复验按实际采用的版本及影响范围执行。
- 理论可达不等于初版实测达标。本阶段验证数据通路和生命周期；完整 V1/V2 由 05 执行，瓶颈分析及候选取舍由 06 执行，
  不在每次增量反复跑全量。所有模板闭环后再由算子级 05 验收同一最终交付构建。
- 区分正式实现的构建或精度错误、环境故障及独立探针失败；均遵守工作流入口的失败重试上限，不把环境或探针失败误记为正式实现缺陷。

## 进入路由

| 当前状态 | 处理策略 |
|---|---|
| 模板 `implementation / null` | 常规实现或候选/回退：从“执行流程”中的步骤 1 开始执行 |
| 模板 `implementation / implementation_problem` | 实现修复：从“执行流程”中的步骤 1 开始执行 |
| 模板 `implementation / precision_debug` | 定向精度修复：从“执行流程”中的步骤 1 开始执行 |

## 执行流程

按[开发记录模板](templates/implementation.md.template)写入 `docs/implementation/<模板ID>/current.md`。恢复由阶段和模板确定工作稿，交接时由统一脚本生成不可变 `Ixx.md` 快照并登记证据；已有 v2 工作稿缺失时按显式证据或任务引用恢复，无法定位则报告缺失，不扫描最大编号猜测。

步骤 5 按当前模板的 Stage 顺序循环。切换 Stage 或长日志后续改时，用当前行定位已验收设计和实际源码。A5 C++ 涉及同核多流水共享片上缓冲时，在实现和切片核对中按[Mutex 源码核对](references/languages/catlass_cpp/implementation.md#核内共享缓冲的-mutex)执行。接入下游时在实现映射栏标明替换位置、该处已成立的状态，以及本次要接入的下游。恢复视图没有展开的直接上下游、第 5、6 章条目按需补读。缺少引用按标题定位，影响范围不明时通读六章。
`implementation_candidate` 复用已验收设计，只修改实现写法；实际影响超出设计时交回 03。修复任务读取来源阶段的失败证据，定向精度修复固定失败用例，不从头重写实现。
基线修复和回退按[执行细则](references/implementation_guide.md#基线修复与回退)绑定指定对象；操作自身的实现错误原地修复。基线自身有缺陷时允许生成新版本，修复后交 05 完整验收。
需修正前置问题、放弃候选或重新决定恢复方案时，记录问题与证据并提前进入[准出路由](#准出路由)。

| 顺序 | 执行动作 | 完成标志 |
|---|---|---|
| 1 | 核对 `docs/design.md`、模板范围、共享契约、workflow、源码、构建、编译参数和设备架构。首次实现通读当前模板已验收的六章设计，恢复时从 `docs/implementation/<模板ID>/current.md` 接续，跨阶段任务来源仍按 `task.record` 核对。候选或回退按[基线修复与回退](references/implementation_guide.md#基线修复与回退)核对轮次、对象及版本；依赖变化按[证据有效性](../catlass-op-test/references/validation_rules.md#验收证据的有效性)复验。环境或编译参数的架构错误在本阶段修复，设计架构错误走准出路由 | 执行步骤 2–4，已有有效结果可复用，再续做步骤 5 未完成项；回退已恢复且完整证据有效时进入步骤 6 |
| 2 | 按[实现语言与路由](references/implementation_guide.md#实现语言与路由)核对算子级语言；为 `pending` 时复用明确约定或自动选择唯一支持目标架构的语言，存在冲突或多候选且无约定时询问，完成选择后写入 workflow | 语言依据无冲突且支持目标架构，才能创建对应实现目录并进入步骤 3；环境故障不能作为改选语言的依据 |
| 3 | 按[开发资料读取](references/implementation_guide.md#开发资料读取)加载所选语言的官方 API、示例和源码，查证当前版本及实际组合 | 实现所需接口及依据明确 |
| 4 | 按[模板选择与实现对应](references/implementation_guide.md#模板选择与实现对应)核对或实现正式输入校验与选择逻辑，按[Workspace 计算与打印](references/implementation_guide.md#workspace-计算与打印)核对或实现当前模板的空间计算、申报和打印；候选或回退仅修改相关部分 | 选择条件、实现入口及 workspace 布局与设计对应；与相关 Stage 一起验证 |
| 5 | 按[Stage 内快速开发](references/implementation_guide.md#stage-内快速开发)在最终 kernel 骨架中逐 Stage 实现计算、搬运和上游同步，增量构建验证；候选、回退和修复仅处理受影响部分。每次动手或长日志后续改，按当前行取回设计条款，对照本次实际代码改动；用能区分设计与错误写法的输入核对预期和实测。中断前记录下一用例 | 精度和本切片的设计核对均通过后再推进 |
| 6 | 当前模板全部 Stage 完成后，整理设计一致性、正式入口实际命中、构建及快速精度记录，注明已验证范围和留待 05 验收的项目 | 记录齐备，不等待其它模板 |
| 7 | 准出校验：调用 `scripts/validate_implementation.py`，复用本次转移的 `--request` 源码与构建绑定，传入当前模板 ID、workflow、设计总入口、该模板设计及 `docs/implementation/<模板ID>/current.md`，核对正式入口选择、设计一致性、构建及快速精度；回退同时按[证据有效性](../catlass-op-test/references/validation_rules.md#验收证据的有效性)核对完整 V1/V2 是否可复用 | 身份或资料缺项回步骤 1–3；实现、快速精度或记录问题回步骤 4–6 修正后重验；需跨阶段处理或校验通过后进入[准出路由](#准出路由) |

## 准出路由

校验命令传入 `--design`、`--entry`、`--workflow`、`--validation`、`--template-id` 和 `--knowledge-root`；事件与证据参数见工作流入口指定的《状态更新接口》。

按步骤 7 的校验结果判定；提前交接只核对对应原因与证据。
依赖公共修改时记录共享版本和受影响模板，各分支分别验收；不以其它模板尚未实现为本模板准出失败，也不把未实现模板记为通过。
已决定放弃的候选走 `candidate_failed`，不要求先修复到成功；共享前置问题仍直接交给所属阶段。

| 结果条件 | 处理策略 | 转移事件 | 下一状态 |
|---|---|---|---|
| 发现已冻结的接口或家族语义有误 | 记录问题与受影响模板，交回 [01 接口确认](../catlass-op-interface/SKILL.md) 重新验收 | `interface_problem` | 算子 `interface / interface_problem` |
| 设计架构、Stage、公式、地址、dtype、任务映射、缓冲、生产消费关系、同步或 workspace 需修正，模板划分不变 | 记录原因和影响范围，交回 [03 方案设计](../catlass-op-design/SKILL.md)；共享变化重开相关分支 | `design_problem` | 当前模板 `design / design_problem` |
| 需拆分、合并模板或调整范围分配、选择规则 | 记录原因与受影响输入，交算子级 [03 方案设计](../catlass-op-design/SKILL.md)，按[影响范围](../catlass-op-design/references/template_partition.md#重新划分与影响范围)重新划分后再实现 | `template_repartition_required` | 算子 `design / null`，暂停模板调度 |
| 发现共享标杆或精度策略问题 | 记录问题，处理受影响证据，交回 [02 标杆生成](../catlass-op-reference/SKILL.md) 重新验收 | `reference_problem` | 算子 `reference / reference_problem` |
| 当前模板已登记候选不可行或需放弃 | 记录候选 ID、源码/构建身份、失败环节和证据，交回 [06 算子调优](../catlass-op-perf-tune/SKILL.md)；未成功构建如实标注，不要求先修到精度通过 | `candidate_failed` | 当前模板 `optimization / null` |
| 恢复需重新选择基线、指定版本或改变调优决策 | 记录现有版本、不可恢复依据及需决定的问题，交 [06 算子调优](../catlass-op-perf-tune/SKILL.md)；操作自身的实现错误不走此出口 | `optimization_decision_required` | 当前模板 `optimization / null` |
| 回退已恢复全部实际绑定，完整 V1 通过且 V2 证据完整有效 | 携恢复版本、原候选结论及证据复用依据直接交 [06 算子调优](../catlass-op-perf-tune/SKILL.md) 关闭回退；不要求基线性能已达标 | `performance_review` | 当前模板 `optimization / null` |
| 常规实现、修复或仍需正式复验的回退通过本阶段校验 | 将构建及记录交给 [05 算子验证](../catlass-op-test/SKILL.md)，保留候选、修复或回退任务及复验范围 | `implementation_accepted` | 当前模板 `validation / null` |

通过统一转移脚本执行，绑定作用域和模板 ID；本模板准出不推进其它模板的阶段。
