---
name: ops-opmodel-toolkit
description: 使用 OpModel 从公式、shape 或现有 kernel 建立算子模型，估算性能下界和候选耗时，评估完整 case，搜索算法、分核、VF 和细阶段流水。适用于硬件配置核对、trace 与利用率分析、联合优化、模型验收和 DESIGN.md 开发交接。
---

# OpModel 算子建模与优化工具集

用已安装的 `opmodel` wheel 和用户项目完成任务。此目录提供使用文档、工作流、
可编辑模型、模板、检查脚本与估时工具。仿真及图搜索使用已安装的 Python 接口。
框架说明以模型输入、调用方式、输出含义和使用限制为范围。编写模型使用公开的
YAML 与 hooks 接口，解释结果以用户模型和本次运行产物为依据。

## 开始工作

1. 从当前项目恢复数学语义、完整 shape、dtype/layout、目标硬件、已有模型和结果。
   只补问影响正确性、比较口径或执行范围且无法从资料确定的信息。
2. 首次使用或环境异常时读[安装说明](references/install.md)，核对 wheel 版本、
   Python/系统兼容性。优先复用已满足需求的环境或用户提供的离线包。
   联网安装或升级前确认授权范围，默认联网命令包含预发布版本。
   读取并记录实际版本，按[接口检查](references/distribution.md#检查所需接口)核对本次使用的能力。设置指向本目录的 `OPMODEL_SKILL_DIR`，在用户项目中运行，
   模型与结果写入 `OPMODEL_WORKSPACE`；skill 目录和安装包可以只读。
3. 按下表选择工作流，先读对应章节，核对输入要求与交付检查。已有模型先恢复固定 case；只请求分析、文档或模型
   仿真时按该范围交付。联合优化涉及真实实现时，再使用用户已有的设备工具链。
   只请求说明或规划时，也按对应工作流的交付要点解释验证和结论边界；文件名或
   参考链接不能代替关键约束，不将尚未执行的计划写成已完成结果。
   给出命令时，说明必需输入、输出目录与检查结果如何决定下一步。解释周期时，
   在答复首行写明实际配置名或 SKU、时钟和计时边界，随后列出费率的共享范围、
   成本来源和未计价项。仅解释现有示例时也保留这些条件，未知值注明待核对。答复前对照所选流程，
   把会改变判断的适用条件、失败处理和验证边界写进结论。

## 按任务选择工作流

| 用户需求 | 读取 | 主要交付 |
| --- | --- | --- |
| 新建、扩展或复现算子 | [新算子建模](references/new-operator.md) · [六阶段设计](references/new-operator/design-workflow.md) | 语义、实现模板、六份固定定义、搜索声明、case 和验证证据 |
| 修改已复核的设计或准备正式定义 | [变更复核](references/new-operator/design-review.md#从最早受影响处恢复) | 修订时第一步必须运行 `status` 记录首个差异。逐阶段重查后再经 `review` 独立复核并保留新指纹。`check --stage all` 通过后用 `check_consistency.py` 对照正式文件 |
| 验证普通模型的任务数量、调度与依赖 | [随附检查工具](references/new-operator/validation.md#随附检查工具) | `validate.py` 核对静态结构，`verify.py --scenarios` 对照独立预期、实际任务与尾块、资源归还和最早执行事件的依赖就绪。`check_deps.py` 复核同次 trace 与参数，无适用边时标记跳过 |
| 已有物理模型的全核分配、共享带宽或负载均衡 | [物理分核与证据](references/model-opt/load-balance.md#声明式物理模型的自动接入) | 核对 `memory_service`、任务归属与总量。共享路径用 `auto_partition.py` 作整例评价，独立新目录保存结果，`check_evidence.py` 核验证据，分列拒绝与未覆盖项 |
| 从 shape 或公式求下界、已指定候选求耗时 | [估时口径](references/perf-eval/lower-bound.md) · [理论下界](references/lower-bound/theory.md) · [条件估时](references/lower-bound/candidate-timing.md) | 给出硬件名称、GHz 和整机费率，再区分语义下界、指定事件图下界与有限排程提交时间。公式变化时重新证明读写下限，单列未计入的工作 |
| 完整 case 评估和模型内寻优 | [评估](references/perf-eval.md) · [方案搜索](references/agent-dag-opt.md) · [逐族接入](references/model-opt/family-evolution.md) | 固定方案 `evaluate`、实现内调参 `tune`、结构探索 `explore` 的实际覆盖与同口径复评 |
| 判断候选比较是否覆盖联合搜索 | [统一搜索接入](references/agent-dag-opt/search-integration.md) | 复用 DAG 搜索入口，继承调用方的完整 case、硬件和成本。逐项列出阶段、slots 和参数实际覆盖，说明淘汰、未评范围、复评结果及最优性边界 |
| 比较不同实现族、分配预算或判断何时停止 | [比较契约](references/agent-dag-opt.md#从比较契约开始) · [逐族预算表](assets/templates/report.md#逐族预算表) | 按族登记和去重，预留复评，逐族初评，按整例结果与风险追加预算，列出未评范围与停止依据 |
| 固定图的细阶段流水搜索与回放 | [流水实验](references/framework/fine-pipeline-search.md) | 同时给出成本来源、实际覆盖、整块对照、数值和独立回放结果。随附行归约使用合成成本 |
| 模型与 DSL/AscendC 实现联合优化 | [联合寻优](references/joint-optimization/guide.md) | 测前预测、实现对照、实测反馈及模型修订范围 |
| 诊断现有结果 | [空泡](references/dag-bubble-opt.md) · [MFU/MBU](references/diagnostics/utilization.md) · [数据流图](references/dag-dataflow-graph.md) | 时间线、资源占用和依赖证据，注明待验证假设 |
| 硬件准备与搬运参数核验 | [只读匹配](references/hardware-preparation.md) · [CANN 参数](references/hardware/cann.md) · [按需复校](references/hardware/transfer-calibration.md) | 精确 SKU、输入身份、差异与推导依据。getter 失败保留日志，给出 `extract_cann.py --platform-only` 和独立新 `--out` 的完整命令。逐项区分包内声明、条件推导、实际运行捕获与独立校准 |

比较实现族时，答复中每族列一行，包含**等价依据**（输入域、输出与状态、精度约束）、
**图差异**、**整例初评**、**风险和追加额度**。只给预算建议时也写明决策条件，
说明整例收益空间和尾块、容量、数值风险如何决定追投或暂缓，缺少初评结果时注明未评。

已有复核记录时，修订流程必须从 `validate_design.py status` 开始。即使已知修改位置，
也要先对照旧清单记录受影响模板和首个差异。提前执行 `review` 会覆盖比较基准。
涉及缓冲或槽位时，从 `storage` 到 `execution` 核算对齐占用与池容量，
逐版本核对全部消费者、末读、释放时点和下一次覆盖之间的依赖。

新建算子默认从语义推导不同实现族和等价 VF 写法，对各可行方案安排[细阶段流水搜索和回放](references/new-operator/implementation-search.md)。复现指定 kernel 时固定其计算顺序、精度和实现约束。只要基线、固定模板、诊断或规划时遵守该范围，不扩展到开放搜索和设备实验。

各路径按[共享验收](references/shared/acceptance.md)区分数学参考、实现精度、模型回放、并发检查和设备结果。正式模型评估和优化交付按[开发交接](references/shared/design-handoff.md)生成或更新 `DESIGN.md`，执行[结构与绑定检查](references/shared/design-handoff.md#交付检查入口)。同一模板下的 case 共用正文，多模板用总览记录分派和逐例证据。只请求生成方法时看[交接要点](references/opmodel-design-gen.md)。更多输入示例见[工作流索引](references/workflows.md)。

## 硬件与 Vec 任务范围

新建模型先按[硬件准备](references/hardware-preparation.md)确认目标芯片／SKU、配置与来源，
保存硬件引用。已有模型先[解析保存配置](references/hardware.md#选择评估配置)，显式覆盖优先。
缺失时补齐原引用或由用户明确替代项，不按本机或型号前缀猜测。报告实际加载的
配置、硬件和成本参数的来源及未核验项。更换配置后，基线、搜索和复评使用同一配置。
仅要求 Vec 方案或预测接口时，按[Vec 计划](references/framework/vec-plans.md)交付程序、
分区、调用域、缓冲与流水安排及实际验证状态。无编译产物也可使用该入口。
说明解析计划时交代成本 profile 的选取与绑定。单次 `estimate_vf` 传入 `hardware_cost`，
模型内在 `costs.yaml` 的 `analytic_profiles` 定义参数，由 VF 变体的 `profile` 选用。
单次 VF 预测不代表整图耗时，`search_vec_plans` 需单报传入图的评分范围。
说明计划搜索入口时，明确一次只处理一个 Vec 区域，基线须未分片且无预建存储、
控制或发射协议；仅做方案说明也须交代这些前提，未核对的条件保留为待确认。
Vec 搜索将超容或非法构造记为失败后继续后续计划，失败候选也消耗评估预算。
若实际提前退出，先核对当前包版本、异常、预算及已有 `ledger/complete`，再决定是否重跑；
声明了计划不等于已评估，更多 slots 不保证更快。
交付 Vec 搜索结果或解释中断时，按实际记录分别说明解析排名（`analytic_rankable`、`analytic_ranking`）
和 VFModel 预测排名，保留 `recommendation=false`，列出成本与实现假设、数值检查覆盖的输入及未验证项。缺少报告时将实际排名与验证结果列为待核对。
需要实现收益时再衔接编译、设备正确性和计时，各项资格分别报告。

## 按需查阅

已有公共模型 ID，按[公共 Python 接口](references/python-api.md)查询输入并运行。已有模型目录，直接用用户的 case 和模型保存的硬件。给定 shape 或公式求下界时进入[公式评估](references/perf-eval/lower-bound.md)。

分析 trace 或审查[空泡归因方法](references/dag-bubble-opt.md)时，先在答复中说明 trace 对应的 case、
模型内容与版本、实际生效参数、硬件配置及成本版本，再说明覆盖的核、阶段和观察窗起止。
先核实 trace 的时间单位。原生 trace 通常按周期计，使用微秒时间戳的图 trace 要从指令记录还原周期。只有现象描述时，列出仍需核对的信息，再给出验证方法。

[最小 MatMul 示例](references/quickstart.md)仅作教学参考，演示如何运行完整 case 并复评分核。实际建模和评估以目标算子的语义、输入 shape、数据类型和硬件配置为准。

- 新建或修改 VF 时，按[逐调用计时](references/framework/vf-costs.md)绑定真实分片、尾块和 UB 视图。优先复用匹配的编译制品，或从设备 ELF／实际源码取得预测。
  只有算子公式、没有与当前调用匹配的制品，且编译和预测环境均可用时，由 Agent 先生成与公式语义等价的 VF 源码，再编译该源码并预测本次调用的周期。
  缺少所需环境且无可用制品时，使用有依据的周期公式。指令流搜索用于初筛或显式对照。融合／拆分属于图级方案搜索。
- 查完整 case 的 MFU/MBU，使用[结果分析](references/analysis.md#完整-case-的-mfu-与-mbu)中的全核口径。搬运参数复校的触发条件见[搬运契约](references/framework/transfer-contracts.md#从普通搬运到细化计费)。
- 查模型输入、调用接口或支持域：按需读[框架参考](references/framework/index.md)。
- 表达 Vec/VF 方案、预测单次调用或搜索显式计划：读[Vec 计划与预测](references/framework/vec-plans.md)。
- 声明变换搬运、核对读写量和释放边界：读[搬运契约](references/framework/transfer-contracts.md)。
  说明工作量与空泡时，分列逻辑字节、实际读写、物理容量、命令数和内部服务单元；
  内部服务单元不增加命令数，重叠的服务与等待不能相加作总耗时。
- 交接真实实现的构建结果：读[编译反馈](references/framework/compile-feedback.md)。
  解释更新流程时包含失败分支：编译、资源检查、设备正确性或计时失败，均保留
  实际退出码、原始日志及已有报告，记录失败范围；模型、编译和设备资格分别报告。
- 编写定义或 hooks：读[建模指南](references/modeling.md)与[字段参考](references/model-reference.md)。
- 选择执行模式和校验：读[仿真说明](references/simulation.md)。
- 解读周期、统计和 trace：读[结果分析](references/analysis.md)。
- 接入搜索：读[统一搜索接入](references/agent-dag-opt/search-integration.md)；具体命令见[参数寻优](references/optimization.md)和[wheel 命令](references/joint-optimization/wheel-commands.md)。
- 查调用参数：读[CLI](references/cli.md)或[Python API](references/python-api.md)。
- 选择或覆盖已有 profile：读[硬件配置](references/hardware.md)。
- 处理版本缺口与失败：读[能力矩阵](references/capabilities.md)和[故障排查](references/troubleshooting.md)。

只加载本次任务需要的参考。示例、模板和脚本均在本目录内；完整阅读索引见
[使用指南](references/index.md)，版本要求和验证方法见[版本与验证](references/distribution.md)。

## 结果与运行约束

- 模型、hooks、case 和实验配置保存在用户工作区，安装目录保持只读。
  能力不足时保存最小复现、影响范围与可行替代方案。
- 分清完整输入和逐核工作量；保留实际硬件、成本、执行入口与结果 scope。
  搜索局部周期与完整 case 周期分别呈现；候选应用后用相同输入、硬件和成本复评。
  说明比较流程或报告收益时，同时列出完整 case 输入、基线/候选实际生效的执行参数
  （tile、核数、切分/映射、slots/phases）及搜索覆盖；缺配置或产物的项标为待确认，
  不编造参数值或覆盖结论，具体核对项见[比较证据](references/agent-dag-opt/evidence.md#局部评分与完整-case)。
- 沿用用户目标及修订；仅换目标时按[重评分接口](references/framework/objectives.md)
  复用有效观察。完整方案排名／并列、逐 case 耗时诊断与资格分别呈现。
- 判断搜索是否充分时，对照声明空间列出阶段划分、缓冲槽数（slots）、tile 等参数的
  实际取值组合、固定维度、淘汰及预算未覆盖项。固定点评价、会话登记或 Top-K
  列表本身不能证明完成搜索。明确结论只适用于已评空间，不保证全局最优。
- 分别报告模型数值、后端一致性、成本来源和设备正确性。VF 计时保留调用绑定、预测状态和已评范围，生成或评分失败时记录缺口。用户要求解析对照或复现历史成本时标明对应身份。
- 运行结果使用新目录，完整 case 工作区避开系统 `/tmp`；检查失败保留原因，
  不通过删掉依赖、容量或正确性约束来获得周期数。
- 交付有效模型/候选路径、复现命令、实际完成的验证及未解决限制。仅做模型工作时，
  结论限定为声明成本下的模型结果；设备收益需要同口径的真实实现验证。
