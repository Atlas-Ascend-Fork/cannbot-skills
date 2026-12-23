# 内置搜索器接入

模型搜索负责结构探索和族内配置搜索。[联合优化](../joint-optimization/guide.md)交接候选与模型身份。[模型评估](../perf-eval.md)与[新算子建模](../new-operator.md)按任务范围使用以下接口。

内置 VF 指令流寻优面向一个已绑定的单 AIV 调用。用 opmodel 验证物理片段重排并评分，保存基线、赢家、实际覆盖与入口绑定，再用同一冻结制品参加外层计划比较。未覆盖的形状和缺少周期的候选须保留原因。可运行接口与支持域见[内置 VF 指令流生成、寻优与回放](../framework/vf-costs.md)。

实现搜索固定硬件服务率和物理容量；软件 buffer、分块、phase 和合法发射策略是候选维度。
队列等待用于选择反事实实验，不回填带宽／硬件延迟或统一惩罚。普通模型不能区分的搬运形态
明确标记，必要时保留不同机制代表安排实测／细化复核；仅借用搜索器不切换调用方模型。

普通公式寻优由一份实验清单引用原语义和各族算法描述。两层搜索共用冻结的 case 和成本，入围检查点携带实际核归属和原公式身份。[声明式公式入口](../framework/algorithm-search.md)

## 搜索范围与模型身份

已有固定 DAG 时直接搜索合法的分核、tiling、阶段、slots 与发射策略，不要求先改变结构。探索新实现族时，先表达融合、物化、布局、驻留或规约假设，再对各族执行适用的内部搜索，最后在完整 case 上复评。外层候选评分不能代替族内搜索。

接收调用方已确定的 case、硬件内容、搬运机制、成本版本、缓存规则、后端、计时边界与预算。独立模型任务按[公共规则](../framework/transfer-contracts.md)先明确硬件信息并保存配置，独立评估按[评估流程](../perf-eval.md)解析保存的引用；借用搜索器不触发 `resolve_eval_hardware()` 或重新探测本机、另选硬件。成本或硬件内容更新后重评基线及全部参评候选，保留旧评分的版本。

现有 kernel 不可调的常量在“原实现评估”中固定；需要改变它们时登记为新的实现候选，核对生成实现、成本及编译支持。固定维度写明依据，入口不支持的维度记为未覆盖。

## 按实际能力选择入口

旧文档中的 `optimizer_ms` 是固定图寻优称呼，当前 CLI 为 `dag_run`。运行前核对当前代码和算子的实际声明；下表不是各入口能力可互换的承诺。

| 搜索任务 | 现有入口 | 接入与边界 |
|---|---|---|
| 多实现族与形状域 | [algorithm_search](../framework/multi-case-search.md) | 从语义声明算法族，逐族映射、逐点搜索、冻结策略、留出验证 |
| 细阶段分片与流水 | [pipeline_search](../framework/fine-pipeline-search.md) | 在固定映射内从逻辑图生成程序，保存并回放 `plan.json` |
| 固定 DAG 的 tile、slots 和 phase | `python -m accel_model.app.cli.dag_run <operator_dir> --config <experiment.yaml>`；Python 为 `accel_model.optimize.dag.search.search` | `optimize/search.yaml.parameter_space` 或 `ms_hooks.SEARCH_DIMS` 声明维度；`phases: search` 由 CLI 枚举阶段，直接调用 `search()` 时由外层枚举。槽数受声明、容量与生命周期约束 |
| 原生阶段、slots 与发射策略联合搜索 | `accel_model.optimize.dag.search.joint_search` | 显式传入 `phase_candidates`、`parameter_candidates`、`issue_policies`；返回排名和审计，非默认策略使用 finite。只枚举声明的策略，不自动改写任意 stage body |
| 已声明的结构、映射与配置组合 | `accel_model.optimize.graph.global_search.search_bundle` 或 `agent_search` 的适用动作入口 | 核对 `mapping_choices`、改写规则和预算是否展开目标维度；写了 `parameter_space` 不证明所有入口都会消费它。结构改写与物理执行的资格分别检查 |
| 四层图的 VF 局部计划与整体切分联合搜索 | `accel_model.optimize.graph.global_search.search_runner.search_joint_vf` | 按实际分片选择最短可行 VF 计划，以整图周期初筛，入围后自动编译复评。[联合搜索接入](#vf-与整体切分联合搜索) |
| 分核方案 | `python -m accel_model.app.cli.split_run <operator_dir> --config <experiment.yaml>` | 需有可运行的 split 声明、策略候选和真实任务依赖；保持状态递推、输出归属和归约约束 |
| 跨核部分状态与合并 | [自动分核的归约模式](load-balance.md#跨核归约结构搜索)或 `accel_model.optimize.graph.global_search.pipeline_search.search_native_reductions` | 固定输入和代价，比较未拆分与发射、缓冲联合候选。公共图使用 `split_k` 机制。已有混合声明通过 `k_splits`、`split_scope` 枚举 |
| 固定候选集合比较 | `accel_model.optimize.graph.global_search.experiment.run_experiment` | 对搜索结果做完整 case 复评；本身不生成切分、缓冲或流水候选 |
| 同一规则在多个输入上的构造与选优 | `agent_search register-policy`／`search-policy` | 需要算子提供 `PolicyAdapter`；完整规则按全部 case 评价，派生特征与分派树受声明域和复杂度预算约束 |

声明与 CLI 细节按需读[固定 DAG 寻优](../framework/dag-search.md)、[分核模型](../framework/split-model.md)或[图搜索与会话](../framework/graph-search.md)。入口参数按真实接口填写，不能把函数参数当作所有 CLI 都支持的选项。

### 有限配置的评分顺序与发射顺序

在已有 `kind: pipeline_search` 实验中，先确认每份配置能物化哪些顺序，再按想解决的问题选择 `schedule.mode`。

| 目的 | 方式与比较范围 |
|---|---|
| 固定预算，优先评哪些配置 | 保留 `baseline` 按声明次序评分作对照。`knapsack` 保留第一份基线配置，按已绑定的容量、版本复用和向量调用数排列其余配置，每份仍评首个发射顺序。缺少排序证据时查看回退原因。[独立背包](../framework/fine-pipeline-search.md) |
| 固定布局，在可写回的顺序中选一个 | `z3` 在每份配置内求固定成本的最短完成时间，`z3_knapsack` 先排配置再逐份求解。核对求解状态和实际写回的顺序。`optimal` 的范围是该固定成本有限域，`feasible` 仅表示有可复验的解。求解器缺失或未得到可用解时记录回退，再评原顺序。[有限域发射调度](../framework/fine-pipeline-search.md) |
| 核对排名是否漏掉好方案 | 小域以 `exhaustive` 和足以完整评分所有可写回顺序的预算建立参照，保留全部并列最优。再固定相同输入、候选域和每输入的完整评分预算，比较各方式。失败的完整评分也计入预算 |

从 `search.json` 核对配置次序、实际评分的程序和首次命中最优的位置，同时比较保留的并列解数、相对穷举最短周期的差距及搜索到报告的墙钟耗时。求解时间单列。对获选的 `plan.json` 执行 `--replay-pipeline`，核对数值、逐指令时间与资源归还。容量和固定成本可以安排评分次序，实际动态等待随完整回放计入整例排名。

## 映射进化接入

逐实现族登记普通四层图基线，绑定全部必测输入、硬件、成本和数值参考。直接提交搜索空间、假设和总预算。省略模式及机制清单即启用全部适用维度；只有冻结或缩小范围时才限定机制。搜索器先探索实现配置，再在同一配置内根据父代反馈改变映射。原生 DAG 和含分派条件的规则默认按预算遍历可构造的规则。报告区分已发现、已尝试和已获全部输入评分的维度，并记录未覆盖范围。[规格与预算](../framework/multi-case-search.md)

交给固定布局发射搜索时，将入围候选的完整 `defaults` 写入同一适配器的 `schedule.configurations`。每个候选保留整份输入清单。回放核对逻辑值的源和目的存储、每一跳的 owner、分配和槽，同时保存最终发射程序签名及整例周期。多输入交付时复核同一映射策略对全部输入成立。

已生成的纯命令发射程序以原 owner 上的顺序作为第零个候选。含显式发射门或控制命令的程序会记录为超出本入口支持域。

## VF 与整体切分联合搜索

[调用示例和编译复评](../framework/vf-joint-search.md)

使用 `search_joint_vf` 前，准备同一完整 case 的 `CandidateState` 和 `ConstructionTemplate`。按模板声明整体切分、核映射和缓冲选择，为图中的每个 VF 提供 `JointVFConstruction`、数值程序、解析 profile 和可用局部计划。核对硬件、dtype、UB 布局与自动生成支持域，指定目标 CANN `sdk` 和制品 `work_dir`。在用户项目中将制品放在 `$OPMODEL_WORKSPACE/` 下。[声明与调用](../framework/vec-plans.md) · [内置生成支持域](../framework/vf-costs.md)

初筛先按整体参数构造候选。在同一 VF 程序及调用契约内，满块和尾块按各自的实际分片遍历声明的局部计划。通过依赖与活跃值容量检查后，取最短可行周期交给整图调度。改变调用边界、UB 占用或结果就绪契约的方案各自构造整图。初筛读取 `screening.analytic_ranking` 并核对账本覆盖。[比较证据](../agent-dag-opt/evidence.md)

声明空间首点通过解析评分时作为基线，与前 `top_k` 名去重后进入精评。入口按各实际调用的胜出计划生成源码，编译并验证 ELF 的数值与 UB 访存，使用编译预测周期复跑原整图。复评排名见 `compiled_ranking`，失败见 `rejected`，因预算或中断停止见 `refinement_stop_reason`。[编译复评](../framework/vf-costs.md)

## Vec 显式计划入口

需要沿用已有映射来重建单个 Vec 区域时，使用 Python
`accel_model.optimize.graph.global_search.search_runner.search_vec_plans`。
`dag.yaml` 声明区域及计划，`costs.yaml` 给出 analytic profile，`search.yaml:vf_plans`
选择有限候选。它构造真实 VF 分区、外轴分块、UB 槽版本及发射程序，按传入图整体评分。
有显式计划和参数时，`estimate_vf` 给出单次服务周期。

当前要求单区域、未分片且无预建存储分配、控制或发射协议的基线；不能和其他
construction 维度混合重建。说明接口时列明这些前提及是否已核对。
超容或非法构造记入 ledger 后继续后续计划，失败候选也计入预算；公共契约加载失败
或其他异常仍可退出。覆盖以实际 ledger 和 complete 为准，不从计划列表推断已完成。
无源码及编译产物可以使用此入口，原生 `vec.cycles` 和自动发现路径不会自动接入。
结果按实际来源报告 `compiled_ranking`、`stream_ranking` 或 `analytic_ranking`。解析估算保留假设与 `recommendation=false`。完整接口、参数作用和
交接字段见 [Vec 模型](../framework/vec-plans.md)。

## 原生七文件的指令流初筛

通过 `search_bundle` 按指令流初筛后，为基线和入围候选的实际调用准备编译制品，交给 `rescore_compiled_shortlist` 复评整图。[原生短名单复评](../framework/vf-costs.md)

## 目标修订与评价复用

外部目标的公式、业务约束、权重、阈值和排序由调用方定义。支持的会话／比较入口
接受 Python provider 的 `required_observations(config)`、`evaluate(matrix, config)`、
`rank(evaluations, config)`；不要求目标单调、可加或逐 case 可分。零、负值、向量及
并列均可表达，不自行改成几何平均、字典序或固定性能门槛。旧目标保持兼容，
完整协议与返回格式见[外部目标与修订](../framework/multi-case-search.md)。
例如目标对象可写为以下配置；`config` 字段由用户的工厂返回对象解释：

```yaml
provider: {path: /workspace/objectives/business.py, factory: create}
config: {}
dependencies: []
```

会话 `set-objective --spec` 文件直接使用该对象，比较实验放在 `objective:` 下。
provider 文件及其必需配置由任务侧提供；上例只展示接入形式，不设业务公式。
固定 DAG 的 `search/joint_search` 等入口不能据此假定支持相同参数；入口不支持时
报告搜索覆盖限制，对已取得的候选用支持的入口完整比较，不声称已按新目标搜索全部空间。

记录 provider 来源、任意 JSON `config`、显式依赖与目标修订，并核对所需观察、
真实后端／scope／单位和适用的采样要求。可变文件依赖须声明；路径形式 provider
使用的外部可变包初始化逻辑也须声明。目标工厂应无副作用，随机性由配置固定。
同轮评价与排名使用同一源码快照，中途源文件变化时接受框架拒绝，不能拼接结果。
目标的 `passed` 仅表示业务约束，证据资格按[比较证据](../agent-dag-opt/evidence.md)另行核验。

对已有会话修改目标：

```bash
python -m accel_model.app.cli.agent_search set-objective \
  --session "$OPMODEL_WORKSPACE"/demo/session --spec new-objective.yaml
python -m accel_model.app.cli.agent_search rescore --session "$OPMODEL_WORKSPACE"/demo/session
```

`new-objective.yaml` 是目标对象本身，不含外层 `objective:`；Python 对应
`session.set_objective(spec)`、`session.rescore()`。仅改目标源码／依赖后，直接
`rescore` 显式接受新身份；`status` 不会自动接受旧身份下的源码变化。
重评分复用有效原始观察，不触发模型调用。已关闭会话仍可重评分并保持关闭；
新目标缺观察或采样规格不匹配时报告缺口，在获准范围内补充必要评价，不补造数据。

复用行为按实际入口区分，不能把重评分、缓存命中和重新执行混为一谈：

| 入口 | 实际行为与复用范围 |
|---|---|
| `agent_search rescore` | 对会话中有效原始观察按当前目标重评分，不调用模型、不补采缺失数据 |
| `agent_search search-policy` | 在同一会话内按完整执行身份查找有效原始来源，包括匹配的手动评价；命中时复用，未命中才调用模型 |
| 普通 `agent_search evaluate` | 实际执行选定候选及其基线在契约 case 上的评价并计入预算，不自动跳过已有结果，也不提供按缺失 case 单独补评的保证 |
| 独立比较实验 | 执行本次实验，不承诺读取会话缓存或自动复用其他实验结果 |

仅换目标时选择 `rescore`，不要为刷新排名调用普通 `evaluate`。需要补充观察时，
先核对入口能否限制实际执行范围及所需预算；“只补必要评价”不是所有入口均支持
逐缺项调度的承诺。跨会话迁移、普通候选重新登记及独立实验之间均不承诺自动复用。
规则搜索的缓存绑定由框架生成并核验，来源与身份要求见[原始评价复用与资格](../agent-dag-opt/evidence.md)。

继续搜索时使用新的运行 ID（`search-policy --id`）重建前沿、优先级和早停决策，
复用匹配的原始评价并重新考虑旧目标下未评价的输入。任意外部目标不默认满足
逐项支配或可加下界，不能沿用旧剪枝或逐 case 耗时早停。只重评分的请求不启动新搜索。
原始观察、评价与设备包保留，目标修订和结果另记；执行身份变化仍会使旧证据失效。

## 建模前选择候选模板

从算子语义、目标硬件和输入域开始。保存轴范围、模式之间的联合约束、数值契约以及已有必测输入。按参数化任务图的依赖和数据通路提出模板，再逐项回答以下问题。

1. **哪些工作可以独立交给不同核？** 在有依据的合法分块下推导独立输出块数、尾块和最重核工作量。尝试调小 tile、换分核轴或调整槽数，判断现有数据流还有多少调优空间。
2. **哪个依赖或容量约束迫使实现改变结构？** 核对归约轴、精度和状态写域。按物理 owner 叠加对齐后的常驻值、缓冲槽和同时存活的中间结果。跨核合并、跨归约屏障驻留或改走 GM 时，记录节省的工作、新增的同步或搬运，以及能推翻收益假设的观察。
3. **哪个输入最能区分竞争方案？** 保留覆盖重叠的模板，优先对照容量边界两侧、并行任务数跨越一个核波次、同一 shape 但负载偏斜的输入。分派特征注明可获得的时点；依赖运行中数据的判断，可用冻结场景检查策略的稳健性。

给每个模板稳定标识，写明分片、归约、状态、交接和逐 owner 的活跃范围。把改变任务依赖或数据通路的选择与族内 tiling、核数和槽深分别记录。保留条件重叠的候选，用同一份真实输入逐族调参。只做定性分析时，列出适用条件、覆盖缺口和能区分候选的实验。

运行模板搜索时只提交一份输入域实验。把旧批次作为联合点集，把已知退化值和同形状反例列作必测项。冻结跨族规则后，用独立形状重新构图，分别核对至少有一个配置可行、实际分派成功及最坏相对耗时。[输入域入口与证据字段](../framework/multi-case-search.md)

需要保存判断时，使用[建模前模板分析记录](../framework/multi-case-search.md)；其中的 case 和模板标识可继续关联到搜索假设及分派证据。

## 统一规则搜索与场景

多输入统一方案使用算子侧 `PolicyAdapter` 声明输入、特征、有限联合参数域、
`build(params, choices)`、建模范围及依赖。从输入重新构造实例，不使用 case ID、
清单顺序或完整 shape 答案表；逐 case 探索赢家不能直接拼成可交付规则。
接入字段见[算子适配器与规则域](../framework/multi-case-search.md)。

```bash
python -m accel_model.app.cli.agent_search register-policy \
  --session "$OPMODEL_WORKSPACE"/demo/session --id base --spec baseline-policy.yaml --baseline
python -m accel_model.app.cli.agent_search search-policy \
  --session "$OPMODEL_WORKSPACE"/demo/session --id run --spec search-policy.yaml
python -m accel_model.app.cli.agent_search search-policy \
  --session "$OPMODEL_WORKSPACE"/demo/session --id run
```

上述命令用于已初始化且已登记相关假设的会话；规则规格与搜索规格是不同对象，
示例及预算字段见[会话与搜索命令](../framework/multi-case-search.md)。
目标不变时可用原运行 ID 恢复；进程异常退出需先确认旧写入者结束，再按接口恢复。

派生特征、复合条件和条件参数域必须有输入／硬件依据；限制树深、叶子数、谓词数
及生成、构造、模型调用预算。`availability: runtime` 的特征不能用于当前分派树或
其派生特征。叶子 `requires` 不满足时报告拒绝，不能悄悄换实现。独立验证实际覆盖
全部叶子及必要边界；派生特征边界由调用方补充，不能把截断枚举当作完整覆盖。
条件参数域只收窄候选，不能替代最终容量、任务覆盖、生命周期和同步检查。

同 shape 不同数据通过 `scenario` 分别登记为 case，冻结实际数组或生成器、种子及
依赖。数据内容参与实例、缓存、路径和验证身份；适配器仍只接收参数，不能读取
场景答案来分派。恢复使用冻结输入；仅改目标可复用有效场景评价，数据改变需重新
核验执行身份。场景与原生绑定要求见[场景和复用](../framework/runtime-control.md)。

## 运行时控制与状态区域构造

按实际入口选择表达方式：

| 控制来源 | 能力与限制 |
|---|---|
| 调用前可用的参数／派生特征 | 使用上述分派规则，不能读取执行中的中间结果 |
| 原生 DAG 的冻结输入 | 受支持的 `if/skip_if` 和输入决定的 `range`；不等同于中间结果驱动的动态控制 |
| 四层图执行中发布的数值 | `GuardedRegion`、`BoundedLoop`、`StateSelect`；有限展开、明确版本，每次评价绑定一个实际场景 |

动态控制仅在[运行时控制支持域](../framework/runtime-control.md)内使用。
当前支持完整 GM 条件发布、整指令完成和动态租约；无界循环、时序竞争，以及固定
storage／SS、部分就绪／源读完、重叠接收、原子写与运行时分支的组合不在支持域。
框架支持不代表现有算子已接入。分支标量成本未校准，保留模型降级与资格限制。

按已声明行为验收真／假分支、适用的零次循环、提前退出与嵌套；核对输出／状态、
完成与跳过覆盖、容量等待／拒绝和租约归还。`StateSelect` 只读取选中来源，假分支
仍需工作区，整个任务未激活时不占容量。使用序列化路径回放核对身份、决策与时间
因果关系；资源等待允许条件观察早于指令开始，不要求两时刻相等。单场景通过不
证明所有路径或设备通过；机制验收入口见框架文档，不为静态算子增加动态验收。

有状态或多消费者的局部重构使用[逻辑区域构造](../framework/graph-search.md)：
显式声明 `ConstructionRegion` 边界，由 `construct` 从逻辑基线事务式重建，发现机制
使用 `construction_region`。重建全部旧读者依赖、版本、存储和发射契约；路径证据
不能用于删除逻辑任务。`frozen` 对整个联合配方生效，其他区域／改写不能改变冻结
任务的逻辑、物理边界或发射顺序；冻结不保证竞争或完成时间不变。固定状态区域与
运行时分支组合尚未开放，不能直接编辑旧物理协议来绕过构造约束。

## 阶段、缓冲与驻留

可表达合法阶段方案时，推荐先以有界的 `phases × slots` 空间联合探索：保留当前阶段与槽数作为控制，加入少量阶段合并／拆分和缓冲深度，再按容量、依赖与收益扩展。只有单阶段 slots 变化、固定点重放或候选同分，均不能证明阶段空间已搜索；跳过维度写明能力、成本或预算依据。

跨 task 的 L0A/L0B 驻留使用显式 `allocation/version`，L1/UB 使用 `buffers` 的版本化分配，见[驻留操作数](../framework/ub-storage.md)。核对真实搬运次数、物理槽位和全部消费者释放，不能用每 tile 重载模型代替驻留方案。默认发射策略下失败只排除该声明；有支持时联合搜索 `issue_policy`，仍保留依赖、有限容量和完成性检查。

保存审计中实际 slots、发射策略、契约／容量／依赖淘汰和预算未覆盖。Top-K 表不能替代完整覆盖统计；不同后端的策略名称和变换资格不能互相套用。

## 接入检查与成本资格

先复现已知基线，再扩展搜索：

1. 空间非空，hook 没有因导入失败静默退化；参数实际改变指令、映射或资源。改变 tiling 后重新派生分核与 workload。
2. 有限回放覆盖相邻 task、组边界和收尾；保持容量、生命周期、依赖与资源归还检查。基线被过滤时检查静态过滤与真实执行差异，不据此宣布整个空间不可行。
3. 核对搜索、初筛和最终 SimPy 是否支持相同的搬运机制与物理绑定。不支持时报告缺口，不能静默更换成本或后端。
4. 改变 VF 切分、调用次数或实现后，按实际 shape、dtype、工作量、UB 布局和控制值重新匹配制品或代入公式。成本条件改变后重评基线及候选，记录失败原因及其影响的排名。[VF 成本选择](../framework/vf-costs.md) · [比较证据](../agent-dag-opt/evidence.md)

## 复核与交接

每次保留命令及参数、声明空间、固定项与理由、实际展开／评分数量、拒绝原因、预算与剪枝、排名、候选快照及模型身份。空结果是接入失败；意外单点退化是未完成搜索。确实没有合法自由度时报告固定配置评估，不伪造候选。

短序列用于接入检查，代表核用于初筛。进入完整实现选择前，核对原目标总 case、真实分核及适用共享资源口径下的基线和优选方案；已有评价满足身份、范围和本轮复核要求时复用，否则补评。完成调用方要求的数值、导出与回读检查。Replay 与 SimPy、逐核独立与全核共享分别记录，不能混排。

交接候选 ID、实现族、有效分核／tiling／phase／slots／发射策略、模型版本、覆盖与复核结果。联合任务复用[记录契约](../joint-optimization/workflow.md)，独立任务可沿用现有搜索报告。详细排名资格见[比较证据](../agent-dag-opt/evidence.md)。“最优”只覆盖实际搜索范围；启发式剪枝、Top-K 或模型收敛不能证明设备全局最优。
