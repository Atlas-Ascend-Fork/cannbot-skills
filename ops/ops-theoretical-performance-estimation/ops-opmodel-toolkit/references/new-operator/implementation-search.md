# 从算子语义搜索实现

## 1. 固定比较条件

先保存合法输入域、已有必测点、完整函数及允许的精度误差、硬件 SKU、时钟、搬运与共享资源配置、VF 成本来源和计时边界。单 case 可按完整调用周期排名。多 case 先确定需要逐例专用、共用配置还是统一分派，再按任务定义的目标排序。预算记录单位，例如每例可尝试的候选数或总运行时间。确认固定基线可在独立目录重放。[评价与复用](../model-opt/search-integration.md#目标修订与评价复用)

跨输入域划分模板时，使用一份 `kind: algorithm_search` 实验登记全部候选，用 `input_domain` 提交形状、联合模式和数值场景。各族的逐点最佳耗时供规则对照。验证冻结规则的留出输入单独保存。下文的细流水实验用于检验某个固定图的排程。[模板搜索的输入域](../framework/multi-case-search.md)

## 2. 从工作量提出实现族

考虑合成函数 `s[i] = sum_j(x[i,j] + y[i,j])`。输入为两个 `R × C` FP32 矩阵，中间加法与输出为 FP32，输出只有 `R` 个和。明确求和顺序与允许的误差后，推导每行的生产者和消费者。加法为 `R × C` 次，通常的二元求和需 `R × (C − 1)` 次加法，具体指令还可能包含初始化、向量归约及尾块。

| 方案 | 可检验的预测 | 代价与适合区分方案的输入 |
|---|---|---|
| 分两阶段，把中间矩阵写入 GM 再读回 | 逻辑 GM 流量为 `16RC + 4R` 字节，含两个输入、一次中间写、一次中间读与最终输出。 | 实现和验证直观。检查两次中间访问的真实字节、缓存层和同步。 |
| 按行分核，分块在 UB 交接中间值 | 若每个输入只读一次，逻辑 GM 流量为 `8RC + 4R`，节省 `8RC` 字节。 | 需保留累加状态和读者使用的 UB 版本。用刚好整块和多一个元素的 case 比较实际指令、尾块字节和峰值空间。 |
| 沿列分核，局部归约后合并 | 行数少、列数大时可使用更多核。 | 只有精度与归约重排契约允许时才进入候选。计入每个部分和的存储、跨核交接与最终归约。核对每个输出只提交一次。 |

例如 `R=3, C=17` 时，两种内存组织的理论逻辑 GM 字节分别为 828 和 420。缓存命中、对齐、事务粒度和实际读写工作量决定各自的 HBM 服务量。用路由统计和 trace 核对这个假设。可表达的候选要进入模型；只能在纸上推导的方向保留假设、缺失机制及影响。

<a id="vf-implementations"></a>

### 2.1 在同一实现族内比较等价 VF 写法

1. **确定哪些步骤可以变化。** 从全部输出和可观察状态反推向量步骤，固定输入版本、计算精度、舍入位置、尾块掩码和允许的归约顺序。对有自由度的区域列出多种写法，例如融合或拆分相邻步骤、保留或重算中间值、在允许重排的归约中改变累加方式。逐项说明等价依据，用同一个独立数值参考检查。只改变 tile、槽数或发射顺序属于同一写法的流水候选。
2. **建立可区分的候选。** 给每种写法一个稳定名称，关联实际函数体或执行图，列出调用边界、读写量、临时 UB 的字节与存活区间，以及下游何时能读到结果。多个 VF 共用 UB 或前后逐片交接时，把相互影响的写法作为组合比较。所有执行路径都无 VF 时记为不适用。只有一种合法写法时，说明其他做法违反了哪些语义或资源约束。另有可行设想但后端无法计费或表达时，保留为未评。
3. **给每种写法独立搜索流水。** 各自绑定实际满块、尾块和控制分支的调用成本，使用自己的实验 YAML 和输出目录，按 §4.1 从整块与合法细分片开始搜索缓冲、预取及发射顺序。固定输入、硬件、时钟和计时范围。先分配逐写法的初评预算，再根据完整 case 的耗时、资源瓶颈和剩余覆盖决定是否加深搜索。单次 VF 周期可用于解释结果，不能单独淘汰写法。
4. **比较各自最好的完整计划。** 独立回放各写法通过数值与容量检查的最佳计划。延迟目标取这些完整 case 耗时的最小值，保留对应的写法和流水配置。两份计划的 tile、槽数或发射顺序可以不同。多个 case 需要统一分派时，用同一条可执行规则跑全组。预算不足留下未评项，模型结论只覆盖已评范围。

例如 `T = X + Y`，两个输出为 `P = T * Z` 和 `Q = T - Z`。输入为只读 FP32，每步在 FP32 舍入。两种写法都可以用同一输入直接计算两个输出作参考。

| 写法 | 应在执行图和搜索结果中看到的差异 |
|---|---|
| 保留 `T` | 加法计算一次，两个消费分支都读同一版本。UB 中该区域须保留到末读完成。 |
| 分别重算 `T` | 两个消费分支各执行一次相同的加法，各读自己的版本。计入额外运算及实际供数，检查缩短中间值存活时间能否换来更早的交接。 |

可在同一算子的 `optimize/experiments/` 保存 `vf_keep.yaml` 和 `vf_recompute.yaml`，让各自的 `semantic` 指向相应图，沿用相同的 `cases`、硬件和成本依据。采用算子适配器时用 `operator` 选定能构造该写法的算子目录，由适配器返回成本。两次都使用现有的 `kind: pipeline_search`。[实验字段与命令](#fine-pipeline) · [VF 成本绑定](vf-source-prediction.md)

## 3. 从物理约束推导有限搜索域

1. 写出每个候选的独立输出轴、不可拆的状态、必须保持的依赖和合法分核策略。给每个 task 分配实际输出范围，计算满块和尾块，检查全部输出覆盖及归约归属。
2. 对每个实际 owner 计入输入、输出、累加器、scratch、对齐和同时存活的版本。用物理 L0 槽及字节、每 AIV 的 UB、每 AIC 的 L1 和 workspace 上限筛出可行块大小与缓冲深度。
3. 把 tile、phase、slots、发射顺序等连到真实指令与分配。每次几何变化重新计算分核、每核工作量、实际 VF 形状及搬运。多读者的值保留到最后一个实际读者。遇到相同物理程序签名时记录等价关系。
4. 每个族先保留一个可行的控制配置，写明开放维度、固定项与依据。比较预取与多缓冲时联合考虑发射顺序及生命周期。需要定位收益来源时，先改变一个动作，再在相同父候选上组合动作。

输出任务不足时，把允许重结合的归约轴列为候选。按[跨核归约结构搜索](../framework/cross-core-reduction.md)
选择显式混合分核或普通原生 DAG 入口。检查每个部分状态的全部字段、非整除尾片和下游读者。
比较纯输出分核、仅尾轮拆分及全部拆分，计入中间搬运、合并、通知和末端转换。
记录实际回放的结构与受限项。没有已注册的合并规则时，不能把独立局部结果直接相加。

## 4. 选择能产生目标候选的入口

新建算子从细阶段流水实验开始。分核或实现族有多个候选时，先为各方案确定任务归属，再在各自的核映射内搜索流水。跨方案使用同一输入、硬件与计时边界比较完整 case。

| 想搜索的选择 | 入口与适用条件 |
|---|---|
| 默认的细阶段流水 | `graph_search --experiment` 配合 `kind: pipeline_search`，从完整逻辑图推导分片、片上交接、缓冲和发射。配置与验收见下文 §4.1。 |
| 分核维、粒度、分配规则 | `python -m accel_model.app.cli.split_run "$OP_DIR" --config "$SPLIT_EXPERIMENT" --out "$SPLIT_OUT" --verify-simpy`。需要可执行的分核声明和逐核投影。记录真实 Assignment、空核、尾块及规约收尾。 |
| 固定原生 DAG 的 tile、槽数、phase 或发射策略 | `python -m accel_model.app.cli.dag_run "$OP_DIR" --config "$DAG_EXPERIMENT" --out "$DAG_OUT"`。检查声明的参数确实展开。`joint_search` 可显式接收阶段、参数及发射策略的候选集。旧 hook 只用于确实采用该入口的模型。 |
| 原生结构或映射的已声明动作 | `graph_search --actions "$OP_DIR"` 列合法邻居。用 `--apply-action "$OP_DIR" --action-id "$ACTION_ID" --evidence "$EVIDENCE" --expected-gain "$GAIN" --added-cost "$COST" --output "$CANDIDATE"` 物化候选。两个子命令的模块均为 `accel_model.app.cli.graph_search`。其他可表达的结构由 Agent 独立构建。 |
| 已有物理模板的声明参数 | `graph_search --experiment` 配合 `kind: parameter_search`。只改变该模板声明的参数，完整物理程序及必需的验收绑定须适用。 |
| 候选复评及多 case 分派 | `kind: comparison` 对给定基线与候选评分。原生逐核比较用 `evaluation.scope: all_nonempty_cores` 并声明分核策略。统一规则可用已接入 `PolicyAdapter` 的 `agent_search search-policy`。显式 VF 计划有自己的 `search_vec_plans` 入口。 |

每次实验使用调用方保存的配置和独立输出目录。核对入口实际产生的候选数、拒绝原因及签名；只手工构造几个点再运行 `comparison` 时，记录为固定候选比较。[统一搜索接口](../model-opt/search-integration.md#按实际能力选择入口)

<a id="fine-pipeline"></a>

### 4.1 默认运行细阶段流水实验

1. **绑定完整 case 和核映射。** 以算子 `optimize/experiments/pipeline_search.yaml` 为默认实验，其他写法在同目录另存实验或沿用其各自的算子目录。`operator: ../..` 从实验目录定位对应算子并沿用其硬件。单组单任务用 `definition/semantic.yaml`、workload 绑定和 DAG 的语义映射。含外层重复、多组、多 task 或跨块状态时，在算子根目录实现 `pipeline_graph.py::build_problem(params, hardware)`，返回包含所有组、逻辑索引、实际核归属、输入和参考输出的 `PipelineProblem`。按 Assignment 核对归属与尾块。[输入与适配器契约](../framework/fine-pipeline-search.md)
2. **表达可独立执行的最细边界。** 在逻辑图上标明每个原语读写的区域、精度和状态版本。搜索器据此生成搬入、计算、交接和搬出指令。以矩阵乘接类型转换为例，某条带的转换要等覆盖其输入的 FIX 搬运完成，其他条带可继续计算。保持完整 K 归约以及同一存储槽从末次读取到下一次写入的依赖。按每次实际调用绑定向量成本。模板中的 `cast` 成本是合成示例，接入真实算子时换成有依据的调用成本。使用适配器时，成本和来源由适配器返回。[阶段、容量与发射空间](../framework/fine-pipeline-search.md)
3. **运行搜索并回放。** 将模板中的 `cases` 换成真实总输入，在实验顶层设置 `budget`。每个 case 各自使用这个尝试上限。细流水入口从逻辑图生成候选。`optimize/search.yaml` 仍随算子保留，供需要其声明的搜索入口使用。[可复制的默认实验](../../assets/templates/optimize/experiments/pipeline_search.yaml)

在已安装 OpModel 的环境中，将 `EXPERIMENT` 设为当前写法的实验文件，默认模板为 `$OP_DIR/optimize/experiments/pipeline_search.yaml`。每份实验的 `SEARCH_OUT` 指向算子目录以外、用户工作区 `$OPMODEL_WORKSPACE/` 下各自尚未创建的目录。`CASE_NAME` 与实验中的 case 名一致，模板中为 `matmul_cast`。

```bash
python -m accel_model.app.cli.graph_search \
  --experiment "$EXPERIMENT" --output "$SEARCH_OUT"
python -m accel_model.app.cli.graph_search --replay-pipeline "$SEARCH_OUT/$CASE_NAME/plan.json"
```

核对 `report.json` 中整块起点、最佳整块和获选周期。打开 `<case>/search.json`，对照 `coverage` 及 `rows` 中的策略、程序签名、数值结果和各 pipe 的 `timing`。有合法切分时，检查至少一个实际评分的细方案确实改变了指令或交接次数，满块和尾块的总工作量覆盖原输入。结合目标硬件考察最细合法分片和中间粒度。如果只有整块获评，检查覆盖、容量拒绝和预算，补齐可行候选或记录限制。整块超容量时记录拒绝原因，以可行方案排名。按完整 case 周期选优，随实验保留获选计划与回放依据。

细流水后端目前支持具名索引的稠密 ND、固定带宽路径和基于完整命令完成的交接。所选硬件使用详细搬运，或 case 依赖动态控制、部分状态写入、多 AIV 协同时，先核对支持域。能用算子适配器准确表达的部分补齐完整图，再运行。仍缺机制时，在 SPEC 列出具体缺口，用支持目标语义与硬件的入口评估，单独记录已比较的粒度和口径。[后端支持边界](../framework/fine-pipeline-search.md)

### 4.2 固定 DAG 的补充分块实验

固定原生 DAG 需要单独优化分块时使用以下两份模板。这个入口沿用已定义的 stage，在实验中设 `phases: search` 可对其连续分组。把文件放到算子目录的相同相对路径，已有文件则合并本次使用的维度与实验。

| 保存位置 | 填写内容 |
|---|---|
| [`optimize/search.yaml`](../../assets/templates/optimize/search.yaml) | `parameter_space` 声明可变参数。示例用 `tiles: rows` 取总行数，从 `cands` 列表保留不超过总行数的值，并补入整块。接入时把 `rows` 和 `tile_rows` 换成实际参数，确认分块改变了循环或指令工作量，将 `split_choices` 对齐 `definition/split.yaml` 的任务轴。 |
| [`optimize/experiments/row_tile.yaml`](../../assets/templates/optimize/experiments/row_tile.yaml) | `shape` 给出本次输入，`name` 确定输出子目录。示例沿用已声明的阶段划分和硬件。行数为 64 时分块候选为 16、32、64。若在 `tiling` 中固定某维，该维只评指定值。 |

在用户项目目录激活已安装 OpModel 的环境，令 `OP_DIR` 指向算子根目录，`SEARCH_OUT` 指向用户工作区 `$OPMODEL_WORKSPACE/` 下本次实验的输出根目录。把实验文件传给 `--config`。

```bash
python -m accel_model.app.cli.dag_run "$OP_DIR" \
  --config "$OP_DIR/optimize/experiments/row_tile.yaml" --out "$SEARCH_OUT"
```

`dag_run` 默认从算子目录下的 `optimize/search.yaml` 读取 `parameter_space`。已有 `ms_hooks.py` 时，维度取该模块的 `SEARCH_DIMS`，缺少维度会进入单点评估。实验里的 `search.replay_top` 控制每个外层组合下周期图候选的回放数量，`search.top_k` 控制最终保留的排名条数。声明里的 `budget.max_candidates` 和 `budget.simpy_top_k` 供完整图搜索使用。核对本次 `search_audit.json` 中实际评分、剪枝和未覆盖的候选。[搜索接入契约](../model-opt/search-integration.md#按实际能力选择入口)

<a id="search-files"></a>

### 4.3 找到获选方案并回放

| 入口 | 到哪里找结果，交付时怎样复用 |
|---|---|
| 默认细流水 `graph_search --experiment`，`kind: pipeline_search` | 读 `report.json` 与 `<case>/search.json`，按 §4.1 从 `<case>/plan.json` 回放获选程序。计划引用实验的绝对路径。移到其他工作区 时用交付的实验、输入和适配器重新生成，再回放。 |
| 固定 DAG 的 `dag_run --config` | 本例在 `$SEARCH_OUT/row_tile/`。查看 `RANKED.txt` 和 `search_audit.json`。获选 `operator.yaml` 保存参数、有效槽数和 `pipeline.phases`，`dag_optimal.yaml` 保存对应的指令图快照。把获选字段应用到原固定定义的独立副本，保留硬件、buffer、dataflow、必要的派生逻辑，用同一输入和计时口径回放。 |
| 分核 `split_run --config` | 实验 YAML 提供 shape、策略及本次的搜索设置。在 `<输出根>/<实验名>/ranked.yaml` 看排名。第一名可采纳时，`split_plan.rank1.yaml` 的 `split` 保存实际策略，`assignment.rank1.yaml` 记录任务归属。用同一总 shape 重跑并核对分核和耗时。 |
| 物理参数 `graph_search --experiment`，`kind: parameter_search` | 实验选定算子，搜索器读取该算子 `optimize/search.yaml` 的 `mapping_choices`。在 `ranking.json` 按 case 查 `per_case_winner` 和 `per_case_validated_winner`。用获选签名找到排名中对应的行，从其 `report` 文件名取得 `candidate_XXXX` 编号，定位同名目录下的固定定义。 |

行分块示例中，将获选的 `params` 和 `pipeline.phases` 合入独立算子目录 `FIXED_OP` 下的 `definition/operator.yaml`。用普通固定模型入口执行同一 case，`VERIFY_OUT` 指向本次复核的独立输出目录。

```bash
python -m accel_model.app.cli.simulator "$FIXED_OP" --output "$VERIFY_OUT"
```

正式交付时，算子目录保留 `optimize/search.yaml`、实际运行的 `optimize/experiments/*.yaml`、引用的输入，以及可复核的获选固定配置或计划。在 SPEC 记录文件位置、有效参数、case 与覆盖范围，在 README 写出搜索和回放命令。`$OPMODEL_WORKSPACE/` 用于工作副本、临时排名与 trace。

## 5. 用独立语义运行可回放的行归约实验

[行归约实验](../../assets/examples/pipeline-search/experiment.yaml)使用[独立语义](../../assets/examples/pipeline-search/semantic.yaml)计算两矩阵相加后的行和。在固定核映射上比较分片和排程，示例的启动周期及吞吐为合成输入。若实验位于用户模型的 `optimize/experiments/`，可用 `semantic: ../../definition/semantic.yaml` 引用对应语义。

```bash
EXP="$OPMODEL_SKILL_DIR/assets/examples/pipeline-search/experiment.yaml"
OUT="$OPMODEL_WORKSPACE/row-pipeline"
python -m accel_model.app.cli.graph_search --experiment "$EXP" --output "$OUT"
python -m accel_model.app.cli.graph_search --replay-pipeline "$OUT/row_sum/plan.json"
```

读数时先注明 `cost_source` 为合成成本，周期仅适用于该模型。再从 `report.json` 读取整块起点与获选方案周期，从 `row_sum/search.json` 核对 `coverage.attempted`、`coverage.space`、`coverage.exhaustive`、实际策略与逐项结果。检查数值、物理槽、末读者、尾块及回读周期。复制两份 YAML 到用户目录，再将实验的 `budget` 改为 1，用新目录运行，对照覆盖和赢家。回读时保留原实验及输入，计划会据此重建并核验物理程序。

## 6. 安排预算、复评并结束搜索

- **小空间。** 枚举全部合法组合，记录拒绝和等价项。若通过下界剪枝，说明下界对本次目标、共享资源与收尾为何成立。经验判断只用于排列尝试顺序。
- **较大空间。** 先给不同收益机制的合法实现族初评机会，覆盖容量边界、尾块、核数利用率变化点及数据偏斜。看 trace 的关键路径，区分算力饱和、重复 GM 访问、等待槽位、核间失衡与归约收尾。记录下一轮要改的变量、预期收益、新增代价和能推翻假设的观察。
- **同口径复评。** 用代表核或短序列初筛，基线、各族入围者与代表性边界点回到原始完整 case，以相同硬件、成本、缓存、计时后端、核数约束及共享竞争复评。改变 VF 实现、分片或 UB 绑定时重新准备成本。比较 950 的 L1／UB 布局时检查两次的实际读写字节、端口绑定与覆盖缺口，再比较总周期。[VF 预测](vf-source-prediction.md) · [地址与端口](../framework/bank-layout.md)
- **排名与交付。** 保留基线和各候选的身份、有效参数、开销、数值范围、拒绝、未评数、预算和结束原因。快速代理、逐核独立结果、全核共享结果分别排名。多 case 统一方案按同一规则运行全部 case。导出后在独立目录回读原始输入，复核总耗时、输出和选定计划。穷举或有可靠排除证明时可称“声明空间内模型最优”，预算截断时称“已评候选中最佳”。设备性能结论另用设备计时验证。
