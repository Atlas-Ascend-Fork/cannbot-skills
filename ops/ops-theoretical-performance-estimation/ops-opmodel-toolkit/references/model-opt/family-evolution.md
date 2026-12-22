# 实现族自进化操作指南

agent 可以在首次评分前从公式或已有任务图提出新实现。对每份可行任务结构及其等价 VF 写法，先绑定合法映射并安排初评，再根据执行证据决定继续搜索物理方案，还是改写计算和依赖、派生新的任务图。显式固定模板时，只在用户开放的范围内迭代。

以下用一个中间值 `X` 有两个消费者的例子贯穿流程。初始结构 `whole` 完整生成 `X` 后交付。`streamed` 是一个待验证的子族设想，按消费者可独立读取的块交付。`joint_design.whole:adapter` 和 `joint_design.streamed:adapter` 代表调用方准备的两个独立 Python 模块及各自的工厂。示例里的维度、成本和预算都应换成本次任务的取值。

配置按读取它的命令组织。持久配置放在调用方的实验目录，`session.json`、报告和原始 trace 由实际运行产生。

| 相对于 `optimize/experiments/family-evolution/` 的文件 | 谁使用它 |
|---|---|
| `contract.yaml`、`score-options.yaml` | 各族共用。`init` 读取前者冻结输入和目标，`register-policy --options` 读取后者绑定评分成本。 |
| `whole/hypothesis.yaml`、`whole/baseline.yaml`、`whole/mapping-search.yaml` | 第一个族依次传给 `propose`、`register-policy`、`search-policy`。派生子族时在 `streamed/` 写同名文件。 |
| `入围族/pipeline.yaml` | 作为流水实验模板。第五步从会话取回入围映射，生成交给 `graph_search --experiment` 的实参文件。 |

## 第一步　冻结比较条件和总预算

从真实接口列出所有输出和状态、舍入边界、全部必测输入、硬件、成本来源及计时范围。保存共同生产对照或首个正确的可运行方案。每个族的空决策基线还用于核验其适配器。**跨族排名使用共同对照和同一批输入**，需要保留各输入的原始整例耗时。

按[比较契约](../agent-dag-opt.md#从比较契约开始)核实每族的语义等价依据和图差异，合并重复提案。预留入围映射的流水搜索和整例复评额度，再给各可行族初评，按整例结果和剩余风险分配后续调用。例如总额为 24 次完整模型调用，可给首轮和候选子族各 8 次，给两个输入的流水各 3 次，再留 2 次逐输入复核。族较多时按实际数量重分，记录尚未获评的族。agent 汇总各会话、流水和回放的实际消耗，包括失败及中断的已付费调用。生成次数、构造次数和墙钟分别记录。跨任务评估提案方法时也记录 agent 的调用数和 token。

把各族共用的 `contract.yaml` 放在调用方的 `optimize/experiments/family-evolution/`。本例约定块宽为 4，`width` 为适配器的真实输入名，两个输入分别检查整块和尾块。下列目标按权重最小化整例周期比，各输入最多允许回退 5%。任务有自己的目标时使用其 provider 和约束。[多输入目标与会话契约](../framework/multi-case-search.md)

```yaml
name: shared_value_search
requirements:
  semantic: 两个消费者均读取同一逻辑值 X，输出和状态写域与独立参考一致
  numerical: 按约定精度校验全部输出、尾块和可观察状态
cases:
  - {name: aligned, params: {width: 8}, group: all, weight: 1}
  - {name: tail, params: {width: 7}, group: all, weight: 1}
objective:
  metric: weighted_geomean_ratio
  target: {backend: model, scope: whole_graph, unit: cycles}
  constraints: {all: 1.05}
budget: {case_attempts: 8}
```

`case_attempts` 限制**一个会话**的实际评分调用。上述两份会话各用这一份契约，总额由 agent 在实验记录中相加。示例的 5% 上限相对于各族会话内的基线。如果业务上限以生产实现为参照，应把共同参照绑定到目标，避免用各族起点的比值提前剪掉候选。`requirements` 记录要验证的语义和精度，实际数值参考、输入、硬件和成本由适配器及其依赖绑定。

## 第二步　把首代实现族写成可执行的配置

### 从任务图提出新实现

已有实现的 `TaskGraph` 本身就是提案入口。先沿输出和最终状态回溯，读出每个任务消费的逻辑值、区域和版本，区分输入值形成的数据依赖、`after` 声明的显式顺序，以及控制或状态约束。agent 此时就可以提出计算分解、融合、重算或改变就绪粒度的假设。算子语义与独立数值参考用于核对等价性，随后通过映射和执行检验性能。[四层图的关系](../framework/graph-search.md)

| 单独看哪张图 | 双消费者例子中可以提出什么 | 交给下一步的依据 |
|---|---|---|
| 任务图描述计算与逻辑依赖 | `X` 有两个区域。读者 `R0`、`S0` 的输入只引用 `X0`，显式前序却要等 `X0`、`X1` 都生成。检查别名、归约、状态和副作用后，如果跨区域等待确实只是原实现选择，可提出让两个读者在 `X0` 就绪后启动，另一块同理。 | 给出父图和候选图改变的边、保留的读写域与数值顺序。在整块和尾块输入上验证各读者仍取得正确版本。 |
| 映射图描述给定任务如何使用硬件 | 保持同一个输入的全部任务和依赖，分别尝试改变 `X0` 生产者的核归属、中间值驻留、搬运路线或槽，核对两位读者的实际访问及末读释放。 | 每个 `MappedGraph` 通过 `task_signature` 绑定自己的任务图。为新结构重建合法映射，可继承能在新图上验证的物理选择。 |

分类看实际构造。分片若生成新的生产或消费任务、改变读写域或前序，应记录任务图差异。若仅给既有任务绑定物理分片或 owner，则记录映射差异。两层同时变化时分别写明。一个适配器可能生成多张任务图，同一设计也可能随输入形状生成不同的图。

在输入域上比较两种构图规则时，先固定共有的语义、舍入位置和状态写域。用稳定族标识记录改变的节点、边、物化点及其成立条件。尾片使节点数改变时，沿用产生这些节点的族。各族允许重叠。把核波次、逐 owner 容量和临界尾块转成验证点，再留出独立形状检验冻结规则。[输入域与跨族分派](../framework/multi-case-search.md)

### 选择实现族并准备配置

**agent 决定族从哪里来。** 初始清单写下本轮要验证的结构，后续轮次可以随搜索结果增加、合并或重开方向。固定的是任务的语义、数值边界、目标硬件、对照口径、总预算和用户明确指定的范围。其余设计由 agent 推导，包括计算分解、融合边界、中间值的物化或重算、归约与状态流转、生产者与消费者的组织方式。这些例子只用来说明什么样的差异值得建模。

| 可选的提案方式 | 如何让提案进入实验 |
|---|---|
| 从语义或已有任务图独立提案 | 在任一轮从公式、具体任务节点及依赖或硬件条件推导新结构。`evidence` 可写图的来源、有关的节点和边、成立条件及最小反证实验。已有实测和父族 ID 都是有来源时才填写。 |
| 继承或重组已有族 | 可以只继承父族中一项有效机制，也可以把一个族的计算分解与另一族的交接方式组合。分别记录来源、共同资源和可能抵消收益的地方，重新验证组合后的完整实现。 |
| 保留有价值的中间方向 | 暂时较慢的族仍可能提供其他族缺少的布局或等价 VF。说明哪项额外改动可能使它生效，以及用多少剩余预算能区分这种解释。初评以后保留、追加或停止，都给出依据。 |

把当前适配器的能力用作**实验分流**。可表达的提案直接实评。新计算或依赖需要另一种表达时，优先使用已有的其他入口或在授权范围内补算子本地模型。仍有缺口就保存提案、所缺能力和重新验证的条件。配置描述这一次实际运行的族，新的想法可以另行登记。预算分配由 agent 在覆盖已提出的可行族、深入有希望的方向、尝试独立新方向之间权衡，示例的族数和代数都可调整。

同一份实验目录中建 `whole/` 保存本族配置。先确认当前 Python 能导入工厂，它返回 `PolicyAdapter`，`inputs` 与每个 case 的 `params` 键一致。普通四层图的自动适配器通过 `seed(params)` 为各输入构造基线图、映射和数值依据。省略 `discovery` 或其中的 `mechanisms` 即开放框架支持的适用机制。明确冻结的维度按实际约束限定。[适配器与默认映射搜索](../framework/multi-case-search.md)

**`whole/hypothesis.yaml` 指导首轮要检验什么。** `semantic_basis` 解释为何等价，`expected_gain` 指出预期改变的物理量，`failure_signal` 给出什么结果会推翻判断。登记假设后仍要实际构造和评分。

```yaml
family: 整块生成后交付给两个消费者
semantic_basis: 完整计算 X，两个消费者各自读取规定的元素和版本
evidence: 基线任务图中每个读者只消费本区的 X，显式前序要求两区均就绪。首轮在该结构上检验搬运对整例耗时的影响
expected_gain: 选择允许的驻留和搬运路径，减少重复读取并缩短整例周期
added_cost: 片上活跃容量增加，慢消费者可能推迟槽释放
applicability: 两个消费者的读域和最后使用点均可确定
failure_signal: 搬运量已下降，但首个消费者启动和完整输出完成时间均未提前
```

**`whole/baseline.yaml` 确定从哪个可执行实现出发。** 同一个普通图适配器使用空决策和空分支作映射基线。手工参数域按自己的声明填写完整合法默认值，原生 DAG 和条件规则走匹配的有界搜索入口。[规则表示与接入](../framework/multi-case-search.md)

```yaml
adapter: joint_design.whole:adapter
defaults: {}
branches: []
```

**`whole/mapping-search.yaml` 决定搜索哪一族及最多花多少。** `hypothesis` 必须等于稍后 `propose --id` 使用的 ID。普通图在默认入口上先探索可表达的实现配置，再在固定配置内进化映射。沿用原搜索 YAML 接口，无需另设族进化开关。这里的文件传给 `search-policy --spec`，算子自己的 `optimize/search.yaml` 则由其固定 DAG 搜索入口读取。

```yaml
space: {adapter: joint_design.whole:adapter}
hypothesis: whole
budget:
  generated: 24
  construction_attempts: 32
  model_calls: 8
  wall_seconds: 180
```

上面四项依次限制提案、逐输入构造尝试、未命中缓存的完整模型调用和运行墙钟。两个必测输入各评分一次就已花掉两次调用，基线也计费。默认一个 worker、种子 0，搜索继承登记基线的评分选项。

**`score-options.yaml` 放在实验目录顶层，供使用同一评分选项的族共用。** 下面的 `add`、`mul` 数值仅为合成算例的显式成本。实际任务按已绑定的 VF 预测制品或有来源的成本填写。等价 VF 的分片或实现改变时，沿用相同计时口径，绑定各写法自己的预测制品，必要时让 `--options` 指向该族的成本文件。基线已适用默认评分选项时可写 `{}`。

```yaml
vector_costs:
  - [add, 1]
  - [mul, 1]
```

## 第三步　运行族内搜索并检查实际覆盖

在用户项目内使用同一 Bash 环境。把 `OP_DIR` 设为本次准备好的算子目录绝对路径。本例假设 `joint_design` 包位于该目录下。配置保存在算子实验目录，每一轮输出进入工作区中的新目录。

```bash
set -e
: "${OP_DIR:?请先设置本次算子目录的绝对路径}"
RUN=$(mktemp -d "$OPMODEL_WORKSPACE/family-evolution.XXXXXXXX")
export TMPDIR="$RUN" TMP="$RUN" TEMP="$RUN"
# 仅当示例中的用户适配器未安装时，在当前会话内引入该可信算子目录。
export PYTHONPATH="$OP_DIR${PYTHONPATH:+:$PYTHONPATH}"
CFG="$OP_DIR/optimize/experiments/family-evolution"

agent_search() {
    python -m accel_model.app.cli.agent_search "$@"
}
start_family() {
    local family_id="$1"
    local files="$CFG/$family_id" session_dir="$RUN/$family_id"
    agent_search init --spec "$CFG/contract.yaml" --output "$session_dir" > /dev/null
    agent_search propose --session "$session_dir" --id "$family_id" \
        --spec "$files/hypothesis.yaml" > /dev/null
    agent_search register-policy --session "$session_dir" --id base --baseline \
        --spec "$files/baseline.yaml" --options "$CFG/score-options.yaml" > /dev/null
}

start_family whole
```

此时基线已按输入构造，可以先读任务图再作结构提案。下例从普通四层图基线的每份 checkpoint 读取任务与逻辑区域。手上已有 `TaskGraph` 对象时，可以直接从 `graph.values` 和 `graph.tasks` 开始。大图按假设涉及的生产者和读者选取子图，同时核对跨边界的状态和读写关系。

```bash
python - "$RUN/whole" <<'PY'
import json
import sys
from pathlib import Path

from accel_model.optimize.graph.global_search.controller import load_candidate_checkpoint

root = Path(sys.argv[1])
session = json.loads((root / "session.json").read_text())
base = session["candidates"][session["baselines"]["policy"]]
for case in session["contract"]["cases"]:
    state, _ = load_candidate_checkpoint(root / base["snapshot"] / (case["name"] + ".json"))
    graph = state.graph
    print(case["name"], graph.signature(), "输出", graph.outputs, "最终状态", graph.final_states)
    if graph.control_flow is not None:
        print("控制流", graph.control_flow)
    values = {v.name: v for v in graph.values}
    for task in graph.tasks:
        reads = []
        for name in task.inputs:
            value = values[name]
            reads.append((name, value.producer, value.region.origin, value.region.extent))
        print(task.name, task.operation, "读取", reads, "产生", task.outputs, "显式前序", task.after)
PY
```

已有可执行结构后，用同一批输入搜索其映射。在同一 Bash 进程继续执行。

```bash
agent_search search-policy --session "$RUN/whole" --id map1 \
    --spec "$CFG/whole/mapping-search.yaml" --max-steps 5 > "$RUN/whole-checkpoint.json"
agent_search search-policy --session "$RUN/whole" --id map1 > "$RUN/whole-search.json"
agent_search status --session "$RUN/whole" > "$RUN/whole-status.json"
```

`init` 冻结契约，`propose` 登记可证伪的假设，`register-policy` 固定基线及评分选项。`search-policy` 才实际生成、构造和评价候选。示例先做五个协调步骤并保存检查点，随后用相同 run ID 接续。直接跑完时首条搜索省略 `--max-steps` 即可。进程异常退出后，确认旧写入者已经结束，再以相同会话和 run ID 加 `--recover`。恢复沿用已冻结的预算和配置。[计费与恢复](../framework/multi-case-search.md)

| 从哪里读 | agent 要核对什么 |
|---|---|
| `whole-search.json` 的 `counts`、`coverage`、`stop_reason` | 核对实际调用数、命中缓存数，哪些维度已发现、已尝试、已在全部输入上评分。区分没有适用位置、构造拒绝、评分失败和预算截断。 |
| `whole-status.json` 的 `policy_matrix`、`model_numeric_ranking`、`policy_excluded` | 查看同一策略在每个 case 的周期、数值证据和排除原因。模型探索、完整模型资格和设备交付分别使用相应排名。 |
| `whole/session.json` 的 `evaluations` 和各评价的 `artifact` | 取真实评价 ID、候选 ID、case 与周期。普通图的 `trace_summary.mapping` 给出 `task_signature`、`mapped_signature` 和 `executable_signature`。展开 `values` 核对各读者、驻留和每跳搬运，从执行时间线检查逻辑等待是否暴露在关键路径上。原生 DAG 按其实际可得的指令和绑定证据复核。 |
| `whole/REPORT.md` | 查看每个假设关联的运行、预算和获选映射的父代、执行签名及物理差异。族间派生关系由 agent 另在假设和实验记录中关联。 |

## 第四步　用一项可以证伪的观察决定下一步

先比较满足同一数值和工作量要求的父候选与变体。比如搬运量下降但整例耗时持平，要查两个消费者各自需要哪一部分 `X`、何时就绪和发射、最后一条输出何时完成。等待区间可能相互重叠，依据生产与消费事件判断暴露时间。仅有聚合计数时，保留待验证解释。

| 实际判断 | 采取的动作 | 本轮应留下什么 |
|---|---|---|
| 同一输入的任务图保持一致，变化在核、存储、路线或发射程序 | 固定任务结构做映射或流水对照。根据覆盖和剩余预算决定是否追加。 | 任务图签名、改变的物理决策、映射与执行签名及整例差异。 |
| 提案改变计算边界、逻辑读写、状态更新、消费者就绪条件或 VF 任务 | 作为结构候选核对父图与新图。已有适配器能生成时直接在其中验证，否则用匹配的适配器登记子族。对新结构验证数值与尾块，并搜索其合法映射。 | 独立提案依据或父任务图、实际节点与边的差异、各图绑定的映射、额外成本和反证条件。 |
| 其他族已覆盖同一实现，或出现数值反例、后端缺口、预算耗尽 | 合并重复方向或暂停本族，记录恢复条件。对新颖但证据不足的族可保留初评机会。 | 等价依据、最小反例或未评分范围，及实际花费。 |

例如，若 `whole` 的多种映射都显示相同的整块就绪等待，回到任务图检查哪些边确实需要所有区域。若前面已从读域提出 `streamed`，此时用事件时间检验按块启动是否真正提前了最终输出。另一种方向是让消费者局部重算廉价的 `X`，把重复计算、舍入和新增输入读取纳入整例评价。

**把评分反馈连到原假设。** 有运行结果后，下列命令列出父会话的评价和原始工件位置。找到对应的对照和变体，将 `PARENT_EVAL` 设为支持判断的实际评价 ID，`OBSERVATION` 写入观测到的差异及反证条件。可以在 `--evaluations` 后追加同会话的其他 ID。

```bash
python - "$RUN/whole/session.json" <<'PY'
import json
import sys
from pathlib import Path

for row in json.loads(Path(sys.argv[1]).read_text())["evaluations"]:
    print(row["id"], row["candidate"], row["case"], row["status"],
          row.get("cycles"), row.get("artifact"), row.get("reason", ""))
PY
```

```bash
agent_search note --session "$RUN/whole" --target whole \
    --evaluations "$PARENT_EVAL" --conclusion "$OBSERVATION"
```

若确需新适配器，在获准的算子建模范围内新增模块 `joint_design.streamed:adapter`。父会话按适配器模块和依赖的内容核验身份，原版本要能重新导入。准备 `streamed/` 下同名的三份文件。基线和搜索的 `adapter` 都改为子族工厂，搜索的 `hypothesis` 改为 `streamed`。下面是可以在父图评分前登记的 `hypothesis.yaml`。填入该输入实际的任务图签名、读者和跨区前序，已有评分时再追加评价 ID 和原始工件引用。

```yaml
family: 按块交付给两个消费者
semantic_basis: 读者只消费已就绪的区域，保持各区域的精度、状态和最后读取顺序
evidence: "父会话 whole，候选 base，输入 {case}，任务图 {task_signature}。读者 {任务名} 只读取本区域的 X，但其显式前序还包含 {另一区域的生产者}"
expected_gain: 首个读者在剩余块生成时启动，缩短首个输出等待
added_cost: 逐块同步、尾块处理和版本管理
applicability: 两个读者的分块读域可证明，输入边界和剩余容量已绑定
failure_signal: 就绪提前但整例持平或变慢，或尾块输出、状态、槽回收不符合契约
```

```bash
start_family streamed
agent_search search-policy --session "$RUN/streamed" --id map1 \
    --spec "$CFG/streamed/mapping-search.yaml" > "$RUN/streamed-search.json"
agent_search status --session "$RUN/streamed" > "$RUN/streamed-status.json"
```

每个普通图适配器使用自己的空决策基线，所以更换适配器时创建新的族会话。`note --evaluations` 校验本会话内的 ID。跨会话的父子关系用“会话位置、假设、运行、候选、评价 ID”写入子族 `evidence` 和可保存的实验记录。`propose` 提交上述七个字段，族谱、规则版本及全局预算账目由 agent 维护在记录中。

暂停某个方向时，用 `agent_search defer --session "$RUN/whole" --target whole --reason "$REASON"` 标记对应假设，`REASON` 写最小反例或尚缺的证据。有了满足重启条件的新证据，用相同参数调用 `agent_search retain` 记录理由，再由 agent 发起实验。发起前核对各族 `counts.model_calls` 和剩余总预算。

## 第五步　按共同目标选映射，交给流水并逐输入回放

对同一输入，先在每份任务图内比较基线映射与候选映射。比较两种任务结构的潜力时，给两者相同的映射搜索预算，比较各自找到的最佳合格方案。实际寻优若向个别族追加了预算，最终仍按共同目标选方案，同时列出各族实际消耗。若要单独归因于某项任务改写，可在父图和子图上分别重建物理条件可比的映射，再核对节点、依赖及执行时间。两张图需要不同的物理安排时，报告任务结构与映射组合的收益。图签名用于追溯身份，改写内容和性能收益分别查看实际差异与整例评分。

先从各族的跨输入排名选出入围候选，再用原始整例周期和同一共同对照核算目标。比如同一输入上甲族从 100 降到 90 周期，乙族从 140 降到 100 周期，应比较 90 和 100。单独比较各自相对起点的降幅会改变结论。多输入沿用冻结的权重、分组约束和分派规则。

以下是普通四层图、无条件策略的固定布局交接示例。在入围族下保存流水模板 `pipeline.yaml`，下面以 `whole/pipeline.yaml` 为例。`operator` 相对于该 YAML 指向本次算子目录。模板中的 `{}` 表示该族的空决策基线，执行前用后面的命令写入入围候选的全部映射决策。`cases` 保留相同输入，此入口接收 `name` 和 `params`。本例沿用适配器绑定的具名成本，须与映射评分一致。条件分派、场景输入或特殊评分选项需要使用能复现原绑定的入口。[固定布局调度及支持范围](../framework/fine-pipeline-search.md)

```yaml
kind: pipeline_search
operator: ../../../..
cases:
  - {name: aligned, params: {width: 8}}
  - {name: tail, params: {width: 7}}
budget: 3
schedule:
  adapter: joint_design.whole:adapter
  configurations: [{}]
  mode: exhaustive
  max_swaps: 2
```

`budget: 3` 是**每个输入**的完整流水评分上限。`schedule.mode` 选择固定物理布局上的命令重排方法，属于流水实验。第零个顺序保留原命令发射顺序。含显式发射门或控制协议的映射可能在此入口标为 `unmappable`，应保留拒绝原因并继续复核可表达的入围方案。

下段以入围族内模型数值排名第一的无分支方案为例。设 `FINAL_FAMILY` 为前面按共同目标选定的族名。也可把 `CANDIDATE_ID` 设为该族有效排名中的另一项，例如选择可继续做流水的同分方案。一次交接多个候选时，把各项的完整决策逐一写入 `configurations`，并为新增评分留出预算。

```bash
FINAL_FAMILY=whole
python - "$CFG/$FINAL_FAMILY/pipeline.yaml" "$RUN" "$FINAL_FAMILY" "${CANDIDATE_ID:-}" <<'PY'
import json
import sys
from pathlib import Path

import yaml

template, output = map(Path, sys.argv[1:3])
family = sys.argv[3]
status = json.loads((output / f"{family}-status.json").read_text())
session = json.loads((output / family / "session.json").read_text())
ranking = status["model_numeric_ranking"]
if not ranking:
    raise SystemExit("该族尚无入围映射，请查看 policy_excluded")
candidate = ranking[0]["candidate"]
if sys.argv[4]:
    candidate = sys.argv[4]
    if candidate not in {row["candidate"] for row in ranking}:
        raise SystemExit("指定映射尚未通过该族的完整输入排名")
record = session["candidates"][candidate]
policy, options = record["policy"], record["options"]
spec = yaml.safe_load(template.read_text())
if policy.get("branches") != [] or policy["adapter"] != spec["schedule"]["adapter"]:
    raise SystemExit("请核对无分支策略和该族绑定的适配器")
if options["vf_multiplier"] != 1 or options["vector_elements_per_cycle"] != 64:
    raise SystemExit("当前固定布局入口无法传递这组自定义向量评分选项")
if options["vector_costs"]:
    spec["vector_costs"] = dict(options["vector_costs"])
cases = session["contract"]["cases"]
if any("scenario" in c for c in cases) or spec["cases"] != [
    {"name": c["name"], "params": c["params"]} for c in cases
]:
    raise SystemExit("流水模板须覆盖同一批输入并复现原场景")
spec["operator"] = str((template.parent / spec["operator"]).resolve())
spec["schedule"]["configurations"] = [policy["defaults"]]
path = output / f"{family}-pipeline.yaml"
path.write_text(yaml.safe_dump(spec, sort_keys=False, allow_unicode=True))
print(f"入围映射 {family}/{candidate}，流水配置 {path}")
PY

python -m accel_model.app.cli.graph_search --experiment "$RUN/$FINAL_FAMILY-pipeline.yaml" \
    --output "$RUN/$FINAL_FAMILY-pipeline"
python - "$RUN/$FINAL_FAMILY-pipeline/report.json" <<'PY'
import json
import sys
from pathlib import Path

report = json.loads(Path(sys.argv[1]).read_text())
missing = [row["case"] for row in report["ranking"] if not row["passed"]]
if missing:
    raise SystemExit(f"这些输入尚无可回放计划 {missing}，请从各自的 search.json 查拒绝原因")
PY
python -m accel_model.app.cli.graph_search --replay-pipeline "$RUN/$FINAL_FAMILY-pipeline/aligned/plan.json"
python -m accel_model.app.cli.graph_search --replay-pipeline "$RUN/$FINAL_FAMILY-pipeline/tail/plan.json"
```

有输入缺计划时保留原报告，换可表达的入围候选后使用新的流水输出目录。完成回放后比较 `plan.json` 与 `trace.json` 中的映射决策、每跳源和目的、owner、槽及命令。相同配置第零个顺序应复现映射阶段的执行签名和整例周期，有差异时先查硬件、评分选项和输入绑定。再核对获选发射顺序的逐指令时间、输出及完整周期。逐输入赢家需要落实为同一策略或获准的实际分派才能交付。设备收益另取同口径设备证据。

## 第六步　把可复验的经验交给下一轮

在算子实验报告中写下 **适用的物理条件、父子族、实际修改、支持或反驳它的评价、下一次怎样验证**。同时保留候选和提案规则各自的版本。例如原规则“读者等待时尝试分块”遇到必须读完整归约结果的反例，可修订为“先确认读域能按块消费，再检查等待是否暴露在关键路径上”。下一轮 agent 读取这项规则及反例，并记录它实际影响了哪次提案。单个算子上有收益时，经验先保留其适用范围。

要判断提案方法本身是否进步，让当前流程、固定提案规则的父子族搜索、使用新版提案规则的父子族搜索，从相同初始族和冷评分缓存开始。冻结开发任务形成的规则，在未用于修订的算子族上比较。各组使用相同的族内搜索器、模型调用上限、LLM token 和墙钟上限。分别报告同预算最佳合格整例周期、首次达到同一目标所用调用数及逐算子退化，把形成规则的成本单列。等预算验证及跨任务经验
