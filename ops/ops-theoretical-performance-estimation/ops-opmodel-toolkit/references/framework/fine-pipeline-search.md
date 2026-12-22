# 固定执行图的细阶段流水搜索

Agent 提交执行图、张量精度、逻辑索引和状态版本。公共搜索器从这些信息生成分片、搬运、发射顺序和片上存储，再按完整 case 的仿真周期选择候选。新实验入口为 `kind: pipeline_search`。

## 输入与运行

以 Skill 自带的[行归约实验](../../assets/examples/pipeline-search/experiment.yaml)为例。[语义定义](../../assets/examples/pipeline-search/semantic.yaml)先将两个矩阵逐元素相加，再对每行求和。文件路径相对于实验文件，向量成本采用示例给定的合成参数。

```yaml
kind: pipeline_search
semantic: semantic.yaml
hardware: ascend_960
budget: 12
cost_source: 行归约教程的合成启动周期与每周期处理元素数
vector_costs: {add: [2, 4], sum: [3, 4]}
cases:
  - {name: row_sum, params: {R: 3, C: 17}}
```

```bash
set -eu
mkdir -p "$OPMODEL_WORKSPACE"
WORK=$(mktemp -d "$OPMODEL_WORKSPACE/row-search.XXXXXXXX")
cp "$OPMODEL_SKILL_DIR/assets/examples/pipeline-search/"*.yaml "$WORK/"
EXPERIMENT="$WORK/experiment.yaml"
chmod u+w "$EXPERIMENT"
NEW_OUTPUT="$WORK/baseline"
python -IB -m accel_model.app.cli.graph_search --experiment "$EXPERIMENT" --output "$NEW_OUTPUT"
python -IB -m accel_model.app.cli.graph_search --replay-pipeline "$NEW_OUTPUT/row_sum/plan.json"
```

解释周期时附上实验的 `cost_source`。这里的 `add`、`sum` 使用合成启动周期和吞吐，
回放一致只能确认相同成本下重建出的模型结果。对照整块与获选方案时同时报告数值检查、
尝试数、实际评估数、去重、拒绝和未访问组合。按 `coverage.exhaustive` 判断是否穷举。

已有算子可以用 `operator` 指向算子目录，硬件默认沿用其声明。单组单任务的完整语义模板可直接接入。存在外层循环、多头映射或跨块状态时，在算子目录的 `pipeline_graph.py` 中实现 `build_problem(params, hardware)`，返回 `PipelineProblem`。用 `PipelineGroup.input/op/output` 表达各组完整 SSA、输入绑定和可观察输出，提供独立参考、误差限制和调用成本。相同索引表示同一逻辑坐标。每组中间量可作为 `observations` 接受逐片检验。缺省核映射按组轮转，`core_limit` 选择有效核数。映射在候选间固定。

## 区域、容量与发射

例如 `T = X + Y` 同时供 `sum(T, axis=0)` 和 `cast(T)` 使用。列条带就绪后，其归约可以读取所有行并立即执行。如果加法沿行分片，每一列的归约必须等到覆盖全部输入行的写入完成。类型转换仍可处理现有行。中间值覆盖下一个版本前，两条消费路径都要完成读取。

| 决策 | 当前搜索空间及约束 |
|---|---|
| 细阶段 | 每个候选选一条逻辑轴。矩阵乘沿独立输出轴分片并读取完整 K，候选宽度从 16 开始按二次幂取值，另含整块。向量调用可独立选整块及从 1 开始的二次幂宽度，尾片使用实际长度。逐元素、类型转换、广播、归约、完整状态赋值按各自索引关系回推读区。 |
| 交接 | 生成实际 GM、L1、L0、UB 搬运和 MMAD／VEC 调用。跨引擎交接可独立选择进入 UB 或 L1 的搬运宽度。例如一次 MMAD 的结果可以通过多次 FIX 提交给向量消费者。一次消费可以等待多个生产片，一份产生的区域可被多个消费者读取。分片前后的元素数、实际输入类型和工作量保存在指令中。 |
| 存储 | 按 owner 和物理内存分配，槽按 32 字节对齐。跨越一次连续访问的区域合并；其余窗口可整值保留或循环复用。UB、L1 默认深度独立，跨引擎或多读者中间值可覆盖各自深度。物理地址复用添加末读者到下一代写入的依赖。每个有效 AIC／AIV 的分配须同时满足字节容量，仿真结束检查租约归还。 |
| 发射 | 比较按计算阶段、按条带及按预计可发射时间排序。预取可限于当前矩阵调用或超前一个调用。候选显式的依赖和同引擎同 pipe 程序序进入公共物理后端。 |
| 评分 | 先评整块起点和关键交接组合，随后交错评估可行优胜者附近的调整和剩余候选。每次尝试占用一个预算，物理程序签名相同的候选共享结果。可复现的小空间允许完整穷举。 |

向量公式按一次实际调用收取 `ceil(启动周期 + 工作元素数 / 每周期元素数)`，最少一周期。归约计入输入元素。已有匹配编译制品时，可为该原语提供 `{program, artifact}`，按操作、硬件、精度、实际形状、步长和 UB 地址匹配，制品须为零额外 scratch 的单原语程序。缺失匹配的候选记录为不可评估。算子提供阶段总成本时，分解假设及来源需要写入 `cost_source`。运行时不会从耗时反推语义。

## 用背包安排配置的评分顺序

在已有 `pipeline_search` 实验中设置 `schedule.mode: knapsack`，即可按多选背包次序做完整评分。`configurations` 的第一份配置排在首位。对其余配置，先比较实际向量调用数，再根据 L1、UB 的物理容量和缓冲版本复用收益排序。优先级相同时沿用声明次序。每份可执行配置使用首个发射顺序，安装了 Z3 的环境也走同一路径。

在上面复制的 `$EXPERIMENT` 中替换 `budget` 并加入下面的 `schedule`。设 `NEW_OUTPUT="$WORK/knapsack"`，重新执行两条 Python 命令。每个输入最多评分两次，第一份配置用掉一次，另一次由排序决定。

单组纯向量图的 `widths` 按原语顺序逐个填写。示例中 `[2, 2]` 表示 `add_inputs` 和 `sum_rows` 都沿首轴 `i0` 每片处理两行，最后一片各处理一行。只含一次行归约的模板相应填写 `[2]`。条目数与原语数不符时，搜索会在评分前拒绝配置。

```yaml
budget: 2
schedule:
  mode: knapsack
  configurations:
    - {axis: i0, widths: [2, 2], ub_depth: 1}
    - {axis: i0, widths: [2, 2], ub_depth: 2}
    - {axis: i0, widths: [3, 3], ub_depth: 1}
    - {axis: i0, widths: [3, 3], ub_depth: 2}
```

各例 `search.json` 的 `config_order` 给出配置次序，`rows` 给出实际评分的配置、发射顺序和周期。CLI 和 `report.json` 中的 `winner` 按输入名称给出优胜方案在 `rows` 中从零起算的位置。`ranking.status` 为 `ranked` 时可查看各项优先级。缺少排序所需的物理容量或版本证据时，记录 `fallback` 及原因并按声明次序评分。进入评分的配置在 `choices[].status` 中记录 `baseline`，表示采用原发射顺序。没有可执行顺序的配置记录为 `unmappable`，随后尝试下一份。使用 `--replay-pipeline` 可重放最佳方案。

## 在固定布局上使用 Z3 搜索发射顺序

Z3 由使用者独立安装。需要求解时，先激活运行 opmodel 的 Python 环境，选择适合该平台的 `z3-solver` wheel。将下面的变量设为实际 wheel 的路径即可安装和检查原生求解库。

```bash
python -m pip install --no-index "$Z3_SOLVER_WHEEL"
python -c "import z3; print(z3.get_version_string())"
```

在 `$EXPERIMENT` 中加入下面的 `schedule`。如果已有背包配置，替换整个 `schedule`。设 `NEW_OUTPUT="$WORK/z3"`，重新执行两条 Python 命令。加法和归约都固定每片两行，比较两种 UB 槽深。同一布局的候选共享逻辑工作量、分片、归属、指令成本及物理槽。

```yaml
schedule:
  mode: z3
  timeout_ms: 5000
  max_swaps: 2
  configurations:
    - {axis: i0, widths: [2, 2], ub_depth: 1}
    - {axis: i0, widths: [2, 2], ub_depth: 2}
```

| 方式 | 一个输入上的执行范围 |
|---|---|
| `baseline` | 逐份配置完整评分声明的首个发射顺序。 |
| `knapsack` | 按背包优先级安排配置，对每份配置完整评分声明的首个发射顺序。 [独立背包示例](#用背包安排配置的评分顺序) |
| `exhaustive` | 独立事件队列枚举每个可写回顺序的固定成本，记录最低周期和全部并列顺序。预算足够时对每个顺序做完整评分。 |
| `z3`（配置 `schedule` 后的默认方式） | 每份布局建立整数事件约束，以最后完成时刻最小为目标。每份配置选一个顺序写回执行。 |
| `z3_knapsack` | 保留基线配置在首位，按已有多选背包的容量与版本收益对其余配置排序，然后逐份运行同一个 Z3 求解器。 |

原生物理算子使用 `operator`、`schedule.adapter` 和适配器声明的 `order_parameter`，其取值必须对应真实可物化的顺序变体。每份 `configurations` 配置填写其余策略参数。四层图适配器省略 `order_parameter`，由 lowering 返回的命令锚点构造各物理核的发射程序。四层图和细阶段路径通过 `max_swaps` 选择至多四组同核、同流水的独立相邻命令对。改变分片宽度或槽数属于另一份配置。

固定成本模型读取数据依赖、槽复用和物理流水。原生路径还读取已绑定的部分就绪、源读完、发射间隔、端口及信用约束。细阶段与四层图试点使用整条指令的固定服务时间。整例评分包含各后端实际启用的资源等待和服务成本。每例的 `budget` 按实际调用完整评分的次数计，失败的评分也占一次。每份配置的 `timeout_ms` 覆盖构造 Z3 约束和求解。

各例的 `search.json` 记录发射顺序的选择、配置次序、评分次数、周期和耗时。选择 Z3 求解且缺少求解器时记录 `unavailable`，超时且未取得可复验解、无解或固定成本模型域外时也会记录原因并尝试原顺序。可复验的未证优解标记为 `feasible`。仅 `optimal` 表示所声明有限域的固定成本最优。最终按通过数值验证、资源归还和双后端逐指令时间核对的**整例周期**排名。

优胜者的 `trace.json` 保存物理绑定、事件时间和验收证据。保留实验文件和对应的 case 输出目录，复用上文的 `--replay-pipeline` 重放 `plan.json`。重放会重建已选程序，核对命令顺序、布局签名、指令时间和输出，可在未安装 Z3 的环境执行。

## 验收与读取结果

- `report.json` 给出每例初始整块、预算内最佳整块和优胜者的周期。搜索空间很大时，`coverage.exhaustive` 为假。
- 每例的 `search.json` 包含实际尝试、拒绝原因、等价候选、槽容量、读写工作量和关键时间点。排名使用公共 SimPy，优胜程序另用 Replay 检验全部指令起止时间。
- `plan.json` 保存策略、程序签名、存储和指令。重放入口从原实验和输入重新构造程序，逐项核验指令与存储，再执行数值和周期校验。`trace.json` 保留原始周期时间线，有时钟频率时同时提供可在 Chrome Trace 打开的微秒时间线。
- 每个获评分程序按实际时间线读取及写入物理槽，核验地址、版本和末读者依赖。独立语义解释器或算子给出的参考覆盖全部输出。可观察状态逐片校验。

当前执行范围为具名索引的稠密 ND、固定带宽搬运路径、每组一个 AIC 和一个 AIV lane，以及由完整命令完成触发的交接。多轴联合切分、K 部分和、任意黑盒 VF 内部变换、动态分支、显式异步读完和多 AIV 协同需要相应的区域与成本契约。模型排名的口径和设备测量分别记录。
