# 输出分核与跨核归约搜索

输出块少或尾轮较短时，可以给同一个输出分配多个核。每个核处理归约轴的一段，
向全局工作区发布部分状态。合并程序等到所需字段就绪，再生成最终输出或上一级的输入。
实际用核数反映并行度，方案选择依据同一输入、同一硬件下的完整调用耗时。

| 起点 | 搜索入口 | 适用范围 |
|---|---|---|
| 已声明输出分块、K 轴和 AIV 归约程序 | 分核策略 `hybrid_split_k` | 沿用已有指令，搜索整轮和尾轮的分片数与范围 |
| 有语义、实际数值访问和物理声明的普通 DAG | 原生 `split_k` 发现、[归约结构实验](#原生归约结构实验) | 由独立矩阵累加、稠密轴归约或注册的按键状态生成物理分片及多级合并 |
| 从语义展开的普通逻辑图 | [自动发现](graph-search.md)中的 `split_k` | 二维矩阵收缩的分片、重新放置和汇合，允许继续发现其他联合选择 |

## 显式混合分核

通用分核支持显式启用 `hybrid_split_k`。算子必须声明可加性 K 归约及实际执行程序，
框架不会从任意算子名或已有 `greedy` 策略推断它可拆 K。未声明该能力的算子保持原有行为。

## 任务与数值契约

按 `group_by` 划分独立调用，在调用内按策略的 `order` 排列原始输出 tile。
设原始 tile 数为 T、许可核组池大小为 C。默认 `split_scope: tail` 下，
前 `floor(T/C)*C` 个 tile 为 DP，余下为 SK。整除时该策略全部为 DP。
`split_scope: all` 允许每个输出块都沿 K 切分。`k_splits=1` 始终保留纯 DP，
不生成 workspace 读写或归约指令。
没有显式屏障时，各核按自身依赖继续执行，不插入整轮屏障。

DP 任务完成完整 K 并直接写回。SK 任务按声明的输出子块和 K 区间展开：每个子块的
所有 partial 覆盖相同输出矩形，K 区间互斥且覆盖 `[0,K)`，一个 AIV 归约该子块。
K 分片边界对齐到 `alignment`，最后一片允许短尾；核数或非空 K 对齐块不足时拒绝候选。
原任务必须一一对应独立输出 tile；不能把原来相互依赖的累加步骤当作独立输出。

当前输出几何为二维矩形。框架产生不可变子任务并保留 `split_k_source`、`split_k_tile`、
`split_k_chunk`、`split_k_part`、K 起点与长度、实际 owner、workspace 槽/版本以及归约者。
输出起点和大小字段同步更新为子矩形。`Assignment.expansion_report` 保存源 tile 覆盖；
常规任务覆盖、原子、顺序及许可核检查仍在展开后执行。分核层不依赖 MatMul 名称或 stage 名。

## 声明

在已有 `split.yaml` 的 `task_space` 中声明原始输出 tile，然后增加：

```yaml
hybrid_split_k:
  group_by: []
  tile_key: [m, n]
  k: K
  alignment: k_alignment
  parts: split_k_parts
  workspace_slots: workspace_slots
  output:
    tensor: C
    origin: [task_m, task_n]
    extent: [task_M, task_N]
    chunk: [reduce_rows, reduce_cols]
  reduction:
    program: reduce
    lane: 0
    workspace: partials
    read: read_partial
    accumulate: reduce
    cast: cast
    store: save_reduced
    partial_buffer: partial_ub
```

`origin/extent` 是原 task 的字段名，其余数值项沿用受限表达式。策略中的
`k_splits` 可以覆盖 `parts`。`group_by` 只划分独立调用，不自动插入同步。
原始 task 不得声明 `split_k_*` 中的生成字段或 `_physical_reduction`。
Python `SplitSpec.task_expander(tasks, params, strategy)` 是对应的扩展接口，
返回 `(tuple[Task], report)`；要求子任务 ID 从零连续且不可变。

算子在 `physical_execution` 中明确提供一个处理 DP/partial 的 AIC program，
以及归约 AIV program。AIC 与 AIV 不共享执行单元；同一 AIC 的 DP/partial 使用同一
program 的条件分支。输出子块、K 起点与长度均须投影到真实读写地址和 MMAD shape。
partial 的 `split_k_part` 从 0 递增，归约任务为 -1；`split_k_parts` 是该子块的实际贡献数。

框架生成循环限定的读取锚点：`{instruction: read_partial, loop: {part: i}}`。
算子读取循环应使用 `_part`，物理 loop 名为 `part`。部分和读取、VEC 求和、VEC cast、
最终写回须提供实际数值视图与 `physical_accesses`，缺失、错槽或错误字节范围会被拒绝。

## 归约、存储与同步

既有 `physical_reduction` 可通过 `select` 选择需要归约的输出组；未选中的组不生成归约任务。
`handoff.cast` 可声明求和与写回之间的 VEC 转换。未声明 cast 时保持旧的 FP32 直接写回契约。
混合分核由 `hybrid_split_k` 为每个 SK 子块生成具体贡献集合，两种自动展开声明不能同时使用。

依赖链为：部分和发布/可见 → 通知 → GM→UB → FP32 求和 → cast → UB→GM。
归约绑定核对贡献片、实际 AIC/AIV、区域、操作数顺序、转换类型和消费者。
新增 cast 后，生命周期与数值回放使用同一条求和到 cast、cast 到写回的真实消费边。

`storage.optional: true` 配合非空 `programs` 允许在这些 program 完全不活动时省略分配，
适合纯 DP case 的归约 UB 和 workspace；未知 program 仍拒绝。
参考变体将 workspace 槽表示为同一 GM 分配中的不重叠区域，并使用递增版本复用；
这使动态 GM 地址和数值地址一致，不将非零逻辑槽伪装为地址零。

非零通知使用 `fixed_latency`，SimPy/Replay 共享每跨 engine 依赖的定义，覆盖完成、
源读完和 partial 边界。`cycles` 可引用已加载的成本参数，例如
`{expr: params.notify_cycles}`，解析结果必须为正整数。
此模型不模拟通知端口竞争；等待时间由真实依赖和资源争用产生，不能再整体追加一个同步常数。

## 成本与搜索

固定执行不运行搜索。通用分核搜索的 `strategy.k_splits` 和 `strategy.split_scope` 接受单值或有限列表，
`1` 保留纯 DP 对照。搜索直接把同一份 `Assignment` 交给公共物理编译和全核评价，
不以代表核或标量 `task_cost` 作为最终得分。非法分片记录为拒绝，不丢失合法基线。
导出的 `split_plan.rankN.yaml` 保存选择值，`evaluation.rankN.yaml` 与 `PLAN.md` 保存实际成本。

对含 E 个元素、P 个贡献片的输出子块，workspace 写入与读回各为 `4*P*E` 字节；
求和执行 `(P-1)*E` 个 FP32 加法，cast 执行 E 个转换。算子自行声明真实向量成本，
还须计入 VEC 内部的 UB 读取和写入，不能只给归约取零成本。输入重读、K 短片、启动、FIX、MTE2、MTE3、通知及共享服务
全部进入同一时间线。`t_reduce=0` 表示已在其中计费，不表示归约免费。

结果的 `split_k` 包含 DP/SK 数、原始覆盖、partial/归约任务数、workspace 读写字节、
最终输出字节、加法/cast 元素数和服务周期。完整耗时使用 `total_cycles`；
服务周期可重叠，不能直接相加推导完整耗时。

## 原生归约结构实验

原生构造器读取 `semantic.yaml`、`dag.yaml`、`split.yaml` 和实际任务中的数值地址。
程序名、指令名和算子名都不参与选择归约规则。一个目标程序含一个独立阶段，
每个活动任务执行一条可提取计算及其普通输入搬运和最终写回。要求共享物理服务
`physical_execution.execution.memory_service: shared`。每个数值输入都有唯一复制链，
输出为互不重叠的 ND 区域，保留原有下游对已发布 GM 值的读取。

| 语义操作 | 可切维度 | 部分状态和合并要求 |
|---|---|---|
| `contraction` | 左输入第 1 轴和右输入第 0 轴 | 普通 GM→L1→L0A/B 搬运及独立 MMAD。部分结果和树内中间值使用 FP32，最终输出才做所需转换。显式禁止重结合时拒绝 |
| `sum`、`max` | 已声明归约轴中最外层的一维 | 单输入、FP32 输出。语义需明确 `reduction.reassociate: true`，数值读写和轴声明须匹配 |
| `keyed_reduce` | 源行 | `reassociate: true`、最终输出模式、无初始状态。多个字段按注册规则一起合并，例如 Welford 的计数、均值和离差平方和。字段契约见[分片域与合并程序](#分片域与合并程序) |

在已有 `physical_execution` 的 `metadata` 中给出新增向量指令成本。以下数据仅用于说明字段。
成本来源应与输入类型、分片和硬件匹配。缺少来源或正整数速率时，发现记录给出原因。

```yaml
physical_execution:
  metadata:
    reduction_costs:
      source: 独立示例的向量启动、算术吞吐和片内读写假设
      startup: 2
      elements_per_cycle: 32
      ub_bytes_per_cycle: 128
      alignment: 4
      weights: {sum: 1, max: 1, cast: 1, keyed_reduce: 5}
```

新增 VEC 的周期为启动周期、按操作权重折算的工作量周期和 UB 读写周期之和，
后两项分别向上取整。分片计算按实际输入元素量，合并按额外子节点数乘状态元素量，
类型转换和键生成按输出元素量。缺省权重为 1，缺省 UB 速率为元素速率的四倍字节数。
这是可复核的解析估算，复合状态所需的比较、缩放等成本由相应权重表达。
实际 GM 搬运、通知、槽复用等待、共享服务和 MMAD 由原物理模型计费。

```bash
python "$OPMODEL_SKILL_DIR/scripts/model_opt/auto_partition.py" "$OP_DIR" \
  --mode reduction --reduction-budget 12 --output-dir "$RUN_DIR"
```

输入为已有模型目录，输出使用模型目录外的新目录。Python 入口
`pipeline_search.search_native_reductions(seed, output_dir, budget=12, discovery=...)`
接收 `NativeSeed`。可用 `discovery` 指定 `parts`、`cores`、`slots` 和
`mechanisms`。默认比较固定基线、一个归约目标及其与一次发射或缓冲选择的组合。
只需要归约时传 `dict(mechanisms=['split_k'], max_changes=1)`。
普通 `tune` 沿用参数和分核路径，已声明混合策略且未指定实验时会加入纯 DP、
尾轮及全部切分的合法起点。固定 `evaluate` 不启动结构搜索。

### 分片域与合并程序

原生路径从硬件组数与分核核配额取上界。归约长度为 L、对齐为 A 时，
非空分片数最多为 `ceil(L/A)`。默认 A 为 1。候选包括尾轮补足并行度的估算点、
合法上界、邻近点及几何采样点。例如许可 48 组、剩余 4 个输出，长度和对齐允许时
会试每个输出 12 片。也支持显式有限域。图路径可让多个分片在同一核上分轮执行。
原生路径中，同一输出的各片使用不同核，生成的决策保留 `parts`、`cores`、`order`，
可选 `scope`、`workspace_slots`、`lane` 和 `reducer_offset`。默认按全部输出切分，
存在完整轮和尾轮时还提出仅拆尾轮的候选。

每个分片按原输入字节步长切出实际子视图，末片包含短尾。三种合并均保持片序。
`serial` 按序在一个任务合并全部片，`tree` 两两合并，`grouped` 每组至多四片。
孤立尾片送往更高一层。每个非末级状态都写入版本化 GM 工作区，合并者在自己的 UB
读取所需字段，键归约还生成局部键。每一层都保留真实搬运、计算与依赖。工作区
复用须等该版本的读者完成，实际验证仍由公共物理后端与数值回放执行。

### 报告与适用范围

`summary.json` 记录发现原因、逐项决策与拒绝原因、总耗时、未访问数和实际后端次数。
`rows[].reduction` 包括各物理生产者和归约者的任务数、层数、工作区容量及双向流量、
合并指令耗时与首末输出时刻。`publish_to_read_cycles` 汇总各字段从写完到开始读取的间隔，
包含排队和其他工作，不可当作单独的通知延迟。候选预算含基线，胜出者额外重载复核。
每个完整评价分别运行 Replay 和 SimPy，要求同一执行数值用例通过、两端总周期一致、
每个分片及状态字段恰好贡献一次。按总周期、候选序号排序。只执行了基线时
`verified_splits` 为零，不能据此判断跨核切分的收益。

快照用于在固定参数、硬件和输入上重放物理候选。生成的合并阶段是物理实现细节，
语义操作仍只登记一次。快照不作为可重新实例化的七文件逻辑图模板。
目前单个原生候选只改写一个程序。已有跨程序同步、显式固定或许可归属、
已绑定的归约协议、需重新投影的上游中间输入、非普通布局、带种子的状态、
前缀输出及无法证明的副作用不自动改写。已有分核协议使用对应的显式入口。
留意有限回放和构造预算，超限、数值不符或无实际执行证据的候选不能据此取得覆盖资格。

## 参考和边界

固定硬件与搬运配置，分别记录向量归约、通知和 GM workspace 的成本来源。区域就绪边只约束依赖，L2 命中还需物理身份与缓存模型支持。
需要精确缓存驻留时应另外声明受支持的统一 GM 缓存模型并重新比较全部候选。

当前不自动迁移含非线性状态的归约，不自动转换任意既有 DAG，也不将图搜索中的
`split_k` 研究候选等同于原生混合策略。声明的固定/许可 owner 仍严格校验；
不能完成合法分配时拒绝，当前不回溯搜索其他许可核组合。
