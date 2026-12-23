# 指定方案的条件估时

给定 Cube 实现、分核、VF、流水或事件图后，可用本页脚本对该候选估时。报告时标明所固定的条件、部分下界、参考耗时与未计价项。候选排序仍需同口径的整例复评。[模型内评估与优化](../perf-eval.md) · [与方案无关的理论下界](theory.md)

已有物理模型需要检查分核或共享 HBM 竞争时，转到[物理分核与证据检查](../model-opt/load-balance.md#声明式物理模型的自动接入)。
本页候选窗口可帮助定位瓶颈，整例结论需结合实际任务归属与共享服务的执行结果。

## 输入和调用

这个 FA 例子取 BF16 的 Q、K、V、O，分数、分母和分子累加使用 FP32。指数权重在 PV 前舍入为 BF16，最终输出在归一化后舍入。工作量验证覆盖完整稠密输入和两次标准收缩。对指定在线逐块舍入的 case，保留原公式中的舍入位置，逐位数值等价性需另行验证。

```yaml
hardware: ascend_950PR
inputs:
  Q: {shape: [1, 8, 1024, 128], dtype: bf16, location: HBM}
  K: {shape: [1, 8, 1024, 128], dtype: bf16, location: HBM}
  V: {shape: [1, 8, 1024, 128], dtype: bf16, location: HBM}
outputs:
  O: {shape: [1, 8, 1024, 128], dtype: bf16, location: HBM}
formula: |
  S = einsum("bhqd,bhkd->bhqk", Q, K) / sqrt(128)
  E = exp(S - max(S, axis=-1, keepdims=True))
  U = einsum("bhqk,bhkd->bhqd", cast(E, "bf16"), V)
  O = cast(U / sum(E, axis=-1, keepdims=True), "bf16")
```

```bash
python -IB "$OPMODEL_SKILL_DIR/scripts/candidate_timing/estimate.py" --bound-only case.yaml
```

命令默认执行 `--bound-only`。省略文件参数或传入 `-` 时从标准输入读取。首轮可省略公式，此时先给已声明的独立输出提交下界。公式也可写成 `Q @ transpose(K)`。`transpose` 只交换最后两轴。把自然语言或 LaTeX 翻译为公式时，保留实际的归约轴、精度和输出边界。

- `formula` 使用按依赖顺序的赋值，张量名只定义一次。支持数值常量、四则运算、逐元素广播、`exp(x)`、常数 `sqrt(x)`、`cast(x, "dtype")`、`sum/max(x, axis, keepdims=True)` 和 `softmax(x, axis)`。单轴归约支持负轴，默认最后一轴。
- `@` 和 `matmul(a, b)` 支持末两轴矩阵乘及前置批轴广播。`einsum("bhqd,bhkd->bhqk", Q, K)` 这类两输入、单归约轴、每侧一自由轴的稠密缩并可直接计数。矩阵乘支持 BF16、FP16、FP32 输入，结果按 FP32 表达。每头的标准 MAC 计数复用 `ContractionSpec`，向量形状复用 `infer_program`。
- 每个边界张量提供 `shape`、`dtype` 和 `location`。默认同名引用共享数据，不同名使用独立连续存储。已知输入别名可用共同的 `allocation` 和各自的 `offset_bytes` 声明，按字节区间并集计费。完全相同的输入视图在 `required_inputs` 中共用一个代表名。输出声明表示必须提交到给定位置。原地复用或允许输出成为输入的视图时，需要另外证明写回量。
- 输入 `HBM` 表示冷读，输出 `HBM` 表示计时终点包括 HBM 提交。已驻留 L2 的输入写 `L2`。只知道 `GM` 时保留层级未知。已知片上位置可用硬件表中的名称。确定片上容量、跨层路线或归属之前，报告其边界字节量。
- 输入域是给定稠密数学计算在一般输入上的全域访问。如果允许任意等价变换，先化简可消去的输入。无法证明全域读取时，可直接取只依赖输出提交的 `output_commit_lower_bound_cycles`。依赖索引值、掩码或未支持操作的输出保留写回项，输入读量留待访问规则确定。错误的 shape、未定义的张量及不支持的硬件字段需要修正后再评估。

## 候选条件与结果

本工具的 `analysis` 为 `candidate_timing`。读 `lower_bound_us`、`lower_bound_cycles` 和 `scope` 时同时记录指定的稠密公式、资源及排程假设。单个明确候选给出该分核或事件图的条件下界，同时保留 `formula_lower_bound_cycles`。多个备选分别报告，首行给这些备选共用的稠密公式约束。缺少 VF、搬运路径或首尾证据时，先报已计项；仅能证明零周期时，列出得到正下界所缺的字节、费率或必要计算量。

- **稳态**。Cube 取 MTE2_AIC、MTE1、M（MMAD）、FIX（FIXPIPE）的最大值。Vector 取 MTE2_AIV、MTE3 的最大值，VEC 计算标为暂未计价。每项先在同一物理核或 AIV 上累计，再取最重实例。第一个独立下界可用全设备平均工作量；已知最小合法工作块时，按商余数均分并计入末块。如果显式绑定了 owners、路线或重复搬运，结果以这些条件为限。
- **带宽**。冷 HBM 从计时起点读入，输出按约定终点提交。Cube 与 Vector 的 HBM 读字节全卡合计，写字节另计。两个方向独立，稳态取两组时间、全卡读时间、全卡写时间的最大值。核组自身有已知读写归属时也列各自带宽下界。端口和 HBM 服务同一笔 DMA 时取最大值。必经的中间 GM 写出与重读按实际方向各计一次，纯片上 MTE1、FIX 和 MTE3 搬运仅计对应端口。
- **参数来源**。默认读所选硬件 YAML 的 `shared_services.HBM.bandwidth`、`write_bandwidth`（B/模型周期）和 `clock_ghz`。如需采用平台标称带宽，在 case 顶层填 `platform_ini` 的路径，选择与目标 SKU 匹配、`[SoCInfo] memory_bandwidth` 单位为十进制 GB/s 的表。每向 B/周期等于 GB/s 除以 GHz。报告 `hbm.source` 记录实际来源，读写独立是本次理论假设。[硬件拓扑](../hardware.md)
- **首尾**。只使用数学或算法要求的前驱、首批最早可消费单元和末批必交输出；同一实例的服务与该实例两端的暴露时间配对。稳定段假定具有足够并行块、核组、在途请求和缓冲，生产和消费均能跟上瓶颈。已知的标量发射或核间通知可作为独立的必经延迟。VEC 节点在首尾继续传递就绪关系，首轮跳过 devf。分核产生同一输出的部分结果时才单列规约汇集；独立输出仍可露出普通搬出。

上例用其 YAML 的 HBM 费率，读取 6 MiB、写回 2 MiB。读写独立的 Roofline 为 **6,489 周期**。加 `--assume-cube` 确认两次标准稠密收缩均走 Cube 后，整机 MAC 下界为 **16,384 周期**。旧的读写共享口径在 `--detailed` 中给出 **8,651 周期**。各结果随带宽表、精度和输出边界报告。

### 用必经首尾收紧

在 `finite.events` 中填最小可消费块的必经服务，在 `commits` 中覆盖每个输出的全部提交。可直接提供稀疏算子的已知访问事件。首轮支持与下文相同的 `after`、`release`、物理核归属及 `service_cycles`。冷 DMA 在一个事件内给出本地 `route`、端口工作量和 `hbm_bytes`，例如 `{id: read, route: [GM, UB], bytes: 1024, hbm_bytes: 1024}`。两项从相同的就绪时刻开始，后继等待二者完成。若使用独立 HBM 事件表达同一笔 DMA，用共同前驱与完成汇合表达允许的重叠。

脚本对每个实例求首项可能开始的时刻和末项完成后必走的后缀。需要细分启动和排空时，用 `finite.edges.first` 绑定首批可消费事件集合，`finite.edges.last` 绑定末批工作所属事件集合。在首窗内扣除可能提前处理的服务，在尾窗内扣除可能并行收尾的服务。两窗可能相交时只合并可证明互不重复的部分。再核对各个输出最早可能完成的时刻，计入仍露出的提交延迟。`finite.steady_cycles`、`head_cycles`、`tail_cycles` 相加后统一向上取整。无首尾证据时只报告 Roofline。输出写回量与形状不符时，报告该缺口并采用独立下界。

### 双侧梯形参考

需要相对参考值时，对同一瓶颈资源选择首批可供数的块和末批可独立提交的块。说明两批的粒度、并行核数、必经固定等待及费率来源。两端各取该批可重叠服务的最大时间。末批从输出写回反推，读入方式影响首段，输出布局和归并依赖决定尾段。较细的合法提交粒度会缩短尾窗。

快速模式支持以下可选项。顶层 `resource` 可取 `M`（需 `--assume-cube`）、`HBM/read`、`HBM/write`，其服务量来自公式。显式事件图或分核候选的 `finite.trapezoid` 可取事件图实际计价的物理实例，例如 `M/g0:AIC:0`，也可取整机 HBM 的一个方向。

```yaml
trapezoid:
  resource: M
  head: {fixed_cycles: 2, window_cycles: 22, read_pattern: sparse}
  tail: {fixed_cycles: 4, service_cycles: {FIX: 20, MTE3: 12, HBM/write: 9}}
```

每端的 `window_cycles` 包含固定等待 `fixed_cycles`。也可用 `service_cycles` 列出该批已按硬件表换算的可重叠服务，取它们与固定等待的最大值作窗口。稠密和稀疏首读的参考损失倍数分别为 1.10 和 1.35，未指定读型和普通输出取 1.00。每端可用 `multiplier` 覆盖。系数乘在可变爬坡时长上，固定等待只计一次。

若满速等效工作量为 S，上升、下降的可变时长分别为 u、d，则每端可覆盖的工作为其可变时长的一半。平台长为 S − (u+d)/2，各端损失为固定等待加可变时长的一半。上例两个窗口的损失分别为 15.5 和 12 周期。两端相遇时按三角形积分，峰值比例为 √(2S/(u+d))。在 `trapezoid` 中查看 `head.loss_cycles`、`tail.loss_cycles`、`plateau_cycles` 和 `reference_us`。总参考取曲线耗时与已有下界的最大值，最后按整周期报告。首行的 `lower_bound_us` 始终来自资源与依赖。缺少可辨识的窗口时先报告下界。

## 详细模式与原 Roofline

显式使用 `--detailed` 可复核原共享服务 Roofline、绑定 VF 或研究一份具体排程的耗时。`standard_cube` 列出确认标准 MAC 后的条件下界，`vector_elements` 保留公式元素量，`unpriced`、`unresolved_outputs` 列明缺证。后续 VF 预测按实际覆盖另报。不同带宽或驻留假设的结果分开比较。

## 从资源下界到合法分核

有独立输出轴时，从公式推导分核，例如先按批轴切，再沿独立行轴细分。把候选加到同一 case 的可选 `partitions`，一次调用可比较多套方案。快速模式的 `groups` 列出分组流水和 HBM 服务，详细模式还提供以下逐 VF 成本和排程字段。以下为输出形状 `[9, 256]` 的稠密矩阵乘示例。

```yaml
partitions:
  - name: rows
    tile: [4, 256]
    owners: [0, 1, 0]
    standard_cube: true
    transfers:
      - {value: A, src: GM, dst: L1, tier: L2}
      - {value: B, src: L1, dst: L0B}
```

- `tile` 按输出轴声明最大块长，按行优先顺序生成不重叠的块，末块用实际长度。省略 `owners` 时按已分配的输出元素量选择核组，平局取低编号。可用 `alignment` 约束内部切点。多个同形输出共同投影。异形输出或跨核归约需要可核验的坐标与合并阶段，超出当前支持域的候选返回 `rejected` 和原因。每份方案回溯广播、转置、收缩和归约的实际读域，核内公共子表达式按区域并集计费。各核独立生产本核需要的中间值。
- `standard_cube` 确认该方案的收缩实现。`transfers` 绑定某个值必经的源和目的存储，同一实例累加服务，再取实例最大值。可给 `tier`、`dst_dtype`。单核对同一数据域的必要一次送达是局部流量下界。实际重读需由实现绑定展开。HBM、L2 按整机共享读写服务各算一次。`dependency_cycles` 与 `dependency_source` 可提供已证明的必经链下界。
- 向量工作可沿 `lane_axis` 所指的独立输出轴切到组内 AIV，`lanes` 选择物理 lane 编号。全核均值包含空闲实例。只有明确的单 AIV 吞吐上界时可声明 `vec_peak: {rates: {exp: 8}, source: "该案例的吞吐上界依据"}`。数值仅为格式示例。每种操作先累计工作，不同操作的上界约束取最大值。缺少周期时保留工作量和目标吞吐。

## 复用已有实现的向量周期

用候选的 `native` 指定调用方提供的算子目录。先核对硬件系列、数据类型、精度与舍入位置、输出及状态、融合阶段、有效域和实际分块。将适用条件记录在 `condition`。下面以一个独立的二维逐行程序为例，`X` 和 `Y` 是 case 的输入和输出名，`rows` 是该实现的参数名。

```yaml
native:
  operator: ./my_row_model
  condition: "连续 FP32，按行独立，无 mask，整行归约"
  dtypes: {X: x_gm, Y: y_gm}
  covers: [exp, sum, div]
  axes:
    - {value: Y, axis: 0, tile: 16, size: rows, index: row_block, lanes: true}
  params: {columns: {value: X, axis: 1}}
  gm_reads: fastest
  via_l2: true
```

1. `axes` 描述每个输出分片内的真实调用循环，按顺序嵌套。每轴填公式值名、轴号、块长及绑定到实现的有效长度变量，可绑定局部分块序号 `index`、末块标志 `last`。用额外的输入轴表达核内归约分块及在线更新。一个独立输出轴可设 `lanes: true`，按源实现的对齐将该块的行分给所选 AIV。整个任务的分核粒度与每次 VF 的调用粒度可以不同。`covers` 列出该实现声明覆盖的公式操作种类，还须核对实际分支和调用清单。
2. 默认读取所有执行阶段。`stages` 可只绑定一部分，未覆盖的实际调用会列入缺口。按控制流展开真实首块、中间块和尾块。原生 `vec.cycles` 使用原估算入口和每次调用的整周期规则。已预分片的表达式保留源参数。`lane_index` 与 `lane_size` 表示实际 lane 和有效长度。已绑定 `vfmodel_compiled` 的节点可离线回放编译预测，指令流节点按其声明计费。RV 周期换算为目标周期需给出 `rv_clock_ghz`。内外部搬运分别按实际指令归属。[VF 成本契约](../framework/vf-costs.md)
3. 显式逐调用绑定可在 `streams` 的“阶段/调用名”条目提供 `vfmodel` 和 `match`，消费匹配的编译制品或生成指令流初筛。已有机器字可以绑定 `request` 和 `match`，对能够解码读写依赖的指令搜索排程。含未覆盖控制或访存的整段保持原序，记录 `fixed_opaque_program` 和实际候选数。缺编译预测环境且没有匹配制品时，用原生公式或解析估算。`analytic_vfs` 按“阶段/调用名”绑定现有 `estimate_vf` 的 `program`、`invocation`、`plan`、`hardware_cost`。可用 `{expr: 长度变量}` 将解析输入输出维度绑定到实际分片。固定长度还须用 `match` 核对尾块。预测不匹配时保留原因和其余已覆盖周期。[指令流接口](../framework/vf-costs.md) · [解析接口](../framework/vec-plans.md)
4. 原生普通搬运和 MMAD 使用相同分片、实际指令和目标硬件。默认 `gm_reads: fastest` 取可用的最快本地读档，`declared` 使用实现声明的档位。在确认读写经过共享 L2 时设 `via_l2: true`。HBM 冷读／写回边界始终保留，引用实现的缓存分档、时间窗拟合和硬件带宽假设都需注明。

## 解读瓶颈与饱和条件

`partitions[].pipelines` 给出各条 pipe 的最重实例及周期、活动／可用实例数和均衡度（平均服务周期除以最重值）。`unused` 表示在所展开实现中未使用，`unknown` 与 `partial` 保留缺证。各条 pipe 可有不同的最重核。`partition_lower_bound_cycles` 综合该方案的必要服务和依赖，其中包含经证实的 VEC 吞吐下界。绑定实现的 VEC 预测参与 `candidate_window_cycles` 和 `candidate_bottlenecks` 的比较。

完整 VEC 预测取各 AIV 全部调用周期之和的最大值。`vf_coverage.calls` 列出实际分支、设备调用次数、成本来源和同一最重 AIV 的周期组成。`remaining_m_cycles` 为 M 最重核周期减去 VEC 最重 AIV 预测周期，负值给出维持 M 满速所需削减的周期。覆盖不全时，用 `m_budget_after_covered_vec` 判断留给其余 VF 的预算。`saturation.at_m`、`at_candidate` 分别给出两个窗口内的局部吞吐和共享读写要求。供数、消费和共享带宽满足平均门槛后，还需核对 tile 就绪时间、buffer 与信用、启动和排空。持续饱和由同口径完整排程验证。

## 有限批次、流水排空与分片规约

需要比较具体排程时，在详细模式中查看 `finite.status`。状态为 `conditional_schedule` 时，`finite.commit_cycles` 给出该候选在模型中的最晚输出提交时间，可与同口径的下界比较。首轮的双向 HBM 假设和候选排程的读写共享假设分别报告。设备周期除以 `1000 × clock_ghz` 换算微秒。

先看各核是否为**同一个输出**产生了需要合并的部分结果。沿独立输出轴分核时，每个输出只执行一次普通收尾，归一化、类型转换和写回都随该块数据就绪而发射，额外规约拖尾为零。沿规约轴拆出独立部分结果时，才单独计算部分结果的汇集与合并。普通流程和合并都可能与其他块重叠。

先读顶层 `lower_bound_cycles`（原 Roofline）和 `finite.lower_bound_cycles`（同一稠密计算的必要下界）。标准 Cube 路径可用首个输入元素的就绪时间、全设备 MAC 服务和最后必交的输出元素收紧资源窗口。整机硬件假设随这两个数一起报告。

在 case 中加入 `finite` 即可从公式分片并排程。以下为逐行 FP32 规约并转换输出的独立例子，1.65 GHz 是本例对 RV 时钟的假设。

```yaml
hardware: ascend_950PR
inputs:  {X: {shape: [9, 65], dtype: fp32, location: HBM}}
outputs: {Y: {shape: [9], dtype: bf16, location: HBM}}
formula: 'Y = cast(sum(X, axis=-1), "bf16")'
finite:
  rv_clock_ghz: 1.65
  search: {max_candidates: 4}
```

- 默认按独立输出坐标，以商和余数均分至核组及 AIV。多个输出分别追踪到声明位置。可用 `groups` 指定组数，`tile` 指定核分片，`grain` 指定实际计算块，两者均按输出轴排列。分核候选内的 `finite` 沿用该候选的 tile、owners 和 lanes。公式构造的端口排程以块就绪为边界，会显式搬入、执行和提交。已知必经的更细粒度可用有限事件表示。
- 优先复用覆盖同一实际分片、分支和输出的 VEC 估算。上面的原生分核入口可绑定编译制品或公式，下面 `finite` 自行生成 VF 的入口按指令流估算。补充 VF 时按实际尺寸、dtype、规约轴和 UB 布局回放，保持所需舍入顺序。`vf_coverage` 记录生成的程序、分片、调用次数、RV 周期、时钟换算和指纹。缺失成本或容量不足时保留 `missing` 和已知下界。[逐调用 VF 契约](../framework/vf-costs.md)
- `graph_lower_bound_cycles` 约束所选分块与资源图。沿数据依赖分别求各次服务最早可以开始的时间和完成后必走的后缀。在同一独占资源上，选取同时满足某个最早开始和最短后缀的事件，把首部、其独占服务总量与后缀相加，再与最长依赖链取最大值。`graph_bound_witness` 给出起作用的切面。VEC 预测只进入条件排程。已知命令可重叠时分别声明发射占用和结果就绪延迟。
- `commit_cycles` 是最晚输出提交时刻。`pipeline_drain_cycles` 是从选定稳态终点 `steady_end_cycles` 到提交的时间，包含末块常规处理和写回。`critical_segments` 沿数据和资源前驱还原该段，按 VEC、搬运、其他计算和等待分解。可用 `steady_pipe` 选择参考流水。没有重复稳态时，保留完整路径并将排空区间留空。
- `tail_cycles` 是分片规约实际露出的额外周期。每个合并以末份独立部分结果的就绪时刻为界，固定排程中的资源顺序，重算去掉此后部分结果传递与合并服务时的最晚提交。两次提交的差值计入拖尾。普通输出处理和并行分支仍参与重算。该数已经包含在总耗时中。两个部分结果在第 8、10 周期就绪，汇集在第 12 周期完成，合并花 3 周期时，最多露出 5 周期。若同期另一输出遮住其中 3 周期，整个算子只露出 2 周期。

### 有到达、发射和提交证据时

当数值契约允许重排时，`reduction: {chunk: 4, condition: "允许 FP32 分树求和"}` 同时评估顺序与分树求和或取最大值。对矩阵乘指定 `axis: K` 可比较独立输出均分与跨核均分 K。核内的 K 块在同一 L0C 部分积上累加，每个参与核只交出一份部分积。跨核合并复用 VEC 两两加法，跨 AIV 传递包含发送、共享 L2 写读和接收。设备可见的输入默认均分，初始片上输入默认本地处理。可以用 `placement: balanced` 或 `local` 显式给出放置条件。

可在 `finite.events` 列出有唯一 `id` 的事件。`after` 指向必需的前驱完成，`release` 是相对同一计时原点的最早到达。物理流水用 `pipe/group/lane` 指定，共享服务按设备计一次。计费可用固定模型 `cycles`、条件预测 `predicted_cycles`、`bytes` 加硬件 `route: [源, 目的]`，或 VEC 的 `vf: {shape, tensors, program}`（可加 `ub_offsets`、`controls`）。HBM/L2 事件使用 `pipe`、`bytes` 和 `direction: read/write`。默认资源独占到完成；`service_cycles` 可显式缩短到下一次允许发射的位置。无资源的延迟事件表示传播或外部等待。

`steady` 列出稳态的末端事件。`commits` 把每个必需输出绑定到一个或多个分片提交。HBM 写提交须合计覆盖输出字节。若同一个输出确有分片规约，用 `split_reductions: [{axis: K, partials: [p0, p1], merge: add}]` 标注独立部分结果与最终合并。合并以后的普通 cast、归一化和写回继续作为独立事件计时。若按输出分核，省略此项即可。

### HBM 满带宽所需核数

有命令粒度时加入 `finite.hbm: {pipe: MTE2_AIC, address: 0, command_bytes: 4096, compute_cycles: 512}`。固定本次连续冷读的总有效字节，以实际整命令均分给 1 至可用核组数，保留末命令和非对齐产生的总线字节。复用详细搬运模型的共享服务、端口、返回和信用约束，按各组实际工作比例扫描。理论路径使用未叠加经验供给限流的硬件声明。

`min_groups_for_peak_necessary` 对应 HBM 总线服务满载，`min_groups_to_feed_necessary` 对应给定计算窗口的有效字节要求，并计入写回占用的共享服务。空值表示在当前可用核数和几何下没有满足门槛的条目，或没有给出目标计算窗口。有限冷读另算冷启动、总线工作与尾 burst 落入目的存储。与有限图的读端匹配时，给出叠加该详细假设的下界。核对排程中实际就绪的核组及缓冲、信用后，才能说明持续饱和范围。模型内的排程周期随粒度、就绪时刻和硬件假设一同交付。

在 `hbm` 中给出 `replay_groups: [4, 8]` 可按选定组数回放同一冷读批次。结果给出第一次至最后一次 HBM 服务间的总线速率、这段窗口能否满载，以及最后一份数据到达本地存储的时刻。各组的命令从起点可提交，信用和返回队列由详细模型维护。代入算子时另外核对计算依赖是否提供了相同的就绪条件。
