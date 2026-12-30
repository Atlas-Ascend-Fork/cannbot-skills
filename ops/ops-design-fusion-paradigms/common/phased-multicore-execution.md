# 多核阶段执行约定

## 1. 适用范围

存在阶段间跨核数据依赖时，依据实际工作项和数据发布、消费关系决定阶段顺序。区分单次 launch 内的多阶段与独立 launch 的 kernel 组。

## 2. 准入与退化

记录可并行工作项及独立性、工作区容量、可用同步机制。单核方案给出成立的输入条件或工作量依据，消费阶段为单核时保留生产阶段的实际任务域。

## 3. 阶段契约

逐阶段记录执行域、kernel 组、每核分区、发布与消费区段及同步点。跨核交接使用有明确大小、偏移、生产者及消费者的 GM 存储。单核局部 UB 不作跨核交接。

## 4. 切分与工作量

同一 launch 的启动核数取各阶段执行域的最大值。按工作量、访存量、分区上限和屏障代价比较候选；阈值取目标平台及 dtype 的验证证据。任务数少而单项工作量大时，核实可独立拆分的内部维度。工作区按实际发布数量、数据宽度及对齐要求计算。零任务核跳过本核计算，并参与本次 launch 要求的全部跨核屏障。

### 4.2 n-D 切分（少项大工作）

当 `P < AIV` 且单个工作项很大（少行宽行、少 tile 大 channel、少 segment 长向量等）：

- 沿第二/更多可分区维度切分 `U`，形成 `U'`，重新计算 `P' = |U'|` 和 `T(c)`；例如 row × col_tile、tile × channel、segment × element_tile。
- 切分后的每个工作项必须独立、完备、互斥；publish/consume 的映射必须覆盖切分后的坐标。
- TilingData 必须有每维 `items_per_core[d]`（或等价字段）；只有行区间字段不够。
- 如果没有第二维可切，记录原因，并用 `T(1)` vs `T(c)` 证明少核仍最优；不能默认退 1 核。

### 4.3 Producer 扩核

`producer_domain=1` 不是默认值：

- 若 producer 算法支持“分块局部结果 + 多核 merge”（如局部排序 + 归并、局部直方图 + prefix、部分和 + merge），按 `min(AIV, |U_producer|)` 扩核；
- 若 producer 是强串行/全局依赖，保持 1 核，并记录不可 merge 的依据；
- 不要因为 consumer 多核就把 producer 的串行成本隐藏在 barrier 前。

### 4.4 标定

- `k_work_threshold`/代价模型参数按 **SoC、dtype、shape 家族、行宽/段长**标定；
- 测 `T_producer`、`T_barrier`、`T_consumer(1)`、`T_consumer(c)`，选盈亏平衡点；
- 旧的 `2*AIV` 行数阈值只适用于“窄行、均匀行宽”的退化场景，不能作为通用默认；
- 每次 perf 反馈更新标定表，保留证据路径。

### 4.5 TilingKey 与 TilingData

- `consumer_domain==1` 与 `>1` 的 TilingKey（或编译期常量）按各自的 GM 交接与跨核依赖确定。
- 共用 TilingKey 时，运行时分支按 `sync_after` 执行 barrier。
- TilingData 至少包含通用字段：`block_dim, producer_domain, consumer_domain, items_per_core[...] , publish_bytes`；`epi_rows_per_core`/`epi_cols_per_core` 等是算子实例命名，不是通用要求。
- `usedCoreNum` 仍只表示 producer 域核数，不能与 `block_dim` 混用。

### 4.7 独立启动的阶段

同次启动不能满足依赖时，按实际执行域划分 kernel 组。记录各组的启动顺序、参与核数、交接区的大小和生命周期。独立启动的阶段从 GM 读取前序组发布的数据，组内屏障只覆盖本组的参与者。

存在跨 `kernel_group` 的 `handoff` 时，即使 `block_dim == 1`，也须生成并校验 `PHASE_PLAN`，核对各组的发布、消费和启动顺序。

## 5. 物理 IR 与验证

按[物理 IR 规范](../ir-stages/ir_after_buffer/RULE.md)声明阶段、执行域及分组，并用[公共检查器](../ir-stages/ir_after_buffer/CHECK.md)验证分区覆盖、交接、全核屏障和隔离阶段。

## 6. 目标语言映射

将模拟核号映射为真实核号，按阶段的任务域选择本核分区。跨核屏障由所有启动核以相同次数执行，阶段的局部条件只控制工作，不包住全核屏障。按目标接口实现工作区写入、同步及后续读取；独立 kernel 组由 Host 按依赖顺序提交。核对真实路由、启动核数、分区覆盖、空核行为和全部输出。

## 7. 门禁（review）

对每个 DSL/IR 产物检查：

| # | 检查 | 失败条件 |
|---|---|---|
| G1 | `block_dim>1` 必须映射 block | 整 kernel 只有 `if bi == 0`，或没有 `get_block_idx()` |
| G2 | barrier 均匀 | `sync_after=ALL_CORE_BARRIER` 的阶段边界无 `global_sync_all`（用 `vec_sync_all`/`data_barrier` 冒充全核 barrier 属失败）；或 barrier 在数据相关分支里 |
| G3 | publish/consume 成对 | `publish` 中的值缺少对应的 GM `consume`、同次启动跨核依赖所需的 `ALL_CORE_BARRIER` 或跨启动的 `handoff` |
| G4 | partition 完备互斥（n-D） | 各维工作项重叠、遗漏；空核未定义；切分后坐标映射不闭合 |
| G5 | 单核回退 | 仅按 `consumer_domain==1` 省略必要交接；或工作量高于标定阈值却退 1 核 |
| G6 | 跨核可见性 | 实际生产、同步和消费顺序与执行域不符，或缺少目标平台多核实跑的 GM 交接证据（见 §9） |
| G7 | WORK_MODEL | 只用 `P`/行数决定 `consumer_domain`；`consumer_domain==1` 但 `W_compute/W_mem/D` 高于标定阈值；或无 `T(1)` vs `T(c)+barrier` 依据 |
| G8 | UNDERFILLED_DIM | `P < AIV` 且存在大工作项，却没有 n-D 切分，也没有“不可切分”的书面依据 |
| G9 | PRODUCER_SCALE | `producer_mergeable=true` 且 producer 工作量大，仍无依据地固定 `producer_domain=1` |
| G14 | EXEC_DOMAIN | 同一 `kernel_group` 内同时含 `ALL_CORE_BARRIER` 与 `exec_domain=ISOLATED_KERNEL`；或 `ISOLATED_KERNEL` 的 `handoff` 张量未进 `KERNEL_PLAN`/workspace；或真实 launch 结构与 `kernel_group` 不一致 |
| G15 | DOMAIN_INDEPENDENT | 某阶段的 `domain` 以“另一阶段 domain=1”为依据（跨阶段继承域）；或经 GM 交接分隔的可并行阶段被并入其它 phase 的域而未单列 phase |
| G16 | SINGLE_CORE_JUSTIFIED | 某阶段 `P > 1` 而 `domain=1`，却无 `domain_justification`（代价/实测/容量证据） |

G1–G9、G14 按实际代码核验，G15/G16 核域独立与单核论证，其中 G14 的 IR 声明由 C07 核对跨组交接（`EXEC_DOMAIN_HANDOFF_MISSING`），由 C07b 核对执行分组（`EXEC_DOMAIN_CONFLICT`）。

## 9. 多核交接验证

在目标设备上让不同生产核填入可区分的值，再由其他核经正式交接路径读取并逐项对照。覆盖非零核、尾块及实际使用的动态偏移。同次启动和跨启动分别按各自的同步机制复验。缺少目标设备证据时记录未验证的执行域。
