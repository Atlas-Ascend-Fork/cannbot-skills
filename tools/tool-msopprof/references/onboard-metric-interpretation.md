# msopprof 上板指标解读

本文覆盖基础计量口径和七类上板指标。分析历史报告时优先核对实际工具版本、SoC、采集模式与表头。按字段查询时以离线目录中相应平台的定义、单位、公式及依赖为依据。 [指标目录](../assets/metric-catalog.json) · [离线查询](offline-metric-lookup.md)

## 1. 指标基础

### 记录粒度与对齐

先用 `OpBasicInfo.csv` 或同次运行的 `summary.csv` 定位目标算子、设备、进程和对应 launch。同名 Kernel 可以启动多次，结合 OPPROF 子目录和采集日志确认记录归属。关联不同指标表时，先确认属于同一次 launch 和同一核类型，再按 `block_id` 和 `sub_block_id` 对齐。各 CSV 中的行号只用于回查原始记录。

| 字段 | 含义与用途 |
|---|---|
| `Task Duration(us)` | msopprof 的 Task 耗时，官方定义涵盖调度到 AI 处理器、设备执行和响应结束。用于同口径的 Task 对比。 |
| `Block Dim`、`Mix Block Dim` | 分别表示任务的逻辑启动 Block 数，以及 msopprof 根据有效记录统计的 MIX Vector Block 数。物理核负载可结合 Occupancy 查看。 |
| `block_id`、`sub_block_id` | PMU 行的逻辑 Block 和子块标识。常见值包括 `cubeN` 和 `vectorN`，具体以实际表头和记录为准。 |
| `aic_time(us)`、`aiv_time(us)` | 对应计算单元的行执行时间，用于观察负载差异。 |
| `aic_total_cycles`、`aiv_total_cycles` | 对应 PMU 行的总周期。核间比较前核对频率、核类型和计量时长。 |

Task 耗时、核行时间、流水活动时间以及仿真周期分别记录。并行核和流水可以重叠，逐核或逐流水时间相加不能还原一次 Task 延迟。

### 单位与计算

- `cycles` 计时用周期数除以 MHz 频率得到微秒。旧分支的时间转换还可能乘时间系数。MIX 路径在满足源码条件时，部分占比和带宽使用 Task duration 派生的口径。重算时查相应平台的规则。
- 普通 `_ratio` 字段以比值表示，例如 `0.6` 对应 60%。字段名带 `(%)` 的结果已按百分数输出。
- 带宽字段标为 `GB/s`。常见源码路径将字节数除以 `1024³`，再除以以秒计的时长，即 `bytes × 10⁶ / (1024³ × time_us)`。旧路径若以 bit 为分子，对应除以 `8 × 1024³`。数据量字段标为 `KB` 时，常见路径用字节数除以 1024。
- 区分总时长带宽、流水活跃带宽和峰值利用率。活跃带宽采用对应流水的活跃时间。带宽利用率使用对应 SoC 和通路的峰值，部分源码路径会在 100% 封顶。
- 空值或 `NA` 保留原状态。对数值零，先确认字段适用、必要计数存在及分母有效。旧分支的 `CalPmuDivFp` 和 950 的 `RatioFp` 在零分母时返回零，950 的 `Ratio` 则返回不可用值。 [数据可用性](data-availability.md)

## 2. Memory：主存与搬运通路

**原件** `Memory.csv`。先查主存读写总量和总时长带宽，再拆到 GM、L1、UB 与 L0C 的具体方向。

| 代表字段 | 怎么读 |
|---|---|
| `aic_main_mem_read_bw(GB/s)`、`aiv_main_mem_write_bw(GB/s)` | 对应核类型的主存读写速率。按当前行和核类型解释。 |
| `aiv_gm_to_ub_bw(GB/s)`、`aiv_ub_to_gm_bw(GB/s)` | 主存与 UB 之间的搬运速率。A2/A3 的 GM→UB 路径用对应请求计数换算字节数。A5 从主存读取计数扣除 DCache 修正项，结果小于零时按零计算。A5 的 UB→GM 路径依赖有效的动态插桩搬运记录。 |
| `GM_to_UB_datas(KB)`、`L0C_to_GM_datas(KB)` | 指定通路的数据量。写回和旁路按通路区分，主存总量可能已经覆盖其中一部分。 |
| `GM_to_L1_bw_usage_rate(%)` 等 | 速率与该 SoC 对应通路峰值的比值。缺有效峰值时按实现确认可用性。带 `(estimate)` 的字段按估算值解读。 |

**分析顺序**：同一用例先看搬运量是否减少，再看设备耗时、MTE2/MTE3 活跃时间和等待。带宽上升可能来自用时缩短，也可能来自搬运数据增加。若带宽低且流水有长等待，进一步检查搬运粒度、核间尾部和依赖，结合 L2Cache 判断数据复用是否生效。

## 3. MemoryUB：UB 读写与访存拥塞

**原件** `MemoryUB.csv`。区分 Vector、Scalar 和该平台实际提供的 GM 通路。

| 代表字段 | 方向 |
|---|---|
| `aiv_ub_read_bw_vector(GB/s)`、`aiv_ub_write_bw_vector(GB/s)` | Vector 从 UB 读、向 UB 写。 |
| `aiv_ub_read_bw_scalar(GB/s)`、`aiv_ub_write_bw_scalar(GB/s)` | Scalar 从 UB 读、向 UB 写。 |
| `aiv_ub_write_bw_gm(GB/s)`、`aiv_ub_read_bw_gm(GB/s)` | 分别看 A5 的 GM→UB 和 UB→GM 流量，后者使用当前 Block 的有效动态插桩记录。旧版本也可能使用 `aic_ub_*` 表头。 |

**分析顺序**：同一子块内比较读写及 Scalar、Vector 通路。UB 流量高且 Bank 冲突或 Scalar 等 UB 指标同步升高时，检查地址对齐、stride、读写布局与队列并发。高 UB 带宽也可能反映有效片上复用，此时结合主存搬运量与 Task 耗时验证。

## 4. MemoryL0：Cube 供数与结果路径

**原件** `MemoryL0.csv`。关注 L0A/L0B 的操作数读写与 L0C 的结果读写。

| 代表字段 | 怎么读 |
|---|---|
| `aic_l0a_read_bw(GB/s)`、`aic_l0b_read_bw(GB/s)` | 两个操作数缓冲区在该记录中的读速率。将 A/B 分开看，矩阵形状或复用策略可能不同。 |
| `aic_l0a_write_bw(GB/s)`、`aic_l0b_write_bw(GB/s)` | 两个操作数缓冲区的写入速率。结合 MTE1 和编译后的搬运路径判断供数。 |
| `aic_l0c_read_bw_cube(GB/s)`、`aic_l0c_write_bw_cube(GB/s)` | Cube 从 L0C 读和向 L0C 写。旧平台若还提供不带 `_cube` 的 L0C 字段，按该平台原表区分 Vector 访问。 |

**分析顺序**：L0A/B 供数慢、Cube 利用偏低且时间线显示 Cube 等待输入时，检查 Tile、L1→L0 搬运和双缓冲。Cube 活跃而结果写出拖尾时，联合看 L0C 及 Fixpipe／写回路径，避免仅凭一个 L0 速率推断瓶颈。

## 5. L2Cache：命中计数与重用

**原件** `L2Cache.csv`。按 SoC 区分读、写以及读写合计。命中率以百分数输出。

| 平台 | 读命中率口径 |
|---|---|
| A2/A3 | `100 × (R0 读命中 + R1 读命中) / R0、R1 的读命中、未命中分配及未分配计数之和`。 |
| A5 | `100 × (近端读命中 + 远端读命中) / 近端、远端的读命中、未命中与 Victim 六类计数之和`。写命中率使用对应的写计数。 |
| 310P | 单独核对 `aic_l2_cache_hit_rate(%)` 的实现，采用该分支的命中计数与分母。 |

**分析顺序**：先核对缓存重放条件、访问计数和相同数据范围，再比较命中率与主存流量。需要跨行求总命中率时，应在分子分母口径一致且计数可合并的前提下分别求和，再计算比例。不同启动的缓存状态、写策略和前序访问都可能影响结论。

## 6. ResourceConflictRatio：冲突和等待

**原件** `ResourceConflictRatio.csv`。常见指标为对应等待或冲突周期除以实现使用的总周期口径。

| 指标族 | 分析方法 |
|---|---|
| `aiv_vec_bankgroup_cflt_ratio`、`aiv_vec_bank_cflt_ratio` | 分别观察 BankGroup 和 Bank 冲突。核对地址分布、对齐、stride 和操作数布局。 |
| `aiv_vec_resc_cflt_ratio`、`aiv_vec_mte_cflt_ratio` | 查看执行资源竞争和 Vector/MTE 相关阻塞。配合该段并发情况查证。 |
| `aiv_vec_stu_cflt_ratio`、`aiv_vec_ldu_cflt_ratio`、`aiv_vec_sfu_cflt_ratio` | A5 的 SFU 路径先汇总读写、读读、写写和读改写冲突周期，再除以总周期。 |
| `aic_cube_wait_ratio`、`aic_mte1_wait_ratio`、`ai*_mte2_wait_ratio`、`ai*_mte3_wait_ratio` | 指定单元的等待提示。用时间线和同步依赖确认等待发生在何处。 |

总冲突字段可能组合多个计数，重算按平台公式执行。单个等待占比无法反推某一条指令或某一个 barrier 的耗时。定位后用相同输入验证修改是否减少相关等待并缩短 Task 耗时。

## 7. PipeUtilization：流水活动、空泡与尾部

**原件** `PipeUtilization.csv`，需要确认先后关系时再查看该版本可用的流水 trace。

- Cube、Vector、Scalar、MTE1/2/3 和 Fixpipe 的 `*_time(us)` 与 `*_ratio` 用来区分主要活动。先对比同类核，再检查 MIX 的 Cube 和 Vector 依赖。
- `*_active_bw(GB/s)` 采用流水活跃时间。A2/A3 的部分 MTE 活跃带宽依赖 `MemoryDetail` 的搬运记录。活动时间为零或频率无效时，部分实现输出 `NA`。
- `*_scalar_wait_id*_time(us)`、Scalar stall 与 ICache miss rate 有助于定位下发、同步和指令访问问题。具体有无这些列以版本和 SoC 为准。
- 流水占比高可能意味着实际工作集中在该通路。要判断它是否限制延迟，结合等待区间、阶段重叠与末尾核的执行时间。跨轨道并发时占比之和可能超过 100%。

## 8. ArithmeticUtilization：计算指令与有效计算量

**原件** `ArithmeticUtilization.csv`。按核类型、算术指令类型和该平台 PMU 口径判断计算活动。

| 指标族 | 怎么读 |
|---|---|
| `aic_cube_ratio`、`aiv_vec_ratio` | 相应计算单元指令周期的占比，用于判断活动方向。查询 A2/A3 的 MIX 指标时核对目录中的参考周期口径。 |
| `aic_cube_fp16_ratio`、`aic_cube_int8_ratio` | 旧平台可能按不同 Cube 指令计数在 Cube 周期内分摊，再除以总周期。 |
| `aic_cube_fp_ratio`、`aic_cube_int_ratio`、`aic_cube_*_instr_number` | 950 路径使用其对应周期和指令计数。指令条数与运算次数分别记录。 |
| `aiv_vec_vf_ratio`、`aiv_vec_simt_vf_ratio`、`aiv_vec_sfu_ratio` | 平台支持时，用来区分 VF、SIMT VF 与 SFU 活动。先核对指标含义和覆盖关系再比较。 |
| `aic_cube_fops`、`aiv_vec_fops` | 提供这些列的平台上，按实现使用的指令计数及每指令操作数加权。用于 MFU 时另核对有效工作量、目标精度和同范围峰值。 |

计算活动高时，结合实际工作量与 Roofline 判断是否接近算力上限。活动低时，先看核间负载、供数、等待及有效工作大小。仅凭占比无法区分流水空泡、冗余计算和硬件算力饱和。

## 从指标回到证据

分析 L2 命中率前，先查当前 SoC 的字段定义和计算公式，再读取本次调用的实测数据。[查字段定义](offline-metric-lookup.md#查字段定义) · [读已有上板结果](offline-metric-lookup.md#读已有上板结果)

例如，若优化后 **L2 读命中率提高**，先核对读计数、缓存条件和同一 launch 的主存读量。如果主存读量减少，且 MTE2 等待和 Task 耗时也下降，可以把「复用改善」写为有证据的解释。若只有命中率变化，就记录现象与待验证假设。报告注明工具版本、SoC、目标 launch、原始文件和行号。

[官方上板性能数据](https://gitcode.com/Ascend/msopprof/blob/6a12f17235dca12d62d632ab5e5117c76cb3bd44/docs/zh/user_guide/msopprof_performance_data.md)
