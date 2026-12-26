# A2 性能验证与调优

> 阶段 5 的完整参考与探针真源。**调优迭代时请先运行 `scripts/diagnose_profile.py` 与 `scripts/scan_a2_perf_antipatterns.py`，优先按需加载命中的 ≤55 行 [症状微卡片](patterns/README.md)**，不必每次通读全文。性能结论只认 **arch22 实测**，且必须能解释为什么是这个数。

## 1. 验收口径

先明确验收口径：**相对 A2 基线加速比 / 利用率 / 绝对时延**（优先按用户指定口径写入报告首行；**用户未给时，以瓶颈证据 + 收敛规则**落地，并按[双场景性能契约](performance-contract.md)在优化前固定模式）。无 A5 标杆时，强制同时覆盖短序列（`≤8K`）与长序列（`8K–256K`），按每例客观必要计算量 `F` 与必要 HBM 读写量 `D` 算出 Roofline 理论最快耗时 `T_ideal = max(T_compute, T_memory)`，逐例验收物理效率 `T_ideal / T2`（默认长序列计算受限 `≥ 80%`、访存受限 `≥ 70%`、短序列 `≥ 50%`，存在可复核定量证据时可调整交付系数）；同卡 Torch NPU 小算子加速比仅作参考汇报指标。有 A5 标杆时，逐例比较 T5/T2 与源流水瓶颈对应的理论折算系数。

仅比较正确、等工作量、同边界的原始样本。主机耗时、单次最快值、调优前后提升及理论估计均不能充当正式测量。

## 2. 采集协议

| 目的 | 方式 | 注意 |
|---|---|---|
| 可比较计时 | A5 模式用 `msprof application`。Torch 模式用同流 NPU 事件覆盖完整组合。各 10 组预热后取目标中位数 | 保留所有组，禁止择优 |
| 瓶颈定位 | `msprof` 深度采集（`PipeUtilization` 等 7 组指标） | arch22 **支持**详细分析；按 `ops-profiling` 的 arch22 文档解读 |
| 逐例核对 | [阶段 5 复算脚本](../scripts/check_performance.py) | 冻结的配置、原始样本、版本、工作量和口径均可查 |
| 快速摸底 | `--quick` | 只用于筛选，不能作为验收证据 |

- **禁止混用**：`msprof` 与 `msprof op` 的输出不能拼在一张表里；跨工具的数据只做趋势参考。
- 源端指标只用于还原源端关键路径。arch35 专有指标不用于推算 arch22 瓶颈。缺失字段不得补零。
- 采集环境要记录：CANN 版本、驱动、`NpuArch`（应为 2201）、device id、频率稳定性。

## 3. 证据清单（GATE-5 需要全部具备）

1. 用例清单：shape、dtype、layout、每例元素数。
2. 每例的中位耗时（含 warmup 说明）与极值/方差。
3. 两个被测实现版本、实际设备环境、输入摘要和原始测量记录。Torch 路线另附冻结的小算子程序和调用序列。
4. 原始 profile、真实型号的理论规格证据，以及 A5 流水分段依据或 Torch 有效工作量推导。
5. `performance.json`、正式计时记录和逐例判定结果。快速摸底只用于诊断。
6. 瓶颈归因表，附关键路径和验证性对照。单个忙碌度阈值只能筛选假设。
7. 每例两项中位耗时、实测效率（`T_ideal / T2`）及交付系数（若低于默认 `长计算 80% / 长访存 70% / 短 50%`，附定量调整证据）、结果和失败项。Torch 路线同列序列档位（`short ≤8K` / `long 8K–256K`）、主 Bound（`compute`/`memory`）、MFU 与有效 HBM 带宽、参考加速比（`Ttorch / T2`），`Event/Dev > 1.25` 时并列设备核时视角。
8. 优化前后对比（至少一轮 A/B），含被回退的尝试与原因。
9. 复现命令及脱敏环境，说明实际生效的频率、核心范围和精度模式。
10. 结论和证据。未达标列明原因和整改项，缺测明确标记 blocked。

缺任一项则输出 `[GATE-5] PERF=NOT_COLLECTED TARGET=blocked BLOCKED`。

## 4. 指标 → 瓶颈 → 手段

以下现象只用于选取验证性实验。须结合时间线、工作量和单变量对照再判定限制资源。

| 观测 | 主 Bound | 优先手段 |
|---|---|---|
| `aiv_vec_ratio` 高（>50%） | VEC | 减少无效 lane（tail padding）、合并小操作、换更高吞吐指令、减少 Cast 往返 |
| `aiv_scalar_ratio` 真实偏高（须经 §4.0 排除对端等待：`≥35%` 且 `scalar/work ≥ 2.0` 且 `aiv_work_max < 25%`） | SCALAR | 索引/地址计算外提、循环展开、减少分支、用 `Brcb`/`ArithProgression` 批量生成索引 |
| `aiv_mte2_ratio` / `aiv_mte3_ratio` 高（>50%） | MTE2 / MTE3 | 提高搬运粒度（≥512B）、对齐、双缓冲重叠、L2 复用、减少 GM 往返 |
| `aic_mte1_ratio` 高 | MTE1 | base 块与分形重排、L1 复用、`LoadData` 批量 |
| `aic_cube_ratio` 低而总时长高 | Cube 未打满 | baseM/baseN/baseK 调整、K 维展开、减少 fixpipe 等待 |
| `aic_fixpipe_ratio` 高（>15%） | Fixpipe | 检查输出地址对齐、`dstStride`、是否可批量回写 |
| `*_wait_ratio` 高（MTE/V 等待） | 同步/流水 | 双缓冲、事件合并、减少不必要 `PipeBarrier`、检查 flagId 冲突 |
| 各核 `aiv_time` 差异大 | 负载不均 | 重新切核（按 M/N/batch），尾核拿小片 |

> 指标名与判据以 `ops-profiling` 的 `references/csv_fields_reference.md` 为准；本文只列迁移场景最常见的组合。

### 4.0 910B `msprof` `scalar_ratio` 真实语义与 Work-Pipe 判别法

在 Ascend 910B（DAV_2201）的 `op_summary*.csv` 中，`aic_scalar_ratio` 与 `aiv_scalar_ratio` **包含标量单元等待 `WaitFlag / CrossCoreWaitFlag` 同步信号的周期**。因此实测中已高度饱和的健康 MIX 核仍可能出现 `scalar_ratio ≈ 0.55–0.70`。正确归因必须使用 `scripts/diagnose_profile.py` 计算以下派生指标，禁止单看 `scalar_ratio > 0.30` 误判：

| 派生指标 | 定义 | 真实瓶颈判定 |
|---|---|---|
| `work_max_pipe` | `max(aic_mac, aic_mte1, aic_mte2, aic_fixpipe, aiv_vec, aiv_mte2, aiv_mte3)`（排除 `scalar`） | `< 0.25`（耗时 ≥100 µs）→ **严重流水空泡**（`S=1` 锁步/循环内 `SyncAll`） |
| `fixpipe_to_mac_ratio` | `aic_fixpipe / max(aic_mac, 1e-4)` | `aic_fixpipe ≥ 0.25` 且 `aic_mac < 0.12`（或比值 `≥ 3.5`）→ **Fixpipe 主导/L0 串行/冗余小 Cube** |
| `aiv_scalar_to_work_ratio` | `aiv_scalar / max(aiv_vec, aiv_mte2, aiv_mte3, 1e-4)` | `aiv_scalar ≥ 0.35` 且比值 `≥ 2.0` 且 `aiv_work_max < 0.25` 且 `aic_mac < 0.20` → **真 AIV 标量瓶颈** |
| `det_to_nondet_ratio` | `T(det=True) / T(det=False)` | `> 1.5×` → **确定性模式性能悬崖** |

### 4.1 基于 `msprof` 的 6 分支结构排查决策树

发现效率偏低或未打满硬件关键流水时，按下列固定顺序下钻，避免陷入常量微调或过早停手：

1. **先排 Host 发射主导与核数利用率**：
   - 并列比对 `msprof` 设备 `Task Duration`、独立预热 Event 耗时与配对 Event 耗时；若 `Event / Dev > 1.25`，须区分主机发射空窗/标杆验证冷扰动与核内真实瓶颈；
   - 先查 `Block Num` 是否打满可用核数（如 20 AIC / 40 AIV）；若因按单一可能为 1 的外层维切核导致仅跑少数核，立刻改为按子任务 chunk 均匀分发到全片可用核。
2. **再定关键路径与秒级微探针天花板**：
   - 依据 `msprof` 拆解 AIC（`mac / mte1 / fixpipe / scalar`）与 AIV（`vec / mte2 / mte3 / scalar`）占比，计算 `duration - max_pipe` 量化流水空泡；
   - 整包改核前先用秒级单文件微探针测出受限硬件单元的实测吞吐上限（Fixpipe 带宽、批量向量归约、跨核通知成本、稀疏 DMA/原子吞吐），明确真实可压榨空间（禁止拿慢核实测或对探针上限二次大幅打折倒推低门限）。
3. **分支 A — Cube / Fixpipe / MIX 跨核流水瓶颈（`aic_fixpipe` 高、`aic_scalar` 高或 `aic_mac` 偏低）**：
   - 若某 Cube 阶段 `aic_mac` 极低（`<5%`）而 `aic_fixpipe` 极高（`>50%`）且本质为极小维度/广播/逐元素外积，**将该阶段迁入空闲 AIV 向量侧**，一次性消除整段 Cube、小块 Fixpipe、GM 中转与跨核握手；
   - 启用 **Fixpipe 硬件后融合（`reluEn=true`）、直接量化/ND 写回（`F322F16/F322BF16`、`CFG_ROW_MAJOR`）与多步 `L0C` 原地累加（`cmatrixInitVal=false`，见 §7.8）**，消除中间 FP32 workspace 往返、每步 Fixpipe 排放与 AIV 格式转置；
   - **MIX 细粒度内层循环禁用逐 tile 高阶 `Matmul::IterateAll()+End()`（见 §7.10）**：若触发 `AIC_SCALAR_OR_SERIAL_STALL`（§4.0 校正口径：`aic_scalar ≥ 35%` 且 `aic_mac < 15%` 且 `work_max_pipe < 30%`）且内层每个小 tile 都重新 `SetTensor/SetOrgShape/SetSingleShape/IterateAll/End`，立即切换为底层 `ND2NZ DataCopy + LoadData + Mmad + Fixpipe` 直接编排（消除标量初始化/收尾税，实测 `2.05×`）；
   - 打破 `S=1` 锁步，构建 **深度 2–3（乃至 `S=4/8`）多槽环形流水 + `L0A/L0B` `2×32 KB` 双缓冲 + `L0C` `2×64 KB` ping-pong + `L1` `512 KB` 驻留复用（见 §7.9）**；共享缓冲在**最后一个消费者阶段**后提前释放；利用 Mode-2 跨核 flag 的计数信号量特性做**分块计数通知（如每 2/4 tile 聚合，规避 AIC `FIX` 逐 tile 设 flag 约 `0.5 µs/次` 的标量税，且 flag ID 避开 `SyncAll` 保留位 11–14）**；AIC 可由 per-core flag 自然保序时将其从全局 `SyncAll` 解耦（AIV 侧使用 `SyncAll<true>()`）。
4. **分支 B — AIV 标量与向量瓶颈（触发 §4.0 `AIV_SCALAR_DOMINATED` 或 `aiv_vec > 50%`）**：
   - **严禁在逐行循环中调 Level-2 `ReduceSum/ReduceMax`**（A2 上每次调用隐含 `V_S/S_V/S_MTE3` 标量同步，见 §7.5）；改用**两段式批量 `WholeReduceSum/WholeReduceMax`**（宽行）或**连续向量 `Add/Mul` 归约树**（窄行）；
   - 外提循环内 `PipeBarrier<PIPE_V>` 并把逐行标量回读合并为 32B 对齐 `scratch[j*8]` + 单次 `V_S` 同步；把逐行 `Exp/Muls/Cast` 合并为整块向量发射；外提循环内 GM 偏移地址计算并按实际有效长度动态放大 UB 批处理行数。
5. **分支 C — 确定性归约与原子写回放大（确定性路径远慢于非确定性路径，或重复运行出现 1-ULP 抖动）**：
   - 彻底消除内层每 task `SyncAll` + 全量工作区清零/归约（$O(\text{tasks}\times W)$ 流量灾难）；
   - 改为 **每核私有累加槽按 batch 末尾一次性固定核序归并 + 一次清零**，或采用**可交换 `int32` 定点原子累加（缩放 $2^k$ 后无逐行屏障原子加、末段批量 `Cast+Muls` 反量化，见 §7.4）**，在彻底消除同核在飞 MTE3 FP32 原子重排的同时兼顾单全局缓冲与全核并发吞吐。
6. **分支 D — 稀疏/不规则访存（`aiv_mte2 + aiv_mte3 > 60%`）与大工作集 L2 局域性**：
   - 无硬件 GM gather/NDDMA 时受**每项 DMA/标量指令发射数**限制而非 HBM 带宽：将连续源行按 **8–16 KB（16–32 行）批量 `DataCopy` 载入 UB** 再流式散写，合并连续索引为单次 span DMA，合并共享相同索引集合的连续任务为 super-task 复用读取；
   - 当活跃行数远小于总缓冲空间时，预扫描生成紧凑活跃行列表（compact rowList），后处理仅清零/转换活跃行（见 §7.7）；
   - 对大规模 GM 原子累加，Host Tiling 通过 `GetCoreMemSize(CoreMemType::L2)` 查询 L2 容量：工作集超 L2 时切换为累加目标外层遍历以提升原子写 L2 合并局部性，未超 L2 时保持读复用外层遍历（AIC/AIV 必须由同一 tiling 字段同步驱动）。

> **优化顺序与单变量 A/B 闭环**：确定主 Bound 与对应分支后，按 **「搬运 → 计算 → 并行 → 微调」** 顺序推进，每次只改一件事并做单变量 A/B 对照，复验全量精度与 `msprof` 瓶颈转移；改善不足或触发精度/边缘异常的改动必须完整回退。

## 5. 已验证版本的瓶颈检查

结合迁移版本的 profile 定位瓶颈。保持正确性和输入固定，按单变量对照确定改动收益。

| 模式 | 检查点 |
|---|---|
| 显式多级流水 | 是否有 `SetFlag/WaitFlag`（MTE2→V、V→MTE3）与 ping-pong 双缓冲，使搬运与计算重叠；对照多块和单块实测，确认等待是否在关键路径 |
| Cube/Vector 分离 | cube 与 vector 是否按核类型拆分支，L1/UB 是否复用；用两类核时间线核实重叠程度 |
| 单核多 block 复用 | 每核处理多个 block 时是否复用 workspace/UB，避免每块重新分配与清零 |
| 索引/元数据预计算 | 稀疏索引、page table、tiling 元数据是否在 host 或前置阶段算好；kernel 内逐元素 scalar 计算是常见瓶颈 |
| Matmul 配置 | 矩阵乘是否走 KFC/Matmul 模板并配置 tiling，而不是朴素 triple loop 或逐 tile 调用 |
| 搬运粒度 | `DataCopyPad` 次数是否过多、是否 32B 对齐、是否整块搬运代替逐行搬运 |

设备时间按 §2 采样。主机端到端耗时单列用于诊断，固定输入、进程模型与同步边界。两种时间分别归档，不得互相替代。

[定位分支突变和标量开销](branch-probes.md) 给出了独立探针、输入、实验环境、分组数据及复算方法。先检查跨线的相邻输入，再切换单一因素。每个优化点记录源文件、编译选项、包摘要、分支、完整精度、同形状计时和回退条件。

### 5.1 证据与复现

可用 [perf_probe.py](../scripts/perf_probe.py) 检查端到端耗时波动。按相同预热和迭代次数记录各组中位数与离散程度。验收按所选模式的设备计时执行。

## 6. A2 特有机会（来自“删除 A5 限制”）

A5 代码可能为规避 A5 的短板做了改写，迁移后**应逐项评估是否回退**（每项独立 A/B，不搭便车）：

| 机会 | 判定信号 | A/B 方法 | 回退条件 |
|---|---|---|---|
| 恢复 `TransDataTo5HD`（A2 高吞吐 `vnchwconv`） | 代码里有手写转置/Copy 重组替代 | 替换后比中位耗时与 `aiv_vec_ratio` | 精度失败或改善不足 3% |
| 恢复常规归约 tiling（A5 为 R=16/24 做过特殊切分） | tiling 里有 16/24 特判 | 回退特殊分支，比 `aiv_scalar_ratio` 与耗时 | 同上 |
| 恢复 `BilinearInterpolation` API | 代码里有手写 Gather+乘加循环 | 替换后比耗时与精度 | 同上 |
| 恢复 int4 Mmad / 4:2 稀疏 | A5 侧 cast 成 int8、或删了稀疏逻辑 | 恢复后比耗时、带宽与精度 | 精度不达标（量化语义变化）即回退 |
| 恢复 L1→GM / GM→L0A/L0B 直连 | 代码里为绕开缺失多绕了 GM | 改直连后比 `aic_mte2_ratio` 与耗时 | 改善不足 3% |
| 合并过碎 tiling（A2 L2 更大） | tiling 注释写着"为适配 950 L2" | 放大 tile 后比耗时与 L2 命中 | UB 超限或改善不足 3% |

## 7. 调优顺序（先大后小）

1. **预算正确**：UB/L0C 不越界、tiling 不保守（先保证 tile 用满可用容量）。
2. **搬运**：对齐、粒度、双缓冲、减少 GM 往返（通常收益最大）。
3. **计算**：减少 Cast/无效 lane、合并 pass、换指令。
4. **并行**：核数切分、流水重叠、多阶段流水。
5. **微调**：循环展开、标量外提、flag 合并。

每一步只改一件事，记录 before/after 中位耗时与主指标。

### 7.1 MIX 核 Cube/Vector 去串行化与去冗余 GM 中转（实测探针）

若 MIX（`1 AIC : 2 AIV`）算子理论/实测效率仍明显偏低（如 MFU 远低于预期），在尝试元数据缓存等微调前，优先检查两类**结构性瓶颈**：

1. **单槽锁步串行 CV 握手（`S=1`）**：每个 tile 均由 AIC 算完发跨核信号并同步等待 AIV 完成后才启动下一 tile，Cube 与 Vector 完全串行且每 tile 支付完整往返握手开销。改为 `S ≥ 2` 双槽/多槽交替 workspace 并异步流水（AIC 提前算 `t+1` 与 AIV 处理 `t` 重叠，末尾统一 drain）通常是首要大收益项。
2. **多余的 GM 中转跳数（`GM → UB → GM → L1`）**：当输入可由 AIC 直接 `GM → L1` 装载或复用 L1 时，经 AIV 搬入 UB 再写回 GM 给 AIC 读取会叠加双倍访存流量与额外跨核同步。
3. **A/B 严格回退纪律**：凡单变量对照证实设备核时退化（如高同步开销的 UB 元数据预缓存）的改动，**必须在交付包前完整回退**，禁止将已知退化留在最终版本中。

[MIX 流水重叠探针](probes/cv_pipeline_overlap_probe.asc) 在空闲 Ascend 910B3（20 Cube / 40 Vector，全片并发，单 tile `128×128×512` FP16 Cube + FP32 向量链，`P2 = 294.912 TFLOP/s`，5 次预热 + 25 次事件计时中位数，全输出 327,680 元素逐点核验 `max_err = 0.000000`）上实测三种结构：

| `tiles/核` | 执行模式 | Event 中位数（µs） | 最小值（µs） | 有效 Cube MFU | 最大误差 | 相对 `lockstep_s1` |
|---:|---|---:|---:|---:|---:|---:|
| 4 | `lockstep_extra_gm_hop`（`S=1` + 额外 `GM→UB→GM` 中转） | 40.98 | 39.14 | 11.11% | `0.000000` | `0.94×`（慢 6.3%） |
| 4 | `lockstep_s1`（`S=1` 锁步串行，无 CV 重叠） | 38.56 | 36.92 | 11.80% | `0.000000` | `1.00×` |
| 4 | **`pipelined_s2`**（`S=2` 双槽异步重叠 CV） | **28.44** | **27.62** | **16.00%** | `0.000000` | **`1.36×`**（MFU +35.6%） |
| 16 | `lockstep_extra_gm_hop` | 127.82 | 125.44 | 14.24% | `0.000000` | `0.92×`（慢 8.5%） |
| 16 | `lockstep_s1` | 117.76 | 115.64 | 15.46% | `0.000000` | `1.00×` |
| 16 | **`pipelined_s2`** | **73.00** | **71.34** | **24.94%** | `0.000000` | **`1.61×`**（MFU +61.3%） |
| 64 | `lockstep_extra_gm_hop` | 473.62 | 468.64 | 15.37% | `0.000000` | `0.92×`（慢 8.7%） |
| 64 | `lockstep_s1` | 435.58 | 431.86 | 16.72% | `0.000000` | `1.00×` |
| 64 | **`pipelined_s2`** | **247.78** | **243.46** | **29.39%** | `0.000000` | **`1.76×`**（相对中转 **`1.91×`**） |

复现命令（Ascend 910B）：

```bash
bisheng --npu-arch=dav-2201 --cce-auto-sync=off -xasc -O2 -std=c++17 \
    "$ROUTE_DIR/references/probes/cv_pipeline_overlap_probe.asc" -o /tmp/cv_probe \
    -I"$ASCEND_HOME_PATH/include" -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lascendc_runtime -ldl -lm
/tmp/cv_probe 20 8
```

### 7.2 MIX 核进阶：冗余小 Cube 消除、Fixpipe 后融合与深队列批量通知（实测探针）

当基础的 `S=2` 双槽重叠仍未压榨到位时，优先排查以下三类高频结构收益项：

#### 7.2.1 消除冗余小 Cube 阶段（迁入 Vector 侧）

A5 侧部分依赖 `L0C→UB` 直通的小规模广播/逐元素外积阶段，迁到 A2 后若仍留在 Cube 侧，会额外付出 `Mmad + Fixpipe→GM + AIV MTE2 + 跨核同步` 四重代价（`aic_mac_ratio` 常仅 `1%–2%`）。将这类低算力密度阶段直接迁入 AIV Vector 侧与相邻向量计算合并，常可一次性砍掉一整个 Cube 阶段、一次 GM 往返与一轮跨核握手。

#### 7.2.2 Fixpipe 硬件后融合与写回带宽天花板

A2 的 `FixpipeParamsV220` 支持在 `L0C → GM` 写回路径上硬件融合 `reluEn = true`（零额外耗时省掉 AIV 侧一整遍 `Relu` 向量指令与同步），在精度允许时还可评估合法降精量化以减半中转字节。同时，单 AIC `Fixpipe<float, float, CFG_ROW_MAJOR>` 存在真实带宽上限（`m=128` 适配 L0C 双缓冲与 `Mmad` 重叠，`m=256` 单缓冲带宽更高约 20%）。

[Fixpipe 带宽与后融合探针](probes/fixpipe_epilogue_probe.asc) 在空闲 Ascend 910B3（`512` 次循环，5 次预热 + 25 次事件计时中位数，全输出逐点核验 `max_err = 0.000000`）上实测：

| 并发 AIC 核数 | 模式（`CFG_ROW_MAJOR`, FP32） | Event 中位数（µs） | 单 AIC 实测带宽（GB/s） | 整片聚合带宽（GB/s） | 最大误差 | 结论 |
|---:|---|---:|---:|---:|---:|---|
| 1 | `m128_n128_norelu`（L0C 双缓冲尺寸） | 244.28 | 137.36 | 137.36 | `0.000000` | 基准 |
| 1 | **`m128_n128_relu`**（开启 `reluEn=true`） | **241.26** | **139.08** | **139.08** | `0.000000` | **零额外耗时**，可直接卸载 AIV ReLU |
| 1 | `m256_n128_norelu`（满 128 KB L0C） | 407.20 | 164.81 | 164.81 | `0.000000` | 单核带宽 +20.0%（与 L0C 双缓冲权衡） |
| 20 | `m128_n128_norelu`（全片并发） | 266.76 | 125.79 | 2515.70 | `0.000000` | 全片 Fixpipe 中转上限 ~2.52 TB/s |
| 20 | **`m128_n128_relu`**（全片并发） | **266.42** | **125.95** | **2518.91** | `0.000000` | **零额外耗时** |
| 20 | `m256_n128_norelu`（全片并发） | 442.64 | 151.61 | 3032.21 | `0.000000` | 全片单缓冲上限 ~3.03 TB/s |

复现命令（Ascend 910B）：

```bash
bisheng --npu-arch=dav-2201 --cce-auto-sync=off -xasc -O2 -std=c++17     "$ROUTE_DIR/references/probes/fixpipe_epilogue_probe.asc" -o /tmp/fixpipe_probe     -I"$ASCEND_HOME_PATH/include" -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lascendc_runtime -ldl -lm
/tmp/fixpipe_probe 20 512
```

#### 7.2.3 超越 `S=2` 的深队列多槽位（`S=4/8`）+ 批量跨核通知 + 延迟 `MTE3` 等待

当单 tile 仅微秒级时，`S=2` 仍需每 tile 支付一次跨核握手与单块抖动阻塞。将环形 staging 队列加深至 `S=8`（例如 2 批 × 4 tile）、每 4 个 tile 合并发一次 `CrossCoreSetFlag/WaitFlag`、在 AIV 侧配合双缓冲预取并把 `WaitFlag<HardEvent::MTE3_V>` 推迟至下一次复用输出 UB 之前，可进一步显著降低端到端核时。

[MIX 深队列批量通知探针](probes/cv_batched_ring_probe.asc) 在空闲 Ascend 910B3（20 AIC / 40 AIV 全片并发，短 tile `128×128×128` FP16 Cube + FP32 Vector，5 次预热 + 25 次事件计时中位数，`max_err = 0.000000`）上实测：

| `tiles/核` | 执行模式 | Event 中位数（µs） | 最小值（µs） | 最大误差 | 相对 `s2_per_tile_sync` |
|---:|---|---:|---:|---:|---:|
| 64 | `s2_per_tile_sync`（`S=2` 逐块通知 + AIV Relu + 即时 MTE3 等待） | 103.00 | 99.62 | `0.000000` | `1.00×` |
| 64 | `s2_relu_delayed`（`S=2` + `Fixpipe reluEn` + 延迟 `MTE3_V`） | 100.56 | 99.28 | `0.000000` | `1.02×` |
| 64 | **`s8_batched4_fused`**（`S=8` 4 块批量通知 + `reluEn` + 延迟 `MTE3_V` + AIV 双缓冲） | **87.48** | **86.04** | `0.000000` | **`1.18×`（-15.1%）** |
| 128 | `s2_per_tile_sync` | 191.38 | 190.26 | `0.000000` | `1.00×` |
| 128 | `s2_relu_delayed` | 189.38 | 187.78 | `0.000000` | `1.01×` |
| 128 | **`s8_batched4_fused`** | **156.42** | **154.66** | `0.000000` | **`1.22×`（-18.3%）** |

复现命令（Ascend 910B）：

```bash
bisheng --npu-arch=dav-2201 --cce-auto-sync=off -xasc -O2 -std=c++17     "$ROUTE_DIR/references/probes/cv_batched_ring_probe.asc" -o /tmp/cv_ring_probe     -I"$ASCEND_HOME_PATH/include" -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lascendc_runtime -ldl -lm
/tmp/cv_ring_probe 20 64 && /tmp/cv_ring_probe 20 128
```

### 7.3 AIV 向量同步合并、归约指令选型与动态 UB 批处理（实测探针）

A2 上 Vector FP32 峰值仅为 Cube FP16 的 `1/32`（约 `9.2` vs `294.9 TFLOP/s`），且 `--cce-auto-sync=off` 下不当的同步或指令选择极易把 `aiv_vec_ratio` / `aiv_scalar_ratio` 推至 `60%–80%`：

1. **外提循环内 `PipeBarrier<PIPE_V>` 并合并逐行 `V_S` 同步**：对相互独立的多行向量操作，禁止在循环体内每行插一次 `PipeBarrier<PIPE_V>()`；对每行标量归约回读，应把每行结果写入 **32 B 对齐的 scratch 槽数组（`scratch[j * 8]`）**，在循环结束后统一做**单次 `SetFlag/WaitFlag<HardEvent::V_S>`** 再批量标量读取，避免每次迭代清空流水。
2. **警惕窄行 `WholeReduceSum` + 跨步 DMA 陷阱**：`WholeReduceSum` 仅适合**宽连续行**单次归约；在窄行或多行需要转置/跨步搬运的场景下，改用**连续向量 `Mul` / `Add` 归约树**吞吐高出 2 倍以上，且避免跨步小粒度 `DataCopy`。
3. **UB 时序原地复用 + 整块批量 `Cast` + 动态批处理 tile**：
   - 将已消费完毕的 UB 缓冲原地复用于下一阶段（如归约后复用为输出 float tile），用单次大块连续 `Cast(..., RoundMode::CAST_RINT, ...)` 替代逐行小块 `Cast`，并尽量将 `Cast` 推迟至元素最少的一端减少 `fp32↔fp16/bf16` 往返；
   - **按实际有效长度动态放大 UB 批处理行数**：切忌按最大静态上限写死极小分批行数；当实际有效列长较小时，动态计算可驻留 UB 的最大批处理行数（使外层循环收敛至 `loopTimes = 1`），可同步压缩同步次数与标量开销。
4. **L2 Cache 驻留与核间负载均衡**：将跨核 staging workspace 按核紧凑循环复用，尽量驻留在 A2 `192 MB` L2 Cache 内避免落 HBM；外层并行任务数 `< 20 AIC` 时应切分长轴/归约轴喂满多核，任务数 `>> 20` 时避免过度切分引入 `SyncAll` 与二阶段归并；非均匀/三角掩码场景优先采用交错任务映射并跳过全无效块。

[AIV 向量同步与归约探针](probes/vec_sync_reduce_probe.asc) 在空闲 Ascend 910B3（40 AIV 全片并发，`256` 次迭代，5 次预热 + 25 次事件计时中位数，`max_err = 0.000000`）上实测：

| 对照项 | 模式 | Event 中位数（µs） | 单迭代（µs） | 最大误差 | 加速比 |
|---|---|---:|---:|---:|---:|
| 循环同步合并（16 独立行 × 128 float） | `per_iter_barrier_vs`（逐行 `PipeBarrier` + 逐行 `V_S` 回读） | 356.20 | 1.3914 | `0.000000` | `1.00×` |
| 循环同步合并（16 独立行 × 128 float） | **`coalesced_barrier_vs`**（外提单屏障 + 32B 槽批量 `V_S`） | **269.32** | **1.0520** | `0.000000` | **`1.32×`（-24.4%）** |
| 向量归约原语（64 行 × 128 float） | `whole_reduce_sum_narrow`（窄行 `WholeReduceSum`） | 147.50 | 0.5762 | `0.000000` | `1.00×` |
| 向量归约原语（64 行 × 128 float） | **`contiguous_add_tree`**（连续向量 `Add` 归约树） | **62.24** | **0.2431** | `0.000000` | **`2.37×`（-57.8%）** |

复现命令（Ascend 910B）：

```bash
bisheng --npu-arch=dav-2201 --cce-auto-sync=off -xasc -O2 -std=c++17     "$ROUTE_DIR/references/probes/vec_sync_reduce_probe.asc" -o /tmp/vec_probe     -I"$ASCEND_HOME_PATH/include" -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lascendc_runtime -ldl -lm
/tmp/vec_probe 40 256
```

### 7.4 A2 确定性累加：`MTE3` 同核原子重排与 `int32` 定点可交换归约（实测探针）

在 DAV_2201 上，实现确定性（逐位可重复）跨任务累加存在两个高频性能/精度陷阱：

1. **内层逐任务全局归约放大**：若为保序而在每个 task 内部执行 `SyncAll` + 全量清零/归约整块大工作区，会产生 $O(\text{tasks} \times W)$ 的灾难性访存与屏障等待；应优先改为**每核私有累加槽按 batch 末尾一次性固定核序归并**，或改为下方数学上顺序无关的方案。
2. **同核在飞 `MTE3` FP32 原子加硬件重排**：实测证实，即便只有一个 AIV 核向同一 GM 地址连续发射多条在飞 `SetAtomicAdd<float>` `DataCopy`，硬件仍可能对其重排，因浮点加法不满足结合律而引发 1-ULP 跨轮抖动。若靠逐行插 `PipeBarrier<PIPE_MTE3>()` 串行化，原子吞吐会暴跌 **3×–5×**。
3. **通用解法 — 可交换 `int32` 定点原子累加**：由于整数加法严格满足交换律与结合律，将累加项按固定 2 的幂次缩放因子（如 $2^{15}$ 或 $2^{16}$）批量 `Muls + Cast<int32_t>(CAST_RINT)` 后执行无逐行屏障的 `SetAtomicAdd<int32_t>()`，末段再按 tile 批量 `Cast<float> + Muls(1/\text{scale})` 反量化，即可在**不复制每核大工作区、不加逐行 MTE3 屏障**的前提下实现 **100% 逐位确定性**（使用时须核算动态范围防止 `int32` 溢出，并在交付文档中注明范围边界）。

[MTE3 原子确定性与定点累加探针](probes/mte3_atomic_determinism_probe.asc) 在空闲 Ascend 910B3（每核 `512` 次累加到 4 行共享 GM 目标，`16` 行 `8 KB` 批量载入，连续 `40` 轮逐字节哈希校验 + 5 预热 / 25 次事件计时中位数）上实测：

| 并发 AIV 核数 | 执行模式 | 40 轮不同哈希数 | Event 中位数（µs） | 最小值（µs） | 相对 FP64 最大误差 | 结论 |
|---:|---|---:|---:|---:|---:|---|
| 1 | `fp32_atomic_unserialized`（无 `PIPE_MTE3` 屏障） | **38 / 40** | 36.82 | 13.60 | `0.000732` | **单核即非确定性**（硬件重排在飞 MTE3 原子加） |
| 1 | `fp32_atomic_barrier`（逐行 `PipeBarrier<PIPE_MTE3>`） | 1 / 40 | 124.98 | 84.20 | `0.000366` | 逐位确定，但串行化慢 **3.4×** |
| 1 | **`int32_fixed_point_atomic`**（缩放 $2^{15}$ 无屏障 `int32` 原子加） | **1 / 40** | **36.24** | 31.46 | **`0.000000`** | **100% 逐位确定，较串行 FP32 快 `3.45×`** |
| 40 | `fp32_atomic_unserialized`（全片并发） | **40 / 40** | 21.20 | 20.08 | `0.000732` | **每轮哈希均不同** |
| 40 | `fp32_atomic_barrier`（全片并发） | 1 / 40 | 114.44 | 113.86 | `0.000366` | 逐位确定，但吞吐暴跌 **5.4×** |
| 40 | **`int32_fixed_point_atomic`**（全片并发） | **1 / 40** | **45.10** | **30.08** | **`0.000000`** | **100% 逐位确定，较串行 FP32 快 `2.54×`（峰值 `3.79×`）** |

复现命令（Ascend 910B）：

```bash
bisheng --npu-arch=dav-2201 --cce-auto-sync=off -xasc -O2 -std=c++17     "$ROUTE_DIR/references/probes/mte3_atomic_determinism_probe.asc" -o /tmp/mte3_atomic_probe     -I"$ASCEND_HOME_PATH/include" -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lascendc_runtime -ldl -lm
/tmp/mte3_atomic_probe 1 512 40 && /tmp/mte3_atomic_probe 40 512 40
```

### 7.5 A2 Level-2 归约隐式同步税与整块向量归约（实测探针）

在 DAV_2201 的基础库实现中，高阶/Level-2 `ReduceSum<float>` 与 `ReduceMax<float>` 在逐行循环调用时会在每次调用内部发射隐式 `V_S / S_V / S_MTE3` 标量同步对，导致 `aiv_scalar_ratio` 飙升至 `45%–85%`。对多行等长规整数据（如每行 `128` 个 float = 2 个 FP32 向量 repeat），改用**两段式批量 `WholeReduceSum / WholeReduceMax`**（按行跨步一次规约所有行的低/高 64-float 半段，再用单条向量 `Add / Max` 合并）可彻底消除隐式标量往返，零误差获得 **4×–9×** 加速。

[Level-2 归约同步税探针](probes/level2_reduce_sync_probe.asc) 在空闲 Ascend 910B3（40 AIV 全片并发，每轮 `32 行 × 128 FP32`，`256` 轮迭代，5 预热 + 25 次事件计时中位数，`max_err = 0.000000`）上实测：

| 并发 AIV 核数 | 执行模式 | Event 中位数（µs） | µs / iter | 最大误差 | 相对逐行 Level-2 |
|---:|---|---:|---:|---:|---:|
| 40 | `level2_reducesum_per_row`（每行调 Level-2 `ReduceSum`） | 398.04 | 1.5548 | `0.000000` | `1.00×` |
| 40 | **`wholereduce_sum_batched`**（批量两段 `WholeReduceSum` + `Add`） | **97.86** | **0.3823** | **`0.000000`** | **`4.07×`** |
| 40 | `level2_reducemax_per_row`（每行调 Level-2 `ReduceMax`） | 712.14 | 2.7818 | `0.000000` | `1.00×` |
| 40 | **`wholereduce_max_batched`**（批量两段 `WholeReduceMax` + `Max`） | **75.28** | **0.2941** | **`0.000000`** | **`9.46×`** |

复现命令（Ascend 910B）：

```bash
bisheng --npu-arch=dav-2201 --cce-auto-sync=off -xasc -O2 -std=c++17     "$ROUTE_DIR/references/probes/level2_reduce_sync_probe.asc" -o /tmp/l2_reduce_probe     -I"$ASCEND_HOME_PATH/include" -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lascendc_runtime -ldl -lm
/tmp/l2_reduce_probe 40 256
```

### 7.6 Mode-2 跨核 Flag 计数信号量、分块通知与 `SyncAll` 解耦（实测探针）

MIX 核调优中常见两难：整批（如 6–8 tile）结束后才通知一次会让 AIC 后段干等，而逐 tile 通知又会拉爆 AIC 标量开销。实测证实：

1. **Mode-2 Flag 具备计数信号量语义**：在避开 `SyncAll` 保留编号（`11..14`，自定义 flag 建议限定在 `0..7`）的前提下，连续多次 `CrossCoreSetFlag<2, PIPE_FIX>(id)` 可被对端等次数的 `CrossCoreWaitFlag(id)` 精确消费，不丢失信号、不死锁；
2. **单次跨核往返约 `1.14 µs`**（单向约 `0.57 µs`）：因此逐 tile 通知 1024 块仅握手本身就高达 **`1,165 µs`**；改用**每 2–4 tile 分块计数通知**既能提前释放 AIC 下一阶段与 AIV 后半段重叠，又能砍掉 **50%–75%** 跨核标量税；
3. **解耦全局 `SyncAll`**：`SyncAll<false>()` 会串联全片 AIC 与 AIV 流水；当 AIC 侧已由 per-core Mode-2 flag 自然保序时，仅在 AIV 侧调用 `SyncAll<true>()`，避免不必要地拖停 AIC。

[Mode-2 跨核计数与通知粒度探针](probes/crosscore_counter_cost_probe.asc) 在空闲 Ascend 910B3（20 AIC / 40 AIV 全片并发，`1024` 步/核，先验证连续 8 次排队计数 `counting_ok=1`，5 预热 + 25 次事件计时中位数）上实测：

| 并发 AIC 核数 | 通知粒度 `chunk` | 跨核往返对数 | Event 中位数（µs） | µs / 往返对 | 排队计数校验 | 相对逐 tile 节省 |
|---:|---:|---:|---:|---:|---:|---:|
| 20 | `1`（逐 tile 通知） | 1024 | 1165.22 | 1.1379 | PASS (`1`) | 基准 |
| 20 | **`2`**（每 2 tile 聚合） | 512 | **590.44** | 1.1532 | PASS (`1`) | **-49.3%** |
| 20 | **`4`**（每 4 tile 聚合） | 256 | **302.96** | 1.1834 | PASS (`1`) | **-74.0%** |
| 20 | **`8`**（每 8 tile 聚合） | 128 | **157.94** | 1.2339 | PASS (`1`) | **-86.4%** |

复现命令（Ascend 910B）：

```bash
bisheng --npu-arch=dav-2201 --cce-auto-sync=off -xasc -O2 -std=c++17     "$ROUTE_DIR/references/probes/crosscore_counter_cost_probe.asc" -o /tmp/cc_counter_probe     -I"$ASCEND_HOME_PATH/include" -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lascendc_runtime -ldl -lm
/tmp/cc_counter_probe 20 1024
```

### 7.7 稀疏不规则访存批量 DMA、紧凑活跃行与 L2 容量自适应遍历序（实测探针）

对无硬件 GM gather/NDDMA 的稀疏/索引访存与大工作集累加类算子，四项通用结构手段在多类算子上反复验证有效：

1. **连续源行批量搬运（8–16 KB/次）**：即便写回端为离散索引行，读入端若源行连续，改逐行 512 B `DataCopy` 为 16–32 行（8–16 KB）一次 MTE2 载入 UB 再流式散写，可砍掉一个数量级的 MTE2 指令与同步发射；
2. **连续索引 span 合并 + 共享索引 super-task 合并**：读侧将相邻连续索引段合并为单次大块 DMA，并将共享相同索引集合的连续小任务合并为一个大 tile 复用读取；
3. **紧凑活跃行列表（compact rowList）后处理**：当有效写入行数远小于整个输出/工作区行数（如长序列稀疏写回 1K/256K 行）且总缓冲溢出 L2 时，预扫描建立紧凑活跃行列表，后处理转换/写回仅遍历活跃行（配合 32B 对齐零填），将 $O(\text{total\_rows})$ 流量降为 $O(\text{active\_rows})$；
4. **基于 `GetCoreMemSize(CoreMemType::L2)` 的 L2 容量自适应遍历序**：对含 GM 原子累加的二维分块遍历，Host Tiling 动态查询片上 L2 容量；当累加目标缓冲字节数超过 L2 容量时，自动切换为以累加目标维为外层的遍历序（提升原子写 L2 合并局部性），未超 L2 时保持输入读复用外层遍历；AIC 与 AIV 必须由同一 tiling 字段同步决定遍历序。

[稀疏批量 DMA 与紧凑活跃行探针](probes/sparse_dma_batch_probe.asc) 在空闲 Ascend 910B3（40 AIV 全片并发，每行 512 B，`active_rows=1024`，`total_rows=262144` [128 MB FP32 → 64 MB FP16]，5 预热 + 25 次事件计时中位数，`max_err = 0.000000`）上实测：

| 对照维度 | 执行模式 | Event 中位数（µs） | 最小值（µs） | 最大误差 | 加速比 |
|---|---|---:|---:|---:|---:|
| 源行批量 DMA（1024 行/核） | `per_row_512b_dma`（逐行 512 B MTE2+MTE3） | 144.02 | 143.02 | `0.000000` | `1.00×` |
| 源行批量 DMA（1024 行/核） | **`batched_16row_8kb_dma`**（16 行 8 KB 批量 MTE2 + 流式散写） | **32.34** | **31.28** | **`0.000000`** | **`4.45×`** |
| 稀疏后处理（1K / 256K 行） | `full_space_post_256k`（全空间 256K 行转换写回） | 68.86 | 67.86 | `0.000000` | `1.00×` |
| 稀疏后处理（1K / 256K 行） | **`compact_active_1k_post`**（紧凑 1K 活跃行转换写回） | **8.96** | **8.40** | **`0.000000`** | **`7.69×`** |

复现命令（Ascend 910B）：

```bash
bisheng --npu-arch=dav-2201 --cce-auto-sync=off -xasc -O2 -std=c++17     "$ROUTE_DIR/references/probes/sparse_dma_batch_probe.asc" -o /tmp/sparse_dma_probe     -I"$ASCEND_HOME_PATH/include" -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lascendc_runtime -ldl -lm
/tmp/sparse_dma_probe 40 1024 262144
```

[L2 容量自适应遍历序探针](probes/l2_traversal_locality_probe.asc) 在空闲 Ascend 910B3（40 AIV 全片并发，`8 × 64 KB` 外维 tile 对 `N × 64 KB` FP32 目标缓冲原子累加，5 预热 + 25 次事件计时中位数，`max_err = 0.000000`）上验证 `GetCoreMemSize(CoreMemType::L2)`（A2 典型 `192 MB`）跨阈值拐点：

| 目标缓冲规模 | 相对 L2（192 MB） | 遍历序 | Event 中位数（µs） | 最小值（µs） | 最大误差 | 加速比 |
|---|---|---|---:|---:|---:|---:|
| `32 MiB`（`512` tiles） | `< L2`（片上常驻） | `m_outer_n_inner` | 149.40 | 147.26 | `0.000000` | `1.00×` |
| `32 MiB`（`512` tiles） | `< L2`（片上常驻） | `n_outer_m_inner` | 139.42 | 133.32 | `0.000000` | `1.07×` |
| `256 MiB`（`4096` tiles） | `> L2`（超出片上 L2） | `m_outer_n_inner`（目标内层抖动） | 3728.68 | 3648.68 | `0.000000` | `1.00×` |
| `256 MiB`（`4096` tiles） | `> L2`（超出片上 L2） | **`n_outer_m_inner`**（目标外层聚合） | **988.50** | **965.68** | **`0.000000`** | **`3.77×`** |

复现命令（Ascend 910B）：

```bash
bisheng --npu-arch=dav-2201 --cce-auto-sync=off -xasc -O2 -std=c++17 \
    "$ROUTE_DIR/references/probes/l2_traversal_locality_probe.asc" -o /tmp/l2_trav_probe \
    -I"$ASCEND_HOME_PATH/include" -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lascendc_runtime -ldl -lm
/tmp/l2_trav_probe 40
```

此外，在大规模 GM 清零（输出/原子工作区零初始化）与共享索引离散读取场景下，两项高回报通用技巧同样值得在首版即落地：

- **`InitUB` 之前使用整块大突发清零（`≥ 16 KB/次`）**：若在主计算 `InitUB` 分配全部工作队列之前执行全局输出/工作区清零（或使用独立临时 UB 段），可独占大片连续 UB 缓冲做 `16 KB–64 KB` 大块 `MTE3` 突发写零，彻底替代零散 `1 KB` 小循环清零；
- **共享索引 super-task 复用读取**：当相邻若干子任务（如 4 个连续子块）共享同一批离散索引目标时，合并为单次读取 + UB 复用消费，直接将离散 MTE2 指令发射与带宽降至 `1/4`。

[大块清零与共享索引复用探针](probes/init_zero_burst_probe.asc) 在空闲 Ascend 910B3（40 AIV 全片并发，5 预热 + 25 次事件计时中位数，`max_err = 0.000000`）上实测：

| 对照维度 | 执行模式 | Event 中位数（µs） | 最小值（µs） | 最大误差 | 加速比 |
|---|---|---:|---:|---:|---:|
| 128 MB 全局清零 | `zero_1kb_burst_128mb`（`1 KB/次` 小块循环清零） | 127.16 | 125.54 | `0.000000` | `1.00×` |
| 128 MB 全局清零 | **`zero_16kb_burst_128mb`**（`InitUB` 前 `16 KB/次` 大块突发清零） | **46.00** | **45.16** | **`0.000000`** | **`2.76×`** |
| 共享索引离散读取 | `gather_per_task_1x`（每子任务独立 gather） | 230.52 | 229.74 | `0.000000` | `1.00×` |
| 共享索引离散读取 | **`gather_supertask_4x_reuse`**（4 子任务合并复用读取） | **61.86** | **61.36** | **`0.000000`** | **`3.73×`** |

复现命令（Ascend 910B）：

```bash
bisheng --npu-arch=dav-2201 --cce-auto-sync=off -xasc -O2 -std=c++17 \
    "$ROUTE_DIR/references/probes/init_zero_burst_probe.asc" -o /tmp/zero_super_probe \
    -I"$ASCEND_HOME_PATH/include" -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lascendc_runtime -ldl -lm
/tmp/zero_super_probe 40
```

### 7.8 Fixpipe 硬件直接量化降精度与多步 L0C 累加（实测探针）

当 `msprof` 显示 `aic_fixpipe` 偏高、或多个连续 K 分块写入同一输出块且下游仅消费半精度（FP16/BF16）数据时，优先启用两项可叠加的硬件能力：

1. **Fixpipe 硬件直接降精度（`QuantMode_t::F322F16` / `F322BF16`）**：在 `L0C (FP32) → GM (ND)` 阶段由 Fixpipe 硬件直接完成格式转换，写回字节数直接减半并省去中间 FP32 workspace 与 AIV 侧 `Cast` 往返；
2. **多步 `L0C` 原地累加（`cmatrixInitVal = false`）**：对沿 K 维切分累加到同一输出 tile 的连续 `Mmad`，仅第 0 步置 `cmatrixInitVal = true`，后续步保持 `cmatrixInitVal = false` 直接在片上 `L0C` 累加，全部 K 步完成后仅触发一次 `Fixpipe`，彻底消除逐 tile `Fixpipe` 排放与跨核/GM 部分和累加。

[Fixpipe 直接量化与 L0C 多步累加探针](probes/fixpipe_quant_l0c_accum_probe.asc) 在空闲 Ascend 910B3（20 AIC 全片并发，256 组 `128×128×128` FP16 矩阵乘，`P2 = 294.912 TFLOP/s`，5 预热 + 25 次事件计时中位数，全输出核验 `max_err = 0.000000`）上实测：

| 执行模式 | Fixpipe 写回频次与精度 | Event 中位数（µs） | 最小值（µs） | 有效 Cube MFU | 最大误差 | 加速比 |
|---|---|---:|---:|---:|---:|---:|
| `per_tile_fp32_fixpipe` | 逐 tile FP32 写回（基准） | 211.36 | 210.90 | 34.45% | `0.000000` | `1.00×` |
| `per_tile_f322f16_quant` | 逐 tile `F322F16` 硬件直接量化写回 | 174.82 | 174.20 | 41.65% | `0.000000` | `1.21×` |
| `accum4_fp32_fixpipe` | 4 步 `L0C` 原地累加 + 末步 FP32 写回 | 117.52 | 117.28 | 61.96% | `0.000000` | `1.80×` |
| **`accum4_f322f16_quant`** | **4 步 `L0C` 累加 + 末步 `F322F16` 直接写回** | **108.40** | **108.12** | **67.18%** | **`0.000000`** | **`1.95×`** |

复现命令（Ascend 910B）：

```bash
bisheng --npu-arch=dav-2201 --cce-auto-sync=off -xasc -O2 -std=c++17 \
    "$ROUTE_DIR/references/probes/fixpipe_quant_l0c_accum_probe.asc" -o /tmp/fp_quant_probe \
    -I"$ASCEND_HOME_PATH/include" -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lascendc_runtime -ldl -lm
/tmp/fp_quant_probe 20
```

### 7.9 Cube 微流水：L0A/L0B 双缓冲、L0C Ping-Pong 与 L1 布局（实测探针）

即便跨核 CV 流水已重叠，若单个 AIC 内部仍按单缓冲串行执行 `MTE1(L1→L0A/L0B) → Mmad(L0C) → Fixpipe(L0C→GM)`，AIC 仍会暴露大量 `MTE1/FIX` 气泡。A2 片上 Cube 缓冲容量为 **`L1 = 512 KB`、`L0A = 64 KB`、`L0B = 64 KB`、`L0C = 128 KB`**，应按三级微流水并行排布：

1. **`L0A / L0B` `2 × 32 KB` 双缓冲**：`Mmad` 消费 `k & 1` 槽位时，`MTE1` 并行预取 `k + 1` 至 `(k + 1) & 1` 槽位（`M_MTE1` 必须走 `AllocEventID` 避开 `TPipe` 预占的 `EVENT_ID0..2`）；
2. **`L0C` `2 × 64 KB` Ping-Pong**：`Fixpipe` 将第 `t` 槽结果排空至 GM 的同时，`Mmad` 并行计算第 `t + 1` 槽（`M_FIX` / `FIX_M` 双事件配对）；
3. **`L1`（512 KB）常驻复载**：跨多输出 tile 复用的热输入常驻 L1，避免重复触发 `GM → L1` `MTE2`。

[Cube L0A/L0B/L0C 双缓冲微流水探针](probes/cube_l0_double_buffer_probe.asc) 在空闲 Ascend 910B3（20 AIC 全片并发，128 组 `128×128×128` FP16 矩阵乘 + FP32 Fixpipe，`P2 = 294.912 TFLOP/s`，5 预热 + 25 次事件计时中位数，`max_err = 0.000000`）上实测：

| 执行模式 | L0A/L0B/L0C 槽位配置 | Event 中位数（µs） | 最小值（µs） | 有效 Cube MFU | 最大误差 | 加速比 |
|---|---|---:|---:|---:|---:|---:|
| `single_buf_serial` | 单槽串行（`MTE1 → Mmad → Fixpipe` 无重叠） | 110.82 | 109.78 | 32.85% | `0.000000` | `1.00×` |
| **`l0ab_l0c_pingpong`** | **`L0A/L0B 2×32 KB` + `L0C 2×64 KB` 双缓冲重叠** | **69.42** | **69.02** | **52.45%** | **`0.000000`** | **`1.60×`** |

复现命令（Ascend 910B）：

```bash
bisheng --npu-arch=dav-2201 --cce-auto-sync=off -xasc -O2 -std=c++17 \
    "$ROUTE_DIR/references/probes/cube_l0_double_buffer_probe.asc" -o /tmp/cube_l0_probe \
    -I"$ASCEND_HOME_PATH/include" -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lascendc_runtime -ldl -lm
/tmp/cube_l0_probe 20
```

### 7.10 MIX 内层细粒度循环禁用高阶 `Matmul::IterateAll()+End()`（实测探针）

在 MIX 核内层按小 tile（如 `128×128×128`）循环执行多次矩阵乘时，若每 tile 都重复调用高阶 `MatmulImpl::SetTensorA/B` + `SetOrgShape` + `SetSingleShape` + `IterateAll<true>` + `End()`，`MatmulImpl` 每次构造/销毁内部队列与重算 tiling 的标量代码会使 `msprof` 中 `aic_scalar_ratio` 飙升至 `50%+`，并打断 L1 常驻复用与 L0A/L0B/L0C 跨 tile 流水重叠。高吞吐 MIX 核应直接基于底层 `DataCopy(Nd2NzParams) + LoadData + Mmad + Fixpipe` 编排（配合 §7.9 `L0A/L0B/L0C` 双缓冲与热输入 L1 驻留）。

[高阶逐 tile Matmul vs 底层直接 Mmad 探针](probes/matmul_hl_vs_lowlevel_probe.asc) 在空闲 Ascend 910B3（20 AIC 全片并发，每核 256 组 `128×128×128` FP16 ND 矩阵乘 → FP32 ND GM，`P2 = 294.912 TFLOP/s`，5 预热 + 25 次事件计时中位数，全输出核验 `max_err = 0.000000`）上实测：

| 执行模式 | 编程层级与缓冲复用 | Event 中位数（µs） | 最小值（µs） | 有效 Cube MFU | 最大误差 | 加速比 |
|---|---|---:|---:|---:|---:|---:|
| `hl_matmul_per_tile_end` | 高阶 `MatmulImpl` 逐 tile `SetShape + IterateAll + End` | 280.24 | 279.02 | 25.98% | `0.000000` | `1.00×` |
| **`ll_direct_mmad_pingpong`** | **底层 `ND2NZ + LoadData + Mmad + Fixpipe` + L1 驻留 + L0 双缓冲** | **136.46** | **135.66** | **53.36%** | **`0.000000`** | **`2.05×`** |

复现命令（Ascend 910B）：

```bash
bisheng --npu-arch=dav-2201 --cce-auto-sync=off -xasc -O2 -std=c++17 \
    "$ROUTE_DIR/references/probes/matmul_hl_vs_lowlevel_probe.asc" -o /tmp/matmul_hl_vs_ll_probe \
    -I"$ASCEND_HOME_PATH/include" -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lascendc_runtime -ldl -lm
/tmp/matmul_hl_vs_ll_probe 20 256
```

### 7.11 遗留 L0 `PipeBarrier<PIPE_M>` 串行化、同核每 Chunk 原子写与 L2 Workspace 预算（实测探针）

两个极易在遗留骨架改造中遗漏的结构杀手（均由 `scripts/scan_a2_perf_antipatterns.py` 静态拦截）：

1. **L0 串行化与 `PipeBarrier<PIPE_M>`**：在单次 `Mmad` 封装内紧贴使用 `SetFlag+WaitFlag` 与 `PipeBarrier<PIPE_M>()` 会把 `MTE1→M→FIX` 彻底串行化；
2. **同核每 chunk `SetAtomicAdd` 写 GM**：同一 AIC 核连续处理的多个 chunk 对同一输出 tile 反复执行原子 `Fixpipe` 写 GM，而非在片上 `L0C` 原地累加（`cmatrixInitVal=(c==0)`）后执行单次无原子写回；
3. **Per-Core Workspace L2 容量硬约束**：在 Host Tiling 显式检查 `usedCoreNum × perCoreWorkspace < 0.5 × GetCoreMemSize(CoreMemType::L2)`（910B 典型 `192 MiB`），避免百 MB 级 per-core 工作区把 L2 命中打成 HBM 抖动，优先用 chunk 级循环槽位（全片 `10–20 MiB`）+ Fixpipe 直接降精；对读带宽受限流式输入可在 512 KB L1 设 `2×64 KB` 双缓冲，对多 tile 累加状态可将相邻 2 tile 合并向量更新并在 L0C 连续累加 2 块后单次 Fixpipe 减半写回字节。

[L0 串行与同核片上累加探针](probes/l0_serial_barrier_and_atomic_accum_probe.asc) 在空闲 Ascend 910B3（20 AIC 全片并发，32 输出 tile × 8 chunks = 256 组 `128×128×128` FP16 矩阵乘，`P2 = 294.912 TFLOP/s`，5 预热 + 25 次事件计时中位数，`max_err = 0.000000`）上实测：

| 执行模式 | L0 流水与 8-chunk 累加方式 | Event 中位数（µs） | 最小值（µs） | 有效 Cube MFU | 最大误差 | 加速比 |
|---|---|---:|---:|---:|---:|---:|
| `serial_pipe_m_atomic_gm` | 单槽串行 + `PipeBarrier<PIPE_M>` + 每 chunk 原子 Fixpipe 写 GM | 265.10 | 264.00 | 27.47% | `0.000000` | `1.00×` |
| `pipelined_l0_atomic_gm` | 去 `PIPE_M` + L0A/L0B/L0C 双缓冲（仍每 chunk 原子 Fixpipe） | 181.54 | 180.22 | 40.11% | `0.000000` | **`1.46×`** |
| **`pipelined_l0c_onchip`** | **L0 双缓冲 + 8-chunk 片上 L0C 累加 + 单次无原子 Fixpipe** | **81.38** | **81.18** | **89.48%** | **`0.000000`** | **`3.26×`** |

复现命令（Ascend 910B）：

```bash
bisheng --npu-arch=dav-2201 --cce-auto-sync=off -xasc -O2 -std=c++17 \
    "$ROUTE_DIR/references/probes/l0_serial_barrier_and_atomic_accum_probe.asc" -o /tmp/l0_atomic_probe \
    -I"$ASCEND_HOME_PATH/include" -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lascendc_runtime -ldl -lm
/tmp/l0_atomic_probe 20 32
```

### 7.12 稀疏索引 8 路展开扫段、单调唯一确定性快路径与双模式隔离（实测探针）

两项面向稀疏索引与确定性模式的通用 A2 硬件事实：

1. **UB 标量扫描必须配合 8 路展开（未展开 UB 读反退化 `2.4×`）**：DAV_2201 上 `LocalTensor::GetValue` 从 UB 读标量的 load-to-use 延迟高于 DCache，将索引搬入 UB 后若仍做 1× 逐元素扫描反而比直接 GM 标量读更慢；必须**批量搬入 UB + 8 路循环展开**掩盖标量延迟，方可同时大幅超越 GM 1× 与 UB 1× 扫描；
2. **运行时“严格单调唯一索引”快路径 + 双模式路径隔离**：在核内/分区确定性散写场景下，先对批内索引做一次线性校验——若严格单调递增（`idx[i] > idx[i-1]`，批内天然无重复目标地址），则走 **16 KB 批量源载入 + 4 路展开无逐行屏障散写 + 仅在 batch 边界放 1 次 `PipeBarrier<PIPE_MTE3>()`**，仅对非单调/重复索引回退安全串行路径；同时严禁让 `det=False` 误绑到重型 `int32` 定点量化/串行归并路径，确保 `det=True` 与 `det=False` 各自走最优通路并满足对称性门禁（`T_det/T_nondet ≤ 1.5×`）。

[稀疏扫段与单调唯一确定性快路径探针](probes/sorted_unique_span_scan_probe.asc) 在空闲 Ascend 910B3（40 AIV 全片并发，Part A：`N=2048` 索引 × `256` 迭代；Part B：`16` batch × `32` 唯一递增行 × `512 B/行`，连续 `40` 轮逐字节 FNV-1a 哈希 + 5 预热 / 25 次事件计时中位数）上实测：

| 对照部分 | 执行模式 | 40 轮不同哈希 / 校验 | Event 中位数（µs） | 最小值（µs） | 加速比 |
|---|---|---|---:|---:|---:|
| Part A（连续段扫描） | `scalar_1x_gm_scan`（GM 1× 标量读） | `spans=293, ok=1` | 2678.04 | 2677.08 | `1.00×` |
| Part A（连续段扫描） | `ub_load_1x_scan`（UB 批量载入但未展开 1× 扫） | `spans=293, ok=1` | 6458.68 | 6454.48 | **`0.41×`（退化 2.4×）** |
| Part A（连续段扫描） | **`ub_load_8x_unrolled_scan`**（UB 批量载入 + 8 路展开） | `spans=293, ok=1` | **1981.26** | **1979.96** | **`1.35×`（较 UB 1× `3.26×`）** |
| Part B（确定性散写） | `det_serial_per_row_barrier`（逐行 `PIPE_MTE3` 屏障） | `1 / 40` (`err=1e-6`) | 169.04 | 166.00 | `1.00×` |
| Part B（确定性散写） | **`det_sorted_unique_fast_path`**（单调唯一 16KB 批载+4×展开+批尾单屏障） | **`1 / 40`** (`err=1e-6`) | **26.32** | **24.94** | **`6.42×`** |

复现命令（Ascend 910B）：

```bash
bisheng --npu-arch=dav-2201 --cce-auto-sync=off -xasc -O2 -std=c++17 \
    "$ROUTE_DIR/references/probes/sorted_unique_span_scan_probe.asc" -o /tmp/sorted_span_probe \
    -I"$ASCEND_HOME_PATH/include" -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lascendc_runtime -ldl -lm
/tmp/sorted_span_probe 40
```

### 7.13 稀疏 Gather DMA 合并边界、`if constexpr` I-Cache 隔离与 AIV 真双缓冲 / `bisheng` 同步配对律

五项在 Ascend 910B3（`DAV_2201`）上反复复现的通用硬件与编译器规律（配套卡片见 `references/patterns/sparse_dma_and_l2_budget.md`、`cv_multislot_pipeline.md`、`aiv_scalar_and_reduction.md`）：

1. **稀疏 Gather DMA 合并的严格正反边界**：
   - **正收益**：仅对 `stride == 1` 连续段生效——AIV 侧连续 `run ≥ 4` 合并为单次 1D burst `DataCopy`，AIC 侧连续 `run ≥ 8` 改走源 GM 直连 `Nd2Nz`；
   - **反模式（禁止）**：对非连续跨步索引（`stride > 1`、`srcStride > 0`）做 2D 跨步 DMA 合并实测比逐行连续 `DataCopy` 慢约 **`2×`**；短连续段（`run == 4`）发 `Nd2Nz` 同样负收益；将单行 gather 过细拆成 `4 × 256 B`（`blockCount=8`）流式 scatter 会使 AIC `MTE2` 单行耗时增加约 **`2.7×`**（分段流式搬运须保证单次 `DataCopy ≥ 512 B` / `blockCount ≥ 16` 或整行直搬）。
2. **模板 tiling key 编译期 `if constexpr` 隔离 + 零 `WEAK` 函数保 16 KB I-Cache**：
   - 不同 tiling key 对应的互斥流水/内存布局分支（如多槽 vs 双槽 L1、别名 vs 非别名 UB）须用 `if constexpr` 编译期裁剪，并用 `readelf -sW` 核验热路径 **`WEAK FUNC == 0`**（避免 `noinline` 造成跨页取指抖动），实测可将 `mix_aic` 体积缩减 ~40%–50%，并将 `aic_icache_miss_rate` / `aiv_icache_miss_rate` 从 `1.6%–2.4%` 压至 **`0.0000`**。
3. **AIV 真双缓冲预取与 `bisheng` 循环标志配对陷阱**：
   - 在 `AIV` 读回-累加/归约循环中，须在独立向量缩放（`Brcb + Mul`）**之前**先发射首块 `oRead[0]` 预取，并在循环内消费 `bi` 之前发射 `bi ^ 1` 预取，消除 `DataCopy → SetFlag → WaitFlag → Add` 假双缓冲串行；
   - **编译器陷阱**：切勿把 `DataCopy + SetFlag<MTE2_V>` 放在 `for` 循环外、而循环内只有 `WaitFlag<MTE2_V>` 无匹配 `SetFlag<MTE2_V>`——即使运行期仅跑 1 轮，`bisheng` 静态同步分析也会因回边未配对而插入保守屏障，导致端到端/内存管线退化 **`1.3×–2.3×`**。
4. **AIC 先算后搬发射序与 AIV 延迟 `MTE3_MTE2` 排空**：
   - Cube 流式循环内先发 `LoadData + Mmad + Fixpipe` 启动计算管线，再发下一块多条 `DataCopy` 预取，消除标量发射阻塞 `PIPE_M`；
   - 非别名 UB 下将行末 `WaitFlag<MTE3_MTE2>` 延迟至下次加载共享读回缓冲前，并对 32B 对齐小块统计量输出改用 `DataCopy` 替代 `DataCopyPad`。
5. **910B3 双层带宽口径（`192 MB` L2 复用 vs 物理 HBM）**：
   - 910B3 HBM2e 理论峰值 `1600 GB/s`、实测超 L2 大块连续 Copy 天花板约 `1234–1245 GB/s`（约 `77.8%` 理论峰值，与 `performance-contract.md` STREAM 探针实测一致）；当工作集 `< 192 MB` 时 `AiCMetrics.L2Cache` 命中率常达 `94%–99%`，瓶颈实际在片上 L2 离散事务总线（`~2.0–2.6 TB/s`）。性能回归必须额外包含超 `192 MB` L2 的大工作集用例，并用 `AiCMetrics.L2Cache` 观测额外 prepack 缓冲是否引起 L2 抖动。

## 8. 收敛与时间盒

- **停滞→强制架构跃迁（Stagnation-to-Pivot）**：单项优化最多 5 轮构建-采集；若 `diagnose_profile.py` 仍有 P0 结构空泡且连续 **2 轮单轮收益均 `<15%`**，禁止继续 Tier-2 局部小补丁，强制在独立 git 分支切入 `tier="structural_pivot"` 架构重构（由 `check_performance.py` 复核）；仅当所有 P0 空泡已清零且连续 3 轮改善 `<3%` 时方可停止。
- 整体：若实测效率低于该档默认门槛（长计算 80% / 长访存 70% / 短 50%）且 `diagnose_profile.py` 仍报告结构性空泡（`work_max_pipe < 65%`、`AIC_SCALAR_OR_SERIAL_STALL`、`AIV_SCALAR_DOMINATED` 或 compute-bound 算子 `aic_mac < 20%`，注意按 §4.0 区分 910B 含等待周期的裸 `scalar_ratio`），**即使已通过下调后的 `min_efficiency`，仍须完成 ≥3–5 轮实质性结构级 A/B 迭代** 直至逼近流水重叠态微探针上限或主硬件流水打满；迭代期用 `1–5 ms` 代表用例秒级闭环，收敛后再一次性跑全量冻结精度与长短序列终测；仍不达标则输出"未达标 + 硬件/探针上限证据"。
- 跨规模双路径分发优于整包回退：当某项结构改动使长序列/大工作集获得 ≥20%（乃至数倍）加速、但短序列小幅回退（>3%）时，**禁止整包回退丢弃长序列收益**，应由 Host Tiling 按工作集字节数 / L2 容量 / 序列长度阈值分发双路径，仅对所有规模均无收益或精度异常的改动执行回退。
- 上限估算：可用 `ops-theoretical-performance-estimation`（注意其当前仅支持 Ascend950 RegBase 级 Vector，**不能直接用于 A2**）；A2 的上限用带宽/算力手算并写明公式与取值来源。

## 9. 报告格式

```markdown
## 性能结果（arch22）
| case | 序列档位 | shape | dtype | 理论最快耗时(us) & 主Bound | 迁移耗时(us) | 理论/实测效率 & 交付系数 | 标杆耗时(us) & 参考加速比 | 关键指标 |
|---|---|---|---|---|---|---|---|---|

## 瓶颈归因
- case 1：MTE2 Bound（aiv_mte2_ratio=0.63），原因：…；已尝试：…；结论：…

## 优化记录
| 改动 | before(us) | after(us) | 改善 | 保留/回退 | 依据 |
|---|---|---|---|---|---|

## 结论
TARGET=met（口径：…）/ not-met（原因 + 上限证据）/ blocked（缺设备或环境）
```
