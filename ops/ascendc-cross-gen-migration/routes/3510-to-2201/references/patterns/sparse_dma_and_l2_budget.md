# 卡片：稀疏批量 DMA、紧凑活跃行与 A2 `192 MB` L2 容量预算

## 触发信号

- `diagnose_profile.py`: `AIV_DMA_BOUND`、`L2_WORKSPACE_OVERFLOW`、`L2_WORKSPACE_PRESSURE`
- `scan_a2_perf_antipatterns.py`: `A2-PERF-07`、`A2-PERF-09`、`A2-PERF-10`

## 硬件根因（DAV_2201）

1. **无硬件 GM gather / NDDMA 下的指令发射瓶颈**：逐行 `512 B` 小 `DataCopy` 导致 `MTE2/MTE3` 发射饱和而非带宽饱和。
2. **Per-Core Workspace 撑爆 `192 MB` 片上 L2**：当 `usedCoreNum × perCoreWorkspace` 逼近或超过 `GetCoreMemSize(CoreMemType::L2)`（910B 典型 `192 MiB`），跨核 staging / scatter workspace 会从片上 L2 命中跌落到 HBM 抖动，产生 `2×–4×` 性能悬崖。
3. **Fixpipe `512 B` 基址与行步长对齐悬崖**：CANN `GetUserWorkspace()` 仅保证 `32 B` 对齐而非 `512 B`；当 `Fixpipe` 目标 GM 基址偏移 `+32 B` 或 FP32 `dstStride` 非 `512 B`（128 float）倍数（如 `144` float = `576 B`）时，实测触发 **`3.0×–5.4×`** 静默吞吐悬崖。

## 最小结构解法

1. **Workspace L2 容量硬预算（`totalWorkspace < 0.5 × L2`）**：在 Host Tiling 中显式核算 `usedCoreNum × perCoreWorkspace`；禁止按全序列长给每核分配百 MB 级私有工作区，改用 **chunk 级循环槽位**（如 `128` 行复用槽，全片控制在 `10–20 MiB`）+ Fixpipe 直接降精（FP32→FP16/BF16 再减半字节）。
2. **L2 自适应遍历序**：对大规模 GM 原子累加，查询 `GetCoreMemSize(CoreMemType::L2)`——当累加目标超过 L2 时切换为“累加目标维在外层”以提升 L2 写合并局部性，未超 L2 时保持输入读复用外层（AIC/AIV 须由同一 tiling 字段驱动）。
3. **四项稀疏 DMA 组合拳**：
   - 连续源行按 **8–16 KB（16–32 行）**一次 `DataCopy` 载入 UB 再流式散写；
   - 连续索引合并为单次 span DMA，共享同批索引的相邻子任务合并为 super-task 复用读取；
   - 活跃行数远小于总缓冲时，预扫描生成紧凑活跃行列表（compact `rowList`），后处理仅处理活跃行；
   - 全局输出/工作区零初始化在 `InitUB` 前用 **≥16 KB/次**大块突发写零完成；
   - **稀疏行直搬 L1 NZ 绕过逐行 `Nd2NzParams(n=1)`**：用 `DataCopyParams{D/16, 1, 0, N-1}`（4 路展开）把稀疏连续行直写 L1 NZ 槽，实测较逐行 `Nd2NzParams(n=1)` 快 **`3.32×`**（`1062 GB/s`）；UB ping-pong 搬运缓冲行数须 `< halfRows`（避免 `bufRows == totalRows` 退化为单批 `MTE2→MTE3` 串行）。
   - **稀疏 Gather DMA 合并边界与拆分反模式（910B3 实证）**：
     - 仅对**严格连续（`stride == 1`）**段做合并：AIV 侧连续 `run ≥ 4` 合并为单次 1D burst `DataCopy`，AIC 侧连续 `run ≥ 8` 走源 GM 直连 `Nd2Nz`；
     - **禁止 2D 跨步 DMA（`stride > 1`、`srcStride > 0`）**合并随机/跨步离散行——910B3 上对离散行使用 2D 跨步 `DataCopy` 实测反慢约 **`2×`**；极短连续段（如 `run == 4`）发 `Nd2Nz` 同样慢于直接逐行 scatter；
     - **禁止过细拆块流式 scatter**：将单行 gather 拆成多段窄块（如 `4 × 256 B` / `blockCount=8` 替代整行 `1 KB` / `blockCount=32`）会使 AIC `MTE2` 单行开销暴涨约 **`2.7×`**；按段流式回填时单次 `DataCopy` 至少保持 `≥ 512 B`（`blockCount ≥ 16`）或整行直搬。
4. **Workspace `512 B` 双对齐与双层带宽观测铁律**：核内强制 `wsBase = (ws + 511) & ~511`，每核步长按 `512 B` 向上对齐，且 `Fixpipe` FP32 `dstStride` 按 `128` 元素（`512 B`）对齐（非 128 倍数块宽如 `144` 补齐步长至 `256`）；评估带宽上限须区分“`< 192 MB` L2 命中态（命中率常达 `94%–99%`，逻辑 IO 可达本机连续 HBM Copy 天花板 `~1.2 TB/s` 甚至更高，真实瓶颈在 L2 离散事务总线 `~2.0–2.6 TB/s`）”与“`> 192 MB` 超 L2 物理 HBM 态”，必须覆盖超 L2 工作集用例并用 `AiCMetrics.L2Cache` 核对 prepack 缓冲是否把 L2 顶穿。

## 秒级实测探针（910B3 实测锚点）

- `references/probes/sparse_dma_batch_probe.asc`：16 行 8 KB 批量读 **`4.45×`**；紧凑活跃行后处理 **`7.69×`**。
- `references/probes/l2_traversal_locality_probe.asc`：256 MiB 超 L2 时目标外层遍历 **`3.77×`**。
- `references/probes/init_zero_burst_probe.asc`：16 KB 突发清零 **`2.76×`**；4× super-task 复用读 **`3.73×`**。
- `references/probes/fixpipe_512b_alignment_probe.asc`：Fixpipe 基址 `+32B` 慢 **`3.19×–5.42×`**；行步长 `576B` 相对 `1024B` 慢 **`3.01×`**。
- `references/probes/sparse_l1_nz_direct_gather_probe.asc`：直搬 `DataCopyParams{32,1,0,N-1}` 较逐行 `Nd2NzParams(n=1)` 快 **`3.32×`**（`1062.7 GB/s`, `max_err=0`）。
