# 专项采集与解读

| 问题 | 看什么证据 |
|---|---|
| 核间负载不均 | 优先查 Occupancy，按物理核查看耗时和吞吐，再回到分核、尾块和 Tiling。 |
| 算力或带宽限制 | 联合 Roofline、实测耗时及该次调用的工作量判断上限。确认峰值对应 SoC、精度与执行单元。 |
| 访存通路或 L2 瓶颈 | 从 Memory、MemoryL0、MemoryUB 与 L2Cache 确定通路，按本机支持情况再选 MemoryDetail。 |
| 源码热点或 SIMT 停顿 | 查 Source 及工具版本支持的 PcSampling。核对调试符号和原始指令映射，区分采样热点与实际指令耗时。 |
| 指令间隙和同步等待 | 上板按本机支持选择 TimelineDetail、PipeTimeline 或 InstrTimeline，具体看指标兼容性与轨道覆盖。用户要求仿真流水时，由父 Skill 转入专门的 Simulator 分析路径。 |

指标名称、支持组合和附加参数按 SoC、版本和 replay 模式核对。可视化读取真实采集目录，入口见 [msopprof-visualization](msopprof-visualization.md)。采样或流水结果应报告解析范围，跟踪部分核时不能据此判断全核负载。 [官方工具指南](https://gitcode.com/Ascend/msopprof/blob/6a12f17235dca12d62d632ab5e5117c76cb3bd44/docs/zh/user_guide/msopprof_user_guide.md) · [官方仿真数据说明](https://gitcode.com/Ascend/msopprof/blob/6a12f17235dca12d62d632ab5e5117c76cb3bd44/docs/zh/user_guide/msopprof_simulator_performance_data.md)

## 专项结果怎么核对

- **Occupancy 和 Roofline**。解读 Roofline 实测点时，核对工作量、硬件上限和设备耗时。查核间负载时，在离线指南的 `inspect_visualization.py` 命令中，把 `--feature Roofline --field point` 换成 `--feature Occupancy --include-payloads`，按实际采样核解释。Occupancy 的核间负载和 SIMT Warp 活跃情况分别解读。[读取实测点的命令](offline-metric-lookup.md#读已有上板结果) · [专项产物索引](summary.md#查专项指标)
- **PCSampling 和 Warp Stall**：从 Warp Stall 热点和相关源码映射定位指令，报告采样范围和阻塞类别。采样计数与流水跨度分别报告，比例只在同一采样口径内比较。
- **通算流水与多卡**：从原始 timeline 核对 rank、设备、通信与计算轨道。能看到重叠时报告覆盖窗口及实际交集。合并 timeline 前核对时间基准和对应进程。MC²/fork 的正式计时继续遵循父 Skill 的 msprof 路由。
- **仿真 PMSampling**：按官方 Simulator 指南确认版本和芯片。对应波形用于观察内存通路吞吐，仿真周期与上板数据分别归档。当前引用的指南仅列 Atlas A2/A3 支持该参数。
- **工具建议**。若原始报告包含建议，同时记录对应的原始指标及验证方式。缺少关联指标时，将建议标为待核实假设。

## 选择上板采集项

基础耗时先采 `BasicInfo`，逐核计算、访存、流水利用率和冲突采 `Default`。按需增加表中专项采集，具体支持项和拼写从本机帮助确认。分别确认应用重跑的可重复性、Kernel 重放的目标以及 range 重放的 MSTX 区间。使用 range 重放时核对 `--mstx=true` 与所需采集项的兼容性。`--set` 和显式 `--aic-metrics` 二选一，range 重放时按本机支持情况选择指标。 [上板指南](msprof-op-guide.md)

[专项采集和展示](https://gitcode.com/Ascend/msopprof/blob/6a12f17235dca12d62d632ab5e5117c76cb3bd44/docs/zh/user_guide/msopprof_user_guide.md) · [Simulator 指南](https://gitcode.com/Ascend/msopprof/blob/6a12f17235dca12d62d632ab5e5117c76cb3bd44/docs/zh/user_guide/msopprof_simulator_user_guide.md)

## 上板重放模式

| 想测什么 | 参数 | 重放范围和 L2 行为 |
|---|---|---|
| 单个算子的核函数 | `--replay-mode=kernel`（默认） | 每个选中的 Kernel 单独重放，工具会清理 L2 Cache。 |
| 应用中前序算子对目标算子访存的影响 | `--replay-mode=application` | 多次运行整个可执行程序，工具不主动清理 L2 Cache。各次运行应能复现同一目标调用。多卡多算子场景不支持此模式。 |
| 同一条 Stream 上一组连续算子的整体表现 | `--replay-mode=range --mstx=true` | 用 `mstxRangeStartA` 和 `mstxRangeEnd` 成对标记区间，区间不能交叉。工具将区间内的算子作为整体重放，并清理 L2 Cache。 |

对比基线和优化后的耗时、L2 命中率时，两次采集应选择相同的重放模式和目标范围。

**range 的平台与采集项限制。** Atlas A2、Atlas A3 和 Ascend 950PR/950DT 支持范围重放。预热至少 1 次，不能与 `--set` 或 `--kill=true` 一起使用。`MemoryDetail`、`TimelineDetail` 和 `Source` 均不支持范围重放。950PR/950DT 还需排除 `PcSampling`、`Roofline`、`PipeTimeline` 和 `InstrTimeline`。具体组合以安装版本为准。[msopprof 官方上板参数说明](https://gitcode.com/Ascend/msopprof/blob/6a12f17235dca12d62d632ab5e5117c76cb3bd44/docs/zh/user_guide/msopprof_user_guide.md)
