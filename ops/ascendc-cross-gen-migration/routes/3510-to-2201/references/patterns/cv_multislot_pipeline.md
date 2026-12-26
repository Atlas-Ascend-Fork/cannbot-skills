# 卡片：MIX 多槽环形流水、跨核批量通知与全片核利用

## 触发信号

- `diagnose_profile.py`: `SEVERE_PIPELINE_BUBBLE`、`UNDERUTILIZED_CORES`、`ICACHE_THRASHING`
- `scan_a2_perf_antipatterns.py`: `A2-PERF-04`

## 硬件根因（DAV_2201）

1. **单轴切核欠利用**：按可能为 `1` 的单一外层维度切核导致 20 AIC / 40 AIV 仅启动极少数核。
2. **`S=1` 锁步与逐 tile 跨核通知**：每个 tile AIC 与 AIV 串行等待，且每次 Mode-2 跨核往返本身约 `1.14 µs`，高频小 tile 下仅同步就消耗数毫秒。
3. **循环内全局 `SyncAll<false>()`**：强行串联全片 AIC 与 AIV，制造整段流水空泡。
4. **AIV 小指令缓存（16–32 KB I-Cache）抖动与运行期事件号**：过度内联复制热循环或重复预取分支会将热循环撑爆 AIV I-Cache（`aiv_icache_miss_rate ≥ 0.01` 时实测整算子额外变慢 `35%–70%`，且计算/DMA 管线时间几乎不变）；DAV_2201 `WAIT_FLAG/SET_FLAG` 以立即数编码事件 ID，循环内用运行期三元式索引事件数组会破坏展开与立即数发射。

## 最小结构解法

1. **全片负载均衡切分**：外层维度小或稀疏负载不均时，按子任务 chunk 交错分发至全片可用核，跳过全无效块。
2. **深槽位环形流水（`S=2 → S=4/8`）+ 批量计数通知**：
   - 预留 `S ≥ 2`（高频小 tile 用 `S=4/8`）交替 staging 槽位；自定义跨核 flag ID 限定在 `0..7`（避开 `SyncAll` 保留位 `11..14`）；
   - 利用 Mode-2 Flag 的计数信号量语义每 `2/4` tile 聚合发一次通知（省 `50%–75%` 握手税），共享槽在**最后一个消费者阶段**后立即释放；
   - 将 `WaitFlag<HardEvent::MTE3_V>` 推迟至下一次覆写输出 UB 之前，并开启 `FixpipeParamsV220::reluEn=true` 零耗时后融合。
3. **解耦全局 `SyncAll`**：AIC 侧若已由 per-core Mode-2 flag 自然保序，仅在 AIV 侧调用 `SyncAll<true>()`，避免拖停 AIC；并必测 `steps ∈ {1, S, S+1, 2S+1}` 防止槽位回绕死锁。
4. **生命周期不对称 L1 槽预算 + 编译期 `if constexpr` 路径隔离 + 零 `WEAK` 保 16 KB I-Cache**：对跨两阶段复用的长寿命输入分配 `3` 槽、仅首阶段消费的辅助输入分配 `2` 槽以贴合 `512 KB` L1；由模板 tiling key 区分的互斥路径（如多槽/双槽、别名/非别名 UB、单遍/多遍归约）必须用 **`if constexpr`** 在编译期裁剪对端死代码，配合 `readelf -sW` 确认热路径 **`WEAK FUNC == 0`**（禁在含 `TBuf`/`CrossCore` 的热函数上加 `noinline`），将 `aic_icache_miss_rate` / `aiv_icache_miss_rate` 压至 `0.0000`；保持 `WaitFlag/SetFlag` 事件 ID 为编译期常量。
5. **AIC 先算后搬发射序 + AIV 延迟 `MTE3_MTE2` 排空**：
   - 在 Cube 流式重叠循环中，先发射少量标量指令即可启动的 `LoadData + Mmad + Fixpipe`，再发射下一块的多条 `DataCopy` 预取指令，避免标量核忙于循环发射大量 `DataCopy` 给 `PIPE_M/PIPE_FIX` 制造发射空泡；
   - 非别名 UB 布局下，若输出 cast 缓冲仅与下一轮读回缓冲共享（与后续独立 scratch 缓冲无冲突），将 `WaitFlag<HardEvent::MTE3_MTE2>` 从收尾推迟至下一次真正加载该读回缓冲前，并对 32B 对齐的小块统计量输出直接用 `DataCopy` 替代 `DataCopyPad`，让 `MTE3` 写回与后续 `MTE2` 并行。

## 秒级实测探针（910B3 实测锚点）

- `references/probes/cv_pipeline_overlap_probe.asc`：`S=2` 重叠较 `S=1` **`1.76×`**（较含多余 GM 中转 **`1.91×`**）。
- `references/probes/cv_batched_ring_probe.asc`：`S=8` 4-tile 批量通知 + `reluEn` + 延迟 `MTE3_V` 较 `S=2` 再提速 **`1.22×`**。
- `references/probes/crosscore_counter_cost_probe.asc`：4-tile 聚合通知砍掉 **`74.0%`** 跨核标量握手耗时。
