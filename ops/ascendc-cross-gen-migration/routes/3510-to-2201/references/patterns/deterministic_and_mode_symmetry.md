# 卡片：确定性累加加速与双模式性能对称性（`det=T` vs `det=F`）

## 触发信号

- `diagnose_profile.py` / `check_performance.py`: `DET_MODE_ASYMMETRY`（`T(det=True) / T(det=False) > 1.5×`）
- 重复运行出现 1-ULP 哈希抖动，或 `det=False` 被误绑到重型确定性路径

## 硬件根因（DAV_2201）

1. **同核在飞 `MTE3` FP32 原子加硬件重排**：即使单核连续向同一 GM 地址发射 `SetAtomicAdd<float>` `DataCopy`，硬件重排也会导致浮点非结合性 1-ULP 抖动；逐行插 `PipeBarrier<PIPE_MTE3>()` 会让吞吐暴跌 `3.4×–5.4×`。
2. **双模式路径污染**：为规避旧路径死锁而把 `det=False` 强绑到 `int32` 定点量化 + 全局反量化重路径，会平白增加一次全工作区读写；反之只在 `det=False` 做 tile/Fixpipe 优化、把 `det=True` 留在低效串行路径，会造成 `3×–8×` 模式悬崖。

## 最小结构解法

1. **严格隔离 `det=False` 与 `det=True` 分发路径（禁非确定性误落确定性波次锁）**：若 `det=True` 路径使用了经豁免的循环内 `SyncAll`（`A2-PERF-04`），`det=False` **严禁**回落到同一同步波次路径（在真实分散随机输入上若 `T(det=F) ≈ T(det=T)` 且均偏慢，立即拆出无循环内 `SyncAll` 的异步原子快路径）；`det=False` 不得走不必要的定点量化/串行归并；同时 `det=True` 也必须共享 L0C 重分区、Fixpipe 直接降精（`F322F16/BF16`）与紧凑活跃行后处理。
2. **运行时“严格单调唯一索引”快路径（Sorted-Unique Fast Path）**：对单核/核间分区的确定性离散散写累加，先对批内索引做一次轻量线性校验；若满足 `idx[i] > idx[i-1]`（批内天然无重复地址），直接走 **16 KB 批量源载入 + 4 路展开无屏障原子散写 + 仅在 batch 边界放 1 次 `PipeBarrier<PIPE_MTE3>()`**，仅对非单调/重复索引回退逐行串行安全路径。
3. **跨核竞争高吞吐双方案**：
   - **波次批量 Vector-SIMD mod-32 目标分区 + 零原子 UB RMW 写合并缓存**（大动态范围/防 `int32` 溢出首选）：按固定波次（如 `160` 块/波，整波仅 `1` 次 `SyncAll`）落盘中间块，32 个 AIV 核用向量 `And(u16, 31) + Cast(int16→half) + CompareScalar + 0x5555555555555555ULL` 过滤独占目标桶 `dst % 32 == coreId`，配合 4 槽直接映射 UB 写合并缓存在本地 FP32 累加回写，无任何原子指令即可 100% 比特确定；
   - **可交换 `int32` 定点原子累加**：动态范围可控时缩放 $2^k$ 后 `SetAtomicAdd<int32_t>()` + 末段批量反量化；严禁内层逐 task `SyncAll` + 全工作区清零。
4. **验证门禁与 `det=False` 协同**：`check_cases.py` 仅对显式声明 `inputs.deterministic=false` 且设 `allow_nondeterministic=true` 的原子散写用例放行 1-ULP 跨次哈希差异（仍强制 3 次精度全过），严禁为迎合全量哈希相等而把 `det=False` 降级到慢速确定性路径。

## 秒级实测探针（910B3 实测锚点）

- `references/probes/sorted_unique_span_scan_probe.asc`（Part B, 40 AIV, 40 轮哈希）：单调唯一快路径 **`6.42×`**，`unique_hashes = 1/40`。
- `references/probes/mte3_atomic_determinism_probe.asc`（40 AIV, 40 轮哈希）：`int32` 定点原子较串行 FP32 快 **`2.54×–3.79×`**，`unique_hashes = 1/40`。
- `references/probes/deterministic_partition_scatter_probe.asc`（32 AIV, 4096 行×16 波）：SIMD mod-32 分区 UB RMW + 4 槽写合并缓存达 **`561.7 GB/s`**，`unique_hashes = 1/5`, `max_err = 0.0`。
