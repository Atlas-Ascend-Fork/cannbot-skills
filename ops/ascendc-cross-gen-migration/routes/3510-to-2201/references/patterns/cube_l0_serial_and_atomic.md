# 卡片：Cube L0 串行化、高阶 Matmul 税与片上 L0C 累加

## 触发信号

- `diagnose_profile.py`: `FIXPIPE_DOMINATED_LOW_MAC`、`AIC_SCALAR_OR_SERIAL_STALL`
- `scan_a2_perf_antipatterns.py`: `A2-PERF-01`、`A2-PERF-02`、`A2-PERF-03`

## 硬件根因（DAV_2201）

1. **L0 串行与冗余 `PipeBarrier<PIPE_M>`**：在单次 `Mmad` 前后紧贴 `SetFlag+WaitFlag` 与 `PipeBarrier<PIPE_M>()`，迫使 `MTE1 → M → FIX` 完全串行，实测可把 `aic_mac` 压到 `<10%`。
2. **单核内每 chunk `SetAtomicAdd` 写 GM**：同一 AIC 核连续处理的多个 chunk 对同一输出块反复原子 Fixpipe 写 GM，带来数倍冗余 Fixpipe 流量与 GM 原子拥塞。
3. **内层循环逐 tile 调高阶 `MatmulImpl::IterateAll()+End()`**：每次构造/销毁队列与重算 tiling 引发 `aic_scalar > 50%` 与 `2.05×` 吞吐损失。

## 最小结构解法

1. **底层直编 + L0 双缓冲**：改用 `DataCopy(Nd2NzParams) + LoadData + Mmad + Fixpipe`；配置 `L0A/L0B 2×32 KB` + `L0C 2×64 KB` ping-pong（`M_MTE1` 用 `AllocEventID` 避开 TPipe 预占 `0..2`），常规大块（`M×N ≥ 2048`）删除多余 `PipeBarrier<PIPE_M>()`，仅在极小输出块（`M×N ≤ 1024`，短 `Mmad` 存在同 L0C 写后写冒险）的 K 累加步间保留 `PipeBarrier<PIPE_M>()`。
2. **片上 L0C 原地累加 + 硬件直接降精**：同核多 chunk 累加到同一输出 tile 时，首块 `cmatrixInitVal=true`、后续 `false` 在 L0C 原地累加，末块一次无原子 `Fixpipe` 写回；下游仅消费半精度时开启 `QuantMode_t::F322F16 / F322BF16`。
3. **极小 Cube 卸载与 Pad 行保护**：若某阶段 `aic_mac < 5%` 且 `aic_fixpipe > 50%`（极小维度/广播外积），直接迁入 AIV 向量管线省去 Cube+GM 往返；L1 尾行 padding 若与零权重相乘须确保 pad 区域不含 `NaN/Inf`（一次性清零或复用 L2 热区合法有限行）。

## 秒级实测探针（910B3 实测锚点）

- `references/probes/l0_serial_barrier_and_atomic_accum_probe.asc`（20 AIC, 8 chunks）：去 `PIPE_M` 串行+L0 双缓冲 **`1.46×`**（MFU `27.5%→40.1%`），叠加 8-chunk 片上 L0C 累加 **`3.26×`**（MFU **`89.48%`**, `max_err=0`）。
- `references/probes/matmul_hl_vs_lowlevel_probe.asc`：底层直编相对逐 tile `MatmulImpl` **`2.05×`**。
- `references/probes/fixpipe_quant_l0c_accum_probe.asc`：4 步 L0C + `F322F16` **`1.95×`**。
