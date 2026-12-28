---
doc_type: case_record
case_id: 20261214-dav3113-space_to_depth-explicit_event_multislot_pipeline
op: SpaceToDepth
chip: Kirin9030
npu_arch: dav3113
dtype: mixed
shape_pattern: nchw_dcr_pow2_blocksize
primary_bottleneck: sync
secondary_bottlenecks: [mte2, memory-capacity, startup-and-balance]
verify_level: sim_verified
toolchain_version: CANN 9.2.0
---

# Case：SpaceToDepth — 单平坦 UB 多输入槽 + 显式事件号三级流水与首级提前释放，最高降 37.6%

## 1. 场景与瓶颈现象

- **测试规格**：`NCHW`、`DCR` 通道序、`fp16` / `fp32`（按 `uint16_t` / `uint32_t` 位模式无损重排，bit-exact `mismatch=0`）、`block_size ∈ {2, 4, 8}`、单 AICore（`Kirin9030 / DAV_3113`，用户可用 UB 预算约 `118 KB`）。
- **优化前瓶颈**：
  - 基线实现已采用 `DataCopyPad` + 级联 `DeInterleave` 替代标量建表/Gather，但仍使用 `TQue` 双缓冲与 tile 边界同步；
  - 在 `block_size=4/8` 或宽通道大张量场景下，GM 读（MTE2）、多级 `DeInterleave`（Vector）与 GM 写（MTE3）跨 tile 存在明显串行空档，`[4, 8, 312, 392]` (`fp32, bs=8`) 实测 `1,808,221 cycles`，`[8, 16, 128, 128]` (`fp16, bs=8`) 实测 `431,464 cycles`（远高于 Simulator `28 B/cyc` DDR 读写共享下界 `299,593 cycles`）。

## 2. 优化过程与关键改动

1. **单平坦 UB 分区与自适应 3 输入槽**：
   - 放弃独立 `inQueue`/`outQueue`，在 `118 KB` 预算内规划 `inDepth` 个输入槽 + 2 个输出槽 + 1 个级联 `work` 槽；当 `3 * ubIn + 2 * ubOut + ubWork ≤ 118 KB` 时自动将 `inDepth` 从 `2` 提升至 `3`，拉深 MTE2 预取提前量。
   - 均衡切分 `bh`/`bc`（按 `hChunks`/`cChunks` 均分 `outH`/`C` 减少小尾块），对齐且满 `outH` 时合并多通道为单突发 UB→GM 写回。
2. **显式硬件事件号三级流水 + 首级提前释放输入槽**：
   - 用显式 `SetFlag`/`WaitFlag`（`V_MTE2`、`MTE2_V`、`V_MTE3`、`MTE3_V`）按槽位编号独立同步；
   - 在多级 `DeInterleave`（`bs=4/8`）中，**第 1 级一完成立刻 `SetFlag<V_MTE2>(curInS)` 提前释放输入槽**，不再等待后两级级联完成，让下一次 MTE2 预取与后续 Vector 级联及 MTE3 写回全程重叠。
3. **单循环统一驱动（避免手工拆段）**：
   - 用单一主循环承载 `lead` 步纯预取 → 稳态（消费+预取+写回）→ 排空，由编译器自动做 peeling/旋转；每步先消费释放 `curInS` 再预取复用 `preInS`，保证 `step == inDepth` 时无死锁。

```cpp
// Before：依赖 TQue 队列边界，整 tile 多级 DeInterleave 完成后才释放输入缓冲
auto inL = inQueue.DeQue<T>();
auto outL = outQueue.AllocTensor<T>();
CascadeDeInterleave(outL, workL, inL, bs, mElems); // 全部级联结束才 FreeTensor
inQueue.FreeTensor(inL);
outQueue.EnQue(outL);
```

```cpp
// After：平坦 UB + 自适应 inDepth=3 输入槽 + 第 1 级完成即提前释放 V_MTE2
const uint32_t inDepth = (3U * ubInBytes + 2U * ubOutBytes + ubWorkBytes <= UB_BUDGET) ? 3U : 2U;
// 单循环内：先消费释放输入槽 -> 再预取下一输入槽 -> 写回输出槽
if (consume) {
    WaitFlag<HardEvent::MTE2_V>(curInS);
    WaitFlag<HardEvent::MTE3_V>(outS);
    // Cascade 第 1 级读完 inL 后立刻 SetFlag<HardEvent::V_MTE2>(curInS)，末级后 SetFlag<HardEvent::V_MTE3>(outS)
    DoCascade(inView, outView, workView, bs, mElems, slotOut, curInS, outS, i);
}
if (step < totalTiles) {
    WaitFlag<HardEvent::V_MTE2>(preInS);
    CopyInP(ubBase[preInS * ubInBytes], pre, ...);
    SetFlag<HardEvent::MTE2_V>(preInS);
}
if (consume) {
    WaitFlag<HardEvent::V_MTE3>(outS);
    CopyOutP(ubBase[inDepth * ubInBytes + outS * ubOutBytes], cur, ...);
    SetFlag<HardEvent::MTE3_V>(outS);
}
```

## 3. 量化收益与精度验证

> 采集口径：Kirin9030 Simulator（CANN 9.2.0）camodel `total_cycles`（NPU 编译开启 `-O3`，单次串行采集；`[8,16,128,128]` 取 5 次独立连测中位数）。优化后包含配套的平坦函数与头尾精简，下表展示端到端同口径对比。

| 用例 (NCHW, dtype, bs) | 优化前 (cycles) | 优化后 (cycles) | 加速比 | 关键流水指标变化 | 精度校验 |
|---|---:|---:|---:|---|---|
| `[4, 8, 312, 392]`, `fp32`, `bs=8` | 1,808,221 | 1,127,910 | **1.60×** (−37.6%) | 三级流水消除跨 tile 气泡，MTE2/V/MTE3 全程重叠 | PASS (`mismatch=0`) |
| `[1, 32, 416, 416]`, `fp16`, `bs=8` | 1,191,003 | 796,435 | **1.50×** (−33.1%) | `inDepth=3` 预取叠加均衡切块 | PASS (`mismatch=0`) |
| `[8, 16, 128, 128]`, `fp16`, `bs=8` | 431,464 | 302,716 | **1.43×** (−29.8%) | 5 连测 `302,711~302,739`；稳态 DMA 窗口 `299,842` 达 28 B/cyc 下界 `99.92%` | PASS (`mismatch=0`) |
| `[4, 64, 96, 96]`, `fp32`, `bs=8` | 932,892 | 677,023 | **1.38×** (−27.4%) | 显式事件流水消除 `TQue` 串行空档 | PASS (`mismatch=0`) |
| `[2, 16, 256, 256]`, `fp32`, `bs=4` | 670,906 | 602,336 | **1.11×** (−10.2%) | 距 28 B/cyc 物理下界 `599,186` 仅 `+0.53%` | PASS (`mismatch=0`) |
| `[4, 32, 160, 160]`, `fp32`, `bs=2` | 940,581 | 938,956 | **1.002×** (−0.2%) | 原已贴紧下界 `936,229`，零回归且小幅改善 | PASS (`mismatch=0`) |

- **全量回归**：49 条功能与边界用例 100% PASS（34 条仿真 bit-exact `mismatch=0` + 15 条非法参数校验拒绝）；24 条冻结性能用例原已通过的 19 条零回归。

## 4. 适用边界与副作用

- **适用范围**：`dav3113` 单核访存/重排类算子，具备多级片上 Vector 处理（读入后首级即可消费完输入缓冲）且 UB 容量可容纳 `inDepth ≥ 2` 输入槽 + 双输出槽的场景。
- **退化与反例边界**：
  - **手工拆分 2/3 段流水主循环反劣化**：实测将单循环手工拆成 prologue/steady/epilogue 2 段或 3 段会复制循环体并放大冷 ICache 足迹，在 `[8, 16, 128, 128]` 上反而劣化 `+544 ~ +1,382 cycles`；应保持单一主循环交由编译器做 peeling。
  - **UB 容量紧张时回退 2 槽**：单 tile 较大导致 `3*ubIn + 2*ubOut + ubWork > UB_BUDGET` 时须回退 `inDepth = 2`，不可压缩单块过小引发碎片搬运。
  - **级联 `work` 单缓冲 WAR 保护**：`bs=4` 时 `work` 单缓冲被前一 tile 第 2 级读取，新 tile 写入前须插 `PipeBarrier<PIPE_V>()` 防写后读冲突；排空段须对全部 `inDepth` 个 `V_MTE2` 与 2 个 `MTE3_V` 配对 `WaitFlag`，防止硬件事件泄漏。
- **额外代价**：需自行管理 UB 字节偏移与事件号配平，且 `DeInterleave` 各输出/中间槽位偏移必须保持 32B 对齐。

## 5. 升格记录

- **升格状态**：`未升格`（仅由经验库维护者评审升格后回填链接）。
