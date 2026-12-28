---
doc_type: case_record
case_id: 20261210-dav3113-rms_norm-inplace_double_buffer
op: RmsNorm
chip: Kirin9030
npu_arch: dav3113
dtype: mixed
shape_pattern: hidden_768_1024_2049_4096_4097
primary_bottleneck: sync
secondary_bottlenecks: [mte2, vector]
verify_level: sim_verified
toolchain_version: CANN 9.2.0 (mobile-station)
---

# Case：RmsNorm — in-place 双缓冲跨 tile 预取消除 MTE2/Vector 零重叠，几何平均提速 1.64×

## 1. 场景与瓶颈现象

- **测试规格**：Kirin9030 / `DAV_3113`，单核（`<<<1>>>`），CANN 9.2.0 mobile-station camodel Simulator，fp16 / fp32 混合，5 条冻结性能用例：

| case | x shape | gamma shape | dtype | epsilon | 备注 |
|---|---|---|---|---|---|
| 1 | `[128, 768]` | `[768]` | fp16 | 1e-6 | 小 shape、对齐 |
| 4 | `[512, 4096]` | `[4096]` | fp32 | 1e-6 | 大 D、对齐、fp32 MTE2 主导 |
| 5 | `[1023, 4097]` | `[4097]` | fp16 | 1e-5 | 非对齐 hidden |
| 9 | `[129, 2049]` | `[2049]` | fp32 | 1e-6 | 非对齐 hidden |
| 15 | `[1, 4, 128, 1024]` | `[1024]` | fp16 | 1e-8 | 4D、小 epsilon |

- **优化前瓶颈（B1，首轮功能正确实现）**：
  - `inQueue` / `outQueue` 均为 `depth=1` 单缓冲，执行流为 `CopyIn(tile) → EnQue → VF(tile) → CopyOut(tile)` 完全串行。
  - trace 中 **`MTE2∩Vector = 0`**，各 pipe 并集占 span **89.3%～99.5%**；Vector pipe 利用率仅 **3.6%～9.7%**，`gap_total ≈ vec_total_cycle`（约 99.9%），说明 Vector 几乎全程空等 MTE2。
  - fp32 大 D（case 4/9）为 MTE2 主导；fp16（case 1/5/15）为 MTE2 与 Vector 接近或 Vector 主导。设计层根因为单缓冲导致搬运、计算、写回无任何重叠，属 `sync` 主瓶颈，次生 `mte2` / `vector` 空档。

## 2. 优化过程与关键改动

- **核心思路**：保留 R1 数值路线（pass1 Σx² → scratch → `LocalMemBar` → pass2 广播应用）、48B tiling、单核与 golden/阈值不变；只改 Kernel outer shell 的 Buffer 形态与 tile 调度——**`inQueue` 改 2 块 ping/pong 双缓冲 + 取消 `outQueue` + y 原位写回 + 显式跨 tile 预取 + 每 slot 反向 WAR 事件**（候选 `C1-O2`，单变量）。
- **关键约束**：`perSlot` 保持 2，使 case4 的 `BS=2` 不被腰斩；若改成 `in/out` 各 depth=2（`perSlot=4`），`4·2·16384=131072 > UB_TOTAL 122880`，物理不可行。Kirin9030 不支持 `Mutex/asc_lock`，in-place 的 `MTE3→MTE2` WAR 必须用显式 `SetFlag/WaitFlag`。

```cpp
// Before (B1: in/out 各 1 块，CopyIn→VF→CopyOut 串行，MTE2∩Vector=0)
pipe.InitBuffer(inQueue, 1, tileRows * rowStrideBytes);
pipe.InitBuffer(outQueue, 1, tileRows * rowStrideBytes);
for (tile = 0; tile < tileCount; ++tile) {
    x = inQueue.AllocTensor<T>();
    CopyIn(x, rowStart, rows);
    inQueue.EnQue(x);
    x = inQueue.DeQue<T>();

    y = outQueue.AllocTensor<T>();
    RmsNormVf<T>(yAddr, xAddr, gammaAddr, sumAddr, ...);
    outQueue.EnQue(y);
    inQueue.FreeTensor(x);

    y = outQueue.DeQue<T>();
    CopyOut(y, rowStart, rows);
    outQueue.FreeTensor(y);
}
```

```cpp
// After (C1-O2: inQueue 2 块 + 取消 outQueue + y 原位写回 + 跨 tile 预取)
pipe.InitBuffer(inQueue, 2, tileRows * rowStrideBytes);   // ping/pong，无 outQueue
// prologue: 先发 tile0 的 CopyIn，使首块搬运可与首轮 VF 重叠
first = inQueue.AllocTensor<T>();
CopyIn(first, 0, TileRowsOf(0));
inQueue.EnQue(first);

for (tile = 0; tile < tileCount; ++tile) {
    x = inQueue.DeQue<T>();                                // slot = tile % 2

    if (tile + 1 < tileCount) {                            // 先预取 tile+1，再算 tile
        if (tile >= 1) WaitFlag<MTE3_MTE2>(evtMte3ToMte2[(tile + 1) % 2]);
        next = inQueue.AllocTensor<T>();
        CopyIn(next, (tile + 1) * tileRows, TileRowsOf(tile + 1));
        inQueue.EnQue(next);
    }

    RmsNormVf<T>(xAddr, xAddr, gammaAddr, sumAddr, ...);   // y 原位写回 x slot
    SetFlag<V_MTE3>(evtVToMte3);
    WaitFlag<V_MTE3>(evtVToMte3);
    CopyOut(x, rowStart, rows);

    if (tile + 2 < tileCount)                              // CopyOut 读完才允许 tile+2 覆写同 slot
        SetFlag<MTE3_MTE2>(evtMte3ToMte2[tile % 2]);
    inQueue.FreeTensor(x);
}
```

- **边界覆盖**：`tileCount==1`（无预取、单趟）、`tileCount==2`（第二轮即末轮）、`lastTileRows==1`、`D%64≠0`、`BS==1` 均由同一循环与 `TileRowsOf()` 覆盖，未改数值路径。

## 3. 量化收益与精度验证

> 采集口径：camodel `total_cycles`（首事件→末事件），warmup=0、formal=1，单次运行；无影响性能口径的非默认编译选项。

同基线 camodel 仿真（`Kirin9030`）：

| 用例 | 基线 B1 (cycles) | 优化后 (cycles) | 提升 | speedup | 关键流水指标变化 | 精度校验 |
|------|----------------:|----------------:|-----:|--------:|----------------|---------|
| 1 (`[128,768]`, fp16) | 34,695 | 23,218 | 33.08% | 1.494× | MTE2∩Vector 0 → 66.2%；向量侧转主导 | PASS |
| 4 (`[512,4096]`, fp32) | 958,077 | 651,298 | 32.02% | 1.471× | MTE2∩Vector 0 → 42.9%；MTE2 仍 73.0% | PASS |
| 5 (`[1023,4097]`, fp16) | 1,270,321 | 639,314 | 49.67% | 1.987× | MTE2∩Vector 0 → 98.6%；Vector 饱和 | PASS |
| 9 (`[129,2049]`, fp32) | 117,352 | 80,342 | 31.54% | 1.461× | MTE2∩Vector 0 → 48.7%；MTE2 仍 72.3% | PASS |
| 15 (`[1,4,128,1024]`, fp16) | 164,542 | 89,488 | 45.61% | 1.839× | MTE2∩Vector 0 → 93.5%；Vector 主导 | PASS |

- **汇总**：5/5 PASS，几何平均 speedup **1.6363×**（几何平均提升 **38.89%**），无单 case 回退。
- **精度**：5 例 `verify_result.py` 全部通过；fp16/fp32 阈值未改，无 mismatch。
- **重叠证据**：`MTE2∩Vector` 由上一轮 0 变为 42.9%～98.6%，证明是真实的跨 tile 预取重叠，而非“只改 depth 未改结构”的伪优化。

## 4. 适用边界与副作用

- **适用范围**：Kirin9030 单核、`dav3113`、行式 reduce + elementwise 的 RmsNorm 类算子；hidden D 从 768 到 4097、fp16/fp32、2D/4D 均验证通过。其他代际需重新核对 UB 容量、事件支持与 `TQue` 行为。
- **退化条件**：
  - case4（fp32 大 D）UB 预算最紧；若改成 `in/out` 各 depth=2（`perSlot=4`）会超 120 KB，必须保持 `perSlot=2` 或回退到 C1b。
  - in-place 的 `MTE3→MTE2` WAR 必须显式补事件；漏掉会读到未写完/未释放数据，且 Kirin9030 无 `Mutex/asc_lock` 可用。
  - 优化后 fp32 大 D 仍为 MTE2 主导（73.0%/72.3%），fp16 转为 Vector 主导（72.1%～98.4%）；继续提速需分别转向 `mte2` 或 `vector` 分册，而不是继续加 Buffer。
- **额外代价**：`inQueue` 2 块与每 slot 1 个 `MTE3_MTE2` 事件、1 个 `V_MTE3` 事件；无 workspace、无额外 GM 往返。

## 5. 升格记录

- **升格状态**：`未升格`（`sync` 分册首条实测 Case；若后续在第二个算子复现同类 in-place 双缓冲跨 tile 预取收益，由维护者评审升格至 [sync/guide.md](../bottlenecks/sync/guide.md)）。
