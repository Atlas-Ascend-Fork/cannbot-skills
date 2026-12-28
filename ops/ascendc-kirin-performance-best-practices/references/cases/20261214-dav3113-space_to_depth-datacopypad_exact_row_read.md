---
doc_type: case_record
case_id: 20261214-dav3113-space_to_depth-datacopypad_exact_row_read
op: SpaceToDepth
chip: Kirin9030
npu_arch: dav3113
dtype: mixed
shape_pattern: non_aligned_last_dim
primary_bottleneck: mte2
secondary_bottlenecks: [memory-capacity]
verify_level: sim_verified
toolchain_version: CANN 9.2.0
---

# Case：SpaceToDepth — DataCopyPad 精确有效行长读 + UB 硬件 dstStride 补齐消除非对齐冗余流量

## 1. 场景与瓶颈现象

- **测试规格**：`NCHW`、`DCR` 通道序、`fp32`/`fp16`、`block_size ∈ {2, 4, 8}`、行字节宽 `W * elemSize` 非 32B 对齐（典型用例 `[6, 64, 336, 242]`，`fp32`，`block_size=2`，`W * elemSize = 968 B`，`968 % 32 = 8`）、单 AICore（`Kirin9030 / DAV_3113`）。
- **优化前瓶颈**：
  - Kirin 无 L2 Cache，GM 流量直接受 `28 B/cyc` 共享读写带宽限制；`[6, 64, 336, 242]` (`fp32`) 理论有效双边流量对应下界为 `8,921,088 cycles`。
  - 原实现在 `W * elemSize` 非 32B 对齐时按补齐后的行宽从 GM 多读无效尾字节，叠加跨行搬运放大了 MTE2 总读字节数，实测 `9,192,192 cycles`（超出物理下界 `+271,104 cycles`）。

## 2. 优化过程与关键改动

1. **利用 `dav3113` `DataCopyPad` GM→UB 硬件补齐语义精确读**：
   - 在 `dav3113`（`dav_l311`）上，`DataCopyPad` GM→UB 按 `blockLen`（字节）只从 GM 读取精确有效数据，目的 UB 行间步长按 `AlignUp32(dstStride * 32 + blockLen)` 前进。
   - 设定每行 `blockLen = W * es`（精确有效字节）、`srcStride = (bs - 1) * W * es`（跳过相邻子行）；当 `W * es` 非 32B 对齐时，令 `qw = AlignUp(outW, 32 / es)`、`slotElems = qw * bs`（同时保证 `slotElems * es` 为 32B 倍数且 `slotElems % bs == 0`，使跨行级联 `DeInterleave` 下标映射不变），并设置 `dstStride = (slotElems * es - AlignUp32(W * es)) >> 5`，由硬件在 UB 侧自动对齐行槽，彻底消除 GM 侧无效读流量。
2. **配套 UB→GM 写回与 `DeInterleave` 组槽 32B 对齐兜底**：
   - 非对齐行写回沿用 UB→GM `DataCopyPad(blockCount=hCnt, blockLen=outW*es, srcStride=0, dstStride=0)`，自动按 `AlignUp32(outW * es) = qw * es` 跳过 UB 侧行槽尾填充。
   - 级联 `DeInterleave` 的每一级输出/中间组槽偏移（`slotOut`、`slotA`、`slotB`）统一执行 `AlignUp32(...)`，避免小/奇维度（如 `cCnt * hCnt` 为奇数）出现非 32B 对齐目的地址导致精度错误。

```cpp
// Before：非 32B 对齐行按补齐宽度从 GM 多读无效字节，放大 MTE2 流量
const uint32_t alignedRowBytes = AlignUp32(w * es);
DataCopyExtParams params(hCnt, alignedRowBytes, ...); // 从 GM 多读 padding 字节
```

```cpp
// After：GM 侧只读精确 W*es 有效字节，UB 侧靠 dstStride（32B 单位）硬件跳槽补齐
const uint32_t m = (es == 4U) ? 8U : 16U;                       // 32 / es
const uint32_t qw = (outW + m - 1U) & ~(m - 1U);                // 组行槽元素数（32B 对齐）
const uint32_t slotElems = qw << log2bs;                        // slotElems % bs == 0
const uint32_t dstStrideDb = (slotElems * es - AlignUp32(w * es)) >> 5;

DataCopyExtParams params(static_cast<uint16_t>(hCnt), w * es, (bs - 1U) * w * es, dstStrideDb, 0U);
DataCopyPadExtParams<uint8_t> padParams(false, 0U, 0U, 0U);
DataCopyPad(dstUb, xGm[srcBase], params, padParams);            // GM 零冗余读
```

## 3. 量化收益与精度验证

> 采集口径：Kirin9030 Simulator（CANN 9.2.0）camodel `total_cycles`，单次串行采集，NPU `-O3`。

| 用例 (NCHW, dtype, bs) | 优化前 (cycles) | 优化后 (cycles) | 加速比 | 关键流水指标变化 | 精度校验 |
|---|---:|---:|---:|---|---|
| `[6, 64, 336, 242]`, `fp32`, `bs=2` | 9,192,192 | 8,928,704 | **1.03×** (−2.87%, −263,488 cyc) | 消除非 32B 行宽冗余 GM 读；距 28 B/cyc 物理下界 `8,921,088` 仅 `+7,616` (+0.085%) | PASS (`mismatch=0`) |

- **回归与边界验证**：同批非对齐大用例 `[3, 64, 62, 402]` (`fp32, bs=2`, `W*es=1608 B`) 实测 `1,371,126 cycles`（显著优于基线 `1,735,670`）；全量 34 条仿真用例（含多种非对齐与奇数小尺寸边界）全部 bit-exact `mismatch=0`。

## 4. 适用边界与副作用

- **适用范围**：`dav3113` 上末维字节宽非 32B 对齐、且受 GM 读带宽限制的 2D/跨步搬运重排算子（如 `SpaceToDepth`、`DepthToSpace`、跨步切片/转置等）。
- **退化与约束条件**：
  - **UB 容量轻微放大**：非对齐时 UB 行槽由 `W` 扩大为 `AlignUp(outW, 32/es) * bs`，在 `outW` 很小的窄行场景下会降低单 tile 可容纳的行数 `bh`，需在 Tiling 预算中以 `slotElems`（而非 `W`）计算 UB 占用。
  - **跨代际语义差异**：`dstStride` 单位与 `AlignUp32(dstStride * 32 + blockLen)` 补齐语义依赖 `dav3113`（`dav_l311`）硬件实现，迁移至其他代际前须核对对应 `DataCopyPad` 实现头文件。
  - **非对齐通道聚合禁止**：非对齐行写回时不可跨通道合并成单突发，须按通道循环写出；且 `DeInterleave` 目的组偏移必须按 `AlignUp32(cCnt * hCnt * qw * es)` 计算，不可漏掉对齐补齐。
- **额外代价**：prologue 增加少量行槽参数计算（纯移位/位掩码，O(1) 开销）。

## 5. 升格记录

- **升格状态**：`未升格`（仅由经验库维护者评审升格后回填链接）。
