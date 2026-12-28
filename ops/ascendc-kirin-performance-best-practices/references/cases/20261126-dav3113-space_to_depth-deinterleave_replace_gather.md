---
doc_type: case_record
case_id: 20261126-dav3113-space_to_depth-deinterleave_replace_gather
op: SpaceToDepth
chip: Kirin9030
npu_arch: dav3113
dtype: fp16
shape_pattern: nchw_dcr_block2_4_8
primary_bottleneck: scalar
secondary_bottlenecks: [vector, mte2]
verify_level: sim_verified
toolchain_version: CANN 9.2.0 (mobile-station)
---

# Case：SpaceToDepth — 紧凑 2D DataCopy + 级联 DeInterleave 替代 SetValue 建表与 Gather，最高提速 4.00×

## 1. 场景与瓶颈现象

- **测试规格**：`NCHW`、`DCR` 通道序、`fp16`（按 `uint16_t` 位模式无损重排）、单核（`Kirin9030 / DAV_3113`，`ai_core_cnt=1`）。
  - case 1：`[8, 16, 256, 16]`，`block_size=8` → `[8, 1024, 32, 2]`
  - case 2：`[8, 32, 182, 208]`，`block_size=2` → `[8, 128, 91, 104]`
  - case 3：`[2, 64, 320, 320]`，`block_size=4` → `[2, 1024, 80, 80]`
- **优化前瓶颈（v1 基线）**：
  - 使用 `idxLocal.SetValue(...)` 逐元素标量构建 `uint32_t` 字节偏移表（case 1 仅建表阶段就占满前段 SCALAR ≈99.6%），再调用 MemBase Level-2 `AscendC::Gather` 逐 `(hl, wl)` 重排。
  - **主瓶颈为 `scalar` 下发与编排阻塞**，伴随 `vector` 展开碎片化：
    - trace SCALAR 利用率：case 1 **60.0%**、case 2 **53.7%**、case 3 **77.2%**（裁剪前段）。
    - 细粒度 Gather 导致 VF 碎片严重：case 2 / case 3 的 VF 数高达 **6,144 / 20,480**，Vector 执行阶段利用率 `EX/vec%` 仅 9.0%~14.8%，MTE2 远未打满（case 2 仅 60.2%）。

## 2. 优化过程与关键改动

- **核心思路**：针对 `block_size = 2^k` 的规则重排，彻底移除 `SetValue` 标量建表与 `AscendC::Gather`；改为「固定 `hl` 的紧凑 2D `DataCopy` + `log2(bs)` 级 `AscendC::DeInterleave`（底层映射 `vdintlv`）+ 尽早 `FreeTensor(in)` 释放输入队列与双缓冲重叠」。
  - 固定 `hl` 的紧凑块下标满足 `j = bs * q + wl`，低 `log2(bs)` 位即 `wl`，经过 `log2(bs)` 级 radix-2 `DeInterleave` 即可把各 `wl` 流直接落位到 `outLocal[wl * S]`（天然按输出 `c_out` 升序连续）。
  - case 1（`bs=8`）：按 `(n, hl)` 跨通道聚合全部 `C` 通道（8192 elem/块），3 级 `DeInterleave` 后 1 次 16 KB 连续写回。
  - case 2（`bs=2`）/ case 3（`bs=4`）：按 `(n, c, hl)` 分带（`bh=64 / 32`），分别做 1 级 / 2 级 `DeInterleave`；case 2 输出平面非 32B 对齐保留 `DataCopyPad`，case 3 走对齐 `DataCopy`。

```cpp
// Before (v1: SetValue 逐元素建表 + MemBase Gather，标量与 VF 碎片严重)
for (uint32_t wl = 0; wl < bs; ++wl) {
    for (uint32_t ch = 0; ch < c; ++ch) {
        for (uint32_t ho = 0; ho < outH; ++ho) {
            for (uint32_t wo = 0; wo < outW; ++wo) {
                idxLocal.SetValue(outPos++, ((ch * outH + ho) * w + wo * bs + wl) * ELEM_BYTES);
            }
        }
    }
}
// 随后主循环调用 AscendC::Gather(outLocal, inLocal, idxLocal, ...)
```

```cpp
// After (v2: 紧凑 2D DataCopy + log2(bs) 级 DeInterleave，零建表零 Gather)
// 以 case1 (bs=8, 3 级去交织) 为例：
AscendC::DataCopyParams readParams{blockCount, rowBlocks, rowGapBlocks, 0};
AscendC::DataCopy(inLocal, xGm[srcElem], readParams);
inQueueX.EnQue(inLocal);

inLocal = inQueueX.DeQue<uint16_t>();
// L1: 8192 -> 2x4096；数据进 scratchA 后立即 FreeTensor 释放输入槽位重叠下一轮 MTE2
AscendC::DeInterleave(scratchA, scratchA[l1], inLocal, CASE1_BLOCK_ELEMS);
AscendC::PipeBarrier<PIPE_V>();
inQueueX.FreeTensor(inLocal);

// L2: 2x4096 -> 4x2048
AscendC::DeInterleave(scratchB, scratchB[2U * l2], scratchA, l1);
AscendC::DeInterleave(scratchB[l2], scratchB[3U * l2], scratchA[l1], l1);
AscendC::PipeBarrier<PIPE_V>();

// L3: 4x2048 -> 8x1024，直接落 outLocal[wl * s] 形成连续输出块
for (uint32_t i = 0; i < 4U; ++i) {
    AscendC::DeInterleave(outLocal[i * s], outLocal[(i + 4U) * s], scratchB[i * l2], l2);
}
AscendC::PipeBarrier<PIPE_V>();
```

## 3. 量化收益与精度验证

同基线单次 camodel 仿真（`Kirin9030`，`span_cycles`，6/6 trace `complete`）：

| 用例 | 优化前 (cycles) | 优化后 (cycles) | 加速比 | 关键流水指标变化 | 精度校验 |
|------|---------------:|---------------:|------:|----------------|---------|
| case 1 (`[8,16,256,16]`, bs=8) | 327,681 | 82,016 | **4.00×** (-74.97%) | trace SCALAR 60.0% → 38.8%；trace MTE2 升至 95.6% | PASS (位级一致) |
| case 2 (`[8,32,182,208]`, bs=2) | 1,935,787 | 1,405,657 | **1.38×** (-27.39%) | VF 数 6,144 → 1,024；vector_busy 398K → 100K；SCALAR 53.7% → 30.2%；MTE2 60.2% → 99.7% | PASS (位级一致) |
| case 3 (`[2,64,320,320]`, bs=4) | 3,695,191 | 1,938,310 | **1.91×** (-47.54%) | VF 数 20,480 → 4,608；vector_busy 686K → 287K；SCALAR 77.2% → 37.2%；MTE2 升至 99.1% | PASS (位级一致) |

- 全功能回归：14/14 用例（含非对齐与边界分支）输出与 golden 逐位一致（bitwise identical）。

## 4. 适用边界与副作用

- **适用范围**：`block_size` 为 2 的幂（2/4/8）的规则重排/去交织场景（如 `SpaceToDepth`、`DepthToSpace`、`PixelShuffle` 或规则步长转置）。
- **瓶颈转移与进一步优化空间**：
  - 消除 `scalar` / `Gather` 后，瓶颈已完全转移到 **`mte2` 饱和（case 2 99.7%、case 3 99.1%）**。
  - 当前固定 `hl` 的 2D 跨步读在 `Kirin9030` camodel 上有效读率饱和在 **~25.5 GB/s**（低于连续读可测的 ~30.8 GB/s），且分带使 case 2/3 的 MTE2 事务数达 1,024 / 1,536；大 shape 下进一步提速需转向「整行连续读 + UB 内固定 `hl` 抽取」减少跨步与 MTE2 指令数（详见 [mte2/guide.md](../bottlenecks/mte2/guide.md)）。
- **额外代价**：多级 `DeInterleave` 需要临时 UB `scratchA`/`scratchB`（在 120 KB UB 预算内需控制分带行数 `bh` 以保双缓冲不溢出）；非 2 的幂 `block_size` 仍需保留通用回退路径。

## 5. 升格记录

- **升格状态**：`已升格至 ../bottlenecks/scalar/technique-eliminate_scalar_setvalue_reorder.md`（对应条件 B1：紧凑 2D 读 + 级联 `DeInterleave` 替代建表与 Gather）。
