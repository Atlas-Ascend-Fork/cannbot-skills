# 广播模板 Kernel

> **层级**：AscendC 语言适配层，templates/broadcast/。承载广播场景（[../../../../generic/broadcast.md](../../../../generic/broadcast.md)）的 AscendC 搬运指令落地：复制路 DMA 参数换算、广播路 NDDMA 回退重读、CopyOut 判定与参数。切分算法见 [../../../../generic/tiling.md](../../../../generic/tiling.md)；TilingKey/TilingData 见 [../../overview.md](../../overview.md)；接口约束见 [../../datacopy-pad.md](../../datacopy-pad.md) / [../../nddma.md](../../nddma.md)。

## 1 Kernel 概述

广播场景统一骨架：`CalcOffset + if constexpr` 分发（见 [../../kernel-fundamentals.md](../../kernel-fundamentals.md) §4）。复制（轴 = K 输出 = K×R）走 DMA 路，广播（轴 = 1 输出 > 1）走 NDDMA 路；同一算子两类轴可并存（如复制轴走 DMA + 广播轴随路 NDDMA 回退重读，按 [../../../../generic/scene.md](../../../../generic/scene.md) §2.4 场景组合合并）。模板选择键 = CopyMode + ubAxesInBlock。本模板不单设 tiling.md / dag-buffers.md：切分与 buffer 无模板差异（理由同 [../../templates/transpose/kernel.md](../../templates/transpose/kernel.md) §1）。

## 2 DMA 路（复制轴）：栈位 → 指令参数换算

对 [../../../../generic/broadcast.md](../../../../generic/broadcast.md) §3 的栈位表换算。关键点：复制轴 ΔinOffset 在重复周期内 = 0，随路复制由 DMA 分层参数表达——

| 排序位置 | DMA 层 | Size | srcStride（GM 侧，字节） | dstStride（UB 侧） |
|---------|--------|------|------------------------|-------------------|
| 0 | blockLen | 最内轴迭代数 × sizeof(T) | — | — |
| 1 | blockCount | 该轴迭代数 | (Δin[1] − blockLen/sizeof(T)) × sizeof(T) | (outBlocks × alignedBL − blockLen) / UB_BLOCK_BYTES |
| 2+ | loopN | 该轴迭代数 | Δin[k] × sizeof(T)；复制轴周期内为 0 | outBlocks × alignedBL |

记号与对齐修正同 [../../templates/transpose/kernel.md](../../templates/transpose/kernel.md) §2。Δin=0 的复制轴置入 loop 层时 `loopSrcStride = 0`，DMA 硬件循环原地重读随路完成复制。

**CopyOut**：UB 排列 = 输出顺序 → 单次连续写出，`blockCount = Π(所有 ub 内轴迭代数)`、`srcStride = 0`；UB 排列 ≠ 输出顺序 → 带源侧步距消除间隙（[../../datacopy-pad.md](../../datacopy-pad.md) §2.4）。

## 3 NDDMA 路（广播轴）：维度 → 指令参数换算

对 [../../../../generic/broadcast.md](../../../../generic/broadcast.md) §5 的维度排列表换算为 NdDmaLoopInfo 字段；广播轴 ΔinOffset=0 排最内层（位置 0），`loopSrcStride = 0` 实现回退重读（`CAP_ZERO_STRIDE_REREAD` = true，[../../capability-mapping.md](../../capability-mapping.md)）：

```
loopSrcStride[k] = ΔinOffset（元素个数；广播轴 = 0）
loopDstStride[k] = ΔoutOffset（元素个数）
loopSize[k]      = 该轴迭代数（末块覆写为 min(ubFactor, dimSize − o.o × ubFactor)）
```

**示例换算**（示例 (1,A,1,B,C)→(N,A,M,B,C)、ubAxis=0、5 维入栈，o0/o2 为广播轴）：dim0=o4（1, 1）、dim1=o3（C, C）、dim2=o2（**0**, B×C）、dim3=o1（B×C, M×B×C）、dim4=o0.i（**0**, A×M×B×C）；末 block 覆写 dim4 loopSize。

**典型指令片段**（[1, K] → [N, K] 广播）：

```cpp
NdDmaLoopInfo<2> loopInfo{};
loopInfo.loopSrcStride[0] = 1;            // 逐元素前进
loopInfo.loopSrcStride[1] = 0;            // 外层 stride=0 → 回原地址重读
loopInfo.loopDstStride[0] = 1;            // UB 逐元素写
loopInfo.loopDstStride[1] = ubFactor;     // UB 跳过一份
loopInfo.loopSize[0]      = ubFactor;     // 连续读 ubFactor 个
loopInfo.loopSize[1]      = N;            // 重复 N 次
NdDmaParams<T, 2> params{loopInfo, 0};
DataCopy<T, 2>(ubLocal, xGm_[inOff], params);
```

**CopyOut**：UB 数据连续，单次写出 `{1, totalLen × sizeof(T), 0, 0, 0}`。

## 4 指令约束核对清单

- [ ] 复制轴：DMA loop 层 srcStride=0（周期内原地重读），跨周期步进由外层 Δin 表达
- [ ] 广播轴：NDDMA loopSrcStride=0 排最内层 dim；不支持回退重读的语言报告能力缺口
- [ ] NDDMA：单位为元素个数；`NdDmaDci()` 先行；末 block 覆写外层 loopSize（[../../nddma.md](../../nddma.md) §4）
- [ ] DMA：间隙 vs 完整跨度区分（[../../datacopy-pad.md](../../datacopy-pad.md) §2.2）；UB 侧 32B 对齐
- [ ] CopyOut：`blockCount=1, blockLen=总量` 会把对齐填充写出，禁止
