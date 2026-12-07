# 切片模板 Kernel

> **层级**：AscendC 语言适配层，templates/slice/。承载切片场景（[../../../../generic/slice.md](../../../../generic/slice.md)）的 AscendC 搬运指令落地：连续切片 DMA 参数换算、跳读切片 NDDMA 参数换算、CopyOut 判定与参数。切分算法见 [../../../../generic/tiling.md](../../../../generic/tiling.md)；TilingKey/TilingData 见 [../../overview.md](../../overview.md)；接口约束见 [../../datacopy-pad.md](../../datacopy-pad.md) / [../../nddma.md](../../nddma.md)。

## 1 Kernel 概述

切片场景统一骨架：`CalcOffset + if constexpr` 分发（见 [../../kernel-fundamentals.md](../../kernel-fundamentals.md) §4）。尾轴 stride=1 走 DMA 路，尾轴 stride>1 走 NDDMA 路（[../../../../generic/scene.md](../../../../generic/scene.md) §2.2 闸门 2 尾轴跳读条件）。begin 偏移只在 `CalcOffset` 的 inOffset 中一次性加入，不进任何 stride 参数。模板选择键 = CopyMode + ubAxesInBlock。本模板不单设 tiling.md / dag-buffers.md：切分与 buffer 无模板差异（理由同 [../../templates/transpose/kernel.md](../../templates/transpose/kernel.md) §1）。

## 2 DMA 路（连续切片）：栈位 → 指令参数换算

对 [../../../../generic/slice.md](../../../../generic/slice.md) §3 的栈位表换算。begin 偏移计入 inOffset 基地址（`xGm_[inOff]`），不影响 srcStride：

| 排序位置 | DMA 层 | Size | srcStride（GM 侧，字节） | dstStride（UB 侧） |
|---------|--------|------|------------------------|-------------------|
| 0 | blockLen | 最内轴迭代数 × sizeof(T) | — | — |
| 1 | blockCount | 该轴迭代数 | (Δin[1] − blockLen/sizeof(T)) × sizeof(T) | (outBlocks × alignedBL − blockLen) / UB_BLOCK_BYTES |
| 2+ | loopN | 该轴迭代数 | Δin[k] × sizeof(T) | outBlocks × alignedBL |

记号与对齐修正同 [../../templates/transpose/kernel.md](../../templates/transpose/kernel.md) §2。

**CopyOut**：UB 排列 = 输出顺序 → 单次连续写出，`blockCount = Π(所有 ub 内轴迭代数)`、`srcStride = 0`；UB 排列 ≠ 输出顺序 → 带源侧步距消除间隙。参数按 `{blockCount, blockLen, srcStride, dstStride, rsv}` 五参形式逐项填写，禁止以"同上"省略。

## 3 NDDMA 路（跳读切片）：维度 → 指令参数换算

对 [../../../../generic/slice.md](../../../../generic/slice.md) §5 的维度排列表换算为 NdDmaLoopInfo 字段；跳读轴 ΔinOffset = stride × inStride：

```
loopSrcStride[k] = ΔinOffset（元素个数；尾轴跳读 = stride[ax]）
loopDstStride[k] = ΔoutOffset（元素个数）
loopSize[k]      = 该轴迭代数（末块覆写为 min(ubFactor, dimSize − o.o × ubFactor)）
```

**示例换算**（示例尾轴 stride=2 的 5D 切片、ubAxis=0、5 维入栈）：dim0=o3（loopSrcStride=E, loopDstStride=E'）、dim1=o2（D×E, D'×E'）、dim2=o4（**2**, 1）、dim3=o1（C×D×E, C'×D'×E'）、dim4=o0.i（B×C×D×E, B'×C'×D'×E'）；末 block 覆写 dim4 loopSize。

**典型指令片段**（尾轴 stride=2 跳读）：

```cpp
NdDmaLoopInfo<1> loopInfo{};
loopInfo.loopSrcStride[0] = 2;            // 跳读：读 c₀, 跳 c₁, 读 c₂, ...
loopInfo.loopDstStride[0] = 1;
loopInfo.loopSize[0]      = ubFactor;
NdDmaParams<T, 1> params{loopInfo, 0};
DataCopy<T, 1>(ubLocal, xGm_[inOff], params);
```

**CopyOut**：UB 数据连续，单次写出 `{1, totalLen × sizeof(T), 0, 0, 0}`。

## 4 指令约束核对清单

- [ ] begin 偏移只进 inOffset 基地址，不进任何 stride 参数
- [ ] 尾轴 stride=1 判 DMA；尾轴 stride>1 判 NDDMA（format 影响尾轴判定）
- [ ] 跳读轴 NDDMA loopSrcStride = stride（元素个数）；`NdDmaDci()` 先行；末 block 覆写外层 loopSize（[../../nddma.md](../../nddma.md) §4）
- [ ] DMA：srcStride 填间隙不是完整 stride（[../../datacopy-pad.md](../../datacopy-pad.md) §2.2）；UB 侧 32B 对齐
- [ ] CopyOut：UB 排列 vs 输出顺序判定已完成；禁止 `blockCount=1, blockLen=总量` 写出对齐填充
