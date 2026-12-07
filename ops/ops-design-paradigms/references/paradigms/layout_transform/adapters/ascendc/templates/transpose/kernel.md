# 转置模板 Kernel

> **层级**：AscendC 语言适配层，templates/transpose/。承载转置场景（[../../../../generic/transpose.md](../../../../generic/transpose.md)）的 AscendC 搬运指令落地：栈位 → 指令参数换算、CopyOut 判定与参数。切分算法见 [../../../../generic/tiling.md](../../../../generic/tiling.md)；TilingKey/TilingData 见 [../../overview.md](../../overview.md)；接口约束见 [../../datacopy-pad.md](../../datacopy-pad.md) / [../../nddma.md](../../nddma.md)。

## 1 Kernel 概述

转置场景统一骨架：`CalcOffset + if constexpr` 分发（见 [../../kernel-fundamentals.md](../../kernel-fundamentals.md) §4），CopyIn 按路径选引擎，CopyOut 统一 DataCopyPad。模板选择键 = CopyMode + ubAxesInBlock（[../../../../generic/scene.md](../../../../generic/scene.md) §1.6）。本模板不单设 tiling.md / dag-buffers.md：切分算法为 generic 层共享算法，buffer 为单块 ping-pong（[../../../../generic/tiling.md](../../../../generic/tiling.md) §5），无模板差异。

## 2 DMA 路（非尾轴转置）：栈位 → 指令参数换算

对 [../../../../generic/transpose.md](../../../../generic/transpose.md) §3 的栈位表逐位换算为 DataCopyPad 参数。ub 内轴按 ΔinOffset 从小到大排列，位置 0 为最内层。

记 `alignedBL = CeilAlign(blockLen, UB_BLOCK_BYTES)`，`outBlocks[k] = ΔoutOffset[k] / (blockLen / sizeof(T))`。

| 排序位置 | DMA 层 | Size | srcStride（GM 侧，字节） | dstStride（UB 侧） |
|---------|--------|------|------------------------|-------------------|
| 0 | blockLen | 最内轴迭代数 × sizeof(T) | — | — |
| 1 | blockCount | 该轴迭代数 | (Δin[1] − blockLen/sizeof(T)) × sizeof(T) | (outBlocks × alignedBL − blockLen) / UB_BLOCK_BYTES |
| 2+ | loopN | 该轴迭代数 | Δin[k] × sizeof(T) | outBlocks × alignedBL |

> blockCount 级 dstStride 单位 UB_BLOCK_BYTES，loop 级 dstStride 单位字节。blockCount=1 时 srcStride/dstStride 不涉及，填 0。切换算规则详见 [../../datacopy-pad.md](../../datacopy-pad.md) §2。

**示例换算**（示例 perm=[1,2,3,0,4]、ubAxis=1、4 轴入栈）：按 §3.4 栈位表，blockLen 取 o4，blockCount 放 o2，loop1 放 o1.i（srcStride = Δin[o1] × sizeof(T)），loop2 放 o3；CopyOut 因 UB 排列 ≠ 输出顺序（o3 在栈顶但输出序为倒数第二）需带源侧步距消除间隙。

## 3 DMA 路 CopyOut 判定与参数

- UB 排列 = 输出顺序（如 ubAxis=3：栈位 o4、o3.i 恰为输出序）→ 单次连续写出 `{1, len × sizeof(T), 0, 0, 0}`
- UB 排列 ≠ 输出顺序 → 多次 DataCopyPad 或 blockCount 写出，srcStride 跳过对齐间隙：`srcStride = (alignedBL − blockLen) / UB_BLOCK_BYTES`，只写有效数据（[../../datacopy-pad.md](../../datacopy-pad.md) §2.4）

每个 ubAxis 的 CopyOut 参数在设计文档中按栈位表逐项填写（`{blockCount, blockLen, srcStride, dstStride, rsv}` 五参形式），禁止以"同上"省略。

## 4 NDDMA 路（尾轴转置）：维度 → 指令参数换算

对 [../../../../generic/transpose.md](../../../../generic/transpose.md) §5 的维度排列表逐维换算为 NdDmaLoopInfo 字段。UB 内轴按 ΔinOffset 由内向外排列，每轴一个维度：

```
loopSrcStride[k] = ΔinOffset（元素个数，不加 × sizeof(T)）
loopDstStride[k] = ΔoutOffset（元素个数）
loopSize[k]      = 该轴迭代数（元素个数，末块覆写为 min(ubFactor, dimSize − o.o × ubFactor)）
```

> 全部参数单位为元素个数，与 DMA 路相反（[../../nddma.md](../../nddma.md) §4 约束 1）。栈容量 5 维，超出改 for 循环驱动。

**示例换算**（示例 perm=[0,1,3,4,2]、ubAxis=0、5 维入栈）：dim0=o3（loopSrcStride=1, loopDstStride=C）、dim1=o2（E, E×C）、dim2=o4（D×E, 1）、dim3=o1（C×D×E, D×E×C）、dim4=o0.i（B×C×D×E, B×D×E×C）；末 block 覆写 dim4 loopSize。

**CopyOut**：UB 数据连续，单次写出 `{1, totalLen × sizeof(T), 0, 0, 0}`。

## 5 指令约束核对清单

- [ ] DMA：srcStride/dstStride 填**间隙**不是完整 stride（[../../datacopy-pad.md](../../datacopy-pad.md) §2.2，误填静默搬错）
- [ ] DMA：UB 侧 dstStride 32B 对齐，未对齐 blockLen 用 alignedBL 修正
- [ ] DMA：blockCount 放连续轴；不用层级 size 赋 1
- [ ] NDDMA：参数单位全部为元素个数；`NdDmaDci()` 在 DataCopy 前调用
- [ ] NDDMA：末 block 覆写外层 loopSize（防越界）
- [ ] CopyOut：UB 排列 vs 输出顺序判定已完成，参数按五参形式逐项填写
