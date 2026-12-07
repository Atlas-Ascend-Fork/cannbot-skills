# DataCopyPad 搬运接口

> **层级**：AscendC 语言适配层（adapters/ascendc/）。CopyIn 和 CopyOut 统一用 DataCopyPad；CopyIn 配合 `SetLoopModePara` 启用多维 LoopMode。跨范式公共规则见 [../../../common/datacopypad-rules.md](../../../common/datacopypad-rules.md)。
>
> 通用层的路径代号 DMA 对应本文接口；能力真值见 [capability-mapping.md](capability-mapping.md)（`TRANSFER_STACK_LEVELS` = 4、`CAP_BLOCK_GAP_TRANSFER` = true）。

## 1 接口使用

栈式四层参数模型（变化轴从输入内层向外层依次填入）：

```
最内层变化轴 ──▶ blockLen
下一层     ──▶ blockCount
再下一层   ──▶ loop1
再下一层   ──▶ loop2
```

stride 规则：blockCount 填间隙（GM stride − blockLen），loop1/loop2 填完整 GM stride × sizeof(T)。

**栈容量 = 4 层**（blockLen + blockCount + loop1 + loop2），硬件固定约束，不随切分轴变化。切分仅影响入栈轴数：ubAxis 决定 UB 内有哪些轴，这些轴按 ΔinOffset 升序入栈，占满或部分占用 4 层栈空间；超出栈容量的轴用 for 循环驱动。

### 1.1 CopyIn（4 参）

```cpp
DataCopyExtParams copy = {blockCount,                // uint16_t
                          blockLen,                  // 字节
                          srcStride,                 // 字节，间隙
                          dstStride, 0};             // 字节，间隙；UB侧 /UB_BLOCK_BYTES
//               字段顺序: {blockCount, blockLen, srcStride, dstStride, rsv}

LoopModeParams loop = {loop1Size, loop2Size,
                       loop1SrcStride, loop2SrcStride,
                       loop1DstStride, loop2DstStride};
//               字段顺序: {loop1Size, loop2Size,
//                         loop1SrcStride, loop2SrcStride,
//                         loop1DstStride, loop2DstStride}

DataCopyPadExtParams<T> padParams;

SetLoopModePara(loop, DataCopyMVType::OUT_TO_UB);
DataCopyPad(ubLocal[ubOff], xGm_[inOff], copy, padParams);
ResetLoopModePara(DataCopyMVType::OUT_TO_UB);
```

### 1.2 CopyOut

CopyOut 同样使用 DataCopyPad + DataCopyExtParams。

**连续写出**（UB 内数据无间隙）：

```cpp
DataCopyExtParams out = {1,
                         static_cast<uint32_t>(curLen * sizeof(T)),
                         0, 0, 0};
DataCopyPad(yGm_[outOff], ubLocal[bufOff], out);
```

**非连续写出**（UB 内有对齐间隙，见 §2.4 UB 对齐）：

```cpp
uint32_t alignedBlockLen = CeilAlign(blockLen, UB_BLOCK_BYTES);
DataCopyExtParams out = {blockCount,
                         blockLen,
                         (alignedBlockLen - blockLen) / UB_BLOCK_BYTES, 0, 0};
DataCopyPad(yGm_[outOff], ubLocal[bufOff], out);
```

## 2 约束

### 2.1 概念约定

本文档中：

- **stride** = 语义概念，沿某轴走一步跳过多少元素。× `sizeof(T)` 后得到字节数
- **`srcStride` / `dstStride`** = DataCopyExtParams 的接口参数，填入的是**间隙**：`stride × sizeof(T) − blockLen`
- **`loopNSrcStride`** = LoopModeParams 的接口参数，填入的是**完整 stride × sizeof(T)**

### 2.2 填入规则

`srcStride` 和 `dstStride` 都是**间隙**，不是 stride 本身：

```
srcStride = stride × sizeof(T) − blockLen    （间隙）
dstStride = stride × sizeof(T) − blockLen    （间隙）
```

| 场景 | blockLen | srcStride / dstStride |
|------|----------|-----------------------|
| 整段连续读（内侧无定值轴） | `axisLen × sizeof(T)` | **0** |
| 按元素跳读（内侧夹有定值轴） | `sizeof(T)` | `(stride − 1) × sizeof(T)` |

> ❌ 常见错误：把 stride × sizeof(T) 直接填进 srcStride。正确值是间隙 `stride × sizeof(T) − blockLen`，误填完整值会导致 DMA 多跳一段 → **静默搬错，不报错**。

### 2.3 stride 单位

| 位置 | GM 侧 | UB 侧 |
|------|-------|-------|
| DataCopyExtParams（srcStride / dstStride） | 1B | `/ UB_BLOCK_BYTES` |
| LoopModeParams（全部 stride） | 字节 | 字节 |

### 2.4 UB 对齐

OUT_TO_UB 通路中，UB 侧的 dstStride / loopNDstStride **必须 32B 对齐**（硬件约束）。定义对齐后的 blockLen：

```
alignedBlockLen = CeilAlign(blockLen, UB_BLOCK_BYTES)
```

所有 UB 侧 stride 公式中的 blockLen 替换为 alignedBlockLen：

| 层 | dstStride 公式（修正后） |
|----|------------------------|
| blockCount | `(outBlocks × alignedBlockLen − blockLen) / UB_BLOCK_BYTES` |
| loopN | `outBlocks × alignedBlockLen` |

> 原公式 `outBlocks × blockLen` 仅在 blockLen 恰好 32B 对齐时成立。未对齐时，UB 内每行数据后产生 `alignedBlockLen − blockLen` 的填充间隙，dstStride 必须跳过该间隙。其中 `outBlocks = ΔoutOffset / (blockLen / sizeof(T))`（通用层定义见 [../../generic/scene.md](../../generic/scene.md) §4.3）。

**CopyOut 同理**：CopyIn 写入 UB 时已产生对齐间隙，CopyOut 必须用 `blockCount + srcStride` 跳过间隙，只写有效数据。不能用 `blockCount=1, blockLen=总量`（会把填充也写出去）。

### 2.5 其他约束

| # | 约束 | 说明 |
|---|------|------|
| 1 | `blockCount` ≤ 65535 | uint16_t，超界需拆分 |
| 2 | `ResetLoopModePara` 必须调 | 传入 `DataCopyMVType::OUT_TO_UB`，漏调 → 后续 DataCopyPad 行为异常 |
| 3 | 不用的层级 size 赋 1 | 不是 0 |
| 4 | `blockCount` 放连续轴 | srcStride≈0 的轴放 blockCount，跳跃轴放 loop |
| 5 | 禁止 for 循环拆成 blockCount=1 | 吞吐差多倍 |
