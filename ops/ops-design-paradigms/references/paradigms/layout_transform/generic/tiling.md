# Tiling 算法

> **层级**：通用知识层（generic/），语言中立。选切分轴、切分因子，产出 TilingData；路径由 [../patterns.md](../patterns.md) 场景判定与 [scene.md](scene.md) §2 闸门判定。平台参数与能力量以 [capability-contract.md](capability-contract.md) 谓词表达，具体语言落地见命中语言适配层。

## 1 全流程概览

端到端 8 步流程，各步骤点到即止，核心步骤在后续章节展开。

```
1. 获取平台信息（ubSize / coreNum / 对齐粒度 / cache line，均经谓词查询，禁止写死）
2. 获取算子输入信息（inShape、outShape、算子属性）
3. 轴合并（transpose 合轴 / 切片合轴 / 广播合轴，见 §3）
4. CopyMode 选择（DMA / NDDMA，闸门见 scene.md §2.2）
5. Buffer 预算（见 §5）
6. ubAxis 与 ubFactor 计算（核心，见 §6）
7. 模板选择键确定（CopyMode + ubAxesInBlock，见 §10）
8. TilingData 填写 + 核数设置（见 §9）
```

## 2 算子信息输入

- 输入输出 shape：`inShape[]` / `outShape[]`
- 算子属性：perm / strides / paddings / block_size 等（随算子而异）
- 值依赖输入（crops、paddings、offsets、axes 等）：须在 host 端读取数值才能做 infershape / tiling，契约声明见命中语言适配层的 value-dependency 文档

## 3 轴合并

降低后续 tiling 和 kernel 的维度。分三种场景，判定逻辑不同，合并后可叠加。合并后的 `inShape'`、`outShape'`、`newPerm`（如有）替代原值，进入 §4 及后续流程；DMA / NDDMA 路径直接使用合并后的多维 shape 和 perm。

### 3.1 transpose 合轴

输入中连续、输出中也连续且相对顺序不变的相邻轴，合并为一个轴。

> **限制**：以下场景**不做** transpose 合轴：
> - **参与 reshape 的轴**（物理轴尺寸在输入/输出侧不等价，或物理 dim 折叠了多个逻辑维度）——输出侧连续、输入侧 stride 非均匀，合并会丢失各轴的独立步长
> - 转置后存在 crop / padding（crop/padding 改变了尾轴或中间轴的有效范围，合并会使分段分析失效）
>
> 未参与 reshape 的轴（如 trailing dims，输入 stride 恒为 1）不受此限，仍可走 §3.2 切片合轴。上述两类受限算子仅受影响轴不进合轴，其余轴正常处理。

**判定**：令 `invPerm[inAx]` = 输入轴 `inAx` 在输出中的位置。区间 `[l, r]` 可合并 ⇔ `invPerm[l+k] == invPerm[l] + k`（`k ∈ [0, r-l]`）。

**算法**:
```
groups = []
i = 0
while i < RANK:
    j = i
    while j+1 < RANK && invPerm[j+1] == invPerm[j] + 1:
        j++
    groups.push([i, j])   // j == i 为单轴
    i = j + 1
```

**合并后 shape**:
```
groupIdx[inAx] = 包含 inAx 的组号
inShape'[g]   = ∏(inShape[ax] for ax ∈ group[g])
outShape' 由 inShape' 与新 perm 导出（同算子语义）
```

**合并后 perm**:
```
newPerm = []
for outPos = 0 .. RANK-1:
    g = groupIdx[perm[outPos]]
    if g not in newPerm: newPerm.push(g)
```

**示例**:

| 原始 perm | 合并组 | 合并后 shape | 合并后 perm |
|-----------|--------|-------------|------------|
| NCHW→NHWC `[0,2,3,1]` | `[2,3]` HW | `[N,C,HW]` | `[0,2,1]` |
| NCHW→NCWH `[0,1,3,2]` | `[0,1]` NC | `[NC,H,W]` | `[0,2,1]` |
| ABCDE→BCDEA `[1,2,3,4,0]` | `[1,2,3,4]` BCDE | `[A,BCDE]` | `[1,0]` |

### 3.2 切片合轴

连续"干净轴"（`begin==0 && end==dimSize && stride==1`），往最近的高维非干净轴合并。

**判定**:
```
干净轴 ⇔ begin == 0 && end == dimSize && stride == 1
```

**算法**（从尾轴向前扫描）:
```
groups = [], blockSize = 1
for ax = RANK-1 → 0:
    if axis[ax] is clean:
        blockSize *= dimSize[ax]
    else:
        groups.push_front({axis: ax, blockSize: blockSize})
        blockSize = 1
if blockSize > 1:
    groups.push_front({blockSize: blockSize})   // 全干净，合为 1D
```

**合并后参数**（axis `ax` 吸收 blockSize）:
```
begin'  = begin[ax]  * blockSize
end'    = end[ax]    * blockSize
stride' = stride[ax] * blockSize
outSize' = CeilDiv(end' - begin', stride')   // = 原 outSize[ax]
```

**合并后 outShape'**:
```
outShape'[g] = outSize'[g] * blockSize[g]    // blockSize=1 时退化为原值
```

**示例**:

| 轴 | 参数 | 合并 |
|----|------|------|
| A | begin=10, end=90, stride=2 | |
| B | clean | ↘ 被 A 吸收 |
| C | clean | ↗ blockSize = 50×30 = 1500 |

合并前 `outShape = [40, 50, 30]`，合并后 `outShape' = [40×1500] = [60000]`。

### 3.3 广播合轴

连续同类型轴（全 broadcast 或全非 broadcast）互相合并。

**判定**:
```
isBroadcast[ax] ⇔ inShape[ax] == 1 && outShape[ax] > 1
```

**算法**:
```
groups = []
i = 0
while i < RANK:
    j = i
    while j+1 < RANK && isBroadcast[j+1] == isBroadcast[i]:
        j++
    if isBroadcast[i]:
        groups.push({inSize: 1, outSize: ∏ outShape[i..j], isBr: true})
    else:
        groups.push({inSize: ∏ inShape[i..j], outSize: ∏ inShape[i..j], isBr: false})
    i = j + 1
```

**合并后 shape**:
```
inShape'[g]  = inSize[g]
outShape'[g] = outSize[g]
```

**示例**:

| 输入 | 输出 | 合并 | inShape' | outShape' |
|------|------|------|----------|-----------|
| `[1,1,3,5]` | `[2,4,3,5]` | [B,B][N,N] | `[1,15]` | `[8,15]` |
| `[2,1,1,5]` | `[2,3,4,5]` | [N][B,B][N] | `[2,1,5]` | `[2,12,5]` |

## 4 CopyMode 选择

由 [scene.md](scene.md) §2.2 闸门判定，确定本算子走 DMA / NDDMA 中的哪条路径。CopyMode 决定后续 buffer 计算方式、ubAxis/ubFactor 的增量逻辑和模板选择键组成。

## 5 Buffer 预算

一块 UB buffer，开 ping-pong 双缓冲，总字节受 `ONCHIP_TOTAL_BYTES` 与 `TRANSFER_MAX_BLOCK_BYTES` 约束：

```
bufferSize = min(ONCHIP_TOTAL_BYTES / 2, TRANSFER_MAX_BLOCK_BYTES)
bufferSizeElements = bufferSize / sizeof(T)
```

## 6 ubAxis 与 ubFactor 计算

> 前置：`ubBlockElements = ALIGN_GRANULARITY / sizeof(T)`、`cacheLineElements = CACHE_LINE_BYTES / sizeof(T)`（谓词见 [capability-contract.md](capability-contract.md)）。

### 6.1 尾轴对齐与 startAxis 定位

```
alignedShape[last] = CeilAlign(outShape[last], ubBlockElements)

// 从尾轴向前扫，找第一个 dimSize × innerElemCount ≥ cacheLine 的轴
startAxis = last
innerElemCount = 1
for (ax = last → 0):
    dimSize = (ax == last) ? alignedShape[ax] : outShape[ax]
    if (dimSize * innerElemCount >= cacheLineElements):
        startAxis = ax; break
    innerElemCount *= dimSize

// startAxis 上凑满一个 cacheLine 的最少元素
step = (startAxis == last) ? ubBlockElements : 1
minUbFactor = CeilAlign(max(step, CeilDiv(cacheLineElements, innerElemCount)), step)
outerCount = ∏(outShape[0 .. startAxis-1])
```

### 6.2 遍历选最优 (ubAxis, ubFactor)

```
cumInnerCount = innerElemCount
bestAxis = 0, bestFactor = 1, bestTotalCount = 1, bestRealCore = 0

for (ax = startAxis → 0):
    dimSize = (ax == last) ? alignedShape[ax] : outShape[ax]
    step    = (ax == last) ? ubBlockElements : 1
    for (factor = (ax == startAxis ? minUbFactor : step); factor <= dimSize; factor += step):
        blockSize = factor * cumInnerCount
        if (blockSize > bufferSizeElements): break

        totalCount  = outerCount * CeilDiv(dimSize, factor)
        realCoreNum = CeilDiv(totalCount, CeilDiv(totalCount, coreNum))

        if (realCoreNum / coreNum >= 0.8 || realCoreNum > bestRealCore):
            bestAxis = ax; bestFactor = factor; bestTotalCount = totalCount
            if (realCoreNum > bestRealCore): bestRealCore = realCoreNum

    if (ax > 0):
        outerCount /= outShape[ax-1]
        cumInnerCount *= dimSize

// 兜底：无轴满足核利用率条件时，放弃切分（单核单 block 处理全量数据）
```

**规则**：核利用率 ≥ 80% **或** `realCoreNum` 创新高时选轴，`bestRealCore` 只升不降。`blockSize > bufferSizeElements` 后直接 break（该规则自动保证 `bufferSize` 不超 `TRANSFER_MAX_BLOCK_BYTES` 上限）。

## 7 多核切分

DMA 和 NDDMA 在 ubAxis/ubFactor 计算上无差异。

### 7.1 perCoreCount / realCoreNum

```
perCoreCount = CeilDiv(totalCount, coreNum)
realCoreNum  = CeilDiv(totalCount, perCoreCount)
```

每核处理 `[blockIdx × perCoreCount, min((blockIdx+1) × perCoreCount, totalCount))`。

### 7.2 Others 输入

辅助输入不参与切分。主切分确定 `ubAxis` / `ubFactor` 后，按 Others 的 dtype 和 shape 反推所需 buffer。

## 8 预留路径

### 8.1 双切分（预留）

输入和输出各自独立选切分轴。追加 `ubAxisIn`/`ubFactorIn`，buffer 需同时容纳输入块 + 输出块。待后续补充。

### 8.2 UB 转换（预留）

CopyIn→UB→UB 重排→outBuffer→CopyOut。需双 inBuffer + outBuffer，各自 ping-pong。当前决策树不路由到此路径（见 [scene.md](scene.md) §2.3），适用于 stride 不均匀 / index table 场景。

## 9 TilingData 公共字段

TilingData 为 POD 数据块，公共字段概念如下（各语言的 TilingData 具体定义与对应关系见命中语言适配层 overview）：

| 字段 | 含义 |
|------|------|
| `rank` | 合轴后的实际轴个数 |
| `inShape[]` / `outShape[]` | 合轴后的输入/输出 shape |
| `totalCount` | 全量 block 总数 |
| `perCoreCount` | 每核 block 数 |
| `ubAxis` / `ubFactor` | 切分轴 / 切分因子 |
| `bufferSize` | 单块字节数，不含 ping-pong |

按路径追加字段：DMA / NDDMA 无追加；双切分（预留）追加 `ubAxisIn`、`ubFactorIn`。算子特有字段（perm、strides、paddings、block_size 等）随算子补充。

## 10 模板选择键确定

模板选择键 = `合轴后 rank − ubAxis`，语义为 **UB block 内需要处理的物理轴数量**；多 CopyIn 策略时前加 CopyMode 位（DMA / NDDMA）。语言侧的具体编码、分发表与设置义务见命中语言适配层 overview。
