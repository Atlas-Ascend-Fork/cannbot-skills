# DynamicMxQuant Kernel 侧逻辑总结（以 arch35 为例）

> 配套文档：[mx-quant-tiling.md](mx-quant-tiling.md)（host tiling 三模板与 TilingData 结构）；MX 量化概念模型与视图记号定义见 [../../generic/quant-model.md](../../generic/quant-model.md) §3
>
> TilingKey 段 → kernel 模板对应关系：
>
> | TilingKey 段 | host 模板 | kernel 模板要点 |
> |---|---|---|
> | 100/101/110/111/120/121 | A（通用） | FP4 与 FP8 两套同结构 kernel，按 y dtype 分 |
> | 1xxxx（万位 1, M ≤ 128） | B-小尾 | 独立 kernel 类 |
> | 2xxxx（万位 2, M > 128） | B-大尾 | 独立 kernel 类（`DynamicMxQuantHP2000`） |
> | 10/11/12 | C（尾轴 BS=32） | FP4 与 FP8 两套同结构 kernel，按 y dtype 分 |
>
> 通用约定：
> - `bid = GetBlockIdx()`
> - 视图记号同 tiling 文档：`P=preAxisSize`、`Q=quantAxisSize`、`M=postAxisSize`、`B=blockSize`、`K=blockSizeNumInAxis=ceil(Q/B)`
> - 三块输入/输出 GM：`x`（输入 FP16/BF16）、`y`（输出 FP4×2/FP8，按字节）、`mxScale`（输出 FP8_E8M0）
> - TilingKey 末位 1（`101 / 111 / 121`，即 `TPL_ODD_SCALE`）的路径还会走 workspace 做 scale post 重排（`DynamicMxQuantPost` 完成，host 同时 `SetScheduleMode(1)`）。注意这是"scale 需要后处理"的标志，**与 `isTailAxis`（尾轴）不是同一概念**：ops-nn `CalcTilingKey` 中 `isOddScale = (K 为偶数 && isTailAxis) ? EVEN : ODD`，因此只有尾轴且 K 为偶（A-3）可直写 mxScale，所有非尾轴场景（A-1 / A-2）不论 K 奇偶都走 scale post。

---

## 1. 模板 A —— 通用兜底 `DynamicMxQuantNotTailAxis`

**TilingData**：`DynamicMxQuantTilingData`

### 1.1 必需的 Tiling 字段

| 用途 | 字段 |
|------|------|
| 核分配 | `usedCoreNum`、`blockFactor`、`tailBlockFactor` |
| 切轴策略 | `ubDim ∈ {0, 2}`、`uo`、`ubFactor`、`tailUbFactor` |
| 量化基本量 | `blockSize`、`blockSizeNumInAxis`(=K)、`tailBlockSize`、`isPad` |
| 形状 | `postAxisSize`(=M)、`mxScaleSize` |
| 路径选择 | `tilingKey`、`isTailAxis`、`calcMode`、`roundMode`、`scaleAlg`、`dstType` |
| 计算常量 | `dstTypeMax`、`invDstTypeMax`、`subNumForScale`、`subNumForFP16Scale` |

### 1.2 核分配与偏移

```
blockIdx_         = GetBlockIdx()
isTailBlock_      = (blockIdx_ == usedCoreNum - 1)
blockLoopOffset_  = blockIdx_ × blockFactor               // 本核首个 task-id
loopNum           = isTailBlock_ ? tailBlockFactor : blockFactor
```

工作视图：`[P×K, B, M]`，每 task = `(1 preK_idx, B, ubFactor)`（ubDim=2）或 `(ubFactor, B, M)`（ubDim=0）。

#### ubDim = 2（沿 M 切 UB，对应场景 A-1）

```
preK_idx          = blockLoopOffset / uo
post_seg          = blockLoopOffset % uo
blockOffset_      = preK_idx × M × B + post_seg × ubFactor       // x 起点
scaleBlockOffset_ = preK_idx × M     + post_seg × ubFactor       // mxScale 起点
```

> 当 `isPad=true`，最后一段 block 长度为 `tailBlockSize`，公式按 `fullBlockSizeNumInAxis × blockSize + tailBlockSize` 修正。

#### ubDim = 0（沿 P×K 切 UB，对应场景 A-2 / A-3）

```
blockSizeNumInPreCore = blockLoopOffset × ubFactor
scaleBlockOffset_     = blockSizeNumInPreCore × M
blockOffset_          = scaleBlockOffset_ × B                    // = blockSizeNumInPreCore × Q × M（M=1 时即尾轴）
```

### 1.3 数据搬运方式

- **CopyIn**：`DataCopyPad`，参数由 `InitCopyParams(blockCount, dataLen)` 设置
  - 每次搬入 `blockCount × dataLen × sizeof(T)` 个连续元素（一个 task chunk）
- **CopyOut**：分别对 `y`（地址 `blockOffset/2`）和 `mxScale`（地址 `scaleBlockOffset`）DataCopyPad
- **scale post 路径**（tilingKey 末位 1）：先把 scale 写到 `workspace`，再由 `DynamicMxQuantPost` 做奇 K 补齐和搬回

### 1.4 数据连续性

| 场景 | 单 task 内 | task 之间 | 总评 |
|------|-----------|-----------|------|
| ubDim=2（A-1） | 连续 `B × ubFactor` | 沿 M 推 `ubFactor`，到 uo 段尾跳 `M×(B-1)` 到下一个 preK | **带跨距连续**：核内是 GM 上拼接的一段连续行 + 周期性跨段 |
| ubDim=0（A-2/A-3） | 连续 `ubFactor × B × M` | 紧邻 `dataLen` | **完全连续** |

### 1.5 主循环（搬入-计算-搬出）

**ubDim=2**：

```cpp
xGmOffset = 0; scaleGmOffset = 0;
for (loopIdx = 1..loopNum) {
    curIdxInAllCore   = loopIdx + blockLoopOffset;
    isTailLoopInUbDim = (curIdxInAllCore >= uo) && (curIdxInAllCore % uo == 0);
    dataLen           = isTailLoopInUbDim ? tailUbFactor : ubFactor;
    blockCount        = IsNeedPadAndTailInAxis(curIdxInAllCore) ? tailBlockSize : blockSize;

    InitCopyParams(blockCount, dataLen);
    CopyIn(xGmOffset);                          // 从 xGm_[xGmOffset] 搬入 blockCount × dataLen
    SplitPostAxisCompute(dataLen, blockCount);  // 算 max → scale → 量化 → 写回
    CopyOut(xGmOffset, scaleGmOffset, dataLen); // y 写 xGmOffset/2，scale 写 scaleGmOffset

    xGmOffset     += dataLen;                   // 沿 M 推一段
    scaleGmOffset += dataLen;
    if (isTailLoopInUbDim) xGmOffset += M × (blockCount - 1);   // 跨 preK
}
```

**ubDim=0**：

```cpp
offset       = 0;
scaleDataLen = ubFactor × M;
for (loopIdx = 0..loopNum-1) {                              // 前 loopNum-1 个用 ubFactor
    blockSizeIdx = blockLoopOffset×ubFactor + loopIdx×ubFactor;
    dataLen      = CalcDataLen(ubFactor, blockSizeIdx, scaleDataLen);
    InitCopyParams(1, dataLen);
    CopyIn(offset);
    SplitPreAxisCompute(ubFactor, blockSizeIdx);
    CopyOut(offset, loopIdx × scaleDataLen, scaleDataLen);
    offset += dataLen;
}
// 最后一次按 (isTailBlock ? tailUbFactor : ubFactor) 处理
```

> 单次 `Compute` 内部进一步沿 vfLen 拆段（`regLoop + tailVfLen`），对每段：求 absMax → scale(reciprocal) → quant → 写 UB。

> **照抄提示（ubDim=2 主循环，已对照 ops-nn `dynamic_mx_quant_not_tail_axis.h::Process`）**：`loopIdx` 从 1 开始且 `curIdxInAllCore = loopIdx + blockLoopOffset_`，因此 `curIdxInAllCore` 是**1-based 的 task 序号**（= 当前 task 索引 + 1）。于是 `IsTailLoopInUbDim(cur) = (cur >= uo && cur % uo == 0)` 恰好判定"当前 task 是所在 preK 的最后一段"，`IsNeedPadAndTailInAxis(cur)` 的 `% (K × uo)` 也按同一 1-based 序号计算；两者必须用**同一个** `curIdxInAllCore`。不要把 `loopIdx` 改成从 0 开始——那会把尾段长度与尾 block 判定整体错位一格。

---

## 2. 模板 B-小尾 —— `DynamicMxQuantNotTailAxisOptimizeHighPerf`

**TilingData**：`DynamicMxQuant4OptimizeTilingData`

### 2.1 必需的 Tiling 字段

| 用途 | 字段 |
|------|------|
| 形状 | `quantAxisSize`(=Q)、`postAxisSize`(=M) |
| 量化基本量 | `blockSize`、`isPad`、`tailBlockSize`、`mAlignBlockCount`(=K) |
| 奇偶补齐 | `quantAxisIsOdd`（是否需要补 dummy block 用于交织）、`nAlignSize`(=对齐后 M) |
| 后轴 pad | `needPadPostAxis`（M 是否需要按 nAlignNum 对齐） |
| 核分配 | `usedCoreNum`、`totalTaskNum`、`blockNumPerTask` |
| 量化 group 数 | `mAlignGroupCount × 2 = padBlockNumInAxis`、`totalGroupNum × 2 = totalBlockNum` |
| 计算常量 | `invDstTypeMax`、`subNumForScale`（calcMode=2） |

### 2.2 核分配与偏移

负载均衡分核：

```
avgTaskNum    = totalTaskNum / usedCoreNum
tailTaskNum   = totalTaskNum % usedCoreNum                 // 前 tailTaskNum 个核多拿 1 个 task
taskStartIdx_ = bid × avgTaskNum + min(bid, tailTaskNum)
taskEndIdx_   = taskStartIdx_ + avgTaskNum + (bid < tailTaskNum ? 1 : 0)
```

核起始物理偏移（首个 block 在原 tensor 上的位置）：

```
firstBlockId      = taskStartIdx_ × blockNumPerTask
nextInRowOffset_  = firstBlockId / padBlockNumInAxis × Q          // 跨整个 batch 的偏移
                  + firstBlockId % padBlockNumInAxis × B          // batch 内沿 Q 偏移
inOffset(初值)    = nextInRowOffset_ × M                          // x 上的字节起点 / sizeof(T)
```

### 2.3 数据搬运方式

- **CopyIn**：`DataCopyPad`
  - 若 `needPadPostAxis = false` → 一次大 burst：`nBurst=1`、`blockLen=(rowOffset-nextInRowOffset)×M×sizeof(T)`
  - 若 `needPadPostAxis = true` → 多 burst，每 burst 一行 M：`nBurst=rowOffset-nextInRowOffset`、`blockLen=M×sizeof(T)`、含 `inStride_` 跳过 UB 内对齐填充
  - `padParams_.rightPadding` 把 M 补到 `ONE_BLK_SIZE / sizeof(T)` 对齐
- **CopyOut**：y 与 mxScale 各自 `DataCopyPad`，scale 在写回前先做 `Interleave`（交织 2 个 block 的 scale）
- **双缓冲流水**：预取 `taskStartIdx_` 的数据，循环里"先 CopyIn 下一 task，再 Compute/CopyOut 当前 task"

### 2.4 数据连续性

| 维度 | 是否连续 |
|------|---------|
| 单 task 内 | 沿 Q 方向 `blockNumPerTask` 个 block × 整段 M，**M 整段拿走 → 完全连续** |
| task 之间 | task-id 连续 → 物理地址也连续 |
| 综合 | **完全连续**；只有 `needPadPostAxis` 时按行 burst（GM 上仍连续，UB 上对齐） |

### 2.5 主循环（流水预取）

```cpp
blockIdx   = taskStartIdx_ × blockNumPerTask;
blockCount = (taskStartIdx_ == totalTaskNum - 1) ? blockNumLastTask : blockNumPerTask;
CopyIn(blockIdx, blockCount);                                                // 预取首块

for (taskIdx = taskStartIdx_ + 1 .. taskEndIdx_) {
    nextBlockIdx   = taskIdx × blockNumPerTask;
    nextBlockCount = (taskIdx == totalTaskNum - 1) ? blockNumLastTask : blockNumPerTask;

    CopyIn(nextBlockIdx, nextBlockCount);                                    // 预取下一块
    SplitPreAxisCompute<padFlags>(blockIdx, blockCount);                     // 计算当前块
    CopyOut(blockIdx, blockCount);                                           // 搬出当前块

    blockIdx = nextBlockIdx; blockCount = nextBlockCount;
}
SplitPreAxisCompute<padFlags>(blockIdx, blockCount);                         // 处理最后一块
CopyOut(blockIdx, blockCount);
```

> `Compute` 内：对每 block 执行一次 VF 寄存器链，做 max → 求 scale & 1/scale → quant → pack & DataCopyUnAlign 写 UB（ops-nn 源码为 `__VEC_SCOPE__` 块，KERNEL-12 禁止照抄；生成时每段移入具名 `__simd_vf__` 函数 + `asc_vf_call`，见 [vf-microapi-patterns.md](vf-microapi-patterns.md) §0）。处理 LHS/RHS 两个相邻 block 的"交织 scale"路径在 `canInterleave=true` 时启用。

---

## 3. 模板 B-大尾 —— `DynamicMxQuantHP2000`

**TilingData**：`DynamicMxQuant4OptimizeTilingData`

### 3.1 必需的 Tiling 字段

| 用途 | 字段 |
|------|------|
| 形状 | `quantAxisSize`(=Q)、`postAxisSize`(=M) |
| 核分配 | `totalCoreNum`、`usedCoreNum`、`totalTaskNum`、`loopNumPerHeadCore`、`loopNumPerTailCore` |
| 单 task 形状 | `ubRowLen`、`ubRowLenTail`、`ubRowCount`、`ubRowCountTail`、`groupPerUb` |
| Q/M 段数 | `nAlignBlockCount`（M 方向段数）、`mAlignBlockCount`（Q 方向段数） |
| 每 batch 信息 | `blockCountPerBatch = nAlignBlockCount × mAlignBlockCount`、`scaleRowCountPerBatch` |
| 量化基本量 | `blockSize`、`quantAxisIsOdd` |
| 计算常量 | `invDstTypeMax`、`subNumForScale` |

### 3.2 核分配与偏移

头/尾核两段式：

```
headCoreNum  = totalTaskNum <= totalCoreNum ? totalTaskNum
                                            : totalTaskNum % usedCoreNum
if (bid < headCoreNum) {
    loopPerCore_ = loopNumPerHeadCore;
    blockOffset_ = bid × loopPerCore_;
} else {
    loopPerCore_ = loopNumPerTailCore;
    blockOffset_ = headCoreNum × loopNumPerHeadCore + (bid - headCoreNum) × loopPerCore_;
}
```

单 task 的三维定位（每次 `InitCalcParams(index)`）：

```
curTask     = blockOffset_ + index
batchIdx    = curTask / blockCountPerBatch                             // P 维索引
rowInBatch  = (curTask % blockCountPerBatch) / nAlignBlockCount        // Q 段索引
colInBatch  = (curTask % blockCountPerBatch) % nAlignBlockCount        // M 段索引

calcRow_    = isLastCol ? ubRowLenTail   : ubRowLen          // 本 task 实际处理的 M 元素数
calcCol_    = isLastRow ? ubRowCountTail : ubRowCount        // 本 task 实际处理的 Q 行数

ubOffset_   = batchIdx   × (Q × M)                            // x 偏移
            + rowInBatch × (ubRowCount × M)
            + colInBatch ×  ubRowLen
scaleOffset = batchIdx   × (scaleRowCountPerBatch × M)        // mxScale 偏移
            + rowInBatch × (groupPerUb × 2 × M)
            + colInBatch × (ubRowLen × 2)
```

### 3.3 数据搬运方式

- **CopyIn**：`DataCopyPad` 带跨距
  - `blockCount = calcCol_`（行数）、`blockLen = calcRow_ × sizeof(T)`（每行有效字节）
  - `srcStride = (M − calcRow_) × sizeof(T)`：每行末尾跳过未要的列
  - `padParams.rightPadding` 把每行补到 32B 对齐
- **CopyOut**：同形跨距，dstStride 跳过 GM 上的"非本 task 列"
- **scale 写出**：先在 UB 内对相邻 block 的 scale 做 `Interleave`，再 DataCopyPad 写 `mxScaleGm_[scaleOffset]`

### 3.4 数据连续性

| 维度 | 是否连续 |
|------|---------|
| 单 task 内 | 2D tile `ubRowCount × ubRowLen`，**每行 ubRowLen 后跨 (M-ubRowLen)** → 不连续 |
| task 之间 | task-id 连续，但跨 col 段跳 `ubRowLen`、跨 row 段跳 `ubRowCount×M`、跨 batch 跳 `Q×M` |
| 综合 | **不连续**，每核访问 GM 中多个带跨距的 2D 小矩形 |

### 3.5 主循环

```cpp
for (index = 0 .. loopPerCore_ - 1) {
    InitCalcParams(index);                  // 算出本 task 的 ubOffset_/scaleOffset_/calcRow/calcCol
    CopyIn(ubOffset_, calcCol_, calcRow_);
    ComputeAll(calcCol_, calcRow_);         // 内部按 blockSize 拆 calcBlockLoop 次
    CopyOut(ubOffset_, scaleOffset_, calcCol_, calcRow_);
}
```

`ComputeAll` 内部：对每个 block（`blockSize` 个 quant 元素）按 `calcMode` 调用 `ComputeScaleCeilAlg`（calcMode 1 / 3）/ `ComputeScaleCeilAlgOptimize`（calcMode 2）/ `ComputeScaleOcp`（calcMode 0）+ `ComputeYVf`，xAddr/yAddr/scaleAddr 每个 block 在 UB 内累加固定步长 (`xOffset/yOffset/scaleUbOffset`)；最后用 `Interleave` 把相邻两个 block 的 scale 交织到输出 buffer。

---

## 4. 模板 C —— `DynamicMxQuantTailAxis`

**TilingData**：`DynamicMxQuantTailAxisTilingData`

### 4.1 必需的 Tiling 字段

| 用途 | 字段 |
|------|------|
| 视图 | `rowNum`、`colNum` |
| 核分配（2D grid） | `usedCoreNum`、`rowTileNum`、`colTileNum`、`rowNormalBlockNum`、`rowTailLen`、`colNormalBlockNum`、`colTailLen` |
| UB 容量 | `maxUbBlockNum`（UB 一次能并行处理的 1×32 block 数，含 buffer 预留） |
| 量化基本量 | `blockSize=32`、`roundMode`、`ubSize` |
| 计算常量 | `dstTypeMax`、`invDstTypeMax` |

### 4.2 核分配与偏移

二维 grid（按列主排列）：

```
coreColIdx_ = bid % colTileNum
coreRowIdx_ = bid / colTileNum

xGmOffset_     = coreRowIdx_ × rowNormalBlockNum × colNum          // x 起点（元素）
               + coreColIdx_ × colNormalBlockNum × 8 × blockSize   // 8×32=256 元素/单位
scaleColNum    = ceil(ceil(colNum / blockSize) / 2) × 2            // 偶数对齐
scaleGmOffet_  = coreRowIdx_ × rowNormalBlockNum × scaleColNum
               + coreColIdx_ × colNormalBlockNum × 8

// y 写到 (xGmOffset_ / 2) 处（FP4 半字节占用）
```

核内再拆 UB 切分（`GetUbParams`）：
- 列方向：本核分到的列范围是 `ubFactorColNum`（头核 `colNormalBlockNum×256`，列尾核 `colTailLen`）；按 `maxUbBlockNum` 算出 `ubFactorColLoopNum`、`ubFactorColNormalBlockNum`(向偶数对齐)、`ubFactorColTailBlockNum`
- 行方向：本核行范围 `ubFactorRow1BlockNum`（头核 `rowNormalBlockNum`，行尾核 `rowTailLen`）；按剩余 UB 容量算 `ubFactorRowNormalBlockNum`、`ubFactorRowLoopNum`、`ubFactorRowTailBlockNum`

### 4.3 数据搬运方式

- **CopyIn**：`DataCopyPad` 带跨距
  - `blockCount = ubFactorRowNum`（行数）、`blockLen = ubFactorColNum × sizeof(T)`
  - `srcStride = (colNum − ubFactorColNum) × sizeof(T)`：跳过未由本核处理的列
  - `dstStride = scaleIsNotOdd × 2`：UB 内每行末跳 64 字节（2 个 BlockSize=32），用于 scale 奇偶补齐场景
  - `padParams.rightPadding`：把每行右侧补到 32 元素对齐
- **CopyOut**：y 同形跨距；scale 按 `PaddingMode::Compact` 写出，`blockLen=ubFactorColBlockNum + scaleIsNotOdd`
- **奇 scale 列时**：CopyIn 前先 `Duplicate(xLocal, 0, maxUbBlockNum × blockSize)` 预清零，保证补出的"伪 block" 不影响 max

### 4.4 数据连续性

| 情况 | 是否连续 |
|------|---------|
| `colTileNum == 1` | 一片连续行 `rowNormalBlockNum × colNum` → **完全连续** |
| `colTileNum > 1` | 矩形子块 `rowNormalBlockNum × (colNormalBlockNum × 256)` → **行内连续、行间跨 colNum** |

### 4.5 主循环（行 × 列双层）

```cpp
for (dim0LoopIdx = 0 .. ubFactorRowLoopNum_ - 2) {                          // 行 normal 部分
    for (dim1LoopIdx = 0 .. ubFactorColLoopNum_ - 2) {                      //   列 normal 部分
        CopyIn (dim0,dim1, RowNorm,  ColNormLen,  ColNormBlk);
        Compute(           RowNorm,                ColNormBlk);
        CopyOut(dim0,dim1, RowNorm,  ColNormLen,  ColNormBlk);
    }
    // 列尾块
    CopyIn (dim0,LastCol, RowNorm,  ColTailLen,  ColTailBlk);
    Compute(              RowNorm,                ColTailBlk);
    CopyOut(dim0,LastCol, RowNorm,  ColTailLen,  ColTailBlk);
}
// 行尾块 × 各列段
for (dim1LoopIdx = 0 .. ubFactorColLoopNum_ - 2) {
    CopyIn (LastRow,dim1, RowTail,  ColNormLen,  ColNormBlk);
    Compute(              RowTail,                ColNormBlk);
    CopyOut(LastRow,dim1, RowTail,  ColNormLen,  ColNormBlk);
}
CopyIn (LastRow,LastCol, RowTail,  ColTailLen,  ColTailBlk);
Compute(                 RowTail,                ColTailBlk);
CopyOut(LastRow,LastCol, RowTail,  ColTailLen,  ColTailBlk);
```

`Compute` 内部按 `LoopNum2VF` 拆段：`ComputeMaxExp` → `ComputeScale` → `ComputeData`，scale 路径再按 `SCALE_ALG` 与 `dstTypeMax` 选不同分支（含 `DynamicDtypeRange` / `cuBLASFP4` 等变体）。

---

## 5. 与 Tiling 模板对应总表

| Kernel | 入口 TilingKey | host 模板（场景） | 核分配粒度 | UB 中单次处理形状 | GM 连续性 | 循环嵌套 |
|---|---|---|---|---|---|---|
| `DynamicMxQuantNotTailAxis`（ubDim=2） | 111 | A-1 | 1D：blockFactor 个 chunk | `B × ubFactor` | 带跨距连续 | 1 层 task loop |
| `DynamicMxQuantNotTailAxis`（ubDim=0） | 100/101（A-3）/ 121（A-2） | A-2 / A-3 | 1D：blockFactor 个 chunk | `ubFactor × B × M` | 完全连续 | 1 层 task loop |
| `DynamicMxQuantNotTailAxisOptimizeHighPerf` | 1xxxx | B-小尾 | 1D：均衡 task | `blockNumPerTask × B × nAlignSize` | 完全连续 | 1 层 task loop（流水预取） |
| `DynamicMxQuantHP2000` | 2xxxx | B-大尾 | 1D：头/尾核分段 | `ubRowCount × ubRowLen` 2D tile | **不连续**（多个带跨距 2D 矩形） | 1 层 task loop + 内部按 B 拆段 |
| `DynamicMxQuantTailAxis` | 10/11/12 | C | 2D：`(coreRowIdx, coreColIdx)` | `RowNormalBlockNum × ColNormalBlockNum × 256` 内部再拆 | colTileNum=1 时连续，否则行内连续行间跨 | 2 层嵌套（row × col） |

### 5.1 输入需求一览（host 必须填进 TilingData 的字段）

> **粗体** = 该模板独有的关键字段；其余字段所有模板都依赖。

- **A**：`ubDim` / `uo` / `ubFactor` / `tailUbFactor` / `blockFactor` / `tailBlockFactor` / `isPad` / `calcMode` / `subNumForScale` / `subNumForFP16Scale`，加 P/Q/M/B/K 通用量
- **B-小尾**：**`totalTaskNum` / `blockNumPerTask`** / **`mAlignGroupCount`** / **`totalGroupNum`** / `quantAxisIsOdd` / `needPadPostAxis` / `nAlignSize`，加 Q/M/B 通用量
- **B-大尾**：**`loopNumPerHeadCore` / `loopNumPerTailCore`** / **`ubRowLen` / `ubRowLenTail`** / **`ubRowCount` / `ubRowCountTail`** / **`blockCountPerBatch`** / **`scaleRowCountPerBatch`** / `nAlignBlockCount` / `mAlignBlockCount` / `groupPerUb` / `quantAxisIsOdd`
- **C**：**`rowTileNum` / `colTileNum`** / **`rowNum` / `colNum`** / **`rowNormalBlockNum` / `rowTailLen`** / **`colNormalBlockNum` / `colTailLen`** / **`maxUbBlockNum`** / `ubSize`

### 5.2 偏移公式速查

| 模板 | x 起点 |
|------|--------|
| A ubDim=2 | `(bid×blockFactor / uo) × M × B + (bid×blockFactor % uo) × ubFactor` |
| A ubDim=0 | `bid × blockFactor × ubFactor × B × M` |
| B-小尾 | `firstBlockId / padBlockNumInAxis × Q × M + firstBlockId % padBlockNumInAxis × B × M`，其中 `firstBlockId = taskStartIdx × blockNumPerTask` |
| B-大尾（每 task） | `batchIdx × Q × M + rowInBatch × ubRowCount × M + colInBatch × ubRowLen` |
| C | `coreRowIdx × rowNormalBlockNum × colNum + coreColIdx × colNormalBlockNum × 256` |

### 5.3 通用搬入-计算-搬出抽象

所有模板都遵循同一抽象循环（差别在切分维度与跨距）：

```text
parse_tiling()              # 解析 TilingData，缓存常量
compute_core_offset(bid)    # bid → 本核首个 task 在 GM 上的偏移
init_ub_buffers()           # InitBuffer 三组 DB queue：inQ / outQ / scaleQ

for task in tasks_of_this_core:
    compute_task_geometry(task)            # 算 dataLen / rowCount / blockCount
    CopyIn  → DataCopyPad                  # GM → UB，必要时带 srcStride / rightPadding
    Compute → 具名 __simd_vf__ VF:        # VF 体内逐 vfLen 段（KERNEL-12；ops-nn 的 __VEC_SCOPE__ 只取指令链）：
                  absMax → scale & 1/scale → quant value → pack & write UB
    CopyOut → DataCopyPad                  # UB → GM（y）与 UB → GM（mxScale）
                                           # 必要时先 Interleave（B/C 的奇偶 block scale）
                                           # 末位 1 的 tilingKey：scale 临时写 workspace
post_process（可选）          # DynamicMxQuantPost：从 workspace 整理 mxScale 到最终位置
```

**差异点提炼**：
- **task 维度**：A/B 是 1D task-id；C 是 (row, col) 2D。
- **task 尺寸**：A 由 `ubFactor/B/M` 决定；B-小尾由 `blockNumPerTask` 决定；B-大尾由 `ubRowCount × ubRowLen` 决定；C 由 UB 内 `RowNormalBlockNum × ColNormalBlockNum` 决定。
- **跨距**：仅在沿 M 方向有切分时引入 srcStride（A-1 / B-大尾 / C-colTileNum>1）。
- **奇偶补齐**：B 与 C 在量化 block 数为奇数（`quantAxisIsOdd` / scale 列奇）时要补 dummy block 或 `Duplicate(0)` 预清 UB。

### 5.4 每 UB 单次计算量

> 这里的"单次 UB"指**单核内每完成一次 `CopyIn → Compute → CopyOut` 的循环体**处理的数据量。
> 因 `DB_BUFFER=2`（双 buffer 流水），UB 实际占用 = 表中"单 buffer 字节数" × 2。
> 表中行写 normal 头核情况；尾循环 / 尾核换成对应 `tail*` 变量即可（量级不变）。

| 场景 | 单次 UB 处理 x 元素数 | 单次 UB 写出 y 元素数 | 单次 UB 写出 scale 数 | 单 buffer 字节数（输入 x） | UB 内对应视图切片 |
|------|---------------------|--------------------|----------------------|------------------------|-------------------|
| **A-1**（ubDim=2） | `B × ubFactor` | `B × ubFactor` | `ubFactor` | `B × ubFactor × sizeof(T)` | 1 preK × B quant × ubFactor post |
| **A-2 / A-3**（ubDim=0） | `ubFactor × B × M`<br>(A-3 时 M=1) | 同 x | `ubFactor × M` | `ubFactor × B × M × sizeof(T)` | ubFactor preK × B quant × M post |
| **B-小尾** | `blockNumPerTask × B × M` 实数据（UB 内对齐到 `blockNumPerTask × B × nAlignSize`） | 同 x | `blockNumPerTask × nAlignSize` | `blockNumPerTask × B × nAlignSize × sizeof(T)` | blockNumPerTask 个量化 block × nAlignSize post（M 段整段拿） |
| **B-大尾** | `calcCol × calcRow` ≤ `ubRowCount × ubRowLen` | 同 x | `ceil(calcCol/B) × calcRow`（即每 block 在 calcRow 个 post 位置各 1 个 scale） | ≈ `ubRowCount × ubRowLen × sizeof(T)` | `ubRowCount` 量化轴行 × `ubRowLen` post 段，固定 1 P |
| **C**（normal） | `ubFactorRowNormalBlockNum × ubFactorColNormalBlockLen` ≤ `maxUbBlockNum × 32` | 同 x | `ubFactorRowNormalBlockNum × ubFactorColNormalBlockNum` | `ubFactorRowNormalBlockNum × ubFactorColNormalBlockLen × sizeof(T)`，**封顶 `maxUbBlockNum × 32 × sizeof(T)`** | rows × (列 normal block 数 × 32) |

> A-1 / A-2 的 buffer 大小直接由 `InitBuffer(inQueue_, DB_BUFFER, bufferSize_)` 给出，`bufferSize_` 即上表"单 buffer 字节数（输入 x）"列；
> B-小尾的 buffer 大小公式：`blockNumPerTask × alignedPostAxisSize × blockSize × sizeof(DTYPE_X)`；
> C 的 buffer 大小公式：`maxUbBlockNum × blockSize × sizeof(T)`，保证不管 row×col 怎么乘积都不会超 `maxUbBlockNum × 32` 元素。

**单核 UB 循环次数**（== 单核总 CopyIn 次数）：

| 场景 | 头核循环次数 |
|------|------------|
| A-1 | `blockFactor`（每核 task 数） |
| A-2 / A-3 | `blockFactor` |
| B-小尾 | `taskEndIdx_ − taskStartIdx_` |
| B-大尾 | `loopNumPerHeadCore` |
| C | `ubFactorRowLoopNum × ubFactorColLoopNum`（核内 row 段 × col 段） |

**和 host 切分量的对应关系**：

| host 模板 | 每核计算总量（来自 tiling 文档）| 每 UB 计算量 | 关系 |
|-----------|-------------------------------|-------------|------|
| A-1 | `blockFactor × ubFactor × B` | `B × ubFactor` | 总量 = blockFactor × 单次 UB |
| A-2 / A-3 | `blockFactor × ubFactor × B × M` | `ubFactor × B × M` | 总量 = blockFactor × 单次 UB |
| B-小尾 | `groupPerCore × 2B × nAlignNum` | `blockNumPerTask × B × nAlignSize` | 总量 ≈ (taskEndIdx − taskStartIdx) × 单次 UB；group 与 block 通过 `blockNumPerTask = groupPerUb × 2` 或均摊得到 |
| B-大尾 | `loopNumPerHeadCore × ubRowCount × ubRowLen` | `ubRowCount × ubRowLen` | 总量 = loopNumPerHeadCore × 单次 UB |
| C（头核） | `rowNormalBlockNum × colNormalBlockNum × 256` | ≤ `maxUbBlockNum × 32` | 总量 = (ubFactorRowLoopNum × ubFactorColLoopNum) × 单次 UB |

> 一句话：**单次 UB 计算量是把"每核总计算量"再除以"核内 UB 循环次数"，与 host 模板的 `ubFactor` / `blockNumPerTask` / `ubRowCount × ubRowLen` / `maxUbBlockNum` 直接绑定**。
