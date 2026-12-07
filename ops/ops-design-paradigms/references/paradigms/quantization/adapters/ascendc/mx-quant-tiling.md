# DynamicMxQuant Tiling 切分逻辑总结（以 arch35 为例）

> 范围：DynamicMxQuant host tiling 主入口 `Tiling4DynamicMxQuant` + 三个 Tiling 模板（A 通用 `DoTiling` / B 非尾轴优化 `DynamicMxQuantOptimzieTiling` / C 尾轴 BS=32 `DynamicMxQuantTailAxisTiling`）+ 三个对应的 TilingData 结构。

## 0. 入口与公共合轴

`Tiling4DynamicMxQuant` 在分发前完成校验与 `BaseCalc`，**所有模板都合轴**，得到三段视图：

| 维度 | 记号 | 计算 |
|------|------|------|
| 量化轴前 | `P = preAxisSize` | ∏ xShape[0 .. axis-1] |
| 量化轴   | `Q = quantAxisSize` | xShape[axis] |
| 量化轴后 | `M = postAxisSize` | ∏ xShape[axis+1 .. end]（尾轴时 = 1） |

辅助量：

| 记号 | 含义 |
|------|------|
| `B`  | `blockSize`，若 Q<B 则夹紧为 Q |
| `K`  | `blockNumInAxis = ceil(Q / B)`，量化轴沿 B 拆出的 block 个数 |
| `tailB` | 量化轴最后一个 block 实际长度（用于补尾） |
| `nAlignNum` | `M==64 ? 64 : 128`（后轴向量化对齐基数） |
| `isTailAxis` | 量化轴是不是最后一维 |

分发顺序（ops-nn `Tiling4DynamicMxQuant` 实际顺序）：

```
1. IsTailAxisQuantTemplate 通过（isTailAxis && (blockSize==32 或 NVFP4 scaleAlg=3 → blockSize=16)）→ 模板 C（尾轴）
2. else IsOptForNotLastQuantAxis 通过                                                     → 模板 B（非尾轴优化）
3. else                                                                                    → 模板 A（通用兜底）
```

> 源码先判尾轴模板再判优化模板（两者互斥：`IsOptForNotLastQuantAxis` 对 `isTailAxis` 直接返回 false），结果与"先 B 后 C"等价；NVFP4（scaleAlg=3）只走模板 C 的独立 kernel `dynamic_mx_quant_tail_axis_nvfp4.h`，本目录未沉淀。

`IsOptForNotLastQuantAxis` 准入：
- 若 `M ≤ 128`：要求 `B==32` 且 `M ≥ 64`（尾轴 M=1 自动排除）
- `GetNotAxisGroupPerUb > 0`（UB 至少能装下 1 个 group）

---

## 1. 模板 A — 通用基础 `DoTiling`

**TilingData**：`DynamicMxQuantTilingData`

### 1.1 涉及场景

| 场景 | 解释 |
|------|------|
| A-1：非尾轴 大尾 | `!isTailAxis` 且 `M > maxUbAvailable`（UB 一次装不下整个后轴） |
| A-2：非尾轴 小尾 | `!isTailAxis` 且 `M ≤ maxUbAvailable`（UB 能整放后轴）且 不满足模板 B 优化条件 |
| A-3：尾轴 非 32 | `isTailAxis` 且 `B ≠ 32`（M=1） |

### 1.2 TilingKey

| Key | 场景 | 备注 |
|-----|------|------|
| 100 / 101 | A-3 尾轴 | 末位 = `isOddScale`：K 为偶且尾轴 → `TPL_EVEN_SCALE`（直写 mxScale）；K 为奇 → `TPL_ODD_SCALE`（需 scale post） |
| 111 | A-1 非尾轴大尾 | 非尾轴**恒为** `TPL_ODD_SCALE`（末位 1，需 scale post），不论 K 奇偶 |
| 121 | A-2 非尾轴小尾 | 同上 |

> 末位判定来自 ops-nn `CalcTilingKey`：`isOddScale = (K % 2 == 0 && isTailAxis) ? TPL_EVEN_SCALE : TPL_ODD_SCALE`；`K` 为奇时 host 同时 `SetScheduleMode(1)`。
>
> **两套阈值相互独立，不要混用**：
> - `ubDim`（A-1 沿 M 切 UB vs A-2 整放 M、沿 P×K 切）由 `M > maxUbAvailable` 决定（`SpliteUB`，`maxUbAvailable = (ubSize − reserved) / N_BUFFER / bytesPerElem / EXIST_NODE_NUM / B`）；
> - TilingKey 的 `optiMode` 由 `M > vRegSize || B > 320` 决定（`CalcTilingKey`，`vRegSize = vfLen / dtypeSize / 2`，fp16/fp32 输入按 4B、bf16 按 2B 估算；`OPTIMISE_MAX_BLOCK_SIZE = 320`）。

dtype 不进 tilingKey，由 binary 编译期 `DTYPE_X/DTYPE_Y` 固化。

### 1.3 工作视图与每核计算

把合轴 3 段视图进一步拆成 4 段 `[P, K, B, M]`，再把 `P × K` 折叠成"外索引"得到 `[(P×K), B, M]`。

UB 容量：`maxUbAvailable = (ubSize − 2KB) / 2(buf) / 2(byte) / 3(node) / B`。

#### 场景 A-1：非尾轴 大尾（沿 M 切 UB）

- **UB 切分**：沿 M 切 `uo = ceil(M / ubFactor)` 段，每段长 `ubFactor`（向 2 对齐，尾段 `tailUbFactor`）
- **单次 UB chunk** = `1 × B × ubFactor` 元素
- **核切分**：把 `(P × K × uo)` 个 chunk 平摊到 `usedCoreNum` 个核
  - `blockFactor = ceil(P×K×uo / usedCoreNum)` 个 chunk/核，尾核 `tailBlockFactor`
- **每核计算量** = `blockFactor × ubFactor × B`
  - chunk 沿 `(P × K × uo)` 一维平摊，可能跨多个 (P×K) 外索引、也可能跨多个 M 段

#### 场景 A-2：非尾轴 小尾（M 整放，沿 P×K 切 UB）

- **UB 切分**：`ubFactor = postAxisSize` 整放 → 剩余 UB 再切 `(P×K)`，`ubFactor`（对齐到 K，含 `ubFactor / K` 个原 P 索引）
- **单次 UB chunk** = `ubFactor × B × M` 元素 = `(ubFactor/K) × Q × M`
- **核切分**：把 `uo = ceil(P×K / ubFactor)` 段平摊到 `usedCoreNum` 个核，每核 `blockFactor` 段
- **每核计算量** = `blockFactor × ubFactor × B × M` = **`(blockFactor × ubFactor / K) × Q × M`**
  - 即沿 P 切 `blockFactor × ubFactor / K` 个原 P 索引，量化轴 Q 与后轴 M 全量在本核处理

#### 场景 A-3：尾轴 非 32（M=1，沿 P×K 切 UB）

- 与 A-2 相同分支，但 `M=1`
- **每核计算量** = `blockFactor × ubFactor × B` = **`(blockFactor × ubFactor / K) × Q`**

> 当核数利用率 `≤ totalCoreNum/2` 且 UB factor 还能再切时，会回炉缩小 `maxUbAvailable` 重切 UB 以提高 task 数（拉满核）。
> `K` 为奇时调用 `SetScheduleMode(1)`（batch mode，所有核同步启动）。

### 1.4 关键 TilingData 字段

`usedCoreNum / blockFactor / tailBlockFactor / ubDim(0 或 2) / uo / ubFactor / tailUbFactor / blockSize / blockSizeNumInAxis(K) / tailBlockSize / isPad / preAxisSize(P) / postAxisSize(M) / isTailAxis / calcMode / subNumForScale / subNumForFP16Scale / dstTypeMax / invDstTypeMax`。

---

## 2. 模板 B — 非尾轴优化 `DynamicMxQuantOptimzieTiling`

**TilingData**：`DynamicMxQuant4OptimizeTilingData`

### 2.1 涉及场景

非尾轴下细分两路：

| 场景 | 条件 |
|------|------|
| B-小尾 | `M ≤ 128`, `B == 32`, `M ≥ 64`, `groupPerUb > 0` |
| B-大尾 | `M > 128`, `groupPerUb > 0` |

### 2.2 TilingKey

5 位编码：`tilingKey = 万位 × 10000 + 十位 × 10 + 个位`

| 位 | 取值 | 含义 |
|----|------|------|
| 万位 | `M ≤ 128 ? 1 : 2` | 1=小尾（B-小尾），2=大尾（B-大尾） |
| 十位 | `roundMode` | 0/1/4 → round / floor / rint |
| 个位 | `calcMode` | 0/1/2/3，由 `scaleAlg + dstTypeMax` 编出 |

> cpp 第 164 行注释与代码相反，以代码为准：**万位 1 = 小尾，2 = 大尾**。

### 2.3 工作视图与每核计算

#### 场景 B-小尾（M ≤ 128，以 group 为单位分核）

定义"group"：沿 Q 取 `2B` 元素 × 沿 M 取 `nAlignNum` 元素，固定 1 个 P 索引。

- **核切分**（以 group 为单元）：
  - `totalGroupNum = P × ceil(Q/(2B)) × ceil(M/nAlignNum)`
  - `groupPerCore  = ceil(totalGroupNum / totalCoreNum)`
  - `usedCoreNum   = ceil(totalGroupNum / groupPerCore)`
- **UB 切分**：`groupPerUb = (ubSize − 2KB) / 2(buf) / (xUb + yUb + scaleUb)` 个 group/UB
  - `xUb = nAlignNum × B × 2 × 2(byte)`、`yUb = nAlignNum × B × 2 × 1(byte)`、`scaleUb = 2 × nAlignNum × 1`
  - 单核里以 `blockNumPerTask` 个 block 为一个 task 循环执行：
    - 若 `groupPerUb × 2 × usedCoreNum < totalBlockNum` → `blockNumPerTask = groupPerUb × 2`（UB 满载）
    - 否则均摊到 `usedCoreNum`，再向 2 对齐
- **每核计算量** = **`groupPerCore × 2B × nAlignNum`** 元素
  - 即每核负责 `groupPerCore` 个 `2B × nAlignNum` 大小的 tile，每 tile 固定在某个 P 索引下
  - tile 沿 `(P × ceil(Q/(2B)) × ceil(M/nAlignNum))` 一维平摊
- `needPadPostAxis = (M % nAlignNum != 0)`，奇数 `mAlignBlockCount` 需补 dummy block 用于交织

#### 场景 B-大尾（M > 128，以 batch-block 为单位分核）

- **UB 切分**先行**确定 tile 形状**：
  - `ubRowLen  = vfLen / 2`（一次能装下的 post 元素数，FP16/BF16）
  - `ubRowCount = groupPerUb × 2 × B`（一次能装下的 quant 行数；`groupPerUb` 与小尾共用 `GetNotAxisGroupPerUb`：`xUb = nAlignNum × B × 2 × bytesInputAndScratch`（fp32 输入另加 2B bf16 中转）、`yUb = nAlignNum × B × 2 × MAX_BYTES_OF_OUTPUT_TYPE`、`scaleUb = 2 × nAlignNum × 1`，`M > nAlignNum` 时再加 `2 × nAlignNum × 2`（1/scale）与 `2 × nAlignNum × 1`（scale interleave）两个临时区；`groupPerUb = (ubSize − RESERVED_UB_SIZE) / N_BUFFER / 以上之和`，`== 0` 即不准入模板 B）
  - 即每个 task tile = `ubRowCount × ubRowLen` 元素，固定 1 个 P 索引
- **核切分**（以 task tile 为单元）：
  - `mAlignBlockCount  = ceil(Q / ubRowCount)`（沿 Q 切几段）
  - `nAlignBlockCount  = ceil(M / ubRowLen)`（沿 M 切几段）
  - `blockCountPerBatch = nAlignBlockCount × mAlignBlockCount`（每个 P 索引下 task 数）
  - `totalTaskNum = P × blockCountPerBatch`
  - `usedCoreNum = min(totalCoreNum, totalTaskNum)`
  - 头核 `loopNumPerHeadCore = ceil(totalTaskNum / totalCoreNum)` 个 task，尾核 `loopNumPerTailCore = totalTaskNum / totalCoreNum`
- **每核计算量** = **`loopNumPerHeadCore × ubRowCount × ubRowLen`**（头核；尾核换成 `loopNumPerTailCore`）
  - 沿 (Q, M) 两个方向同时切，沿 P 跨 batch 累加 task

### 2.4 关键 TilingData 字段

`usedCoreNum / blockSize / isPad / tailBlockSize / quantAxisSize(Q) / postAxisSize(M) / nAlignSize / mAlignBlockCount / nAlignBlockCount / mAlignGroupCount / quantAxisIsOdd / totalGroupNum / groupPerUb / totalBlockNum / blockNumPerTask / totalTaskNum / loopNumPerHeadCore / loopNumPerTailCore / ubRowLen / ubRowLenTail / ubRowCount / ubRowCountTail / blockCountPerBatch / scaleRowCountPerBatch / needPadPostAxis`。

---

## 3. 模板 C — 尾轴 + blockSize=32 `DynamicMxQuantTailAxisTiling`

**TilingData**：`DynamicMxQuantTailAxisTilingData`

### 3.1 涉及场景

`isTailAxis == true` 且 `B == 32`（含 Q < 32 被夹紧为 32 的情况）。

### 3.2 TilingKey

```
tilingKey = 10 + scaleAlg          → 10 / 11 / 12
```

dtype 同样由 binary 模板参数固化。

### 3.3 工作视图与每核计算

合轴方式退化为 2D：

```
rowNum = ∏ xShape[0 .. dimNum-2]      // ≈ P × Q 之前所有维度
colNum = xShape[dimNum-1]             // = 尾轴 = 量化轴 Q
```

视图：`[rowNum, colNum]`，量化沿列方向。

- **slice 粒度自适应**（按 `sliceSize ∈ {256, 512}` 选 col 段长）：
  - 默认 `sliceSize = 512`
  - 若 `rowNum × ceil(colNum/512) ≤ totalCoreNum × 0.75` → 改用 256（拆细以拉满核数）
- **核切分（2D 负载均衡）**：
  - `rowBlockLoopNum = rowNum`
  - `colBlockLoopNum = ceil(colNum / sliceSize)`
  - `usedCoreNum = min(totalCoreNum, rowBlockLoopNum × colBlockLoopNum)`
  - `AutoTiling` 枚举 `m × n = usedCoreNum`（m 为行切核数，n 为列切核数），按 `(delta, m)` 升序选最均衡的 `(rowTileNum, colTileNum)`
  - 修正后：
    - `rowNormalBlockNum = ceil(rowBlockLoopNum / rowTileNum)`（头核每核行数）
    - `colNormalBlockNum = ceil(colBlockLoopNum / colTileNum) × sliceSize / 256`（头核每核 1×256 块数）
    - `rowTailLen = rowNum − rowNormalBlockNum × (rowTileNum − 1)`
    - `colTailLen = colNum − colNormalBlockNum × 256 × (colTileNum − 1)`
- **UB 切分**：用 `maxUbBlockNum` 表达单次 UB 能并行处理的 1×32 block 数
  - FP4：`maxUbBlockNum = ubSize / (256 × (4 + 1) + 8 × (2 + 2 + 2)) × 8`
  - FP8：`maxUbBlockNum = ubSize / (256 × (4 + 2) + 8 × (2 + 2 + 2)) × 8`
  - 公式中 `4/2/1` 分别对应输入 db、FP8 输出 db、FP4 输出 db；`× 8` 把 1×256 单元折算成 1×32 单元
- **每核计算量**：
  - 头核 = **`rowNormalBlockNum × (colNormalBlockNum × 256)`** = `rowNormalBlockNum × 行内列元素数`
  - 行尾核 = `rowTailLen × (colNormalBlockNum × 256)`
  - 列尾核 = `rowNormalBlockNum × colTailLen`
  - 行列同时为尾 = `rowTailLen × colTailLen`

### 3.4 关键 TilingData 字段

`tilingKey / ubSize / roundMode / blockSize / usedCoreNum / rowTileNum / colTileNum / rowNum / colNum / colNormalBlockNum / colTailLen / rowNormalBlockNum / rowTailLen / maxUbBlockNum / dstTypeMax / invDstTypeMax`。

---

## 4. 三模板速查对照

| 维度 | 模板 A 通用 | 模板 B 优化 | 模板 C 尾轴 BS=32 |
|------|-------------|-------------|--------------------|
| **是否合轴** | 是 | 是 | 是 |
| **合轴视图** | `[P, Q, M]` → 工作视图 `[P×K, B, M]` | `[P, Q, M]` | `[rowNum, colNum]`（列=Q） |
| **典型场景** | 尾轴非 BS32、非尾轴小尾非 BS32、非尾轴极小 M (<64) | 非尾轴大尾（M>128）/ 小尾 BS32 (M∈[64,128]) | 尾轴 + BS32 |
| **核切分单位** | UB chunk（`(P×K) × uo` 个） | 小尾 group（`2B × nAlignNum`）/ 大尾 task tile（`ubRowCount × ubRowLen`） | 2D 块（`rowSeg × 256 col`） |
| **每核计算量** | A-1: `blockFactor×ubFactor×B`<br>A-2: `(blockFactor×ubFactor/K)×Q×M`<br>A-3: `(blockFactor×ubFactor/K)×Q` | 小尾: `groupPerCore × 2B × nAlignNum`<br>大尾: `loopNumPerHeadCore × ubRowCount × ubRowLen` | 头核: `rowNormalBlockNum × (colNormalBlockNum × 256)` |
| **UB 切分对象** | 沿 M 或沿 P×K | 沿 (Q × M)（以 group 或 row 为单元） | 沿 (row × col)（以 1×32 block 计） |
| **UB 切分输出** | `ubFactor / tailUbFactor / ubDim` | 小尾: `groupPerUb / blockNumPerTask`<br>大尾: `ubRowLen / ubRowCount` | `maxUbBlockNum`（1×32 block 数） |
| **TilingKey** | 100/101（A-3）/ 111（A-1）/ 121（A-2） | 1xxxx(小尾)/2xxxx(大尾)，后位编码 roundMode 与 calcMode | 10/11/12 |
| **Workspace** | `workspaceSize + align(mxScaleSize, 512)` | `workspaceSize` | `workspaceSize` |

> - `workspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize()`（三模板相同，ops-nn 三份 tiling 均为 `workspaces[0] = tilingParam.workspaceSize`）；模板 A 额外加 `CeilAlign(mxScaleSize, 512)` 作为 scale post（K 奇或非尾轴）的中转区。
> - **空 Tensor**：三份 tiling（`dynamic_mx_quant_tiling_arch35.cpp` / `_tail_axis_` / `_optimize_`）均无 `numel == 0` 的早退或专门处理，行为未在本目录确认；设计时需显式决定（Host 早退返回空输出，或验证现有路径）。
> - **mxScale 的 InferShape 三模板通用**（`dynamic_mx_quant_infershape.cpp`）：`K = ceil(xShape[axis] / blockSize)`；`scaleShape = xShape`，`scaleShape[axis] = ceil(K / 2)`，再 `AppendDim(2)`。x rank 限 1~7；量化轴为未知维时该维保持未知。

## 5. 场景路由速查

```
BaseCalc 合轴 → (P, Q, M, isTailAxis, K, B, isBlockSize32)
        │
        ▼
isTailAxis && (B==32 或 NVFP4 scaleAlg=3→B=16)?      ← 源码先判尾轴模板
  ├─ true                                → 模板 C（tilingKey 10/11/12；NVFP4 走独立 kernel）
  └─ false
        │
        ▼
IsOptForNotLastQuantAxis?（非尾轴 + 优化准入）→ 模板 B
  │      ├─ M ≤ 128, B=32, M≥64          → B-小尾（tilingKey 1xxxx）
  │      └─ M > 128                      → B-大尾（tilingKey 2xxxx）
  └─ false                               → 模板 A
        │  ├─ 非尾轴 + M > maxUbAvailable → A-1（key 111；非尾轴恒为末位 1）
        │  ├─ 非尾轴 + M ≤ maxUbAvailable → A-2（key 121）
        │  └─ isTailAxis + B≠32            → A-3（key 100/101）
```

| 输入形态举例 | 选中模板与场景 | 每核计算量 |
|---|---|---|
| `[B,T,H], axis=-1, bs=32` | C | `rowNormalBlockNum × colNormalBlockNum × 256` |
| `[B,T,H], axis=-1, bs=64` | A-3 | `(blockFactor × ubFactor / K) × Q` |
| `[B,H,T], axis=-2, T=256, bs=32` | B-大尾 | `loopNumPerHeadCore × ubRowCount × ubRowLen` |
| `[B,H,T], axis=-2, T=64, bs=32` | B-小尾 | `groupPerCore × 64 × nAlignNum` |
| `[B,H,T], axis=-2, T=64, bs=64` | A-2 | `(blockFactor × ubFactor / K) × Q × M` |
| `[B,H,T], axis=-2, T=32, bs=32` | A-2（M=T 极小） | 同上 |
| 任意 + B 过大导致 `groupPerUb=0` | A（兜底） | 走对应 A-1/A-2/A-3 |

---

## 6. Kernel 侧偏移计算与数据连续性

> 说明：所有模板都用 `blockIdx_ = GetBlockIdx()` 拿到核 id；下方 `bid` 即 `blockIdx_`，并令视图 `[P, Q, M]`、`B=blockSize`、`K=ceil(Q/B)`。
> "数据连续性"指**本核负责的 GM 输入 x 范围**在原 tensor 上是否物理连续；输出 y 与 mxScale 的连续性同形（仅元素字节数不同），不重复列出。

### 6.1 模板 A

核分配（任务粒度）：
- `blockLoopOffset_ = bid × blockFactor_`（尾核循环数为 `tailBlockFactor_`）
- 每核负责 task-id 连续区间 `[bid × blockFactor, bid × blockFactor + blockFactor)`

task-id 平铺规则：把工作视图看成 `[(P×K), B, M]`，task-id 沿哪个轴展开取决于 `ubDim`。

#### A-1（`ubDim = 2`，沿 M 切 UB）

- task 形状：`1 × B × ubFactor`（固定 1 个 preK 索引下的一段 post 切片）
- task-id 编号：`taskId = preK_idx × uo + post_seg_idx`
  - `preK_idx = blockLoopOffset / uo`，`post_seg_idx = blockLoopOffset % uo`
- 核起始 GM 偏移（输入 x）：
  ```
  blockOffset_  = (blockLoopOffset / uo) × postAxisSize × blockSize
                + (blockLoopOffset % uo) × ubFactor
  scaleOffset_  = (blockLoopOffset / uo) × postAxisSize
                + (blockLoopOffset % uo) × ubFactor
  ```
  > `isPad=true` 时上述公式按 `fullBlockSizeNumInAxis × blockSize + tailBlockSize` 修正最后一段 block 的实际长度。
- 核内迭代步进（`Process` 内）：
  - 默认 `xGmOffset += ubFactor`（沿 M 推进一段）
  - 当 `(loopIdx + blockLoopOffset) % uo == 0`（跨到下一个 preK_idx）时额外 `xGmOffset += postAxisSize × (blockCount - 1)`
- **连续性**：核内本质上沿 M 滑窗、滑到尾再跳到下一个 preK 的对应位置；**跨 preK 时虽然 task-id 连续，但每段 task 内只读 ubFactor 个 post 元素，需要按 `(blockSize × postAxisSize)` 跨距重叠读 B 行 → 严格意义"非连续"，但跨段时仍是物理上紧接的下一行起点，**带跨距连续**。

#### A-2 / A-3（`ubDim = 0`，沿 P×K 切 UB）

- task 形状：`ubFactor × B × M`（一次 UB load 装下 `ubFactor / K` 个原 P 索引的整段 quant×post）
- task-id 编号：直接是 `preK_segment_idx`（沿 `(P×K)` 一维平摊）
- 核起始 GM 偏移：
  ```
  blockSizeNumInPreCore = blockLoopOffset × ubFactor
  scaleBlockOffset_     = blockSizeNumInPreCore × postAxisSize
  blockOffset_          = scaleBlockOffset_ × blockSize       // 等于 blockSizeNumInPreCore × Q × M
  ```
- 核内迭代步进：`offset += dataLen`，`dataLen ≈ ubFactor × B × M`
- **连续性**：每个 task 都是物理连续的 `ubFactor × B × M` 段，task 之间也紧接（同一核内是 `blockFactor` 个连续段）。**完全连续**。

### 6.2 模板 B-小尾

核分配（负载均衡）：

```
avgTaskNum    = totalTaskNum / usedCoreNum
tailTaskNum   = totalTaskNum % usedCoreNum
taskStartIdx_ = bid × avgTaskNum + min(bid, tailTaskNum)
taskEndIdx_   = taskStartIdx_ + avgTaskNum + (bid < tailTaskNum ? 1 : 0)
```

- 前 `tailTaskNum` 个核多分 1 个 task，每核负责连续 `[taskStartIdx_, taskEndIdx_)`
- 每个 task = `blockNumPerTask` 个 block；每个 block = `blockSize × nAlignNum` 元素
- 核起始行偏移：
  ```
  nextInRowOffset_ = (taskStartIdx × blockNumPerTask) / padBlockNumInAxis × quantAxisSize
                   + (taskStartIdx × blockNumPerTask) % padBlockNumInAxis × blockSize
  inOffset         = nextInRowOffset_ × postAxisSize       // GM 上 x 的起点
  ```
  其中 `padBlockNumInAxis = mAlignGroupCount × 2`（量化轴对齐 group 后 block 数）。第一项是跨过完整 batch 的偏移，第二项是 batch 内沿 Q 方向的偏移。
- 核内迭代：`taskIdx` 从 `taskStartIdx_` 累加到 `taskEndIdx_`，每次 `CopyIn` 取 `blockNumPerTask` 个 block（M 方向整段，`needPadPostAxis` 时按行 burst）
- **连续性**：核负责的 block 在 task-id 编号上连续，物理上对应 `(P, Q, M)` 中沿 Q 方向连续的一段区间（M 整段拿出），所以**核内输入物理上是连续的一大块**（仅当 `needPadPostAxis` 时按行带 stride 搬入，但 GM 上仍是连续的）。

### 6.3 模板 B-大尾（kernel 类 `DynamicMxQuantHP2000`）

核分配（头尾核两段式）：

```
headCoreNum = totalTaskNum <= totalCoreNum
            ? totalTaskNum
            : totalTaskNum % usedCoreNum
if bid < headCoreNum:
    loopPerCore_ = loopNumPerHeadCore
    blockOffset_ = bid × loopPerCore_
else:
    loopPerCore_ = loopNumPerTailCore
    blockOffset_ = headCoreNum × loopNumPerHeadCore + (bid - headCoreNum) × loopPerCore_
```

- 头核多分 1 个 task；每核负责连续 task-id `[blockOffset_, blockOffset_ + loopPerCore_)`
- 单个 task 拆解（`InitCalcParams`）：
  ```
  curTask    = blockOffset_ + index
  batchIdx   = curTask / blockCountPerBatch                 // P 维度索引
  rowInBatch = (curTask % blockCountPerBatch) / nAlignBlockCount  // Q 维度段索引
  colInBatch = (curTask % blockCountPerBatch) % nAlignBlockCount  // M 维度段索引

  ubOffset_  = batchIdx   × (quantAxisSize × postAxisSize)
             + rowInBatch × (ubRowCount × postAxisSize)
             + colInBatch ×  ubRowLen                       // GM 上 x 的起点
  ```
- task tile 形状：`ubRowCount × ubRowLen`（Q 方向 ubRowCount 行 × M 方向 ubRowLen 列）
- **连续性**：
  - **task 内不连续**：tile 是 2D 切片，每行 `ubRowLen` 个元素后要跨 `(postAxisSize − ubRowLen)` 个元素到下一行（DataCopyPad 用 `(postAxisSize - dataLen) × sizeof` 作为 srcStride）
  - **task 间也不连续**：相邻 task-id 沿 (batch, Q-row, M-col) 三轴展开，每跨一个 col 段跳 `ubRowLen`、每跨一个 row 段跳 `ubRowCount × postAxisSize`、每跨一个 batch 跳 `Q × M`
  - 即每核访问的是 GM 中**多个带跨距的 2D 小矩形拼接**

### 6.4 模板 C

核分配（二维 grid）：

```
coreColIdx_ = bid % colTileNum
coreRowIdx_ = bid / colTileNum                                 // 按列主排列
xGmOffset_  = coreRowIdx_ × rowNormalBlockNum × colNum
            + coreColIdx_ × colNormalBlockNum × 8 × blockSize  // 8 × 32 = 256
scaleOffset = coreRowIdx_ × rowNormalBlockNum × scaleColNum
            + coreColIdx_ × colNormalBlockNum × 8
```

- 每核负责一个二维子块：行范围 `rowNormalBlockNum`（行尾核为 `rowTailLen`），列范围 `colNormalBlockNum × 256`（列尾核为 `colTailLen`）
- 核内再按 `ubFactorRowLoopNum × ubFactorColLoopNum` 二维循环搬入 UB，UB 内偏移：
  ```
  offset = dim0LoopIdx × (ubFactorRowNormalBlockNum × colNum)
         + dim1LoopIdx ×  ubFactorColNormalBlockLen
  ```
- **连续性**：
  - **行内连续**：本核分到的列段在 GM 上是 `colNormalBlockNum × 256` 个**物理连续**的列元素
  - **行间跳跃**：相邻两行之间跨 `colNum` 个元素（DataCopyPad 的 `srcStride = (colNum − ubFactorColNum) × sizeof`）跳过未分配给本核的列
  - 当 `colTileNum == 1`（即没沿 M/colNum 切核）时整块连续；`colTileNum > 1` 时是带跨距的 2D 子矩形

### 6.5 连续性速查

| 场景 | 核分到的 GM 数据形态 | 是否物理连续 |
|------|---------------------|--------------|
| **A-1** ubDim=2 | 沿 (P×K, M-segment) 的一维 task 序列，每 task = `B × ubFactor` | 跨距连续（核内基本紧接） |
| **A-2 / A-3** ubDim=0 | 沿 (P×K) 连续 `blockFactor × ubFactor` 段，每段 = `B × M` | **完全连续** |
| **B-小尾** | 沿 group 序列连续 `groupPerCore` 个 group，每 group = `2B × nAlignNum` | **完全连续**（M 整段拿出） |
| **B-大尾** | 沿 task-id 连续，但每 task = `ubRowCount × ubRowLen` 2D tile | **不连续**（每行跨 M，每 task 跨 Q/batch） |
| **C** colTileNum=1 | 一片连续行 (`rowNormalBlockNum × colNum`) | **完全连续** |
| **C** colTileNum>1 | 矩形子块 (`rowNormalBlockNum × colNormalBlockNum × 256`) | 行内连续，行间跨 `colNum` |

> 规律：**只在 M 方向切核或切 UB 时数据才会带跨距**（A-1 沿 M 切 UB、B-大尾沿 M 切 task、C 沿 col 切核）；其他场景核内数据都是物理连续的一大段。
