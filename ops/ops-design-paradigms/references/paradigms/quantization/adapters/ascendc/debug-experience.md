# Quantization 类算子 已知陷阱与定位经验

> **定位**：本文档是**经验知识库**，不是自检流程本身。
> - **使用场景 1（生成后初查参考）**：在常规自检流程之后，对照本文档已知陷阱条目，确认生成代码未踩坑。
> - **使用场景 2（出错反查参考）**：算子在 NPU 实测出现典型现象（VEC_ERROR / 精度部分错 / 行错位）时，按现象反查根因。
>
> **经验来源**：fake_quant_affine_cachemask PH 路径精度修复实战、dequant_bias 算子全流程 debug。

---

## 一、已知陷阱知识库

### 陷阱 1 ｜ UB 行间地址未 32B 对齐 → `VEC_ERROR`

**触发条件**：kernel VF 循环中使用 `Reg::DataCopy<DIST_UNPACK_B16 / DIST_PACK_B32 / ...>` 这类微 API，多行处理（`baseN > 1`）时每行起始 UB 偏移 = `j * segLen * sizeof(T)`。当 `segLen * sizeof(T)` 不是 32B 倍数时，`j ≥ 1` 的行起始地址落到未对齐 lane。

**典型踩坑组合**：`segLen ∈ {7, 15, 17, 31, 33, 63, 65}` 与 fp16/fp32 的组合、`segLen=4` fp32、`segLen=8` fp16。

**规避方法**：tiling 阶段检测，未对齐时强制 `baseN = 1`：
```cpp
if ((dim * dtypeBytes) % BLOCK_SIZE != 0) {
    r.baseN = 1;  // VF 每次只处理 1 行，rowOffElems = 0，地址恒对齐
}
```

**代价权衡**：未对齐场景多核单行处理，性能小幅下降；功能正确性优先。`blockAxis == 2` 时 `baseN` 本就为 1，不受影响。

---

### 陷阱 2 ｜ TBuf 跨 pipe 缺同步 → 相邻行/迭代数据错位

**触发条件**：使用 `TBuf`（**不是** `TQue`）承载跨 pipe 数据传递。`TBuf` 不会自动插入队列保护。

**典型现象**：相邻 row 的输出**互换**（`Actual[row0] ≈ Expected[row1]`、`Actual[row1] ≈ Expected[row0]`），呈 XOR-1 配对错位。精度通常 12–50%。

**错误场景**：
```
DataCopyPad(tbuf, ...)    // MTE2 pipe 写
   ↓ 无同步
Cast(fp32buf, tbuf, ...)  // V pipe 读 → 可能在 MTE2 写回之前就读
   ↓
下一轮 DataCopyPad(tbuf, ...)  // MTE2 写 → 可能与上一轮 V 读重叠
```

**正确范式（现行标准：Mutex 临界区，dev-rules §5.5.5）**：MTE2 写、V 读、以及下一轮 MTE2 覆写分别包在同一 `mutexId` 的临界区内，靠互斥完成 `MTE2 → V` 的 RAW 与 `V → MTE2`（跨迭代）的 WAR 保护：
```cpp
uint8_t mutexId = AscendC::AllocMutexID();           // Process 开头申请，整个 Process 共用
for (...) {
    AscendC::Mutex::Lock<PIPE_MTE2>(mutexId);        // MTE2 临界区：写 tbuf
    AscendC::DataCopyPad(sSeg, gm[0], sp, sPad);
    AscendC::Mutex::Unlock<PIPE_MTE2>(mutexId);

    AscendC::Mutex::Lock<PIPE_V>(mutexId);           // V 临界区：读 tbuf（与 MTE2 临界区互斥 → RAW）
    Cast(...);
    AscendC::Mutex::Unlock<PIPE_V>(mutexId);         // 解锁后下一轮 MTE2 才能覆写（→ WAR）
}
AscendC::ReleaseMutexID(mutexId);
```
Lock/Unlock 必须成对且同一对同 PIPE；同一 kernel 内不要混用 Mutex 与 `SetFlag`/`WaitFlag` 事件对。CANN 9.3.0 `basic_api/kernel_common.h` 提供 `AscendC::Mutex::Lock/Unlock<pipe>`、`AllocMutexID`、`ReleaseMutexID`。

**规则**：凡是用 TBuf 承载跨 pipe 数据传递，必须用 Mutex 临界区串行化（[common-constraints.md](common-constraints.md) PLAT-02）。

---

### 陷阱 3 ｜ `DataCopyPad` 源 GM 偏移未 32B 对齐 → UB 数据起点漂移

**触发条件**：`DataCopyPad(ubBuf, gmTensor[gmOff], blockLen=...)` 中 `gmOff * sizeof(T)` 不是 32B 倍数。

**根因**：MTE2 GM 读以 32B granule 发起。硬件按 `floor_align(gmOff, 32B)` 起送数据到 UB，`ubBuf[0]` 实际持有的是 `gm[floor_aligned_index]`，**不是** `gm[gmOff]`。

**典型现象**：小 segN 场景（如 fp32 segN < 8 / fp16 segN < 16）且切分偏移非 32B 对齐时，数据起点漂移无法被后续大块覆盖纠正，整段错位，精度 0%。

**解决方案：整张加载 + 全局 index 取值**
- 从 `gm[0]`（天然 32B 对齐）加载整段到 UB；
- VF 内按全局 offset 索引（`sPtr + globalBaseOff + j`），不用相对索引；
- 前提：整张数据规模可放入 UB（如 scale/zp 维度通常 ≤ 几 KB）；
- 配套：UB buf 容量需按 32B / VL 对齐 ceil 分配。

---

### 陷阱 4 ｜ 多 union 切分场景 tail 判定遗漏

**触发条件**：`blockUnion > 1`（双切场景）且 kernel `Init` 中 `isTail` 仅按全局 `blockIdx == numCore - 1` 判定。

**根因**：`blockUnion > 1` 时**每个 union 内部都有自己的 tail**。错误判定会让非全局 tail 核仍按 `blockFactor` 处理本应使用 `blockTailFactor` 的尾块，造成越界写入下一个 union 的起点数据。

**典型现象**：精度 94–99%，仅约数 % 元素偏差（非全错，易被忽略），错位通常出现在 union 边界附近。

**正确写法**：
```cpp
int64_t innerForTail = (blockUnion > 1) ? (blockIdx % blockUnion) : 0;
bool isTail = (blockUnion > 1)
                  ? (innerForTail == blockUnion - 1)
                  : (blockIdx == numCore - 1);
```

**规则**：凡涉及 `blockUnion > 1` 的多维切分，tail 判定必须用 union 内相对 index，而非全局 blockIdx。

---

### 陷阱 5 ｜ bf16 在 golden 侧需特殊处理

**触发条件**：bf16 dtype 路径在 numpy 侧无法直接处理。

**处理方法**：通过 `ml_dtypes.bfloat16` 检测 + `astype(np.float32)` 中转计算。

---

### 陷阱 6 ｜ Align16 对齐与 Tiling baseN 不匹配 → NO_OUTPUT（kernel 挂死）

**触发条件**：Kernel Init 中 pipe buffer 按 `Align16(baseLen) × baseN × elemSize` 分配，但 Tiling 计算 `baseN` 时用 `baseLen × bytesPerElem`（未对齐），导致 baseN 被高估，buffer 分配超 UB。

**典型场景**：N=3（Align16(3)=16），baseLen=3，bytesPerElem=14（无 bias+as），maxElemsPerRow=3×14=42，baseN≈availableUB/42≈6000。但实际每行需 Align16(3)×14=224 字节，buffer 分配 6000×16×4=384KB 仅 X 一个 queue，远超 UB，kernel 挂死。

**规避方法**：Tiling 的 `maxElemsPerRow` 必须用 `Align16(baseLen)`：
```cpp
int64_t alignLenVal = (baseLen + 15) / 16 * 16;
int64_t maxElemsPerRow = alignLenVal * bytesPerElem;
int64_t baseN = availableUB / maxElemsPerRow;
```

**排查要点**：出现 NO_OUTPUT 时优先检查 tiling 计算的 baseN 是否与实际 buffer 分配一致。

---

### 陷阱 7 ｜ DataCopyPad stride 单位误解（local tensor 为 32B）

**触发条件**：`DataCopyExtParams.dstStride/srcStride` 在对应 local tensor 时单位为 32B，不是 byte。错误地用 byte 计算会导致 stride 值偏大一个数量级。

**典型场景**：CopyInX 的 dstStride 应为 `(Align16(curLen)×elemSize - padBytes) × / 32`，而不是直接用 byte 差值。

**正确写法**：
```cpp
int64_t padBytes = ((curLen × elemSize + 31) / 32) × 32;
copyParams.dstStride = (Align16(curLen) × elemSize - padBytes) / 32;  // 32B 单位
```

---

### 陷阱 8 ｜ ReplicateRows gap 未零填充 → 精度部分错

**触发条件**：WS/Bias 用 MultiCopy ReplicateRows 在 UB 中做行广播时，`loopSize[0]=paramLen` 只写有效元素，gap（paramLen 到 Align16(paramLen)）保持 UB 初始值。VF compute 处理 totalCount = nRows × Align16(curLen) 时，gap 位置参与计算产生错误结果。

**典型现象**：非 16 对齐 N（N=7/13/15 等）精度 0.X%~几十 %，对齐 N（N=16/32）100% 通过。

**规避方法**：必须设 `loopRpSize[0]` 补 0：
```cpp
mc.loopSize[0] = paramLen;
mc.loopRpSize[0] = Align16(paramLen) - paramLen;  // gap 填 0
```

---

### 陷阱 9 ｜ 多 batch 循环 CopyInX/CopyOutY 缺失行偏移 → 精度几乎全错

**触发条件**：baseN < curRows_ 时，Process 分多 batch 循环处理数据。CopyInX 始终读 xGm_[0]，CopyOutY 始终写 yGm_[0]，导致：
- batch 0 正确写入 y[0..baseN-1]
- batch 1 读 x[0..baseN-1]（非 x[baseN..2*baseN-1]），覆盖写回 y[0..baseN-1]
- y[baseN..M-1] 从未被写入，保持垃圾

**典型现象**：M > baseN 的用例精度极差（约 1/256 = 0.39% 匹配，对应 x≈0 的元素）。

**规避方法**：CopyInX 和 CopyOutY 必须传 batch 行偏移：
```cpp
// CopyInX 使用 rowOff × dim1 + colOff
DataCopyPad(xLocal, xGm_[rowOff × tiling_.dim1 + colOff], ...)
// CopyOutY 同样
DataCopyPad(yGm_[rowOff × tiling_.dim1 + colOff], yLocal, ...)
```

---

### 陷阱 10 ｜ StoreDist::DIST_PACK4_B32 误用于 16bit 类型

**触发条件**：`DataCopy<fp16/bf16, StoreDist::DIST_PACK4_B32>` 将 16bit 输出以 4×32B=128B 粒度打包，与 fp16/bf16 的 2×32B=64B 粒度不匹配。

**正确用法**：`DIST_PACK_B32`（2 个 16bit 元素 pack 成 32B）用于 fp16/bf16；`DIST_PACK4_B32` 仅用于 8bit 类型。

---

### 陷阱 11 ｜ 分核 cache line 32 对齐过度 → 多核利用率低

**触发条件**：`CalcBlockSplit` 中 `blockFactor = CeilAlign(CeilDiv(M, coreNum), 32)` 将每核行数强制 32 对齐。M 较小时 blockFactor 被垫高，实际开核数下降。

**典型场景**：M=32 时 CeilDiv(32,56)=1 → CeilAlign(1,32)=32 → CeilDiv(32,32)=1，56 核只用 1 核。

**规避方法**：`blockFactor = CeilDiv(M, coreNum)`，免 32 对齐。Cache line 不对齐的多核间 false sharing 影响远小于核用不满的损失。

---

## 二、典型现象反查表

| 现象 | 大概率根因 | 详见 |
|---|---|---|
| NPU 抛 `VEC_ERROR encountered`，无输出 | UB 行间地址未 32B 对齐 | [陷阱 1](#陷阱-1--ub-行间地址未-32b-对齐--vec_error) |
| 精度 12–50%，相邻行输出**互换**（XOR-1 配对） | TBuf 跨 pipe 缺同步 | [陷阱 2](#陷阱-2--tbuf-跨-pipe-缺同步--相邻行迭代数据错位) |
| 精度 0% 或大面积错，小 segN + 非对齐偏移 case 全错 | DataCopyPad 源 GM 32B granule 漂移 | [陷阱 3](#陷阱-3--datacopypad-源-gm-偏移未-32b-对齐--ub-数据起点漂移) |
| 精度 94–99%，约数 % 元素偏差，union 边界附近错位 | 多 union 场景 tail 判定漏 per-union 边界 | [陷阱 4](#陷阱-4--多-union-切分场景-tail-判定遗漏) |
| bf16 用例 golden 失败 | numpy 无法直接处理 bf16 | [陷阱 5](#陷阱-5--bf16-在-golden-侧需特殊处理) |
| NO_OUTPUT（kernel 挂死，无任何输出） | Tiling baseN 与 Align16 buffer 不匹配 | [陷阱 6](#陷阱-6--align16-对齐与-tiling-basen-不匹配--no_outputkernel-挂死) |
| 小 N case 精度几乎全错（~0.3% 匹配） | CopyInX/CopyOutY 多 batch 缺行偏移 | [陷阱 9](#陷阱-9--多-batch-循环-copyinxcopyouty-缺失行偏移--精度几乎全错) |
| 非对齐 N 精度部分错，对齐 N 全对 | ReplicateRows gap 未零填充 或 StoreDist 误用 | [陷阱 8](#陷阱-8--replicaterows-gap-未零填充--精度部分错) 或 [陷阱 10](#陷阱-10--storedistdist_pack4_b32-误用于-16bit-类型) |
| 多核利用率远低于预期（M 小场景） | 分核 32 对齐过度 | [陷阱 11](#陷阱-11--分核-cache-line-32-对齐过度--多核利用率低) |
| N=7/13/15 case 精度几十% | ReplicateRows gap 垃圾值 或 CopyInX stride 单位错 | [陷阱 8](#陷阱-8--replicaterows-gap-未零填充--精度部分错) 或 [陷阱 7](#陷阱-7--datacopypad-stride-单位误解local-tensor-为-32b) |

---

## 三、调试通用心法

1. **怀疑标杆时先独立校验**：用 fp64 numpy 手写公式（round-to-nearest-even / clip / mask）作为 ground truth，对失败 case 比对 `max_diff` 与 mask。若 `max_diff = 0.0` → golden 正确，定位转向 kernel/tiling，**避免在错误方向反复试探**。
2. **精度部分错（非全错）**：通常是 tiling 边界 / tail 处理 bug，而非算法错误，优先查陷阱 4。
3. **相邻行/块输出互换**：优先怀疑 pipe 同步缺失（陷阱 2）。
4. **小 segN + 非对齐偏移导致全错**：优先怀疑 DataCopyPad 32B granule 漂移（陷阱 3）。
5. **修复顺序**：先消 `VEC_ERROR`（陷阱 1）→ 再修同步（陷阱 2）→ 再修地址漂移（陷阱 3）→ 最后修 tail 边界（陷阱 4）。前面的硬错会掩盖后面的精度问题。

---

## 四、与其他文档的关系

- **tiling 设计阶段**：[../../patterns.md](../../patterns.md)、[mx-quant-tiling.md](mx-quant-tiling.md)、[static-quant-tiling.md](static-quant-tiling.md)。
- **kernel 实现阶段**：[mx-quant-kernel.md](mx-quant-kernel.md)、[static-quant-kernel.md](static-quant-kernel.md)。
- **本文档**：自检流程之后的**经验知识参考**，不替代自检流程，不重复设计阶段 reference 的内容。
