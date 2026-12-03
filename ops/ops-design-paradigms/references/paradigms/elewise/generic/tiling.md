# EleWise 语言中立 Tiling 算法

> 本文是多核切分与 UB 切分的语言中立算法。能力相关量以 [capability-contract.md](capability-contract.md) 谓词表达；各语言落地见对应适配层。

---

## 1 输入与符号

| 符号 | 含义 | 来源 |
|------|------|------|
| `dim0` | 元素总数量 | 所有维度相乘（展平为 dim0） |
| `elemBytes` | 输入 dtype 字节数 | dtype 决定 |
| `bufferNum` | Buffer 份数 | Buffer 规划 |
| `ubSize` | UB 可用容量（bytes） | 平台能力，谓词 `ubCapacityBytes` |
| `availableCoreNum` | 可用核数上限 | 平台能力，谓词 `maxCoreNum` |
| `K` | 升精度分支的 FP32 中间 Buffer 份数 | 语言适配层的别名约束给出，tiling 阶段作为参数代入 |

### 1.1 通用边界规则

- `dim0 < 0`、`availableCoreNum <= 0`、`elemBytes <= 0`、`bufferNum <= 0`、`minCoreSliceBytes <= 0`、`coreSliceAlignElems <= 0` 或 `ubAlignBytes <= 0` 时，输入或平台参数非法，Tiling 直接失败。
- `dim0 == 0` 时绕过普通切分公式：`coreNum / blockFormer / blockNum / usedCoreNum / ubFormer` 以及所有 UB 循环与尾长字段均置 0。Host 仍按 **1 核**发起，Kernel 入口直接返回；`usedCoreNum = 0` 只表示没有有效工作核，不作为 Host 发起核数。

以下非空公式均以通过上述校验为前提。

---

## 2 多核切分（blockFormer / blockNum）

核心思想：确保每个核处理的数据量 >= 最小阈值（谓词 `minCoreSliceBytes`），并按多核切片对齐粒度（谓词 `coreSliceAlignElems`）对齐。

| 参数 | 含义 | 计算公式 |
|------|------|---------|
| `coreNum` | 规划核数，仅用于计算 `blockFormer`，不作为实际发起核数 | `min(计算核数, 最大核数)` |
| `blockFormer` | 每个 block 的基础元素数（对齐到切片对齐粒度） | `ceil(ceil(dim0 / coreNum) / coreSliceAlignElems) * coreSliceAlignElems` |
| `blockNum` | block 数量；非空输入下同时作为实际发起核数 | `(dim0 + blockFormer - 1) / blockFormer` |

计算步骤（以非空输入且 `availableCoreNum > 0` 为前提）：

```
// Step 1: 计算规划核数（目标为每个核至少处理 minCoreSliceBytes 数据）
coreNum = ceil(dim0 * elemBytes / minCoreSliceBytes);
coreNum = min(coreNum, availableCoreNum);

// Step 2: 每个 block 的基础元素数，对齐到 coreSliceAlignElems
blockFormer = ceil(ceil(dim0 / coreNum) / coreSliceAlignElems) * coreSliceAlignElems;

// Step 3: 计算 block 数量并确定实际发起核数
blockNum = ceil(dim0 / blockFormer);
usedCoreNum = blockNum;
```

非空输入下，`blockFormer >= ceil(dim0 / coreNum)`，因此 `blockNum <= coreNum`。Host 必须按 `usedCoreNum = blockNum` 发起，使每个启动核对应一个有效 block；不得再按规划核数 `coreNum` 发起。

跨核数据偏移（元素）：当前核 GM 元素偏移 = `blockFormer * blockIdx`。

---

## 3 UB 切分（ubFormer / ubLoop / tail）

核心思想：确保 UB 处理量是 `ubAlignBytes` 的整数倍（向量指令最优）。

| 参数 | 含义 | 计算公式 |
|------|------|---------|
| `ubFormer` | 每个 UB 块的基础大小（对齐到 `ubAlignBytes`） | 见计算步骤 |
| `ubLoopOfFormerBlock` | 首块的 UB 循环次数 | `(blockFormer + ubFormer - 1) / ubFormer` |
| `ubTailOfFormerBlock` | 首块的尾部大小 | `blockFormer - (ubLoopOfFormerBlock - 1) * ubFormer` |
| `ubLoopOfTailBlock` | 尾块的 UB 循环次数 | `(blockTail + ubFormer - 1) / ubFormer` |
| `ubTailOfTailBlock` | 尾块的尾部大小 | `blockTail - (ubLoopOfTailBlock - 1) * ubFormer` |

计算步骤：

```
// Step 1: 计算 UB 能容纳的最大元素数
// 同 dtype 简写：bufferNum * elemBytes；升精度分支见 §5，混合 dtype 见下方说明
bufferBytesPerElement = bufferNum * elemBytes;
if bufferBytesPerElement <= 0:
    return failure

// Step 2: 按 ubAlignBytes 对齐
// 同 dtype 简写：ubAlignBytes / elemBytes；混合 dtype 见下方说明
alignFactor = ubAlignBytes / elemBytes;
if alignFactor <= 0:
    return failure
maxElemNum = ubSize / bufferBytesPerElement;
ubFormer = floor(maxElemNum / alignFactor) * alignFactor;
if ubFormer <= 0:
    return failure  // UB 连一个对齐块都放不下

// Step 3: 计算循环次数
ubLoopOfFormerBlock = ceil(blockFormer / ubFormer);
ubTailOfFormerBlock = blockFormer - (ubLoopOfFormerBlock - 1) * ubFormer;
```

其中 `return failure` 表示 Tiling 直接失败；上述零值守卫同时适用于直算与 §5 的升精度分支，不得通过向上钳制 `ubFormer` 造成 UB 超分配。

> **混合 dtype**：`bufferNum * elemBytes` 和 `ubAlignBytes / elemBytes` 仅适用于所有原始 Buffer 同 dtype 的场景。混合 dtype 时按实际存活 Buffer 分别计算：
>
> - `bufferBytesPerElement = Σ_i (bufferNum_i * sizeof(dtype_i)) + K * sizeof(float)`，其中 `Σ_i bufferNum_i = bufferNum`；
> - `alignFactor` 取能同时满足所有 tensor `ubAlignBytes` 对齐的最小元素数；支持的 1/2/4/8B dtype 下，等于各 `ubAlignBytes / sizeof(dtype_i)` 的最大值。
>
> 各 tensor 的对齐与地址字节换算按自身 dtype 处理，禁止把逐元素总字节数直接当作 `elemBytes` 计算 `alignFactor`。

其中 `blockTail = dim0 - (blockNum - 1) * blockFormer`。

---

## 4 切片消费模型（首/尾 block）

核心逻辑：区分首 block 和尾 block，因为它们的 UB 循环次数可能不同。

```
// 0. 空输入短路
if blockNum == 0:
    return

// 1. 判断当前处理的是否是最后一个 block
isLastBlock = (blockIdx == blockNum - 1);

// 2. 获取当前 block 的循环次数和尾部大小（首 block 和尾 block 可能不同）
loopNum = isLastBlock ? ubLoopOfTailBlock : ubLoopOfFormerBlock;
tailNum = isLastBlock ? ubTailOfTailBlock : ubTailOfFormerBlock;

// 3. 初始化本核起始元素偏移
offset = blockFormer * blockIdx;

// 4. 主循环（处理完整的 UB 块）
for i in [0, loopNum - 1):
    ProcessTile(offset, ubFormer);
    offset += ubFormer;

// 5. 尾部处理（处理最后一个不完整的 UB 块）
ProcessTile(offset, tailNum);
```

为什么要区分首/尾 block：

- `blockFormer` 按切片对齐粒度对齐，可能略大于平均分配
- 最后一个 block 分配的原始数据量 `blockTail` 可能小于 `blockFormer`
- 导致 `ubLoopOfFormerBlock` ≠ `ubLoopOfTailBlock`、`ubTailOfFormerBlock` ≠ `ubTailOfTailBlock`

---

## 5 升精度分支（FP16/BF16 Add/Sub）的 UB 预算

**何时启用**：[scene.md](scene.md) Step 2 判定命中升精度分支时使用。

### 5.1 Buffer 规划差异

升精度分支在原 dtype Buffer 之外，额外引入 **K 份 `ubFormer * sizeof(float)` 的 FP32 中间 Buffer**。K 由适配层的别名约束决定，tiling 阶段只需将其作为参数代入 UB 预算。

| 项 | 原 dtype 直算 | 升精度分支 |
|---|--------------|-----------|
| 输入/输出 Buffer dtype | 原 dtype | 原 dtype（不变） |
| FP32 中间 Buffer 份数 | — | **K**（由适配层别名约束给出） |
| 单份 FP32 中间大小 | — | `ubFormer * sizeof(float)` |
| 总 UB 占用 | `bufferNum * ubFormer * elemBytes` | `bufferNum * ubFormer * elemBytes + K * ubFormer * sizeof(float)` |

### 5.2 ubFormer 计算调整

升精度分支下 `bufferBytesPerElement` 需同时包含半精度 Buffer 和 FP32 中间 Buffer 两部分：

```
// 同 dtype 直算分支
bufferBytesPerElement = bufferNum * elemBytes;

// 同 dtype 升精度分支：bufferNum 份半精度 + K 份 FP32
bufferBytesPerElement = bufferNum * elemBytes + K * sizeof(float);

maxElemNum = ubSize / bufferBytesPerElement;
alignFactor = ubAlignBytes / elemBytes;   // 同 dtype：对齐按输入 dtype
ubFormer = floor(maxElemNum / alignFactor) * alignFactor;
```

混合 dtype 时，将上式第一项替换为 §3 的逐 tensor Buffer 求和，并按混合 dtype 规则单独计算 `alignFactor`；不得复用单一 `elemBytes`。

K 的取值取决于 Compute 阶段选用 API 是否支持 dst/src 别名，该参数由适配层实现细节给出后回填。

> 升精度分支不新增切分字段。Kernel 的输入输出元素类型由适配层的编译期类型配置确定；直算/升精度路径按 [scene.md](scene.md) 的条件在编译期确定，不作为运行时分支参数。
