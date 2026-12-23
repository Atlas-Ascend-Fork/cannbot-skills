# kernel 侧 yshape 写出与计数实现（AscendC）

> 契约依据：协议与单写者原则见 [../../generic/outshape-contract.md](../../generic/outshape-contract.md) 的 yshape 节；计数骨架算法见 [../../generic/counting-skeletons.md](../../generic/counting-skeletons.md)。本文只写 AscendC 落地形态、写法分歧证据与 ACLNN 变体。范式入口见 [../../patterns.md](../../patterns.md)。

---

## 1 隐藏形参与列表访问

图模式 op_def 路径中，声明了 `OutputShapeDependOnCompute` 的输出，框架在 kernel 参数表**自动附加** outshape 指针（位置：紧跟最后一个输出之后、workspace 之前）。ACLNN host 侧改用 `OP_OUTSHAPE` 显式挂接，但 AICore kernel 仍保留同一 `shape_out` 形参，见 §4：

```cpp
// dynamic_partition_apt.cpp —— op_def 只有 x/partitions/y 三个 tensor 参数
void dynamic_partition(GM_ADDR x, GM_ADDR partitions, GM_ADDR y, GM_ADDR yshape,
                       GM_ADDR workspace, GM_ADDR tiling)
// masked_select_v3_apt.cpp 同构
void masked_select_v3(GM_ADDR x, GM_ADDR mask, GM_ADDR y, GM_ADDR shapeout,
                      GM_ADDR workspace, GM_ADDR tiling)
```

`ParamType(DYNAMIC)` 输出在 kernel 侧的表现是"一张指针表"（`asc/include/.../kernel_operator_list_tensor_intf.h`）：

```cpp
ListTensorDesc outGMList_(reinterpret_cast<__gm__ void*>(y));   // y = 列表输出形参
auto outK = outGMList_.GetDataPtr<T>(partID);                   // 第 k 个输出的 GM 基址
```

- 输出个数 K 来自 attr/tiling data，kernel 按 k 遍历。
- 单输出算子不需要 ListTensorDesc，直接 GlobalBuffer 即可。

## 2 编码写法与存量分歧

内存编码：`word[0] = dimNum [| B64_FLAG]`；B64_FLAG = 1UL << 31（0x8000'0000），标记该槽 rank 字段按 uint64 写入。宿主按 int64 解析，读 dimNum 前清 bit31；float/int32 shape buffer 不应设置该标志。`word[1..dimNum]` 按输出语义依次写真实 `dim0 … dim(dimNum-1)`，运行期计算的维可位于任意位置，其余维写真实静态值。协议语义、三要素分层与槽位布局以 [../../generic/outshape-contract.md](../../generic/outshape-contract.md#yshape) 为准，本文记录存量写法分歧证据：

| 算子 | B64 标记（uint64） | word 布局 | 填充值 |
|------|---------|-----------|--------|
| DynamicPartition | 仅首个输出槽置位，写完恢复裸 dimNum | SHAPE_GAP=9 整块，按批 DMA | 不足位补 1 |
| UniqueDim | y 槽置位 `0x80000000` 并与实际 rank 按位或；idx/count 槽 `0x80000001` | — | — |
| UniqueConsecutive | y 槽置位（`0x80000001`）；idx/count 槽裸 `dimNum` | — | — |
| SortedNMS | 置位 | 9-word 整块 | 补 0（与 DynamicPartition 的补 1 并存且均正常工作） |
| masked_select_v3 | 置位 `0x80000001`（arch35） | 单维输出只写 2 个 word（精确布局） | — |

**上述写法只按输出槽作为存量证据，不构成任意互换的许可**。复用时必须同时匹配 dtype、输出语义、槽位和分支；同一输出槽跨分支保持一致。其他输出形态的 B64 用法仍需核实。唯一写者（惯例末核，或指定核如 0 号核）与"未声明输出也占槽逐槽写出"的实证见契约节。

## 3 计数骨架的 AscendC 实现要点

两遍法各 Step 的 AscendC 机制（算法步骤见 [../../generic/counting-skeletons.md](../../generic/counting-skeletons.md#1-两遍法多核写同一输出的标准解法)）：

```
Step 1 本地计数:  每核扫自己行段的标签（分批进 UB），向量计数:
                  CompareScalar(mask, parts, k) → ReduceSum → 每分区计数
                  写 user workspace 本核区段 ws_[blockIdx * coreWS]
Step 2 SyncAll + 排他前缀和: 每核把 ws_[0..blockIdx) 的计数累加 → ubPartBase[k]
                  = 本核在分区 k 的起始行号（无需归约核，核数少开销可控）
Step 3 搬运:      GatherMask 把命中行压实成行号表（AR 寄存器免费给出命中数），
                  整行块拷到 y[k] 的 baseOffset 处；ubPartBase[k] 边搬边涨
Step 4 末核写 shape: 末核 base 终值 = 前面所有核 + 自己 = 全局总数 m_k → 写 yshape
```

- 末核写者写法（DynamicPartition）：`if (blockIdx_ != usedCoreCnt - 1) return;`——末核前缀和终值恰为全局总数。
- UB 规划同时满足主范式数据流与计数链路：DynamicPartition 用 TBufPool 三池分时复用（process/after/sync）。
- 计数缓冲基址从 `GetUserWorkspace(workspace)` 起用（见 [workspace-layouts.md](workspace-layouts.md)）。

## 4 ACLNN OP_OUTSHAPE 变体

ACLNN host 侧不使用图模式的自动 outshape 挂接，而由 executor 显式分配并挂接 shape 缓冲；**AICore kernel 仍通过位于最后一个输出之后、workspace 之前的 `shape_out` 隐藏形参接收该缓冲并写出**：

```cpp
// AICORE 路径：AllocTensor 出 shape 缓冲，随 kernel 下发，执行后框架刷新 out
Shape outShapeShape{8 + 1}; // 9 × int64（= dimNum+8 维上界）
auto outShapeTensor = executor->AllocTensor(outShapeShape, DataType::DT_INT64, ...);
ADD_TO_LAUNCHER_LIST_AICORE(NonZero, OP_INPUT(self), OP_OUTPUT(out),
                            OP_ATTR(...), OP_OUTSHAPE({outShapeTensor, 0}));  // 0 = 输出序号
```

- **多输出形态**：每个输出各挂一条 `OP_OUTSHAPE`，如 UniqueConsecutive ACLNN 路径用共享的 27×int64 tensor + 三条 `OP_OUTSHAPE({outShapeTensor, 0/1/2})`（27 = 3 输出 × 9 word）；BroadcastGradientArgs ACLNN 路径用共享 18×int64，槽位 0/9。
- ACLNN 路径的 out 由调用方按上界传入（PyTorch 风格），执行后由框架按 outshape 刷新真实 shape。
- ACLNN `GetWorkspaceSize` 阶段**不得**同步等待数据来"提前知道 shape"——AICore 主线路径 shape 一律执行后回传（generic 契约）。

## 5 案例溯源

各机制的算子级证据（DynamicPartition 四阶段全链、masked_select_v3 两 word 布局、UniqueDim IMPL 侧声明等）见 [cases.md](cases.md)；案例仅作形态举证，不作设计依据。
