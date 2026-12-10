# 计数 workspace 布局（AscendC tiling）

> 契约依据：[../../generic/outshape-contract.md](../../generic/outshape-contract.md) 的 workspace 节（多核必规划协调缓冲、用户 workspace 起用、outshape 占槽、按核数条件化）；本文只写各算子具体布局与槽位处理。范式入口见 [../../patterns.md](../../patterns.md)。

---

## 1 各算子计数缓冲布局

| 算子 | 计数相关区段 | 说明 |
|------|--------------------|------|
| DynamicPartition | `usedCoreCnt × coreWS` 字节，`coreWS = min(K, 4096) × 8` | 每分区一个 uint64 计数；单核缓冲上限 4096 分区，超出走分批循环（K > 4096 分支，见 [../../generic/counting-skeletons.md](../../generic/counting-skeletons.md) 退化与兜底分支） |
| masked_select_v3 | `numBlocks × 64B` 偏移表 + 各核暂存区 | 偏移表 + 暂存两级 |
| UniqueDim | 每核 128B 计数页 + 全局前缀区 | 排序去重 + 末核全局前缀和终值写 shapeout |

布局公式按算子设计取，共性规则（多核必规划、单核不留死预留、用户 workspace 起用）以契约节为准。

> 本表只列计数链路相关区段，不替代完整 workspace 预算；UniqueDim 的完整 workspace 还包含 indices/sortBuf/flags，positions 仅在 returnCounts 时独立分配，`dim != 0` 时另有转置缓冲。shapeOut 是 kernel 隐藏形参（图模式由 op_def 声明驱动框架注入，ACLNN 路径由 `OP_OUTSHAPE` 挂接），不由 tiling 传入；tiling 仅预留 shapeOutOffset，kernel 未消费该 workspace 区段；完整大小以 tiling 为准。

## 2 outshape 槽位对齐

outshape 场景需要保证 kernel 参数表中的 workspace 槽位与 ABI 对齐，但这不表示 outshape 必须与用户 workspace 分成两个槽：

- 无其他 workspace 需求时，取 `GetWorkspaceSizes(1)`，并将该槽大小设为 0（BroadcastGradientArgs 单核速决即此场景）。
- 有用户/系统 workspace 需求时，按实际槽数对齐，并在对应槽写入实际所需总字节数。DynamicPartition 在存在 outshape 的同时仍只调用 `GetWorkspaceSizes(1)`，该槽申报 `ptrWS[0] = usrWorkspaceSize + SYS_WORKSPACE_SIZE`；H 切分等需要跨核计数缓冲的分支中，`usrWorkspaceSize = usedCoreCnt × coreWS`，不能置 0，也不能额外虚增一个 outshape 槽。

## 3 用户 workspace 起用

- kernel 侧计数缓冲一律从 `GetUserWorkspace(workspace)` 起用——裸 workspace 基址前是系统保留区（RESERVED_WORKSPACE，大小按目标 CANN/核架构核对），直接绑定会踩系统 workspace。
- 存量反例：unique_consecutive 的多核 kernel 把计数区绑到裸基址（疑似缺陷，勿效仿，见 [cases.md](cases.md)）。
- 单核速决（BlockDim=1）时不预留计数缓冲——声明了 kernel 不消费的区段即死预留。
