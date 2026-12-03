# EleWise CANNBotDSL 能力映射

> **层级**：CANNBotDSL（下文简称 DSL）语言适配层。对 [../../generic/capability-contract.md](../../generic/capability-contract.md) 的谓词给出 DSL 真值或待验证状态。
>
> **适用范围**：CANNBotDSL **0.8.0 及以后版本**（Ascend 950PR/950DT，arch35）。本文资料已在 0.8.0 核对；后续版本与平台须复核 API 兼容性。

## 1 generic 谓词真值表

| 谓词 | DSL 真值 / 处理方式 | 依据与边界 |
|------|--------------------|-----------|
| `minCoreSliceBytes` | **待验证的开核策略参数** | 通用切分要求该值为正。设计输入未提供证据时，可参数化推演，但不得声称开核阈值已完成性能定稿；须用目标算子实测收敛 |
| `coreSliceAlignElems` | 默认按 `ubAlignBytes / elemBytes` 设置最小多核切片元素对齐；更粗粒度属于性能策略 | 这是本适配层的切分策略，不是硬件固定值。调整时必须保持 `blockFormer`、尾 block 和元素偏移公式一致 |
| `ubAlignBytes` | **256B 向量满宽对齐策略**；最低搬运/存储对齐为 32B，二者不得混为一谈 | 0.8 既有 DSL 资料给出向量满宽 256B 和 32B 数据对齐。256B 不是 Buffer 构造的普遍硬约束，降低对齐只作为经评估的性能选择 |
| `ubCapacityBytes` | `get_mem_size("ub")` 查询；具体容量以目标设备返回为准 | Ascend 950PR 的既有 DSL 资料记录过 253952B，但该数值不得写死或外推；SIMD 主路径不额外扣 SIMT DCache |
| `maxCoreNum` | Host 侧通过 0.8 平台信息接口获取可用 Vector 核数，既有口径为 `get_platform_info().vector_core_num` | `get_block_num()` 表示已启动 block 数，不能替代物理可用核数上限；目标工程接口不同须按公开资料调整，禁止写死 |

## 2 EleWise 术语 → DSL 实体

下表补充 DSL 落地实体，不新增 generic 谓词。

| 通用概念 | DSL 实体 / 约束 |
|------|-----------------|
| GM → 片上、片上 → GM | 0.8 `mem_copy`；每段按当前有效元素数搬运，尾块不得按完整 `ubFormer` 越界写回 |
| 逐元素算术 | `vf(mode="simd")` 中的 `ops.reg` 算术；具体 Add/Sub/Mul/Sin/Cos/Abs 等接口和 dtype 支持按 0.8 资料逐项核对 |
| FP16/BF16 升精度 | `vload_unpack(B16_TO_B32)` → 寄存器 `vcast` 到 FP32 → 计算 → `vcast` 回原 dtype → `vstore_pack(B32_TO_B16)`；Unpack/Pack 调整槽位，Cast 处理数值，B32_TO_B16 使用 32 位槽对应的 Mask，尾部遵守对应 Cast 的掩码约束 |
| 片上临时量 | `Buffer`，0.8 要求静态 shape；容量按实际存活份数（`bufferNum` / K）计算，不具有 `depth` 属性 |
| 异步生产/消费交接 | `RingBuffer`，仅在真实交接需要时使用；`next_write()` / `next_read()` 推进读写游标，`depth` 计入容量，不为普通临时量硬建 RingBuffer |
| 当前核索引 | `get_block_idx()`；跨核地址统一为元素偏移 `blockFormer * get_block_idx()` |
| 编译与 Launch | 0.8 `compile` / Host Launch 形态；直算/升精度由编译期配置确定，运行参数由 Host 传递 |
| 跨核同步 | EleWise 各核数据独立，不使用跨核同步；不得引入 `global_sync_all` |

## 3 真值使用规则

1. **类目存在不等于能力已验证**：具体算子 API、dtype 组合和设备行为必须查 0.8 公开资料或实测。
2. **待验证项不得隐藏**：引用 `minCoreSliceBytes` 或未核实 API 的设计，必须列出假设、受影响结论和验证方式。
3. **平台参数查询**：UB 容量和可用核数从接口获取；文档中的既有实测值只能作为证据示例，不能替代运行时查询。
4. **K 的定义**：DSL 的 K 仅表示实际 FP32 UB Buffer 份数，ComputePath 独立判定，见 [implementation-guide.md](implementation-guide.md) §3。
5. **版本维护**：本适配层面向 CANNBotDSL 0.8.0 及以后版本；0.8.0 资料已核对，后续版本或平台变化时须复核本表。
