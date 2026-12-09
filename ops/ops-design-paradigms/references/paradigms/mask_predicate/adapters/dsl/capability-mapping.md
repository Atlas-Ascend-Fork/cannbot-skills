# MaskPredicate 范式 CANNBotDSL 能力映射

> **层级**：CANNBotDSL（下文简称 DSL）语言适配层。语言中立的极性与逐元素对应契约见 [../../generic/mask-polarity-contract.md](../../generic/mask-polarity-contract.md)；范式入口（门禁校验 / 基础范式路由）见 [../../patterns.md](../../patterns.md)。
>
> **版本锚**：CANNBotDSL **0.8 系列**（本适配层核对 0.8.4；Ascend 950PR/950DT，arch35）。API 实体以目标版本的 `cannbotdsl.ops.reg` 文档与同版本编程指南为准；0.7.x、其他 SoC 或其他 DSL 版本须重新核实，禁止外推。
>
> **真值状态**：
> - **文档已说明**：官方 0.8 API 文档或编程指南明确给出语义/约束。
> - **组合待验证**：由文档化 API 组合而成，尚无同场景端到端示例或实测。
> - **待验证**：无文档承诺，只能作为设计假设输出，并附验证义务。
>
> 本范式通用层未单列 `capability-contract.md`；下表把 [../../generic/mask-polarity-contract.md](../../generic/mask-polarity-contract.md) 的契约要素逐项映射到 DSL 真值与 API 实体。

## 1 契约要素 → DSL 真值

| 契约要素 | DSL 真值 | 状态 / 依据 |
|------|------|------|
| `ELEMENT_LEVEL_MASK`（元素级 mask 输入） | 输入 mask 按**元素级数据张量**处理：bool / uint8 / int32 等，一个元素对应一个谓词。bool 不在 `vload` 的 dtype 清单内，Host 侧以零拷贝视图转 uint8 后进入 kernel；uint8 / int32 可直接载入。 | 文档已说明（`vload` dtype 清单）；bool→uint8 别名沿用 DSL 受限 dtype 的既有做法 |
| `MASK_TO_PREDICATE`（元素级 mask → 谓词寄存器） | **主路径**：按 data 元素位宽把 mask 载入/展宽为同宽 lane，再与 0 比较生成 `Mask`。8/16/32 位 data 分别用 `vload` / `vload_unpack(b8_to_b16)` / `vload_unpack(b8_to_b32)`，见 §2。**禁止**把 bool/uint8 mask 直接交给 `vmask_load`（那是位掩码路径）。 | 组合待验证（API 各自有文档，组合路径需按目标设备做端到端验证） |
| `MASK_POLARITY`（极性） | `vselect(src_true, src_false, cond_mask=pred)`：谓词位为 1 时取 `src_true`，为 0 时取 `src_false`。`vnes(src, 0)` 在“非零为真”时返回 1；`veqs(src, 1)` 在“恰好等于 1 为真”时返回 1。极性由算子计算表达式决定，不能由 API 参数顺序反推。 | 文档已说明（`vselect` / `veq` / `vne` 文档与编程指南“比较与选择”示例） |
| `PREDICATE_ALGEBRA`（谓词组合） | `mask_and` / `mask_or` / `mask_xor` / `mask_not` 提供谓词域布尔运算；`exec_mask` 指示参与运算的位。参与同一次运算的掩码应使用一致的元素位宽。 | 文档已说明（`mask-and` / `mask-or` / `mask-xor` / `mask-not` 文档） |
| `SCALAR_FILL`（标量填充） | `vdups(value, data_dtype, mask=exec)` 生成标量广播寄存器；默认 `mode="zeroing"`，未选中 lane 置 0。 | 文档已说明（`vdups` 文档；编程指南掩码合并模式示例） |
| `FILL_DTYPE`（填充值 dtype） | 标量填充用 `vdups` 直接在 data dtype 上构造；张量填充先 `vcast` 到 data dtype 再参与选择。`vselect` 的两路输入必须同 dtype。转换的 rounding / saturate 必须按规格显式选择，不能依赖隐式行为。 | 文档已说明（`vcast` / `vselect` 文档） |
| `LANE_WIDTH`（lane 数） | 矢量寄存器 VL = 256B；每寄存器 lane 数：b8 = 256、b16 = 128、b32 = 64、b64 = 32。 | 文档已说明（`update_mask` 文档） |
| `TAIL_MASK`（尾块有效位） | `update_mask(remaining, elem_bits=data_bits)` 选中当前寄存器前 `remaining` 个 lane 并返回剩余计数；循环中可用 `mask_counter` 透传。尾块无效 lane 不参与计算、不写回。 | 文档已说明（`update_mask` / `mask_counter` 文档；编程指南“尾块处理”示例） |
| `STORE_EXEC_MASK`（写回掩码） | `vstore(tensor, offset, value, mask)` 的 `mask` 是**执行掩码**：位为 1 的 lane 写回，位为 0 的 lane 保持目的地址原值。语义 mask 必须先经 `vselect` 作用到数值上，不能直接作为 `vstore` 的掩码（否则 false 分支不会被写出）。 | 文档已说明（`vstore` / `vstore_mask` 文档） |
| `MASK_REGISTER_SPILL`（谓词溢出/回读） | `vmask_store` / `vmask_load` 搬运的是**掩码寄存器自身的位模式**（32B），源/目的为 32 位整数存储；用于谓词跨阶段溢出与回读，不是元素级 mask 张量的常规存取。 | 文档已说明（`vmask_load` / `vmask_store` 文档） |
| `BITPACKED_MASK`（位打包 mask） | `vmask_load` 从 32 位整数存储按 bit 读取掩码。若对元素级 bool/uint8 mask 使用该路径，会把 1 个 mask 元素展开成多个谓词位，违反 [../../patterns.md](../../patterns.md) §1.1 门禁 #1。 | 门禁不兼容；禁止作为默认路径 |
| `BROADCAST_MASK`（mask 广播） | 同形或 mask 可广播到 data shape 时，谓词按**展开后的 data lane** 一一对应；广播轴上的 predicate 寄存器评估复用，但必须证明每次复用的 mask 行与 data 行 lane 起点一致。跨步、转置或轴顺序变化不得默认复用。 | 待验证（复用方案属设计推导；基础 Broadcast 的 DSL 实现负责搬运与轴映射） |
| `CROSS_WIDTH_PREDICATE`（跨位宽谓词） | `vselect` 文档建议 `cond_mask` 与数据元素位宽一致；跨位宽使用时由调用者自行保证选中元素正确。本适配层的主路径通过 `vload_unpack` 把谓词构造到 data 位宽，避免跨位宽。 | 文档已说明（`vselect` 约束）；跨位宽不作为默认方案 |
| `B64_PATH`（64 位数据） | 8/16/32 位 data 有对应的 b8→b16/b32 展宽路径；64 位 data 需要 b64 谓词（32 lane），当前“uint8 mask → b64 谓词”的物化路径未验证。 | 待验证；使用 64 位 data 时须按 `vselect` 的 `elem_bits=64` 约定单独设计并端到端验证 |
| `HOST_DEVICE_SPLIT`（Host/Device 分工） | mask 的载入、展宽、比较、极性选择、填充值转换、尾块掩码和最终选择必须落在 DSL kernel 内。Host 仅限：读取 shape/dtype/device 元数据、输出分配、零拷贝 bool→uint8 视图、Launch。 | 文档已说明（DSL 设备计算归属约束；与 Broadcast / ArgReduce 适配层一致） |

## 2 mask 载入与谓词物化

以元素级 bool/uint8 mask 为输入、data 为 8/16/32 位为例。主路径覆盖 fp16/bf16/fp32、int8/uint8、int16/uint16、int32/uint32 等 8/16/32 位 data；bool 与 64 位 data 不在主路径（见下文要点 6 与 §1 `B64_PATH`），fp64 不在 `vselect` 的 dtype 清单内，需另行确认。

| data 位宽 | mask 载入/展宽 | 谓词构造 | 谓词粒度 | 单寄存器 lane 数 | mask 读取量 |
|------|------|------|------|------|------|
| 8 位 | `vload(mask_ub, off)` | `vnes(m, 0)` / `veqs(m, 1)` | b8 | 256 | 256B |
| 16 位 | `vload_unpack(mask_ub, off, unpack_mode="b8_to_b16")` | `vnes(m, 0)` / `veqs(m, 1)` | b16 | 128 | 128B |
| 32 位 | `vload_unpack(mask_ub, off, unpack_mode="b8_to_b32")` | `vnes(m, 0)` / `veqs(m, 1)` | b32 | 64 | 64B |

要点：

1. **展宽是 lane 级，不是 bit 级**：`vload_unpack` 在每个 mask 字节后补零，形成同宽 lane；一个 mask 字节仍只驱动一个 data lane，满足 1:1 门禁。
2. **标量类型显式化**：比较标量按展宽后的 dtype 构造（如 `dtypes.uint16(0)` / `dtypes.uint32(0)`），避免隐式类型推断。
3. **载入长度按寄存器满载**：上表的读取量是接口固定读取量；mask UB tile 必须按该长度分配/补齐，起始地址按 32B 对齐，尾块无效字节置 0，避免越界读。
4. **mask dtype 与 data 位宽不同的其他组合**：int32/int16 元素级 mask 先按无损范围转换到 data 位宽（`vcast`，显式 rounding/saturate）后比较，或按同宽路径处理；非主路径组合须在设计中声明并验证。
5. **64 位 data**：不在本表覆盖范围，见 §1 `B64_PATH`。
6. **bool 作为 data dtype**：不在本表覆盖范围；`vload` / `vstore` 的 dtype 清单不含 bool，需按基础范式的受限 dtype 方案处理。

## 3 关键语言级附加约束

1. **设备计算归属**：mask 构造、比较、选择、填充值转换、尾块处理与输出合成必须在 kernel 内完成；禁止在公开入口或 Host launcher 用 `torch` / `torch.nn.functional` 小算子补全。
2. **bool mask 只做存储别名**：Host 侧把 bool 零拷贝视图为 uint8，不改变元素数量和顺序；不在 Host 做值转换。
3. **语义 mask ≠ 执行掩码**：`vstore` 的 `mask` 是执行掩码；语义 mask 只用于 `vselect` 的 `cond_mask` 或谓词布尔运算。
4. **禁止位级展开**：`vmask_load` 只用于谓词溢出/回读或真正的位掩码输入；元素级 mask 走数据载入 + 比较路径。
5. **极性锁定**：`vselect` 的第一个参数是“谓词为 1 时的值”。极性必须由计算表达式推导，并显式回答三问；禁止先按习惯写参数再反推极性。
6. **同 dtype 选择**：`vselect` 两路输入 dtype 必须一致；填充值/张量填充在进入选择前完成转换。
7. **VF 作用域 + 尾块满载读取**：上述 `ops.reg` 接口需在 `vf(mode="simd")` 作用域内调用；`vload` / `vload_unpack` 按固定长度读取，尾块用 `update_mask` 排除无效 lane，但读取范围必须合法。
8. **广播复用要有证据**：广播 mask 复用同一 predicate 时，设计中必须写清复用轴、复用次数和 lane 起点核对结果。
9. **64 位路径不默认**：b64 数据使用 b64 谓词；未验证的跨位宽方案不得写入结论。
10. **Host 参数运行时获取**：核数、UB 容量等按基础范式 DSL 适配层或平台接口获取，禁止写死。

## 4 验证义务

引用本表结论时，至少完成以下验证并在设计中记录证据：

1. **极性双分支**：mask 为 1 / 0 两个分支各覆盖用例，确认输出未整体取反。
2. **尾块**：数据长度非 lane 整数倍，覆盖 1 个 lane、`VL_T - 1`、`VL_T + 1` 等边界；确认 mask 缓冲补齐未越界、无效 lane 未写回。
3. **mask 载入路径**：bool→uint8 别名后元素顺序/数量不变；`vload_unpack` 展宽后 lane 对齐。
4. **广播 mask**：广播轴复用 predicate 的用例与同形用例结果一致；跨步/转置场景单独验证或明确不支持。
5. **dtype 覆盖**：填充值转换的边界（最小/最大、整数/浮点、可能饱和或舍入的取值）按规格验证。
6. **写回覆盖**：false 分支的值确实写入输出；不能只验证 true 分支。
7. **空输入**：0 元素时按基础范式的空输入约定处理，不启动无效 kernel。
8. **禁止 Host 补算**：检查公开入口与 Host launcher 未调用 torch 设备小算子完成 mask 选择或类型转换。

最小用例建议：mask 交替 0/1、数据长度 `2 * VL_T + 3`（覆盖满载与尾块）、mask `[1, N] → [M, N]` 广播、填充值 dtype 边界各一组。
