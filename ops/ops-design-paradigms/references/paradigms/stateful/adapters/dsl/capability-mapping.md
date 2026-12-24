# Stateful 范式 CANNBotDSL 能力映射

> **层级**：CANNBotDSL 语言适配层。对 [../../generic/inplace-constraints.md](../../generic/inplace-constraints.md) 中的语言中立约束逐项给出 DSL 真值与实体；场景判定仍以 [../../patterns.md](../../patterns.md) 为准。
>
> **版本锚**：CANNBotDSL **0.8.0**（Ascend 950PR/950DT，arch35）。本表按 0.8 公开口径与仓内 arch35 DSL 实践资料填写；0.7.x、其他 SoC 或其他版本不得直接套用。
>
> **真值状态声明**：能由已有 DSL 实现形态或公开编程模型证实的项填事实并标注依据；无法证实的项标**待验证**。待验证项的影响与收敛规则见 §4。
>
> 首列为适配层为检索方便使用的映射标签，不是新增的 generic 能力契约；约束正文仍以 [../../generic/inplace-constraints.md](../../generic/inplace-constraints.md) 为准。

## 1 约束真值表

| 通用层约束（映射标签） | DSL 真值 | DSL 实体 / 依据 |
|------|------|------|
| `GM_ALIAS_BINDABLE`：输入与输出共享 GM 地址 | **true** | Host wrapper 将同一 torch 张量（或同 storage 的零拷贝视图）同时作为逻辑输入/输出；kernel 可将该 Tensor 只作为一个形参接收并原址写回。依据：ScatterUpdate DSL wrapper 的 inplace `var` 形态（`return var`、无输出分配、kernel 写同一 `gm_var`） |
| `HOST_ZERO_COPY_ALIAS`：Host 侧别名不引入复制 | **true（仅元数据/零拷贝视图）** | Host 用 `view`、`permute` 等共享存储的视图。`reshape` 须验证未发生复制。禁止 `.contiguous()`、`.copy_()`、`.to()` 等会触发复制或设备计算的调用 |
| `ALIAS_VISIBLE_TO_DEP_ANALYSIS`：跨 kernel 形参的 GM 别名 | **false（默认不可见）** | DSL 编译器按 Tensor 访问推导同步；不同形参共享同一 GM 存储时，别名不进入可见依赖。依据：Contraction DSL 的别名分析纪律——"看不到的别名必须补足"；ScatterUpdate DSL 采用单参数 inplace 形态 |
| `COPYOUT_AFTER_COPYIN`：同一区域先读后写 | **语义要求；由结构保证** | 单参数：读/写同一 Tensor，编译期可见 RAW/WAR；双参数：按区域执行"全部 CopyIn → Compute → CopyOut"，区域间不重叠。无数据依赖的纯搬运路径需额外结构或显式同步，不得依赖编译器猜测别名 |
| `ONCHIP_INPLACE_RMW`：片上存储原位读改写 | **支持（寄存器/累加器域）；非任意 Buffer/`mem_copy` 重叠** | arch35 FA 实践使用"O 原地 vmadd"（UB 驻留累加器、寄存器读写回同一地址）；`mem_copy` 的 src/dst 重叠未文档化，禁止依赖。通用层"AscendC 单次二元操作需 3 块独立 buffer"不是 DSL 事实，DSL 按主范式 Buffer 规划执行 |
| `COPY_IO_BUFFER_INDEPENDENCE`：CopyIn/CopyOut buffer 独立 | **非硬件强制；按依赖可见性** | 阶段内用 `Buffer`，跨阶段交接用 `RingBuffer`；同一 Buffer 可在消费者完成后复用。`mem_copy` 单次调用的 src/dst 必须非重叠；不得用 `from_tensor` 或手工视图构造重叠 Buffer（UB 别名待验证） |
| `MULTICORE_WRITE_OWNERSHIP`：多核写回归属 | **设计责任，无自动别名排序** | `get_block_num()` / `get_block_idx()` 获取核数/核索引；同一 in-place 区域的读与写必须由同一核完成；归属不一致时用 `global_sync_all(flag_ids=...)` 或重映射。跨核 GM 别名不在编译器依赖分析内 |
| `BUFFER_BUDGET_UNCHANGED`：不改变主范式 buffer 预算 | **true** | in-place 是 GM 层关系；Buffer/RingBuffer 数量与容量按主范式计划，寄存器域原位更新不新增 buffer。为满足先读后写而调整流水深度属于主范式的深度选择，不写成 Stateful 字段 |
| `TILING_NO_STATEFUL_FIELDS`：Tiling 不新增字段 | **true** | Host 复用主范式的切分参数；不新增 Stateful 结构键、TilingData/TilingKey 或 kernel 特化维度。读写区域归属是 Host/kernel 的绑定不变量，不是新 tiling 字段 |
| `WORKSPACE_NO_PERSISTENT_STATE`：场景 A 不消费持久状态 | **true（场景 A）；场景 B 缺口** | 主范式若需 workspace，使用普通 GM `Tensor`，且与 in-place 操作数不重叠；in-place 不作为跨 launch 状态载体。场景 B 仍按 [../../patterns.md](../../patterns.md) 的缺口声明上报 |
| `PACK_ZERO_COPY_ONLY`：in-place 视图 pack | **条件 true** | 仅当 pack 所需 reshape/view 为零拷贝且首地址对齐满足时才启用；in-place 张量不能为对齐做拷贝，不满足时降档至 W=1（W 为字节打包倍数）或关闭 pack（依据 ScatterUpdate DSL wrapper 的 pack 规则） |
| `EMPTY_TENSOR_EARLY`：空输入 | **true** | 空输入在 Host 早退并原样返回 in-place 张量，不分配、不 launch；不在 kernel 内构造 0 长维访问 |

## 2 通用术语 → DSL 实体对照

| 通用层术语 | DSL 实体 |
|------|------|
| in-place 输入/输出同址 | 同一 torch 张量 / 同一 kernel `Tensor` 形参；Host 返回该张量本身 |
| Host 侧调度 | 公开入口 + `@host` launcher；`cannbotdsl.compile(kernel, *TensorSpec)` 产物或等价 compiled-program 派发 |
| 搬入 / 搬出 | `mem_copy(dst, src, ...)`；GM↔UB、L1/L0 等按主范式 |
| 片上阶段临时量 | `Buffer(MemLoc.UB, dtype, make_layout(shape))`（0.8 仅静态 shape） |
| 生产/消费交接 | `RingBuffer`（`next_write()` / `next_read()` 独立推进读写游标） |
| 设备计算 | `@kernel` / `@jit`；`vf(mode="simd"/"simt")`、`ops.reg` 按主范式 |
| tile / 区域 | `tile_slice` / `make_tiler` 或显式下标算术；区域划分跟主范式 |
| 多核/架构参数 | `get_block_num()` / `get_block_idx()` / `get_mem_size("ub")` |
| 跨核同步 | 已有示例在 VF 外调用 `cb.global_sync_all(flag_ids=...)`，所有核须按相同顺序到达。此接口已弃用，新实现按同步域选择 `cb.BlockSync` |
| workspace | Host 分配的普通 GM `Tensor`；不是 Buffer/RingBuffer 的片上位置 |
| 设备侧零拷贝视图 | `Tensor.view` / `reshape` / `permute` 或 `cb.from_tensor(t, layout=...)`，保留实际跨度和地址范围 |

## 3 别名可见性与顺序规则

1. **in-place 是 Host 绑定决策**：在公开入口/wrapper 判定输入与输出是否共享存储，并完成绑定；kernel 不通过比较 GM 地址判断 in-place，也不承担"发现别名"的职责
2. **单参数优先**：同一 in-place 操作数只作为一个 kernel `Tensor` 形参传入，读与写都落到该形参；编译器可依据同一 Tensor 的访问建立 RAW/WAR 依赖
3. **双参数保底**：外部 ABI 固定为独立输入/输出形参时，按区域执行"该区域全部输入 CopyIn → Compute → CopyOut"；区域之间不得重叠，且不得在写后通过另一形参回读旧值
4. **后置再读**：若算法需要在写回后再次读取原值，必须在写前保留片上副本，或把两次访问收敛到同一形参并显式排序；无法满足时报告输入缺口
5. **多核**：同一区域的读与写必须同核完成；跨核归属不一致时使用 `global_sync_all(flag_ids=...)` 建立全核顺序，或重映射切分。不得假设编译器会跨核推导 GM 别名
6. **纯搬运/无计算依赖**：in-place 的 assign 更新若无实际计算（纯写同值），应在 Host 早退；其他纯搬运用例必须用区域化结构或显式同步保证顺序，不得依赖编译器从无依赖路径中推断顺序
7. **待验证边界**：`mem_copy` 的 src/dst 重叠、UB Buffer 别名、GM 别名显式屏障均未在本版本证实；设计不得依赖这些形态，遇到时必须给出验证义务或替代方案

## 4 真值收敛规则

1. **来源标注**：设计引用任一真值时标注来源（公开文档 / 已有实现 / 推导 / 待验证）
2. **禁止虚假确定**：不得把"API 类目存在"写成"能力已验证"；不得编造 DSL API 签名、参数或运行时行为
3. **版本重核**：新平台或新版本 cannbot-dsl 发布后，重新核对全部真值并更新来源
4. **缺口处理**：某约束长期填不出真值时，按 [../../generic/inplace-constraints.md](../../generic/inplace-constraints.md) 的能力谓词边界报告缺口，不以其他语言的实现反推 DSL 行为

## 5 关键语言级附加约束

1. **设备计算归属**：计算、尾块处理、输出合成必须落在 DSL kernel 内；Host 仅限 shape/dtype 元数据读取、输出/workspace 分配、零拷贝视图建立、切分参数计算与 launch
2. **in-place 输出不分配、不复制**：输出必须是输入张量本身或同 storage 的零拷贝视图；返回对象、`data_ptr()` 与 storage offset 必须能证明同一性
3. **pack/视图纪律**：in-place 张量不得为 pack 对齐执行拷贝；不满足零拷贝或对齐条件时降档至 W=1（字节打包倍数 1）或关闭 pack
4. **操作数独立性**：不同 in-place 操作数之间不得重叠；若共享同一 storage，必须是互不重叠的视图，并逐操作数建立读写归属；无法证明不重叠时按输入错误拒绝
5. **Tiling 与平台参数**：不新增 Stateful 专属 tiling/结构键；核数、UB 容量等从 `get_block_num()` / `get_mem_size("ub")` 等运行时接口获取，禁止写死
6. **场景 B 不覆盖**：跨 launch 持久化状态的 GM 布局、状态字段下发与跨次调用同步不在本适配层范围
