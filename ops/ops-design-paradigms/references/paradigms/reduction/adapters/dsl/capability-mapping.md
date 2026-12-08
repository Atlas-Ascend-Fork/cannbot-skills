# Reduction 范式 CANNBotDSL 能力映射

> **层级**：CANNBotDSL 语言适配层。对 [../../generic/capability-contract.md](../../generic/capability-contract.md) 中全部能力谓词给出 DSL 真值与 API 实体。

接口签名与返回类型以 CANNBotDSL 0.8.4 的 SDK 为依据；标注“已实测”的条目已在 dav-3510（Ascend950PR，CANN 9.3.0）用 [example](example/README.md) 验证。其余 dtype 支持、数值语义和资源上限，须按编译目标的指令文档及实际使用的路径核实。

## 1 谓词真值表

| 谓词 | DSL 映射 | 接口依据 / 需核实的条件 |
|------|------|------|
| `REDUCE_OP` | VL 内的 `vreduce_sum/max/min(src, *, mask)` 返回 RawVReg，标量结果取 lane 0。`vreduce_*_datablock` 按 DataBlock 产生结果。`vpair_reduce_sum` 合并相邻元素。 | `ops/reg/reduce.py`。前端为 sum/max/min 保留输入 dtype。datablock 变体仅 sum 将 int16/uint16 提升为 int32/uint32，max/min 保留输入 dtype。0.8.4 的源 dtype 列表为 int16/uint16/float16/int32/uint32/float32，**不含 bf16**；bf16 输入走 unpack + `vcast` 到 f32（已实测）。每个原语有效结果的位置按目标指令核实。 |
| `REDUCE_OP_PRECISION` | 计算精度由算子规格确定。需要扩位累加时，在首次归约或主尾配对前完成数值转换。块内、块间与 Group 两阶段均按原 reducer 合并。 | 返回 dtype 只描述结果表示。中间精度、NaN 处理和冻结的运算顺序须与目标语义核对。见 [binary-tree.md](binary-tree.md)。 |
| `TREE_CACHE_CAPACITY` | 逐层吸收法按 L 层 A 向量分配，两遍法按每行 M 个 partial 分配。字节数取行数乘以按目标访存要求对齐后的行字节数。 | 查实际 Buffer 物理布局与 partial dtype；共享分配只扣一次。见 [survival-node.md](survival-node.md)。 |
| `COMPUTE_PRECISION` | f16/bf16 升 f32 可选 `vload_unpack` 与 `vcast`。有符号 int16 升 int32 可选带 `RegLayout.ZERO/ONE` 的数值转换；仅 unpack 无法代替符号扩展。 | `ops/reg/cast.py`、`ops/reg/load.py`。按源布局、目标 dtype 和转换指令选择掩码，并检查目标指令支持与输出排列。 |
| `ALIGN_GRANULARITY` | 按目标 Buffer 分配和实际使用的 load/store、DMA 指令约束确定对齐字节数。对齐作用于有效字节地址。 | `buffer.py`、目标指令的地址契约。UB 行跨步需对应实际 padded layout，GM 原始行跨步保持其 Tensor 定义。 |
| `CACHELINE_SIZE` | 本适配层按寄存器 VL 切分向量片。kernel 用 `get_vf_len()` 取得目标向量长度，按底层指令契约统一为字节后，除以该步元素的字节数得到 lane 数。 | `ops/arch.py`、目标 C API 的 `asc_get_vf_len` 单位说明。Host 静态布局依据同一编译目标的规格特化。已实测（dav-3510）：`get_vf_len()`=256，按字节换算得 64 个 f32 lane。 |
| `SINGLE_BUF_MAX` | 从 `get_mem_size("ub")` 返回的编译目标容量扣除其余实际分配和对齐开销，得到单 Buffer 可用空间。 | `ops/info.py`。检查查询值有效，并另行核对 DMA burst 限制。 |
| `FUSION_CHAIN_MAX_LEN` | 合法的寄存器链可在同一 VF 内组合。超出目标编译器可处理的范围时，将中间值写入 UB，再在下一 VF 读回。 | 按实际运算、dtype 和寄存器压力编译验证。已实测（dav-3510，f32 `vadd` 累加链）：静态展开的直线链到 12,286 个操作仍可编译且结果正确，未触及硬上界；编译时间在约 4k 个操作后超线性增长（4,094 个 11 s，8,190 个 36 s，12,286 个 82 s）。同一累加改用 DSL 循环（内建 `range`）时，R=2…4096 编译恒定约 2.5 s。长链优先写成循环。 |
| `CONVERT_IN_CHAIN` | `vcast` 是寄存器操作，可在同一 VF 的生产者与消费者之间完成数值转换。 | `ops/reg/cast.py`。需核实目标转换类型、掩码及布局。 |
| `FUSED_ARITH` | `ops/reg/arith.py` 提供融合算术接口。 | 检查所选接口的舍入语义、dtype 组合和目标支持。 |
| `REG_CHAIN_FUSION` | 同一 VF 内可传递 RawVReg。跨 VF 的中间结果需写 UB 并计入预算。 | `lang/vf.py` 与编译器 VF 作用域约束。 |
| `BUFFER_MODEL` | `Buffer(mem_loc, dtype, layout)` 静态分配一个缓冲。`RingBuffer(..., depth=n)` 分配 n 个槽。写、读游标独立，在 VF 外选槽。 | `buffer.py`、`ring_buffer.py`。按物理布局、深度与对齐计算字节数。 |
| `SYNC_PRIMITIVE` | 编译器根据 Tensor 访问建立核内依赖。需要显式排序时使用相应的 `vec_sync_*`；跨核阶段交接可用 `global_sync_all()`。 | `ops/sync.py`。检查 RAW/WAR、同 pipe 覆盖与栅栏参与集。 |
| `EXEC_UNITS` | 根据 GM↔UB 搬运和向量运算识别生产/消费关系，显式同步以 `PIPE` 表达流水线。 | 所用指令对执行单元与同步原语的要求以目标 SDK 为准。 |
| `CROSS_CORE_FENCE` | `global_sync_all()` 要求所有启动 block 能同时驻留且都到达栅栏。使用其他显式跨核协议时，检查 flag ID 是否重叠。 | `ops/sync.py`。启动前按参与核型和执行 stream 的有效配额限制 block 数。 |
| `WORKSPACE_MODEL` | 普通 Python 入口分配 GM Tensor，传入 `@host`。Group 为每个后续读取的 partial 指定完整写入者。 | 见 [buffer-sync.md](buffer-sync.md)。 |
| `MULTICORE_BALANCE` | 纯 AIV 路径在普通 Python 入口用 `get_platform_info(stream=torch.npu.current_stream(x.device)).vector_core_num` 查询有效配额，再按 tile 数分配工作。kernel 以 `get_block_idx()` / `get_block_num()` 读取本次 launch 的索引和逻辑 block 数。 | `ops/info.py`、`ops/arch.py`。检查平台信息可用、核数为正，且查询和提交使用同一 stream。 |
| `SCHEDULE_2D` | 本适配层使用 `op[blocks](...)` 以一维 block 数启动 Group，在 kernel 将 blockIdx 解码为 (aGroup, rGroup)。 | launch 接口与 [scenarios.md](scenarios.md)。 |
| `BLOCK_DISPATCH_MIN` | 启动的逻辑 block 数须为正；EMPTY_A 在普通 Python 入口可直接返回空输出。 | `lang/launch.py` 与输出形状契约。 |

## 2 通用术语 → DSL 实体对照

| 通用层术语 | DSL 实体 |
|------|------|
| 片上归约指令（单 chunk） | `vreduce_sum/max/min`（取 lane 0 的标量结果） |
| 每 DataBlock 归约 | `vreduce_sum/max/min_datablock`（有效结果数按有效 DataBlock 数推导） |
| 相邻元素两两求和 | `vpair_reduce_sum`（按目标核对 dtype） |
| 归约前/后 elementwise | `vf(mode="simd")` 内的 `vadd/vmul/vmuls/vcast/vselect` 等 RawVReg 操作 |
| 片上 buffer（阶段内临时量） | `Buffer(MemLoc.UB, dtype, make_layout(shape))`，静态 shape |
| 片上 buffer（生产/消费交接） | `RingBuffer(MemLoc.UB, dtype, make_layout(shape), depth=n)`；`next_write()/next_read()` 在 VF 外 |
| 树缓存 | 普通 UB `Buffer`，按层/按 chunk 存 partial，按实际布局计入预算 |
| 搬入/搬出 | `mem_copy(dst, src)`；GM↔UB、UB↔UB；源/目 rank 必须一致 |
| 视图与切块 | `tile_slice(input, tiler, coord)`，`coord` 是 **tile 序号**；区间切片 `x[a:b, c:d]` 为 rank 保持视图 |
| 目标参数 | 普通 Python 入口按执行 stream 查询有效核数，按编译目标用 `get_mem_size("ub")` 查询容量。寄存器宽度由目标 SDK 或 kernel 的 `get_vf_len()` 取得，按该目标接口的单位换算为字节。访问对齐以所用指令和物理布局契约为准。 |
| 启动坐标 | kernel 用 `get_block_idx()` / `get_block_num()` 取得本次 launch 的 block 索引和总数。 |
| 跨核栅栏 | `global_sync_all(*, flag_ids=...)` |
| 编译与启动 | `@kernel` 类 + `@host` 方法内 `op[blocks](...)`；`@jit` 只做内联辅助 |
| GM workspace | 普通 `Tensor` 形参，host `torch.empty` 分配 |

## 3 冲突项与适配规则

通用层有 4 个假设与 DSL 现实不一致，按 [capability-contract.md](../../generic/capability-contract.md) §1 规则 4 以本表为准：

| 通用层假设 | DSL 现实 | 设计修正 |
|---|---|---|
| `TREE_CACHE_CAPACITY` 按固定容量预留 | 逐层树和两遍 partial 缓存的物理布局不同 | 按 §1 计算所用布局的实际字节数，再与其余独立分配相加。 |
| `SCHEDULE_2D=true`，硬件支持 A×R 2D 分核 | 本适配层选用一维 `op[blocks](...)` 启动入口 | 按本次分组形状在 kernel 解码 Group 的二维坐标；栅栏参与集 = 启动的全部 block |
| `CACHELINE_SIZE` 控制 A/R 爬坡上界 | 按目标寄存器 VL 和实际 dtype 决定每块元素数 | A0 超过单寄存器范围时须分段并对末段生成有效掩码。 |
| `SINGLE_BUF_MAX` 指定固定上限 | 单 Buffer 的上界取决于目标 UB 与并存分配 | Empty 按实际填充精度、输出暂存及对齐余量计算 tile。 |

## 4 版本基线

本适配层以 cannbotdsl 0.8.4 的接口为准，不维护更早版本的迁移对照。当前口径：`Buffer(mem_loc, dtype, layout)`，`layout` 必须是 `Layout`；`RingBuffer(..., depth=n)` 配 `next_write()/next_read()`，选槽在 VF 外；`mem_copy`；`@kernel` 类 + `@host` 内 `op[blocks](...)` 启动，`@host` 是唯一 Python→DSL 入口；workspace 用普通 GM `Tensor` 形参，Buffer/RingBuffer 只覆盖片上位置。`full_mask` 在 0.8.4 是 `create_mask(pattern="all")` 的 deprecated 别名，新代码直接用 `create_mask`。换 SDK 版本时按 §5 第 6 条重新核对全部真值。

## 5 收敛规则与验证义务

1. **产出声明**：设计/代码引用任一谓词支撑结论时，标注真值来源（文档/实测/推导/待验证）
2. **禁止虚假确定**：不得把“类目存在”写成“能力已验证”；不得编造 API 签名
3. **待验证项**：整数 dtype 的数值行为，以及 `FUSION_CHAIN_MAX_LEN` 在其他算子/dtype 组合下的表现（f32 加法链已实测，见 §1）。引用时写“依赖待验证假设”并给验证用例。已在 dav-3510 实测通过的路径：f16/bf16 经 unpack + `vcast` 转 f32 归约（bf16 不在 `vreduce_*` 原生 dtype 列表内）、int16 符号扩展与 datablock 归约、any/all 与 prod 的替代路径（配方见 [reduce-primitives.md](reduce-primitives.md) §4）
4. **dtype 与 golden**：从算子支持的输入和输出 dtype 推导验证矩阵，覆盖其归约、转换和写回路径。可参考 [reduce-primitives.md](reduce-primitives.md) §3。
5. **分开查询平台参数**：启动前按设备与 stream 的有效核数制定计划；UB 容量从 `get_mem_size("ub")` 的编译目标表取得。查询不可用时显式报错或选择能验证的后备路径。
6. **版本修订**：新平台/新版本发布后重新核对全部真值并更新来源标注
