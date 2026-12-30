# Broadcast 范式 CANNBotDSL 实现指引

> **层级**：CANNBotDSL 语言适配层叶子文档。通用层算法见 [../../generic/index.md](../../generic/index.md)；谓词真值见 [capability-mapping.md](capability-mapping.md)。
>
> 本指引结合 DSL 公开入口、Host、Kernel 的职责和 Broadcast 通用层模型。具体 API 签名与设备能力以调用方提供的 DSL 资料为准，本文不复制 API 签名。

归一化前，按[逐操作输入关系](../../generic/shape-preprocessing.md#逐操作核对输入关系与坐标系)核对当前广播点的操作数、分支与轴映射。

## 1 数据流骨架 → DSL 三层结构映射

通用层三段式数据流（[../../generic/scene.md](../../generic/scene.md) §3）落到 DSL 的入口/Host/Kernel 三层：

| 通用层阶段 | DSL 落地 | 关键约束 |
|------|------|------|
| 段 1 搬入 | Host launcher 分配输出/workspace 后，kernel 内经 `mem_copy` 完成 GM → 片上 | `CAP_BROADCAST_IN_TRANSFER=true`（需显式 `engine="nddma"`；默认 `auto` 不选 NDDMA）：零步长广播随搬入展开，不额外占 buffer；也可按设计选择 VF 内 `vload_broadcast`/寄存器复制 |
| 段 2 计算 | `@kernel` 内寄存器运算（`ops.reg`）逐元素计算 | `CAP_REG_CHAIN_FUSION=true`（已确认）；链式中间值留寄存器，不落 Buffer |
| 段 3 搬出 | kernel 内片上 → GM 独立搬出 | 有效行数写入，不把无效尾行写入输出 |

## 2 代码组织（三层职责）

| 层 | 职责 | 边界 |
|------|------|------|
| 公开入口 | 检查公开 dtype / shape / layout / device 参数组合；准备输出并委托 Host/Kernel | 不把设备计算藏在入口或可达辅助函数 |
| Host launcher | 静态配置、输出/workspace 分配、布局归一化、launch 分开组织 | 只做元数据 / 分配 / 零拷贝视图；torch 调用若触发设备算子或复制即越界（见 [capability-mapping.md](capability-mapping.md) §4 规则 1） |
| Kernel | 按真实数据所有权拆阶段方法，避免单个巨型 `__call__` | Broadcast 纯 Vector 路径通常无 Cube/Vector 交接，不因样例结构给纯 Vector 算子加跨核 RingBuffer |

## 3 Buffer/RingBuffer 规划

1. buffer 数量按通用层 [../../generic/liveness-fusion.md](../../generic/liveness-fusion.md) 的 P 值推导（单缓冲口径）：Broadcast standard 路径 P = 输入数 + 输出数 + 融合压缩后的中间值数；物理槽位数按实际分配槽数 `N_slots` 计，多槽流水的额外槽位已包含在 `N_slots` 内
2. 阶段内中间量用 Buffer（无交接语义不建 RingBuffer）；仅真实生产/消费交接处用 RingBuffer，`next_write()/next_read()` 选槽位置成对、不越生命周期
3. RingBuffer 深度按在飞任务数与资源预算核定（depth=1/2/3 均为合法样例选择，非规范）；depth=1 等价单缓冲
4. **单缓冲与多槽的衔接**：单 buffer 容量按 `perBufBytes = floor((片上容量 - 独立保留区及固定空间) / N_slots)` 计算；启用 RingBuffer 多槽流水时，`N_slots` 必须计入 depth 带来的额外槽位，再重算 `perBufBytes`/`perBufElems`。**禁止先按单槽均分再叠加多槽**
5. 对齐粒度以 [capability-mapping.md](capability-mapping.md) `ALIGN_GRANULARITY` 真值为准（已确认 32 B；Buffer/RingBuffer 构造若另有约束，按映射表来源核实）

## 4 shape 归一化与切分的 DSL 落地

1. 补 1 / 去 1 / 归一 / 合轴四步算法（[../../generic/shape-preprocessing.md](../../generic/shape-preprocessing.md)）在 Host launcher 侧用纯元数据操作完成（shape 运算、视图建立），不触发设备计算
2. 片上单切分与多核切分（[../../generic/splitting.md](../../generic/splitting.md)）的切分参数由 Host 计算后传入 kernel，或经 tiler 表达；具体机制以目标 DSL API 资料为准；未证实前按 Host 计算切分参数传入
3. 多核切分的核数经架构/平台信息类目 API 获取，严禁写死

## 5 尾块与同步

1. 尾块处理（掩码/有效行）在 kernel 内完成；不把无效尾行写入输出
2. Buffer/RingBuffer 交接遵守 `next_write()/next_read()` 选槽与真实访问依赖：选槽本身不等待、不搬运，跨执行单元事件以 [capability-mapping.md](capability-mapping.md) 的 `SYNC_PRIMITIVE` / `EXEC_UNITS` 真值为准；搬出方向的 PIPE 枚举按 §5.1 残余验证确认。多输出场景不得套用“搬出顺序执行、CopyOut 之间免同步”的结论，除非 `EXEC_UNITS` 已确认搬出为单一顺序执行单元（见 [../../generic/compute-flow.md](../../generic/compute-flow.md) §3.4）

## 5.1 谓词真值与残余验证

谓词真值统一以 [capability-mapping.md](capability-mapping.md) 为准；设计直接使用该表真值，不再从本指南推导默认分支。

已确认的关键真值（摘要，完整依据见映射表）：

- `CAP_REG_CHAIN_FUSION=true`（官方编程模型）；`CONVERT_BREAKS_CHAIN=false` / `CONVERT_INPLACE=true` 为 `vcast` API 层结论，端到端链式行为保留验证；
- `CAP_FUSED_ARITH` 可用 `vmadd`/`vmula`/`vaxpy` 等融合指令，按实际运算与舍入契约选用；
- `ALIGN_GRANULARITY=32 B`（访存对齐；Buffer/RingBuffer 分配粒度待确认）；`COMPUTE_PRECISION` 待确认，由算子规格/数值契约决定；
- `FUSION_CHAIN_MAX_LEN` 待确认，按寄存器压力/VF 作用域拆分；
- `BUFFER_MODEL=Buffer+RingBuffer`，多槽位 depth 计入容量；
- `SYNC_PRIMITIVE` / `EXEC_UNITS` 按官方 `vec_sync_intra_arrive/wait`、`vec_sync_block_arrive/wait`、`global_sync_all`、`cube_sync_*` 落地；`vec_sync_notify/wait` 仅见于 patterns，使用前核对版本。

剩余验证义务（至少包括以下项；证据到位后回填映射表并重算受影响预算）：

| 项 | 当前处理 | 验证义务 |
|------|------|------|
| `CAP_BROADCAST_IN_TRANSFER` 默认 `auto` 路径 | 按 false（仅显式 `engine="nddma"` 支持 replicated 布局） | 若目标版本普通 DMA 也支持，回填并简化数据流 |
| `FUSION_CHAIN_MAX_LEN` | 待确认，按寄存器压力/VF 作用域拆分 | 实测收敛固定链长上限 |
| `COMPUTE_PRECISION` | 待确认，由算子规格/数值契约决定 | 按规格确认计算精度并在 `perBufElems` 中声明字节宽 |
| `ALIGN_GRANULARITY` 的 Buffer/RingBuffer 分配粒度 | 按 32B 访存对齐假设；分配粒度待确认 | 核对 Buffer/RingBuffer 构造/分配 API 的对齐约束；若不同则重算 `perBufBytes`/`perBufElems` |
| `CONVERT_BREAKS_CHAIN` / `CONVERT_INPLACE` 端到端链式行为 | API 层按 `vcast` 寄存器转换处理 | 目标版本实测链式融合/转换路径；若断链且不可原地，按 `CONVERT_INPLACE=false` 增加转换中转 buffer |
| `EXEC_UNITS` 搬出方向 | 按搬运流水处理 | 确认搬出方向的 PIPE 枚举/事件配对 |

⛔ 禁止在设计中自造“默认分支”替代映射表真值；新出现的未定案谓词按 [capability-mapping.md](capability-mapping.md) §3 记录假设与验证义务。

## 6 产出与验证义务

每个 DSL 实现决策按如下格式回答（micro-patterns 纪律）：

```
适用前提 → 最小代码位置/伪代码 → 生命周期或同步不变量 → 对应 Unit 测试
```

- 数学语义与形状以当前算子规格为准，Buffer 容量、RingBuffer 深度和同步关系按实际数据流及资源预算推导。
- 引用待确认窄项的结论，按 [capability-mapping.md](capability-mapping.md) §3 声明假设并给出验证义务
