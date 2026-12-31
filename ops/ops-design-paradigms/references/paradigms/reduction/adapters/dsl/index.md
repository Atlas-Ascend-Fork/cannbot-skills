# Reduction 范式 CANNBotDSL 语言适配层

> **层级**：CANNBotDSL 语言适配层（adapters/dsl/）。语言中立的算法与模型见 [../../generic/index.md](../../generic/index.md)；范式入口与语言路由见 [../../patterns.md](../../patterns.md)。

接口范围及版本差异见 [capability-mapping.md](capability-mapping.md)。具体设计使用目标 SDK 的指令支持、物理布局及实际 launch 条件。

## 1 定位

本目录承载 Reduction 范式中**强耦合 CANNBotDSL（下文简称 DSL）**的知识：能力谓词真值、通用层模型到 DSL 三层结构（公开入口 / Host launcher / Kernel）的落地映射、语言接口约束与目标验证项。开发语言为 `dsl` 时，与通用知识层组合消费：

```text
通用算法/模型（generic/）× DSL 实现细节（本目录）→ CANNBotDSL 设计与代码产出
```

**与 AscendC 适配层的关系**：`adapters/ascendc/` 的 TilingKey、`TBuf`、`SetFlag/WaitFlag`、`ReduceXxx` 高阶 API 等是 AscendC 工程形态的落地知识，DSL 任务不加载、不参考。DSL 的切分/模板决策直接消费通用层，再按本目录的 VF 边界、静态 Buffer、自动同步规则落地。

**知识组织**：本目录按主题拆分为单篇文档，不在单一"实现指引"里混排。二分树、Tuple Reduce、Host 预处理、VF 融合分别对应 [binary-tree.md](binary-tree.md)、[tuple-reduce.md](tuple-reduce.md)、[tiling-preprocess.md](tiling-preprocess.md)、[vf-fusion-rules.md](vf-fusion-rules.md)。

## 2 阅读路径

| 任务阶段 | 入口 | 内容 |
|------|------|------|
| 能力映射 | [capability-mapping.md](capability-mapping.md) | 19 项通用谓词的 DSL 真值、证据等级、与通用层冲突项及收敛规则 |
| 全局心智模型 | [overview.md](overview.md) | DSL 术语、三层结构、模板摘要、TilingKey/TilingData 对应机制、与 AscendC 适配层的对应 |
| Host 侧预处理 | [tiling-preprocess.md](tiling-preprocess.md) | axes 归一化、空 tensor 短路、四步合轴、模板选择、切分参数 |
| 模板组织 | [scenarios.md](scenarios.md) | Base/Group/Empty 的 host/kernel 结构与判定 |
| Kernel 归约原语 | [reduce-primitives.md](reduce-primitives.md) | tail-R/tail-A、16-bit/bf16、prod/any/all 替代路径 |
| 二分缓存树 | [binary-tree.md](binary-tree.md) | 两遍法、逐 chunk 吸收法、主尾配对、累加顺序 |
| Tuple Reduce | [tuple-reduce.md](tuple-reduce.md) | 多轮独立归约、processIdx 分发、Buffer/workspace 复用、Group 轮末同步 |
| Buffer / 存活节点 | [survival-node.md](survival-node.md) | L/P 模型、Buffer 份数、树缓存预算 |
| VF 融合 | [vf-fusion-rules.md](vf-fusion-rules.md) | VF 边界、融合决策、拆分与额外 UB 槽 |
| Buffer / 同步 | [buffer-sync.md](buffer-sync.md) | Buffer/RingBuffer 用法、核内自动同步、跨核栅栏 |
| 编码硬规则 | [language-rules.md](language-rules.md) | VF 作用域、掩码位宽、访存对齐、静态 Buffer、Host 启动契约 |
| 验证 | [verification.md](verification.md) | 设计产出问题、验证义务、四类知识专项检查 |
| 参照实现 | [example/README.md](example/README.md) | Base/Group/Empty/dtype 可运行样例 + Host 预处理/树算法纯 Python 示例 |

## 3 文档检索表

| 文档 | purpose | read_when |
|------|---------|-----------|
| [overview.md](overview.md) | DSL 术语、三层结构、模板摘要、TilingKey/TilingData 对应、与 AscendC 的概念对照及差异 | 方案设计前建立 DSL 心智模型；需要 AscendC→DSL 对照时 |
| [capability-mapping.md](capability-mapping.md) | 19 项能力谓词的 DSL 真值、证据等级与冲突项 | 需要确认能力真值、引用谓词或写设计结论 |
| [tiling-preprocess.md](tiling-preprocess.md) | axes 归一化、空 tensor、四步合轴、模板选择、切分参数 | 从 shape+axes 推导 pattern/模板/kernel 参数 |
| [scenarios.md](scenarios.md) | Base/Group/Empty 的 DSL 组织与骨架 | 选择模板、组织 host/kernel |
| [reduce-primitives.md](reduce-primitives.md) | tail-R/tail-A、dtype 路径、prod/any/all 缺口 | 编码归约原语与精度路径 |
| [binary-tree.md](binary-tree.md) | 两遍法与逐 chunk 吸收法、主尾配对、累加顺序 | 设计跨 chunk 树、精度敏感场景 |
| [tuple-reduce.md](tuple-reduce.md) | 多轮独立归约、processIdx、复用与同步 | 多输出/多过程归约 |
| [survival-node.md](survival-node.md) | L/P 模型、Buffer 份数、树缓存预算 | 计算 UB 预算与分配槽 |
| [vf-fusion-rules.md](vf-fusion-rules.md) | VF 边界、融合决策、拆分示例 | 设计 VF 链与融合/拆分 |
| [buffer-sync.md](buffer-sync.md) | Buffer/RingBuffer、核内/跨核同步 | 组织 Buffer 与同步 |
| [language-rules.md](language-rules.md) | VF/掩码/对齐/静态 Buffer 硬规则 | 编码、review 与排障 |
| [verification.md](verification.md) | 设计与验证清单 | 提交前自检 |

## 4 消费规则

1. 语言路由命中本适配层后，**只读本适配层 + 通用层**，不加载 AscendC 适配层（互斥规则见 [../../patterns.md](../../patterns.md)）
2. **真值纪律**：能力谓词以 [capability-mapping.md](capability-mapping.md) 为准；"类目存在"不等于"能力已验证"；标注**待验证**的结论必须声明假设并给出验证义务，禁止编造 DSL API 签名或行为
3. 单个子问题最多展开 5 个叶子文档；仍未闭环则拆分子问题
4. 编码前可检视 [example/reduction_dsl/](example/reduction_dsl/)，样例只用于核实语言用法，不提供当前算子的算法或资源默认值
5. 设计产出必须包含：场景判定、模板选择、切分与 Buffer 预算、VF 边界安排、同步策略、dtype 精度路径、待验证假设与验证义务；详见 [verification.md](verification.md)

## 5 设计时如何取参数

| 参数或语义 | 来源 | 用法 |
|------|------|------|
| 纯 AIV 的可用核数 | 在普通 Python 入口按本次执行 stream 查询 `get_platform_info(stream=stream).vector_core_num` | 结合 tile 数计算启动数。含 `all_vec_to_vec` 通知与等待 的 kernel 限于单波驻留，全部启动 block 均须到达栅栏。 |
| UB 容量 | `get_mem_size("ub")` 查询编译目标的容量表 | 确认结果有效后，按实际物理分配、RingBuffer 深度和对齐开销制定切分。 |
| VL 和对齐 | kernel 的 `get_vf_len()`、目标 SDK 的寄存器及访存指令契约 | 按元素宽度换算 lane 数及行跨步。尾段的有效元素数、UB 填充和 GM 原始 stride 分开处理。 |
| 归约结果和 dtype | `ops/reg/reduce.py` 的前端返回类型、目标指令支持、算子规格 | 按 VL、DataBlock 或 pair 选择结果布局。掩码分别匹配归约输入、数值转换及写回指令。 |
| 累加顺序与输出语义 | 算子对精度、NaN、空轴和确定性的要求 | 选定块内与块间 reducer、计算 dtype 和可复现的 golden。 |

跨 VF 的中间结果落到 UB，RingBuffer 选槽和搬运放在 VF 外。完整接口及适用条件见 [language-rules.md](language-rules.md) 和 [capability-mapping.md](capability-mapping.md)。

> dav-3510（Ascend950PR，CANN 9.3.0，cannbotdsl 0.8.4）已实测：`vector_core_num=56`，`get_mem_size("ub")=253952` 字节，向量寄存器 256 字节（64 个 f32 lane，kernel 内 `get_vf_len()` 返回 256 并按字节使用），UB 访存对齐 32 字节，DataBlock 32 字节。换目标时用 [example](example/README.md) 重新校准。

## 6 参考实现

[example/README.md](example/README.md) 给出 Base(tail-R/tail-A)、Group、Empty、f16/bf16/int16 的可运行样例，以及 Host 预处理/树算法的纯 Python 对照；已登记 `example-routes.yaml`。dav-3510 实测全部用例通过，运行命令与参数见 [example/README.md](example/README.md)。
