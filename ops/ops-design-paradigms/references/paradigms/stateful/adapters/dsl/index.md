# Stateful 范式 CANNBotDSL 语言适配层

> **层级**：CANNBotDSL（下文简称 DSL）语言适配层（adapters/dsl/）。语言中立的约束见 [../../generic/index.md](../../generic/index.md)；范式入口与语言路由见 [../../patterns.md](../../patterns.md)。
>
> **版本锚**：CANNBotDSL **0.8.0**（Ascend 950PR/950DT，arch35）。API 实体与编译行为按 0.8 口径整理；0.7.x、其他 SoC 或其他 DSL 版本须重新核对，禁止外推。
>
> **范围**：仅覆盖 [../../patterns.md](../../patterns.md) 的场景 A（单次 launch 内 in-place 读改写）。场景 B（跨 launch 持久化）仍为缺口，本适配层不提供跨次调用状态布局或同步方案。

## 1 定位

本目录承载 Stateful 范式中**强耦合 DSL** 的知识：GM 地址重叠在 Host/ABI 的绑定方式、编译器依赖分析的别名可见性、Buffer/`mem_copy` 的独立性、跨核写回归属与验证义务。

Stateful 不定义计算逻辑与切分。DSL 任务仍以主范式的通用层为算法源，本目录只把"输入与输出共享 GM 地址"翻译成 DSL 的落地约束：

```
主范式通用层（计算/切分）
× Stateful 通用层（in-place 数据流约束）
× 本适配层（DSL 绑定 / 别名可见性 / 同步真值）
→ DSL 设计与代码产出
```

**核心结论**：DSL 的 in-place 不是新的 kernel 计算语义，而是 Host 把同一 GM 存储绑定给逻辑输入与输出。设计重点是：

1. Host 侧零拷贝绑定，输出不重新分配、不复制；
2. 让编译器从 Tensor 访问中看到"先读后写"的依赖（单参数优先，双参数按区域化顺序保底）；
3. 多核/多 tile 下，同一区域必须由同一核完成读取与写回。

详见 [capability-mapping.md](capability-mapping.md) 与 [implementation-guide.md](implementation-guide.md)。

## 2 能力映射

本语言对通用层约束的真值与 DSL 实体见 [capability-mapping.md](capability-mapping.md)。通用层中引用的能力谓词（片上存储 in-place 能力、buffer 独立性、CopyOut 顺序、多核写回归属、tiling 字段）一律以该文件填值为准；标注**待验证**的谓词不得当作已验证真值使用，须在产出中显式声明假设与验证义务。

## 3 阅读路径

| 任务阶段 | 入口 | 内容 |
|------|------|------|
| 场景判定与约束叠加 | [../../patterns.md](../../patterns.md) → [../../generic/inplace-constraints.md](../../generic/inplace-constraints.md) | 场景 A/B 判定、in-place 清单、CopyOut 顺序与多核写回（语言中立） |
| Host 绑定 | [implementation-guide.md](implementation-guide.md#1-hostwrapperin-place-绑定与校验) | 同存储零拷贝、输出不分配、pack 降档、空输入早退 |
| Kernel 数据流 | [implementation-guide.md](implementation-guide.md#2-kernel-数据流与别名可见性) | 单参数优先、双参数区域化顺序、后置再读的处理 |
| Buffer / 同步 | [implementation-guide.md](implementation-guide.md#3-bufferringbuffer-规划) → [implementation-guide.md](implementation-guide.md#5-copyout-顺序与同步) | Buffer/RingBuffer 选择、`mem_copy` 非重叠、CopyOut 时序 |
| 多核与 Tiling | [implementation-guide.md](implementation-guide.md#4-多核切分与区域归属) | 不新增 Stateful 字段；读写区域同核归属 |
| 能力真值 | [capability-mapping.md](capability-mapping.md) | 通用约束的 DSL 真值、实体与待验证项 |
| 验证 | [implementation-guide.md](implementation-guide.md#6-验证义务) | 同存储/零拷贝/尾块/多核/别名不可见专项穿刺 |

## 4 公共知识依赖

本范式当前没有独立的 `common/dsl/` 公共层。DSL 侧同步、搬运与缓冲语义以 [capability-mapping.md](capability-mapping.md) 及调用方提供的 0.8 API 资料为准；`common/sync-and-consistency.md` 等 AscendC 手册不作为 DSL 依据，不随本适配层加载。

## 5 消费规则

1. 语言路由命中本适配层后，**只读本适配层 + 通用层**，不加载 AscendC 适配层、不参考其 API 与代码模板
2. 单个子问题最多展开 5 个叶子文档；仍未闭环则拆分子问题
3. 能力真值以 [capability-mapping.md](capability-mapping.md) 为准；"职责类目存在"不等于"能力已验证"，**禁止编造 DSL API 签名/参数/行为**
4. 场景 B（跨 launch 持久化状态）不在本适配层范围；遇到时报告输入缺口，不得用场景 A 的 in-place 约束臆造跨次调用语义
5. 设计产出必须包含：in-place 操作数清单、存储同一性证据、别名可见性方案（单参数/区域化顺序）、读写区域归属表、验证义务

## 6 参考实现

本范式暂无专属 DSL 参考实现。ScatterUpdate 的 in-place wrapper 仅作为"单参数 + 零拷贝"形态证据，不作为 Stateful 模板；需要参考实现时由调用方提供，并按其实际 API 与设备能力核对。
