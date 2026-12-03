# EleWise 范式入口（语言中立）

> 本文件是 EleWise（Elementwise）范式的**统一入口**：场景判定 + 语言路由 + 通用知识层索引 + 消费规则。
>
> - **通用知识层** `generic/` — 语言无关的场景模型、切分算法、切片消费模型与能力谓词
> - **语言适配层** `adapters/<lang>/` — 强耦合具体语言的 TilingData 形态、切分伪码与 kernel 落地

---

## 1 场景判定

EleWise：输入输出 Shape 相同，逐元素独立计算，无跨元素依赖。不区分一元/二元，Sin、Cos、Abs、Add、Mul 等均可。

### 判定规则（形式条件）

1. 所有输入输出 shape 完全相同（命中 → 展平为 dim0，1D 线性处理）
2. dtype × 运算分支：运算为 Add/Sub / 以加减为主的累加链路 AND dtype ∈ {FP16, BF16} AND spec 未声明"输入同量级" → 升精度分支（Cast→FP32 计算→Cast，需额外 K 份 FP32 中间 Buffer）；否则原 dtype 直接计算分支
3. 运算为乘法/除法等其他场景时，升精度分支暂未覆盖，沿用原 dtype 直算分支

场景模型与判定流程详见 [generic/scene.md](generic/scene.md)；升精度分支的 UB 预算见 [generic/tiling.md](generic/tiling.md) §5。

### 支持与不支持场景

- **支持**：shape 完全相同的逐元素算子；Add/Sub 累加链路的 FP16/BF16 升精度
- **不支持**：本 EleWise 范式**不包含 Broadcast 语义**。输入输出 shape 不完全相同，或存在跨元素依赖、复杂计算的，均不进入本范式，按其他命中范式处理；均未命中时，AscendC 回退 [通用方法论](../general-methodology.md)，DSL 回退 [DSL 通用方法论](../general-methodology-dsl.md)。

典型例子：Sin、Cos、Abs（一元）；Add、Sub、Mul（二元，Mul 走直算分支）。

---

## 2 语言路由

按开发语言选择适配层。语言由调用方显式提供，或读取 `spec.yaml` 的 `op.language`；缺失或未知时先报告输入缺口，不选择语言适配层。

| 开发语言 | 加载内容 | 入口 |
|------|------|------|
| `ascendc` | 通用知识层 + AscendC 适配层 | [adapters/ascendc/index.md](adapters/ascendc/index.md) |
| `dsl` | 通用知识层 + Elewise CANNBotDSL 适配层 | [adapters/dsl/index.md](adapters/dsl/index.md) |

**互斥规则**：一次任务只加载一个命中语言的适配层。

---

## 3 通用知识层索引

语言无关的知识，完整检索表见 [generic/index.md](generic/index.md)：

| 文档 | 覆盖 | 典型消费时机 |
|------|------|-------------|
| [generic/scene.md](generic/scene.md) | 定义、场景判定流程（Shape 判定 + dtype×运算分支）、模板分类、通用规则、支持与不支持场景 | 任何设计开始前建立场景模型 |
| [generic/tiling.md](generic/tiling.md) | 语言中立 Tiling 算法：多核切分、UB 切分、首/尾 block 切片消费模型、升精度分支 UB 预算 | tiling 设计 |
| [generic/capability-contract.md](generic/capability-contract.md) | 能力谓词定义表与使用示例 | 解读 tiling 公式中的能力相关量、新建语言适配层 |

---

## 4 消费规则

1. **按需加载**：先读对应语言适配层的 index，再展开当前问题需要的叶子文档；单个子问题最多展开 5 个叶子文档，仍未闭环则拆分为更小的子问题。
2. **能力真值**：通用层引用的平台能力（对齐粒度、最小开核数据量、UB 容量、核数上限）以命中语言适配层的 `capability-mapping.md` 真值为准；未知能力保留待验证，在产出中声明假设并给出验证义务。
3. **设计产出**：AscendC 切分产出须满足 [templates/base/tiling.md](adapters/ascendc/templates/base/tiling.md) §5 的切分后处理完整性（片上存储大小 / TilingData 设置；Workspace / TilingKey / ScheduleMode 不涉及）；DSL 按 [adapters/dsl/index.md](adapters/dsl/index.md) 的阅读路径完成能力填值、切分参数分层及 Kernel 自检。
4. **范式优先级**：本范式的专用知识优先于 agent 通用知识；同一设计点结论冲突时，以本范式指向的必读文件为准。
