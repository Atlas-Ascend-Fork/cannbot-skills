# MaskPredicate 补充范式入口（语言中立）

> **类型声明**：MaskPredicate 是**补充范式**（见 `paradigm-dev-rules.md` §7.1：补充范式，不套用修饰范式的根级结构）。它**不是独立的设计文档生成范式**，不接管主流程：只为主范式提供"mask 掩码逐元素判定谓词"的增量知识。完整设计文档的骨架（Tiling 切分 / 调度 / 同步 / 数据搬运 / 内存管理 / API 验证等）由**基础范式独占负责**。
>
> **正确流程**：先路由（门禁校验通过后，按 `spec.yaml` 的 `paradigms` 字段选定基础范式）→ 再生成（用基础范式产出完整设计文档）→ 后补充（设计文档写完后，注入 mask 谓词判定相关的计算逻辑与约束）。

---

## 1 场景判定（范式定义与门禁校验）

**范式定义**：MaskPredicate——通过 mask 掩码**逐元素判定谓词**，根据判定结果执行算子语义定义的操作。

**模型示例**：`masked_fill`、`where`、`inplace_masked_fill_scalar` 等。

### 1.1 门禁校验（判定为本范式的前提）

对算子执行以下校验，任一未通过则**忽略本范式**，直接按兜底模板（[../general-methodology.md](../general-methodology.md)）或 `paradigms` 下其他范式处理：

| # | 校验项 | 规则 |
|---|--------|------|
| 1 | **逐元素对应** | mask 的每个元素必须整体作为一个谓词判定单元（1 个 mask 元素 → 1 个 data 元素），禁止将 mask 元素的各个 bit 展开为独立谓词。反例：mask 为 uint8 值 `00110011`，若以 bit 粒度展开意味着该 mask 元素的 8 个 bit 分别对应 8 个 data 元素（1 个 mask 元素 → 8 个 data 元素）——这种情况下忽略本范式 |
| 2 | **value dtype 可转换性** | 填充源 dtype 必须能安全转换到数据源 dtype，否则同上忽略本范式 |

### 1.2 命中后的增量知识

门禁通过后，本范式提供的增量知识（语言中立契约见 [generic/index.md](generic/index.md)，AscendC 注入实现见 [adapters/ascendc/index.md](adapters/ascendc/index.md)，DSL 注入实现见 [adapters/dsl/index.md](adapters/dsl/index.md)）：

- **mask 极性分析**：从计算表达式明确 mask 为 0 / 1 时各自执行的操作分支（极性错一个 = 输出整体取反）
- **逐元素对应校验**：mask 与 data 严格一一对应的数量核对（切分后、搬入搬出均须对应）

---

## 2 基础范式路由（先路由、再生成、后补充）

### 2.1 路由

门禁校验通过后，按以下优先级选择基础范式：

1. 若 `spec.yaml` 的 `paradigms` 字段**含 `MaskPredicate` 以外的范式** → 按设计文档生成规则，使用 `MaskPredicate` 以外的其他范式生成设计文档。
2. 若 `paradigms` 字段**仅含 `MaskPredicate`**（或为空）→ 按 shape 关系路由：

| shape 关系 | 基础范式 | 入口 |
|-----------|---------|------|
| mask shape 与 data shape 完全相同（或 value 为标量、所有输入同形） | Elementwise 形态（[EleWise 范式](../elewise/patterns.md)） | [../elewise/patterns.md](../elewise/patterns.md) |
| mask 可广播到 data shape 但不一定同形 | Broadcast 范式（NDDMA 广播 + 多维坐标） | [../broadcast/patterns.md](../broadcast/patterns.md) |
| 两者皆不满足 | 兜底模板 | [../general-methodology.md](../general-methodology.md) |

> **DSL 语言补充**：若路由到的基础范式尚无 DSL 适配层（当前 Elewise 即如此），按 [general-methodology-dsl.md](../general-methodology-dsl.md) 产出基础设计文档骨架，再由本范式 DSL 适配层注入 mask 判定；不得回退读取基础范式的 AscendC 适配层。

### 2.2 生成纪律（⛔ 强制）

- **禁止按本范式写设计文档**——必须使用路由到的基础范式的 `patterns.md` 产出完整的设计文档。
- 必须严格按照设计文档生成的要求，使用除 MaskPredicate 以外的选定范式生成完整设计文档，**禁止跳过任何章节**；在生成过程中禁止查看补充能力。基础范式的所有关键产物、要求的伪代码都必须生成。
- 路由确定基础范式后，按该范式的入口文档产出设计文档骨架，**再**根据 §3 知识索引指向的补充能力向指定章节注入 mask 判定逻辑。

### 2.3 注入前检查（Pre-flight Checklist）

⛔ 注入补充内容前必须完成：

| # | Action | 说明 | Confirmed |
|---|--------|------|-----------|
| 1 | 已确定基础范式 | §2.1 门禁校验与路由 | [ ] |
| 2 | 基础范式设计文档已完整产出 | §2.2 生成纪律（禁止边生成边注入） | [ ] |

---

## 3 语言路由

按开发语言选择适配层。语言由调用方显式提供，或读取 `spec.yaml` 的 `op.language`；缺失或未知时先报告输入缺口，不选择语言适配层。

| 开发语言 | 加载内容 | 入口 |
|------|------|------|
| `ascendc` | 通用知识层 + AscendC 适配层 | [adapters/ascendc/index.md](adapters/ascendc/index.md) |
| `dsl`（CANNBotDSL） | 通用知识层 + DSL 适配层 | [adapters/dsl/index.md](adapters/dsl/index.md) |

**互斥规则**：一次任务只加载命中语言的适配层与通用层；注入目标章节的形态跟随所选基础范式。

---

## 4 知识索引

| 层 | 文档 | 覆盖 |
|----|------|------|
| [generic/](generic/index.md) | [mask-polarity-contract.md](generic/mask-polarity-contract.md) | mask 极性分析与逐元素对应契约（语言中立正确性约束） |
| [adapters/ascendc/](adapters/ascendc/index.md) | [mask-vf-injection.md](adapters/ascendc/mask-vf-injection.md) | AscendC 设计文档中的注入位置、产出形式与数量校验表达 |
| [adapters/dsl/](adapters/dsl/index.md) | [mask-injection.md](adapters/dsl/mask-injection.md) | CANNBotDSL 设计文档中的注入位置、`dsl` 代码块产出形式与数量校验表达 |

---

## 5 消费规则

1. **三步顺序强制**：路由 → 按基础范式生成完整设计文档 → 最后注入补充能力；注入点与产出形式见命中语言适配层。
2. **不接管声明**：集成指引速查表未列出的章节（Tiling 切分 / 调度 / 同步 / mask 数据搬运与类型转换 / 输出搬运 / 内存管理 / VF 函数签名等骨架章节）**完全由基础范式负责，MaskPredicate 不介入**。
3. **叶子文档限额**：单个子问题最多展开 5 个叶子文档；仍未闭环则拆分为更小的子问题。
4. **范式优先级**：本范式只约束 mask 极性与逐元素对应的正确性；与基础范式结论冲突时，正确性约束以本范式指向的极性契约为准，实现骨架以基础范式为准。
