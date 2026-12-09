# Stateful 范式入口（修饰范式）

> **Stateful 是修饰范式**，与主范式共同声明：主范式（broadcast / reduction 等按路由命中者）负责计算逻辑、Tiling 切分、Kernel 骨架；Stateful 只叠加 in-place 输入的数据流约束——GM 地址重叠（assign 语义）带来的读写顺序与 buffer 约束，而非计算逻辑本身。不接管主范式流程，不自带模板体系。
>
> 典型挂载主范式：broadcast 类（Adam 优化器 in-place 更新）、逐元素/参数更新类（Assign / Parameter 更新）。
>
> 挂载步骤与知识检索见 [根索引](index.md)（`tiling` / `kernel`）。

---

## 1 范式定义

**Stateful 算子**：算子的某些输入被持久化——同一个 tensor **既当输入又当输出**，GM 地址重叠（assign 语义）。典型如：

- Adam 优化器的 `var` / `m` / `v` / `max`（输入即输出，in-place 更新）
- Assign / Parameter 更新类算子

**核心设计问题**：GM 地址重叠带来的 CopyIn / CopyOut 顺序与 buffer 约束，而非计算逻辑本身。计算逻辑由主范式承载。

---

## 2 场景判定流程

```
给定: spec 的 inputs + outputs

Step 1 — 是否存在 input 与 output 共享 GM 地址（assign 语义）？
  ├─ NO  → 非 Stateful，按主范式处理
  └─ YES → 进入 Step 2

Step 2 — in-place 输入的读取模式判定：
  ├─ 单次读取后覆写（如 Adam 的 var/m/v，一次 CopyIn 后最终 CopyOut 回写）
  │       → 场景 A: 标准约束（见 [generic/inplace-constraints.md](generic/inplace-constraints.md)）
  └─ 多轮迭代中跨轮复用（如 RNN hidden state 跨 kernel launch 持久化）
          → 场景 B: GM workspace 持久化（待补充，见下方缺口声明）
```

⛔ **必须执行场景判定，禁止跳过或默认选择。** 判定依据是 spec 中 input/output 的 GM 地址关系，不是算子名或 category。

**场景 B 缺口声明**：in-place 输入需跨 kernel launch 持久化中间状态（如 RNN / LSTM hidden state 跨次调用）的场景涉及 GM workspace 布局、状态字段下发、跨次调用同步等，当前文档族未覆盖该知识——遇到场景 B 时报告输入缺口，不得凭场景 A 约束臆造跨 launch 语义。

---

## 3 与主范式融合

Stateful 是修饰范式，与主范式共同声明：

```yaml
paradigms: [主范式, Stateful]   # 如 [Broadcast, Stateful]
```

**默认主范式**：`op.paradigms` 只有 `Stateful` 一项时，按 Elementwise 形态处理；该形态的完整骨架使用 [general-methodology.md](../general-methodology.md)（DSL 使用 [general-methodology-dsl.md](../general-methodology-dsl.md)）。

> 该默认只是兜底。in-place 更新通常伴随 broadcast（如 Adam）或归约场景，必须显式写出主范式——默认值不会替你补回主范式的 Tiling 与 Kernel 骨架。

### 修改清单（哪些步骤改、哪些不改）

| 主范式产出章节 | 修改 | 说明 |
|------|------|------|
| kernel 入口 / CopyIn / 地址偏移 | ⚠️ 叠加顺序约束 | in-place 输入的 CopyIn/CopyOut 顺序按 [generic/inplace-constraints.md](generic/inplace-constraints.md) 执行 |
| CopyOut | ⚠️ 叠加顺序约束 | in-place 输入回写须晚于其所有 CopyIn |
| Compute | ❌ 不改 | 跟主范式保持一致 |
| 跨核分核 / 模板分发 | ❌ 不改 | in-place 不改变切分与模板策略 |
| tiling 参数 | ❌ 不改 | 不新增 Stateful 专属字段 |
| Buffer 清单 / UB 预算 | ❌ 不改 | in-place 是 GM 层关系，UB buffer 规划跟主范式 |

### 文档书写风格

**不改的章节**:
```markdown
## 3 Compute
跟主范式保持一致。
```

**改的章节（叠加约束）**:
```markdown
## CopyOut
**主范式**: 数据搬出直接回写 GM。

**Stateful 约束**:
1. in-place 输入 {var/m/v} 的 CopyOut 须晚于其所有 CopyIn 完成
2. CopyOut 目标片上 buffer 与 CopyIn 源 buffer 物理独立
```

---

## 4 语言路由

本范式语言中立约束在 `generic/`；**DSL 适配层已建立，AscendC 适配层待补充**。语言由调用方显式提供，或读取规格的 `op.language`；缺失或未知时先报告输入缺口，不默认选语言。

| 开发语言 | 加载内容 | 入口 |
|------|------|------|
| `ascendc` | 通用知识层（适配层待补充） | [generic/index.md](generic/index.md) |
| `dsl` | 通用知识层 + DSL 适配层 | [adapters/dsl/index.md](adapters/dsl/index.md) |

> 通用约束以能力谓词表述（硬件能力边界、顺序约束），对语言中立；DSL 的存储层级命名、API 形态与能力真值见 [adapters/dsl/capability-mapping.md](adapters/dsl/capability-mapping.md)。DSL 不沿用 AscendC 的"单次二元操作需 3 块独立 buffer"禁令：寄存器域原位更新可用，但 `mem_copy` 的 src/dst 重叠未文档化；设计以适配层真值为准。

---

## 5 阅读确认清单

设计生成器完成阅读和设计后，逐项确认：

- [ ] 已完成场景判定：场景 A / 场景 B / 非 Stateful
- [ ] （场景 A）已确认 in-place 输入列表（spec 中与 output 共享 GM 地址的 input）
- [ ] （场景 A）CopyOut 顺序约束已写入 DESIGN.md CopyOut 章节
- [ ] （场景 A）片上 in-place 能力边界已按对应语言适配层声明；CopyIn/CopyOut 的 buffer 独立或复用约束已落地
- [ ] （场景 A）多核写回时机约束已说明
- [ ] （dsl）in-place 输出与输入同存储零拷贝绑定，未新增输出分配或复制
- [ ] （dsl）别名可见性方案已声明：单参数优先；双参数按区域化"全读 → 计算 → 写回"保底
- [ ] （dsl）每个 in-place 区域的读写同核归属已核对；跨核顺序不一致时有显式同步或重映射方案
- [ ] tiling 参数未新增 Stateful 专属字段
- [ ] 不改的章节已写"跟主范式保持一致"

---

## 6 跨场景参考

| 主题 | 文档 |
|------|------|
| 场景 A 标准约束（硬件边界、buffer 独立、顺序约束） | [generic/inplace-constraints.md](generic/inplace-constraints.md) |
| DSL 能力真值与别名可见性 | [adapters/dsl/capability-mapping.md](adapters/dsl/capability-mapping.md) |
| DSL Host 绑定与实现约束 | [adapters/dsl/implementation-guide.md](adapters/dsl/implementation-guide.md) |
| 主范式设计入口（按 op.paradigms 路由命中者） | 范式索引表 `routes.yaml` |
| 通用 Tiling 方法论（主范式未匹配时 fallback） | [../general-methodology.md](../general-methodology.md) |

> in-place 硬件边界的举证来源：broadcast 范式 Adam apply one assign 参考设计（内部仓 design 文档 §2.2 "RegBase 边界"、§2.6 "RegBase 无法做到同等的 in-place 覆写"；开源仓不随附，约束结论已收进 generic/inplace-constraints.md）。
