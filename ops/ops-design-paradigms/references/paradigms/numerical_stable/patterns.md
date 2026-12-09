# NumericalStable 范式入口（修饰范式）

> NumericalStable（数值稳定化）是**修饰范式**：不自带模板体系、数据流与 buffer 布局，不接管主范式流程；只向主范式的设计产出叠加数值稳定化增量——稳定化公式（T1~T6）、累加器精度、pass 结构与稳定化 buffer 开销。数据流、切分与 kernel 骨架仍由主范式决定。
>
> 典型挂载主范式：reduction 类（Softmax / LayerNorm / 归一化分母类）与逐元素类算子。
>
> 挂载步骤与知识检索见 [根索引](index.md)（`formula` / `buffer` / `kernel`）。

---

## 1 决策流程

```
输入: spec 的 formula + numerical_stability + dtype_policy

Step 1 — 技术识别（可多选）
  formula 含 exp/log/softmax/logsumexp？           → T1
  formula 含归一化分母 (rsqrt, x/‖x‖)？            → T2
  长轴求和 + fp16/bf16？                          → T3
  formula 含 E[x²]-E[x]² 或需均值+方差？          → T4
  exp/log/pow 有定义域/溢出风险？                 → T5
  单一公式跨值域有数值风险？                       → T6
  （T1~T6 技术原理与触发条件见
    [generic/stabilization-techniques.md](generic/stabilization-techniques.md)）

Step 2 — 场景归属
  T1 存在 → logdomain 场景（数据流见
            [generic/logdomain-flow.md](generic/logdomain-flow.md)）
  T2 存在 → normdenom 场景（数据流见
            [generic/normdenom-flow.md](generic/normdenom-flow.md)）
  仅 T5/T6 → 无独立场景，叠加主范式 Compute

Step 3 — 参数决策
  accumulator_dtype = fp32 if (T3 且 input∈{fp16,bf16})
  needs_welford = (T4 且 需方差 且 非纯均方)
  logsumexp_pass = online if 归约轴 > 片上缓存容量 else two_pass
  needs_dbuf = (所选实现额外分配独立 UB 槽保留 d=x-m)
  needs_expbuf = (所选实现额外分配独立 UB 槽物化 e=exp(d))
  归约结果/状态数 = 主范式的实际行、lane、分块布局（不是输入 tile_size）
```

**落地 T1~T6 前必读对应技术条目**（[generic/stabilization-techniques.md](generic/stabilization-techniques.md)），不得凭记忆自创稳定化公式或 eps 取值。

---

## 2 算子决策速查

| 算子 | 技术 | 场景 | needs_dbuf | needs_welford | 关键点 |
|------|------|------|-----------|--------------|--------|
| Softmax | T1+T3 | logdomain | false | - | 分母≥1，不需 eps |
| LogSoftmax | T1+T3 | logdomain | true | - | 需要 dBuf |
| SoftmaxGrad | T3 | logdomain | - | - | 复用 forward 的 y |
| LogSoftmaxGrad | T3 | logdomain | - | - | 需计算 exp(y) |
| LayerNorm | T2+T3+T4 | normdenom | - | true | Welford 或两遍 |
| RMSNorm | T2+T3 | normdenom | - | false | 单遍均方 |
| L2Normalize | T2+T3 | normdenom | - | false | max(norm, eps) |
| Log | T5 | NONE | - | - | log(max(x, eps)) |
| Sigmoid | T6 | NONE | - | - | 分段公式 |

> 表中算子名仅为语义角色举例；判定依据是 formula 与 dtype_policy，不是算子名。`needs_dbuf` 的示例值采用保留中间量的整 tile 驻留方案；复用或重算须重新确定物化计划。该方案 Softmax 的 e 同时用于求和与归一化，`needs_expbuf=true`；LogSoftmax 的 e 只用于求和，但若 Exp→ReduceSum 仍独立物化 e，同样取 true。

---

## 3 与主范式融合

NumericalStable 是修饰范式，与主范式共同声明：

```yaml
paradigms: [主范式, NumericalStable]   # 如 [Reduction, NumericalStable]
```

**默认主范式**：`op.paradigms` 只有 `NumericalStable` 一项时，按 `Elementwise` 处理。

> 该默认只是兜底。归约类算子（Softmax / LayerNorm 等）必须显式写出 `Reduction` /
> `ReductionComposite`——默认值不会替你补回漏标的归约轴，pass 结构和累加器精度都会跟着错。

### 3.1 修改清单（哪些步骤改、哪些不改）

| 主范式产出章节 | 修改 | 说明 |
|------|------|------|
| kernel 入口 / 数据搬入 / 数据搬出 / 地址偏移 | ❌ 不改 | 写"跟主范式保持一致" |
| 跨核分核 / 轴依赖 / 模板分发 | ❌ 不改 | 稳定化不改并行策略 |
| **Compute** | ✅ 改 | 叠加 T1~T6 公式 |
| **Buffer 清单** | ✅ 改 | 增加稳定化 buffer（m/s/d/mean/M2 等，见 generic 两份场景数据流） |
| **UB 预算** | ✅ 改 | 加入稳定化 buffer 开销（[generic/ub-budget.md](generic/ub-budget.md)） |
| **Pass 结构** | ✅ 改 | two_pass / online / Welford |
| **tiling 参数** | ⚠️ 可选 | 至多增加 eps 字段（具体语言落地见适配层） |

### 3.2 文档书写风格

**不改的章节**:

```markdown
## 3 CopyIn
跟主范式保持一致。
```

**改的章节（diff 风格）**:

```markdown
## 5 Compute
**主范式**: y = exp(x) / sum(exp(x))

**稳定化差异**:
1. [T1 max-shift] m = max(x)
2. [T1 LogSumExp] y = exp(x-m) / sum(exp(x-m))
3. [T3 fp32累加] sum 用 fp32 累加器

**新增 Buffer**: mBuf(fp32), sBuf(fp32)；expBuf 按实际独立物化计划计入，复用主范式槽时不重复计费
**Pass**: 从单遍改为 two_pass
```

---

## 4 语言路由

按开发语言选择适配层。语言由调用方显式提供，或读取规格的 `op.language`；缺失或未知时先报告输入缺口，不默认选语言。

| 开发语言 | 加载内容 | 入口 |
|------|------|------|
| `ascendc` | 通用知识层 + AscendC 适配层 | [adapters/ascendc/index.md](adapters/ascendc/index.md) |
| `dsl` | 通用知识层 + DSL 分段稳定化与示例 | [adapters/dsl/index.md](adapters/dsl/index.md)；当前提供 T6 Sigmoid，其他技术按主范式与实际能力另行落实 |

---

## 5 校验清单

- [ ] Compute 是否标注 T1~T6 应用点
- [ ] Buffer 清单是否含稳定化新增 buffer
- [ ] UB 预算是否含稳定化开销（[generic/ub-budget.md](generic/ub-budget.md)）
- [ ] `needs_dbuf` / `needs_expbuf` 是否与实际分配、复用或重算方案一致
- [ ] max/sum/mean/M2 是否按实际结果或状态数量、dtype 与物理对齐计费，而非统一按输入 `tile_size`
- [ ] Pass 结构是否说明遍数变化
- [ ] 稳定化分支是否编译期决定、不进入运行期分支 key（具体语言决策见适配层）
- [ ] 不改的章节是否写"跟主范式保持一致"
- [ ] eps 来源是否明确（禁止硬编码）
- [ ] 是否避免常见误区（Softmax 加 eps、RMSNorm 用 Welford 等，见 [generic/stabilization-techniques.md](generic/stabilization-techniques.md) 常见误区）

---

## 6 消费规则

1. **按需加载**：先读本文件完成技术识别与场景归属，再按 [根索引](index.md) 选取对应步骤的知识文档；单个子问题最多展开 5 个叶子文档。
2. **能力真值**：片上缓存容量、累加精度上限等以命中语言适配层的实际环境为准；存在版本差异时声明假设并给出验证义务。
3. **范式优先级**：本范式的专用知识优先于通用知识；与主范式对同一设计点的结论冲突时，以本范式指向的必读文件为准。
4. **不重写主范式**：稳定化增量以"修改清单 + diff 风格"叠加到主范式产出，不重复产出主范式已决定的数据流、切分与 kernel 骨架。
