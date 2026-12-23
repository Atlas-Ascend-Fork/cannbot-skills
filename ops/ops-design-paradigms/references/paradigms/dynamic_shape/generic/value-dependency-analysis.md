# 值依赖分析方法

> 回答"怎么分析"：给定算子规格（语义 + 输入输出表），如何判定哪些输入是值依赖、读值侧在哪、档位如何。机制原理与档位语义见 [contract-model.md](contract-model.md)；范式入口见 [../patterns.md](../patterns.md)。

---

## 1 值依赖判定问题

对每个输入回答一个问题——*host 侧（infershape / tiling / 框架公共 tiling 逻辑）是否需要读取该输入的**数值**（而不止 shape/dtype）？* 是 → 值依赖输入；否 → 非值依赖。

## 2 变值不变形思想实验

固定该输入的 shape/dtype 不变，仅改变它的元素值，问：

| 问题 | 变化点 | 是 → |
|------|--------|------|
| 输出的 **shape**（维数/维长）会变吗？ | 推 shape 的量 | 值依赖（infershape 读值） |
| host 侧**切分/分支决策**会变吗？（tiling 参数、有效计算量、mask 窗口） | 推 tiling 的量 | 值依赖（tiling 读值） |
| 只有 kernel 的**计算结果**会变吗？ | 逐元素数据 | **非**值依赖（普通数据张量） |

前两问任一为"是"即值依赖。示例：

- `MirrorPad(x, paddings)`：paddings 的值决定输出各维长度 → infershape+tiling 都读 → 值依赖
- `Trilu(x, k, upper)`：k 的值决定三角带位置 → tiling 按三角带定有效数据量 → tiling 读 → 值依赖
- `Add(x, y)`：x/y 的值只改输出元素值，输出 shape 与切分不变 → 非值依赖

## 3 读值侧的确定与两条获取路线

tiling 需要的量有两条获取路线，属**设计选择**，两条都正确：

- **路线一（直读值）**：tiling 直接读取该输入的值，或 tiling 复用公共 tiling 模板 / auto-tiling（值由框架代码消费，算子代码看不到读值点也计入）→ tiling 是读值侧，须声明
- **路线二（读输出 shape）**：该量已体现在输出 shape 中 → 运行期执行链（值搬到 host → 重跑 infershape 补齐 -1 → 跑 tiling，见 [contract-model.md](contract-model.md#4-未知维回退与运行期补齐)）保证 tiling 执行时从 tiling 上下文取到的输出 shape 已含运行时真值 → tiling **不是**读值侧，不为该输入增加 tiling 依赖（公共模板也不读值时成立，不据此推断 D2H 次数）

**路线按输入逐个选择**：同一算子的多个值依赖输入可以各走各的路线——体现在输出 shape 中的量走路线二，不在输出 shape 中的量走路线一（如切片语义的算子：size/目标 shape 的值即输出各维长 → 路线二；offsets/begin 只决定源窗口位置、不在输出 shape → 路线一，tiling 侧只声明后者）。

同名算子在不同工程里可能选不同路线（Reshape 选 infershape-only，MirrorPad 选双侧），判定时以当前规格/设计意图为准；无论选哪条，**声明集合必须与实际读值集合一致**。

## 4 参数角色分类

快速佐证，**不能替代思想实验**：

| 角色 | 典型名 | 值依赖倾向 |
|------|--------|-----------|
| 数据张量（kernel 逐元素消费） | x、weight、grad | ❌ |
| 轴/维度描述 | axis、axes、dim | ✅ |
| 目标 shape/大小描述 | shape、size、dims、crop_size、output_shape | ✅ |
| 窗口/padding/切片参数 | paddings、ksize、strides、begin/end、offsets | ✅ |
| 数量/长度参数 | depth、num_segments、repeats、minlength | ✅ |
| 只被 kernel 消费的控制量 | mask（kernel 内判断）、epsilon | 视 host 是否读：一般 ❌ |
| mask/权重被 tiling 消费 | mask（tiling 定有效行数）、alpha/beta | ✅ |

## 5 属性与张量输入的表示决策

分析阶段就要定：该参数在语义上是否**允许是运行期张量**？

- 允许 → 必须建为算子的**张量 Input** + 值依赖契约（属性是编译期常量，接不住运行期值）
- 恒为编译期常量且框架生态要求属性形态 → 可建为属性，但若算子接口已是张量形态，仍按张量输入 + REQUIRED 档表示，保持接口统一（SliceV2 的 offsets/size 即此取向）

## 6 分析结论的四元组

每个值依赖输入的分析结论记为一个四元组，后续表示完全由它决定：

```
(输入名, 输入索引, 档位 OPTIONAL/REQUIRED, 读值侧 {infershape, tiling, 两侧})
```

档位判定见 [contract-model.md §3](contract-model.md#3-optional-与-required-的确切语义)：infershape 读值的看"输出能否回退 -1/-2"；仅 tiling 读值的看"参数是否需要支持运行期张量"（不需要则可收紧 REQUIRED）。

四元组到各层代码动作的映射：概念层见 [contract-model.md §5](contract-model.md#5-代码表示总览)；具体语言（AscendC）的表示决策表与代码模板见 [../adapters/ascendc/host-contract-apis.md](../adapters/ascendc/host-contract-apis.md)。

## 7 自包含声明

- 本范式是**自包含知识**：给定算子规格（语义 + 输入输出表）+ 本范式文档，即可完成全部值依赖分析与代码表示。**不需要、也不应该去查阅算子库或任何存量实现**——分析依据是规格语义（§2 思想实验）与 [contract-model.md](contract-model.md) 的机制规则，不是"别人怎么写的"。
- 文中出现的算子名（MirrorPad、Trilu、Reshape 等）仅作为**语义角色与取向的举例**，不是"参考实现"；禁止据此到库上检索、对照或抄写其代码。
- 若分析中对某输入的判定拿不准，回到 §2 思想实验与 [contract-model.md §3](contract-model.md#3-optional-与-required-的确切语义) 选择依据重新推导，而不是找类似算子的实现来仿写。
