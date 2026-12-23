# VariableOutput 范式入口（修饰范式）

> VariableOutput 是**修饰范式**（必须与主范式结合）：输出的 shape 由 **device 侧计算结果**决定——非零个数、标签计数、去重个数——执行前不存在，host 侧任何机制都推不出来（输出**个数**则恒由属性/构图决定，列表形态见 §1 Step 0）。它不接管计算骨架（数据流/切分/buffer 仍由主范式决定），只接管 **shape 定形链路**：outshape 回传通道 + kernel 侧叠加的计数定形结构。相比 NumericalStable（只改 Compute 公式）和 DynamicShape（只改 host 契约），它是侵入最深的修饰——改 kernel 签名（yshape 形参）、改多核协调（计数 workspace + 前缀和）、加写出阶段（唯一核写 shape），但依然没有自己的模板体系。
>
> 典型挂载主范式：搬运/转换类（DynamicPartition）、掩码压缩选择类（MaskedSelectV3/NonZero）、去重类（Unique 系）等，主范式承担数据搬运/计算骨架。
>
> 机制全链路（四阶段生命周期、outshape 回传协议、kernel 计数骨架）见 [generic/outshape-contract.md](generic/outshape-contract.md) 与 [generic/counting-skeletons.md](generic/counting-skeletons.md)——**动手设计前必读 outshape-contract 的四阶段契约**。挂载步骤与知识检索见 [根索引](index.md)（`infershape` / `tiling` / `kernel`）。

> 术语：本文用“一类/二类/三类”描述输出 shape 的可知时点（一类=静态、二类=值依赖、三类=计算依赖），对应 CANN/GE 的一类/二类/三类算子；`aclnn` 的 `L2` 是接口层级，与本文分类无关。

---

## 1 场景判定流程

```
给定: 算子规格（输入输出 + 语义公式）

Step 0 — DYNAMIC 侧别快筛（仅当参数带 DYNAMIC 时）:
  DYNAMIC 在输入侧（列表输入，如 Pack/Concat 的 x）→ 与本范式无关，按主范式处理
  DYNAMIC 在输出侧 → 只说明"输出是列表"，继续 Step 1（列表 ≠ 本范式，Split 即反例）

Step 1 — 输出维长来源判定（逐输出 × 逐场景分支，取最高类别）:
  对每个输出的每个维长回答"由什么推出"（分支依赖的按最坏分支）:
    ├─ 全部输出 ≤ 一类（静态；输入 shape/dtype + 常量 attr，如 Add 广播）→ 普通算子，按主范式 → 结束
    ├─ 全部输出 ≤ 二类（值依赖；输入张量的值，且算子契约保证执行前 host 可读：档位 REQUIRED
    │    强制常量，或值依赖声明触发 device→host 同步）→ DynamicShape 值依赖范式 → 结束
    │    ⚠ "常量输入时 host 恰好能推出"只是退化分支，不改归类——契约允许运行期输入
    │      且未声明值依赖时，按最一般执行路径归三类（计算依赖；BroadcastGradientArgs 即此形态）
    └─ 存在三类（计算依赖；对输入数据的统计/计算结果，非零个数、标签计数、去重个数，
         执行完才知道）→ VariableOutput → Step 2
  值只影响上界的输入（max_output_size 类）：是否做值依赖收紧 range 是可选设计
  （收紧：StatelessRandomChoiceWithMask；不收紧取输入规模上界：SortedNMS max=N），不影响归属

Step 2 — 输出形态判定:
  输出个数是否运行期/属性驱动的列表（K 个）？
    ├─ 是（如 DynamicPartition 的 K=num_partitions 个 y[k]）
    │    → 输出声明 DependOnCompute + 列表形态（DYNAMIC）；
    │      图模式构图用动态输出创建接口，kernel 用 ListTensorDesc 取各输出
    ├─ 否（个数固定，仅维长未知，如 MaskedSelectV3/NonZero 单输出）
    │    → 输出声明 DependOnCompute + 单输出形态（REQUIRED）
    └─ 多固定输出且子集依赖计算（SparseSlice：y_indices/y_values 动态、y_shape 静态）
         → 依赖计算的输出逐个声明 DependOnCompute，静态输出正常 InferShape
           （Range 可全输出注册、静态份 min=max；kernel 侧静态输出槽位照写，见
             generic/outshape-contract.md 的 yshape 节）

Step 3 — infershape 注册风格:
  输出维数（rank）能否由输入（含 attr）推出？
    ├─ 能 → InferShape（未知维置 -1）+ InferShapeRange（min/max）
    │       （DynamicPartition / MaskedSelectV3 / NonZero /
    │         StatelessRandomChoiceWithMask 风格；列表输出同样适用）
    └─ 不能 → 仅 InferShapeRange，按各输出语义设置 range

Step 4 — kernel 定形策略:
  是否存在「shape 可提前知道」的退化分支？
    ├─ 有（如 DynamicPartition K=1 → dim0 恒 H）→ tiling 预填 shape，kernel 照抄
    │   （值依赖输入为编译期常量时也可 infershape 期定形，退化分支谱系见
    │     generic/counting-skeletons.md 退化与兜底分支）
    └─ 无 → kernel 计数定形，走两遍法/重复扫描/定序骨架
            （见 generic/counting-skeletons.md）
```

---

## 2 通用规则

**判定法则：输出某个维长 = 对输入数据值的统计量，必须执行计算才能揭晓 → VariableOutput。**

一个输出维长，按"何时能知道"分三个类别：

| 类别 | 信息可用时刻 | 定形机制 | 实例 |
|------|------------|---------|------|
| 一类（静态） | InferShape 阶段（launch 前；静态 shape 可更早在构图/编译期确定） | InferShape 直接算 | Add、Concat |
| 二类（值依赖） | 执行前（输入值 host 可读） | 值依赖 + 同步拷贝后读值 | Reshape、MirrorPad |
| 三类（计算依赖） | **执行后（计算产物）** | kernel 计数 + outshape 回传 | NonZero、DynamicPartition |

VariableOutput 就是三类（计算依赖）：维长是**对输入数据的统计量**，数据不跑完不存在。判定时问一句："给我输入的完整 shape/dtype/attr，不看数据本身，能否算出输出 shape？"能 → 不是本范式；不能、必须数数据 → 是。

| 维长来源 | 范式归属 | 实例 |
|---------|---------|------|
| 输入 shape/dtype + attr | 普通（主范式） | Add、Concat、Pack（DYNAMIC 在输入侧，输出 shape 纯计算）、ReduceSum |
| 输入张量的值（契约保证执行前 host 可读） | DynamicShape（值依赖） | Reshape、MirrorPad、Slice |
| 计算结果（执行后才存在） | **VariableOutput（本范式）** | NonZero、MaskedSelectV3、DynamicPartition |
| 输出个数动态但每个 shape 已知 | **非** VariableOutput（仅列表输出） | Split、IdentityN、ShapeN |

**两条裁决规则**（多输出/多分支/双模算子按此归档）：

- **逐输出、逐分支取最高类别**：多输出算子对每个输出独立回答"维长何时可知"（场景分支依赖的按最坏分支，如 GroupedMatmul 不同 group_type 分支的 M 维来源不同），取最高类别——只要有一个输出是三类，算子整体进本范式；全部 ≤ 二类则整体排除。
- **按最一般执行路径归类**："host 可读"指**算子契约保证**（档位 REQUIRED 强制常量，或值依赖声明触发运行期同步）。常量输入时 host 恰好能推出精确 shape，只是**退化分支**——契约允许运行期输入且未声明值依赖时，按运行期路径（值只在 device）归三类（计算依赖）（BroadcastGradientArgs：常量分支 infershape 直接读值算出 y 长度，非常量走 kernel 计数写 outshape，整体按三类归本范式）。

**两个高频混淆点**：

- **DYNAMIC_OUTPUT ≠ VariableOutput**（前者只说明输出是列表，个数由属性/构图决定，shape 可在 host 侧定形（编译期，或值依赖时执行前 host 读值）——"已知"含一类纯计算与二类值依赖 host 推出两种，皆非三类即排除——GroupedMatmul 的 y[g] 靠 host 读 group_list 值定形，属二类列表输出，仍是反例）。`OutputShapeDependOnCompute` 才是本范式在输出声明上的标识（两者独立、可组合）。
- **值依赖救不了 VariableOutput**（值依赖是执行**前** host 读输入，本范式信息执行**后**才产生；方向相反、时机相反）。值依赖与本范式可组合：输出维长既依赖输入值上界又依赖计算，或算子兼有值依赖输入（StatelessRandomChoiceWithMask 的 count）。

---

## 3 变长信息的三条去向（设计选型）

"输出 shape / 有效长度依赖输入"的语义，有三种合法消化路线。**设计新算子时主动选型**，判定既有算子时看它实际选了哪条：

| 路线 | 机制 | 输出 shape | 下游如何拿到有效长度 | 实例 |
|------|------|-----------|-------------------|------|
| A 值依赖（二类） | 声明值依赖 + 同步拷贝，host 推导 | host 期精确已知 | 框架 shape 传播 | Reshape、MirrorPad |
| B outshape 回传（三类，本范式） | kernel 计数 + 执行后回传 | 按 [min,max] 预分配，执行后刷新 | 框架 shape 传播 | NonZero、DynamicPartition |
| C max-size + count 值输出 | 按最坏情况静态分配，计数进输出**值** | 编译期静态（= 上界） | 下游读 count 值自行切片 | NonZeroWithValue |

选型判据：

- 下游/生态需要框架级 shape 传播（图编排、shape 校验依赖真实 shape）→ A 或 B；shape 信息在**输入值**中且可接受同步 → A；信息是**计算产物**或要免同步 → B。
- 最坏情况内存可控（numel 级上界可接受）且下游是"读 count 切片"风格（PyTorch 生态常见）→ C，换来整条 outshape 链路的免除。
- 同名输出可走不同路线：UniqueDim 的 count 走 B（shape 承载，输出维长即计数）、NonZeroWithValue 的 count 走 C（静态 [1]，值承载）——**路线选择不改变语义，只改变契约**。选了 C 的算子输出 shape 静态可推、不属于本范式；其 kernel 仍可借用两遍法，但用途是**数据定位**（向 max-size 缓冲 scatter）而非 shape 定形，勿混淆。

---

## 4 与其他范式的关系

- **主范式**：VariableOutput 算子的数据搬运/计算骨架仍由主范式决定（DynamicPartition 的搬运属搬运/转换类；MaskedSelectV3 的掩码压缩选择属 MaskPredicate 补充范式）。本范式只接管"shape 定形链路"。
- **DynamicShape（值依赖）**：分界见 §2 判定法则表与"三条去向"；组合场景两侧声明都要做，两种已证实组合形态——
  1. 值依赖输入参与 range **上界推导**（StatelessRandomChoiceWithMask 的 count：max = max(shapeSize, count)）
  2. 值依赖输入在 **tiling 期被消费**、预填辅助数据并**决定退化分支**（SparseSlice 的 shape/start/size：读值预填切片边界，空盒判空走空输出模板——"tiling 期定形"的提前知道来源恰是值依赖输入）
- 修改清单（哪些步骤改、哪些不改）：输出声明 / infershape / tiling（workspace）/ kernel（yshape + 计数）四处 ✅ 改；Compute 语义部分 ❌ 不改（跟主范式）。

---

## 5 语言路由

按开发语言选择适配层。语言由调用方显式提供，或读取规格的 `op.language`；缺失或未知时先报告输入缺口，不默认选语言。

| 开发语言 | 加载内容 | 入口 |
|------|------|------|
| `ascendc` | 通用知识层 + AscendC 适配层 | [adapters/ascendc/index.md](adapters/ascendc/index.md) |
| `dsl` | 待补充 | DSL 适配层暂缺：报告输入缺口，不默认选语言、不套用其他语言适配层 |

---

## 6 校验清单

**判定为"是"（本范式）时**：

- [ ] 输出依赖计算的声明已做（输出参数必备；IMPL 注册侧声明可选，见 [generic/outshape-contract.md](generic/outshape-contract.md#op-def)）
- [ ] infershape 注册了 range（min/max），且 max 是"可能的最大维长"的真实上界（含 -1 传染处理）
- [ ] 输出维数可推出时（含 attr）InferShape 把未知维置 -1（不是随便给个值）
- [ ] tiling 不读输出 shape；多核时 user workspace 已含跨核计数缓冲（单核速决则不留死预留）；outshape 的 workspace 槽位数及槽大小按实际 ABI 和工作区需求对齐（无其他需求时保留 1 个大小为 0 的槽；有用户/系统 workspace 时写入实际所需总大小）
- [ ] kernel 签名含 yshape 形参（紧跟输出、workspace 之前）；计数缓冲从用户 workspace 起用
- [ ] yshape 写出编码：逐输出槽核对 `word[0]` 的 dimNum，以及该槽是否按 uint64 写 rank 字段（置 B64_FLAG）；同一槽跨执行分支保持一致。复用存量写法时必须同时匹配 dtype、输出语义、槽位和分支；word 数/填充值按所选布局保持一致（见 [adapters/ascendc/kernel-impl.md](adapters/ascendc/kernel-impl.md#2-编码写法与存量分歧)）
- [ ] 只有唯一核（惯例末核，或指定核）写 yshape，无写冲突
- [ ] kernel 写出的 shape 与 infershape 的静态结论不矛盾（含各退化分支：哑输出、空输入的 rank；双模算子常量分支 host 推导值 = kernel 计数值）
- [ ] 退化分支（K=1、空输入、标量）各自写全 shape；空输入可选"按语义写空输出 shape（依赖计算的动态维为 0，静态维保持真实值）"或"tiling 拒空"两种策略之一，全算子一致（混合输出形态下静态输出照常写真实 shape）
- [ ] 每个输出的全部运行期真实维长均分别满足对应维的 `min ≤ dim_i ≤ max`（包括动态维不在 `dim0` 的情形，协议一致性，测试必测）
- [ ] 多核写同一输出的偏移互不重叠（前缀和正确性，用可手算用例验证）

**判定为"否"时（反向核验）**：

- [ ] 语义含统计量/有效长度 → 确认变长信息有静态化载体（路线 C：max-size 上界 + count/有效长度值输出；或路线 A：值依赖 host 推导），不是"漏建 outshape 通道"的缺陷
- [ ] 输出声明与 kernel 形参**互相一致**：声明了依赖计算则 kernel 必有 shapeout 形参，反之亦然（一侧有一侧无 = 缺陷信号）
- [ ] 下游消费方式与所选路线匹配（值承载时下游读 count 切片，非框架 shape 传播）
- [ ] DYNAMIC 参数的侧别（输入/输出）已核对，未把列表形态当范式证据；动态能力 flag 未被当作范式标识

---

## 7 跨场景参考

| 主题 | 文档 |
|------|------|
| 通用知识层索引（契约与计数骨架叶子文档） | [generic/index.md](generic/index.md) |
| 四阶段契约、outshape 协议、常见误区 | [generic/outshape-contract.md](generic/outshape-contract.md) |
| 计数定形骨架（两遍法/重复扫描/定序/退化分支/测试要点） | [generic/counting-skeletons.md](generic/counting-skeletons.md) |
| 范式自包含声明（算子名与案例库仅为举证，分析不依赖检索库上实现） | [generic/outshape-contract.md](generic/outshape-contract.md#自包含声明) |
| 值依赖范式（执行前 host 读输入值的场景） | DynamicShape（独立范式） |
| 值依赖三处契约摘要 | [../common/value-depend-process.md](../common/value-depend-process.md) |

---

## 8 消费规则

1. **按需加载**：先读本文件完成判定与选型，再按 [根索引](index.md) 选取对应步骤的知识文档；单个子问题最多展开 5 个叶子文档。
2. **自包含**：本范式是自包含知识——算子规格 + 本范式文档即可完成场景判定与四阶段全链路设计，不依赖、也不应查阅任何算子库/存量实现；案例库（[adapters/ascendc/cases.md](adapters/ascendc/cases.md)）与文中算子名仅作**形态举证**，不是需要打开的"参考实现"。
3. **能力真值**：框架对编码写法的解析差异等未查实项，以适配层标注的适用边界处理，并在产出中声明假设；不得把“存量有多种写法”解释为“这些写法可跨输出语义、跨槽位任意互换”。
4. **范式优先级**：本范式的专用知识优先于通用知识；与主范式对同一设计点的结论冲突时，以本范式指向的必读文件为准。
