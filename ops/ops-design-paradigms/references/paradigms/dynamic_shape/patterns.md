# DynamicShape 范式入口（修饰范式）

> DynamicShape 是**修饰范式**：算子的输出 shape 或 tiling 参数依赖输入张量的**数值**（而非 shape/dtype），即"动态 shape"。核心机制是**值依赖**——运行期（非常量）输入的数据在 device 上，不声明契约就在 host 侧（infershape/tiling）读它的值，拿到的是空指针或 device 地址，解引用直接崩溃。本范式不接管主范式流程：计算骨架、切分与 kernel 骨架仍由主范式决定，只接管值依赖的分析与 host 侧契约表示。
>
> 典型挂载主范式：任意主范式（轴/shape 描述类输入的算子，如 ReduceSum、Reshape、MirrorPad、Trilu）。
>
> 使用本文件回答两个问题：
> 1. **怎么分析**——某输入是不是值依赖、档位如何、哪侧读值（§1、§2）；
> 2. **怎么表示**——分析结论落到代码各层怎么写（generic 契约模型 + 命中语言适配层）。
>
> 挂载步骤与知识检索见 [根索引](index.md)（`infershape` / `tiling` / `kernel`）。

---

## 1 场景判定流程

```
给定: 算子规格（语义 + 输入输出表）

Step 1 — 值依赖输入识别:
  逐输入做"变值不变形"思想实验——固定该输入 shape/dtype、仅改其值:
    ├─ 输出 shape 会变，或 host 侧 tiling 决策会变（含 tiling 复用公共模板/框架代读
    │  消费的输入——算子代码看不到读值点也计入）→ 值依赖输入 → Step 2
    └─ 只有 kernel 计算结果变 → 普通数据张量，非值依赖 → 按主范式处理 → 结束

Step 2 — 常量强度判定（决定值依赖档位，按读值侧分两种情况）:
  infershape 读值（输出 shape 依赖该值）:
    值未知时输出 shape 能否回退未知维（-1/-2）、由运行期补齐？
      ├─ 能回退（paddings/axes/multiples 类）→ 档位 OPTIONAL + 常量判定回退分支
      └─ 不能（值未知则维数语义不成立/生态强制常量, 如 SliceV2 offsets/size）→ 档位 REQUIRED
  仅 tiling 读值（输出 shape 不依赖该值）:
    OPTIONAL 机械上总是可行（运行期值先搬到 host, tiling 拿真值出方案）
      ├─ 需支持运行期张量 → 档位 OPTIONAL + tiling 侧声明
      └─ 生态上恒为构图期常量、无需动态 → 可收紧为 REQUIRED:
         构图期要求常量, tiling 仍按实际读值注册依赖
  （档位语义与选择依据详见
    [generic/contract-model.md](generic/contract-model.md#3-optional-与-required-的确切语义)）

Step 3 — 声明侧别（哪侧读值就声明哪侧）:
  infershape 读值 → infershape 侧依赖声明（AscendC: .InputsDataDependency({idx})）
  tiling 读值     → tiling 侧依赖声明（AscendC: .TilingInputsDataDependency({idx})）
  两侧都读       → 两侧都声明
  注意: 输入档位与阶段注册是两层契约, REQUIRED 也不替代读值侧注册;
        数据由框架按执行路径准备, 不把注册条数换算成 D2H 次数
  tiling 需要的量若已体现在输出 shape 中,可实现为"tiling 读补齐后的输出 shape"
    （确认输出 shape 已由执行链补齐,且公共模板也不读该输入值）
    → 不为该输入增加 tiling 依赖; 与直读值路线二选一
  声明集合按"所有图可能读值的并集"取——注册块声明是静态的,无法按属性值分支最小化
    （如 SAME 模式只需 strides,仍按 {ksize,strides} 声明）
  注册形态: 需挂依赖必须用能链式返回注册类的直链注册宏（AscendC 细节见适配层）;
        Tiling 函数转发进公共模板时,声明仍挂算子自身注册块

Step 4 — 特殊子场景:
  值由公共框架代读(auto-tiling/compile_info 消费, 如 MaxPoolV2 的 ksize/strides)
    → 算子代码看不到读值点, 依赖声明同样不能省
  L2 aclnn 层宿主参数（aclIntArray/aclScalar）要喂给只吃 tensor 的 L0 kernel
    → 宿主值转张量（见 [adapters/ascendc/l2-host-value-bridge.md](adapters/ascendc/l2-host-value-bridge.md)）
  输出 shape 由 device 侧计算结果决定（Unique/NonZero 类）
    → 不走本范式（值依赖救不了执行后才存在的值），见
      [VariableOutput 范式（来源 PR）](https://gitcode.com/zhoulong50_hw/cannbot-skills/blob/418429554ad7362bd5167b65f169fa1d1b831dbe/ops/ops-design-paradigms/references/paradigms/variable_output/patterns.md)
```

**路径归属**：Step 1 判定为 YES 的输入走**路径 A（host 读 device 值，契约声明 + 读值落地）**；L2 宿主值下发走**路径 B（宿主值转张量）**。两者方向相反，经常在同一算子的不同层同时出现。

每个值依赖输入的分析结论汇总为四元组 `(输入名, 索引, 档位, 读值侧)`，代码表示由四元组唯一决定（见 [generic/value-dependency-analysis.md](generic/value-dependency-analysis.md#6-分析结论的四元组) 与适配层表示决策表）。

---

## 2 通用规则

**判定法则：infershape 或 tiling 阶段（含框架代读）要解引用该张量的数据值 → 必须值依赖。**
反之（只读 shape/dtype、仅 kernel 读值）→ 不需要。

| 输入语义 | 是否值依赖 | 档位 | 实例 |
|---------|----------|------|------|
| 主数据张量 `x` | ❌ | — | Add 的 x/y（host 只读其 shape） |
| 轴/维度描述 `axes`/`axis`/`dim` | ✅ | OPTIONAL | ReduceSum axes、Cumsum axis、GatherV2 axis、ReverseV2 axis |
| 目标 shape 描述张量 | ✅ | OPTIONAL | Reshape 的 shape、BroadcastTo 的 shape、Fill 的 dims、Expand 的 multiples |
| padding/切片窗口参数 | ✅ | OPTIONAL 或 REQUIRED | MirrorPad paddings(OPT)、SliceV2 offsets/size(REQ)、StridedSlice begin/end/strides |
| 数量/长度参数 | ✅ | OPTIONAL | OneHot depth、RepeatInterleave repeats、Bincount minlength |
| 标量权重（仅 tiling 读） | ✅ | OPTIONAL | AddR alpha/beta（浮点标量不用整型读值辅助函数，手写模板读） |
| mask/有效规模描述（仅 tiling 读） | ✅ | tiling-only | IndexPutV2 的 mask / indexed_sizes |
| 对角线/窗口偏移（仅 tiling 读） | ✅ | OPTIONAL 或 REQUIRED | Trilu k(OPT)、PasteSubImg 坐标(REQ) |

> 表中档位为该类输入的常见取值。**仅 tiling 读值**（输出 shape 不依赖该值）的输入，OPTIONAL 与 REQUIRED 均可行（前者支持运行期张量，后者限定为常量；两者均按实际读值侧注册），选择依据见 [generic/contract-model.md](generic/contract-model.md#3-optional-与-required-的确切语义)。

> 值依赖与输入序号无关。惯例上 input0 是主数据张量（host 永远不读它的值），小下标参数张量（input1/2/...）才是值依赖高发区——但判定依据始终是"host 侧是否读值"，不是下标（AvgPool3DGrad 的 orig_input_shape、StatelessUniform 的 shape 都在下标 0）。

---

## 3 与主范式融合

DynamicShape 是修饰范式，与主范式共同声明：

```yaml
paradigms: [主范式, DynamicShape]   # 如 [Reduction, DynamicShape]
```

### 修改清单（哪些步骤改、哪些不改）

| 主范式产出章节 | 修改 | 说明 |
|------|------|------|
| kernel 入口 / 数据搬入 / Compute / 数据搬出 | ❌ 不改 | 跟主范式保持一致；值依赖输入对 kernel 是普通 tensor |
| **图层输入定义（def）** | ✅ 改 | 值依赖输入追加档位声明；该参数必须是张量 Input 而非属性 |
| **infershape / tiling 侧注册声明** | ✅ 改 | 按读值侧补依赖声明 |
| **infershape 实现** | ✅ 改 | 读值推导 + 常量判定未知维回退分支（-1/-2） |
| **tiling 实现** | ✅ 改 | 取输入张量读值参与切分决策 |
| tiling 参数 / 分支 key | ⚠️ 可选 | 值参与的分支若影响切分策略，才新增 |

> 仅声明 `DynamicShape` 一项时**无默认主范式**，必须回 spec 确认计算主范式。

各层完整代码表示（AscendC）：[adapters/ascendc/host-contract-apis.md](adapters/ascendc/host-contract-apis.md)。

---

## 4 语言路由

按开发语言选择适配层。语言由调用方显式提供，或读取规格的 `op.language`；缺失或未知时先报告输入缺口，不默认选语言。

| 开发语言 | 加载内容 | 入口 |
|------|------|------|
| `ascendc` | 通用知识层 + AscendC 适配层 | [adapters/ascendc/index.md](adapters/ascendc/index.md) |
| `dsl` | 通用知识层 + DSL 值依赖边界与示例 | [adapters/dsl/index.md](adapters/dsl/index.md)；Eager 显式读值示例，不代替 GE/ACLNN 注册契约 |

---

## 5 校验清单

**分析阶段**：

- [ ] 逐输入完成"变值不变形"判定，结论记为四元组（输入名/索引/档位/读值侧）
- [ ] 仅 kernel 读值的输入没有被误判为值依赖
- [ ] tiling 读值侧结论明确了获取路线（直读值 / 读补齐后输出 shape），声明与路线一致
- [ ] 值由公共框架代读（auto-tiling/公共模板/compile_info 消费）的输入未漏判
- [ ] 值依赖参数建为张量 Input 而非属性（若允许运行期值）
- [ ] 可选输入的读值按"未提供 = 默认值语义"处理，不报错

**表示阶段**：

- [ ] 每个被 host 侧读值的输入都完成契约声明（def 档位声明 + 读值侧依赖声明）
- [ ] 声明侧别与读值行为精确对应（infershape 读/tiling 读/两侧都读），支持动态输入则读值侧齐全
- [ ] REQUIRED 档的输入确属"值未知则无法决策"或"生态恒常量"，且实际读值侧仍已注册依赖（常量约束不替代阶段注册）
- [ ] OPTIONAL 档 infershape 写了常量判定 → 未知维回退分支（-1 或 -2 按信息量取低，只有值依赖的维置 -1、能静态推出的维保留）
- [ ] 读值使用辅助 API（与工程环境一致的版本）或完整 dtype 分支（INT32/INT64 + default 报错）
- [ ] 未读值的输入未被顺手声明依赖（声明范围与实际消费一致，不按声明数推断同步次数）
- [ ] kernel 侧未引入任何值依赖特判
- [ ] L2 实现中所有宿主参数进 L0 前都过了宿主值转张量（见适配层路径 B）
- [ ] 空 tensor 路径：值依赖输入为空时 infershape 不崩溃，按 0 元素或报错语义处理

---

## 6 跨场景参考

| 主题 | 文档 |
|------|------|
| 值依赖分析方法（思想实验、四元组）、读值侧路线 | [generic/value-dependency-analysis.md](generic/value-dependency-analysis.md) |
| 数据驻留模型、失败根因、OPTIONAL/REQUIRED 语义、未知维回退 | [generic/contract-model.md](generic/contract-model.md) |
| 分阶段值依赖契约摘要（跨范式公共版） | [../common/value-depend-process.md](../common/value-depend-process.md) |
| Reduction 范式的值依赖应用示例（axes tensor，本范式的特例） | [../reduction/patterns.md](../reduction/patterns.md) |
| 输出 shape 依赖 device 计算结果（执行后才存在的值，本范式的边界外） | [VariableOutput 范式（来源 PR）](https://gitcode.com/zhoulong50_hw/cannbot-skills/blob/418429554ad7362bd5167b65f169fa1d1b831dbe/ops/ops-design-paradigms/references/paradigms/variable_output/patterns.md) |

---

## 7 消费规则

1. **按需加载**：先读本文件完成判定与档位/侧别决策，再按 [根索引](index.md) 选取对应步骤的知识文档；单个子问题最多展开 5 个叶子文档。
2. **自包含**：本范式是自包含知识——规格 + 本范式文档即可完成全部分析与代码表示，不需要也不应查阅算子库/存量实现（见 [generic/value-dependency-analysis.md](generic/value-dependency-analysis.md#7-自包含声明)）。
3. **能力真值**：读值辅助 API 的可用版本以命中语言适配层与当前工程头文件为准，两版同名 API 行为差异见适配层读值 API 汇总。
4. **范式优先级**：本范式的专用知识优先于通用知识；与主范式对同一设计点的结论冲突时，以本范式指向的必读文件为准。
