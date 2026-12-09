# 值依赖契约模型

> 回答"为什么"与"怎么表示（概念层）"：值依赖机制的数据驻留模型、不声明契约的失败根因、OPTIONAL/REQUIRED 确切语义、未知维回退与运行期补齐、各层代码表示总览。分析方法见 [value-dependency-analysis.md](value-dependency-analysis.md)；具体语言的声明 API 与代码模板见 [../adapters/ascendc/host-contract-apis.md](../adapters/ascendc/host-contract-apis.md)。

---

## 1 数据驻留模型

| 张量类别 | 数据位置 | host 侧何时可读 |
|---------|---------|----------------|
| 图编译期常量（const tensor） | host 常量区 | 通过已注册的读值契约由框架提供；数据在 host 不代表可省去阶段注册 |
| 运行期张量（非常量） | device 内存或调用方提供的 host 数据 | 按实际读值侧声明依赖，由框架准备 host 可读数据；可能涉及 device→host 拷贝 |
| 主数据张量 input0 | device | 永远不读它的值（host 只读 shape/dtype） |

- infershape / tiling 跑在 **host**；算子数据跑在 **device**。框架默认只把 shape/dtype 传给 infershape/tiling，**不**传数据。
- "input0 不需要值依赖"的本质：input0 按惯例是主数据张量，host 侧逻辑从不解引用它的值。值依赖的判定依据是"host 是否读值"，与输入下标无关（AvgPool3DGrad 的 orig_input_shape 就在下标 0，StatelessUniform 的 shape 参数也在下标 0）。

## 2 失败根因

| 场景 | 未声明依赖时读值 | 症状 |
|------|----------------|------|
| 注册式算子（infershape/tiling 经注册块挂接，新写算子一律此路径） | 取输入张量接口返回的数据地址为 **nullptr**（框架接口注释明文） | 判空缺失时空指针解引用崩溃；判空走错分支 |

症状的共同根因：**host 侧访问了不在 host 的数据**。修复方式不是加判空兜底，而是补全值依赖契约（见 §5 的作用域边界）。另有历史构图路径（未声明读值可能直接解引用 device 地址段错误）——仅作机制解读，新写算子不涉及；同理，host 侧实现中解引用 device 地址（如 L2 读取 device tensor 值）也没有通用机制支持，需要 device 值时应把逻辑下沉到 infershape/tiling（值依赖）或拆成两个阶段。

## 3 OPTIONAL 与 REQUIRED 的确切语义

**分层事实（先记住这条，再谈契约）**：

- **输入档位与阶段注册是两层契约**：档位约束输入是否必须为常量；阶段注册告诉框架 infershape/tiling 消费哪些输入值。即使值已在 host，读值侧仍应注册依赖，不能从常量驻留位置推导出免注册规则。
- **数据准备与拷贝次数**：依赖注册用于向相应执行阶段提供数据；是否发生 D2H、是否复用已准备的数据，取决于运行时路径。声明数量不能直接换算为同步拷贝次数。

| 档位 | 图层语义 | 配套要求 |
|------|---------|---------|
| OPTIONAL | 该输入可以是图编译期常量，**也可以是运行期张量**。运行期场景由框架在 host 侧推导执行前准备可读数据 | 实际读值侧必须声明依赖（否则非常量路径拿不到数据）；infershape 必须写常量判定非常量回退分支 |
| REQUIRED | **强制该输入为常量**；非常量输入在相应构图/支持性检查路径报错 | 实际读值侧仍注册依赖；已取得常量数据后直接读值，无需非常量回退分支 |

选择依据按读值侧分两种情况：

- **infershape 读值**（输出 shape 依赖该值）：值未知时输出能否先回退未知维（-1/-2）等运行期补齐——能则 OPTIONAL（MirrorPad paddings、ReduceSum axes、Reshape shape）；不能（值未知则连输出维数语义都不成立，或生态强制常量）则 REQUIRED（SliceV2 offsets/size、Col2im output_size）
- **仅 tiling 读值**（输出 shape 不依赖该值）：需要支持运行期张量时选 OPTIONAL，并注册 tiling 依赖；规格限定为构图期常量时可选 REQUIRED，但仍注册实际读值侧。取舍依据是当前算子规格对动态输入的要求，不能为了省注册而收紧档位。

**新写算子的建议**：即使当前图里该输入恒为常量，只要语义上允许动态输入，就按 OPTIONAL + 读值侧依赖声明齐全（动态 shape 是主线场景）。

## 4 未知维回退与运行期补齐

OPTIONAL 档位的完整执行链：

```
编译期 infershape: 输入非常量 → 输出回退未知维，运行期补齐
                   输入是常量 → 直接读值推 shape
运行期:           框架把声明了依赖的输入拷到 host → 重跑 infershape（拿到真值，补齐未知维）→ 跑 tiling
```

**两种回退档位（按信息量取低者）**：

| 回退 | 语义 | 适用 |
|------|-----|------|
| 未知维长（-1） | 维数已知、各维长度未知 | MirrorPad paddings 非常量 |
| 未知维数（-2，shape=[-2]） | 连输出是几维都不知道 | RepeatInterleave repeats 非常量（重复后输出 rank 依赖 repeats 元素个数） |

- infershape 里输入 shape 含 -1 的维要**传染**给输出（MirrorPad 的写法：输入维未知 → 输出维未知），不能拿 -1 参与算术。
- 输入连 rank 都未知时输出直接置 -2，不做任何读值推导。若输出维数与输入**解耦**（如 CropAndResize 输出恒 4 维、不随 x 的 rank 变），可回退"未知维长"保留 rank 信息（按信息量取低者）；两种写法均可，保守传染 -2 也正确。
- 回退粒度按信息量取低者：**只有值依赖的维置 -1，能静态推出的维保留**（部分维 -1）。如 UnsortedSegmentSum 仅第 0 维依赖 num_segments 值（其余维传染 x）、MaxPoolV2 仅 H/W 两维依赖 ksize/strides 值（N/C 保留）——不要把已知维也抹掉。
- tiling 阶段由框架按依赖注册准备 host 可读输入，读取前仍检查 tensor、数据指针与 dtype；tiling 需要的输出维长也可从 tiling 上下文的输出 shape（含运行时 shape）获取（[value-dependency-analysis.md §3](value-dependency-analysis.md#3-读值侧的确定与两条获取路线) 路线二）。

## 5 代码表示总览

设分析结论为：输入 `p_x`（索引 `i`，档位 OPT/REQ，读值侧 S）。它在算子各层的概念表示：

| 层 | 是否改 | 表示 |
|----|--------|------|
| 图层输入定义（def 层） | ✅ | 张量 Input + 值依赖档位声明（OPTIONAL/REQUIRED） |
| infershape 侧注册声明（infershape ∈ S） | ✅ | 按索引声明 infershape 依赖 |
| tiling 侧注册声明（tiling ∈ S） | ✅ | 按索引声明 tiling 依赖 |
| infershape 实现（infershape ∈ S） | ✅ | 取输入张量 + 常量判定分支 + 未知维回退 |
| tiling 实现（tiling ∈ S） | ✅ | 取输入张量读值，参与切分决策 |
| **kernel** | ❌ **不改** | 对 kernel 而言它就是普通 tensor 输入，照常从 global memory 读 |
| L2/aclnn（若该参数在 L2 是宿主类型） | ✅ | 进 L0 前宿主值转张量（AscendC 见 [../adapters/ascendc/l2-host-value-bridge.md](../adapters/ascendc/l2-host-value-bridge.md)） |
| 算子核心配置（按需） | ⚠️ | OPTIONAL + (-1/-2) 回退时开动态 shape/动态 rank 能力开关（AscendC 见适配层） |

**表示决策表（四元组 → 代码动作）**：

| 分析结论 | 代码动作 |
|---------|---------|
| infershape 读值 | def 档位声明 + infershape 侧依赖声明 + 常量判定回退实现 |
| tiling 读值（直读值路线） | def 档位声明 + tiling 侧依赖声明 + tiling 读值实现 |
| tiling 读输出 shape 路线 | tiling 侧**不声明**、不解引用输入值；量从输出 shape 取（[value-dependency-analysis.md §3](value-dependency-analysis.md#3-读值侧的确定与两条获取路线) 路线二） |
| 两侧读值 | 两侧注册块都声明，两侧实现都读 |
| 仅 kernel 读值 | 无值依赖表示，按主范式处理 |
| REQUIRED 档 | def 档位声明 REQUIRED + 实际读值侧依赖注册；取得常量数据后直接读值，无需非常量回退分支 |
| 值依赖输入同时是可选输入 | 读值用"取可选输入张量"接口，未提供（空返回）→ 按默认值语义处理（不得当错误）；依赖声明照常按索引挂 |
| L2 宿主参数 | L2 实现内转张量后再进 L0 |

具体语言的声明 API、注册形态约束与代码模板见 [../adapters/ascendc/host-contract-apis.md](../adapters/ascendc/host-contract-apis.md)。

## 6 常见误区

1. **按输入下标判值依赖**——判定依据是"host 是否解引用其值"（[value-dependency-analysis.md](value-dependency-analysis.md)），input0 惯例上只是恰好不需要。
2. **因常量已在 host 而省略阶段注册**——数据驻留与阶段注册不同；输入约束、实际读值侧和读取实现必须配套。
3. **漏写常量判定回退分支**——OPTIONAL 档位编译期 infershape 就可能拿到非常量张量，无回退分支直接构造失败。
4. **-1 参与算术**——输入 shape 含 -1 时 `x + pad` 产出非法维长，未知维只能传染不能计算。
5. **host 侧实现读 device 数据**——依赖声明机制是"执行前把值搬到 host"；host 实现阶段解引用 device 地址没有通用机制，需要 device 值就下沉到 infershape/tiling。
6. **把声明数当成拷贝次数**——依赖集合按实际读值行为确定；D2H 的次数和代价由框架调度、数据驻留及实测决定。
7. **值依赖输入只支持单一整数 dtype**——INT32/INT64 两档都要支持，读失败就走报错或回退，不要硬转。
8. **框架代读值漏声明**——tiling 复用公共 tiling 模板 / auto-tiling 时，值由框架代码消费，算子代码里看不到读值点，但依赖声明仍必须由算子注册块承担。
9. **把 kernel 读值当值依赖**——只有 kernel（device 侧）消费数值的输入不是值依赖，kernel 侧也不需要任何值依赖表示。
10. **把 REQUIRED 当成免注册依据**——REQUIRED 限制输入为常量，不替代读值侧的依赖注册。
11. **对未提供的可选输入按错误处理**——可选输入未提供时取到空返回，应按默认值语义继续，不是构造失败。
12. **拿不准时去找类似算子的实现来仿写**——判定拿不准应回到 [value-dependency-analysis.md](value-dependency-analysis.md) 思想实验与 §3 选择依据重新推导；本范式自包含，不依赖库上实现（[value-dependency-analysis.md §7](value-dependency-analysis.md#7-自包含声明)）。

> 读值辅助 API 的版本差异（同名两版行为不同）等 API 级误区见 [../adapters/ascendc/host-contract-apis.md](../adapters/ascendc/host-contract-apis.md) 读值 API 汇总。
