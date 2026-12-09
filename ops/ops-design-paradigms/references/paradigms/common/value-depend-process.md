# 值依赖分析

> AscendC 注册式算子的跨范式摘要。值依赖的分析与档位选择见 [DynamicShape 契约模型](../dynamic_shape/generic/contract-model.md)，具体注册 API 见 [AscendC 契约落地](../dynamic_shape/adapters/ascendc/host-contract-apis.md)。

## 1 值依赖判定法则

**infershape 或 tiling 阶段需要读取输入张量的数值（含公共模板或框架代读）→ 为实际读值侧声明依赖。** 只读 shape/dtype，或仅 kernel 读取数值的输入，不因此成为 host 值依赖输入。

| 输入语义 | 是否值依赖 |
|---------|----------|
| 主数据张量 `x` | host 只读 shape/dtype 时不是；不按输入名或索引判定 |
| 轴号张量 `axes` / `dims` | host 读取轴值时是 |
| 标量参数张量（mean/var/scale） | 按 host 是否读其数值判定 |
| shape 描述张量（如 reshape 的 target_shape） | host 读取目标维长时是 |

## 2 三处契约声明与适用范围

输入定义的档位约束与两个执行阶段的依赖注册分别表达不同信息。**只有 infershape 与 tiling 都读取同一输入值时，三处都必须声明**；单侧读值按下表登记，不能要求两个阶段的依赖集合始终相同。

| 位置 | 声明 | 适用条件 |
|------|------|---------|
| `op_def.cpp` 输入定义 | `.ValueDepend(OPTIONAL/REQUIRED)` | 标记值依赖输入及其常量约束 |
| `IMPL_OP_INFERSHAPE` 注册块 | `.InputsDataDependency({idx})` | infershape 读取该输入值 |
| `IMPL_OP_OPTILING` 注册块 | `.TilingInputsDataDependency({idx})` | tiling 或其调用的公共逻辑读取该输入值 |

- `idx` 是 Input 链中从 0 开始的输入索引。
- `OPTIONAL` 允许常量或运行期张量；构图时值不可用，infershape 应按规格回退未知维，运行期再补齐。
- `REQUIRED` 限制输入必须是常量；**常量约束不替代读值侧的依赖注册**。
- 若 tiling 仅从已补齐的输出 shape 取得所需维长，且其公共模板也不读取该输入值，则不为该输入增加 tiling 依赖。依赖集合应覆盖该注册实现所有可能的读值分支。
- 依赖注册使框架按执行路径准备 host 数据；常量、已在 host 的输入及缓存复用会影响数据准备方式，不能把声明条数等同于 D2H 拷贝次数。

## 3 典型范式示例

Reduction 的 EuclideanNorm 样例中，infershape 读取 axes 推导输出 shape，tiling 再读取 axes 做归一化和合轴，因此保留三处声明：

| 位置 | axes（索引 1）的声明 |
|------|--------------------|
| 输入定义 | `this->Input("axes").ParamType(REQUIRED).ValueDepend(OPTIONAL)` |
| infershape 注册 | `.InputsDataDependency({1})` |
| tiling 注册 | `.TilingInputsDataDependency({1})` |

这张表说明双侧读值场景，不要求仅单侧读值的算子复制三处声明。

## 4 一致性约束

- 一致的是**声明与各阶段实际读值行为**：任一读值侧漏注册都可能无法获取数据；另一侧不读该输入值时不要求复制依赖集合。
- **空 tensor 不在 infershape 端短路**：output shape 自然带 0 维，由 tiling/kernel 端处理

## 5 接口依据

- [OpImplFunctions](https://www.hiascend.com/doc_center/source/en/CANNCommunityEdition/900/maintenref/basicdataapi/atlasopapi_07_00274.html)：分别定义 InferShape 与 Tiling 的输入值依赖。
- [TilingInputsDataDependency](https://www.hiascend.com/document/detail/en/canncommercial/850/API/basicdataapi/atlasopapi_07_00125.html)：标记 tiling 计算依赖的输入索引。
- [ValueDepend](https://asc.gitcode.com/api/Utils-API/prototype_register_management/OpParamDef/ValueDepend.html)：定义 OPTIONAL/REQUIRED 的输入常量约束；适用版本以当前工程 SDK 为准。
