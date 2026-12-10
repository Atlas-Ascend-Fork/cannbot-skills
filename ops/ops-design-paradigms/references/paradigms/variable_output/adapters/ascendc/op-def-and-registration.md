# 输出声明与注册（AscendC）

> 契约依据：[../../generic/outshape-contract.md](../../generic/outshape-contract.md) 的 op-def 与 range 节；本文只写 AscendC 代码形态。范式入口见 [../../patterns.md](../../patterns.md)。

---

## 1 op_def 输出声明代码

```cpp
// dynamic_partition_def.cpp
this->Output("y")
    .OutputShapeDependOnCompute()   // 标识：shape 由计算决定（OpParamDef API）
    .ParamType(DYNAMIC)             // 列表输出（可选，与上者独立）
    .DataType(xDType)...;
OpAICoreConfig aicoreConfig;
aicoreConfig.DynamicCompileStaticFlag(true)
    .DynamicRankSupportFlag(true)
    .DynamicShapeSupportFlag(true);  // 动态 shape 能力必须开
```

- `OutputShapeDependOnCompute()` 声明在 `register/op_def.h` 的 **OpParamDef**（输出参数链）上，不是 IMPL 注册块。
- 单输出算子（MaskedSelectV3、NonZero）配 `.ParamType(REQUIRED)`；列表输出（DynamicPartition）配 `.ParamType(DYNAMIC)`（等价旧 IR 的 `.DYNAMIC_OUTPUT(y, ...)`）。
- 老构图接口（op_graph proto）对应写法：`.DYNAMIC_OUTPUT(y, ...)` + attr。
- 动态能力 flag 是**能力开关，不是范式标识**：`DynamicShapeSupportFlag` 服务 -1 维编排（本范式通常必备）；`DynamicRankSupportFlag`（-2）与 `DynamicCompileStaticFlag` 按是否支持未知 rank/动静态编译选取。非本范式的算子也可全开（GroupedMatmul、NonZeroWithValue 实证）——范式标识只有 `OutputShapeDependOnCompute`。

## 2 infershape 注册风格与 IMPL 侧声明

| 风格 | 注册 | 适用 | 实例 |
|------|------|------|------|
| A：仅 Range | `IMPL_OP_INFERSHAPE(Op).InferShapeRange(F)` | rank 也推不出 | — |
| B：-1 + Range | `IMPL_OP_INFERSHAPE(Op).InferShape(F).InferShapeRange(F2)` | rank 可由输入（含 attr）推出（包括列表输出），仅维长未知 | DynamicPartition、MaskedSelectV3、NonZero、UniqueDim、UniqueConsecutive、StatelessRandomChoiceWithMask |

风格 B 的 InferShape：未知维一律 `-1`，不得给猜测值；rank 已知的维照常填（NonZero 的 `[dim, -1]` / `[-1, dim]` 随 transpose 变化）。

**第二处注册位（可选）**：IMPL 注册侧可声明 `.OutputShapeDependOnCompute({输出索引...})`（`register/op_impl_registry.h` 的 OpImplRegisterV2 API）。当前已核实的写法为：UniqueDim/UniqueConsecutive 在 `IMPL_OP_INFERSHAPE` 侧声明 `{0,1,2}`；DynamicPartition 在 `IMPL_OP_INFERSHAPE` 侧声明 `{0}`；NonZero 在 `IMPL_OP` 侧声明 `{0}`；MaskedSelectV3 仅声明 op_def 侧。框架对两处的生效差异未查实；MaskedSelectV3 证明**与其相同的注册路径**仅声明 op_def 即可建立 outshape 通道，两处同时声明亦有存量实证。**边界**：只有目标工程已确认相同注册路径可建立通道时才仅声明 op_def；否则按目标框架和工程惯例决定是否追加 IMPL 侧，不把“可选”理解为所有框架版本均可省略。

## 3 组合场景的值依赖声明

本范式与值依赖组合时（[../../patterns.md](../../patterns.md) §4），值依赖输入侧的声明沿用 DynamicShape 契约（def `ValueDepend` + 读值侧 `InputsDataDependency`/`TilingInputsDataDependency`），摘要见 [../../../common/value-depend-process.md](../../../common/value-depend-process.md)，完整落地见 DynamicShape 的 AscendC host 契约文档（独立范式）。已实证组合形态：

- StatelessRandomChoiceWithMask：count 是 `InputsDataDependency({1})`，参与 range max 推导。
- SparseSlice：`TilingInputsDataDependency` 读 shape/start/size 值预填切片边界，空盒判空走退化分支。
