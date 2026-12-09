# host 侧契约声明与读值落地（AscendC）

> 契约模型（数据驻留、档位语义、回退粒度）见 [../../generic/contract-model.md](../../generic/contract-model.md)，本文只写 AscendC 落地。范式入口见 [../../patterns.md](../../patterns.md)。

---

## 1 三处契约声明

| # | 位置 | 声明 | 作用层 |
|---|------|------|--------|
| 1 | `*_def.cpp` 输入定义 | `.ParamType(REQUIRED).ValueDepend(OPTIONAL/REQUIRED)` | 图层：标记该输入的值参与 shape/tiling 决策 |
| 2 | `IMPL_OP_INFERSHAPE` 注册块 | `.InputsDataDependency({idx})` | 登记 infershape 消费的输入值，由框架准备 host 数据 |
| 3 | `IMPL_OP_OPTILING` 注册块 | `.TilingInputsDataDependency({idx})` | 登记 tiling 消费的输入值，由框架准备 host 数据 |

- `idx` = 该输入在 Input 链中的索引（从 0 开始）。例：`x` 在 0、`paddings` 在 1 → 填 `{1}`。
- 三处是否都需要，以 [公共契约摘要](../../../common/value-depend-process.md#2-三处契约声明与适用范围) 为准：双侧读值则三处齐全，单侧读值只注册对应阶段；`REQUIRED` 的常量约束不替代阶段注册。
- tiling 依赖使用 `.TilingInputsDataDependency`；不能仅因同一注册类还提供 `.InputsDataDependency` 就把二者视为同一阶段的等价入口。
- 声明范围覆盖实际读值分支（含公共模板或框架代读）；是否 D2H 以及是否复用已有 host 数据由框架路径决定，不按声明数估算拷贝次数。
- 共用 tiling 文件服务多个算子时，依赖契约按算子分别声明（契约的主体是算子，不是文件）。
- **kernel 侧不改**：值依赖输入对 kernel 就是普通 tensor 输入。

def 层写法示例（`paddings`，档位 OPTIONAL；REQUIRED 则非常量构图期报错）：

```cpp
// 该参数必须是张量 Input（属性接不住运行期值），ValueDepend 标记图层语义
this->Input("paddings").ParamType(REQUIRED)
    .DataType({ge::DT_INT32, ge::DT_INT64}).Format({ge::FORMAT_ND})
    .ValueDepend(OPTIONAL);   // 或 REQUIRED：强制常量，非常量构图期报错
```

## 2 注册形态约束

挂依赖的注册块必须能链式调用 `InputsDataDependency` / `TilingInputsDataDependency`（SDK `register/op_impl_registry.h` 的 `OpImplRegisterV2` 接口，`IMPL_OP_INFERSHAPE` / `IMPL_OP_OPTILING` 直链宏展开即返回该类）。若当前工程的公共 tiling 头在此基础上另提供 LEGACY / 封装宏，先确认其展开保留依赖链式入口，再决定能否使用。

- Tiling 函数**转发进公共模板**（如 `DoTilingImpl` / TilingRegistry 模板库）时，读值发生在模板内部——依赖声明仍挂在**算子自身**的 `IMPL_OP_OPTILING` 注册块上。
- 值由公共框架代读（auto-tiling / compile_info 消费，如 MaxPoolV2 的 ksize/strides）时，算子代码看不到 `GetData`，依赖声明同样不能省。

## 3 infershape 读值模板

```cpp
static ge::graphStatus InferShapeForXxx(gert::InferShapeContext* context) {
  const gert::Shape* x_shape = context->GetInputShape(0);
  gert::Shape* y_shape = context->GetOutputShape(0);
  const gert::Tensor* p_tensor = context->GetInputTensor(1);   // 值依赖输入
  OPS_CHECK_NULL_WITH_CONTEXT(context, p_tensor);

  if (IsUnknownRank(x_shape)) {
    return SetUnknownRank(y_shape);
  }
  if (IsConstTensor(p_tensor)) {          // 常量：直接读值推 shape
    switch (p_tensor->GetDataType()) {    // dtype 覆盖 INT32/INT64 + default 报错
      case ge::DT_INT32:
        return InferShapeWithTensor<int32_t>(context, x_shape, p_tensor, y_shape);
      case ge::DT_INT64:
        return InferShapeWithTensor<int64_t>(context, x_shape, p_tensor, y_shape);
      default:
        return ge::GRAPH_FAILED;
    }
  }
  return SetAllUnknownDim(x_shape->GetDimNum(), y_shape);  // 非常量：回退 -1，运行期补齐
}

IMPL_OP_INFERSHAPE(Xxx).InferShape(InferShapeForXxx).InputsDataDependency({1});
```

## 4 tiling 读值模板

```cpp
static ge::graphStatus Tiling4Xxx(gert::TilingContext* context) {
  const gert::Tensor* p_tensor = context->GetInputTensor(1);   // 值依赖输入
  OPS_CHECK_NULL_WITH_CONTEXT(context, p_tensor);
  const int32_t* p_value = p_tensor->GetData<int32_t>();     // 已声明依赖，host 可读
  ...
}

IMPL_OP_OPTILING(Xxx).Tiling(Tiling4Xxx).TilingInputsDataDependency({1});
```

- 可选输入（`ParamType(OPTIONAL)`）改用 `context->GetOptionalInputTensor(1)`：返回 nullptr = 未提供，按默认值语义继续（如 Trilu 的 k 未传 → k=0），判空不走报错。
- tiling 依赖由框架准备 host 可读数据；实现仍检查 tensor、数据指针和 dtype。构图时的未知维回退属于 infershape 路径，不应在 tiling 中掩盖取值失败。
- Tiling 函数转发进公共模板（框架代读）时，读值在模板内部，声明仍挂算子注册块（见 §2）。

## 5 读值 API 汇总与版本选择

| 场景 | API | 行为差异 |
|------|-----|---------|
| infershape / tiling 取 tensor | `context->GetInputTensor(idx)` | 未按对应阶段注册依赖时不能保证取得 host 数据；数据地址可能为 nullptr |
| 可选输入取 tensor | `context->GetOptionalInputTensor(idx)` | 未提供返回 nullptr（默认值语义，非错误） |
| 读裸数据 | `tensor->GetData<T>()` / `GetShapeSize()` / `GetDataType()` | — |
| 单值读取（版本一） | `Ops::Base::GetConstInt(context, idx, value)` | 纯 dtype switch，**不做**常量判定；数据为空时返回 false |
| 数组读取（版本一） | `Ops::Base::GetConstIntToShape(context, idx, shape)` | 读整型数组拼成 `gert::Shape`，同上，不做常量判定 |
| 单值/数组读取（版本二） | `ops::GetConstInt` / `ops::GetConstIntToShape` | 内含 `IsConstTensor` 前置检查，非常量直接返回 false |
| 常量判定 / 回退 | `IsConstTensor` / `SetAllUnknownDim` / `SetUnknownRank` / `IsUnknownRank` | — |

**版本选择规则（按工程环境自适应，与仓无关）**：两版同名不同 namespace、行为不同——

- 当前工程提供哪版头文件就用哪版，且与工程内既有算子代码保持一致。
- 用**不做**常量判定的版本（`Ops::Base::`）时，非常量输入会与"dtype 不支持/读失败"混在同一类 false 返回里——OPTIONAL 档位必须自己先做 `IsConstTensor` 分支再调它，否则回退分支永远走不到。
- 两版均仅支持 INT32/INT64/UINT32/UINT64，其余 dtype 返回 false，调用处必须检查返回值。
- **浮点标量值依赖输入**（alpha/beta、iou_threshold 类）不能用 `GetConstInt`（仅整型）——手写 `GetData<T>()` 按 dtype 模板化，覆盖 def 声明的全部档位 + default 报错。
- 手写读值必须按 dtype 模板化并覆盖 INT32/INT64 两档（值依赖输入的标准 dtype 组合），且带 default 报错分支（"INT32 之外的 else 一律按 INT64"的写法属于弱化版，不建议）。
- `TilingInputsDataDependency` 有带 `TilingPlacement`（TILING_ON_HOST/TILING_ON_AICPU）的重载，默认 host tiling 场景不需要。
- 回退粒度按信息量取低者：维长未知 → `SetAllUnknownDim`(-1)，连维数都未知 → `SetUnknownRank`(-2)（RepeatInterleave repeats 非常量时输出 rank 不定，即 -2 回退）。

## 6 动态 shape 能力声明（OpAICoreConfig）

`*_def.cpp` 的 AICore 配置块与动态 shape 相关的开关：

```cpp
OpAICoreConfig aicoreConfig;
aicoreConfig.DynamicCompileStaticFlag(true)   // 支持动静态编译
    .DynamicRankSupportFlag(true)             // 支持动态维数（rank 未知，shape=[-2]）
    .DynamicShapeSupportFlag(true);           // 支持动态 shape（维数已知、维长未知，-1）
this->AICore().AddConfig("ascend950", aicoreConfig); // 以 arch35 为例
```

值依赖 OPTIONAL 档位 + `-1` 回退的算子，通常需要同时打开 `DynamicShapeSupportFlag`，否则回退产出的未知维过不了构图校验；`-2` 回退对应 `DynamicRankSupportFlag`。
