# 工程基础设施与编码约定

> **层级**：AscendC 语言适配层（adapters/ascendc/）。所有本范式算子的**前置硬约定**，写错 = 编不过 / 跑不起来。进入前先过 [../../patterns.md](../../patterns.md) 场景判定，并确认 ACLNN 生成与数据格式两个工程问题（见 §5 常规约束）。

## 1 目录结构与命名

```
ops-math/conversion/<算子名>/
├── op_graph/
│   └── <算子名>_proto.h            # REG_OP 算子定义
├── op_host/
│   ├── <snake_case>_def.cpp            # 算子信息库（DataType / Format 配置）
│   ├── <snake_case>_infershape.cpp     # 形状推导
│   ├── arch35/                         # 以 arch35 为例
│   │   └── <snake_case>_tiling.cpp     # Tiling 实现（仅 .cpp）
│   └── config/<platform>/
│       └── <snake_case>_binary.json    # binary 编译配置
└── op_kernel/
    ├── <snake_case>_apt.cpp            # 入口函数（文件名必须与 opFile.Value 一致）
    └── arch35/                         # 以 arch35 为例
        ├── <snake_case>.h              # 算子类模板
        ├── <snake_case>_tiling_data.h  # TilingData POD 结构体
        └── <snake_case>_tiling_key.h   # TilingKey 定义
```

**关键命名约束**：

- **kernel 核函数名** = REG_OP 算子名的 **snake_case** 形式（PascalCase → snake_case）
  - 正例：`REG_OP(BatchToSpace)` → 函数名 `batch_to_space`
  - ❌ 常见错误：`BatchToSpace` 直接当函数名用，编译报错或运行时不分发
- **`_def.cpp` / `_apt.cpp` 文件名** 同样取算子名的 snake_case
  - 正例：`REG_OP(BatchToSpace)` → `batch_to_space_def.cpp`、`batch_to_space_apt.cpp`
- **`_tiling_data.h` / `_tiling_key.h` 必须放在 `op_kernel/arch{xx}/`**
  - ❌ 常见错误：放到 `op_host/arch{xx}/`，kernel 找不到，编不过
- `op_host/arch{xx}/` 只放 `_tiling.cpp`，不放头文件

## 2 REG_OP 算子定义

`<算子名>_proto.h` 放在 `op_graph/`：

```cpp
REG_OP(算子名)
    .INPUT(x,     TensorType::BasicType())       // 主体输入
    .INPUT(crops, TensorType::IndexNumberType()) // 辅助输入（索引）
    .OUTPUT(y,    TensorType::BasicType())
    .REQUIRED_ATTR(block_size, Int)
    .OP_END_FACTORY_REG(算子名)
```

### 2.1 DataType / Format 组合规则

`_def.cpp` 中各输入/输出的 DataType / Format / UnknownShapeFormat 数组**长度必须完全一致**，按位置一一对应。

例：x 支持 9 种 BasicType，crops 支持 int32 / int64 → 共 **18 个场景**（9 × 2）。走 DtypeByte 时真实 .o 数量更少，见 [binary-config.md](binary-config.md)。

```cpp
.Input("x")
    .DataType({DT_FLOAT, DT_FLOAT16, ..., DT_DOUBLE,    // 前 9 个：搭配 int32 crops
              DT_FLOAT, DT_FLOAT16, ..., DT_DOUBLE})    // 后 9 个：搭配 int64 crops
    .Format({FORMAT_ND, FORMAT_ND, ..., FORMAT_ND, ...}) // 与 DataType 长度一致

.Input("crops")
    .DataType({DT_INT32, DT_INT32, ..., DT_INT32,
              DT_INT64, DT_INT64, ..., DT_INT64})

.Output("y")
    .DataType({DT_FLOAT, DT_FLOAT16, ..., DT_DOUBLE,
              DT_FLOAT, DT_FLOAT16, ..., DT_DOUBLE})
```

## 3 Tiling 基础设施

### 3.1 TilingData：必须用 C++ POD

```cpp
// ✅ 正确（POD 结构体）
struct BatchToSpaceTilingData {
    int64_t inShape[4];      // 维度数随算子而定，BatchToSpace 为 4D；其他算子按需调整
    int64_t outShape[4];
    uint64_t totalCount;
    ...
};
```

```cpp
// ❌ 禁止（不要用宏 DSL）
BEGIN_TILING_DATA_DEF(BatchToSpaceTilingData)
TILING_DATA_FIELD_DEF_ARR(int64_t, inShape, 4);
END_TILING_DATA_DEF;
```

### 3.2 Tiling 用 C++ 类封装

所有 tiling 逻辑封装在一个 C++ 类里（**不需要继承 `TilingBaseClass`**）。仅 `TilingFunc` 和 `TilingParseFunc` 通过 C 函数注册接口对外暴露。

### 3.3 `SetTilingKey()` 是必须的

选什么做 key（`ubAxis`）、分发表与遗漏影响见 [overview.md](overview.md) §3。这里只强调：**TilingFunc 末尾必须调用**，否则运行时不分发 kernel。

### 3.4 常用 utility 接口

| 接口 | 头文件 | 用途 |
|------|--------|------|
| `Ops::Base::CeilDiv` | `math_util.h` | 向上取整 |
| `Ops::Base::CeilAlign` | `math_util.h` | 向上对齐到给定粒度 |
| `GetSizeByDataType` | （平台头文件） | 取 dtype 字节宽度 |
| `GetAttrs` / `GetAttrPointer` | （tiling context） | 取算子 attribute |
| `GetConstIntToShape` | （tiling context） | 取 const tensor 数据；非 const 返回 false |

## 4 Kernel 基础设施

### 4.1 数据类型宏 `DTYPE_<输入名>`

```cpp
template <typename T = DTYPE_X>   // 自动用 x 的 dtype
class KernelXxx { ... };
```

### 4.2 禁止硬编码 `32`

DataCopyPad 的 UB 端 stride 单位、起始地址对齐粒度都用 `UB_BLOCK_BYTES`：

| 字面量 | 替换为 |
|--------|--------|
| `(cBytes + 31) / 32 * 32` | `Ops::Base::CeilAlign(cBytes, UB_BLOCK_BYTES)` |
| UB 端 stride `/ 32` | `/ UB_BLOCK_BYTES` |

### 4.3 绝对禁忌（违反必定编译或运行时错）

| # | ❌ 禁止 | 替代方式 |
|---|--------|---------|
| 1 | 在 kernel 类（`<snake_case>.h`）中使用 `ASCENDC_TPL` 做 dtype 分发 | 用标准 C++ `template <typename T>`；入口函数 `_apt.cpp` 中的 `ASCENDC_TPL_SEL_PARAM` 是必要的 TilingKey→模板 dispatch，不在此列 |
| 2 | kernel 自己实现 CeilDiv / CeilAlign | 用 `Ops::Base::CeilDiv` / `Ops::Base::CeilAlign` |
| 3 | 模板参数不传给内部算子类 | 入口函数模板参数**必须**显式传给算子类 |
| 4 | `DataCopyPad` 用 `count` 参数 | 必须 `blockCount + blockLen + DataCopyExtParams` |
| 5 | `op_host` 目录 `#include` `op_api` 头文件 | 用 `GetConstIntToShape` 返回值判断 |

## 5 常规约束

1. **stride × sizeof** → 直接内联在 DataCopy / LoopMode 参数中，禁止声明临时变量包装
2. **ACLNN** → 由算子本身决定。不生成 → cmake 加 `ACLNN_EXCLUDE`；否则默认生成。应主动确认
3. **数据格式** → 由算子本身决定。用户没明示时，**主动问一句"需要支持哪些格式"**。channel↔space 类常选 NHWC，但这是性能选择不是硬约束

## 6 提交前自查

- [ ] kernel 核函数名是 REG_OP 算子名的 snake_case
- [ ] TilingData 用 POD 结构体，没用 `BEGIN_TILING_DATA_DEF`
- [ ] `SetTilingKey()` 已调用
- [ ] kernel 侧无 `ASCENDC_TPL` 宏
- [ ] kernel 侧没有硬编码 `32`，统一用 `UB_BLOCK_BYTES`
- [ ] `op_host` 目录未 `#include` `op_api` 头文件
- [ ] `format_match_mode` 与算子逻辑匹配（`FormatAgnostic` 或 `FormatDefault`，见 [binary-config.md](binary-config.md) §1.3）

实现期/接口期的进一步自查见 [kernel-fundamentals.md](kernel-fundamentals.md) §4。
