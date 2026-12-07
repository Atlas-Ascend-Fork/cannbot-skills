# Binary 编译配置

> **层级**：AscendC 语言适配层（adapters/ascendc/）。适用场景：kernel 实现完成后，在 `op_host/config/<platform>/` 下编写 `算子名_binary.json`，控制编译产物的粒度和数量。REG_OP 声明规则见 [interface-conventions.md](interface-conventions.md) §2。

## 1 公共基础（必读）

### 1.1 DtypeByte：什么时候用

若算子的搬运逻辑**与数据类型无关、仅与字节大小有关**，对搬移主体输入/输出配置：

```json
"dtype_match_mode": "DtypeByte"
```

**本范式绝大多数算子满足此条件**——只搬不算，只要字节宽度一致即可复用同一份 kernel。

编译器将**同字节大小的类型合并为同一份 `.o`**：

| 字节 | 涵盖类型 | 代表类型（取其一即可） |
|------|---------|----------------------|
| 1B | int8, uint8 | `int8` |
| 2B | float16, bfloat16, int16, uint16 | `float16` |
| 4B | float, int32, uint32 | `float` |
| 8B | double, int64, uint64 | `double` |

### 1.2 哪些输入/输出**不**配 DtypeByte

**辅助输入**（索引张量，无搬移逻辑，只参与寻址或控制流）**不配 DtypeByte**，按真实 dtype 走：

- BatchToSpace 的 `crops`、Pad 的 `paddings`、StridedSlice 的 `offsets`

这类输入通常为 int32 / int64，host / kernel 端直接按 dtype 读取数值，**不能与其他字节宽度合并**。

### 1.3 顶层结构与字段表

顶层骨架：

```json
{
  "op_type": "<算子名 PascalCase>",
  "op_list": [ /* 每个 (字节组 × 辅助dtype) 组合一个 entry */ ]
}
```

每个 entry 描述**一份独立 .o**：

```json
{
  "bin_filename": "<OpType>_<byteGroup>[_<辅助dtype>][_<format>]",
  "inputs":  [ /* 顺序与 REG_OP 一致 */ ],
  "outputs": [ /* 单输出 [{...}]；动态输出 [[{...}]] */ ],
  "attrs":   [ /* REG_OP 中声明的所有 attribute */ ]
}
```

**input / output 字段：**

| 字段 | 类型 | 必填 | 说明 |
|------|------|------|------|
| `name` | string | ✅ | 与 REG_OP 中 INPUT / OUTPUT 名字一致 |
| `index` | int | ✅ | 从 0 起，按 REG_OP 声明顺序 |
| `dtype` | string | ✅ | DtypeByte 模式下取该字节组的代表类型 |
| `format` | string | ✅ | `"ND"` / `"NHWC"` / `"NCHW"` / ... |
| `paramType` | string | ✅ | `"required"`（常规）/ `"dynamic"`（DYNAMIC_*） |
| `shape` | int[] | ✅ | 通配 `[-2]` 或具体形状 |
| `format_match_mode` | string | 推荐 | `"FormatAgnostic"`（大多数情况）/ `"FormatDefault"` |
| `dtype_match_mode` | string | 推荐 | `"DtypeByte"`（主体输入）；辅助输入省略此字段 |

> 辅助输入**不**配 `dtype_match_mode`；`format_match_mode` 通常仍配 `FormatAgnostic`。
>
> `FormatAgnostic`：搬运逻辑与具体 format 无关（一份 .o 覆盖 ND/NHWC/NCHW 等全部）。`FormatDefault`：搬运逻辑依赖 format 语义（如需要知道 channel 在哪个轴来算 stride），必须匹配具体 format。

### 1.4 attrs 字段

```json
{ "name": "<attr 名>", "dtype": "int|string|bool|float|listInt|...", "value": null }
```

- `name`：与 REG_OP 中 `REQUIRED_ATTR` / `ATTR` 声明的名字一致
- `dtype`：REG_OP 的 `Int` / `String` / `Bool` / `Float` → binary 的 `"int"` / `"string"` / `"bool"` / `"float"`
- `value`：`null` = 运行时传入（最常见）；非 `null` = 编译期固定

### 1.5 REG_OP → binary 对照

以 BatchToSpace 为例，一条 REG_OP 如何映射到 binary.json：

```cpp
// op_graph/batch_to_space_proto.h
REG_OP(BatchToSpace)
    .INPUT(x,     TensorType::BasicType())         // → inputs[0], paramType: "required"
    .INPUT(crops, TensorType::IndexNumberType())   // → inputs[1], paramType: "required"
    .OUTPUT(y,    TensorType::BasicType())         // → outputs[0], paramType: "required"
    .REQUIRED_ATTR(block_size, Int)                // → attrs[0], name: "block_size", dtype: "int"
    .OP_END_FACTORY_REG(BatchToSpace)
```

| REG_OP | binary.json | 说明 |
|--------|------------|------|
| `.INPUT(x, BasicType)` | `inputs[0]`, `paramType: "required"` | `name` = `"x"`，`index` 按声明顺序从 0 起 |
| `.INPUT(crops, IndexNumberType)` | `inputs[1]`, `paramType: "required"` | 辅助输入，**不配** `dtype_match_mode` |
| `.OUTPUT(y, BasicType)` | `outputs[0]`, `paramType: "required"` | 单输出 `[{...}]` |
| `REQUIRED_ATTR(block_size, Int)` | `attrs[0]`, `dtype: "int"` | REG_OP type → binary dtype 小写 |
| `BasicType()` 主体 | `dtype_match_mode: "DtypeByte"` | 按字节合并为 1B/2B/4B/8B 四组 |
| `IndexNumberType()` 辅助 | 不配 `dtype_match_mode` | 按真实 dtype（int32 / int64）各出一份 .o |

### 1.6 编译产物数量

**真实 .o 数量 = 字节组数（最多 4）× 辅助输入 dtype 组合数**。

## 2 按场景选择模板

先看 REG_OP：有无 `.DYNAMIC_OUTPUT()` 或 `.DYNAMIC_INPUT()`？

- **无** → 模板 A（标准场景）
- **有** → 模板 B（动态输入/输出）

### 2.1 模板 A：标准场景

REG_OP 无 DYNAMIC_*。以 BatchToSpace 为例，主体走 DtypeByte，辅助走真实 dtype：

```json
{
  "op_type": "BatchToSpace",
  "op_list": [
    {
      "bin_filename": "BatchToSpace_1B_int32",
      "inputs": [
        {
          "name": "x", "index": 0,
          "dtype": "int8", "format": "ND",
          "paramType": "required", "shape": [-2],
          "format_match_mode": "FormatAgnostic",
          "dtype_match_mode": "DtypeByte"
        },
        {
          "name": "crops", "index": 1,
          "dtype": "int32", "format": "ND",
          "paramType": "required", "shape": [-2],
          "format_match_mode": "FormatAgnostic"
        }
      ],
      "outputs": [
        {
          "name": "y", "index": 0,
          "dtype": "int8", "format": "ND",
          "paramType": "required", "shape": [-2],
          "format_match_mode": "FormatAgnostic",
          "dtype_match_mode": "DtypeByte"
        }
      ],
      "attrs": [
        { "name": "block_size", "dtype": "int", "value": null }
      ]
    }
    /* ... 重复：1B+int64 / 2B+int32 / 2B+int64 / 4B+int32 / 4B+int64 / 8B+int32 / 8B+int64 */
  ]
}
```

### 2.2 模板 B：动态输入/输出

REG_OP 有 `.DYNAMIC_OUTPUT()` 或 `.DYNAMIC_INPUT()`。与模板 A 的唯一差异：动态侧为嵌套数组 `[[{...}]]`，内层 `paramType: "dynamic"`。

以 Unpack 的 `.DYNAMIC_OUTPUT()` 为例：

```cpp
// op_graph/unpack_proto.h
REG_OP(Unpack)
    .INPUT(x, TensorType::BasicType())             // → inputs[0], paramType: "required"
    .DYNAMIC_OUTPUT(y)                             // → outputs: [[{...}]], paramType: "dynamic"
    .REQUIRED_ATTR(num,  Int)                      // → attrs[0]
    .REQUIRED_ATTR(axis, Int)                      // → attrs[1]
    .OP_END_FACTORY_REG(Unpack)
```

| REG_OP | binary.json | 说明 |
|--------|------------|------|
| `.INPUT(x, BasicType)` | `inputs[0]`, `paramType: "required"` | 同模板 A |
| `.DYNAMIC_OUTPUT(y)` | `outputs: [[{...}]]`，内层 `paramType: "dynamic"` | 嵌套数组是唯一差异 |
| `.REQUIRED_ATTR(...)` | `attrs[...]` | 同模板 A，多个 attr 按声明顺序 |

完整 binary.json：

```json
{
  "op_type": "Unpack",
  "op_list": [
    {
      "bin_filename": "Unpack_float32",
      "inputs": [
        {
          "name": "x", "index": 0,
          "dtype": "float32", "format": "ND",
          "paramType": "required", "shape": [-2],
          "format_match_mode": "FormatAgnostic",
          "dtype_match_mode": "DtypeByte"
        }
      ],
      "outputs": [
        [
          {
            "name": "y", "index": 0,
            "dtype": "float32", "format": "ND",
            "paramType": "dynamic", "shape": [-2],
            "format_match_mode": "FormatAgnostic",
            "dtype_match_mode": "DtypeByte"
          }
        ]
      ],
      "attrs": [
        { "name": "num",  "dtype": "int", "value": null },
        { "name": "axis", "dtype": "int", "value": null }
      ]
    }
    /* ... 每个字节组一份 ... */
  ]
}
```

> `.DYNAMIC_INPUT()` 对称：inputs 嵌套数组 `[[{...}]]`，内层 `paramType: "dynamic"`，outputs 仍为单层。

## 3 检查清单

- [ ] 主体输入/输出（搬移逻辑无关 dtype）走 `DtypeByte`
- [ ] 辅助输入（索引张量）走 `Dtype`，**不**走 DtypeByte
- [ ] 每份 .o 的 dtype 字段取代表类型
- [ ] `bin_filename` 按 `<OpType>_<byteGroup>[_<辅助dtype>]` 命名
- [ ] inputs / outputs 顺序与 REG_OP 声明一致
- [ ] attrs 的 name 和 dtype 与 REG_OP 对齐
- [ ] entry 数量 = 字节组数 × 辅助输入 dtype 组合数（自检例：BatchToSpace 4 字节组 × crops 2 种 = 8 份 .o）
