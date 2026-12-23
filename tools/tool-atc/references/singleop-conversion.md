# ATC 单算子模型转换（`--singleop`）

单算子转换用于直接基于 Ascend IR JSON 描述文件编译单个算子的离线模型，常用于算子功能验证与报错隔离定界。

## Ascend IR JSON 描述文件规范

- 顶层必须是 **JSON 数组**（`[ {...} ]`），每个元素描述一个算子实例。
- 核心字段：`op`（必填，已注册算子类型名）、`name`（可选）、`input_desc`、`output_desc`、`attr`（无属性时可省略或设 `[]`）。
- 每个输入/输出描述项包含 `format`、`type`、`shape` 及可选 `name`；**`type` 与 `format` 必须是字符串标量**（如 `"float16"`、`"ND"`），写成数组会报 `E10032`。

示例（亦见 [assets/singleop-example.json](../assets/singleop-example.json)）：

```json
[
  {
    "op": "Add",
    "name": "add",
    "input_desc": [
      {"format": "ND", "type": "float16", "name": "x1", "shape": [16, 16]},
      {"format": "ND", "type": "float16", "name": "x2", "shape": [16, 16]}
    ],
    "output_desc": [
      {"format": "ND", "type": "float16", "name": "y", "shape": [16, 16]}
    ],
    "attr": []
  }
]
```

带属性条目示例：

```json
"attr": [
  {"name": "strides", "type": "list_int", "value": [1, 1, 1, 1]}
]
```

可使用脚本生成并自动校验 dtype / format：

```bash
python3 scripts/gen_singleop_json.py --op Add \
    --input x1:16,16:float16 --input x2:16,16:float16 \
    --output y:16,16:float16 --format ND -o op_list.json
```

## 转换命令与参数闭集

```bash
atc --singleop=op_list.json \
    --soc_version=<soc_version> \
    --output=./op_model_dir
```

- `--output` 必须是**目录路径**，而非文件前缀。
- 浮点（如 fp32/bf16）需保持原图精度时，追加 `--precision_mode=must_keep_origin_dtype`（或 `--precision_mode_v2=origin`）。
- `--singleop` 仅支持有限参数闭集（以官方 `CLI_options/--singleop.md` 按产品说明为准）：
  - 必填：`--output`、`--soc_version`
  - 可选：`--precision_mode`、`--precision_mode_v2`、`--op_select_implmode`、`--optypelist_for_implmode`、`--enable_small_channel`、`--sparsity`、`--allow_hf32`、`--log`、`--debug_dir`、`--op_compiler_cache_mode`、`--op_compiler_cache_dir`、`--atomic_clean_policy`、`--customize_dtypes`、`--is_weight_clip`（部分系列含 `--core_type`、`--aicore_num`、`--jit_compile`）
  - 整网参数（如 `--input_shape`、`--framework`、`--out_nodes`）不可用于 `--singleop`。

## 产物命名规律

`--singleop` 会在 `--output` 目录下按算子类型、输入输出 `ge::DataType` 枚举值、format 枚举值与 shape 自动生成离线模型文件名（扩展名为 `.om` 或 `.omc`，随目标平台与工具链形态而定），形如：

```text
0_<OpType>_<dtype_enum>_<format_enum>_<dim0>_<dim1>_...om[c]
```

修改 JSON 中的 shape、dtype 或 format 后，生成的产物文件名会随之改变；下游加载或测试脚本应从输出目录动态匹配或同步更新文件名。

## 运行依赖约束（官方说明）

- 若仅使用 TBE 算子而不检索 AI CPU 引擎，可按需临时设置并在使用后 `unset`：
  ```bash
  export ASCEND_ENGINE_PATH="${INSTALL_DIR}/lib64/plugin/opskernel/libfe.so:${INSTALL_DIR}/lib64/plugin/opskernel/libge_local_engine.so:${INSTALL_DIR}/lib64/plugin/opskernel/librts_engine.so"
  ```
- Host 侧单算子加载与执行通常通过 `aclopSetModelDir` / `aclopExecuteV2` 等 ACL 单算子接口完成。
