# ATC 命令行参数、模式与版本配套

本文件整理 ATC 常用框架转换命令、高频 CLI 参数、`--soc_version` 查询口径与版本配套规则。参数清单以目标环境 `atc --help` 与 CANN 官方文档为准。

## 环境准备

```bash
# 每次新 shell 使用前先 source（禁止仅手动 export 单个变量替代）
source <CANN安装根>/set_env.sh
bash scripts/find_atc.sh
```

转换在 host 侧完成，不依赖 NPU 设备；转换含自定义算子的模型或单算子时，须确保当前会话 `ASCEND_CUSTOM_OPP_PATH` 已生效（如 `source <vendor_dir>/bin/set_env.bash`）。aarch64 环境下转换耗时通常显著高于 x86_64。

## 各框架基础转换命令

`--framework`：`0` Caffe / `1` MindSpore / `3` TensorFlow / `5` ONNX。

```bash
# ONNX
atc --model=resnet50.onnx --framework=5 \
    --soc_version=<soc_version> \
    --input_shape="input:1,3,224,224" \
    --output=./out/onnx_resnet50

# TensorFlow（--input_format 默认 NHWC）
atc --model=resnet50.pb --framework=3 \
    --soc_version=<soc_version> \
    --input_format=NHWC --input_shape="input:1,224,224,3" \
    --output=./out/tf_resnet50

# Caffe（必带 --weight）
atc --model=resnet50.prototxt --weight=resnet50.caffemodel --framework=0 \
    --soc_version=<soc_version> \
    --output=./out/caffe_resnet50

# MindSpore（.air）
atc --model=resnet50.air --framework=1 \
    --soc_version=<soc_version> \
    --output=./out/air_resnet50
```

## 高频参数分组速查

### 输入与输出

| 参数 | 说明 |
| --- | --- |
| `--model` | 原始网络模型文件路径 |
| `--weight` | 权重文件路径（**Caffe 必选**） |
| `--framework` | `0` Caffe / `1` MindSpore / `3` TensorFlow / `5` ONNX |
| `--input_shape` | 静态输入 shape 或动态 shape range，多节点以分号分隔并加双引号，如 `"x1:1,3,224,224;x2:1,3,224,224"` |
| `--input_format` | 输入数据排布（`NCHW`/`NHWC`/`ND` 等；Caffe/MindSpore/ONNX 默认 `NCHW`，TensorFlow 默认 `NHWC`） |
| `--output` | 框架模型路线为输出路径前缀（自动补扩展名）；`--singleop` 路线为**输出目录** |
| `--out_nodes` | 指定输出节点，如 `"node_name1:0;node_name2:0"` |
| `--output_type` | 指定模型输出 dtype |
| `--mode` | `0` 默认转换；`1` 转 JSON（配 `--dump_mode=1` 带 shape）；`3` 仅 pre-check；`5` GE dump txt 转 JSON；`6` 查看模型信息（配 `--om`）；`30` 转 execute-om |
| `--json` / `--om` | `--mode=1` 的输出 JSON / `--mode=6` 查看目标离线模型 |

### 目标芯片与核配置

| 参数 | 说明 |
| --- | --- |
| `--soc_version` | **必配**，必须与运行阶段 AI 处理器型号一致 |
| `--core_type` | `AiCore`（默认）或 `VectorCore`；含 Cube 算子仅支持 `AiCore` |
| `--aicore_num` | 指定可用 AI Core 数量 |

#### `--soc_version` 确认口径

- **昇腾服务器侧**：通过 `ascendc-env-check`（`asys info -r=hardware` / `get_npu_arch.py` 或 DSMI）确认精确的 `full-soc-version`，结合 `npu-arch` 核对；**不要用 `npu-smi` 的 Chip Name 字段直接拼接作为 `soc_version`**（部分机型如 A3 的 Chip Name 存在误报）。
- **Kirin 端侧**：以目标设备实际查询结果（如 `hdc shell hidumper -c base`）为准，架构映射参考 `npu-arch`。
- 同一 `soc_version` 的设备可复用同一份离线模型。

### 精度控制

| 参数 | 说明 |
| --- | --- |
| `--precision_mode` | `force_fp16`（**默认**，将 fp32/bf16 强制选为 fp16 并可能插 Cast）/ `force_fp32` / `cube_fp16in_fp32out` / `allow_fp32_to_fp16` / `must_keep_origin_dtype`（保持原图精度）/ `allow_mix_precision` 系列 |
| `--precision_mode_v2` | 新版参数：`fp16`（默认）/ `origin`（保持原图精度）/ `cube_fp16in_fp32out` / `mixed_float16` / `mixed_bfloat16`；**与 `--precision_mode` 互斥，官方推荐优先使用 v2** |
| `--keep_dtype` | 按配置文件保持个别算子精度（在 `must_keep_origin_dtype` 下不生效） |
| `--op_precision_mode` | 算子级精度配置 `.ini` 路径 |
| `--op_select_implmode` | `high_performance`（默认）或 `high_precision` |

### 动态 Shape

| 参数 | 说明 |
| --- | --- |
| `--dynamic_batch_size` | 动态 batch，如 `"1,2,4,8"` |
| `--dynamic_image_size` | 动态分辨率，如 `"h1,w1;h2,w2"` |
| `--dynamic_dims` | 通用动态维度，如 `"dim1_v1,dim1_v2;dim2_v1"` |

### 调试与优化

| 参数 | 说明 |
| --- | --- |
| `--log` | 日志级别：`debug` / `info` / `warning` / `error` / `null`（默认） |
| `--op_debug_level` | `1` 生成 CCE 与映射 JSON；`2` CCE 编译加 `-O0 -g`；`3` 保留 kernel `.o/.json`；`4` 保留 kernel 并生成 CCE 与 UB 融合描述 |
| `--debug_dir` | 算子编译中间产物目录（默认 `./kernel_meta`） |
| `--op_compiler_cache_mode` / `--op_compiler_cache_dir` | 算子编译缓存开关（`disable`/`enable`/`force`）与目录 |
| `--check_report` | `--mode=3` pre-check 报告输出文件（默认 `check_result.json`） |
| `--fusion_switch_file` | 图融合 / UB 融合规则开关配置文件 |
| `--compression_optimize_conf` | 量化压缩配置文件 |
| `--insert_op_conf` | AIPP 等前置预处理插入配置 |
| `--disable_reuse_memory` | `1` 关闭内存复用 |
| `--external_weight` | `1` 权重分文件落盘；`2` 全部权重单文件 |
| `--jit_compile` | `0` 二进制优先；`1`（默认）在线编译；`2` 静态在线 + 动态二进制 |
| `--deterministic` | `1` 开启确定性计算 |

## 参数间易错约束

1. `--precision_mode` 与 `--precision_mode_v2` **互斥**，不可同时传入。
2. `--input_shape` 中的输入节点名必须与模型实际输入名严格一致（可用 `--mode=3` pre-check 或可视化工具确认）。
3. 路径参数中含分号 `;` 会导致解析异常。
4. `--singleop` 仅接受有限参数闭集，整网参数（如 `--input_shape`）不适用（见 [singleop-conversion.md](singleop-conversion.md)）。

## CANN 版本配套规则

| 规则 | 说明 |
| --- | --- |
| 运行环境 ≥ 转换环境 | 运行环境 CANN 版本不得低于模型转换时的 CANN 版本 |
| 向下兼容 4 个版本周期 | 低版本转换出的离线模型可在高版本运行环境兼容加载 |
| 8.5.0+ 须装匹配 ops 包 | CANN 8.5.0 及之后版本转换须安装与目标芯片匹配的 ops 算子包 |
| 版本必须完全一致场景 | 动态 shape 算子与昇腾虚拟化实例场景要求转换与运行环境 OPP 版本完全一致（否则加载报 `E19999`） |

## 官方文档在线查阅指引

需要本文件未展开的高级参数（如 AIPP、自定义网络修改、单参数完整说明）时，按单文件查阅官方仓（无需全仓 clone）：

- 目录浏览：`https://gitcode.com/cann/ge/tree/master/docs/zh/user_guides/atc_tools`
- 参数文档：`CLI_options/--<参数名>.md`
- 单算子配置：`sinlgeop_model_convert/config_file_example.md`、`singleop_desc_intro.md`
- 官方 FAQ：`FAQ/<条目>.md`
