---
name: tool-atc
description: "ATC（Ascend Tensor Compiler）模型转换工具：将开源框架网络模型或单算子描述文件转换为 om/omc 离线模型，含参数选型与转换报错排查。触发场景：用户提到 atc、模型转换、onnx/caffe/tensorflow/mindspore 转 om 或 omc、单算子描述文件转换、precision_mode 或 atc 转换报错时使用。"
---

# ATC 模型转换工具

ATC（Ascend Tensor Compiler）是 CANN 体系下的模型转换工具，用于将开源框架网络模型（ONNX / Caffe / TensorFlow / MindSpore）或 Ascend IR 单算子描述文件（JSON）编译为适配目标 AI 处理器的离线模型（`.om` / `.omc`）。

## 请求分流

| 请求类型 | 执行策略 |
| --- | --- |
| 仅查参数用法 / 构造命令 | 查 `references/` 输出完整命令与关键参数说明，**不执行** |
| 执行模型或单算子转换 | 先 `source <CANN安装根>/set_env.sh` 并用 [scripts/find_atc.sh](scripts/find_atc.sh) 自检，再执行转换并返回产物路径与日志要点 |
| 转换报错 / 精度模式 / 版本配套排查 | 按错误码查 [troubleshooting.md](references/troubleshooting.md)，必要时用 `--singleop` 最小隔离或 `--mode=3` pre-check 定界 |

## 输出要求

- 给出完整可执行的 `atc` 命令，明确解释 `--soc_version`、`--precision_mode` 等关键参数
- 实际执行过的转换附真实回显与产物路径；未执行的命令明确标注“未验证，来源：官方文档”
- 禁止编造参数；不确定时以目标环境 `atc --help` 及官方仓文档为准（查阅路径见 [cli-and-modes.md](references/cli-and-modes.md)）

## 两条转换路线

### 路线 1：框架网络模型 → 离线模型

```bash
atc --model=model.onnx --framework=5 \
    --soc_version=<soc_version> \
    --input_shape="input:1,3,224,224" \
    --output=./out/model
```

- `--framework`：`0` Caffe（须配合 `--weight`）/ `1` MindSpore（`.air`）/ `3` TensorFlow（`.pb`，默认 `NHWC`）/ `5` ONNX
- 详细参数、动态 shape 与版本配套见 [cli-and-modes.md](references/cli-and-modes.md)

### 路线 2：单算子描述文件 → 单算子离线模型

```bash
atc --singleop=op_list.json --soc_version=<soc_version> --output=./op_model_dir
```

- 描述文件为 JSON 数组（`op` / `input_desc` / `output_desc` / `attr`），`type` 与 `format` 必须为字符串标量
- `--output` 为**输出目录**；`--singleop` 仅支持有限参数闭集（见 [singleop-conversion.md](references/singleop-conversion.md)）
- 可使用 [scripts/gen_singleop_json.py](scripts/gen_singleop_json.py) 生成描述文件，样例见 [assets/singleop-example.json](assets/singleop-example.json)

## 核心约束

1. **`--soc_version` 必须与运行目标芯片型号一致**：昇腾服务器侧通过 `ascendc-env-check`（`asys` / `get_npu_arch.py`）确认，禁止用 `npu-smi` 的 Chip Name 直接拼接；端侧以目标设备实测型号为准（详见 [cli-and-modes.md](references/cli-and-modes.md)）。
2. **转换在 host 侧完成，不依赖 NPU 设备**：必须通过 `source <CANN安装根>/set_env.sh` 注入基础环境（涉及自定义算子时须同步使 `ASCEND_CUSTOM_OPP_PATH` 生效，如 `source <vendor_dir>/bin/set_env.bash`），不要只手动 `export ASCEND_OPP_PATH` 等单个变量。
3. **版本配套**：运行环境 CANN 版本须 ≥ 转换环境（向下兼容 4 个版本周期）；8.5.0+ 须安装与目标芯片匹配的 ops 算子包；动态 shape 与虚拟化实例场景要求两端版本完全一致（否则加载报 `E19999`）。
4. **精度模式默认 `force_fp16`**：默认会将 fp32/bf16 强制降精度为 fp16 并可能插入 `Cast` 节点。需保持原图精度时指定 `--precision_mode=must_keep_origin_dtype`（或官方推荐的 `--precision_mode_v2=origin`，二者互斥）。
5. **量化与算子融合异常不靠猜**：涉及 `--compression_optimize_conf`、`--fusion_switch_file` 的异常，结合 `--mode=3` pre-check、`--log=debug` 及官方 FAQ 定位（见 [troubleshooting.md](references/troubleshooting.md)）。

## 转换自检

```bash
source <CANN安装根>/set_env.sh
bash scripts/find_atc.sh           # 定位 atc、校验版本与 opp/built-in 三子目录完整性
atc --mode=6 --om=<model>.om       # 转换后核对模型输入输出信息
```

转换成功标志：退出码为 0、无 `ERROR`/`EZ` 报错、输出路径生成目标离线模型文件。

## 参考文档

| 文档 | 内容 |
| --- | --- |
| [cli-and-modes.md](references/cli-and-modes.md) | 通用 CLI 参数速查、四框架转换命令、`--soc_version` 获取口径、精度/动态 shape/调试参数、版本配套与官方仓查阅指引 |
| [singleop-conversion.md](references/singleop-conversion.md) | Ascend IR 单算子 JSON 规范、`--singleop` 参数闭集、TBE 依赖约束与产物命名规律 |
| [troubleshooting.md](references/troubleshooting.md) | 典型错误码排查（`EZ3003`/`E20002`/`E10032`/`E90003`/`E19999`）、最小隔离定界法、典型回显与官方 FAQ 索引 |

## 脚本与资产

| 路径 | 用途 |
| --- | --- |
| [scripts/find_atc.sh](scripts/find_atc.sh) | 定位 `atc`、检查 CANN 版本及 `opp/built-in` 三子目录（`op_graph`/`op_proto`、`op_impl`、`framework`）完整性 |
| [scripts/gen_singleop_json.py](scripts/gen_singleop_json.py) | 校验并生成单算子 JSON 描述文件 |
| [assets/singleop-example.json](assets/singleop-example.json) | 通用单算子描述文件样例（`Add`） |

## 与其他 Skill 的关系

- **tool-hdc**：离线模型转换完成后，设备侧传输、安装与日志抓取使用 `tool-hdc`。
- **ascendc-precision-debug**：模型转换引入的精度差异（降精度、算子融合、format 转换）排查使用 `ascendc-precision-debug`。

## 信息来源

- CANN 官方 ATC 文档：`https://gitcode.com/cann/ge/tree/master/docs/zh/user_guides/atc_tools`
- 参数语义以目标环境 `atc --help` 与官方文档为准。
