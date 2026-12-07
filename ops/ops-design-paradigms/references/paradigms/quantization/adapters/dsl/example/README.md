# Quantization DSL example

Quantization 范式 DSL 侧的**代码组织形态参照**，包含一个基例：

1. **AscendC 逐项翻译（推荐）**：`fake_quant_with_min_max_args_dsl/` —— 按 `ops-nn` AscendC arch35 的 tiling（baseLen/blockFactor/tail）与 kernel（Init → Process → CopyIn/Compute/CopyOut）逐项翻译。

## 定位声明

本 example 展示 DSL 量化算子的**代码形态**，是本适配层的**权威实现**（已通过目标设备验证）。[../index.md](../index.md) 及其叶子文档描述的是本 example 的设计；两者有出入时**以本 example 为准**，并回填文档（裁决规则见 [../../../patterns.md](../../../patterns.md) §4）。AscendC 对照示例见 [../../ascendc/example/fake_quant_with_min_max_args_package/](../../ascendc/example/fake_quant_with_min_max_args_package/README.md)。

## 基例：AscendC 逐项翻译（推荐）

`fake_quant_with_min_max_args_dsl/`

| 文件 | 形态要点 | 知识真值源 |
|------|---------|-----------|
| `fake_quant_with_min_max_args.py` | 单文件：Host Nudge；`_ascendc_tiling`（`DEFAULT_BASE_LEN=8192`、`UB_RESERVE=2048`、`maxBaseLen=15744`、`n<8192` 缩为 `ceil(n/64)*64`）；`blockFactor/tail` 切分与 `numCore` 复算；`@kernel` Init → Process（顺序 CopyIn/Compute/CopyOut）；VF 链按 AscendC 指令顺序（NaN 仅末尾 Select、`vcast int32→float32` 后减 `quantZero`）；`@export` | [../fake-quant-kernel.md](../fake-quant-kernel.md)、[../tiling.md](../tiling.md)、[../../ascendc/example/fake_quant_with_min_max_args_package/](../../ascendc/example/fake_quant_with_min_max_args_package/README.md) |
| `README.md` | 来源、AscendC→DSL 映射、验证与用法 | — |

## 与适配层文档的对应

| 文档 | 本 example 对应内容 |
|------|---------------------|
| [../index.md](../index.md) | 定位、覆盖范围、消费规则 |
| [../capability-mapping.md](../capability-mapping.md) | `_VECTOR_LANES`、`_BLOCK_ALIGN_FP32`、`get_platform_info`/`get_mem_size` 查询 |
| [../tiling.md](../tiling.md) | baseLen/blockFactor 切分、动态 N 编译、`@export` |
| [../fake-quant-kernel.md](../fake-quant-kernel.md) | Host Nudge、校验顺序、RingBuffer/搬运、VF 链（与 AscendC 指令顺序一致）、NaN/Inf/空 Tensor |
| [../pitfalls.md](../pitfalls.md) | 比较+选择截断、floor 后减零点、掩码、尾块、空 Tensor、资源写死等 |
| [../../../generic/fake-quant-minmax.md](../../../generic/fake-quant-minmax.md) | 语言中立的 Nudge 公式、TF/CANN 子口径、不变量与判别义务 |

## 验证与边界

- AscendC 翻译基例：Ascend950DT_9582（npu:0）**80/80 active case 通过**（blackbox 26 / whitebox 19 / tdd 35）；另在 `n=6`（含 NaN/±Inf）、`n=1000`、`n=4097`、`n=10000`、`n=2e6`、`num_bits=16`、`narrow_range`、`num_bits=2` 上输出与独立 CPU Golden **逐位一致**（maxdiff=0，NaN 位置一致）。
- 本 example 只保留生产源码；完整 Golden/runner/testcase 与原始证据在项目交付目录，不在本目录重复。
- 仅覆盖属性驱动 per-tensor fake-quant（fp32、无 mask、无广播）。scale/zp 输入、MX、动态量化等场景不套用本基例。
