# CLI 参考

先激活安装环境。以下 `python -m` 命令从已安装的 OpModel 包加载模块。

| 入口 | 主要参数 | 用途 |
| --- | --- | --- |
| `opmodel-assets list` | 无 | 列出可独立导出的模型目录；公共模型 ID 用 `list_models()` 查询 |
| `opmodel-assets export` | `--output DIR` | 向新目录导出硬件与清单中可独立导出的模型 |
| `opmodel MODEL` | `--output DIR`、`--hardware NAME_OR_YAML`、`--trace-slots` | 普通模型的固定配置仿真 |
| `python "$OPMODEL_SKILL_DIR/scripts/run_case.py" MODEL` | `--case FILE --output DIR [--plan FILE]` | 本 skill 教程提供的普通完整 case 调用脚本 |
| `python -m accel_model.app.case.native_case MODEL` | `--case FILE --set K=V --output DIR --trace` | 完整 case CLI，额外选项取决于执行模式 |
| `python -m accel_model.app.cli.split_run MODEL` | `--config FILE --out DIR --verify-simpy` | 分核方案评估或搜索 |
| `python -m accel_model.app.cli.dag_run MODEL` | `--config FILE --shape K=V --phases C1 --top-k N --replay-top N --out DIR --hardware NAME_OR_YAML` | DAG 参数和流水阶段搜索 |

`run_case.py` 是资料中的示例文件，不是额外安装的命令。当前普通 `opmodel` 支持
`--output`，省略时写入模型目录的 `output/`；`--case`、`--backend`、`--gates` 和
`--trace` 属于物理分支。普通完整 case 使用教程脚本或[Python API](python-api.md)。

分核和 DAG 搜索将实验 `name` 追加在 `--out` 后，例如 `--out work/dag` 与
`name: dag_demo` 对应 `work/dag/dag_demo/`。每次运行选择新的目录或实验名。

物理模型的 `--backend` 可选择 `simpy/replay/both`，`--gates` 是逗号分隔的检查名。
这些选项不适用于教程普通矩阵乘模型，具体边界见[仿真说明](simulation.md)。

## 进阶命令

```bash
python -m accel_model.app.cli.graph_search --help
python -m accel_model.app.cli.agent_search --help
```

它们分别提供图搜索和搜索会话，参数与模型支持域各有不同。先查看子命令帮助，
不能把一种搜索的配置直接传给另一种。

目标更新使用 `agent_search set-objective/rescore`，规则登记与搜索使用
`register-policy/search-policy`；规格与输出边界见[目标接口](framework/objectives.md)和
[规则接口](framework/policies.md)。这些子命令不适用于 `dag_run`。

公式生成入口为 `python -m accel_model.kernel.dag.gen MODEL`，要求模型提供
`definition/formula.yaml` 与 `definition/cube.yaml`，运行后会写入 `definition/dag.yaml`。
添加 `--check` 只比较生成结果与现有 DAG。教程模型直接提供 DAG，未包含这两份生成输入。
公式生成入口不提供 `--help` 参数。

使用 `accel_model.optimize.dag.reuse` 时，若出现
`AttributeError: 'tuple' object has no attribute 'name'`，保留版本、输入和报错。
分析本例请使用[周期统计和 trace](analysis.md)。

## VF 编译预测、指令流与图计划

`python -m accel_model.app.cli.vf_predict prepare` 读取 `--input` 指定的源码或 ELF 请求、`--hardware` 指定的硬件 YAML，将编译预测制品写入 `--output`。正式计费前按[VF 成本选择](framework/vf-costs.md)核对调用绑定及接受状态。

指令流的 `vf_stream_search search` 接收 `program` 与 `binding` 的 JSON，`replay` 读取冻结赢家或搜索报告。可运行的请求生成与命令见[VF 逐调用计时](framework/vf-costs.md)。

显式 Vec 的解析对照与有限计划搜索使用[Python API](python-api.md)的
`estimate_vf/search_vec_plans`，不要推测存在同名 CLI 或把 `vf_plans` 交给原生
`search_bundle`。用户实现的编译反馈通过[反馈接口](framework/compile-feedback.md)接入，
本工具集不提供通用编译命令。

## Skill 脚本与可回放实验

以下路径相对 `$OPMODEL_SKILL_DIR/scripts`，用 `python -IB` 从用户项目调用。脚本及资源随 Skill 提供，`python -m accel_model...` 的模块和硬件资源由已安装的发行包提供。

| 任务 | 调用与输入 |
|---|---|
| 检查版本和缺失接口 | [check_interfaces.py](../scripts/check_interfaces.py) 或 `--list` |
| 设计、检查与复核 | [validate_design.py](../scripts/new_operator/validate_design.py) 的 `init/check/prepare/review/status`，见[设计步骤](new-operator/design-workflow.md) |
| 定义与运行 | `new_operator/check_consistency.py`、`validate.py`、`verify.py`、`check_deps.py`，输入要求见[模型验收](new-operator/validation.md) |
| 估时 | `lower_bound/estimate.py INPUT` 和 `candidate_timing/estimate.py [--bound-only 或 --detailed] INPUT`，见[对照示例](perf-eval/lower-bound.md) |
| 分核与复用 | `model_opt/auto_partition.py`、`model_opt/check_evidence.py`，见[负载均衡](model-opt/load-balance.md) |
| 固定图细流水 | `python -m accel_model.app.cli.graph_search --experiment FILE --output NEW_DIR`，按[回放示例](new-operator/implementation-search.md)另用 `--replay-pipeline PLAN` |
| 算法族与分派 | 同一实验入口，冻结后用 `--apply-domain-policy POLICY --input INPUT --output NEW_DIR`，见[跨形状示例](framework/multi-case-search.md) |
| Bank 布局 | `python -m accel_model.app.cli.buffer_layout --manifest FILE --output NEW_JSON`，见[静态窗口示例](framework/bank-layout.md) |
| 利用率与空泡 | `diagnostics/mfu_mbu.py` 读取[完整 case](diagnostics/utilization.md)，`diagnostics/pipe_gaps.py` 读取[原始 trace](dag-bubble-opt.md) |
| 硬件 | `hardware/probe_hardware.py --offline`，生成与比对见[硬件准备](hardware-preparation.md)和[CANN 提取](hardware/cann.md) |
| 交付绑定 | `shared/validate_delivery.py`，见[检查命令](shared/design-handoff.md#交付检查入口) |
