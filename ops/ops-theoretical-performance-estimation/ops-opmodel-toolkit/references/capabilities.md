# OpModel 能力与限制

本表说明 OpModel 的调用入口与使用范围，具体模型、后端和字段组合以已安装包的接口为准。
软件合成示例不代表设备预测精度。

| 能力 | 安装后的入口 | 功能说明 |
| --- | --- | --- |
| 六阶段设计、声明对照与交付检查 | Skill 内 `scripts/new_operator`、`scripts/shared` | [设计草稿](new-operator/design-workflow.md)、[交付文档与绑定](shared/design-handoff.md)；结构通过不能证明数值、设备精度 |
| 理论下界和候选估时 | `lower_bound/estimate.py`、`candidate_timing/estimate.py` | [计算口径](perf-eval/lower-bound.md)不同，详细模式需匹配的 VF 代价与运行环境 |
| 自动分核与评价复用 | `model_opt/auto_partition.py`、`check_evidence.py` | 按[分核入口](model-opt/load-balance.md)核对独立或共享资源，记录缓存失效依据 |
| 多实现族、分派与流水 | `graph_search --experiment` | [跨形状重建](framework/multi-case-search.md)、[获选计划回放](framework/fine-pipeline-search.md)，受图和后端支持范围约束 |
| VF 联合搜索、跨核归约与布局 | `search_joint_vf`、`search_native_reductions`、`buffer_layout` | [VF 复评](framework/vf-joint-search.md)需匹配编译环境；[归约](framework/cross-core-reduction.md)、[静态布局](framework/bank-layout.md)分别保存支持范围 |
| 诊断与硬件 | Skill 内 `scripts/diagnostics`、`scripts/hardware` | [利用率](diagnostics/utilization.md)、[空泡](dag-bubble-opt.md)、[离线 INI](hardware/cann.md)可分别使用，设备查询、库读取和复校按需选择 |
| 用户自定义 YAML 模型 | `opmodel <模型目录>`、`run_native_case` | Cube/Vector 模型、CLI 和 Python 入口、硬件及成本注入 |
| 按名运行内置模型 | `list_models`、`describe_model`、`simulate_case` | 查询输入与硬件约束，返回完整 case 的周期、时间和范围 |
| 原生模型 / Python hooks | Skill 随附示例或用户模型目录 | 分核与 DAG 搜索使用可编辑模型及 hooks |
| Python Stage | `Stage.build(context)`、`ProgramBuilder` | 输出 DAG 声明；支持普通与物理输入，变换限制见 [Stage 接口](new-operator/python-stages.md) |
| 公式生成 | `python -m accel_model.kernel.dag.gen` | 需要公式与 Cube 声明文件，输入要求见 [CLI 参考](cli.md) |
| buffer 复用分析 | `python -m accel_model.optimize.dag.reuse` | 入口保留；当前矩阵乘示例存在兼容问题，见下文 |
| 编译 / 校验 | `model.physical.compile_case`、声明式 gates | 容量、分配、区域、数量、运行时及错误拒绝 |
| 仿真 / 报告 | SimPy、Replay、原生/物理入口 | trace、周期、指令统计、Case/Pipe/Instruction CSV |
| 分核搜索 | `python -m accel_model.app.cli.split_run` | 多核候选排名及 SimPy 复核 |
| DAG 参数搜索 | `python -m accel_model.app.cli.dag_run` | 多候选、Replay、最优模型与 trace |
| 图搜索 | `python -m accel_model.app.cli.graph_search` | 动作发现、候选生成、图 checkpoint 与恢复 |
| 有限存储/布局候选 | `NativeSeed`、`discover_sites`、`construct_discovered` | 显式输入、有限选择域与候选导出，见[图搜索接口](framework/graph-search.md) |
| 搜索会话 | `python -m accel_model.app.cli.agent_search` | 基线/候选评分、预算、排名、关闭及报告 |
| 外部目标与重评分 | `agent_search set-objective` / `rescore` | 用户目标、有效观察复用与资格边界，见[目标接口](framework/objectives.md) |
| 多 case 统一规则 | `agent_search register-policy` / `search-policy` | 需要用户适配器、有限域及完整 case 评价，见[规则接口](framework/policies.md) |
| 场景与有界控制 | `cases[].scenario`、`ControlFlow` | 适用图模型的输入与路径；不表示所有模型已接入，见[运行时控制](framework/runtime-control.md) |
| VF 编译预测 | `vf_predict prepare`、`vfmodel_compiled` | 匹配的单 AIV 调用制品可离线回放，缺少预测环境时的计费选择见[VF 成本](framework/vf-costs.md) |
| VF 指令流初筛／对照 | `evaluate_program`、`vf_stream_search search/replay` | 单 AIV 实际分片计时、预算内寻优及赢家复评，见[VF 成本](framework/vf-costs.md) |
| 解析对照／Vec 计划 | `estimate_vf`、`search_vec_plans` | 程序、参数与有限计划的条件预测；见[Vec 接口](framework/vec-plans.md) |
| 有限变换搬运 | `move.transform/gm_strides` | ND/NZ、窗口、跨步及对应路径限制见[搬运契约](framework/transfer-contracts.md) |
| 用户实现编译反馈 | `validate_compile_evidence`、会话反馈接口 | 工件与构建身份核对，独立于模型和设备资格，见[编译反馈](framework/compile-feedback.md) |
| 数值校验 | `model.validation.score_case`、语义/执行声明 | 普通聚合或物理范围；需独立执行用例，量化/NZ 支持域见[数值接口](framework/numeric-execution-validation.md) |
| 硬件 / 搬运分析 | 硬件 YAML、`gm_read` 等入口 | 资源导出、硬件 profile 与搬运参数分析 |

当前版本不提供可独立使用的完整 L2 地址级对拍。
上板测量、VF 真实性能证据和设备工具链也不由 wheel 直接提供。

如果 buffer 复用分析报 `AttributeError: 'tuple' object has no attribute 'name'`，
记录实际版本与输入，改用本例的公开运行产物分析。
完整 case 仿真、分核搜索和 DAG 参数搜索可按教程使用；结果分析采用周期统计和 trace。

用户资料包含[模型配置参考](model-reference.md)、[Python API](python-api.md)、
[CLI](cli.md)和[可编辑模型](../assets/examples/matmul/README.md)。
文档和示例随本 skill 统一交付，阅读顺序见[使用指南](index.md)。
安装后可以在用户目录中开发模型，通过发行包提供的接口运行仿真、分析和寻优。
仿真内核、模型执行和优化算法以二进制扩展交付。

按任务选择分核搜索、DAG 参数搜索、图搜索或搜索会话；具体参数见 [CLI](cli.md)
和[工具路由](joint-optimization/tool-routing.md)。调用前核对包版本和对应入口，
缺少入口或遇到不支持的配置时保留报错与最小输入，按[故障排查](troubleshooting.md)处理。
