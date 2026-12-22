# 工作流索引

先确定用户交付的是公式、模型、trace 还是候选，以及希望得到的结果。实际任务从用户输入开始；学习如何运行和复评一个 case 时，可参考[最小 MatMul 示例](quickstart.md)。

| 用户输入与目标 | 工作流 | 交付 |
| --- | --- | --- |
| shape、精度与驻留边界，可附公式，求下界或有限批次时间 | [公式下界](perf-eval/lower-bound.md) | 按语义给必要工作量下界；给定候选后另列条件下界、梯形参考或有限排程提交时间 |
| 公共模型 ID 或模型目录，固定方案求耗时 | [性能评估](perf-eval.md) · [运行入口](python-api.md) | 同一完整 case 的耗时、范围、瓶颈 |
| 固定实现只调 tile、分核或缓冲；或比较不同实现结构 | [DAG 寻优](agent-dag-opt.md) | 分别按 `tune` 或 `explore` 评价，记录实际覆盖并复评 |
| 从公式新建或按指定实现复现 | [新算子建模](new-operator.md) · [分阶段设计](new-operator/design-workflow.md) | 默认比较可行实现族、等价 VF 和细阶段流水；复现和单点基线按限定范围 |
| 新建或修改 VF，或改变其分片 | [VF 成本](framework/vf-costs.md) · [Vec 计划](framework/vec-plans.md) | 逐调用记录编译预测或公式估算的来源，初筛可用指令流搜索 |
| 已有 trace 查空泡、或要求看 stage 连接 | [空泡分析](dag-bubble-opt.md) · [数据流图](dag-dataflow-graph.md) | 观察窗、等待依据或静态连接；要求验证假设时再安排对照实验 |
| 完整 case 的计算或 HBM 带宽利用率 | [MFU 与 MBU](analysis.md#完整-case-的-mfu-与-mbu) | 工作量、整机峰值、有效周期与指标 |
| 实现与模型联合优化，或搬运参数需要复校 | [联合寻优](joint-optimization/guide.md) · [搬运契约](framework/transfer-contracts.md) | 正确性、实测和模型反馈；按覆盖与偏差决定复校 |
| 将已有候选交给开发实现 | [设计交接](opmodel-design-gen.md) | 每个实现模板的设计、调用点、VF 函数体、回放和验收 |
| 硬件匹配、INI 与搬运参数 | [只读探测](hardware/read-only-probe.md) · [CANN 参数](hardware/cann.md) · [独立复校](hardware/transfer-calibration.md) | 记录 SKU、版本、声明、消费依据及资格 |
| 多实现族与跨形状方案 | [逐族搜索](model-opt/family-evolution.md) · [分派复验](framework/multi-case-search.md) | 逐族预算、覆盖与冻结策略在留出形状上的结果 |
| 审查模型或交付 | [共享验收](shared/acceptance.md) · [交付检查](shared/design-handoff.md#交付检查入口) | 逐项限定结论，核对模板、用例与运行身份 |

公式下界、固定方案、参数搜索和结构探索各自的完成条件见[性能评估](perf-eval.md)。接续任务保留已冻结的输入、硬件、成本和有效观察。

## 调用示例

```text
使用 ops-opmodel-toolkit，把这份算子公式建立成可运行的模型。
先确认完整 shape、数值语义和成本来源，先建立固定 case，再按预算比较可行实现和细流水，交付模型与验证记录。
```

```text
使用 ops-opmodel-toolkit，比较 work/my_operator 的合法 tiling、阶段和缓冲方案。
保存基线，说明实际搜索覆盖，并将候选应用回完整 case 复评。本轮只做模型。
```

```text
使用 ops-opmodel-toolkit，分析这份 trace 的 M pipe 空泡并生成数据流图。
只分析已有产物，给出定位证据与尚未确认的原因。
```

```text
使用 ops-opmodel-toolkit，根据这个模型和寻优结果生成 DESIGN.md，
区分模型排名、数值验证与设备实测，缺少证据的地方注明未验证。
```

```text
使用 ops-opmodel-toolkit，为这批 case 和多个实现模板生成设计交接文档。
总览列出 case 到模板、候选和证据的映射；每种实现模板分别写设计，
共享该模板的 case 逐项记录参数和边界，明确分派、回退及未覆盖范围。
```

联合优化可补充算子工程、原正确性标准、设备环境、计时边界与预算，按
[联合迭代流程](joint-optimization/workflow.md)推进；这些信息已有时直接复用。

## 环境与支持范围

模型仿真和搜索使用已安装的 OpModel wheel，已有 profile 的选择和覆盖见
[硬件配置](hardware.md)。涉及算子编译、正确性验证和设备计时时，使用项目的设备工具链。

各工作流按任务所需范围执行；联合优化中的偏差分析与校准要求见
[联合迭代流程](joint-optimization/workflow.md)。当前版本的接口和已知限制见
[能力矩阵](capabilities.md)。

## Vec 方案与预测任务

```text
使用 ops-opmodel-toolkit，将这段向量计算表达为显式程序，比较融合与拆分计划。
保存 VF 分区、调用域和尾块、缓冲与流水安排，区分单次预测和图总周期。
本轮仅交付方案与接口使用方法，不进行编译或设备测量。
```

由建模／DAG 寻优工作流进入[Vec 参考](framework/vec-plans.md)，设计交接继续使用原工作流。
建模前确认硬件，评估与搜索继承保存配置；已有 trace 分析保留原身份。
