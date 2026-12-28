---
name: ops-kirin-perf-analysis
description: 当需要对 Kirin 端侧直调算子做性能诊断与瓶颈定位时使用（只读分析，不修改代码、不重新采集）。仅适用于 Kirin 端侧 SoC，不适用于 Atlas 数据中心芯片。
---

# 性能分析（Kirin）

## 0. 用途

只做性能诊断：按方法目录选择适用方法，逐 case 定位瓶颈，每个方法各自输出独立分析报告（`M1-pipeline.md`、`M2-IPC_vf.md`）。

## 1. 输入

每个 case 需要（且须对应同一版本）：

- `camodel_log`：原始 camodel 日志（`<camodel-root>/<case>/sim_log/` 或单 case `sim_log` 目录）；
- 算子源码（只读）：kernel、host/main、tiling、`cases.yaml`。

## 2. 分析流程

1. **检查证据**：核对每个 case 的 `camodel_log` 与算子源码 / `cases.yaml` 是否齐全、同版本。
2. **选择方法**：读取 [references/methods/INDEX.md](references/methods/INDEX.md)，按触发条件选择适用方法，不要默认全部跑。
3. **执行方法**：读取选中的 `references/methods/Mx-*.md` 并按步骤执行，记录指标与瓶颈证据。
4. **输出报告**：每个选中的方法按各自模板独立输出一份报告（见 §3）。

## 3. 输出

每个选中的方法按各自模板独立输出一份 Markdown 报告（不合并为同一份总报告；若外部 workflow 需要总报告，由调用方自行汇总）：

- **M1**：`M1-pipeline.md`（模板：[templates/M1-pipeline-report.md](templates/M1-pipeline-report.md)）+ 中间指标 `M1-camodel-pipeline.json/csv`；
- **M2**：`M2-IPC_vf.md`（模板：[templates/M2-IPC_vf-report.md](templates/M2-IPC_vf-report.md)）+ 中间指标 `M2-IPC_vf.json`；
- 中间产物可放在 `analysis/` 或 `evidence/` 下，不替代报告。

## 4. 文件结构

```text
references/methods/
├── INDEX.md                # 方法选择入口与触发条件（新增方法步骤亦见此文件）
├── _TEMPLATE.md            # 新方法模板（仅作者维护用，日常分析不读）
├── M1-pipeline.md          # 流水线瓶颈分析（入口）
└── M2-IPC_vf.md            # vector IPC_vf / 执行效率

templates/
├── M1-pipeline-report.md   # M1 独立报告模板
└── M2-IPC_vf-report.md     # M2 独立报告模板

scripts/
├── camodel_pipeline.py     # camodel_log → M1-camodel-pipeline.json/csv
└── compute_vf_ipc.py       # camodel_log → M2-IPC_vf.json
```

- `scripts/` 只做解析计算，瓶颈判断在各方法文件内完成。

## 5. 规则与边界

- **证据可溯源**：每个 case 核对同版本；每条瓶颈结论须引用 `case_id` + shape/dtype/分支 + 关键指标 + 源码位置，不能只写“向量化/调优”。
- **如实标注缺口**：严格区分观察、推断、未知；原因类推测属推断，只能记入报告「证据缺口」的推断条目，不得写入结论；缺失或不足的证据单独记入缺口，不把 `unknown` 写成“不可行”或“已收敛”，不用聚合指标掩盖单 case 问题。
- **方法隔离**：每个方法独立输出报告，不混写其他方法内容。
- **只读边界**：不修改源码、公开接口、golden、cases 或阈值；不重新采集、不更换用例。
- **职责边界**：不分析 Ascend NPU 上板产物（`op_summary_*.csv`、`PipeUtilization.csv`、`performance.json` 等使用 `ops-profiling`）；不定义外部 workflow 节点顺序，不做优化方案、实施、性能门禁或 PASS/FAIL 验收。
