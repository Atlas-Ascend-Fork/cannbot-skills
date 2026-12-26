# msopprof

查询指标含义、单位、公式、依赖或分析已有上板结果时，直接按 [离线指标查询与产物读取](offline-metric-lookup.md) 执行。需要上板采集或实施优化时，按下面的流程执行。

采集入口使用 ACLGraph 捕获或回放时，按 `ops-profiling` Skill 的「工具选择」使用 `msprof`，包括只分析图内单个算子的深度测试。

## 执行顺序

1. **确认目标。** 核对 CANN、SoC、设备、算子运行入口、用例及已有产物。定义一次目标调用包含的全部 Kernel。按工程原有构建和精度测试确认基线可用。
2. **采集基线。** 按 [CANNBot 上板指南](msprof-op-guide.md) 选择目标 Kernel 和版本支持的采集项。记录用例、构建身份和重放、预热条件。核对实际文件及 `OpBasicInfo.csv` 中命中的算子，必要时用 `perf_summary.py` 归档。已经采到同口径基线时，保留它供复测对比。
3. **诊断并实施。** 按 [离线指标查询与产物读取](offline-metric-lookup.md) 核对已有证据，再按 [上板指南的瓶颈定位流程](msprof-op-guide.md#step-5瓶颈定位与优化) 判断优化方向。覆盖不足时按 `ops-profiling` 的工具选择补采。修改后用原有用例和精度标准重新验证。
4. **复测并交付。** 按 [msopprof 对比流程](performance-comparison.md) 采集两版或离线复用已有结果。核对目标调用完整性，交付逐用例耗时、加速比、缺失证据和原始路径。已有专项数据可用来解释变化。

## 最小命令

以下命令从 `tools/tool-msopprof/` 目录执行，按任务选用。先确认 Ascend 设备、CANN 版本、可执行文件及其参数。单算子上板测试前先用 `msopprof --help` 核对选项。目标环境只提供 `msprof op` 时，用该入口替换采集命令中的 `msopprof`。

```bash
# 单 Kernel 上板测时示例，替换可执行文件及参数
msopprof --aic-metrics=BasicInfo --replay-mode=kernel --warm-up=5 --launch-count=1 \
  --output=./capture /path/to/runner

# 离线查询字段定义，本机无需 NPU
python3 scripts/lookup_metric.py --section PipeUtilization --field aiv_vec_ratio --platform A2
python3 scripts/inspect_collection.py /path/to/OPPROF

# 用已验证的两版采集计划正式比较
python3 scripts/compare_performance.py --plan /path/to/plan.json --out ./comparison
```

采集后验证 `OpBasicInfo*.csv` 中的 `Op Name`、`Device Id` 和实际命中次数。一次调用包含多个 Kernel 时，按真实名册确定采集范围。Profiler 失败或目标未命中时，先复核运行入口和日志；覆盖仍不足时按 `ops-profiling` Skill 的「工具选择」补采。已有两版原始采集可按[性能对比指南](performance-comparison.md)使用 `--offline`，并核对 `performance.json`、`performance.log` 和 `perf_report.md`。

## 采集与对比方式

| 目标 | 方式 |
|---|---|
| 只看测时趋势 | [同口径快速对比](performance-comparison.md)，计划设 `repeat: 1`，按单次采集结果报告。 |
| 验证调优收益 | [正式对比](performance-comparison.md)，每个用例的每版启动一次 `msopprof`。runner 默认在进程内执行 10 次目标调用，对比脚本按版本取中位数。 |
| 批量对比多个算子或设备 | [批量计划](performance-comparison.md#批量比较)，同一设备的计划串行，不同设备可用 `--jobs` 并行。 |
| 深度瓶颈分析 | 依据诊断缺口选择 Pipe、Memory、L2、资源冲突、Occupancy、Roofline、Source 或流水数据。使用相应版本支持的实际选项。 |

## 报告检查

| 任务 | 入口 |
|---|---|
| 确认可采集的指标 | 用目标环境的 `--help` 和版本支持时的 `--list-sets` 确认可用参数和采集档位。 |
| 离线查字段 | 用 [lookup_metric.py](../scripts/lookup_metric.py) 按指标组、字段和平台查 CSV 定义，也可查可视化区段字段。 |
| 采集指定算子的性能 | 按 [msprof op 指南](msprof-op-guide.md) 确认目标程序、设备、Kernel 和输出路径，验证实际命中与产物。 |
| 分析已有报告 | 按 [产物检查](artifact-coverage.md) 找到实际文件，从基础信息核对算子、设备、进程和频率，再对照同次采集的专项指标。需要生成摘要或归档时使用 [perf_summary.py](../scripts/perf_summary.py)。 |
| 对比优化前后 | 先核对候选和基线的功能结果，再用 [msopprof 对比流程](performance-comparison.md) 采集或读取两版数据，汇总逐用例耗时和加速比。 |
| 输出上板分析报告 | 解读实测结果、诊断瓶颈或交付调优结论时，用 [Markdown 报告模板](../assets/analysis-report-template.md) 按实际产物填写适用小节。在「数据可用性」记录证据缺口与需要的补采工具和指标，在「结论」写清优化方向和复测指标。 |
| 提供采集命令 | 用户只问采集用法或处于采集前排障时，交付适用条件、最小命令、预期产物和待补输入。 |
| 输出交互式 HTML | 按[高频问答](#高频问答)说明已有采集目录和可上板算子工程两种入口。用户另行询问加速比时再进入对比流程。 |

报告记录源码与构建版本、目标进程和 launch，引用实际文件的行号或区段偏移。分别标注真机 Task 耗时、仿真时间和工具运行时间的来源。

需要选择工具、跨工具补采或进行仿真时，按 `ops-profiling` Skill 的「工具选择」执行。在报告中注明目标调用未命中、原始文件缺失或字段缺失的具体情况。原始值为 `NA` 时保留该值，零仅用于实测为零的指标。

## 高频问答

**怎么生成交互式 HTML 性能报告？** 从 `ops-profiling` 读取 [msopprof HTML 可视化指南](msopprof-visualization.md)，再根据手头的输入选择入口。

- 已有含 `collection_manifest.json` 的采集目录时，用 `run_pipeline.py --mode visualize` 直接重渲染。
- 有可上板 replay 的算子工程时，用 `run_pipeline.py` 做最小采集并生成报告。

`msprof_profile_run.sh` 生成的普通 `PROF_GROUP_*` 归档不能直接用于此渲染流程。

优化前后的加速比按 [逐用例对比流程](performance-comparison.md) 单独交付。

## 本地自测

从 cannbot-skills 仓库根目录验证离线指标查询和性能对比，NPU 上板实测另行核对逐 launch 样本及设备、版本、频率和重放条件。指标解释以目标平台的原始字段、官方文档及本机 CLI 为依据。

```bash
python3 -m pytest -q tools/tool-msopprof/tests
```
