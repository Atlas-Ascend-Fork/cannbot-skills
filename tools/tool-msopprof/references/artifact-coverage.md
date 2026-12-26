# 产物检查与工具能力对照

| 需要查什么 | msopprof 路径 |
|---|---|
| 档位、指标和字段 | 用本机 `--help`、`--list-sets` 核对能力。离线用 [lookup_metric.py](../scripts/lookup_metric.py) 查定义、单位、公式、依赖及平台差异。 |
| 采集目录 | 用 [inspect_collection.py](../scripts/inspect_collection.py) 列出 OPPROF 中实际生成的文件。根据相对路径区分同名产物，结合采集日志和 BasicInfo 对齐 launch。 |
| 设备与硬件信息 | 核对采集机型、逻辑设备、频率和 Block 覆盖。原始文件、字段名和判读方法见[设备信息](hardware-info.md)。 |
| 摘要与指标值 | 用 [inspect_csv.py](../scripts/inspect_csv.py) 查原始行和缺失值。结合基础信息和逐核编号确认同次执行，归档汇总用 [perf_summary.py](../scripts/perf_summary.py)。 [上板摘要](summary.md) |
| 流水与源码 | 用 [inspect_visualization.py](../scripts/inspect_visualization.py) 查二进制区段，独立的 `trace.json` 按轨道读取。交互式报告使用 [可视化指南](msopprof-visualization.md)。 [流水读取](timeline.md) |
| 高级分析 | 按瓶颈假设选择专项指标和重放模式，采集后按实际配置定位对应的文件、区段和字段。[选择专项采集](advanced-metrics.md) · [查专项指标的读取位置](summary.md#查专项指标) |

`HardwareInfo.jsonl`、`summary.jsonl`、`summary.db`、`.npu-rep` 和 `PerformanceHints` 使用 npu-compute 的产物契约。msopprof 的同类分析走它自己的 BasicInfo、CSV、trace 和可视化数据。报告中的缺项或 `NA` 保留原状态，不能解释为零。字段公式来自固定文档或源码版本；遇到同名字段与不同报表版本时先核对该版本口径。 [官方性能数据说明](https://gitcode.com/Ascend/msopprof/blob/6a12f17235dca12d62d632ab5e5117c76cb3bd44/docs/zh/user_guide/msopprof_performance_data.md) · [PMU 计算源码](https://gitcode.com/Ascend/msopprof/blob/6a12f17235dca12d62d632ab5e5117c76cb3bd44/csrc/op_profiling/profiling/device/data_parse/pmu_formulator.h)

## 补记采集环境

比较两次上板结果时，保留采集机器、CANN 与 msopprof 版本、可见设备和原始 BasicInfo。需要额外的 SoC、物理核或内存信息时，先查原始报告是否提供，再从实际执行采集的环境单独记录工具版本（如 `msopprof --version`）、设备查询（如可用的 `npu-smi info`）及所需的主机信息（如 `lscpu` 或 `/proc/meminfo`）。保持另附环境快照，保留工具命令、时间和原始输出来源。分析异地报告时，当前主机信息不能用来补写采集机器的配置。
