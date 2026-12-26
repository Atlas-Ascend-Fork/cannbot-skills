# 离线指标查询与产物读取

## 查字段定义

在 `tools/tool-msopprof/` 目录执行。离线脚本使用 Python 标准库和本地数据。

```bash
python3 scripts/lookup_metric.py --section PipeUtilization --field aic_cube_ratio --platform A5
python3 scripts/lookup_metric.py --section L2Cache --field 'aic_read_hit_rate(%)' --platform A5
python3 scripts/lookup_metric.py --source visualization --section Roofline --field point
```

CSV 目录覆盖 A2、A3、A5。知道平台时传 `--platform`，脚本会选出对应的公式和依赖。平台未知时保留目录中的 `platform_details`，结合采集机型和实际 CSV 表头再确认。机器可用的参数和采集档位以对应版本的 `--help`、`--list-sets` 为准。 [指标字段目录](../assets/metric-catalog.json) · [设备信息](hardware-info.md)

## 读已有上板结果

先扫描采集目录，再将示例路径替换为目标算子本次调用的实际文件。以下命令分别读取任务耗时、逐核 Vector 活动占比和 Roofline 实测点。

```bash
python3 scripts/inspect_collection.py /path/to/OPPROF
python3 scripts/inspect_csv.py /path/to/OpBasicInfo.csv --field 'Task Duration(us)' --max-rows 10
python3 scripts/inspect_csv.py /path/to/PipeUtilization.csv --field aiv_vec_ratio --max-rows 20
python3 scripts/inspect_visualization.py /path/to/visualize_data.bin --feature Roofline --field point
```

1. 从目录清单定位目标结果。用基础记录、采集日志和相对路径对齐算子、设备、进程和 launch。只有一条有效记录时可能没有原生 `summary.csv`。 [上板摘要](summary.md#查算子任务摘要)
2. 合并多个 CSV 的逐核读数时，先核对记录粒度。报告注明实际字段、原始行号和缺失情况。[逐核记录的对齐规则](onboard-metric-interpretation.md#记录粒度与对齐) · [数据可用性](data-availability.md)
3. 对 `visualize_data.bin` 按区段、特性或字段读取原始结果。引用读数时记录 `section`、`offset` 和字段路径。上板流水也可能独立保存为 `trace.json`。 [专项分析](advanced-metrics.md) · [流水读取](timeline.md)
4. 给出瓶颈判断时，结合 Task 耗时、工作量、逐核指标和同范围流水。比较基线与候选时沿用同一用例和采样口径。 [性能对比](performance-comparison.md)

字段目录、离线读取脚本及其回归测试移植自 msagent `f5b8eeb84ecd6ffcf2dc1e4830181c666f002b3c` 的上板采集 Skill。移植的 Python 文件保留上游版权和 Mulan PSL v2 许可声明。 [上游 Skill](https://gitcode.com/Ascend/msagent/tree/f5b8eeb84ecd6ffcf2dc1e4830181c666f002b3c/skills/operator/msopprof-onboard-profiling) · [上游许可证原文](../licenses/msagent/LICENSE.txt)
