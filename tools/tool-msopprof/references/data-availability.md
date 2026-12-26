# 上板证据覆盖与缺失判断

先按产物所在目录、运行日志和 OpBasicInfo 确认目标 launch。指标文件如果没有设备、进程或算子名列，从已核实的目录和同次采集记录确认这些身份，再查询单个文件。

检查任务耗时或逐核 Vector 活动占比时，按离线指南的 CSV 示例读取。用 `--field` 选列，`--max-rows` 只限制显示的原始行数，缺失值统计覆盖整个输入 CSV。[读已有上板结果](offline-metric-lookup.md#读已有上板结果)

| 现场证据 | 怎么处理 |
|---|---|
| 没有该指标文件 | 核对实际采集项、版本、SoC、replay 与工具日志。单凭缺文件不能判断原因。 |
| 指定列缺失 | 读取脚本报错。核对当前版本的实际表头、字段别名与采集项。 |
| `unknown` / `not_applicable` | `unknown` 表示目录缺少该列定义。`not_applicable` 表示该目录项不覆盖已解析的平台。两者描述字段定义的状态。 |
| `na` / `empty` | 分别统计原始 `NA` 和空单元格。结合公式依赖、采集配置、重放范围与日志确认原因。 |
| `valid` / 数值零 | `valid` 统计非空且非 `NA` 的值。保留零值，做数值运算时另核对类型、有限性和分母。 |

从 `rows[].values` 和 `rows[].line` 核对实际 Block、Sub-block 和行号。聚合前先对齐设备、进程、launch 和核类型。需要合并比率时按指标口径确认可加总的分子和分母。正式对比按父 Skill 冻结的协议执行。

需要补采时先确认缺项与瓶颈假设的关系，记录所需的指标和样本范围。优先使用 msopprof 支持的指标，能力不足时按父 Skill 路由到 msprof 补采。

[官方指标文档](https://gitcode.com/Ascend/msopprof/blob/6a12f17235dca12d62d632ab5e5117c76cb3bd44/docs/zh/user_guide/msopprof_performance_data.md)
