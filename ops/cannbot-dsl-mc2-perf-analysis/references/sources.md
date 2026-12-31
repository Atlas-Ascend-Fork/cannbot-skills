# 版本和证据来源

| 要核实的内容 | 首选依据 | 使用边界 |
|---|---|---|
| DSL 调用、编译版本与实际启动入口 | [CANNBot DSL 社区仓](https://gitcode.com/cann/cannbot-dsl)、当前安装包、算子源码和构建收据 | 用 `python3 -c 'import cannbotdsl as d; print(d.__version__, d.__file__)'` 核实本地版本。graph.py 的 OPS 是识别集合，不代表所有版本的 API 清单 |
| Pipe 和 Instr 选项 | CANN 环境内 `command -v msopprof`、`msopprof --help` 及该版本导出文件 | CANN 9.3.0 帮助中列有 PipeTimeline、InstrTimeline、--instr-timeline-pipe 与 --replay-mode。先核实本机支持的取值，再依[采集说明](profiling.md)运行，不能据此推断每个芯片都能重放 |
| 设备与通信 | MC2 样例（AllToAllQuantMatmul）所用版本的源码与构建记录、实际 Rank 映射、通信协议及各轮精度记录 | DSL 0.8.5、950DT 的四卡应用回放经验仅适用于所测配置。URMA 外部状态由应用核验。设备启动和输出一致性需要另行取证 |
| 字段、关联与校时 | [数据契约](schema.md)、scripts/dependency.py、scripts/correlation.py 和 tests/test_evidence.py | 本工具的协议约束。双端校时只用于已覆盖的 0/1 对。独立时钟、重复 PC 和丢失标记不能依赖时间邻近消歧 |

每次记录源码版本、工具版本、命令、产物摘要、输入形状与采样范围。版本变化先用最小导出检查单位、字段和事件类型。无法证实的行为标记为未知。设计期调度选型由 cannbot-dsl-op-design 处理，通用采集与性能指标由 ops-profiling 处理。
