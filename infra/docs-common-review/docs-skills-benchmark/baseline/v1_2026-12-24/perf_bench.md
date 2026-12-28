# 耗时基线快照

- 生成时间：2026-12-24T03:30:11.129Z
- 运行标签：v1_首建档
- 数据来源：docs-common-review-result.json
- 执行完备性：无失败检查项
- 环境注记：耗时基线仅在同环境可比（机器、CPU 负载、网络、缓存状态）；建档流程见 README"耗时基线建档"
- 计时单位：毫秒（ms），取自聚合报告 summary.check_timing_ms
- 竞态注记：compliance-check 与 aicheck 墙钟含共享 intermediate/ 目录清理竞态触发的确定性重建与重新合并耗时（分钟级抬升，处置方式见 baseline_meta.md 环境事件披露第 4 条；后续同环境复测连续显著低于本值时属预期，建议复测后刷新）；punctuation-check 为竞态触发方，未受影响
- 环境绑定：本机 Windows / PowerShell 5.1 / node v20.19.2；模型项为 subagent 墙钟（含派发排队），脚本项为命令计时

## 逐项耗时（毫秒）

- AICheck：1611553ms（约 26.9 分钟）
- codespell-check：1033ms（约 1.0 秒）
- compliance-check：1321708ms（约 22.0 分钟）
- filename-check：86ms
- link_validity-check：1140ms（约 1.1 秒）
- markdownlint：509ms
- punctuation-check：732988ms（约 12.2 分钟）
- resource-existence-check：486ms
- tag-closed-check：495ms

## 端到端墙钟（用户体验等待时间）

- **口径**：首个检查派发 → 聚合产物落盘。全量模式并发编排下 ≈ **max(模型项墙钟) + 脚本项(秒级，被模型项掩盖) + 聚合收尾(秒级)**——逐项之和不是用户等待。
- **v1 建档轮端到端 ≈ 27 分钟**（= aicheck 26.9 分钟最慢项，含竞态重建的真实等待）。
- 跨环境参考：隔离环境复测轮实测 ≈ 19.6 分钟（三项同批派发同批返回，批次上界即端到端）——跨环境/负载不可比，仅量级参考。
- 获取方式：三项同批同返轮次直接取批次墙钟；独立计时轮次取 max(模型项)；hub run-record 应记录首派发时间戳与聚合完成时间戳以便精确计算。

