# 耗时基线快照

- 生成时间：2026-11-28
- 运行标签：2026-11-28 全量重跑
- 版本追溯：[align_metrics.md](./align_metrics.md)
- 环境注记：耗时基线仅在同环境可比（机器、CPU 负载、网络、缓存状态）；重建流程见 README"耗时基线建档"
- 计时单位：毫秒（ms）

## 逐项耗时（毫秒）

- AICheck：48353ms（约 48.4 秒；脚本 84ms + LLM 参考 48269ms）
- codespell-check：1093ms
- compliance-check：381625ms（约 6.4 分钟；脚本 625ms + LLM 参考 381000ms）
- filename-check：84ms
- link_validity-check：532ms（--disable-external）
- markdownlint：541ms
- punctuation-check：381686ms（约 6.4 分钟；脚本 686ms + LLM 参考 381000ms）
- resource-existence-check：535ms
- tag-closed-check：534ms
