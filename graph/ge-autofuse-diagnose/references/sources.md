# 来源与迁移取舍

## 来源

| 来源 | 用途与限制 |
|---|---|
| 用户提供的 cannbot-skills-wjq，commit `26a7b8f828996a0694376734721ef6cfe77d1bf8`，`rca-tools/skills/debug-af/` | 诊断流程、Brc-Reduce、CanFuse、tiling、产物与证据清单的迁移来源；不要求使用者访问个人仓 |
| 同一来源的 `rca-tools/subagents/component-analyzers/af-analyzer.md` | 提取职责边界，不迁移 Agent 权限、编排、基类或固定输出目录 |
| [graph-autofusion 官方仓](https://gitcode.com/cann/graph-autofusion) | AF 核心源码事实来源；定位时必须记录目标版本 commit |
| [TorchAir 官方仓](https://gitcode.com/Ascend/torchair) | Inductor AscendC 扩展、配置和 lowering 的版本核验来源 |
| [AutoFuse 官方说明](https://www.hiascend.com/document/detail/zh/canncommercial/latest/programug/graphdevg/autofuse_1_0004.html) | AutoFuse 功能背景；latest 文档不替代用户安装版本的契约 |

## 设计取舍

1. 新增独立功能诊断 Skill：既有 ge-inductor-autofuse-analysis 聚焦 profiling、融合范围及跨后端性能对比；精度问题由专门精度 Skill 负责；本 Skill 只聚焦 AutoFuse 功能链路故障，两者不复制知识。
2. 解除 rca-tools 耦合：输入直接来自用户，不要求 component-analyzer、_base_analyzer、固定模板或 newest 源码树。
3. 改正原规则“融合 kernel AIC ERROR 即 AF 根因”：名称仅用于调查路由，最终需证据排除替代组件。
4. 不迁入无版本限定的平台上限、固定目录及“失败一定回退”结论；统一按实际版本取证。
5. 保留源实践中有价值的 Inductor N/A 阶段和 gather 功能路径核验；删除公共算子扣除、性能收益及数值对拍口径，避免职责重叠。
6. 此次为方法论迁移，不新增运行脚本，也不自动安装工具或执行用户产物。evals 覆盖典型诊断决策，静态校验不等于 AI 行为评测通过。
