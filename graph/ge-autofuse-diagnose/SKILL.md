---
name: ge-autofuse-diagnose
description: AutoFuse 功能问题诊断。触发：排查 AF 融合失败、CanFuse 决策异常、Brc-Reduce 功能异常、tiling 约束导致的编译失败、codegen 功能错误、融合 kernel 加载或执行失败；区分 GE 与 Inductor 入口，依据图、日志和生成代码定位最早异常。性能和精度问题不在本 Skill 范围内。
---

# AutoFuse 编译与融合内核诊断

## 依赖与边界

- 本 Skill 为诊断方法论，不包含可执行脚本；阅读已有文本产物无需 NPU 或第三方库。
- 日志搜索示例需要 Linux/macOS 的 Bash、grep；Windows 使用等价文本搜索，不直接执行 Bash 示例。
- 实际复现需要与用户版本匹配的 CANN、前端及目标设备，版本下限以用例和官方配套说明为准，不自动安装或升级。
- 不依赖 rca-tools、特定 Agent、固定工作区或机器。先由用户明确材料路径、源码路径与输出位置。
- 本 Skill 只处理功能链路：融合是否按功能预期发生、编译/加载/执行是否失败、图到 kernel 的功能契约是否断裂。性能劣化交给性能 Skill，数值误差、精度不一致和容差问题交给精度 Skill；本 Skill 不对性能收益或精度结论负责。
- AF kernel 名称仅为调查线索，不等于 AF 根因。GE 集成层、前端、AscendC、OPS、Runtime 和 SuperKernel 必须按证据定界。

## 触发条件

用户要求定位自动融合编译失败、融合结果错误、tiling/UB 异常、生成 kernel 加载或执行失败时使用本 Skill。
性能劣化、profiling 热点、融合范围收益和 DVM/Triton 性能比较交给 [ge-inductor-autofuse-analysis](../ge-inductor-autofuse-analysis/SKILL.md)；精度误差、数值不一致和容差分析交给专门的精度 Skill。本 Skill 不复制性能或精度规则，也不在这些问题上给出结论。

## 工作流程

1. **受理与定界**：按[输入输出约定](references/io-format.md)记录问题、原始用例、版本、入口及材料位置；区分事实、推断、待验证和阻塞。
2. **核齐产物**：按[产物清单](references/artifacts.md)标记每项为已有、缺失或不适用。缺少本分支必要证据时，先补采或说明阻塞，不凭残缺材料给唯一根因。
3. **分入口追踪**：按[诊断指南](references/diagnosis.md)分析 GE 的融合前后图或 Inductor 的 FX/AscIR/生成代码；不经过的阶段记为 N/A。只判断功能路径是否成立，不评价性能或数值误差。
4. **定位首个异常**：把日志、图节点、候选模板、实际 tiling 与生成 kernel 对齐。编译末端的通用错误不是根因证据。
5. **交叉验证**：检查代码版本与实际加载产物一致性；提出支持证据、反证条件与最小验证动作。重跑、安装、缓存清理等有副作用动作须取得授权。
6. **交付**：使用[报告模板](references/io-format.md)，逐项完成[约束与检查清单](references/checklist.md)。保留无法排除的组件与证据缺口。

## 使用示例

- “Inductor fuser.codegen 报错”：收集该次 FX/AscIR、生成源码与最早错误；GE CanFuse 图可为 N/A，不能编造 GE 阶段。
- “autofuse_xxx AIC ERROR”：进入融合 kernel 功能故障调查，不直接归 AF；核对输入契约、tiling、生成代码、运行时日志及配套版本。
- “融合结果比基线慢”或“结果有误差”：明确转交性能/精度 Skill，不在本 Skill 内归因。
- “只有一行 Optimize fail”：说明证据不足，列出缺失材料，不猜路径、不自动修改原始用例。

## 参考资料

- [产物清单与安全采集](references/artifacts.md)
- [GE/Inductor 诊断指南](references/diagnosis.md)
- [输入输出与报告模板](references/io-format.md)
- [证据约束与验收清单](references/checklist.md)
- [来源与迁移取舍](references/sources.md)
