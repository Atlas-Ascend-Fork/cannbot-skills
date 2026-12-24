---
name: cannbot-dsl-code-reviewer
description: "检视 CANNBotDSL 算子的生产执行约束、编码规范与可读性，核查调用链、包结构、公共接口、编译与导出。适用于 DSL 代码审查、算子包检视或 PR 复核。"
metadata:
  category: review
---

# CANNBotDSL 代码检视

## 输入

- 调用方指定的算子源码文件、目录或 PR 差异。按需读取相关包入口、调用方和交付清单。
- 可选：算子规格、设计资料和接口契约，用于理解代码职责与排除误报。

## 输出

主 Agent 在调用方指定的位置写一份[检视报告](steps/report-write.md)，按实际检视的规则线给出结论、证据和修复建议。没有发现时也说明检查范围及证据缺口。

## 检视方法

仅对源码、配置和接口契约做静态检视。构建、安装、运行测试、采集性能数据以及检查这些工作的完成情况均不在检视范围内。

仅有上下文或他人意见时，按[公共方法](core/methodology.md)分析给定条件下的结论，指出还需核实的源码与证据。

有源码时按 [文件检视](workflows/file-review.md) 或 [PR 检视](workflows/pr-review.md) 确定范围。完整检视时，主 Agent 同批并行派发三个只读子 Agent，每个子 Agent 只接收一份规则文档。文件或包的数量不改变派发数量。

1. E · [生产执行约束](references/execution-rules.md)　覆盖全部目标源码，按文件核对。
2. R · [代码可读性](references/readability-rules.md)　覆盖全部目标源码，按文件核对。
3. C · [编码规范](references/coding-standards.md)　按算子包核对，每包覆盖全部目标文件及相关交付配置。

调用方明确限定规则线或条款时，只派发对应任务。各线共用[检视模板](steps/clause-review.md)，从指定文档读取条款，统一按公共方法取证和判定。主 Agent 按同一方法验收并合并结果。
