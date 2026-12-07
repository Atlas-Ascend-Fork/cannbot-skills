# LayoutTransform 范式 AscendC 语言适配层

> **层级**：AscendC 语言适配层（adapters/ascendc/）。与 [通用层](../../generic/index.md) 组合消费，语言路由见 [范式入口](../../patterns.md)。

## 定位与能力映射

本层承载 AscendC 实际 API、指令参数映射、代码组织、编译器约束与工程约定。平台能力真值以 [capability-mapping.md](capability-mapping.md) 为准；通用层能力依赖以谓词表达，冲突时以本文档真值为准并标注设计影响。

## 阅读路径

| 任务阶段 | 入口 | 内容 |
|---|---|---|
| 设计产出与自检 | [design-spec.md](design-spec.md) | 设计任务输入输出、全局自包含产出约束、章节知识来源映射、一致性检查 |
| TilingKey / TilingData 编码 | [overview.md](overview.md) | 模板分类摘要、TilingKey 定义与实际分发表、TilingData POD 定义与对应关系 |
| Tiling 前处理 | [tiling-preprocess.md](tiling-preprocess.md) → [../../generic/tiling.md](../../generic/tiling.md) | 平台信息 / 算子输入获取及校验、合轴落地要点；合轴与 ubAxis 算法在通用层 |
| 值依赖输入 | [value-dependency.md](value-dependency.md) | crops / paddings / offsets 等取值型输入的三处声明契约与回退策略 |
| 场景落地 | 通用层场景模型 → 命中模板：[templates/transpose/kernel.md](templates/transpose/kernel.md) / [templates/broadcast/kernel.md](templates/broadcast/kernel.md) / [templates/slice/kernel.md](templates/slice/kernel.md) | 栈位/维度 → 指令参数换算、CopyOut 判定、约束核对清单；隐藏 reshape 见 [../../generic/logical-axis.md](../../generic/logical-axis.md) |
| Kernel 骨架 | [kernel-fundamentals.md](kernel-fundamentals.md) | Layout 三区模型、AxisLayout、统一 Process 骨架、同步链、自查清单 |
| CopyIn 接口（DMA） | [datacopy-pad.md](datacopy-pad.md) | 栈式四层参数模型、间隙 vs 完整跨度、UB 32B 对齐、约束表 |
| CopyIn 接口（NDDMA） | [nddma.md](nddma.md) | NdDmaLoopInfo 数据结构、调用模板、典型场景、约束表 |
| 工程与编码约定 | [interface-conventions.md](interface-conventions.md) | 目录命名、REG_OP、Tiling/Kernel 基础设施硬约束、提交前自查 |
| Binary 编译配置 | [binary-config.md](binary-config.md) | DtypeByte 分组、字段表、标准/动态模板、产物数量 |

## 公共知识依赖

语言绑定的跨范式规则见 `common/`（语言互斥，只读命中语言相关条目）：

- [../../../common/datacopypad-rules.md](../../../common/datacopypad-rules.md) — DataCopyPad 函数原型、stride 两种语义、padding 陷阱
- [../../../common/nddma-rules.md](../../../common/nddma-rules.md) — NDDMA 能力清单与公共用法
- [../../../common/value-depend-process.md](../../../common/value-depend-process.md) — 值依赖通用流程
- [../../../common/cast-rules.md](../../../common/cast-rules.md) / [../../../common/sync-and-consistency.md](../../../common/sync-and-consistency.md) — 涉及 cast / 同步一致性时按需读取

## 消费规则

只读命中的本层与通用层。先经 [design-spec.md](design-spec.md) 明确产出约束，再按阅读路径展开当前问题需要的叶子文档；单个子问题最多展开 5 个叶子文档，仍未闭环则拆分为更小的子问题。能力未知时保留待验证并在产出中声明假设与验证义务，不默认换路。

## 参考实现

本范式暂无 example 目录；接入形态（`<<<>>>` 内核直调 / aclnn 注册）由上层工作流技能负责（本仓 `ops/ascendc-direct-invoke-template` / `ops/ascendc-registry-invoke-template`），不在本范式范围。
