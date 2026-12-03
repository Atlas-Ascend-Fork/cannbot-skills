# EleWise 范式 AscendC 语言适配层

> **层级**：AscendC 语言适配层（adapters/ascendc/）。与 [通用知识层](../../generic/index.md) 组合消费，语言路由见 [范式入口](../../patterns.md)。

## 定位与能力映射

本层承载 AscendC 实际 API、TilingData 具体形态、切分与 kernel 落地。平台能力真值以 [capability-mapping.md](capability-mapping.md) 为准；通用层能力依赖以谓词表达，冲突时以本文档真值为准并标注设计影响。

## 阅读路径

| 任务阶段 | 入口 | 内容 |
|---|---|---|
| 设计产出与自检 | [overview.md](overview.md) → [templates/base/tiling.md](templates/base/tiling.md) | 核对 TilingData 的 Host/Kernel 对应关系、片上存储大小及切分后处理完整性 |
| TilingKey / TilingData 编码 | [overview.md](overview.md) | TilingKey 不涉及声明、TilingData 定义与对应关系、术语与模板摘要 |
| Tiling 落地 | [templates/base/tiling.md](templates/base/tiling.md) → [../../generic/tiling.md](../../generic/tiling.md) | 多核/UB 切分公式落地、整体切分伪码、升精度分支 UB 预算、切分后处理 |
| Kernel 落地 | [templates/base/kernel.md](templates/base/kernel.md) | Process 骨架（首/尾 block 判定）、核偏移、CopyIn/Compute/CopyOut 约定 |
| 能力真值 | [capability-mapping.md](capability-mapping.md) | 谓词真值表（对齐粒度、最小开核数据量等） |

## 公共知识依赖

语言绑定的跨范式规则见 `common/`（只读命中条目）：

- [../../../common/cast-rules.md](../../../common/cast-rules.md) — 升精度分支（FP16/BF16 → FP32）Cast 链规则
- [../../../common/vf-programming-rules.md](../../../common/vf-programming-rules.md) — VF 编写公共规则（Compute 阶段按需）
- [../../../common/datacopypad-rules.md](../../../common/datacopypad-rules.md) — 搬运与对齐公共规则（CopyIn 阶段按需）
- [../../../common/sync-and-consistency.md](../../../common/sync-and-consistency.md) — 同步公共规则（按需）

## 消费规则

先读本 index 阅读路径，再按需展开叶子文档；单个子问题最多展开 5 个叶子文档，仍未闭环则拆分为更小的子问题。能力未知时保留待验证并在产出中声明假设与验证义务，不默认换路。

## 参考实现

本范式暂无 example 目录；接入形态（`<<<>>>` 内核直调 / aclnn 注册）由上层工作流技能负责（本仓 `ops/ascendc-direct-invoke-template` / `ops/ascendc-registry-invoke-template`），不在本范式范围。
