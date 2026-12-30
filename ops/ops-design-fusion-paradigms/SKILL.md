---
name: ops-design-fusion-paradigms
description: 为融合算子设计工作流提供分阶段 Python IR 编写规则、结构校验器和参考样例。由工作流在构建或审核各阶段 IR 时使用。
disable-model-invocation: true
---

# 融合算子设计范式

## 阶段导航

按当前产物选择阶段。各阶段目录下的 `RULE.md` 规定编写规则，`CHECK.md` 列出验收要求，`samples/` 提供样例。公共校验器与产物同名，文件名前加 `check_`。

| 步骤 | IR 产物 | 编写规则 |
|---|---|---|
| ① | `ir_after_dag.py` | [数学 DAG 与执行顺序](ir-stages/ir_after_dag/RULE.md) |
| ③ | `ir_after_preprocess.py` | [预处理](ir-stages/ir_after_preprocess/RULE.md) |
| ④ | `ir_after_tiling.py` | [切分算法与循环约定](ir-stages/ir_after_tiling/RULE.md) |
| ⑤ | `ir_after_p0.py` | [无 VF 计算流与 P₀ 基线](ir-stages/ir_after_p0/RULE.md) |
| ⑥ | `ir_after_vf.py` | [VF 融合与 P₁](ir-stages/ir_after_vf/RULE.md) |
| ⑦ | `ir_after_buffer.py` | [物理槽、最终切分、每核分区与 GM 交接](ir-stages/ir_after_buffer/RULE.md) |
| ⑨ | `ir_after_sync.py` | [同步](ir-stages/ir_after_sync/RULE.md) |
| 独立工具 | `ir_after_tag.py` | [IR 标注](ir-stages/ir_after_tag/RULE.md) |

⑧对⑦的物理 IR 做泛化验证。验证通过后，AscendC 路线按泳道添加同步，DSL 路线合并各泳道的物理 IR。

## 公共规范与验证

- 跨阶段约束见 [IR 原则](common/ir-principles.md)，IR 写法及 DSL 映射见 [IR 编写规范](common/ir-rule.md)。
- 编写算子验证文件时查阅[校验规范](validation/ir-check-authoring.md)和[闸门接口](common/gate_lib_spec.md)。
- 按范式组织的样例见 `samples/` 下的 `broadcast/`、`reduce/`、`broadcast_reduce/` 和 `matmul/`。

## Fusion 插件路径

- `{abs_skill}` 指派发参数中的主技能根目录 `ops-fusion-design`。
- `agents/` 相对于同次安装的 Fusion 插件根目录。源码检出时，插件根目录为应用仓的 `plugins-official/ops-fusion-design/`。

插件与共享技能分开检出时，设置 `FUSION_PLUGIN_ROOT` 为插件根目录的绝对路径。显式指定的目录必须有效。

| 验证任务 | Fusion 插件依赖 |
|---|---|
| ⑤、⑥ 使用物理计数的样例 | 主技能的 `references/buffer-analysis/`，可用 `BUFFER_ANALYSIS_DIR` 指定 |
| 预处理中的字符串 dtype、Tag 与同步前驱对照 | 主技能的 `resources/`，可用 `GATE_LIB_DIR` 指定 |
| `validation/vector_sample_checks.py` 的同步验证 | 插件的 `agents/design-sync-planner/scripts/` 和主技能的 `resources/` |

独立运行上述脚本时，先确认所需目录可用。缺少依赖时按报错补齐后重跑。仅运行本仓单测时，未安装插件可跳过依赖它的集成用例。
