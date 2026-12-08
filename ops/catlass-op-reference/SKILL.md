---
name: catlass-op-reference
description: CATLASS 算子六阶段开发工作流的 02 标杆生成。用于生成唯一 CPU 标杆并校准精度策略。触发：workflow 处于 reference 时。
---

# 02 标杆生成

## 阶段说明

| 输入 | 本阶段处理 | 输出 |
|---|---|---|
| 已验收的 `docs/api.md`（含主 case）、客户标杆或参考资料 | 接入或实现 CPU 标杆，确定精度判定口径 | `reference/reference.py`、`reference/definition.json`、`reference/precision-policy.json`、标杆验证记录 |

## 全程约束

- `reference/reference.py` 是唯一可编辑标杆源码；`definition.json` 必须由脚本生成，不单独编辑。
- 原样接入客户标杆时，02 只验证接入。算子泛化 shape 在 [05 的 V1 验证](../catlass-op-test/SKILL.md#泛化模式)执行。
- 精度阈值依据冻结的标杆语义和精度策略确定，不得为使被测算子通过而放宽。
- Agent 对照冻结接口核对计算语义、精度策略与所需运行证据，验收通过后自动推进，不等待用户逐阶段确认。缺少关键输入、参考结果冲突或需要改变冻结契约时仍须询问；程序校验通过不能代替语义核对或独立结果对齐。
- NaN、±Inf 等非有限值的语义错误（未允许却出现，或允许时位置和符号不一致）是独立失败项，不能被容差内元素占比 `matched_ratio` 掩盖。
- 旧证据失效后必须重新校准并验收，不能只更新文档版本号。

## 进入路由

| 当前状态 | 处理策略 |
|---|---|
| 算子 `reference / null` | 标杆生成：从“执行流程”中的步骤 1 开始执行 |
| 算子 `reference / reference_problem` | 标杆或精度策略修正：从“执行流程”中的步骤 1 开始执行 |

## 执行流程

确认已冻结的接口或家族语义有误时，记录证据并进入[准出路由](#准出路由)。

| 顺序 | 执行动作 | 完成标志 |
|---|---|---|
| 1 | 读取已验收的 `docs/api.md` 和其中引用的用户标杆或样例，按[标杆验证范围](#标杆验证范围)选择本次用例和所需知识。原件无法找回时只询问缺少的资料；主 case 缺失或未确认时交回 01。修正任务同时读取失败证据 | 资料齐备、主 case 已确认且适用于冻结接口 |
| 2 | 客户指定的 CPU 标杆与冻结接口一致时，原样接入 `reference/reference.py`；只有样例或公式时实现标杆。登记标杆自测或示例形状及其与主 case 的差异；需要独立对齐但没有示例形状时，按主 case 构造用例。修改已有标杆或精度策略前，按[证据有效性规则](../catlass-op-test/references/validation_rules.md#验收证据的有效性)暂停受影响的下游任务并标记失效证据 | 标杆来源、版本和改动范围明确 |
| 3 | 按输出 dtype、值域和 shape 校准 `reference/precision-policy.json`，明确比较区域及非有限值判定规则 | 精度判定与冻结接口一致 |
| 4 | 按[标杆验证范围](#标杆验证范围)复用证据或执行选定用例，将结果写入[标杆运行记录](templates/reference.md.template) | 对应范围验证通过 |
| 5 | 生成 `definition.json`，整理标杆、精度策略及 CPU 运行证据 | 产物齐备 |
| 6 | Agent 对照冻结接口核对 golden 的计算语义、精度策略和步骤 4 的接入或独立对齐证据，再按下方命令完成准出校验 | 未通过则返回对应步骤修正、补齐受影响证据后重验；均通过后自动进入[准出路由](#准出路由)，报告进展后继续执行 |

### 标杆验证范围

仅复制、改名或加透传包装的客户标杆按原样接入处理。优先复用有效证据；需要运行时按[标杆输出缓存](#标杆输出缓存)取本次输出。

| 条件 | 验证范围 |
|---|---|
| 客户测试报告或本工程已验收记录与当前源码版本、数值环境及依赖、工程调用方式、用例和判定规则匹配 | 引用可核对的结果。覆盖本次所需验证即可进入步骤 5，部分覆盖只补缺项；当前失败涉及的结论须重新验证 |
| 原样接入客户标杆，缺少可复用的接入证据 | 通过工程入口只跑一个最小合法 shape，优先用已有的小样例。自测脚本会遍历多组 shape 时，单独调用标杆函数或选中单条用例。核对输出数量、shape、dtype 及约定的状态更新，通过即结束本次接入测试 |
| 新写标杆，或适配改动了输入映射、计算、输出或状态语义 | 用客户原件或独立预期值对齐。新写标杆覆盖冻结接口，适配只验证受影响范围 |

步骤 4 本地运行失败时：

| 失败原因 | 处理方式 |
|---|---|
| 接入代码、自建标杆或适配实现错误 | 返回步骤 2 修正后复验。客户原件与冻结接口矛盾时，保留原件并向用户确认 |
| 比较区域、dtype 或精度策略配置与冻结接口不一致 | 已与独立结果一致的标杆保持原样，只修正步骤 3 的比较规则，再重跑步骤 4 |
| 依赖、路径等导致测试无法执行 | 修复执行条件，重跑执行流程步骤 4 |
| 参考结果冲突或计算语义不明确 | 立即询问用户，明确后继续 |

失败重试与询问时机统一按工作流入口的“失败与重试”执行。

修复后先复测失败用例，再补齐步骤 4 要求的验证范围。

从已确认的知识仓根目录读取：

- `knowledge/ops/shared/guides/testing/cpu_reference_alignment.md`：需要实现或独立对齐时读取。
- `knowledge/ops/catlass/guides/reference/precision_policy.md`：精度策略制定方法。

路径缺失时先修复依赖，不凭摘要补写方法。

步骤 5 的生成命令：

```bash
python scripts/generate_definition.py --source <reference.py> --template <definition.template.json> --output <definition.json>
```

步骤 6 的校验命令：

```bash
python scripts/validate_precision_policy.py --policy <precision-policy.json>
python scripts/validate_reference.py --source <reference/reference.py> --definition <reference/definition.json> --record <docs/reference/reference.md>
```

## 标杆输出缓存

仅复用证据时跳过缓存读写。02 需要实际运行时，将 [golden_cache.py](scripts/golden_cache.py) 所在目录加入用例运行器的模块搜索路径。`run_reference` 用独立输入副本执行 CPU 标杆，按输出名返回 NumPy 数组或 CPU Tensor（含更新后的状态）。`check_case` 执行步骤 4 选定的接入检查或独立对齐，失败时抛出异常。

```python
from golden_cache import cached_golden

golden = cached_golden(project, inputs, run_reference, outputs=output_names,
                       refresh=True, validate=check_case)
```

04、05 省略 `refresh` 和 `validate`，用同一接口取预期输出。传入全部实际输入、属性与初始状态；中间结果用 `target="T01/S0/观测名"` 区分，影响结果的额外源码和数值设置分别传 `dependencies`、`settings`。跨步计算从返回值接续状态。完整输入可以确定结果时才复用。期望报错、未固定随机性或检验原地别名行为的用例直接运行标杆。

仅当输入校验与试读输出的总耗时小于 CPU 重算耗时，才保留结果。耗时比较只计 CPU 标杆计算，02 的独立对齐另行执行。后续实际命中若已慢于或等于重算，返回本次结果并移除缓存。同输入规格及属性的后续用例直接重算；显式 `refresh=True` 可重新评估。

每个算子的结果归档与试写文件合计上限 **1 GiB**，空间不足时按最近使用时间淘汰，单条超限直接重算。缓存写入算子工程的 `reference/.golden-cache/`。缓存缺失、损坏或输入、标杆、已登记依赖变化会触发重算。源码变更后，运行器须加载新版本再计算。被测实现和精度判定仍按当前轮次执行。删除缓存目录可释放磁盘，下次按需重算。

## 准出路由

按步骤 6 的 Agent 语义核对与证据校验结果判定；正常验收不要求用户确认回执，首次开发与修正恢复均适用。提前交接只核对对应原因与证据。

| 结果条件 | 处理策略 | 转移事件 | 下一状态 |
|---|---|---|---|
| 发现已冻结的接口或家族语义有误 | 记录问题与受影响范围，交回 [01 接口确认](../catlass-op-interface/SKILL.md) 重新验收 | `interface_problem` | 算子 `interface / interface_problem` |
| 首次标杆验收通过 | 保留运行证据，将已验收的标杆与精度策略交给 [03 方案设计](../catlass-op-design/SKILL.md) | `reference_accepted` | 算子 `design / null` |
| 标杆修正重新验收通过 | 按[修正后的恢复规则](../catlass-op-test/references/validation_rules.md#标杆修正后的恢复)交回最早受影响阶段，保留未受影响进度 | `reference_accepted` | 恢复未完成的算子级 `design / null`，或进入 `template_execution / null` 并设置各受影响任务的返回状态 |

通过 `catlass-op-interface/scripts/transition_workflow.py` 执行表中的转移。
