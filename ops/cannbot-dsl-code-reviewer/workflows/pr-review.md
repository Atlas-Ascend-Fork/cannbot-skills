# PR 检视场景（轻量流程）

## 触发
检视 PR、review MR、merge_requests/\d+、pull/\d+

## 依赖托管

PR 上下文拉取（clone/checkout/diff/token）**全权托管 infra 家族 skill**：

- 首选 `infra/gitcode-pr-handler`（PR 处理全流程，含上下文拉取与回评）
- 退化 `infra/gitcode-toolkit` 的 `scripts/fetch_pr_context.py`
  （一站式：clone → checkout PR → merge-base → diff 统计）

**依赖检查**：两者都不存在 → 通知用户"PR 检视依赖 infra 家族的
gitcode-pr-handler / gitcode-toolkit skill，请先安装"，停止执行，
不要临时拼装拉取命令。Token 解析同样交给 infra 家族处理。

---

## 编排

### 阶段 0　拉取上下文

调用 infra 家族获取：`work_dir`（PR 源码目录）、`merge_base`、
`changed_files`。

### 阶段 1　圈定检视范围

从 `changed_files` 识别算子源码、包入口及 Native/AOT 交付配置。记录变更行、删除和重命名，按新旧路径与清单条目定位受影响的算子包。共享清单只检查受影响的条目。仅修改 `packaging/native/operators.json` 也要进入编码规范检视。

测试与文档可用于核实包名、导入方式和公开契约，不作为生产执行路径。若仅修改相关测试中的算子导入，按包核对导入边界。无适用变更时说明范围并结束。

### 阶段 2　按变更文件与算子包检视

复用[文件检视](file-review.md)阶段 1 的并行派发、覆盖核对和去重流程。完整检视只派发一批三个子 Agent。将全部受影响的包和变更文件作为检视范围，向各任务传入相同的 diff 区间及增删、重命名信息。只有交付清单或测试导入变更时，仅派发编码规范检视，限定在受影响的包和变更内容。

主报告须定位到引入问题的变更。例如新增实现却漏改清单，引用新增文件的变更行和清单对应条目。仅删除时引用基线原文与删除区间，标明旧路径。纯重命名引用 diff 中的新旧路径，禁止编造行号。与变更无关的历史问题标 `out_of_diff: true`，仅进附录。

### 阶段 3　撰写报告

按 [报告写法](../steps/report-write.md) 输出到指定位置，默认使用
`./{算子名}_pr{number}_review_report.md`，头部注明 PR 链接与
merge_base；out_of_diff 历史问题只进"上下文观察"，不进统计。

沿用文件检视阶段 2 的报告要求，保留影响本次变更结论的证据缺口与未完成项。

### 回评（可选）

回评也交给 infra 家族（gitcode-pr-handler / toolkit 的评论工作流）。
**未经用户明确确认，禁止向 PR 提交任何评论。**

---

## 约束

- 只统计由本次变更引入且有 diff 依据的发现。
- 回评必须经用户确认
