# 从语义到固定基线的分阶段设计

[返回新建算子](../new-operator.md) · [复核与修订](design-review.md) · [正式定义规范](../framework/yaml-operator-schema.md)

目标是把当前阶段的输入、输出和检查点固定下来。先明确本次设计与验证的范围，按[安装说明](../install.md)设置工作区。每步只读取原始需求、已通过的上游材料与本步模板。检查失败先修正本步或上游，禁止靠删除约束、抄写预期结果或预选赢家继续。

## 准备一次任务

`TASK_ID` 是本次任务的新目录名，`SEMANTICS` 指向用户提供或已核实的原始语义文本。只有对话输入时可将原文通过标准输入传给 `--semantics -`。省略时先补齐生成的 `semantics.txt`，保留原文与推导的区别。

```bash
S="$OPMODEL_SKILL_DIR/scripts/new_operator"
PLAN_DIR="$OPMODEL_WORKSPACE/plans/${TASK_ID:?请设置任务名}"
python -B "$S/validate_design.py" init "$PLAN_DIR" --semantics "$SEMANTICS"
```

`init` 拒绝覆盖已有目录。恢复任务时使用原目录，自上次复核后有修改先运行 `status`。所有步骤由当前 Agent 或设计者填写，脚本只准备空表、检查结构、记录修订。未知的证据写明缺口和补证办法，不能虚构硬件、容差、带宽或测量结果。

## 先固定两份共享材料

1. 填写 [contract.yaml](../../assets/templates/design/contract.yaml)。逐项抄录完整接口，`role` 取 `input`、`param` 或 `output`，形状用字符串如 `"[M, N]"`。状态拆为读前与写后版本。按依赖顺序列出每个 `result` 的读取、公式、计算精度和舍入，所有输出都要有来源。将掩码、空域、越界、索引、别名等规则及其可观察结果写入 `rules`。硬件与容差在原文明确出现时摘录原文，否则填 `null`，实际建模硬件另按[硬件准备](../hardware-preparation.md)核实。
2. 独立算出小输入、边界、能区分错误写法的反例。每个 `checks` 条目写出输入、预期值与观察的 `result`，数值、公式、预期均写成字符串。先检查 `contract`。
3. 填写 [candidates.yaml](../../assets/templates/design/candidates.yaml)。只设一个 `baseline`。按算法、数据流、并行、复用、存储或依赖的实际差异划分实现模板。仅改变 tile 值或槽数的方案留给模板内搜索。每项写适用域、预期收益、新增成本和风险。用字母或数字开头的短 ID，可含 `_`、`-`。排除项填具体原因，活动项保持 `excluded: null`。只有一行时写明 `single_reason`。检查后运行 `prepare`，它只补缺少的文件。

```bash
python -B "$S/validate_design.py" check "$PLAN_DIR" --stage contract
# 语义通过后再完成候选清单
python -B "$S/validate_design.py" check "$PLAN_DIR" --stage candidates
python -B "$S/validate_design.py" prepare "$PLAN_DIR"
```

## 逐模板完成四步

每个活动模板在 `$PLAN_DIR/templates/$TEMPLATE_ID/` 中单独推导。每填完一份就运行下方命令，`STAGE` 依次取 `topology`、`partition`、`storage`、`execution`。检查会重读上游。省略 `--template` 时覆盖所有活动模板。

```bash
python -B "$S/validate_design.py" check "$PLAN_DIR" --template "$TEMPLATE_ID" --stage "$STAGE"
```

### 1. 从就绪条件推导拓扑

填写 [topology.yaml](../../assets/templates/design/topology.yaml)。按能够独立发射、完成、交接的粒度切 stage。每个 `steps` 列出本阶段实现的契约结果名，允许一步分解到多个阶段。搬运可无算术步骤。读取输入或已生产的唯一版本，写入新版本，最终写回使用契约输出名。由读写关系导出直接前驱，`after` 只补非数据依赖。每个输入及中间结果都应能说明消费者。

跨任务读取单列到 `cross_task`，写生产者、消费者、值、正偏移以及首任务初值或跳过条件。同一任务也读取该值时才同时列入 `reads`。检查每个分支的初始化、末任务排空及所需信号，实际代次留给调度验收。

### 2. 从总输入推导分核

填写 [partition.yaml](../../assets/templates/design/partition.yaml)。以已核实的硬件、`run.split_strategy.rule`、`split.task_space.axes` 名称顺序和固定 `operator.params` 关键值为准。给出从总输入到核号、任务、起点、有效宽度及尾块保护的公式。每个小规模 case 写完整 workload 参数和核数，将每个**最终输出**展平，按实际 owner 列出半开区间 `[begin, end)`。核号从零开始，空域元素数为零且无写入。中间部分和或原子更新另列归并与发布规则，只登记最终可见的写域。

检查器按声明长度检查重叠、遗漏和越界。另从语义推导输出长度，检查非零起点、尾块、空闲核和分核前后的工作量。正式运行后再用实际 Assignment 核对。

### 3. 从生产与消费推导存储

填写 [storage.yaml](../../assets/templates/design/storage.yaml)。`basis` 说明容量来源、执行单元、保留量和未确认项。同一物理池只记一次，不重复计算视图。用同一单位的可用容量和对齐后的固定占用比较。无可核实上限时填 `capacity_bytes: null`，保留待核对项。每个 buffer 写单槽物理字节、对齐、槽数、对应的 `operator.buffers` 名称，阶段内部独立空间可取 `model_buffer: null`。确实没有分配时写明依据并用空列表。

按版本发生顺序列出槽号、唯一生产者、全部消费者和释放阶段。跨阶段值必须有存储归属。阶段内部临时量在同阶段生产、消费和释放。复用同一槽要有从前一版本释放到下一次写入的依赖路径。列表顺序无法保证不同流水之间的完成顺序。动态峰值、跨任务租约、读完提前释放和真实 slot 绑定要在实际执行中核对。

### 4. 从执行要求推导正式声明

填写 [execution.yaml](../../assets/templates/design/execution.yaml)。沿用拓扑 ID，逐阶段列出 `task_graph.implementation` 的操作名、`kernels` 指令种类、等待、排程、发布条件和成本依据。`instructions` 按静态位置顺序列出，循环体展开一次，条件按先后列出两个分支。`wait_for` 等于直接数据前驱与 `after` 的并集。

每个 `vec` 阶段列出 VF、对应的契约步骤、归约轴、精度、舍入、写域、调用次数和成本来源。逐一登记全部输出的写者与有效范围。将关键假设固定为 `bindings`，至少包含 `costs` 和 `search` 各一项。文件名去掉扩展名，从文件根用点分路径定位，列表下标从零开始。例如 `search: {budget.max_candidates: 4}` 仅在该搜索声明确有此字段且预算如此时使用。表达式按声明原文核对，实际代入值随运行另验。

## 转入建模

全部活动模板完成后，按[独立复核](design-review.md)生成复核表、验证结论。通过后编写 [正式定义和文档](../new-operator.md)，逐模板执行七文件对照、D2 与运行验收。之后按[实现搜索](implementation-search.md#fine-pipeline)比较完整 case，按[交接指南](../shared/design-handoff.md)生成最终设计。临时文件的内容按需要提炼进正式文档，交付物能在没有临时目录的环境中使用。
