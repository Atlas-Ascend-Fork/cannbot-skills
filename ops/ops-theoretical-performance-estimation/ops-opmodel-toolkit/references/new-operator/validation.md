# 模型验收与失败排查

由[新算子工作流](../new-operator.md)进入。输入是六份固定定义、完整 case、语义契约、
独立数量预期和已确认硬件；命令按[仿真说明](../simulation.md)选择适用入口。
检查结果分别记录，不以一项通过替代另一项。

## 验证顺序与覆盖

| 检查 | 做法与可接受证据 |
| --- | --- |
| 语义覆盖 | 对照所有输入、输出、状态、模式和 VF 步骤，列主图／辅助图／回退的覆盖与缺口 |
| 定义与引用 | 核对字段、表达式、dtype、生产者和真实消费者、信号与条件路径 |
| 数量与分核 | 从原语义独立推导任务、MAC、读写量和输出次数，对照 Assignment 与实际逐核工作量 |
| 执行与资源 | 完整指令完成、依赖时序、容量、版本及资源归还，保留 trace 与失败原因 |
| 数值 | 分开数学独立参考、实现精度参考、实际执行回放及设备检查 |
| 候选复评 | 将候选全部有效参数应用回模型，使用相同完整 case、硬件、成本及执行范围 |

从公开 shape 构造适用的单 task、多 task、多 group、尾块、空组／空输出与核未铺满
场景；有槽复用时覆盖回绕，有状态时覆盖初始化和最终写回。用实际输入重新 derive
并核对预期数量，不强改派生的 `num_groups/num_tasks`。无需为静态模型添加无关动态场景。

多组任务数允许不均匀，合法跳过不计真实计算；实际覆盖与请求覆盖分别列出。
Replay 与 SimPy 对照时核对双方硬件、有效参数及 scope，周期一致只证明后端一致性。
默认点通过后还要完成任务要求的分核和搜索复核；预算未覆盖的候选如实记录。

## 从症状定位下一步

| 现象 | 优先核对 | 修正后的复核 |
| --- | --- | --- |
| 数量少于语义预期 | case 是否完整、任务投影、尾块、条件输出和每 AIV 分摊 | 重新派生全部数量及输出覆盖 |
| 多 task／group 才失败 | 真实跨 task 依赖、全部消费者、槽回绕和驻留创建条件 | 单组／多组及边界 trace |
| 信号引用不存在 | 条件跳过是否仍声明输出、每个实际读者是否有正确输入 | 条件两侧及空输出路径 |
| 容量错误 | dtype、NZ／stride 物理跨度、有效 slots、每实例容量 | 精确边界及超容输入，保留失败候选 |
| 搜索变成单点 | 参数全部固定还是 hook 加载失败，维度与单位是否真正生效 | 检查告警、实际覆盖及有效参数 |
| 全部候选同分 | 图／工作量是否变化、瓶颈是否改变、scope 是否一致 | 选择有辨别力的边界，不制造周期差 |
| 数值回放不支持 | 实际布局、指令绑定和元素预算 | 在受支持范围验证并列出剩余缺口 |

并发问题按[生命周期指南](concurrency.md)核对；变换和实际读写量见
[搬运契约](../framework/transfer-contracts.md)。合法空实例不添加虚假占位计算，
也不通过删除消费者、容量或数据依赖来获得周期。

## 交付检查

每份独立模型或模板都有当前 `SEMANTICS.md`、`SPEC.md`、运行 `README.md`，引用实际
模型身份、case、命令及结果。固定配置独立于搜索文件可运行；候选导出后检查文档、
相对链接、用户 hooks 和外部成本依赖完整。共享文档仍需说明本模板差异。

报告实际执行、复用证据、失败与未验证项目。只做模型时设备项目标为未执行；
真实实现另按[编译反馈](../framework/compile-feedback.md)和设备流程验收。

## 随附检查工具

先按[设计对照](design-review.md)核对已有设计。普通模型的调度验收分三层，即使只说明方法，也要区分各层能证明什么。

| 工具 | 证据及限制 |
| --- | --- |
| `validate.py` | 先静态检查 DAG、参数、信号、阶段、路由和存储声明。结构合法仍需验证实际调度 |
| `verify.py --scenarios` | 将独立推导的组数、逐组任务数与实际计划和完成情况核对，检查尾块、资源归还、依赖就绪及最早执行事件 |
| `check_deps.py` | 用同次运行的归因 trace 和参数复查具名完成依赖。无适用边或 `SKIP` 要说明原因，不能记为验证通过 |

令 `OP_DIR` 指向用户的模型目录，先检查结构。

```bash
S="$OPMODEL_SKILL_DIR/scripts/new_operator"
python -B "$S/validate.py" "$OP_DIR"
```

普通调度模型使用 `python -B "$S/verify.py" "$OP_DIR" --scenarios "$VERIFY_FILE"`。场景 YAML 取列表，每项含 `name` 与 `overrides`。在 overrides 中给出该模型真实输入和独立预计的 `num_groups`、`num_tasks`，合法变长时附 `group_ntasks`。例如仅当每行一组、每四列一项任务时可采用以下预期。

```yaml
- name: one_group
  overrides: {rows: 1, cols: 7, num_groups: 1, num_tasks: 2}
- name: two_groups
  overrides: {rows: 2, cols: 9, num_groups: 2, num_tasks: 3}
```

分别运行单组多任务与多组多任务场景。解读 `verify.py` 的输出时同时报告两类证据。

- **任务与资源**。逐场景比较独立预期、实际派生的任务计划与完成记录，核对尾块、
  空组和合法跳过，检查资源是否归还。
- **首个执行事件**。查看 `trace_first_event`。区分日志中的 `first raw interval`
  与 `first execution events`，列出最早执行时刻的全部并列指令。逐一映射回实际调度，
  核对 `ts` 与 `ts + dur` 对应指令起止，并确认开始时全部已声明依赖均已就绪。
  原始记录可能先出现辅助区间，不能按导出顺序判断第一条执行指令。

语义只能单组时附 `--single-group-only --reason "具体依据"`。每组本来只有一个 task 的固定模型，按其实际 task 结构验收并说明多任务不适用。物理全核模型走[物理入口](../framework/physical-execution.md)验证映射和同步。验证器在用户工作区保留独立 trace。

在随附矩阵乘示例中，`trace_first_event` 通过后，`check_deps.py` 仍可能因无适用边而
跳过。前者核对执行区间与调度依赖，后者需要具体声明的边和同次运行证据。

具名完成信号可补查 `python -B "$S/check_deps.py" "$OP_DIR" --trace "$TRACE" --params "$PARAMS"`。传同一次普通运行的归因 trace 和对应的逐核参数。核实 trace 范围与 critical core 一致。无 dataflow 边时没有可验的跨阶段依赖。接收、部分就绪和读完事件按实际声明核对，不能套用完成边检查。

### 在独立项目检查随附示例

以下命令在完成[快速入门](../quickstart.md)后执行。矩阵乘示例以一块输出为一组，每组只有一个任务。不同 M 用于核对实际组数。`check_deps.py` 在本次没有可核验的边时输出 `SKIP`，不能算作跨阶段时序通过。

```bash
S="$OPMODEL_SKILL_DIR/scripts/new_operator"
OP_DIR="$OPMODEL_WORKSPACE/my_matmul"
python -IB "$S/validate.py" "$OP_DIR"
python -IB "$S/verify.py" "$OP_DIR" --scenarios "$OP_DIR/scenarios.yaml"
python -IB "$S/check_deps.py" "$OP_DIR" --trace "$OPMODEL_WORKSPACE/baseline/trace.json" \
  --params "$OPMODEL_WORKSPACE/baseline/params.json"
```
