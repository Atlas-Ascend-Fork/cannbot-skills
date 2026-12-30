# gate_lib 接口与判定规则

[gate_lib.py](gate_lib.py) 提供闸门注册、反例自测、覆盖核查和结果查询。检查方法见 [IR 检查器编写方法](../validation/ir-check-authoring.md)。运行 `python3 common/gate_lib_selftest.py` 验证库行为。

## 一、Verdict：判定与证据

`Verdict(ok: bool, evidence: Any = None)` 是闸门返回值。`ok` 必须是 Python `bool`；`evidence` 记录本次判断实际读取和比较的值，用于诊断及自测比较。

`GateLibError` 表示库调用、注册或读取声明有误，与业务断言返回 `Verdict(False, ...)` 区分。闸门直接抛出的其他异常会记录为执行错误；默认 `expect="assert"` 时，反例须使目标断言失败。异常判据见第七节。

## 二、Parts：被测输入与隔离变异

| 接口 | 行为 |
|---|---|
| `Parts(**parts)` | 构造非空具名部件集合，值可为源码、输入域、常量或其他实际输入 |
| `p.name` / `p["name"]` | 读取部件；闸门执行时会记录所读名称 |
| `p.keys()` / `name in p` | 查询部件名称 |
| `p.mutate(name, fn)` | 以 `fn(旧值)` 替换一个部件，返回新 `Parts`；链式变异累计记录部件名 |
| `p.mutated_keys` | 本实例累计变异的部件名集合 |

闸门的 `inputs` 必须包含其实际读取的全部部件。读取未声明部件会报 `GateLibError`。不要原地修改部件值或绕过 `Parts` 读取另一份被测文件；变异执行应消费当前传入的版本。

## 三、Source 与文本核对

| 接口 | 行为 |
|---|---|
| `Source(text, origin="<memory>")` | 保存被测文本和定位信息；比较及计数使用 `text` |
| `Source.from_path(path)` | 按 UTF-8 严格解码文件字节，保留原始换行符 |
| `source.with_text(text)` | 保留来源标识，返回含新文本的 `Source` |
| `source.lines()` | 按行返回文本 |
| `read_line(source, n, allow_blank=False, allow_fence=False)` | 读取从1起的行号；默认拒绝空行和代码围栏，越界时报错 |
| `same_code(a, b)` | 删除全部空白后比较文本，不证明语义等价 |
| `same_code_lines(a, b)` | 要求行数相同，再逐行使用 `same_code` |
| `count_matches(pattern, sources, fixed=False, dedup_lines=True, scope="", control=None)` | 对当前 `Source` 序列计数并返回 `Count`；默认按来源及行号去重 |
| `bare_assert_count(source)` | 统计非库管理的裸 `assert`，返回 `Count` |

`count_matches` 命中数为 0 时必须提供非空白的 `control`。使用同一来源和匹配方式复核对照，对照也为 0 时报错。

`Count(n, recipe, hits=())` 保留数量、计数口径及命中记录；`int(count)` 返回数量，`bool(count)` 等于数量非零，字符串表示包含口径。两个 `Count` 比较数量及口径，与整数比较只比较数量。

`same_code` 会忽略缩进和字符串内空白；涉及这些语义或要求保持原文时，使用对应任务规定的比较方法。

## 四、Domain：筛选与范围声明

`Domain(name, predicate=None, stages=None, note="")` 必须且只能提供以下一种：

- `predicate(item) -> bool`：逐项筛选。
- 非空 `stages`：一组依次接收并返回列表的函数。

`domain.select(items)` 执行筛选；`domain.describe()` 根据实际函数及闭包、非函数全局值生成范围说明。闸门注册了 `domain` 却未调用 `.select()` 时，库给出告警。声明范围不替代真实输入域和目标契约核对。

## 五、GateSet：注册与覆盖

```python
GateSet(name, parts, *, domain_parts=(), artifact_parts=())
```

`parts` 必须是 `Parts` 实例。`domain_parts` 标识输入域部件，`artifact_parts` 标识被检产物本身；名称必须存在于 `parts`。

注册闸门使用装饰器：

```python
G.gate(name, desc="", *, inputs, must_catch=None, must_not_catch=(),
       kind="invariant", domain=None, requires=(), covers=())
```

| 参数 | 要求及用途 |
|---|---|
| `name` | 闸门唯一名称 |
| `inputs` | 非空部件名称序列；包含实际读取的全部部件 |
| `must_catch` | 非空反例序列，验证目标断言能检出实际错误 |
| `must_not_catch` | 合法替代变异，验证闸门不会误报 |
| `kind` | 下节所列五种之一 |
| `domain` | 可选 `Domain`，实际筛选须调用其 `.select()` |
| `requires` | 已先注册的前置闸门；前置未计入验收时，本闸门跳过 |
| `covers` | 本闸门实际验证的决策ID，用于覆盖对账 |

闸门函数接收当前 `Parts`，返回 `Verdict`。共享派生量用 `@G.derive` 注册，通过 `G.get(函数名, parts)` 取得；缓存绑定该 `Parts` 实例。命中缓存时，派生量直接和间接读取的部件都计入本次审计。

全部闸门注册后、运行前调用：

```python
G.require_coverage(decisions, authority=agent_definition)
```

传入 `authority` 时，使用给定的 Agent 定义核对固定决策；省略时仍检查决策清单与 `covers` 的对应关系。

1. 每个传入决策至少被一个 `covers` 覆盖，所有 `covers` 也必须属于传入清单。
2. 从 Agent 的“步固有决策”表提取的机检项必须包含在清单中。
3. 要求 `structural` 或 `liveness` 的决策须由对应类型覆盖。

`fixed_decisions_from_agent_def(path_or_source)` 读取该表并返回 `(决策ID, 形式)` 列表；无对应章节时返回空列表，存在表格但缺少决策ID或数据行不足四列时报错。规范表为“决策ID、决策、权威源、入check的形式”四列。

固定决策表的“入check的形式”决定所需的闸门类型：

| 形式首词 | 机检覆盖要求 |
|---|---|
| `—` 或以 `reviewer` 开头 | 可选 |
| 以 `liveness` 开头 | 至少一个 `liveness` 闸门 |
| 以 `structural`、`矩阵闸门` 或 `RANK` 开头 | 至少一个 `structural` 或 `liveness` 闸门 |
| 其他形式 | 至少一个闸门，类型不限 |

范式相关决策的完整性由作者和 reviewer 按实际输入核实。

## 六、断言类型

| kind | 用途与附加检查 |
|---|---|
| `invariant` | 默认，不变量或一般结果检查 |
| `unreachability` | 输入域内某状态不可达；声明 `domain_parts`，反例应变异相应输入域。缺少声明或未触及域时库告警 |
| `existence` | 证明域内存在目标情况，反例针对真实判据或统计口径 |
| `structural` | 检查结构；`inputs` 必须包含被检 `artifact_part`，至少一个已执行的反例须实际改变该闸门声明的被检产物。只改手供表或变异后恢复原值均不计入 |
| `liveness` | 检查存活决策；产物读取及变异要求同上 |

类型声明不证明断言正确或充分。不可达反例没有触发时，不能据此证明不可达；应按当前契约判断是输入域覆盖不足还是断言缺陷，不突破合法输入范围凑反例。

## 七、Mut 与自测判定

变异使用 `Mut(label, fn, expect="assert")`，也接受 `(说明, fn)` 或 `(说明, fn, expect)`。`fn(parts)` 返回变异后的 `Parts`，`expect` 只允许 `assert` 或 `raise`。

| 情形 | 判定 |
|---|---|
| 正例失败 | 反例即使失败也不构成有效自测证据 |
| must_catch 或 must_not_catch 变异未改变取值、未返回 `Parts` 或抛出异常 | 自测失败 |
| 正例通过，变异后返回 `Verdict(False, ...)` | 反例检出；仍须核失败是否属于目标契约 |
| 变异后只发生执行异常，`expect="assert"` | 自测失败；默认要求目标断言失败 |
| `expect="raise"` | 允许通过异常给出失败；只有当前契约明确要求异常时才采用 |
| 变异后仍通过，evidence 改变 | 断言太弱 |
| 变异后仍通过，evidence 未变且触及声明输入 | 证据或输入声明不自洽；不可达类还可能是域未覆盖该分支 |
| 变异后仍通过，evidence 未变且未触及声明输入 | 变异未触及该闸门 |
| must_not_catch 仍通过 | 合法替代未被误报 |
| must_not_catch 失败或异常 | 自测失败，存在误报 |

## 八、运行、结果与机检声明

`G.run(selftests=True, exit_on_finish=True, stream=None)` 按注册顺序运行正例、自测和依赖检查，并打印实际结果。默认成功退出0、失败退出1；`exit_on_finish=False` 时返回布尔值，可在随后读取结果和输出机检声明。`selftests=False` 只用于诊断，不能作为本工作流的验收结果。

至少注册一个闸门后才能运行。以下接口在运行后调用：

| 接口 | 返回或限制 |
|---|---|
| `results()` | 按闸门名返回 `passed`、`counted`、`evidence`、`selftests`、`selftest_evidence`、`skipped` 的副本。证据无法复制时，`evidence` 为 `None`，原因见 `evidence_error` |
| `manifest()` | 从真实注册表和结果生成机检清单；未通过、自测未过和跳过的项不会标为已机检 |
| `claim(name)` | 生成指定闸门的已机检声明；不存在、未通过、自测未过或跳过时报错 |

`counted` 表示正例通过、自测通过且未跳过。运行中存在失败、自测失败或跳过项时，整体不通过。验收仍须按本步要求核实际退出码和输出；机检声明不能手工拼写或用旧版本结果代替。

### 自测结果记录

`results()[闸门名]["selftests"]` 给出每条自测的标签、是否有效及说明；`selftest_evidence` 按执行顺序保留实际观测，不为记录增加闸门执行。

| 字段 | 含义 |
|---|---|
| `label` / `type` / `expect` | 变异标签、方向及失败表达约定 |
| `mutated_parts` | 实际累计变异的部件名 |
| `executed` | 是否实际调用变异后的闸门；构造失败、错误变异类型及未执行的空操作不算已执行 |
| `verdict_ok` | 实际 `Verdict.ok`，没有返回Verdict时为null；不等于自测是否有效 |
| `evidence` | 实际返回证据的快照，不从标签或期望重建 |
| `by_exception` / `error` | 执行异常及错误信息 |
| `evidence_error` | 证据快照失败时记录缺口；不以替代文本冒充完整证据 |

`selftests=False` 和依赖阻断时没有变异执行记录。快照失败不改变库原有判定，审核仍须处理缺证。已有记录完整时直接引用，不为重新记录重复执行同一变异。

## 九、知识文件定位

`knowledge_path(rel)` 只接受知识目录内的相对路径。设置 `REGBASE_KNOWLEDGE_ROOT` 时，仅在该绝对路径下查找。未设置时，依次查找同级的 `ops-design-paradigms/` 和 `ascendc-regbase-best-practice/`。路径越界或文件缺失时报 `GateLibError`。

## 十、能力边界

- 库保证注册、覆盖对账和所给反例的执行，不保证契约清单完整、期望正确或反例覆盖充分。
- 读取审计只观察经 `Parts` 的访问，不能追踪绕开的文件读取或外部模块内部状态。
- 检查器与被测实现可能共有错误假设；机检通过不替代按权威输入独立审核。
- Python 数值检查、文本比较和有限枚举分别只证明实际覆盖的行为，不证明 C++ 全域等价、真实SDK或设备行为。
