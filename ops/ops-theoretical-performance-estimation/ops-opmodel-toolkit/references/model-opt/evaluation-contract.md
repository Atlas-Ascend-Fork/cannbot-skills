# 任务侧交接与只读检查

本契约只用于技能侧汇集证据，不是框架配置 schema，不改变加载、调度或默认门禁。
先读取[任务模板](../../assets/templates/shape-spec.md)。按需要将原始结果投影为下述 JSON，
同时保留原始文件及投影说明。既有身份直接引用，不为兼容本工具重算框架签名。
没有直接输出的字段必须说明人工核对／转换来源，不能填 `true` 代替实际验证。

## 运行

```bash
python "$OPMODEL_SKILL_DIR/scripts/model_opt/check_evidence.py" path/to/record.json --root path/to/evidence
```

记录也须在显式 root 内；缺省 root 为记录父目录。只读普通文件及 JSON，不执行
其中命令、不加载外部模块、不查询设备。工具不生成临时文件，禁止系统 `/tmp`。
stdout 为 JSON；退出码 0 表示所提供记录一致（仍可能有未知），1 表示记录／证据
错配，2 表示输入文件／JSON 无法读取。没有实际执行，不得把退出 0 称资源／设备通过。

## 引用与身份

`schema_version: 2`。`artifacts` 是 ID 到 `{path, sha256}` 的映射；路径相对 root，
绝对路径和符号链接解析后也必须在 root 内。每个登记文件均检查字节摘要。
`{artifact: ID, pointer: /path/in/json}` 使用 JSON Pointer（根为 `""`），支持 `~0/~1`。
不支持的格式在任务侧显式转换，不能按算子名猜字段；原始制品一并登记以检查过期。

`context` 固定包括 `case`、`hardware`、`implementation`、`cost`、`policy`、
`scope`、`cache`、`clock_ghz`。前五项是现有身份或显式人工冻结引用；case 需涵盖
控制数据，policy 包含有效分核与时序策略。未知填 null 并产生诊断，不能编造签名。
scope 用 `all_cores_shared` 表示声明的完整共享范围，其他范围不自动提升资格。
时钟单位 GHz；仅换排版不改变这些身份。身份相等只能核对绑定，不证明来源真实。

## 顶层记录

| 字段 | 内容 |
|---|---|
| `task` | 版本 2 普通寻优省略 mode。固定评估和族内子任务分别记录 evaluate、tune。填写 objective 和 allowed_changes，可选入口为 model-opt |
| `context`、`artifacts` | 上述上下文和显式文件清单 |
| `result` | JSON 引用，指向 `{context, cycles, backend, complete, feasible, us?}`；complete／feasible 必须为 true |
| `checks` | 列表 `{name, applicable, evidence?, context?, expected?, reason?}`；evidence 指向既有检查值，context 指向该检查实际执行上下文 |
| `coverage` | 列表 `{id, status: modeled/unknown/excluded, reason?}`；未覆盖工作必须解释，语义完整性仍需人工核对 |
| `costs` | 下节的实际调用与成本绑定列表；空列表不推断成本为零 |
| `search` | 寻优必需的 JSON 引用；固定模式可省略 |
| `balance` | 逐阶段／执行单元负载记录的 JSON 引用列表 |
| `trace` | 下节时间线字段映射，缺失或未绑定产生未验证诊断 |
| `deliveries` | 可选 JSON 引用列表，每项有同 context 和 cycles，用于报告／图的源数据一致性核对 |

expected 仅允许 `true`、`"passed"`、`"valid"`、`"complete"`，缺省 true。
检查未绑定上下文时不归为 `reported_pass`；applicable=false 需语义理由。
缺少 capacity、dependencies、workload、resources_released 中任一项产生未验证诊断。
数学／源码精度／执行数值／设备检查可另外添加，不能相互替代。工具不自动判断
哪些语义项实际必需；逐项适用清单应由任务规格及后端能力核对。

## 成本与搜索记录

每个 cost 为 `{id, covers, profile, invocation, hardware_migration?, boundary_note?}`。
covers 是本次实际计费工作 ID 列表（例如含调用号／片段），不同成本不能覆盖同一 ID。
拆分后使用不同的实际工作 ID；随意改名不能证明没有重复，此点仍需语义映射核查。

profile 指向 `{source, kind, unit, value, applies_to, includes?, provenance?, request?}`。

- 正式计费优先登记 `source: vfmodel_compiled`，证据要求见下文。指令流初筛或显式预测登记 `source: vfmodel_stream`，使用 `kind: service`、`unit: cycles`。`provenance` 指向保存的 `{cycles, provenance}`，保留 `single_vf_full` 的 `rv_full_cycles`、机器字、运行包及库指纹、原始状态和 `measured: false`。
- `request` 指向实际提交的四项输入 `{request, binding, runtime, accept_estimated}`。保存 opmodel 规范化的请求（内联小端 32 位指令字）和本次评分的运行包指纹。调用及适用域均记录 `request_key`、以指令字 SHA-256 表示的 `implementation`、`target_family`、`timing_model` 和 `model_scope`。检查器核对当前发行版的运行包与原生库配对指纹，以及摘要、目标系列、实际模型、shape、dtype、UB 偏移、周期和接受策略。整个 950 系列使用 0.17.1 的通用 VF 时序，整图另记录本次物理硬件和时钟。返回 `estimated_prediction` 的周期仅在本次请求显式接受时可用。[指令流接口](../framework/vf-costs.md)
- 公式回退使用 `source: analytic`，在 `provenance` 给出环境缺项、公式或解析 profile、系数与来源、各分片代入值，在 `applies_to` 给出实际适用域。仅有未审查的周期数字时保留其证据状态。其余来源 compiled／assumed／unknown／measured 沿用各自证据。`kind` 可为 service／scope，单位可为 cycles／ns／us。未知来源可无 value，其他数值须有限且非负。
- applies_to 是精确匹配条件，逐字段与 invocation 比较，可包括形状、dtype、布局、
  有效长度、实现、硬件、编译身份等。没有条件产生未知诊断。此版本不推导插值域。
- 实际编译体使用 `source: vfmodel_compiled`、`kind: service`、`unit: cycles`。将 `provenance` 指向本次事件的 `{cycles, provenance}`，完整冻结制品随事件保存。调用和适用域须包含真实绑定、硬件标识与签名、函数体指纹、制品摘要、时序模型及后端。检查器按制品、原生返回与接受策略核对单次周期。重复调用分别登记工作 ID。[编译产物预测](../framework/vf-costs.md)
- measured／compiled 至少应包含 hardware、implementation 及 provenance。它们是
  VF 实现身份，不要求等于整核 implementation。真实采样与编译文件须登记制品。
- 指令流的逐调用证据关联真实评分请求、实际绑定、代理规则、候选账本和独立回放。校验赢家等于账本中已成功评分的最低周期。VFModel 的硬件及实际绑定须匹配当前任务。其他已有成本来源可用 `hardware_migration` 记录跨硬件的条件对照。
- service 不得 includes waiting／transfer。scope 需 boundary_note，说明包含工作、
  外部依赖及重排限制。自动分核入口仅对带预测来源的实际指令登记 VFModel 周期，旧事件或未审查来源的指令保留 `unknown`。补充原生公式证据时，将该事件已有的工作 ID 关联到表达式、有效参数和代入结果，核对后在同一成本记录标注 `analytic`。

search 引用包含 context、executed、evaluated、changes、families、stop_reason 和 uncovered，显式约束的任务同步记录 mode。版本 1 历史记录沿用原有字段核验。
changes 每项 `{field, kind: parameter/structure}`，field 必须在 allowed_changes 内。
families 每项 `{id, evaluated}`，各族评分数之和等于总数；记录原始账本引用和真实
参数变化的证据。族内子任务记录一个实现族，普通寻优另有
`structure_exploration`（假设、实际尝试及不能变换的原因），不强制制造两个实现族。
固定模式若提供 search，必须 executed=false、无 changes，提供的 evaluated、
backend_calls、cache_hits 及各族 evaluated 均须为零。计数字段只接受非负整数，
不接受布尔值、浮点数或数字字符串。

可选 `backend_calls`／`cache_hits` 分别记录实际后端调用与完整评价复用次数。
只有明确声明 `evaluation_accounting: one_backend_call_or_cache_hit` 时，才要求
三项计数全部存在，并校验 `evaluated = backend_calls + cache_hits`。自动分核入口
输出此声明，准备拒绝不计入这三项评分计数。未声明该口径时不强行相加，因为
Replay／原生等流程可以对一个候选执行多次后端调用；原始账本仍须保留。
未知的计账口径被拒绝，不能用任意字符串绕过检查。

工具核查账目和模式，
不能仅凭计数证明搜索实际执行或声明空间完整，原始账本及模型变化仍需审查。

## 分核与时间线

每个 balance 引用指向 `{context, stage, engine, available_units, cores, load_basis,
demand_model, finish_basis, idle_reason?}`。available_units 为本阶段可用物理单元 ID
列表；cores 每项 `{id, tasks, service_cycles: {pipe: cycles}, work_finish?}`。
缺席的可用核以零工作计入分母，不要求物理 ID 连续。tasks 为实际任务数，非负整数。

只有 load_basis=service_cycles 才计算服务失衡；demand_model=pipes 表示已声明
多资源需求，其他值保留退化诊断。finish_basis=work 且活动核均有 work_finish 才
计算拖尾，不能用共同 barrier 时刻。每项结果报告覆盖率、各资源 max/mean 和拖尾；
它不检查配置是否真的覆盖所有瓶颈，须按[分核要求](load-balance.md)核对需求来源。

可选 `atoms` 为 `{id, service_cycles}` 列表；ID 在该阶段／执行单元类型内唯一。
各资源服务量之和必须等于 cores 中相同资源的总量。检查器输出
`atom_granularity`，包括各资源最大原子、含空闲单元的平均负载及二者比值；
没有 atoms 时为 null。原子总量检查不证明可合法切分，也不证明数值／状态等价。
可用单元清单须来自硬件与配额，不能由只有活动核的 Assignment 或 trace 推导。

搜索可另登记任务侧 `SearchBudget.snapshot()` 原始制品，记录基线、搜索、精评、
失败和复核的实际调用；候选数量、缓存命中及后端调用不是同一口径。该预算证据
由接入专项检查，不增加 framework schema，也不由本只读检查器自动证明调用完整。

trace 为 `{events: 引用, context: 引用, unit: cycles/us, start_field?, end_field?,
duration_field?, window_start?, format?}`。缺省 start/end、window_start=0；若提供
duration_field 则结束为 start+duration。Chrome 完整事件可声明 format=chrome、
start_field=ts、duration_field=dur；metadata 自动略过。仅核对声明计时窗口末时刻
与总周期，不自动检查任意 HTML 内嵌压缩数据或所有事件归属，交付时另核对生成来源。

## 输出含义

record_status 为 consistent／invalid。evidence_checks 分列 reported_pass、unverified、
not_applicable；balance 是上述诊断。qualification 始终为 conditional 或
not_established，工具不会颁发设备／数值／全局最优资格。diagnostics 明确列缺失
上下文、成本、活动核、原始检查或语义完整性人工核对事项。

可运行的小型样例由专项测试生成，命令见[验收说明](acceptance.md)。本文件不提供
伪造的全通过数据；实际任务必须引用本次真正运行的结果。
