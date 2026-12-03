---
name: catlass-python-code-review
description: "LLM 生成算子交付代码的基础质量审查（纯 LLM、无外部工具）：重复代码、调试残留、死代码、代码规范、反炫技、资源与确定性六类 39 条清单驱动，子 Agent 审查 + 主 Agent 裁决修复 + delta 复审，产出 review-report.md。触发：算子工作流 optimize 收口后的 quality-review 阶段（gate.py qualityreview 硬门禁对应阶段），或用户要求对算子交付代码做代码质量审查时使用。关键词：代码质量审查、quality review、code review、质量门禁、去重、死代码、调试残留。"
---

# 代码质量审查（quality-review 阶段）

**Skill 类型**：检查型（纯 LLM 清单驱动审查，输出结构化质量报告 + 修复闭环）

> **中文写作要求**：`review-report.md` 必须使用中文撰写。仅 API 名称、代码片段、检查项
> 英文缩写等技术术语保留英文原文。

本 skill 是 catlass-python 工作流的收尾阶段：**optimize 收口之后、final review /
full test #3 之前**，对应 `catlass-python-workflow/scripts/gate.py` 的 `qualityreview`
硬门禁。**模式 A（target）、模式 B（explore）与 early_stop（0 轮）三种收尾路径都必须
执行本阶段**，不得以任何收尾方式绕过。

适用对象：**交付物本身**——以 `solution.json` 的 `sources` 为准（kernel 源码、host 侧交付代码）；
随交付发布的构建/安装脚本也纳入。

**不在范围（不得派发审查）**：`tools/` 下的一次性流程脚本（bench、profiling、stage oracle、
数据生成、A/B 对比等）、`evidence/`、缓存与临时产物、`reference.py`、`definition.json`、
`workload*.jsonl`、golden 代码。这些不是交付物，审它们只会产出与交付无关的噪音，并挤占
审查预算。

- 工具脚本的正确性用**冒烟运行**验证（能否跑通、输出是否自洽），不做代码审查；
- 只有当工具随交付一并发布、或用户明确要求时，才把工具纳入审查范围，并在报告「覆盖清单」
  中单列说明。

## 最高红线

**质量修复不得影响原有精度与性能。** 凡涉及浮点累加顺序、舍入位置、归并顺序、搬运
时序、数值路径核心逻辑的发现，safety 一律不得标 `safe`；无法论证等价性时标 `abstain`
并写明原因。宁可漏检，不可误改。

## 使用资料

| 文件 | 用途 |
| --- | --- |
| [templates/subagent-prompt.md](templates/subagent-prompt.md) | 子 Agent 派发 prompt（含最高红线注入与输出约束），填充占位符后全文发出 |
| [templates/review-report.md](templates/review-report.md) | 审查报告模板，子 Agent 按此结构产出 `evidence/code-quality/review-report.md` |

## 一、safety 分级（每条发现必标）

| 级别 | 含义 | 主 Agent 处置 |
|---|---|---|
| `safe` | 零语义风险（删死代码、摘注释块、清理残留、纯组织性整类（D9）） | 直接修，编译通过即收 |
| `risky` | 可能改变语义/性能（合并重复段、重排指令、动数值路径邻近逻辑） | 不默认修。须先给出等价性论证，修后必须跑受影响 case 复验，任何数值偏差即回滚 |
| `abstain` | 涉及数值路径核心逻辑或接口约定，无法论证等价 | 只登记不修，计入"已知残留"，不算 FAIL |

判定优先级：**精度与性能红线 > 一切质量诉求**。任何 P0/P1/P2 修复均不得触碰数值
路径语义（浮点累加顺序、舍入位置、归并顺序、搬运时序）。合并"看似重复"的代码段
若处于数值路径，一律 `risky` 起步；无法论证等价则升 `abstain`。

## 二、检查项（39 条）

### A. 重复代码（5 条）

| # | 检查项 | 判别标准 | 级别 | safety |
|---|---|---|---|---|
| A1 | 块级字面重复 | 连续 ≥10 行相同或仅变量名/常量不同，出现 ≥2 次 | P1 | risky |
| A2 | 函数级同构 | 两个函数核心逻辑一致，仅 shape/dtype/常量不同 | P1 | risky |
| A3 | 参数化机会 | 同一模板段因 dtype/shape 分叉被复制多份 | P1 | risky |
| A4 | 常量重复 | 同一魔法数字/字符串在 ≥3 处硬编码 | P2 | safe |
| A5 | 重复造轮子 | 本地重写了库/框架已有且语义一致的函数 | P1 | risky |

**A 类通用判别**：疑似重复只许在通读阶段标记；定性必须把两段原文**并排贴出比对**
（变量名/常量差异做表格对齐），禁止跨窗口凭印象判相似。合并重复段可能改变浮点
累加顺序或指令序列，一律 `risky`。

### B. 调试残留（6 条）

| # | 检查项 | 判别标准 | 级别 | safety |
|---|---|---|---|---|
| B1 | 主路径无条件输出 | kernel/热路径上裸 printf/print/cerr（device 侧还拖性能） | P0 | safe |
| B2 | 条件调试块 | `#ifdef DEBUG` / `if __debug__` 交付版未摘除 | P0 | safe |
| B3 | 注释掉的旧实现 | 连续 ≥5 行被注释的代码块（LLM 迭代残留典型指纹） | P0 | safe |
| B4 | 标记未清 | TODO/FIXME/XXX/HACK 无对应处理记录 | P2 | abstain |
| B5 | 临时产物混入 | 测试脚本/临时文件出现在交付目录 | P1 | safe |
| B6 | 裸计时残留 | 正式 profiling 框架之外的手工 clock/timestamp 探针 | P1 | safe |

**B 类判别红线**：带级别的错误日志（如 `ASCEND_LOG_ERROR` + 返回错误码）是合法
错误处理，**不是**调试残留，禁止误杀。

### C. 死代码（7 条）

| # | 检查项 | 判别标准 | 级别 | safety |
|---|---|---|---|---|
| C1 | 未引用定义 | 函数/类/宏定义全仓无引用（销账台账法）；排除 main 入口、注册回调、符号导出 | P1 | safe |
| C2 | 僵尸参数 | 签名里有、正文从未使用 | P1 | safe（接口约定参数→abstain） |
| C3 | 永假分支 | `if(false)`、恒假条件、`if constexpr(0)` | P1 | safe |
| C4 | 不可达语句 | return/break/continue 之后的语句 | P0 | safe |
| C5 | 死代码传染 | 只被死代码调用的函数链（递归销账） | P1 | safe |
| C6 | 只写不读变量 | 赋值后从未被读取（SDK 强制出参除外） | P2 | safe |
| C7 | 无用依赖 | 未使用的 include/import/using | P2 | safe |

**C 类通用判别**：台账销账在**全部相关文件**内进行——头文件引用、注册表、宏展开、
模板实例化都可能引用符号，跨文件引用确认前不得判死。

### D. 代码规范（9 条）

| # | 检查项 | 判别标准 | 级别 | safety |
|---|---|---|---|---|
| D1 | 命名不一致 | 同一概念多种拼法（blockIdx/block_idx/bid 混用） | P2 | safe |
| D2 | 函数过长 | >80 行且承担 >1 个职责 | P1 | risky |
| D3 | 嵌套过深 | >4 层控制流嵌套 | P1 | risky |
| D4 | 魔法数字 | 未命名常量直接出现在逻辑里（tile 尺寸、阈值） | P2 | safe |
| D5 | 单行多事 | 一行链式表达式完成 ≥3 个动作 | P2 | risky |
| D6 | 风格混用 | 同文件内 TAB/空格、大括号风格不一致 | P2 | safe |
| D7 | 注释失真 | 注释描述与代码行为不符 | P1 | risky（以代码为准修正注释；改代码须另行论证） |
| D8 | 注释语言混杂 | 中英文混杂、机翻痕迹、无信息量注释 | P2 | safe |
| D9 | kernel 代码组织形态 | kernel 未按类组织：模块级裸 `@tla.kernel` 函数 + 散落的模块级常量/缓存。官方推荐形态是**算子类封装**（`__init__` 绑定 shape/常量、`@tla.jit __call__` 作入口、`@tla.kernel` 作 kernel 方法、host 编排入类方法，参考 `tla_dsl/dsl_tutorials/kernel_in_class/`）。**强制整改：只要 shape/dtype/layout/计算图不变（纯组织性搬家），一律按 `safe` 修**（必修）；仅当整类过程中顺带改了逻辑（缓存挪实例、改 run() 契约）才降为 `risky` 另行论证（见 D9 判读要点） | P1 | safe |

### E. 反炫技（6 条）

| # | 检查项 | 判别标准 | 级别 | safety |
|---|---|---|---|---|
| E1 | 位运算魔法 | 非常规位技巧替代普通算术，无可读性说明 | P1 | risky |
| E2 | 嵌套三元 | ≥2 层三元运算符嵌套 | P1 | risky |
| E3 | 无依据 micro-opt | 手工展开/寄存器微调写法，且 DESIGN/skeleton 账本无对应记录 | P1 | risky |
| E4 | 元编程炫技 | 不需要泛型的地方用 SFINAE/模板特技（C++） | P1 | risky |
| E5 | 重复防御 | 同一条件在调用链上下游检查两遍，非双保险设计 | P2 | risky |
| E6 | 过度抽象 | 单实现接口、只用一次的"通用"框架 | P2 | risky |
| E7 | 非必要内联 AscendC | kernel 代码含 `@tla.extern` 内嵌 AscendC C++ 源码块（含 `extern "C"` 函数、`kernel_operator.h` 等头文件引用、`AscendC::` 命名空间直调用、指针级 GM/UB 直操作）时逐处审视必要性：**功能、精度或性能任一必须者保留并写明依据；非必须者消除，改用 catlass DSL 实现**（`tla.copy` / 高层算子 / DSL 张量与同步原语） | P1 | risky |

**D9 判读要点（safety 分级）**：把散落的 `@tla.kernel` / 常量 / host 编排整成类的
操作，本质是**代码搬家 + 绑定方式变化**（模块级常量 → `self.` 属性），数值语义不变。
按触达范围定级：

- **`safe`（默认，强制整改）**：纯组织性整成类——模块级常量挪进 `__init__`、kernel 函数变类方法、
  host 编排入类方法，shape/dtype/layout/计算图逐项不变。**默认按 `safe` 必修，不允许
  以"组织形态属风格问题"为由拒绝整改**。改后编译通过 + focused test
  子集复验无偏差即可收。注意 trace 语义等价性：模块级常量在 trace 期是 Python 全局
  读取，`self.` 属性在 trace 期同样是 Python 属性读取，**两者都编入编译产物，值相同
  即等价**；
- **`risky`**：整类过程中顺带改了逻辑（如把 `tla.compile` 缓存从模块级字典挪进实例、
  调整 `run()` 的调用契约、动 dtype/layout）——须等价性论证 + full test 复验；
- 不允许以"整类"为名混入任何数值路径改动。

所谓"trace 入口"指 DSL 编译器 tracing 时切入的 Python 调用路径：`@tla.kernel` 装饰
的函数（或方法）被 trace 时，其体内引用的**每个 Python 值都会被求值并编入编译产物**。
因此整类前后只要这些值（shape、常量、dtype）不变，产物等价；只有当搬家改变了这些
值的来源或求值结果时，才需要按 `risky` 处理论证。

**分工边界**：子 Agent 只负责发现与登记（指出哪些 kernel/常量/host 编排散落在模块级、
目标形态是什么）；**整改方案设计与执行完全交给主 Agent**——拆几个类、常量如何绑定、
方法如何划分，都由主 Agent 结合上下文决定，子 Agent 不指定具体改法。

**分工边界**：子 Agent 只负责发现与登记（指出哪些 kernel/常量/host 编排散落在模块级、
目标形态是什么）；**整改方案设计与执行完全交给主 Agent**——拆几个类、常量如何绑定、
方法如何划分，都由主 Agent 结合上下文决定，子 Agent 不指定具体改法。

**E 类通用判别**：算子代码里**有账本支撑的手工优化是合法的**（如流水线化 gemm 模板）。
判别标准是"声称性能的写法有没有 DESIGN / skeleton / profiling 记录背书"——有则
PASS，无才计违规。

**E7 判读要点**：内嵌 AscendC 的"必须"判据为三类——①**功能必须**：DSL 层不提供该
能力（如特殊指令、自定义搬运语义）；②**精度必须**：数值行为依赖该 C++ 实现（特定
舍入 / 累加顺序）；③**性能必须**：profiling 证明 DSL 等价写法达不到该性能且收益可
量化。三类都要求 DESIGN / 账本中可查依据；无依据的 extern 代码块默认视为可消除，
替换为 catlass DSL 实现（`risky`：改搬运路径或数值行为须跑受影响 case 复验）。
参考形态：`tla_dsl/dsl_tutorials/extern_op/`（官方 extern 用法）。

### F. 资源与确定性（5 条）

| # | 检查项 | 判别标准 | 级别 | safety |
|---|---|---|---|---|
| F1 | host 高开销重复 | 每次 `run` 重复做可缓存的高开销 host 操作（编译、tiling 求解、大张量重复构造、元数据重算）且无对象缓存；高频调用场景下 host 开销占比可见 | P1 | safe |
| F2 | 缓存键完整性 | 存在对象/编译缓存时，键未覆盖影响编译或结果的全部参数（shape 边界值、dtype、layout、flag、rank 等），导致不同输入错误复用同一缓存项 | P0 | risky |
| F3 | 显存泄漏 / 延迟释放 | 重复调用同一 `run` 时显存（含 workspace、中间张量）单调增长；大对象延迟释放或未释放；异步释放未同步即放；缓存持有大张量（缓存了不该缓存的对象） | P1 | risky |
| F4 | 一致性与确定性 | 同输入重复运行结果是否逐位一致；是否依赖 atomic 累加顺序、未初始化 padding、跨核调度顺序、哈希/集合遍历顺序；**天然不确定者必须在 DESIGN 与交付报告中显式声明**（不得静默） | P1 | abstain |
| F5 | 优化资源占用合理性 | 优化占用是否与收益匹配：L2 carve-out 预留过大挤占他核带宽、GM scratch 冗余、UB/L1 占用挤占双缓冲、为微小收益引入大额常驻资源 | P1 | risky |

**F 类通用判别**：

- F1/F3 是一对：**该缓存的（编译/元数据）不缓存要改，不该缓存的（持有显存的张量）缓存了要删**——两者互为反例，判据看对象是否持有 device 内存；
- F2 是 F1 的正确性前提：加缓存前必须先核缓存键完备，否则宁可先不加；
- F4 通常无法靠质量修复达成，判定偏"确认 + 声明"：确定性成立则 PASS，不成立但已声明则记 `abstain`（登记），不成立且未声明按 P1 FAIL；
- F5 与 E3 分工：E3 查"有没有账本背书"，F5 查"账本背书的优化本身代价是否合理"。

## 三、执行纪律（约束子 Agent，MUST 全部遵守）

1. **全文通读、滑窗进行**：按 200~300 行窗口滑窗通读全部交付代码，禁止只读头尾
   或抽样。每个窗口产出"原始观察行"，注意力衰减由窗口边界隔断。
2. **发现-复核两阶段**：通读阶段只标记不定性；复核阶段对每个发现**重读该区域**
   确认行号、抄录原文。报告中的行号与片段一律以复核读取为准，禁止凭通读记忆报行号。
3. **疑似重复必须并排比对**：两段原文并排贴进同一上下文逐行比对，禁止跨窗口
   凭印象判相似。
4. **死代码销账台账**：通读时维护符号台账（定义记行、引用销账），报告前未销账
   符号 = 死代码候选，逐个复核排除合法未引用（入口、回调、导出、宏展开、模板实例化）。
5. **计数结论必须穷举**："共 3 处 printf"必须列出 3 处位置，禁止"多处""若干"。
6. **逐项记录**：39 条检查项每条必须标 PASS / FAIL / N/A，禁止笼统声称"已检查"。

## 四、流程（6 步）

### 1. 冻结版本

- 审查对象为当前交付代码的**冻结版本**：派发后、报告回来前，主 Agent 不得修改任何
  被审文件；
- 文件清单从 `solution.json` 的 `sources[].path` 生成（相对工作区），**不要**把 `tools/`、
  `evidence/`、`reference.py` 等非交付文件列进去；
- 派发前记录当前 kernel SHA-256（`sha_pre`），落盘供落账引用。

### 2. 派发子 Agent

按 [templates/subagent-prompt.md](templates/subagent-prompt.md) 填充占位符，用 Task 工具
派发；子 Agent 滑窗通读全部交付代码、39 条逐项审查，按
[templates/review-report.md](templates/review-report.md) 产出
`evidence/code-quality/review-report.md`。

### 3. 裁决（主 Agent）

子 Agent 回报报告路径与各级发现计数后，主 Agent **按报告条目逐条裁决，不重新审查
代码**（解释权已交给子 Agent，主 Agent 只做裁决与执行）：

- `safe`：必修，修后编译通过即收；**P0 中的 `safe` 类必须清零才可推进**；
- `risky`：不默认修，仅当 suggestion 附带**等价性论证**且主 Agent 认可时才修；修后
  必须跑受影响 case 复验（focused test 子集），任何数值偏差按 bug 处理、立即回滚；
- `abstain`：不修，只登记为已知残留，不算 FAIL；
- P1 / P2 中的 `safe` 类建议当轮全修；`risky` 类逐条裁决，不修的在落账行注明理由；
- **裁决单向保护**：主 Agent 对 explanation 有异议时只允许"降级不修"，不允许把
  子 Agent 标 `abstain` / `risky` 的条目当 `safe` 修。

### 4. 修复与 delta 复审

- 按条目逐个修复，每个修复动作独立可回滚（改一处、编译一次）；修复不得引入新的
  检查项违规；
- 采纳了任何修复后，将**本轮被修改过的文件清单**（仅这些文件）再次交给子 Agent
  快速复审：查修复是否引入新的 B 类残留（删代码留下的空壳、断掉的注释）、是否触碰
  相邻数值路径（E5 类连带）；只报新增/恶化项，不重扫全量，报告写
  `evidence/code-quality/delta-review-report.md`；
- delta 复审发现新增 P0（`safe` 类）→ 修复后再跑一轮 delta 复审，直到清零。

### 5. 落账

在 `ITERATIONS.md` 的 Milestones 表内追加一行（文件末尾追加不被 `gate.py` 解析）：

```text
| <N> | quality-review | <sha_post> | 子 Agent 审查（sha_pre=<…>，<文件数> 文件 <滑窗数> 滑窗，39 条逐项）→ 裁决修复 → delta 复审 | passed | evidence/code-quality/review-report.md | <时间戳> |
```

- `Result=passed` 的流程条件（自律要求，门禁不逐条校验）：P0-`safe` 清零 + delta 复审
  无新增 P0-`safe` + 采纳的 `risky` 项复验无偏差（或全部拒绝采纳）；`abstain` 类计入
  已知残留，不阻断 `passed`；
- **建议**在 delta 复审后追加一行绑定修复后 SHA 的记录（`Evidence=evidence/code-quality
  /delta-review-report.md`），便于后续追溯"哪个版本被审过"；
- **质量修复计入"代码变化"（硬性要求）**：凡修复改动 kernel 源文件（含 `safe` 类，如删死代码、摘调试残留），必须重跑 full test（记 `full test #3` 并绑定修复后 SHA）才能过 `gate.py benchmark` / `finish`——门禁校验当前 kernel 的全量测试记录，复用修复前记录会被判 FAIL。

### 6. 过门禁

```bash
python3 <skills>/catlass-python-workflow/scripts/gate.py qualityreview --workspace <ws>
```

门禁口径（刻意放宽，只核"流程走过"）：`quality-review` **passed 记录存在**（Milestones
表内）且该行 `Evidence` 列指向的路径真实存在即可。**不校验**：记录 SHA 是否等于当前源码、
报告内容与 P0 计数、delta 复审是否补录——这些属流程自律项，由主 Agent 按上文执行，门禁
不强制。`FAIL` 为硬阻断（缺记录或证据路径不存在）。

## 五、与后续阶段的衔接

- quality-review 通过 → 照常进入 final review → full test #3（优化 + 质量修复后）
  → [benchmark] → finish；
- 修复采纳改动导致 kernel 变化时，full test / benchmark 按"代码变化"规则重新验收
  （复用记录前核对 SHA）；全部未采纳、kernel 未变时复用最近一次记录；
- final review 不重复质量检查项，聚焦其既有职责（接口、数学语义、数据流、融合范围、
  DSL 实现）。

## 反模式（NEVER DO THESE）

- ❌ 审查期间修改被审文件（版本冻结被破坏，报告作废须重审）
- ❌ 主 Agent 凭印象改判子 Agent 的 safety 等级（只许降级不修，不许反向升级）
- ❌ `risky` 项无等价论证就修、修后不跑受影响 case 复验
- ❌ 修完不做 delta 复审直接进 final review
- ❌ delta 复审后不追加绑定新 SHA 的落账行
- ❌ 以 early_stop / 模式 A 达标提前收口为由跳过本阶段
- ❌ 把 `abstain` 类算作 FAIL 阻断交付（它们是登记项不是缺陷）
- ❌ 为消灭 P2 风格问题而大改数值路径邻近代码
- ❌ 越界做设计一致性 / 数学语义审查（那是 final review 的职责）
- ❌ 把 quality-review 落账行写在 Milestones 表外（门禁不识别）
