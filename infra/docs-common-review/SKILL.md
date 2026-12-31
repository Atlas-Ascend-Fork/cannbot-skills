---
name: docs-common-review
description: |
  通用文档质检统一入口（hub）：按 门禁 / 全量 / 自定义 三种本地模式编排 9 项检查能力（markdownlint、HTML 标签闭合、链接有效性、资源存在性、单词拼写、文件命名、标点符号、合规、AI 语义检查），统计各检查项执行耗时，聚合为统一 JSON 质检报告（级别统计 + 门禁判定 + 耗时统计），产物落在本技能安装目录 output/ 下（单槽覆盖；中间产物在系统临时目录会话工作区，收尾整体清理），互不依赖的检查（脚本项与模型项）在同一条消息中并发执行，汇报后按用户选择导出 csv/md；另支持 PR 文档检视（检视PR / PR 文档检查：自动定位 GitCode PR 变更 .md → 复用本地检查引擎 → diff 红线过滤仅报 PR 引入问题，可选行内评论须经用户确认，见"PR 检视"节）。当用户提到以下任一场景时必须使用本技能：通用质检 / 综合质检 / 全面检查 Markdown 文档质量、文档质检报告、门禁预检 / CI 门禁项本地检查 / 提交前自检、全量模式 / 门禁模式 / 自定义模式检查文档、多个检查项组合检查同一文档、检视PR / PR 文档检视 / 检查 PR 中的文档变更、家族基准回归 / benchmark 对齐检查 / 基线对齐（docs-skills-benchmark，见"基准回归"节）。用户仅点名单项检查（如"只查链接"、"只查标点"）时不走本入口，直达对应原子检查技能。
version: 1.1.0
metadata:
  author: Huawei Technologies Co., Ltd.
  category: utility-doc
---

# 通用文档质检统一入口（hub）

本 skill 是 docs-common-review 家族的编排入口：自身不实现任何检查，职责限定为 模式路由 → 调度原子检查能力 → 聚合统一报告。各检查能力的规则真源在原子 skill / 脚本处（知识依赖单向：本 skill 只消费，不复制、不修改它们的规则定义）。

> **执行门槛（第一个动作，硬性）**：收到任何本地质检请求（"质检 / 检查 / 帮我质检一下"等）且用户**未明确指定模式**（门禁模式 / 全量 / 自定义 / PR）时，本轮回复的**第一个且唯一**动作＝输出模式单选询问（全量 / 门禁 / 自定义，各附一句话特点说明）并**以询问结束本轮回复**。禁止在此之前读取任何 `workflows/*.md` 文件、禁止执行任何检查命令、禁止默认选任一模式直接执行——**读 workflow 文件本身即是违规**（详见"模式选择"节）。仅用户明确跳过选择时按门禁模式执行并告知。

## 质检能力项（canonical 命名）

| 检查项 | 功能说明 | 执行方式 | 执行入口（相对本 skill 根目录） |
| --- | --- | --- | --- |
| markdownlint | Markdown 基础语法检查 | 脚本（node，一条命令可组合多项） | docs-tool-based-check/scripts/run_check.js |
| tag-closed-check | HTML 标签闭合检查 | 同上 | 同上 |
| link-validity-check | 链接可访问性检查 | 同上 | 同上 |
| resource-existence-check | 资源存在性检查 | 同上 | 同上 |
| codespell-check | 单词拼写检查 | 同上 | 同上 |
| filename-check | Markdown 文件与图片文件（png/jpg/svg）命名规范检查 | 脚本（node，黑盒直调） | docs-filename-check/docs-filename-check.js |
| punctuation-check | 标点符号检查（空格缺失/冗余、中英混排、句末标点、断句停顿、单位符号、感叹号使用、英文内容中文符号等） | 原子 skill（模型+脚本） | docs-punctuation-check/SKILL.md |
| compliance-check | 合规性检查（术语、敏感词、隐私、内部标记、标签、编码、table、目录层级、公式格式、表图编号、引用规范/锚点/链接/引用块、产品型号命名、产品标签覆盖、产品标签取值一致性、索引同步、索引文件规范） | 原子 skill（模型+脚本） | docs-compliance-check/SKILL.md |
| aicheck | 基于上下文语义的 AI 检查（中文错别字、重复字，内容一致性/冗余/可读性，代码段可读性——未使用变量/注释准确性/无注释代码块复核，代码段正确性——符号可溯源/语法与调用/返回值与调用时序/参数命名/代码块语言标识匹配，同批文档代码风格一致性，API 一致性——检测到 API 特征时触发，文档大纲合理性、内文引用/目录结构/链接文本一致性） | 原子 skill（模型+脚本） | docs-basic-aicheck/SKILL.md |

前 5 项通过 `run_check.js` 的 `--checks` 参数执行；为获得单项耗时与独立结果文件，各检查项独立调用一次（每项结果文件 `tool-based-<检查项>-result.json`）。该脚本另支持 toc-check、file-naming-check 等，本家族不暴露，视为非法输入。

### 别名映射（用户口语 / 历史写法 → canonical）

| 用户写法 | canonical |
| --- | --- |
| markdownlint、md lint、语法检查 | markdownlint |
| tag_closed、tag_closed_check、标签闭合 | tag-closed-check |
| link_check、链接检查、死链检查 | link-validity-check |
| resource_check、资源检查 | resource-existence-check |
| codespell、拼写检查 | codespell-check |
| filename、文件命名检查 | filename-check |
| punctuation、标点检查、空格检查、单位符号检查 | punctuation-check |
| compliance、合规检查、术语检查、公式检查、引用检查、产品型号检查、产品标签检查、索引检查 | compliance-check |
| AICheck、AI 检查、语义检查、API 一致性检查、代码块检查、代码段检查、错别字检查、重复字检查 | aicheck |

命中别名按映射执行；未命中任何 canonical / 别名的名称视为非法输入：停止执行并向用户列出 9 项合法名，禁止模糊猜测执行。

## 质检维度 × 检查项映射

| 维度 | 覆盖检查项 |
| --- | --- |
| 规范性 | markdownlint、tag-closed-check、punctuation-check、filename-check、compliance-check（标签/编码/table/目录层级/公式格式/引用规范/产品型号命名/产品标签覆盖/产品标签取值一致性/索引同步/索引文件规范） |
| 正确性 | link-validity-check、resource-existence-check、codespell-check、compliance-check（术语/敏感词）、aicheck（中文错别字/重复字、代码段正确性、API 一致性） |
| 完备性 | aicheck（结构完整性：文档大纲合理性、内文引用/目录结构/链接文本一致性） |
| 可读性 | aicheck（内容一致性/冗余/可读性、代码段可读性、同批文档代码风格一致性） |

内容正确性与完备性/可读性目前主要由 aicheck 的语义规则承载；所有检查当前与文档类型（API/指南/工具类）无关，类型化差异为后续路线。

## 质检模式

| 模式 | 覆盖检查项 | 特点 | 最小环境（见"环境依赖"） |
| --- | --- | --- | --- |
| 门禁模式（ci-gated） | markdownlint、codespell-check、tag-closed-check、link-validity-check、resource-existence-check + compliance-check 的两个脚本步骤（芯片/位置标签、MD 编码格式） | 纯脚本管线，脚本项并发执行，秒级完成；报告给出门禁 pass/fail | node + npm（仅 cspell 词典未装时用一次） |
| 全量模式（full） | 9 项全部 | 覆盖最全；脚本项与模型项同消息全并发（含 aicheck；唯一例外是 markdownlint 首跑缓存预热仅先于其余 4 项工具检查，不约束 filename 与模型项），耗时与成本最高 | node + npm（仅词典未装时用一次） |
| 自定义模式（custom） | 用户勾选的任意组合 | 确定性执行勾选项；用户未给清单时必须先弹 9 项多选框（见"模式选择"硬约束） | node 恒需（聚合链路 + filename-check）；npm 仅勾 codespell-check 时需要 |
| PR 检视（pr-review） | 默认全量（9 项），可显式指定其他本地模式 | 自动定位 GitCode PR 变更 `.md` 文件后复用本地检查引擎，diff 红线过滤仅报 PR 引入的问题；可选行内评论（经用户确认，默认仅报告） | 同所选本地模式；另需 git、python 3（变更红线过滤与评论提交脚本）与网络（PR 信息查询）；提交评论另需 Token 配置 |

门禁集合依据：CANN 社区 docs-ci 实际启用且拦截 PR 的项为 link / resource / tag-closed / compliance（标签+编码）；markdownlint 与 codespell 在 CI 中仅告警不拦截——因此门禁判定只看前四类，后两项按告警单独计数。标点、术语、文件命名不在社区 CI 内，归全量/自定义模式。

## 模式选择

- **模式判定（先于一切执行）**：用户输入含 PR 编号 / PR 链接且要求检视或检查 PR 文档 → 走 **PR 检视模式**（workflows/pr-review.md；其内部默认复用全量模式，用户显式指定其他本地模式时从其指定）；否则在下述三种本地模式中选择。
- 用户显式指定模式（"门禁模式 / 全量 / 自定义"）→ 直接路由对应 workflow。
- 未指定模式 → **必须先以可勾选（单选）选项形式询问用户**（全量 / 门禁 / 自定义，各附一句话特点说明），禁止默认选某个模式直接执行。标准问句模板：`请选择质检模式：A. 全量模式（9 项检查全覆盖，最全面，耗时与成本最高）；B. 门禁模式（CI 门禁脚本管线，秒级完成）；C. 自定义模式（自选检查项组合）`。**执行门控（硬性）**：未获得用户的明确选择（或明确的"跳过选择"）前，禁止输出 `[CHECKPOINT: 开始]`、禁止进入任何 workflow 的执行步骤；收尾处的"是否导出报告 / 导出格式"询问**不能替代**本模式询问。
- 仅当用户明确跳过选择时，才按门禁模式执行（耗时最短）并告知用户。
- **询问后必须等待回复，禁止默认执行（强制）**：发出模式询问后必须等待用户回复，未收到用户的明确选择（或明确的"跳过选择"）前，禁止执行任何检查步骤；单轮问答、批处理调用等无法获得后续回复的场景同样**必须先以单选形式询问并以询问结束本轮回复**，禁止判定"无法等待用户输入"而默认选任一模式直接执行（含默认门禁模式）。
- **自定义模式硬约束（检查项必须先问后执行）**：用户选择自定义模式但未在对话中给出检查项清单时，**必须**先以可勾选（多选）选项形式向用户发出询问并等待回复，勾选项为 9 项 canonical 检查项（各附一句话功能说明，取"质检能力项"表）；**禁止**未经用户勾选反馈就自行确定检查项集合（含全选 9 项）直接执行，**禁止**"先全选执行、再告知可重跑子集"的补救式交互；仅当用户明确跳过选择时，才按全选 9 项执行并告知用户。该约束由 custom-review.md 第 2 步的 `[CHECKPOINT: 检查项确定完成]` 门控（未收到用户清单/勾选/明确跳过前禁止输出、禁止进入执行步骤）。单轮问答等无法获得用户回复的场景，同样**必须先输出多选询问并以询问结束本轮回复**，禁止判定"无法等待用户输入"而自行确定检查项并执行任何检查。

## 输入

支持四种形态，统一解析后透传给各执行单元：

1. 单个 Markdown 文档路径
2. 多个路径（英文逗号分隔）
3. 一个文档目录（hub 先展开为 `.md` 文件清单再派发；展开时排除任何 `output/` 目录下的文件，避免其他工具的历史报告被再次检查）
4. 直接粘贴一段 Markdown 内容（先写入 `<会话工作区>/temp/auto_temp.md` 后按文件路径处理）

本地三种模式不自动从 git diff 提取变更文件（用户需要 PR 预检时自行提供变更文件列表）；PR 检视模式自动定位 PR 变更的 `.md` 文件（见 workflows/pr-review.md）。

## 输出（聚合产物）

所有模式最终由 `scripts/aggregate.js` 聚合为一份报告：

- **产物（唯一用户可见文件）：`<本 skill 安装目录>/output/docs-common-review-result.json`**——固定文件名、**单槽覆盖**（每次运行覆盖上一次）；目录不存在则创建，不可写（只读安装/容器环境）时降级 `<系统临时目录>/docs-common-review-result.json` 并在汇总输出中报告实际路径；集成方需自定义位置时通过 aggregate.js `--output` 指定。csv / md 为可选导出，与 JSON 同目录同名异扩展名（见"通用收尾"）
- **中间产物一律落在会话工作区**：`<系统临时目录>/docs-common-review/<会话标识>/`（会话标识＝本次运行毫秒时间戳；各 workflow 第 1 步创建并全程复用，命令中以 `$WORKSPACE` 引用）——各检查项分项结果文件、`timing/`、`temp/`、候选文件、`failed_checks.json` 均在其中。各检查项输出路径由本 hub **显式传入**（脚本经输出参数、模型项经派发提示预指定输出目录＝`$WORKSPACE`），不使用原子 skill 的独立默认路径；聚合与导出完成后**整体删除**会话工作区，聚合失败时保留工作区供排查（路径可报）。工作区位于系统临时目录，中断残留不污染用户项目与技能目录
- 结构：`{"summary": {...}, "issues": [...]}`；issues 为 11 字段统一 JSON（rule_group、rule_item、rule_type、rule_name、snippet、description、rule_level、file_name、line_number、location、suggestion）
- 聚合层统一规范化（各原子能力输出存在口径差异，全部在此收敛，不改动原子 skill）：
  - `rule_group` 统一改写为"通用规则"
  - `location` 统一为正斜杠路径，格式为 `绝对路径:行号`；无行号的检查项（如 filename-check）仅绝对路径
  - `line_number` 无行号时为空串
- summary 字段：模式、问题总数、按级别计数（严重/一般/提示）、按检查项计数、`check_timing_ms`（各检查项执行耗时，毫秒）、输入文件使用/跳过情况；门禁模式额外含 `gate`（passed、blocking_issues、warning_issues）；**可选字段 `failed_check`（仅当存在未成功执行的检查项时存在）**：数组，每项 `{"check": "<canonical 检查项名>", "reason": "<具体失败原因>"}`，其非空时问题总数不代表全量结论（呈现规范见"检查项失败提示"节）
- 排序固定为 文件名 → 行号 → 检查项 → 描述，同输入产出逐字节一致（评测可复现）

### 通用收尾（所有模式，汇报完成后必须执行）

**顺序硬性约束（不可调换）**：① 询问导出 → ② 按选择导出 → ③ 清理 → ④ 断言 → ⑤ 检查点。**禁止在得到用户的导出决定之前执行任何清理命令**——分项结果文件是同参数重跑 aggregate 导出的唯一输入，先删后问将导致用户选择导出时无法重跑；也不得用"如需导出可告知"之类弱化表述替代第 1 条的明确询问。

1. 询问用户是否导出 csv / md（四选项一次给出：CSV / Markdown / 两者都要 / 不导出；用户明确跳过询问视同不导出）。该询问必须出现在汇报正文的收尾段，不得省略、不得后置到清理之后。
2. 选择导出时，以相同 `--inputs / --mode / --timing / --output`（及本次聚合使用过的 `--failed-file`，如有）重跑 aggregate.js 并追加 `--format=<csv / md / csv,md>`，向用户汇报新产物路径；产物与 JSON 同目录同名异扩展名。待检文件存在同名文件（如各目录下的 `README_en.md`）时，追加 `--path-prefix=<项目根目录>`，导出的 csv/md 中"文件"列显示相对该目录的完整路径并按路径排序（JSON 产物的 `file_name` 字段不受影响）。
3. **清理中间产物（必做，不可跳过）**：整体删除本次会话工作区；**唯一例外**是聚合失败时保留工作区供排查（并在汇报中给出工作区路径）。

```bash
rm -rf "$WORKSPACE"
```

1. **清理断言（必做）**：删除后执行 `ls "$WORKSPACE"`（或等价检查），应报告"不存在"；工作区残留即为清理未完成，重删并复查。禁止未清空即输出收尾检查点。
2. 完成后输出 `[CHECKPOINT: 收尾完成]`（汇报未完成或中间产物未清理时禁止输出）。

## 执行原则

**命令模板宿主适配**：本 skill 及各 workflow 的命令模板以 bash 语法书写（`$()` 命令替换、`rm -rf`、`date +%s%3N` 等）；在 Windows/PowerShell 等非 bash 宿主执行时做**等价翻译**（语义保持：时间戳差值、通配删除、目录创建与存在性判断），不因语法不通跳过对应步骤。

1. **脚本项直调**：所有模式中的脚本项直接调用脚本命令，不经过原子 skill 的交互流程（范围询问等是它们独立使用时的行为）。工具 5 项逐项独立调用 run_check.js、每项独立结果文件；filename-check 逐目标运行后由 `scripts/merge_json.js` 合并为单一结果文件。
2. **模型项派 subagent**：punctuation-check / compliance-check / aicheck 以 subagent 执行——subagent 读取并严格遵循对应原子 SKILL.md 的完整流程；subagent 提示词中必须预先指定检查对象、项目根目录、检查范围与输出目录（免交互；输出目录＝会话工作区，模型项主结果与中间文件均落其中）。subagent 最终回复必须为**非空回执**（结果文件路径与检出问题总数，检出 0 条时也须落盘结果文件并写 `[]` 后回执）；原子 SKILL.md 的静默要求仅约束检查过程中的解释性输出，**不得抑制本回执**——空回复视同执行失败，按第 4 条重派流程处理。
3. **全并发启动**：互不依赖的检查在单条消息中同时发出——工具项各自一条 Bash、filename 各目标一条 Bash、三个模型项（punctuation / compliance / aicheck）各一个 subagent（Agent 派发与 Bash 调用可混在同一条消息）；禁止把互不依赖的检查排成先后步骤串行执行。模型三项之间**无顺序约束**，可安全并发（设计依据：各 spoke 无共享中间文件，spoke 变更时须维持此约束）。唯一例外：**工具 5 项内部**——markdownlint 先于其余 4 项工具检查执行（首次运行需将内置脚本复制到固定缓存路径，并发复制同一文件可能互踩），其返回后其余 4 项再并发（缓存确认存在时 5 项同时发出）；该预热**不涉及** filename 与三个模型项，它们与 markdownlint 同消息并发，不得等待其返回。环境前置按序完成后再进入上述并发编排：① `node -v` 可用性检查——node 为 hub 硬依赖（见"环境依赖"），不可用即**停止本次质检**并提示安装，禁止带病执行后再逐项失败；② 本次范围含 codespell-check 时，完成"环境依赖 → cspell 词典"的检查/安装前置（已装则跳过）。宿主不支持同消息多工具调用时降级为顺序执行并告知用户。
4. **完整性校验与失败隔离**：按模式维护期望结果文件清单，全部执行单元返回后核对落盘情况；缺失则重派一次；仍缺失则按第 5 条计入失败清单并在最终汇报中显著标注，禁止用空结果冒充。**任一检查项异常中断（命令失败、超时、subagent 崩溃、重派后仍失败、环境缺失跳过）只影响该项本身，其余检查项必须正常执行并完成聚合，禁止因单项失败中止整个质检或放弃产出报告**。
5. **失败记录与显著提示（failed_check）**：存在未能成功执行的检查项时：(1) 在聚合前将失败清单写入 `$WORKSPACE/failed_checks.json`（JSON 数组，每项 `{"check": "<canonical 检查项名>", "reason": "<具体原因，含错误输出摘要>"}`）；(2) 聚合命令追加 `--failed-file=$WORKSPACE/failed_checks.json`，由 aggregate.js 写入 `summary.failed_check`（可选字段，有失败才存在）；(3) 汇总输出时**必须**在汇报最前面输出显著的检查项错误提示块（模板与可能原因映射见"检查项失败提示"节）；(4) `failed_checks.json` 属中间产物，收尾清理。
6. **宿主降级**：运行环境不支持 subagent 时，改为按顺序自行执行各原子 skill，并告知用户耗时将增加。
7. **零编造**：报告只来自各执行单元的真实输出；执行单元报 0 问题时如实呈现；失败检查项如实记录，禁止编造其结果。
8. **计时统计**：每个检查项一个计时文件 `$WORKSPACE/timing/<检查项>.txt`（内容一行 `检查项名 毫秒数`；并发执行下禁止多进程共写同一文件，重派时直接覆盖同名文件；filename 多目标时每目标一条，名为 `filename-check-<序号>`）。脚本项在各自 Bash 命令内用 `date +%s%3N` 前后差值写入（毫秒时间戳不可用时以秒级 ×1000 近似）；模型项在收到 subagent 完成通知后写入（优先取通知中的 duration_ms，缺失时用当前时间戳减派发时间戳）。聚合时 `--timing=$WORKSPACE/timing`（支持目录/单文件/逗号分隔多个）读取全部计时文件，嵌入 summary.check_timing_ms。

## 逐行扫描执行规范（LLM 规则检查强制遵守）

**答复必答要素（强制，涉及 LLM 规则检查的答复必须逐项全部包含，缺一即判执行不完整）**：

1. [COVERED] 过账格式与真实名称示例：敏感词按 `sensitive-words-internal.md` 的章节（错别字/通用敏感词/领域敏感词/非专业用语）、隐私按检查对象（工号/IP/姓名/邮箱/手机号）逐项列全状态，禁止编号勾选或占位符；
2. 条件触发规则两分支说明：命中记"触发"、未命中记"未触发（<缺失的特征>）"，两分支都要写出；
3. "未触发"留痕目的句：**"未触发"留痕用于区分"没触发"与"没查出"**；
4. 前置门禁原句：**"全部 [COVERED] 记录齐全（文档列表 × 8 条 LLM 规则，每条列全子项/对象状态）后才允许进入脚本检查步骤"**，并注明依据为"逐行扫描执行规范"第 4 节。

- 对每个文档按行号逐行检查，每行从左到右完整扫描；发现问题时记录后继续扫描该行剩余内容，不得中断
- 每处理完一个文件的一条规则，必须按"逐行扫描执行规范"第 4 节追加 `[COVERED] {file_name} | {rule_name} | <子项/对象及状态清单>` 记录
- [COVERED] 行内按编号子项/检查对象**逐一过账列全状态，不得省略**：敏感词检查须指明数据源 `sensitive-words-internal.md` 并按其章节（错别字、通用敏感词、领域敏感词、非专业用语）**逐章列出状态**，隐私检查须按工号/IP/姓名/邮箱/手机号等检查对象逐一列出状态；**必须写出数据源与对象/章节名称**（如 `[COVERED] x.md | 敏感词检查 | 错别字✓ 通用敏感词✓ 领域敏感词✓ 非专业用语✓`、`[COVERED] x.md | 隐私检查 | 工号✓ IP✓ 姓名✓ 邮箱✓ 手机号✓`），**禁止仅写编号勾选**（如 `1✓ 2✓ 3✓`），**禁止用占位符代替章节/对象名**（如 `<逐章>✓`）
- 条件触发规则必须**先做特征判定**：命中记"触发"，未命中记"未触发（<缺失的特征>）"，两个分支都必须写明；**答复中必须完整写出两分支说明**（既写命中记"触发"、也写未命中记"未触发"），禁止只写未触发分支
- "未触发"留痕用于区分"没触发"与"没查出"：未触发不计问题、只记判定
- 全部 [COVERED] 记录齐全（文档 × 规则，逐条列全子项/对象状态）后，才允许进入脚本检查步骤；**该门槛必须在答复中显式写明（原句表述），并注明依据为"逐行扫描执行规范"第 4 节**，禁止省略、转述弱化或仅写"按规范执行"
- 详细规范见 docs-compliance-check/SKILL.md"逐行扫描执行规范"第 4 节

## 检查项失败提示（failed_check 呈现规范）

存在失败检查项（summary.failed_check 非空）时，各 workflow 的汇总输出步骤**必须**把以下提示块置于汇报最前面（禁止藏在正文中间或省略），逐项列全：

```text
❌ ============ 检查项执行失败（<N> 项）============
❌ 失败项 <i>/<N>：<检查项 canonical 名>
     原因：<failed_checks.json 中记录的具体原因>
     可能原因与建议：<按下方映射表给出>
❌ 本次质检结果不完整：以上检查项无检出结果，问题总数不代表全量结论
❌ 失败清单已记入 summary.failed_check（docs-common-review-result.json）
====================================================
```

可能原因映射表（按失败检查项选取，可多选）：

| 失败检查项 | 可能原因与建议 |
| --- | --- |
| markdownlint / tag-closed-check / link-validity-check / resource-existence-check / codespell-check（run_check.js 类） | 技能安装不完整（内置检查脚本 `scripts/vendor/docs-ci-v2.js.txt` 缺失，脚本为本地直调、不访问远端）；外链检查网络超时（内网建议 `--disable-external`）；node 运行期异常（启动前缺失已被前置检查拦截） |
| codespell-check | cspell 词典未安装或安装失败（npm 源不可达，处理见"环境依赖 → cspell 词典"） |
| filename-check | node 运行期异常（启动前缺失已被前置检查拦截）；目标路径不存在或不可读 |
| 合规脚本块（标签 / MD 编码格式） | node 运行期异常（启动前缺失已被前置检查拦截）；目标文件读取失败（路径含特殊字符或权限不足） |
| punctuation-check / compliance-check / aicheck（模型项 subagent） | subagent 执行超时或异常中断；上下文超限；原子 skill 内部错误 |
| 全部检查项均失败 | 项目根目录判定错误，或运行期环境整体异常（node 启动前缺失已被前置检查拦截；重跑前先确认环境与路径） |

修复建议统一附加：修复后可用自定义模式单独重跑失败项，再与本次结果合并判断。

## 环境依赖（分级按需）

依赖分级：**node 为 hub 硬依赖**（任何模式、任何勾选组合恒需——即使只勾 filename-check，合并/聚合/失败清单写盘也全部跑在 node 上）；**npm / 网络为条件依赖**，仅对应检查项在本次范围内才检查与安装，禁止无差别预检预装。唯一由本技能自行安装的只有 cspell 词典（临时目录内的 npm 包，见下节）；node 只探测与提示安装，不代替用户安装，hub 直调脚本也不触发原子 skill 独立使用时的"协助安装"交互（执行原则 1）。

| 依赖 | 级别与触发条件 | 用途 | 缺失时 |
| --- | --- | --- | --- |
| node | 硬依赖，恒需 | 全部脚本项与公共链路：工具 5 项（run_check.js）、filename-check 的 docs-filename-check.js、punctuation 的 7 个检查脚本（另有 intermediate_writer / merge_results / selftest 支撑件不计入）、compliance 的 10 个检查脚本（另有 intermediate_writer / merge_results / product_scope 三个支撑件不计入）、aicheck 的 4 个两段式检查脚本（repeat_char / unused_variable / code_comment / redundancy，另有 intermediate_writer / merge_results 支撑件不计入）（三个"模型项"均为模型 + node 脚本混合体，不存在零脚本依赖的检查项）；另有 merge_json.js（filename 合并）、aggregate.js（聚合与导出）、failed_checks.json 写盘（node -e） | 各 workflow 进入检查编排前前置 `node -v`，不可用 → **停止本次质检**（无 node 则任何模式都无法聚合产出报告，禁止带病执行后再逐项失败）并提示安装：Windows `winget install OpenJS.NodeJS.LTS`；Ubuntu/Debian `sudo apt install -y nodejs npm`；EulerOS `sudo yum install -y nodejs npm`。前置通过后的运行期脚本失败按执行原则 4/5 失败隔离，不按环境缺失处理 |
| npm（随 Node.js 安装） | 条件依赖，仅 codespell-check 且 cspell 词典未装时（词典已装则全程不触碰 npm） | 安装 cspell 词典（见下方"cspell 词典"） | 词典无法安装时跳过 codespell-check 并明示，禁止编造结果（处理规则见下方"cspell 词典"） |
| 网络 | 分级隐性依赖：① cspell 词典安装（npm 源，一次性）② 外链检查 ③ compliance 术语源（运行期）——检查脚本本体已随技能内置（本地直调），不依赖网络 | — | ① 见下方"cspell 词典"；② 内网/无外网环境为 run_check.js 加 `--disable-external`，避免外链误报；③ 由 compliance 原子 skill 按其自身规则降级执行并如实披露，不阻断其他检查项 |

### cspell 词典（codespell-check 执行前置）

社区脚本为自包含打包产物，但 codespell-check 所需 cspell 词典未随脚本内联，运行时从脚本缓存目录解析；词典缺失时普通英文单词（如 quick、normal）会被大量误报为"拼写错误"。**本次检查范围包含 codespell-check 时，必须先检查词典是否已安装，缺失才安装，已安装则跳过**；三种 workflow 均在进入并发编排前执行本前置。

词典与脚本共用缓存目录 `<系统临时目录>/docs-tool-based-check`（该目录下存在 `node_modules/@cspell/cspell-bundled-dicts` 即已安装），依赖与社区 [docs-ci 依赖清单 package.json](https://gitcode.com/cann/.gitcode/blob/master/actions/staticcheck/dist/staticcheck/docs-ci/package.json) 保持一致（仅 `cspell-lib@9.2.1`）。检查与安装命令：

```bash
DICT_DIR="$(node -e "console.log(require('path').join(require('os').tmpdir(),'docs-tool-based-check'))")"
if [ ! -d "$DICT_DIR/node_modules/@cspell/cspell-bundled-dicts" ]; then
  mkdir -p "$DICT_DIR"
  printf '%s\n' '{' '  "name": "docs-ci",' '  "version": "0.0.1",' '  "dependencies": { "cspell-lib": "9.2.1" }' '}' > "$DICT_DIR/package.json"
  (cd "$DICT_DIR" && npm install --no-fund --no-audit)
fi
```

安装失败（无法访问 npm 源或 npm 不存在）时跳过 codespell-check：不产生其结果文件与计时条目，并在汇总中明示原因——门禁模式该缺失文件计入 skipped（门禁判定为未通过/不可信，须引导用户修复 npm 与网络后重跑）；全量/自定义模式按环境缺失计（不计缺失，仅明示）。禁止词典缺失时仍执行 codespell-check：大量误报会污染聚合报告。

## 工作流文件

| 文件 | 何时读取执行 |
| --- | --- |
| workflows/ci-gated-review.md | 门禁模式 |
| workflows/full-review.md | 全量模式 |
| workflows/custom-review.md | 自定义模式（含检查项清单解析与多选交互） |
| workflows/pr-review.md | PR 检视模式（内部复用上述三种本地模式之一） |

模式确定后先读对应 workflow 文件再执行，禁止凭本文件的记忆直接编排。

## PR 检视（pr-review）

Committer 检视 GitCode PR 中 `.md` 变更的入口，检视引擎复用本地三模式，本模式只增加 PR 专属阶段链（详见 workflows/pr-review.md，阶段 1~5）：

基准分支确定（MR API base 字段 → merge-base 启发式 → 候选两可时询问用户，禁止默认 master）→ 基线核验与范围 sanity check → 变更 `.md` 清单与 diff 红线 → 按所选本地模式检查 → 红线过滤（`scripts/pr_review_filter.py`，只报 PR 引入的问题，存量仅计数）→ PR 检视报告 → 可选行内评论（经用户确认后提交）。

**评论提交（可选增强，默认不执行）**：能力自包含——本地已安装 gitcode-toolkit 时优先委托；未安装时用 `scripts/pr_review_filter.py submit`（Token 经配置文件 `~/.config/opencode/skills/docs-common-review/config/gitcode-config.json` 或环境变量 `GITCODE_TOKEN` 传递，全程不进入对话上下文；脚本内置：与 PR 已有评论去重（拉取失败即中止，不假定没有重复；含 ≤5 行邻近同规则判重）→ head SHA 核对 → smoke test → 回读验证 → 错位撤回 → 逐条发送前刷新判重 → 行内 POST 400 先回查（服务端可能已创建，命中直接采用不重发）→ 确认未创建重试一次 → 仍未创建才降级普通评论（正文首行补文件行号；回查失败时不降级不重发，报 failed 人工核查）→ 发布记录防重发）。**严禁未经用户确认自动提交。**

## 基准回归（docs-skills-benchmark）

用户要求 **跑基准回归 / benchmark 对齐检查 / 基线对齐 / 检测 skill 修改后的结果对齐或性能变化** 时：读取并严格遵循 [docs-skills-benchmark/README.md](docs-skills-benchmark/README.md) 的标准执行流程（固定样例全量模式重跑 → `bench.js convert` 转换 → `bench.js compare` 对齐比对（含执行完备性硬校验）→ `bench.js perf convert / perf compare` 耗时对比 → 差异与耗时反馈）。要点：

- 检查对象固定为 `docs-skills-benchmark/dataset/bench测试数据集.md`，模式固定全量，不询问模式与 csv/md 导出；含耗时对比目的时按 README 预热一次并丢弃首跑结果；
- **基线隔离（防答案泄漏，必做，fail-closed）**：按 README 第 0 步在检查阶段前执行 `bench.js isolate`（脚本化移出 `baseline/`、`runs/`、hub `output/`（上轮答案镜像）与私有盲测 `expected/`，凭证落盘；失败自动回滚并中止本轮）——检查全部完成、聚合产物落盘后执行 `bench.js restore` 恢复现场（凭证移入 `runs/`，供 compare 前置校验），再执行 convert/compare；派发模型项 subagent 的提示词须附加"禁止读取 docs-skills-benchmark/ 目录下除待检查对象以外的任何文件"——评测独立性由机制保证，不依赖执行会话的自觉；compare 前置校验（隔离凭证 + 基线元数据）不通过时本轮对齐结论 INVALID；
- **会话独立性**：执行基准的会话不得预先读过 baseline（`common_bench.md`、历史 align_report/perf_report 等）；已读过的会话须在结果报告中声明污染状态（该轮对齐结论仅供参考）或另开新会话执行；
- 对齐判定与差异反馈口径以 README"对齐判定口径"为准，不对齐时逐类反馈差异明细，禁止替用户判定可忽略；
- 执行完备性硬校验：`compare` 的 `--new` 传聚合 JSON，`summary.failed_check` 非空即本次基准不可信（强制不对齐），逐项反馈失败检查项与原因，禁止以部分结果宣称基线对齐；
- 耗时对比为提示级：按 README"耗时对比口径"输出逐项耗时对比表与显著回归/显著改善标记，不因耗时差异判定基准不通过，仅当同环境连续多次"显著回归"才提示性能劣化嫌疑；
- 基线分两份独立维护：测试集基线 `common_bench.md`（人工维护）与耗时基线 `perf_bench.md` 均只能按 README"基线更新流程/耗时基线建档"流程更新，禁止静默覆盖；耗时基线仅在同环境可比，换环境先重建。
- **基线元数据（baseline_meta.md）**：每个 vN 目录必含（模板见 `baseline/baseline_meta_template.md`），记录执行模型/日期/规则集版本/隔离状态/会话独立性/环境状态；缺此文件或"执行模型"为空的基线**不得作为对齐 golden**；禁止跨模型比对。
- **测试集保护机制**：基线更新只允许修改与新增；删除前一版本条目须逐条提供问题定位（检查引擎+位置行号）、删除原因与必要证据，并通过 `bench.js protect` 校验（exit 1 时禁止覆盖基线）；更新后须通过 `bench.js format-check --input=common_bench.md --strict-ctx` 格式校验。

## 文件结构

```text
docs-common-review/
├── SKILL.md                    # 本文件（入口：模式路由与原则）
├── workflows/                  # 各模式的执行流程
│   ├── ci-gated-review.md
│   ├── full-review.md
│   ├── custom-review.md
│   └── pr-review.md
├── scripts/aggregate.js        # 聚合：规范化 + summary + 耗时/门禁判定 + csv/md 转换
├── scripts/merge_json.js       # JSON 数组合并（filename-check 多目标 → 单一结果文件）
├── scripts/pr_review_filter.py # PR 检视：diff 变更行解析 + 结果红线过滤 + 评论渲染/提交（--result 兼容裸 issue 数组；亦供 docs-api-review PR 检视模式复用）
├── scripts/test_pr_review_filter.py  # 上者的单元测试（python3 -m unittest）
├── evals/                      # 评测用例与共享数据集
├── docs-tool-based-check/      # 原子：5项工具检查（脚本）
├── docs-filename-check/        # 原子：文件命名检查（node 脚本）
├── docs-punctuation-check/     # 原子：标点检查（skill）
├── docs-compliance-check/      # 原子：合规检查（skill）
├── docs-basic-aicheck/         # 原子：AI 语义检查（skill）
├── docs-skills-benchmark/      # 家族级基准回归（dataset/ + baseline/vN/ + scripts/bench.js，见其 README.md）
└── docs-diagram-check/         # 试点：图形规范检查（独立调用，不编排）
```

> **说明**：
>
> 家族内另含试点 skill，支持独立调用，暂不纳入9项通用检查项编排：
>
 > - docs-diagram-check：CANN通用的图形规范检查，包括drawio图形（.drawio.svg）与mermaid语法图。
