# CANNBot Skills 治理规范

本文档定义 CANNBot Skills 生态的治理模型、角色职责与决策流程。

📖 [贡献指南](CONTRIBUTING.md) · [开发规范](STANDARDS.md) · [README](../README.md)

---

## 一、治理原则:成文法 + 判例法

采用 **成文法(Statutory Law)与判例法(Case Law)互补** 的治理模型:

### 1.1 成文法(格式规则，UT 看护)

**适用范围**　Skill、Agent、Team 和插件的格式、结构与依赖，以及仓库和 PR 的自动化检查。

**执行与判定**　[PR 的 UT 入口](../.gitcode/scripts/ut.sh) 无参数调用 [`tests/run-tests.sh`](../tests/run-tests.sh)，等同于 `--fast`，只运行 L1 测试。下表列出规则级别。实际覆盖范围取决于选中的测试和发现的文件，测试脚本返回非零退出码时阻断 UT。

**Skill、Agent 与 Team 规则**

规则编号由首列前缀和表内两位数字组成，例如 `S-STR-08`。字段与内容检查见 [skill_validator.py](../tests/lib/skill_validator.py) 和 [rules.yaml](../tests/lib/rules.yaml)。[test-helpers.sh](../tests/lib/test-helpers.sh) 负责文件发现、跨文件检查以及 `references/`、`./` 开头的 Markdown 链接和 `{file:…}` 引用检查。

| 对象与规则前缀 | L1 入口 | 错误 | 告警 |
| --- | --- | --- | --- |
| Skill 结构 `S-STR` | [skills/test-structure.sh](../tests/unit/skills/test-structure.sh) | 01–10、12、15–19，含元数据、目录命名、相对链接。17 检查 `when_to_use` 类型 | 11、14、20、21。17 在 `description` 与 `when_to_use` 合计超过 1536 字符时告警 |
| Skill 内容 `S-CON` | [skills/test-content.sh](../tests/unit/skills/test-content.sh) | 01–03，名称与目录一致、触发关键词、触发条件 | 04–06，渐进式披露、反模式措辞、引用深度 |
| Agent 结构 `A-STR` | [agents/test-structure.sh](../tests/unit/agents/test-structure.sh) | 01–09，含 `agents/<name>.md` 元数据、`mode`、技能依赖和相对链接 | 14，保留前缀 |
| Agent 内容 `A-CON` | [agents/test-content.sh](../tests/unit/agents/test-content.sh) | 01–02，名称与文件名一致、触发关键词 | 03–06，触发条件、渐进式披露、反模式措辞、引用深度 |
| Team 结构 `T-STR` | [teams/test-structure.sh](../tests/unit/teams/test-structure.sh) | 01–05、07、08，含 `AGENTS.md` 元数据、依赖和相对链接。若有 `references/`，须含 `.md` 文件 | 无 |
| Team 内容 `T-CON` | [teams/test-content.sh](../tests/unit/teams/test-content.sh) | 01–02，目录为 kebab-case、团队触发关键词 | 03，触发条件 |

- **触发检查豁免**　Skill、Agent 和 Team 设置 `disable-model-invocation: true` 时均跳过内容规则 02 和 03。`mode: subagent` 也会单独跳过 `A-CON-03`。
- **覆盖范围**　`S-STR-13` 和 `T-STR-06` 未启用。结构和内容检查只覆盖实际发现的文件。当前 Skill 扫描路径未包含 `runtime/`，Agent、Team 与插件检查依赖相应目录存在。发现阶段按名称去重，唯一性检查又只读取首行路径，因而 `S-STR-15`、`A-STR-09` 和 `T-STR-07` 的重名检查可能漏报。
- **Team 版本**　[test-version.sh](../tests/unit/teams/test-version.sh) 在检测到依赖文件变更且版本回退时返回失败。只降低版本号时检查通过。仅有 SemVer 格式错误时，脚本打印失败信息但仍返回 0。依赖变更未升版时告警，可用 `--auto-fix` 递增 PATCH。`plugin.json` 与 `marketplace.json` 或 `package.json` 版本不一致时也会告警。

**评测集、仓库检查与专项回归**

| 检查 | 执行范围与判定 |
| --- | --- |
| [S-EVAL-01](../tests/unit/skills/test-evals-required.sh) 全仓基础检查 | 受管域一级 Skill 的 `evals/evals.json` 须为合法 JSON 对象，且 `skill_name` 为非空字符串。缺文件时，[存量基线](../tests/system/config/evals-legacy-baseline.txt)内告警，基线外阻断。已有文件不满足格式要求时一律阻断，名称与目录名不一致仅告警。 |
| `S-EVAL-01` PR 逐题检查 | 有 `pr_filelist.txt` 时，对受影响 Skill 下的全部题库和直接变更且仍存在的题库（含 Team）执行[逐题格式校验](../tests/system/scripts/evals_json_parser.py)，失败即阻断。仅修改 `SKILL.md`、脚本或参考资料也会触发。 |
| [跨组件依赖图](../tests/unit/test-dependency-graph.sh) | [dependency_validator.py](../tests/lib/dependency_validator.py) 对路径、依赖、环路和安装清单覆盖等问题报错（`DG-ENV`、`DG-01` 至 `DG-06`、`DG-09` 至 `DG-11`）。孤立 Skill 和 Agent 仅告警（`DG-07`、`DG-08`）。 |
| 仓库格式 | [ANCHOR](../tests/unit/test-markdown-anchors.sh) 调用 [markdown_anchor_validator.py](../tests/lib/markdown_anchor_validator.py) 检查同页和跨文件锚点，目标 Markdown 文件已存在但找不到标题或 HTML 锚点时阻断。[换行符检查](../tests/unit/test-line-endings.sh) 拦截扫描范围内的 CRLF，支持 `--auto-fix`。 |
| [运行器增量识别](../tests/unit/test-runner-incremental.sh) | `RI-01` 至 `RI-10` 检查域目录、插件内嵌 Skill 和非 Skill 路径的识别，失败即阻断。 |
| 安装回归 | 检查 [init.sh](../tests/unit/install/test-init-install.sh)、[安全安装](../tests/unit/install/test-safe-install.sh)及[恢复](../tests/unit/install/test-safe-install-resilience.sh)（`SI-01` 至 `SI-03`）、[安装完整性](../tests/unit/install/test-install-integrity.sh)（`SEC-01` 至 `SEC-05`、`SEC-07` 至 `SEC-12`）和[回退](../tests/unit/install/test-install-fallback.sh)（`FB-01` 至 `FB-04`）。 |
| [多工具适配](../tests/unit/install/test-init-tool.sh) | 默认检查 OpenCode、Claude、TRAE、Cursor、Copilot、CodeArts，01–04、07 为错误，05–06 为告警。`TR-08` 和 `CX-09` 对官方插件报错、对社区插件告警。`CX-09` 需显式执行 `test-init-tool.sh --tool codex` 或该脚本的 `--all`。 |
| 专项契约测试 | 覆盖 [GitCode Issue 工作流](../tests/unit/infra/test-gitcode-issue-workflow.sh)、[知识类 Skill](../tests/unit/infra/test-knowledge-skills.sh)、[TileLang 源码路径](../tests/unit/test-tilelang-source-paths.sh)、[跨代迁移](../tests/unit/test-cross-gen-migration.sh)、[进化诊断](../tests/unit/test-evolution-diagnosis-contract.sh)、[进化评测](../tests/unit/test-evolution-evaluation-contract.sh)和[模型推理性能](../tests/unit/test-model-infer-perf.sh)。 |

**PR 独立任务与 L2 行为测试**

- [PR 流水线](../.gitcode/workflows/cannbot-skills_actions.yml)单独执行 `Changelog_fragment`、`Static_Vet` 和 `ST_test` 等任务。普通 PR 不得直接修改 `CHANGELOG.md`，变更片段按 `docs/changelog.d/<PR号>.<类型>.md` 命名，详见 [changelog.py](../scripts/changelog.py) 和[单测](../tests/unit/test_changelog.py)。`ST_test` 由 RDV 执行动态评测。
- L2 行为测试需在具备 AI CLI 的环境中运行 `tests/run-tests.sh --category behavior`，包括 [Skill 行为测试](../tests/behavior/skills/test-universal.sh)和[安装行为测试](../tests/behavior/install/test-init-behavior.sh)。默认 L1 不执行这两项。

**治理原则**

- **单一真源**　以主线实际执行的校验代码和 CI 配置为准，文档与实现不符时及时订正。`warn` 仅提示改进建议，辅助评审脚本和人工建议不得自行增加成文法阻断项。
- **存量基线（棘轮机制）**　新强制规则可以用一次性基线记录历史缺口。维护者在评审时应确保基线只减不增，补齐后移除对应条目。当前 `S-EVAL-01` 读取工作树中的基线，未自动比较目标分支的基线增量。
- **设计边界**　对已发现的对象，`S-STR-06`、`S-STR-10`、`A-STR-06` 和 `T-CON-01` 检查 kebab-case，`S-CON-01` 和 `A-CON-01` 检查名称一致性。域前缀选择、知识依赖方向和功能边界按 [STANDARDS.md](STANDARDS.md) 与 [§1.2 判例法](#12-判例法设计决策讨论裁决)裁决。
- **同步演进**　修改规则时同步更新相关配置、校验实现和测试。新增规则须说明动机、覆盖范围和误报风险，合入主线后再更新本节。

### 1.2 判例法(设计决策，讨论裁决)

**适用范围**:成文法无法覆盖的设计层面问题，需人工判断的场景。

**裁决机制**:
```
提出(Contributor PR/Issue) → Committer 评审决策
                                    ↓
                              ┌─ 复杂/争议性 → SIG 会议讨论决议
                              │
                              └─ 常规 → Committer 独立裁决
                                    ↓
                              归纳为判例(来源可为 SIG 纪要 或 PR 评审意见)
                                    ↓
                              存在争议 → 发起 SIG 重新讨论
```

**判例来源**:

| 来源 | 说明 |
|------|------|
| SIG 会议纪要 | 集体讨论形成的决议 |
| PR 评审意见 | Committer 在 PR 中做出且**实际被采纳**的设计决策(被驳回的意见不构成判例) |

**判例冲突处理**:SIG 会议纪要 > PR 评审意见。当两者存在分歧时，以 SIG 集体决议为准，PR 评审意见被覆盖(不视为无效，但被 SIG 决议取代)。

**典型适用场景**(非穷尽):
- Skill 功能边界划分(一个新 Skill 应独立存在还是并入已有 Skill)
- Agent 职责范围设计(某工作应由哪个 Agent 负责)
- Skill 分类归属(知识库类 vs 工具辅助类的边界判断)
- 知识依赖方向设计(哪个 Skill 是真源 Skill)
- 跨域 Skill 的领域归属
- 新域前缀的引入

**判例生命周期**:解决一类没出现过的问题 -> 记录判例 -> 形成基础规则 -> 发生争议时在 SIG 重新讨论。

### 1.3 事实来源与设计论证原则

**规则和判例的可靠性来自两个维度的约束**:

**事实溯源**(适用于技术内容声明——API、参数、行为、错误码等):

| 可信来源 | 示例 |
|---------|------|
| 仓库内已确立的标准规范 | `docs/STANDARDS.md`、`tests/lib/rules.yaml` |
| CANN 官方文档 | 产品文档、API 参考、发布说明 |
| [CANN 社区代码仓](https://gitcode.com/cann)中的实际实现 | 源码、示例工程 |
| 用户在生产环境中的反馈 | Issue、需求单、实际报错日志 |
| 自动化测试中积累的统计数据 | 行为测试用例、覆盖率报告 |

> 技术声明必须有可信来源引证，**禁止编造 API/参数/行为**。

**设计论证**(适用于架构与设计决策——边界划分、职责分配、依赖方向等):

设计知识本身未必基于事实，而是基于判断。此类决策要求**有合理的推理论证**，包括但不限于:
- 真实案例对比(方案 A vs 方案 B 在同类场景下的表现差异)
- 代价权衡分析(选择某方案的可接受代价是什么)
- 已有判例参考(历史同类决策如何处理的)
- 长期演进影响评估

> 设计决策禁止"我认为"式的武断判断——可以基于判断，但判断必须有论证过程。

---

## 二、准入裁决

合入规则的详细 checklist 见 [CONTRIBUTING.md](CONTRIBUTING.md#质量与准入门槛)。裁决机制与治理原则一致:

- **成文法事项**(格式、命名、结构合规，已有功能回归)→ CI 自动裁决，不通过则阻断
- **判例法事项**(设计评估、价值判断、定位分析)→ Committer 人工裁决

---

## 三、角色与职责

### 3.1 Committer

Committer 清单见 [SIG CANNBot 社区页面](https://gitcode.com/cann/community/tree/master/CANN/sigs/cannbot)。

- 负责判例法决策:就 Skill/Agent 设计问题进行讨论和裁决
- 负责 PR 合入审批
- 负责 Official plugin 准入评估
- 负责争议升级到 SIG 之前的一级裁决

#### 任命与退出

**指导思想(责任田导向)**:Committer 按**"贡献什么部分,管理什么部分"**的导向任命——依据申请人的贡献方向划定其管理范围(责任田),权责与贡献对齐。Committer 在自身责任田内承担主要的检视、看护与一级裁决职责;责任田外的常规裁决仍按 [§1.2 判例法流程](#12-判例法设计决策讨论裁决)执行,不因身份扩大裁量范围。

整体遵循 CANN 社区《[Committer/Maintainer 角色定义与晋升机制](https://gitcode.com/cann/community/blob/master/governance/role-definition-and-promotion-mechanism.md)》,CANNBot 变化点如下(依据 2026-04-08 第 1 次会议议题 3,经第 4、10 次会议细化):

**晋级条件(需同时满足)**

| 条件 | 要求 |
|------|------|
| 贡献时长 | 参与 CANN 项目贡献 ≥ 3 个月(与 CANN 社区基线一致,CANN 生态内其他仓库的贡献时长可计入) |
| 审核投入 | 累计 ≥ 30 条有效审核意见(CANN 社区基线为 10 条) |
| 实质贡献(满足其一) | ① ≥ 1 个原创、高质量、完整的 Skill/Plugin,在 CANN 社区中产生实际生产价值;② ≥ 10 个高质量、实质性的代码 PR |

**晋升通道**

| 通道 | 说明 |
|------|------|
| 常规通道 | 满足上述晋级条件后申请 |
| 快速通道 | 某领域 Skill 原创性大规模提交者,经 SIG 投票同意后可直接申请(第 4 次会议议题 4;原创性需申请人自证) |

**社区孵化场景(常规通道的子场景)**

`plugins-community` 是社区实验孵化区,其中的贡献同样是晋级条件"实质贡献"的有效认定来源,不构成独立晋升通道(第 10 次会议议题 3):

- 长期看护孵化插件、覆盖"生成、评测、优化、看护、安装"等完整链路的贡献,可认定为"原创、高质量、完整的 Skill/Plugin"性质的实质贡献
- 实验性质的方案即使尚未被社区正式采纳为 official 能力,其看护者仍可依此场景申请成为 Committer,管理对应模块的更新与持续孵化;任命时同样按责任田导向明确管理范围

**任命流程**

1. 申请人在仓库提 Issue 申请,注明**贡献方向(即责任田)**、累计 PR 数/有效审核意见数及代表性 PR 链接(模板见 [CONTRIBUTING.md](CONTRIBUTING.md#申请成为-committer))
2. 由现有 Committer 或 Maintainer 在 SIG 例会上发起提名
3. 申请人须出席 SIG 会议并做贡献陈述(申请人未出席则延期审议,第 9 次会议议题 1)
4. SIG 表决通过后列入 [Committer 清单](https://gitcode.com/cann/community/tree/master/CANN/sigs/cannbot),并同步登记其责任田

**退出机制**

- 非活跃退出:连续 3 个月以上未参与代码审核、PR 提交或设计评审等活动(CANN 社区基线为 6 个月)
- 会议参与度:Committer 应在 SIG 会议上积极发言,长期沉默者将被标注活跃度,作为责任田调整的依据(第 10 次会议议题 3)

### 3.2 Contributor

- 提交 Skill / Agent / Team / Plugin 的提案和实现
- 参与设计讨论，提供使用场景和需求的真实数据
- 对判例决策有异议时，可发起 SIG 重议请求

### 3.3 SIG(Special Interest Group)

> **SIG 信息**:[社区页面](https://gitcode.com/cann/community/tree/master/CANN/sigs/cannbot)(含 Committer 清单等正式信息) | [会议纪要 & 签到](https://etherpad-cann.meeting.osinfra.cn/p/sig-cannbot)

- 受理 Committer 层面无法达成共识的争议
- 讨论并修订治理规范本身
- 判例法规则升级为成文法的决策

---

## 四、判例记录

判例不单独上库，援引日期和来源即可。细节在来源中体现:

| 判例来源 | 记载位置 |
|---------|---------|
| SIG 会议决议 | [SIG 会议纪要](https://etherpad-cann.meeting.osinfra.cn/p/sig-cannbot) |
| PR 评审意见 | 对应 PR 中被采纳的评论记录 |

**引用格式**:在相关 Issue / PR / SKILL.md 中以流水线方式引用，例如:

> *此设计决策依据 2026-04-15 SIG CANNBot 会议纪要第 3 项决议。*
> *此设计决策依据 PR #123 中 Committer @xxx 的评审意见。*

引用时若发现不同来源的判例存在冲突，以 SIG 会议纪要为准。

---

## 五、规范修订

| 修订范围 | 流程 |
|---------|------|
| 成文法(测试规则) | PR → CI 通过 → Committer 审批 |
| 判例法变更(推翻已有判例) | 发起 SIG 讨论 → 达成共识 → 记录于会议纪要 |
| 本治理规范 | PR → 至少 2 位 Maintainer 审批 |
