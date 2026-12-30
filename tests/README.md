# CANN Skills 测试框架

| 要验证的内容 | 入口 |
| --- | --- |
| Skill、Agent、Team 的结构、依赖与题库格式 | 本地运行 `./tests/run-tests.sh --fast`，GitCode PR 查看 `UT_cannbot-skills`。 |
| GitCode PR 的实际选题、执行与回传 | 查看 PR 的 `ST_test`。该任务由 RDV 执行，题库仍维护在对应 Skill 或 Team 的 `evals/evals.json`。 |
| 本地复现或批量评测 | 使用下文的 pytest、`main.py` 或 `gate_check.sh`。动态评测需要 Linux、OpenCode 和可用的模型配置。 |

---

## Part 1：静态 UT 测试（run-tests.sh）

### 1.1 概述

由 `tests/run-tests.sh` 驱动，**无需 AI CLI**，秒级完成，是 CI 的硬性门禁。验证 SKILL.md / AGENT.md / AGENTS.md / plugin.json / init.sh 等文件的结构、内容与跨组件依赖一致性。

### 1.2 覆盖范围

| 类别       | 测试文件                                      | 校验内容                                                                                       |
| ---------- | --------------------------------------------- | ---------------------------------------------------------------------------------------------- |
| Skill 结构 | `unit/skills/test-structure.sh`             | S-STR-01~21：frontmatter、name/description 格式、references/、内链、evals 基础校验、脚本可执行 |
| Skill 内容 | `unit/skills/test-content.sh`               | S-CON-01~09 + S-STR-13：触发关键词、触发条件、渐进式披露、三段式、反模式                       |
| 评测门禁   | `unit/skills/test-evals-required.sh`        | **S-EVAL-01**：检查受管 Skill 的题库，对 PR 涉及的 Skill 及直接变更的 Team 题库检查整库格式                              |
| Agent      | `unit/agents/`                              | A-STR-01~09 / A-CON-01~09：结构、内容、skills 依赖                                            |
| Team       | `unit/teams/`                               | T-STR-01~08 / T-CON-01~03 / 版本看护（marketplace 依赖链）                                    |
| 依赖图     | `unit/test-dependency-graph.sh`             | DG-01~11：marketplace.json / plugin.json / AGENTS.md / init.sh 交叉引用                        |
| 换行符     | `unit/test-line-endings.sh`                 | 全局 CRLF 检测                                                                                 |
| 安装       | `unit/install/test-init-install.sh`         | init.sh 安装产物静态验证                                                                       |
| 基础设施   | `unit/infra/test-gitcode-issue-workflow.sh` | GitCode 工作流 pytest 单元测试                                                                 |
| 融合设计 | `unit/test-ops-design-fusion-paradigms.sh` | 公共闸门、各阶段 IR 校验器和跨阶段回归；Python 3.10+、NumPy，未安装 Fusion 插件时仅跳过插件集成用例 |
| 进化诊断   | `unit/test-evolution-diagnosis-contract.sh` | Cube/FIXP/MTE1 事实、校验、检索与收益契约；Python 3.10+，可用 `EVOLUTION_TEST_PYTHON` 指定解释器，无 NPU/第三方依赖 |
| 进化评测 | `unit/test-evolution-evaluation-contract.sh` | 多格式评测、质量阈值、产物检查与 ledger 一轮回放；Python 3.10+，无需 NPU |

### 1.3 运行方式

```bash
# 运行全部 L1（CI 默认入口）
./tests/run-tests.sh --fast

# 运行单个测试
./tests/run-tests.sh --test unit/skills/test-structure.sh

# 增量模式（仅测试变更的 skill/agent/team）
./tests/run-tests.sh --incremental --base-branch master

# 自动修复可修复问题（CRLF、版本号未 bump）
./tests/run-tests.sh --fast --auto-fix
```

> 完整参数请运行 `./tests/run-tests.sh --help`。

### 1.4 目录结构

```
tests/unit/
├── test-line-endings.sh            # CRLF 检查
├── test-dependency-graph.sh        # 依赖图 DG-01~11
├── infra/test-gitcode-issue-workflow.sh
├── skills/
│   ├── test-structure.sh           # S-STR-01~21
│   ├── test-content.sh             # S-CON-01~09 + S-STR-13
│   └── test-evals-required.sh      # S-EVAL-01
├── agents/                         # A-STR / A-CON
├── teams/                          # T-STR / T-CON / 版本看护
└── install/test-init-install.sh
```

---

## Part 2：本地 ST 和 GitCode PR ST

### GitCode PR ST

[GitCode 工作流](../.gitcode/workflows/cannbot-skills_actions.yml) 的 `ST_test` 调用 RDV，运行所选题库中启用的文本题和文件题，并将结果回传至 PR。题目、附件、断言和超时配置见 [ST 用例设计与开发规范](system/docs/ST_DESIGN_AND_DEVELOPMENT_GUIDE.md#224-pr-校验与执行入口)。

### 本地检查单个 Skill 或 Team

在仓库根目录安装依赖。基础检查无需 OpenCode，可在原生 Windows 上运行。

```bash
python -m pip install -r tests/system/scripts/requirements.txt
python -m pytest tests/system/scripts/test_skill_basic.py -v -k cann-env-setup
python -m pytest tests/system/scripts/test_team_basic.py -v -k ops-registry-invoke
```

如需在 Linux 上复现单题，先配置 OpenCode 和模型，再运行以下命令。`main.py` 先做基础检查，通过后才启动动态评测。

```bash
python tests/system/scripts/main.py --repo-root . \
    --changed-files ops/cann-env-setup/evals/evals.json \
    --eval-id 1 --ascend-platform A2
```

### 本地按变更或白名单批量评测

`gate_check.sh` 负责依赖和运行环境准备，再调用 `main.py`。它优先使用仓库根目录的 `pr_filelist.txt`，其次用 `CHANGED_FILES`，最后用 `git diff`。未指定平台且没有 `ASCEND_PLATFORM` 时默认 A2。`--all` 按 [本地 ST 配置](system/config/st-test.config) 扫描，`--repeat` 重复运行。

```bash
CHANGED_FILES="ops/cann-env-setup/evals/evals.json" ./tests/gate_check.sh
./tests/gate_check.sh --ascend-platform A2 --ascend-platform A3
./tests/gate_check.sh --repeat 3
./tests/gate_check.sh --all
```

本地编排器在 `tests/system/results/` 写 HTML 报告，在 `tests/system/logs/` 写日志和会话。没有匹配对象时生成跳过报告。本地题库发现、沙箱、评分和常见问题见 [ST 用例设计与开发规范](system/docs/ST_DESIGN_AND_DEVELOPMENT_GUIDE.md)。

### 旧入口迁移

早期的 Skill 基础检查包装脚本 `tests/system/scripts/run_eval.py` 已移除。请使用上文的 Skill pytest 命令。需要原先可选的 HTML 或 JSON 报告时，安装对应 pytest 插件后传入 `--html=<文件> --self-contained-html` 或 `--json-report --json-report-file=<文件>`。

需要查看 OpenCode 启动和会话选项时，运行 `python tests/system/scripts/opencode_runner.py --help`。
