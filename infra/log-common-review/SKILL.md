---
name: log-common-review
description: 审查 CANN 代码提交的 unified diff 或 patch，识别新增或修改的运行时日志，按 CANN 日志规范输出可定位到变更行的评审意见。适用于 CANN 提交前日志检查、提交 diff 日志评审和 PR 日志规范审查。
---

# CANN 代码提交日志评审

使用 [CANN 日志规范](references/log-rules.md) 中的扫描范围、规则、严重级和判定尺度。

## 执行评审

使用用户提供的 unified diff 文件，或将指定提交范围的 Git diff 传入标准输入。配置 `LLM_API_BASE` 和 `LLM_API_KEY` 后运行。日志提取和规则评审的模型均固定为 `glm-5.3-flash`。

维护规则时，可按源仓指南准备正反例，并使用本 skill 的固定补丁复验。[贡献者指南](https://gitcode.com/cann-tools/openskills/blob/d9ff6887beecd74edb8e37e93c2d535e0c8fe816/log-common-review/README.md) · [本仓验证样本](evals/validation/cases.json)

在本 skill 目录中评审已有的补丁文件：

```bash
python3 scripts/review_diff.py --diff /path/to/change.patch --out output --name commit-review
```

检查暂存区时，在目标 CANN 仓库中执行，并将 `review_script` 指向本 skill 的脚本：

```bash
review_script=/path/to/log-common-review/scripts/review_diff.py
set -o pipefail
git diff --cached --no-color | python3 "$review_script" --diff - --repo-root "$PWD" --name staged-review
```

评审只需 diff。传入 `--repo-root <仓库根目录>` 会在兼容 JSON 的 `location` 中生成 `vscode://` 行链接，省略时使用仓库相对路径和行号。

## 判定与定位

- 先识别新增或修改的运行时日志及其完整可见语句，再应用规范。hunk 中的未变更代码可用于核对调用、文案和流程。
- 每条意见以 diff 新侧路径和真实新增行定位。跨行语句可从上下文行开始，以与问题相关的新增行作为评论位置。
- 确认规则的适用条件和代码证据之后再报告。宏展开、文案含义或业务影响无法从现有证据确认时，跳过依赖该证据的规则。
- 使用规范中的固定严重级。确认规则、位置、证据、问题说明与建议相互对应。
- 命中规则 5 时，直接答复、行评论和报告都使用脱敏后的证据。用文件行号、日志接口和参数用途说明数据流，例如“该调用将口令实参 `[REDACTED]` 写入日志”。若需引用源码，先将其中的敏感值替换为 `[REDACTED]`，再引用。测试样例中的虚构凭据同样处理。
- 发布前对照 diff 检查整条意见，确认证据、代码块、解释和修复建议均未复述敏感原值。

## 评审产物

- `<name>.md` 供人工阅读和引用。
- `<name>_findings.jsonl` 记录各条评审意见，包括规则、严重级、路径和行号、证据、原因及修复建议。
- `<name>-check-result.json` 提供与 `docs-api-review` 同字段的评审意见数组，可用于下游汇总。
- `<name>_logs.jsonl` 记录识别到的变更日志，`<name>_meta.json` 记录评审状态和覆盖范围。`complete: false` 表示本次输出仅覆盖已完成部分。

退出码 `0` 表示评审完成，包含有意见的情况；`1` 表示评审部分完成，`2` 表示输入、配置或读写错误。自动化可在退出码为 `0` 时读取 `<name>-check-result.json`，无意见时数组为空。
