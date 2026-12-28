# docs-common-review 家族开发指引（agent 层）

本目录为文档质检家族：hub（SKILL.md / workflows/）+ 原子 skill（docs-*-check/）+ 检查脚本 + 基准框架（docs-skills-benchmark/）。

## 能力变更验证（可选资源）

家族自带 docs-skills-benchmark 基准回归框架（固定 dataset + 版本基线比对 + 防答案泄漏隔离机制），skill 检出能力变更后可用其自助验证是否回归：

- 流程与判定口径见 `docs-skills-benchmark/README.md`（含"基线的作用与数值适用边界"——基线为**错题集口径**：只增不减、一类一个代表、禁止删题降标准）；
- 当前能力画像（**逐引擎能力表** / 三维度概览）见 `baseline/vN/align_metrics.md`；
- 是否执行、何时执行由开发者自行判断，非贡献门槛。

**更新权限（治理规则）**：`baseline/` 与 `align_metrics.md` 的更新权在 skill 维护者。外部贡献者**不直接在 PR 中修改**这些文件——如认为应更新，在 PR 中提供几轮 report 数据证据（逐引擎命中数字、轮次、环境说明），由维护者本地隔离复验属实后统一更新。

## 修改基准框架自身（bench.js / 基线文件）

`node docs-skills-benchmark/scripts/bench.js selftest` 必跑（工具自检）；基线更新走 `docs-skills-benchmark/MAINTAINERS.md` 的 protect 流程，禁止静默覆盖。
