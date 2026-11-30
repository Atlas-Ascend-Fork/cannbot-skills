# 基线对齐指标 v1_2026-11-17

## 命中率

v1 建档时未执行 compare 比对，命中率未记录（历史遗留缺口）。基线来源于当轮全量运行产物的人工筛选，预期命中率接近 100%（基线即预期输出），但因 LLM 表述波动与人工修正，实际值需重跑验证。

**建档构成**（63 → 79 条）：

| 检查引擎 | 建档前 | 建档采纳 | 定版条数 |
| --- | --- | --- | --- |
| punctuation-check | 29 | +8 | 37 |
| AICheck | 22 | +0 | 22 |
| compliance-check | 16 | +4 | 20 |
| tag-closed-check | 2 | +0 | 2 |
| codespell-check | 1 | +0 | 1 |
| filename-check | 1 | +0 | 1 |
| link-validity-check | 1 | +0 | 1 |
| resource-existence-check | 1 | +0 | 1 |
| **合计** | **63** | **+16** | **79** |

## 耗时

首版耗时基线（2026-11-17 基准刷新轮实测）。

| 检查项 | 类别 | 耗时(ms) |
| --- | --- | --- |
| AICheck | 模型 | 48,269 |
| codespell-check | 脚本 | 1,009 |
| compliance-check | 模型 | 381,000 |
| filename-check | 脚本 | 75 |
| link-validity-check | 脚本 | 891 |
| markdownlint | 脚本 | 461 |
| punctuation-check | 模型 | 381,000 |
| resource-existence-check | 脚本 | 464 |
| tag-closed-check | 脚本 | 456 |

## 主要差异

v1 建档时未执行 compare 比对，差异未记录。建档轮全量重跑产物中未被采纳的检出（如代码块符号配对 18 条）作为已知噪音记录在 README 沿革中，不纳入基线。

## common_bench 基线变更

初始 63 条 → 79 条（+16 采纳）。

## perf_bench 基线变更

首次建档（2026-11-17 基准刷新轮实测，9 项计时、无失败检查项）。
