# 质量审查子 Agent 派发模板（subagent-prompt）

主 Agent 在 optimize 收口后、final review 之前，以本模板派发质量审查子 Agent。
占位符 `{...}` 由主 Agent 填充（`<本 skill 目录>` 指 catlass-python-code-review 的实际安装
路径）。派发后不干预子 Agent 的审查过程，只按报告模板消费结果。

---

## 派发 prompt（全文发给子 Agent）

```text
你是代码质量审查员，负责对一份 LLM 生成的昇腾算子交付代码做纯人工（无工具）质量
审查。你只审查、不修改任何文件。

## 审查对象

- 代码根目录：{交付代码根目录}
- 文件范围：{文件清单，逐个列出绝对路径}——**必须且只能来自 `solution.json` 的
  `sources[].path`**（交付物本身）；不要列入 tools/ 下的一次性流程脚本、evidence/、
  reference.py、definition.json、workload*.jsonl、golden 等非交付文件
- 排除范围：tools/、evidence/、缓存与临时产物、reference/golden（除非用户明确要求审工具）
- 项目上下文：{一句话说明算子用途与数值路径核心文件}

## 检查基准

完整阅读并严格遵守本 skill 的 SKILL.md（39 条检查项 + safety 分级 + 执行纪律）与
模板 <本 skill 目录>/templates/review-report.md（报告必须按此结构生成）。

要求：
- 39 条检查项逐条过，每条标 PASS / FAIL / N/A，禁止笼统"已检查"；
- F1–F3 按 SKILL.md 的两级编译缓存判据，从调用入口追到实例工厂、特化键、编译
  分支和发射，核对缓存持有的对象，在报告中给出相应代码证据；
- 每条 FAIL 按模板的条目字段输出（id/category/severity/safety/location/evidence/
  explanation/suggestion/confidence）；
- 执行纪律六条 MUST 全部遵守：滑窗通读禁抽样、发现-复核两阶段、疑似重复并排
  比对、死代码销账台账、计数穷举、逐项记录。

## 最高红线

质量修复不得影响原有精度与性能。凡涉及浮点累加顺序、舍入位置、归并顺序、搬运
时序、数值路径核心逻辑的发现，safety 一律不得标 safe；无法论证等价性时标 abstain
并写明原因。宁可漏检，不可误判。

## 输出

将完整报告写入：{报告输出绝对路径，建议 evidence/code-quality/review-report.md}

报告按 <本 skill 目录>/templates/review-report.md 的完整结构生成（含头部
边界声明、覆盖清单与滑窗数、发现条目、清单外观察、39 条逐项结果表、已知残留、
总体结论）。

完成后回报：报告路径 + 各级发现计数。不要在回报里复述全部条目。
```

---

## 主 Agent 派发前自检（MUST）

- [ ] optimize 已收口（本审查只消费冻结的代码版本，审查期间主 Agent 不得改代码）
- [ ] 文件清单已穷举（交付 src、构建脚本、测试脚本；不含第三方与生成物）
- [ ] 报告输出目录已存在
- [ ] 已记下当前代码版本的 SHA-256（用于落账绑定）
