# private_holdout 私有盲测集（防规则开发对测试集过拟合）

> 详细规程见 [../README.md](../README.md) "私有盲测"章节。本目录骨架就绪，样例与答案由维护者人工建设。

## 目录职责

| 目录 | 内容 | 入库 |
| --- | --- | --- |
| `dataset/` | 盲测样例（.md + 夹具）——**输入本身非答案**，盲测轮的检查对象 | 入库 |
| `expected/` | 预期检出答案（bench 同构 8 字段格式，过 `format-check --strict-ctx`） | **gitignore，仅维护者本地** |

## 建设要求（维护者）

1. **规模**：12~20 条埋缺，覆盖主要引擎（punctuation / compliance / aicheck / 脚本项）与规则族；
2. **埋缺方式**：与 `dataset/bench测试数据集.md` 同构（刻意埋设缺陷样例），但**不得复制公开集的既有样例**（避免答案可从主基线推导）；
3. **答案格式**：`expected/` 内文件为 bench 同构问题集（`## 问题N` + 8 字段），字段逐字取自引擎真实输出（跑一轮后按 protect 精神采纳），建好后执行 `node ../scripts/bench.js format-check --input=<答案文件> --strict-ctx` 校验；
4. **保密纪律**：**任何会话在盲测执行前不得读取 `expected/` 内容**——包括基线更新、规则开发、日常重跑的会话；`expected/` 已 gitignore，不随仓库分发，维护者自行备份（换机器需重建，12~20 条成本可控）；
5. **轮换**：静态集为首个版本；发现内容已泄漏进开发会话时该轮盲测作废并重建；不定期轮换为长期项。

## 盲测执行（与主流程同构）

```bash
# 1. 新会话（未读过 expected/ 与主基线）
node ../scripts/bench.js isolate            # 隔离清单自动覆盖 private_holdout/expected/
# 2. 对 private_holdout/dataset/ 执行 hub 全量模式（subagent 禁读条款同主流程）
# 3. 检查产物落盘后恢复并评分
node ../scripts/bench.js restore
node ../scripts/bench.js compare --golden=private_holdout/expected/<答案文件>.md \
  --new=<聚合JSON绝对路径> --report=../runs/private_align_report.md
```

结论独立于主基线对齐：主基线对齐但盲测不对齐 → 过拟合信号（规则修改对齐了已知测试集但未泛化）。
