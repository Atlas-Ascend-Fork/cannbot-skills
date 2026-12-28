# 分析方法目录

Agent 先读本表，按 `applies_when` 选择适用方法，再读取对应方法文件。  
未命中或证据不足时不要强行调用；在报告中记录缺口。

## 已启用

| id | 方法 | 触发条件 | 输入 | 输出 | 依赖 | 模板 | 文件 |
|---|---|---|---|---|---|---|---|
| M1 | pipeline | 所有 case 必跑 | camodel_log / 算子源码（含 cases.yaml） | `M1-pipeline.md`（逐 case 逐核 dominant_pipe 与汇总瓶颈结论） | — | [M1-pipeline-report.md](../../templates/M1-pipeline-report.md) | [M1-pipeline.md](M1-pipeline.md) |
| M2 | IPC_vf | M1 的 `vector_busy` 非空（多核为任一核）时启用；为空跳过 | camodel_log / 算子源码 | `M2-IPC_vf.md`、`M2-IPC_vf.json`（IPC_vf 口径、低 IPC_vf VF、执行效率结论） | M1 | [M2-IPC_vf-report.md](../../templates/M2-IPC_vf-report.md) | [M2-IPC_vf.md](M2-IPC_vf.md) |

新增方法时：

1. 复制 `_TEMPLATE.md` → `Mx-<slug>.md`；
2. 在 `templates/` 下新增独立报告模板 `Mx-<slug>-report.md`（对应输出 `Mx-<slug>.md`）；
3. 填元数据、判据、步骤、输出；
4. 在本表“已启用”加一行；
5. 在 `SKILL.md` §3（输出）与 §4（文件树）登记新方法的报告与模板。
