# 采集方法目录

Agent 先读本表，按需要产出的数据选择方法，再读取对应方法文件。  
未命中或前置不满足时不要强行调用；在报告中记录缺口。

## 已启用

| id | 方法 | 工具 | 何时用 | 前置 | 输出 | 依赖 | 文件 |
|---|---|---|---|---|---|---|---|
| C1 | simulator-camodel-log | Kirin Simulator（`<op>_sim`） | 每个性能 case | `_sim`、cases、runner | `camodel_log/<case>/sim_log/`、`result.json` | — | [C1-simulator-camodel-log.md](C1-simulator-camodel-log.md) |
| C2 | msopprof-trace | msopprof | 需要 trace.json | C1 的 sim_log、msopprof | `trace/<case>/trace.json`、`trace_result.json` | C1 | [C2-msopprof-trace.md](C2-msopprof-trace.md) |

## 计划中（未实现，不要调用）

| id | 方法 | 工具 | 触发条件 |
|---|---|---|---|
| C3 | instruction-timeline | `ascendc-sim-trace` | 需要指令级时间线 |
| C4 | msprof-onboard | `msprof` / `msopprof` | 需要上板采集（当前 Kirin Simulator 场景不适用） |
| C5 | digital-npu-camodel-log | 数字 NPU | 需要用数字 NPU 产生 camodel log |
| C6 | kernel-runner-camodel-log | kernel_runner | 需要用 kernel_runner 产生 camodel log |

新增方法时：

1. 复制 `_TEMPLATE.md` → `Cx-<slug>.md`；
2. 填元数据、前置、步骤、输出、验证、失败模式；
3. 在本表“已启用”加一行；
4. 不需要改 `SKILL.md`。
