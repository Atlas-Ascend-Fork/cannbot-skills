---
name: ops-kirin-perf-collection
description: 为 Kirin 直调算子采集可复用的性能数据：按方法目录选择采集方法，运行 _sim 并保留 camodel log（CAMODEL_LOG_PATH），用 msopprof simulator 从 sim_log 导出 trace.json，并记录 collect-manifest。只负责采集与产物验证，产物供后续性能分析使用。触发：Kirin 端侧算子需要采集性能数据、保留 camodel log 或导出 trace 时使用。仅适用于 Kirin 端侧 SoC，不适用于 Atlas 数据中心芯片。
---

# 性能采集（Kirin）

## 0. 用途

按 `references/methods/INDEX.md` 选择采集方法，产出 camodel 原始日志和 trace。

- 输入：算子工程、性能 cases、`_sim`、工具链；
- 过程：选方法 → 执行 → 验证 → 写 `collect-manifest.json`；
- 输出：采集产物和 manifest，不负责阶段顺序、优化分析或门禁。

## 1. 输入

- 完整 Kirin 直调算子工程（只读）：kernel、host/main、tiling、构建入口；
- 冻结的 perf-cases（由外部 workflow 提供）；
- 已构建的 `_sim`（复用上游构建/功能验证阶段或外部构建）；
- Kirin Simulator、CANN、`msopprof`、Python；
- 输出目录。

## 2. 采集流程

1. **选择方法**：读取 `references/methods/INDEX.md`，按需要产出的数据选择 C1/C2。不要默认全部跑。
2. **执行方法**：读取对应 `references/methods/Cx-*.md`，按步骤执行；共享规则见 §3。
3. **验证产物**：按 §3.5 检查输出；失败/缺失写成缺口。
4. **写 manifest**：把本次执行的方法、状态、产物写入 `collect-manifest.json`（格式见 §3.6）。
5. **交接**：把产物和 manifest 交给外部 workflow/analysis。

## 3. 共享规则

§3 是本 skill 的共享定义源，方法文件引用它，不复制。

### 3.1 产物布局

```text
<output>/
├── camodel_log/<case>/sim_log/          # C1: Simulator <op>_sim + CAMODEL_LOG_PATH
├── camodel_log/<case>/result.json       # C1: run 状态、verify、chosen_run
├── trace/<case>/trace.json          # C2: msopprof 扁平化 trace
├── trace/<case>/trace_result.json   # C2: status/path
├── trace/<case>/msopprof.log        # C2: msopprof 日志
├── trace/trace-summary.json         # C2: 批量汇总
└── collect-manifest.json            # 本次运行用了哪些方法
```

### 3.2 按 case 隔离

- 每个 case 使用独立的 `CAMODEL_LOG_PATH`；
- 不要多个 case 共用一个日志目录；
- 不要逐 case 调用 `run.sh`（会重建，并可能清空 `sim_log`）；
- 每个 case 跑完后检查 `sim_log` 非空。

### 3.3 trace 状态

每个 case 记录：

- `trace_status`: `complete` / `partial` / `unavailable`
- `trace_scope`: `full` / `per_core` / `cropped`
- `trace_reason`：仅 partial/unavailable

`complete` 必须有 `trace.json`；`partial`/`unavailable` 必须有 reason。

### 3.4 工具路径与环境

- `msopprof` 的 mobile-station 路径通常是 `$CANN/tools/msopt/bin/msopprof`；
- 使用前先 `source "$CANN/set_env.sh"`，并把 `$CANN/tools/msopt/bin` 加入 PATH；
- 如果 `libascendcl.so` / `libc_secshared.so` 找不到，补 `$CANN/x86_64-linux/lib64`、`devlib`；
- 构建、运行、校验入口优先复用上游构建/功能验证阶段已建立的 `run.sh`、runner、`verify_result.py`。

### 3.5 验证

每个方法执行后检查自己的产物：

- C1：`sim_log` 非空；`result.json` 的 `chosen_run` 非空、`ok=true`；精度校验通过；
- C2：`trace_result.json` 状态合法，complete 有 `trace.json`。

验证失败时在报告中记录缺口，不用其他 case 顶替。

### 3.6 `collect-manifest.json`

```json
{
  "methods": [
    {"id": "C1", "tool": "simulator", "status": "complete", "artifacts": ["camodel_log/case_10/sim_log", "camodel_log/case_10/result.json"]},
    {"id": "C2", "tool": "msopprof", "status": "complete", "artifacts": ["trace/case_10/trace.json"]}
  ]
}
```

模板：`templates/collect-manifest.json`。
只记录实际执行的方法和产物；未执行/失败的方法也记录状态和原因。

如果外部 workflow 不生成 `collect-manifest.json`，它是可选产物；analysis 不应仅凭目录存在推断方法成功。

## 4. 文件结构

```text
references/
└── methods/
    ├── INDEX.md                  # 方法目录/注册表
    ├── _TEMPLATE.md              # 新方法模板
    ├── C1-simulator-camodel-log.md  # Simulator 跑 _sim，保留 sim_log/result
    └── C2-msopprof-trace.md         # 导出 trace.json

templates/
└── collect-manifest.json            # 采集方法的运行清单模板

scripts/
├── run_camodel_cases.py             # 批量单 case 跑 camodel
├── export_trace.py                  # 单 case 导出 trace
└── export_traces.py                 # 批量导出 trace
```

- §3 是共享定义源，方法文件引用它，不复制；
- `references/methods/INDEX.md` 是方法选择入口；
- `_TEMPLATE.md` 只给方法作者用，日常采集不读；
- `scripts/` 只做执行/封装，具体判断仍在方法文件里。

## 5. 新增采集方法

1. 复制 `references/methods/_TEMPLATE.md` → `references/methods/Cx-<slug>.md`；
2. 填元数据、前置、步骤/命令、输出、验证、失败模式；
3. 在 `references/methods/INDEX.md` 的“已启用”表加一行；
4. 如需要，脚本放 `scripts/`，方法文件只引用；
5. 不需要修改本 `SKILL.md`。

## 6. 边界

- 不定义阶段顺序、用例冻结、构建、功能基线、identity、门禁和报告；
- 不做瓶颈分析、优化方案、性能门禁；
- 不采集真实 NPU；
- 不修改源码、cases、golden、阈值。
