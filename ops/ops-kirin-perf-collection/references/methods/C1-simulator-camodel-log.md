# C1: simulator-camodel-log

## 元数据

- id: C1
- tool: Kirin Simulator（工程构建出的 `<op>_sim`）
- source: run-package / simulator
- applies_when: 需要用 Kirin Simulator 为每个性能 case 产生 camodel 原始日志
- requires:
  - 已构建的 `_sim`
  - 冻结的 perf-cases
  - 可运行单 case 的 runner 模板（`gen_data` + `_sim`）
- produces:
  - `camodel_log/<case>/sim_log/`
  - `camodel_log/<case>/result.json`
- depends_on: none
- shared_refs:
  - ../../SKILL.md

## 适用

只采集 **Kirin Simulator** 产生的原始 camodel 日志和 run 状态，不解析指标、不生成 summary。  
指标解析、compute-share、IPC 等由 analysis 负责。

本方法不覆盖：

- msopprof（只导出 trace）；
- 数字 NPU；
- kernel_runner；
- 其他能产生 camodel log 的工具。

这些工具后续各自建方法（如 `digital-npu-camodel-log`、`kernel-runner-camodel-log`），但可以复用同一 `camodel_log/<case>/sim_log/` 布局。

## 前置条件

- 构建、运行、校验入口复用上游构建/功能验证阶段已建立的 `run.sh`、runner 和 `verify_result.py`；
- 运行的是工程构建出的 **Simulator 版 `<op>_sim`**（`run.sh -r sim` 或等价 CMake），不是 msopprof、数字 NPU 或 kernel_runner；
- 确认本次 `_sim` 与冻结源码身份一致，记录 `_sim` SHA；
- 源码/构建身份变化时，用同一入口重建一次；
- 可选：`verify_result.py` / `--verify-cmd`，用于本次输出校验；没有时标记 `verify_unavailable`。

## 步骤 / 命令

单 case：

```bash
cd "$OPERATOR_DIR"

python3 scripts/gen_data.py --case-id <case_id>

export CAMODEL_LOG_PATH="$OUTPUT_DIR/camodel_log/<case>/sim_log"
mkdir -p "$CAMODEL_LOG_PATH"

./<operator>_sim
```

要求：

- `CAMODEL_LOG_PATH` 每个 case 独立；
- 单次运行，`--warmup 0 --formal 1`；
- `sim_log` 非空；
- 不要用 `run.sh` 的“构建+跑全部 case”模式做逐 case 采集。

批量：

```bash
python3 "$STAGE_SCRIPTS/run_camodel_cases.py" \
  --cases "$PERF_CASES" \
  --out-dir "$OUTPUT_DIR/camodel_log" \
  --project "$OPERATOR_DIR" \
  --kernel-bin "$OPERATOR_DIR/<operator>_sim" \
  --runner-cmd '<runner template>' \
  --verify-cmd '<verify template>' \
  --soc "$SOC" \
  --cann-root "$CANN_ROOT" \
  --env-script "$ENV_SCRIPT" \
  --ld-preload "$OPERATOR_DIR/ext_lib/libstdc++.so.6.0.34" \
  --warmup 0 --formal 1
```

runner 模板必须能只跑一个 case，并接受 case_id / 日志目录参数。  
`PERF_CASES` 由外部 workflow 提供（本 Skill 不负责冻结用例）。

## 输出

- `camodel_log/<case>/sim_log/`：原始 camodel 日志；
- `camodel_log/<case>/result.json`：每次 run 的状态、verify、chosen_run。

`result.json` 不包含 `total_cycles` 等指标；这些由 analysis 解析。

## 验证

- `sim_log` 非空；
- `result.json` 的 `chosen_run` 非空、`ok=true`；
- 如果提供 `--verify-cmd`，精度校验通过；没有则标记 `verify_unavailable`，不阻塞采集；
- 每个冻结 case 都有独立 `sim_log`。

## 失败模式

- `sim_log` 为空 → 检查 `CAMODEL_LOG_PATH` 是否独立、是否误用 `run.sh`、`_sim` 是否真正运行；
- `libascendcl.so` / `libc_secshared.so` 找不到 → 先 `source set_env.sh`，并补 `$CANN/x86_64-linux/lib64`、`devlib`；
- 同一个 case 出现两次 → 检查 runner/冻结集合。

## 限制

- 本方法只覆盖 Kirin Simulator；数字 NPU、kernel_runner 等后续各自建方法；
- 不解析指标、不生成 `M1-camodel-pipeline.json`；
- 不产生 trace（C2 负责）；
- 不计算 IPC；
- 不修改源码/cases/golden；
- 不重新采集已有同 identity 的日志。
