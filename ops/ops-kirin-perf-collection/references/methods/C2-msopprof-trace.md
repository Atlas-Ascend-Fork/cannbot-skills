# C2: msopprof-trace

## 元数据

- id: C2
- tool: msopprof
- source: simulator export
- applies_when: 需要从 camodel sim_log 导出 trace.json
- requires:
  - C1 产出的 `camodel_log/<case>/sim_log/`
  - `msopprof`
- produces:
  - `trace/<case>/trace.json`
  - `trace/<case>/trace_result.json`
  - `trace/<case>/msopprof.log`
  - `trace/trace-summary.json`
- depends_on: [C1]
- shared_refs:
  - ../../SKILL.md

## 适用

需要看流水、gap、stall、top opcode/PC，或需要 Chrome trace 时使用。

## 前置条件

- C1 的 `sim_log` 非空；
- `msopprof` 可用：通常是 `$CANN/tools/msopt/bin/msopprof`；
- 先 `source "$CANN/set_env.sh"`，把 `$CANN/tools/msopt/bin` 加入 PATH。

## 单 case vs 批量

- **单 case**：用 `export_trace.py`，直接指定 `--sim-log` 和 `--out-dir`，适合调试或只重跑一个 case；
- **批量**：用 `export_traces.py`，遍历 `camodel-root`，每个 case 调用一次 `export_trace.py`，并写 `trace-summary.json`；
- `export_traces.py` 也能用 `--case-ids` 只跑一个 case，但它仍要求 `<camodel-root>/<case>/sim_log` 目录结构。

## 步骤 / 命令

单 case：

```bash
python3 "$STAGE_SCRIPTS/export_trace.py" \
  --sim-log "$OUTPUT_DIR/camodel_log/<case>/sim_log" \
  --out-dir "$OUTPUT_DIR/trace/<case>" \
  --soc "$SOC" \
  --cann-root "$CANN_ROOT" \
  --msopprof "$CANN/tools/msopt/bin/msopprof" \
  --clean
```

批量：

```bash
source "$CANN/set_env.sh"
export PATH="$CANN/tools/msopt/bin:$PATH"

python3 "$STAGE_SCRIPTS/export_traces.py" \
  --camodel-root "$OUTPUT_DIR/camodel_log" \
  --trace-root "$OUTPUT_DIR/trace" \
  --soc "$SOC" \
  --cann-root "$CANN_ROOT" \
  --msopprof "$CANN/tools/msopt/bin/msopprof" \
  --clean
```

底层 msopprof 命令（`export_trace.py` 内部执行的就是这条；建议直接用脚本，不手调）：

```bash
msopprof simulator \
  --export="$OUTPUT_DIR/camodel_log/<case>/sim_log" \
  --output="$OUTPUT_DIR/trace/<case>" \
  --soc-version="$SOC"
```

`--clean` 会删除 msopprof 原生的 `OPPROF_*`，只保留 `trace.json`、`trace_result.json`、`msopprof.log`。

## 输出

- `trace/<case>/trace.json`：扁平化后的 Chrome trace；
- `trace/<case>/trace_result.json`：`trace_status` / `trace_scope` / `trace_reason`；
- `trace/<case>/msopprof.log`：msopprof 日志；
- `trace/trace-summary.json`：批量汇总。

## 验证

- `trace_result.json` 存在；
- `trace_status` ∈ {complete, partial, unavailable}；
- `complete` 必须有 `trace.json`；
- `partial`/`unavailable` 必须有 reason；
- trace case 集合与 C1 的性能 case 集合一致。

## 失败模式

- `msopprof` 找不到 → 用 `$CANN/tools/msopt/bin/msopprof` 或加入 PATH；
- `libc_secshared.so` 找不到 → 先 `source set_env.sh`；
- trace 超时/OOM → 先 `--core-id`/per-core 或裁剪；仍失败记 `unavailable` + reason。

## 参考与版本

本方法的依据：

- 本机 `msopprof simulator --help`；
- 官方文档：
  - `docs/zh/user_guide/msopprof_simulator_user_guide.md`
  - `docs/zh/user_guide/msopprof_simulator_performance_data.md`
  - `https://gitcode.com/Ascend/msopprof/tree/master/docs/zh`
- 本 skill 的 `export_trace.py` / `export_traces.py` 封装；
- case_10 的实际导出记录。

注意：

- 官方文档的 `OPPROF_*` 布局包含 root `trace.json`、`visualize_data.bin` 和 per-core `trace.json`；本机 build 的实际布局是 `OPPROF_*/simulator/trace.json`，本方法以实际 build + `export_trace.py` 的 glob 为准；
- `--clean`、扁平化 `trace/<case>/trace.json`、`trace_result.json`、`msopprof.log` 是本 skill 的封装行为，不是 msopprof 原生输出；
- `msopprof --timeout` 单位是分钟；`export_trace.py --timeout` 是外层 subprocess 超时，单位是秒。

## 限制

- msopprof 只消费 `sim_log`，不产生 camodel log；
- trace 只用于后续分析，不替代 `total_cycles`；
- 不修改源码/cases/golden；不重新采集已有同 identity 的日志。
