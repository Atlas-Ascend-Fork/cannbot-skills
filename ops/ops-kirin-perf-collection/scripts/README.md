# scripts

## 方法映射

| 方法 | 脚本 | 作用 |
|---|---|---|
| C1 simulator-camodel-log | `run_camodel_cases.py` | 逐 case 跑 Simulator `<op>_sim`，保留 `sim_log` 和 `result.json`（不解析指标） |
| C2 msopprof-trace | `export_trace.py` / `export_traces.py` | 调用 msopprof 从 `sim_log` 导出 trace |

## C2：`export_trace.py` vs `export_traces.py`

两个脚本不是重复实现：

- `export_trace.py`：**单 case 执行器**，真正调用 msopprof；
- `export_traces.py`：**批量编排器**，遍历 camodel root，每个 case 调用一次 `export_trace.py`。

| 脚本 | 用途 | 什么时候用 | 输入 | 输出 |
|---|---|---|---|---|
| `export_trace.py` | 单 case 导出 | 只跑一个 case、调试、直接指定 `sim_log` 和输出目录 | `--sim-log`、`--out-dir` | `trace.json`、`trace_result.json`、`msopprof.log` |
| `export_traces.py` | 批量导出 | 跑整个 camodel root、按 case 过滤、复用已有结果、生成 summary | `--camodel-root`、`--trace-root` | `trace/<case>/...`、`trace/trace-summary.json` |

### 单 case

```bash
python3 export_trace.py \
  --sim-log "$OUTPUT_DIR/camodel_log/case_10/sim_log" \
  --out-dir "$OUTPUT_DIR/trace/case_10" \
  --soc Kirin9030 \
  --cann-root "$CANN_ROOT" \
  --msopprof "$CANN/tools/msopt/bin/msopprof" \
  --clean
```

### 批量

```bash
python3 export_traces.py \
  --camodel-root "$OUTPUT_DIR/camodel_log" \
  --trace-root "$OUTPUT_DIR/trace" \
  --soc Kirin9030 \
  --cann-root "$CANN_ROOT" \
  --msopprof "$CANN/tools/msopt/bin/msopprof" \
  --clean
```

`export_traces.py` 也可以只跑一个 case：

```bash
python3 export_traces.py \
  --camodel-root "$OUTPUT_DIR/camodel_log" \
  --trace-root "$OUTPUT_DIR/trace" \
  --case-ids case_10 \
  --clean
```

但它仍然是批量接口：要求 `<camodel-root>/case_10/sim_log` 目录结构，并会写 `trace-summary.json`。  
只跑一个 case、且想直接指定 `sim_log`/输出目录时，用 `export_trace.py` 更直接。

## 注意

- `export_trace.py` / `export_traces.py` 默认把最终 trace 复制为 `trace/<case>/trace.json`；加 `--clean` 会删除 `OPPROF_*`，只保留 `trace.json`、`trace_result.json`、`msopprof.log`；
- `export_traces.py` 通过同目录的 `export_trace.py` 调用，两个必须放在一起；
- `run_camodel_cases.py` 默认 `--warmup 1 --formal 3`；单次采集显式传 `--warmup 0 --formal 1`；
- `run_camodel_cases.py` 现在只选第一个成功的 formal run，不解析 `total_cycles`；
- `M1-camodel-pipeline.json`、指标解析、IPC 和 trace-analysis 都在 analysis skill：`camodel_pipeline.py`、`compute_vf_ipc.py`、`analyze_trace(s).py` 已移到 analysis/scripts。
