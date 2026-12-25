# 采集后端：cannbot ops-profiling

本 skill 不自带采集实现，所有性能测量都复用 cannbot 自带的 `ops-profiling`。
`ops-profiling` 随 cannbot 仓库分发，并被 `ops-perf-optimize-skills`、
`ops-direct-invoke-skills`、`ops-perf-evolution-shared-skills` 等 bundle 包含。

## 定位 ops-profiling

按以下顺序查找（找到含 `scripts/msprof_profile_run.sh` 的目录即命中）：

1. `--perf-collect-dir`
2. `$OPS_PROFILING_DIR`
3. `$CANNBOT_REPO_PATH/ops/ops-profiling`（默认 `~/.cannbot/repo/ops/ops-profiling`）
4. `<项目>/.opencode/skills/ops-profiling`
5. `<项目>/.agents/skills/ops-profiling`
6. `<项目>/.claude/skills/ops-profiling`
7. `~/.config/opencode/skills/ops-profiling`
8. `~/.config/opencode/skills/tool-perf-collect`（旧名兼容）
9. `~/.opencode/skills/tool-perf-collect`（旧名兼容）

`ops-profiling` 的 `references/application_runner_contract.md` 定义了 standard 模式所需的
runner 契约；本 skill 不复制该契约，按需在 `ops-profiling` 内查阅。

## 方式 A：standard（推荐）

**脚本**：`<ops-profiling>/scripts/collect_perf_application.py`

**命令**（由 `--collect-cmd` 传入，在基线树/当前树分别执行）：

```bash
python3 <ops-profiling>/scripts/collect_perf_application.py \
  --cases ./cases.csv \
  --runner-file ./run_cases.py \
  --identity-manifest ./perf-identity.json \
  --target-op <op> \
  --application-cmd 'python3 ./run_cases.py --cases {cases} --case-ids {case_ids} \
      --samples {samples} --execution-manifest {execution_manifest} \
      --warmup-mode {warmup_mode} --warmup-op {warmup_op}' \
  --ops-warmup-probe-cmd 'python3 ./run_cases.py --probe-warmup-op {warmup_op}' \
  --warmup-build-cmd 'bash ./build_warmup.sh' \
  --compiled-warmup-binary ./warmup/_C.so \
  --out-dir {out}
```

**产物**：`<out>/performance.csv`，字段：

```text
case_id,total_us,aggregation,sample_count,min_us,max_us,
spread_over_median,block_num,target_kernel_sequence,warmup_kernel_sequence,sample_total_us
```

`total_us` 是每例 10 组 `warmup → target` 的 target 中位数，跨构建可比性最好。
`{out}` 由本 skill 的编排脚本替换，并保证每轮目录唯一（避免 `collect_perf_application.py`
拒绝非空输出目录）。

**转换**：`scripts/extract_ops_profiling.py` 读取 `performance.csv`，输出统一格式：

```json
{"schema_version": 1, "source": "ops-profiling", "cases": [
  {"case": "c1", "shape": "[...]", "dtype": "float16",
   "asc_us": 312.4, "ref_us": null, "valid": true}
]}
```

可用 `--cases-csv` 补 `shape/dtype`（按 `testcase_name`/`case_id` 对齐）。

## 方式 B：quick

**脚本**：`<ops-profiling>/scripts/msprof_profile_run.sh --quick`

**前提**：算子目录含 `model.py + model_new_ascendc.py`，或
`<op>_perf_cases.jsonl` / `*.jsonl` / `*.json`，或 `model.py` 的 `get_input_groups()`。

**命令**：

```bash
bash <ops-profiling>/scripts/msprof_profile_run.sh \
    --quick --output-dir=<op_dir> --warm-up=3 --device=<n>
```

**产物**：`<op_dir>/performance.json`，`per_case[]` 含 `asc_us` / `ref_us`。
`perf_diff_compare.py` 可直接读取，并在有 `ref_us` 时启用同轮归一化。

## 统一对比输入

`perf_diff_compare.py` 接受：

- `scripts/extract_ops_profiling.py` 产出的统一格式（`cases[]`）；
- `ops-profiling` quick 的 `performance.json`（`per_case[]`）。

按 `(case, shape, dtype)` 对齐，各侧跨轮取中位数；单轮且带 `spread_over_median` 时，
用该值作为 CV 估计。

## 失败处理

| 现象 | 处理 |
|---|---|
| 找不到 ops-profiling | 安装 `ops-perf-optimize-skills`，或设 `OPS_PROFILING_DIR` / `CANNBOT_REPO_PATH` |
| 缺 `collect_perf_application.py` | 该 ops-profiling 版本不支持 standard，改用 `--mode quick` |
| standard 无 `performance.csv` | 检查 runner 契约、输出目录是否为空、`{out}` 是否已替换 |
| quick 无 `performance.json` | 检查用例加载优先级与算子目录约定 |
