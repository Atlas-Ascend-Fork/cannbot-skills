---
name: ops-perf-diff
description: 算子改动前后性能回归对比（standalone）。当用户修改完算子代码后，需要对比修改前（基线）与修改后的上板性能、判断本次改动是否影响算子性能、定位性能回归的用例、生成性能对比/回归报告时触发。采集全部复用 cannbot 自带的 ops-profiling，本 skill 只负责改前/改后编排、结果对比与报告。关键词：改动前后性能、性能前后对比、性能回归、性能 diff、before/after 性能、是否影响性能、性能变化报告。
---

# 算子改动前后性能回归对比

本 skill 是 cannbot 性能能力的**前后对比层**，不重复实现性能采集：

- 「测」：调用 cannbot 自带的 `ops-profiling`（`collect_perf_application.py` 或 `msprof_profile_run.sh`）。
- 「比」：把改前/改后两次采集结果对齐，计算每个用例的变化。
- 「报」：输出性能回归 Markdown + JSON 报告。

## 依赖：cannbot 自带 ops-profiling

开发者使用本 skill 的前提是已安装 cannbot，因此直接复用其内置 `ops-profiling`：

- 源码位置：`$CANNBOT_REPO_PATH/ops/ops-profiling`（默认 `~/.cannbot/repo/ops/ops-profiling`）。
- 安装位置：项目的 `.opencode/skills/ops-profiling`（或 `.agents` / `.claude`）。
- 分发关系：`ops-profiling` 已被 `ops-perf-optimize-skills`、`ops-direct-invoke-skills`、
  `ops-perf-evolution-shared-skills` 等 bundle 包含。本 skill 位于 `community/ops/ops-perf-diff`，
  需单独安装（如 `npx skills add https://gitcode.com/cann/cannbot-skills.git --skill ops-perf-diff`），
  并确保已安装包含 `ops-profiling` 的 bundle。

本 skill **不自带采集脚本**；找不到 `ops-profiling` 时明确报错，并提示安装包含 `ops-profiling`
的 bundle（如 `ops-perf-optimize-skills`）或设置 `OPS_PROFILING_DIR` / `CANNBOT_REPO_PATH`。

### 三种采集方式

| 方式（`--mode`） | 复用脚本 | 产物 | 适用 |
|---|---|---|---|
| `standard`（推荐） | `ops-profiling/scripts/collect_perf_application.py` | `performance.csv`（`case_id,total_us,...`，每例 10 组 warmup→target 中位数） | 工程有符合 `ops-profiling` 契约的 runner |
| `quick` | `ops-profiling/scripts/msprof_profile_run.sh --quick` | `performance.json`（`per_case[]`） | 工程含 `model.py + model_new_ascendc.py` 或 `*_perf_cases.jsonl` |
| `aclnn`（fallback） | 自带微基准 + `msprof` + `op_summary_to_unified.py` | 统一 `cases[]` JSON | 源码工程（如 ops-nn 的 `activation/sigmoid`）无 `model.py`/perf cases 时 |
| `auto`（默认） | — | — | 有 `--collect-cmd` 用 `standard`；有 `--aclnn-cases/--aclnn-bench` 用 `aclnn`；否则 `quick` |

`aclnn` fallback（针对单输入单输出、无 attr、按元素的算子）：

- 写一份 `cases.json`：`{"op":{"header":"aclnnop/aclnn_sigmoid.h","func":"aclnnSigmoid","op_type":"Sigmoid"},"cases":[{"tag":"f32_8M","dtype":"float32","shape":[8000000]}, ...]}`
- `scripts/gen_aclnn_bench.py` 由 `assets/aclnn_bench_template.cpp` 生成基准（dtype 支持 fp32/fp16/bf16）。
- 每个 case 预热后连续执行，`msprof --task-time` 采 kernel `Task Duration`，`scripts/op_summary_to_unified.py` 转成统一 `cases[]`（`--op-type` 过滤，波动用 IQR/中位数）。
- 带 attr / 多输入 / inplace 的算子：复制模板改 `run_once` 区域，用 `--aclnn-bench=<cpp>` 接入。

## 前置检查

```bash
bash scripts/preflight.sh          # 人类可读
bash scripts/preflight.sh --json   # 机器可读
```

检查 `ops-profiling` 是否可用、`collect_perf_application.py` 是否存在、CANN/NPU 工具是否就绪。
不可用时 exit 1，并给出安装 bundle / 设置 `OPS_PROFILING_DIR` / `CANNBOT_REPO_PATH` 的建议。

CANN 发现（preflight 自动完成，**按内容识别 CANN 根，不依赖目录名**）：

1. 显式环境：`ASCEND_HOME_PATH` / `ASCEND_TOOLKIT_HOME` / `ASCEND_CUSTOM_PATH` / `ASCEND_OPP_PATH`（自动取 `opp` 的父目录）
2. PATH 上的 `msprof`/`atc`/`ccec` 反推安装根（覆盖任意目录名）
3. “我自己的” home（按身份优先级，不跨用户乱扫）：`$HOME` → `$SUDO_USER` → 仓库根目录属主 → 当前目录属主 → `$PWD` 所属用户
   - 在每个 home 下按内容扫描（`set_env.sh` + `compiler/opp/lib64/libascendcl.so/bin/msprof` 标志），
     常见布局（`Ascend/ascend-toolkit`、`cann*`、`*/*/cann*`、任意 `*/set_env.sh` 于 3 层内）均可发现
4. 系统/工具根：`/usr/local/Ascend`、`/usr/local`、`/opt`、`/data`

对候选 `source set_env.sh` 解析真实 `ASCEND_HOME_PATH`，用 `lib64/libhccl.so`、`lib64/libopapi.so`、`bin/msprof`
判定是否“完整安装”，优先选完整安装；不完整会打印缺失项。`npu-smi` 视为可选，缺失不阻塞；
`devices`（`/dev/davinci*`）与 `soc`（如 `ascend950`）为 best-effort 推断。
若某用户的安装不在上述范围，直接 `export ASCEND_HOME_PATH=...` 或 `--cann-set-env=...` 指定即可。

`--json` 的关键字段：`cann_ok`、`cann.ascend_home_path`、`cann.set_env`、`cann.complete`、
`cann.missing`、`cann.soc`、`cann.device_present`、`tools.msprof_path`。
后续构建/采集**先执行** preflight 输出的 `source "<cann.set_env>"`，保证 baseline 与 current 用同一 CANN。

## 工作流

### Step 0 确认参数

| 参数 | 默认 | 说明 |
|---|---|---|
| 算子目录 | 由 `git status` 改动推断 | 必填 |
| 基线版本 | `HEAD` | `git worktree` 检出的 commit/tag/分支 |
| 采集方式 | `auto` | `standard` / `quick` |
| 轮数 | standard=1，quick=3 | standard 内部已 10 组采样 |
| 回归阈值 | 5% | 超过 +5% 判回归，低于 -5% 判提升 |
| 设备 | 自动 | NPU device id |

### Step 1 识别改动范围

```bash
git status --short
git diff --stat
git diff -- <op_dir>
```

从改动路径定位算子目录；跨多个算子逐个跑。算子目录在基线不存在（新增算子）时：
改用 `--baseline-ref=<父提交/旧版本>`，否则说明无法建立基线。
记录 `git diff --stat`，写入报告。

### Step 2 建立基线工作树

```bash
git worktree add --detach /tmp/op_perf_diff_baseline <baseline-ref>
```

用独立工作树检出「修改前」代码，不动用户当前工作区；结束自动清理。

### Step 3 构建并安装基线

在基线工作树内构建、安装（命令因仓库而异，优先复用项目 README/CI）：

```bash
# ops-nn 风格示例（按项目替换）
cd /tmp/op_perf_diff_baseline
bash build.sh --pkg --soc=<soc> --ops=<op> -j16
./build_out/cann-ops-nn-*linux*.run --quiet
```

### Step 4 采集基线（ops-profiling）

```bash
# standard：collect_perf_application.py，{out} 由编排脚本替换
python3 <ops-profiling>/scripts/collect_perf_application.py ... --out-dir {out}
python3 scripts/extract_ops_profiling.py --input {out}/performance.csv \
    --output <out>/baseline_r1.json --label baseline

# quick：msprof_profile_run.sh --quick
bash <ops-profiling>/scripts/msprof_profile_run.sh --quick \
    --output-dir=<baseline_tree>/<op_rel> --warm-up=3 --device=<n>
# 产出 <op_rel>/performance.json，可直接交给对比脚本
```

### Step 5 构建并安装修改后

在当前工作区执行同样的构建 + 安装，确认版本已切换。

### Step 6 采集修改后

同 Step 4，产出 `<out>/current_rN.json`（标准）或 `performance.json`（快速）。

### Step 7 多轮交替采集

默认按「基线 → 当前 → 基线 → 当前 …」交替：`standard` 默认 1 轮（内部已 10 组），
`quick` 默认 3 轮。每轮重新安装对应版本，抵消机器随时间漂移。

### Step 8 对比

```bash
python3 scripts/perf_diff_compare.py \
    --baseline <out>/rounds/baseline_r*.json \
    --current  <out>/rounds/current_r*.json \
    --threshold 5 --output-dir <out> \
    --baseline-label "<baseline-ref>" --current-label "working-tree"
```

按 `(case, shape, dtype)` 对齐，各侧跨轮取中位数，输出
`perf_diff.json` + `perf_diff_report.md`。

### Step 9 给出结论

报告包含：

- **结论**：性能回归 / 提升 / 无显著变化（附整体几何平均变化率）。
- **汇总表**：用例数、回归/提升/无变化条数、几何平均变化、噪声告警。
- **明细表**：`Case | Shape | DType | 基线 us | 修改后 us | 变化% | 判定`。
- **回归/提升 Top N**。
- **可信度提示**：CV>10% 的用例、`spread_over_median`、是否未归一化。
- **改动摘要**：`git diff --stat`。
- **采集来源**：`ops-profiling`、standard/quick、设备、CANN/soc。

### Step 10 清理

```bash
git worktree remove --force /tmp/op_perf_diff_baseline
git worktree prune
```

保留 `<out>` 下报告。

## 一键编排

```bash
# standard（推荐）：10 组 warmup→target 中位数
bash scripts/op_perf_diff.sh --mode standard \
    --op-dir csrc/ops/gelu/test --baseline-ref HEAD \
    --output ./perf_diff_out/gelu --device 0 --threshold 5 \
    --build-cmd  'bash build.sh --pkg --soc=$SOC --ops=gelu -j16' \
    --install-cmd './build_out/cann-ops-nn-*linux*.run --quiet' \
    --collect-cmd 'python3 $OPS_PROFILING_DIR/scripts/collect_perf_application.py \
        --cases ./cases.csv --runner-file ./run_cases.py \
        --identity-manifest ./perf-identity.json --target-op gelu \
        --application-cmd "python3 ./run_cases.py --cases {cases} --case-ids {case_ids} \
            --samples {samples} --execution-manifest {execution_manifest} \
            --warmup-mode {warmup_mode} --warmup-op {warmup_op}" \
        --ops-warmup-probe-cmd "python3 ./run_cases.py --probe-warmup-op {warmup_op}" \
        --warmup-build-cmd "bash ./build_warmup.sh" \
        --compiled-warmup-binary ./warmup/_C.so --out-dir {out}' \
    --cases-csv ./cases.csv

# quick：工程含 model.py + model_new_ascendc.py 时
bash scripts/op_perf_diff.sh --mode quick \
    --op-dir csrc/ops/gelu/test --baseline-ref HEAD \
    --output ./perf_diff_out/gelu --device 0 --rounds 3 --warm-up 3 --threshold 5 \
    --build-cmd  'bash build.sh --pkg --soc=$SOC --ops=gelu -j16' \
    --install-cmd './build_out/cann-ops-nn-*linux*.run --quiet'

# aclnn fallback：源码工程（ops-nn）无 model.py / perf cases 时
bash scripts/op_perf_diff.sh --mode aclnn \
    --op-dir activation/sigmoid --baseline-ref HEAD --soc ascend950 --device 0 --rounds 3 \
    --output ./perf_diff_out/sigmoid \
    --cann-set-env "$HOME/Ascend/ascend-toolkit/set_env.sh" \
    --build-cmd   'bash build.sh --pkg --soc=$SOC --ops=sigmoid -j16' \
    --install-cmd './build_out/cann-ops-nn-*linux*.run --quiet --install-path=/tmp/opdiff_active --force' \
    --vendor-env  /tmp/opdiff_active/vendors/custom_nn/bin/set_env.bash \
    --aclnn-cases ./sigmoid_cases.json --op-type Sigmoid
```

- `--build-cmd` / `--install-cmd` / `--collect-cmd` 在 `$TREE` 下执行，可用环境变量
  `TREE / REPO / OP_DIR / OP_DIR_IN_TREE / SOC / OUT`；`--collect-cmd` 必须含 `{out}`。
- 纯 Python 改动、产物无需重编时加 `--skip-build`。
- 显式指定 `ops-profiling` 目录：`--perf-collect-dir` 或 `OPS_PROFILING_DIR`。

## 判定规则

| 条件 | 判定 |
|---|---|
| `delta >= +threshold%` | 性能回归 |
| `delta <= -threshold%` | 性能提升 |
| 区间内 | 无显著变化 |
| 基线或当前缺失该用例 | 数据缺失（不参与汇总） |
| 任一侧 CV > 10% | 标记「测量不稳定」，结论仅供参考 |

整体结论：存在任一回归 → 「检测到性能回归」；无回归且有提升 → 「性能提升」；否则「无显著变化」。
不稳定用例占比 > 30% 时首行加「测量噪声较大，结论仅供参考」。

`ops-profiling` 的标准计时没有同机参考实现，因此通常**未归一化**；报告会明确标注。
若需要归一化，只能在 quick 模式（`model.py` 提供 `ref_us`）下获得。

## 噪声与可信度

- 同一张卡、同一 soc、同一 CANN 版本；采集期间不跑其它负载。
- `standard` 已内置每例 10 组 warmup→target 中位数；`quick` 用多轮中位数。
- JSON 保留每轮原始值、中位数、CV。
- 仅 host / Python 逻辑改动时 kernel 时间可能无变化，应在结论里说明。

## 失败处理

| 现象 | 处理 |
|---|---|
| `preflight` 找不到 ops-profiling | 安装 `ops-perf-optimize-skills` bundle，或设 `OPS_PROFILING_DIR`/`CANNBOT_REPO_PATH` |
| 基线工作树找不到算子目录 | 新增算子或路径错误：改 `--baseline-ref`，或说明无法建立基线 |
| 构建失败 | 保留工作树、打印日志，不继续采集 |
| 安装后版本未切换 | 校验安装路径/版本；必要时安装前先卸载旧版本 |
| standard 未产出 `performance.csv` | 检查 `collect_perf_application.py` 输出目录/命令模板；确认 `{out}` 已替换 |
| quick 未产出 `performance.json` | 检查用例加载优先级（`<op>_perf_cases.jsonl` → `*.jsonl` → `*.json` → `get_input_groups()`） |
| 用例对不齐 | 报告标注缺失用例；确认两次用同一份用例 |
| CV 过大 | 增加轮数、固定设备、降低干扰后重跑 |

## 参考资源

| 文件 | 内容 |
|---|---|
| `scripts/preflight.sh` | 检查 ops-profiling / CANN（个人优先）/ 设备是否就绪 |
| `scripts/op_perf_diff.sh` | 一键编排：worktree + 构建安装 + standard/quick/aclnn 采集 + 对比 |
| `scripts/perf_diff_compare.py` | 多轮结果对比，生成 `perf_diff.json` / `perf_diff_report.md` |
| `scripts/extract_ops_profiling.py` | `performance.csv` → 统一对比格式 |
| `scripts/op_summary_to_unified.py` | `op_summary*.csv` → 统一对比格式（aclnn fallback） |
| `scripts/gen_aclnn_bench.py` | 由 `cases.json` 生成 aclnn 微基准 cpp |
| `assets/aclnn_bench_template.cpp` | 单输入单输出算子基准模板（可手改适配 attr/多输入） |
| `references/backends.md` | ops-profiling 两种采集方式、输出字段、runner 契约入口 |
| `references/report_example.md` | 报告样例 |
