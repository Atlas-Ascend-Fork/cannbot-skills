# msprof 调优

## 高频问答

| 问题 | 答案 |
|---|---|
| compare 模式下用例文件的加载优先级是什么？ | 优先读 `<op>_perf_cases.jsonl`，其次读其他 `*.jsonl`，再读 JSON Lines 格式的 `*.json` 用例文件（排除备份），最后回退到 `model.py` 的 `get_input_groups()`。见[用例加载优先级](#用例加载优先级)。 |
| 怎么做标准可比较计时？ | 用 `collect_perf_application.py` 通过 `msprof application` 采集完整用例集，超过单会话上限时自动拆分。每例固定 10 组相邻的 `warmup → target`，每组统计 target 的完整 Kernel 序列总耗时，再取 10 组的中位数。见 [runner 契约](application_runner_contract.md)。 |
| 工程对比怎样选择 quick、compare 和 batch？ | 用 `msprof_profile_run.sh --quick` 快速获取加速比，每个用例的每版在一轮 profiler 采集内默认执行 3 次预热和 10 次计时迭代，解析时只对计时迭代取平均。**需要对两版做完整多指标对比时用 `--compare`**，额外采集 7 组 aic-metrics 和 sample-based 数据。多个算子目录的批量入口见 [批量并行模式](#5-批量并行模式多-npu)。`--quick` 和 `--compare` 均生成 `performance.json`、`performance.log` 和 `perf_report.md`。 |
| 用 msprof 快速比较加速比后，什么时候需要标准深度采集？ | `--quick` 每个用例的每版各采一轮 kernel 时间，生成 `performance.json`（结构化结果）、`performance.log`（对比日志）和 `perf_report.md`（报告）。若加速比未达标要查原因，或需要定位主 Bound、流水或搬运瓶颈，用脚本的默认模式对目标可执行文件采集 7 组 aic-metrics，再用 `msprof_perf_summary.py` 分析。补采工具尚未选定时，按 `ops-profiling` 的「工作流场景推荐」选工具。 |
| quick / compare 如何保留原始 PROF？ | `msprof_profile_run.sh --quick` 与 `--compare` 都会透传 `--keep-prof`。默认在结果汇总后清理原始 PROF 目录，加上选项就能原地保留并直接分析，无需手工备份。若已跑完，先按[产物与故障处理](#产物与故障处理)核对该用例的实际路径。 |
| 采集结果如何判定瓶颈？ | 用 `msprof_perf_summary.py` 解析 `PROF_GROUP_*`，结合各 pipe 占比和[主瓶颈判定规则](msprof-guide.md#主-bound-判定msprof-归档)解读瓶颈类型。需要量化 MBU、MFU 或理论上限时，按[成本模型](../../../ops/ops-profiling/references/cost-model-contract.md)使用 [compute_efficiency.py](../../../ops/ops-profiling/scripts/compute_efficiency.py)。 |

### 高频问答的必答项

回答标准 application 计时问题时，必须明确点名 `tools/tool-msprof/scripts/collect_perf_application.py`，并说明每个用例执行 10 组相邻的 `warmup → target`，每组只汇总 target 的完整 Kernel 序列，最后取 10 组 target 总耗时的中位数。只描述采样次数和中位数而不点名该脚本，不能视为完整答复。

回答 MC²、`fork()` 多 rank 采集问题时，必须同时说明使用 `msprof`、禁止 `msprof op`，逐 rank 核对设备和完整 Kernel 序列，并给出稳态耗时算法。每个 rank 至少执行 10 次，丢弃前 5 次 warm-up，取后 5 次 `Task Duration` 的均值作为该 rank 的稳态耗时，再比较各 rank 并以最慢 rank 作为同步算子的整体性能口径。只列目录、设备或 Kernel 行数而不说明稳态取值，不能视为完整答复。

## 执行顺序

1. **确定范围。** 记录算子、两版源码与构建身份、用例与精度标准，以及实际 SoC、CANN、设备、频率和目标调用边界。已有有效采集时先核对身份。DSL 公开入口按 [DSL 计时规则](../../../ops/ops-profiling/references/cannbot-dsl.md) 区分编译、公开入口与设备耗时。
2. **建立基线。** 工程已采用 `--quick`、`--compare` 或 `--batch` 时沿用该协议。正式 application 计时使用 `collect_perf_application.py`。从多 rank 或 MC² 路径进入时，按 [多 rank 采集](msprof-guide.md#mc2-multi-rank-profiling) 核对 rank、卡、完整 Kernel 和各卡稳态范围。
3. **定位瓶颈。** 先读取现有 `op_summary_*.csv` 与归档，再按缺项补采深度指标。逐核负载使用 `aicore.db` 对应的提取结果。若源码包含循环内跨核同步或重复目标写入，按 [核间同步证据](msprof-guide.md#核间同步与负载偏斜的证据) 查逐核负载、同步频次和依赖。需要量化 MFU、MBU 或理论上限时使用 [共享成本模型](../../../ops/ops-profiling/references/cost-model-contract.md)。
4. **实施并复测。** 在任务范围内改动算子，先跑原有构建和精度回归，再用与基线相同的用例、相同计时口径复测。按选定协议生成报告，总结逐用例收益、退化和瓶颈变化。深度指标可用于解释结果，正式耗时来自已冻结的计时协议。

## 采集与对比命令

下面命令中的 `scripts/` 与 `assets/` 以 `tools/tool-msprof/` 目录为基准。目标工程的 runner、输入和输出路径按实际工作目录指定。

### 1. `msprof` 标准可比较计时

一次标准采集覆盖完整 case 集。采集器按会话上限自动拆分 `msprof application`。每个 case 固定执行 10 组相邻的 `warmup → target`，只统计每组 target 的完整 kernel sequence 总耗时，最终取 10 个 target 总耗时的中位数。不得改为均值、丢弃前若干次或追加样本择优。

warmup 固定按以下优先级选择：

1. 默认使用现成 ops：普通目标使用 `ArgMax`，目标属于 ArgMax 家族时使用 `Max`。
2. 只有 ops probe 失败时，才构建并使用内置 `OpsProfilingWarmup` 包。
3. ops probe 和内置包构建都失败时，采集失败。

先把内置包源码落地到目标工程，作为无 ops 环境时的构建后备；此步骤不默认编包：

```bash
python3 scripts/install_compiled_warmup.py --project-dir /path/to/operator-project
```

工程内持久 runner 有现成模板（[`references/application_runner_contract.md`](application_runner_contract.md)「现成 runner 模板」）：**有 torch/框架接口**用 `assets/app_runner/torch/torch_app_runner.py`；**只有 aclnn 接口**（算子已注册并编出 vendor 包、无框架绑定）用 `assets/app_runner/aclnn/` 纯 C++ 模板——warmup 直接走 aclnnArgMax/aclnnMax，不依赖 torch。两类模板只改标记的 ADAPTER 段，命令行、execution manifest 与 warmup 协议完全一致。

再按 [`references/application_runner_contract.md`](application_runner_contract.md) 实现工程内持久 runner，执行：

```bash
python3 scripts/collect_perf_application.py \
  --cases ./cases.csv \
  --runner-file ./run_cases.py \
  --identity-manifest ./perf-identity.json \
  --target-op Exp \
  --ops-warmup-probe-cmd 'python3 ./run_cases.py --probe-warmup-op {warmup_op}' \
  --warmup-build-cmd "bash ./ops_profiling_warmup_ext/build.sh --soc=ascend950" \
  --compiled-warmup-binary ./ops_profiling_warmup_ext/ops_profiling_warmup/_C.so \
  --application-cmd 'python3 ./run_cases.py --cases ./cases.csv --case-ids {case_ids} --samples {samples} --execution-manifest {execution_manifest} --warmup-mode {warmup_mode} --warmup-op {warmup_op}' \
  --aic-metrics PipeUtilization \
  --out-dir ./perf/baseline
```

两版分别采集到不同目录后，按 [标准计时结果对比](#标准计时结果对比) 验证收益。采集和复用门禁见 [`references/msprof-guide.md`](msprof-guide.md) 与 runner 契约。

### 2. `msprof` 深度瓶颈分析（标准采集模式）

对单个可执行文件采集 7 组 aic-metrics + sample-based：

```bash
bash scripts/msprof_profile_run.sh --warm-up=3 --output=./msprof_output -- \
    ./matmul_tutorial_mxfp4_pingpong 8448 4096 4096

# 解析结果
python3 scripts/msprof_perf_summary.py ./msprof_output/PROF_GROUP_* <ops_dir>
```

该入口用于补充诊断。其多指标结果不能替代第 1 节的标准 `total_us`，也不能混入 baseline/candidate 的可比较计时。

若源码含循环内跨核同步或重复目标写入，按 [`references/msprof-guide.md`](msprof-guide.md#核间同步与负载偏斜的证据) 联合查看逐核负载、同步频次和任务依赖；把同步开销与负载不均衡作为待验证假设，不用聚合 busy 比例直接换算某个屏障的耗时。

### 3. 工程对比模式（kernel-level 加速比）

对算子目录下的 `model.py` vs `model_new_ascendc.py` 做对比测试。compare 与 quick 的进程内迭代口径相同：默认先执行 3 次 warmup，再执行 10 次 active 迭代，解析时丢弃 warmup 并对 active 求平均；可用 `--repeats` 修改 active 次数。区别在于 compare 会采集 7 组 aic-metrics + sample-based，用于深度分析，而 quick 只进行 1 轮 kernel 时间采集。

```bash
bash scripts/msprof_profile_run.sh --compare --output-dir=./output/GELU --warm-up=3 --device=0
```

输出：`performance.json` + `performance.log` + `perf_report.md`

### 4. 快速模式（1 轮 msprof 采集，只获取 kernel 时间）

对算子目录做快速对比测试，只进行 1 轮 msprof 采集，不采集 7 个 aic-metrics。这里的“1 轮”指一次 profiler 采集，**不是只执行一次 kernel**：被采集进程内默认先执行 3 次 warmup，再执行 10 次 active 迭代（可用 `--repeats` 修改）。解析时丢弃 warmup，并对 10 次 active 求平均。

```bash
bash scripts/msprof_profile_run.sh --quick --output-dir=./output/GELU --warm-up=3 --device=0
```

`--quick` 在 `--output-dir` 下直接生成 `performance.json`、`performance.log` 和 `perf_report.md`，可从中查看各用例的加速比。

若加速比未达标要查原因，或需要定位主 Bound、流水或搬运瓶颈，再用第 2 节的标准采集模式（`msprof_profile_run.sh -- <可执行文件> [参数…]`）对目标实现采集 7 组 aic-metrics 和 sample-based 数据。将生成的 `PROF_GROUP_*` 目录交给 `msprof_perf_summary.py` 解析。

### 5. 批量并行模式（多 NPU）

当前脚本会解析 `--batch`，主入口尚未分派到 `run_batch`。使用此版本时，逐目录运行 `--compare`。工程脚本接入 `run_batch` 后，可用以下命令扫描算子子目录，在多张 NPU 上并行对比：

```bash
bash scripts/msprof_profile_run.sh --batch --base-dir=./output_performance --max-jobs=7 --device-start=1
```

输出：各子目录 `performance.json` + `batch_performance.log` + `batch_report.md` + `batch_summary.json`

---

## 输入目录结构（对比模式）

**传统模式（端到端自动开发）：**

```text
{output_dir}/
├── model.py              # 参考 PyTorch 实现
├── model_new_ascendc.py  # AscendC 实现
├── <op_name>.json        # 测试用例（JSON Lines）
└── kernel/               # AscendC kernel + whl 包
```

**JSONL 模式（ascend-kernel 工程结构）：**

```text
csrc/ops/<op>/test/
├── <op>_perf_cases.jsonl   # JSONL 用例
├── model.py                # 参考实现
├── model_new_ascendc.py    # AscendC 实现
└── kernel/                 # kernel 工程
```

### 用例加载优先级

1. **优先**：`<op>_perf_cases.jsonl`（标准 JSONL 命名）
2. **回退**：任意 `*.jsonl` 文件
3. **回退**：任意 `*.json` 文件（非 `.bak`，JSON Lines 格式）
4. **回退**：从 `model.py` 的 `get_input_groups()` 加载

---

## 输出格式（对比模式）

`--compare` 与 `--quick` 模式的标准产物均为三件套：`performance.json`、`performance.log`、markdown 报告（`perf_report.md`）。

Markdown 报告包含：

- **对比表**：`Case | Shape | DType | 自定义算子(us) | 标杆(us) | 加速比`
- **全量汇总**：用例数、平均加速比、自定义/标杆更优条数
- **按数据类型汇总**：分 dtype 的统计
- **简短分析**：整体趋势结论
- **深度瓶颈分析入口**：提供 msprof 深度分析命令

额外输出：

- `performance.json` — 结构化数据（含 geomean/mean/median/min/max 加速比）
- `performance.log` — 屏显日志（与 markdown 报告同属标准产物，答复用途说明时必须一并列出）

---

## 标准计时结果对比

已有两份由 `collect_perf_application.py` 生成的标准采集目录时，用 [标准计时对比脚本](../scripts/compare_application_performance.py) 核对用例、身份、预热和样本，再输出逐用例中位数及加速比：

```bash
python3 scripts/compare_application_performance.py \
  --baseline /path/to/baseline --candidate /path/to/candidate --out /path/to/comparison
```

每侧使用 `collection_manifest.json`、`performance.csv` 和 `validation.json`。采集须完成，映射计数须相等。每个用例保留全部 10 个 target 样本；任一侧离散度（最大值减最小值再除以中位数）大于 10% 时，标记该用例待重测。两侧使用相同用例文件、采集设备、CANN、频率、预热身份和指标配置，目标源码和二进制分别保留。输出与工程对比同名的三份报告，明确标记 application 计时口径。

## 产物与故障处理

- **定位已有原始数据。** 打开 `<output-dir>/performance.json`，查看 `per_case` 中对应用例的 `ref_prof_dir`（标杆）与 `asc_prof_dir`（自定义实现）。路径指向采集时的目录，先确认目录仍存在。可直接从该路径分析或导入支持该格式的工具。
- **原始目录已被清理。** 需要原始数据时，在原来的 `msprof_profile_run.sh --quick` 或 `--compare` 命令上加 `--keep-prof` 重新采集。例如 `bash scripts/msprof_profile_run.sh --quick --output-dir=./output/GELU --keep-prof`。该选项保留本轮实际采到的数据。要查看逐指令流水，先核对保留的产物是否包含所需数据。
- application 的 launch 映射乱序、不完整或与身份冲突时，整份采集作废，重新建立匹配输入。
- 环境或数据门禁持续失败时，记录错误，按 `ops-profiling` Skill 的「工具选择」判断是否补采或切换工具。正式对比切换后要使用新协议重测两侧。
- 需要独立 HTML 报告时，按 `ops-profiling` Skill 的「工具选择」进入相应的报告流程。需要从已有归档补分析时，先核对归档覆盖的指标和报告所需输入。
