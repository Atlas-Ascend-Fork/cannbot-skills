# lingxi-evo 深度 Profiling 适配器

`scripts/run_deep_profiling.py` 是 `lingxi-evo` §4.4.3 深度 Profiling 的运行时
适配层。它由 `ascendc-evolution-world-model` 的 `wm_ops.py deep-profiling`
自动调用，输入节点工作目录，输出 `deep_profiling_result.json`：

```bash
python3 .claude/skills/ops-profile-pipeline/scripts/run_deep_profiling.py \
    --work-dir  "output/{op_name}_evo_{timestamp}/{node.solution_ref}" \
    --op-name  {op_name} \
    --output   "output/{op_name}_evo_{timestamp}/{node.solution_ref}/deep_profiling_result.json" \
    [--wm-path world_model.json] [--kernel kernel_name] \
    [--trace trace.json --engine cann|tilelang] [--core 0] [--timestamp-unit us|ns|cycle]
```

`wm_ops.py` 只传 `--work-dir/--op-name/--output/--wm-path`；其余参数用于人工补采或
显式指定 trace。输出的 `profiling_evidence` 形状与
`ascendc-evolution-world-model/references/schema.md` 兼容。

## 证据发现顺序

在 `--work-dir` 下递归查找，优先级从高到低：

0. **msopprof simulator（指令级因果）**
   `**/simulator/coreN.veccoreM/trace.json`（每核）或 `**/simulator/trace.json`
   （聚合）。两种布局都支持：聚合 trace 的 `pid=coreN.veccoreM`、`tid=SCALAR/VECTOR/MTE2...`；
   每核 trace 使用数字 pid + `process_name`。默认选 core 0，单核分析。
   除驻留外还输出内部 gap 并集、显式 WAIT 因果、头尾、热点指令/源码行，
   见下文“msopprof simulator 证据”。
   > 分析协议、证据口径和 Markdown 报告模板见 [`msprof-op-simulator-pipeline-analysis`](../../msprof-op-simulator-pipeline-analysis/SKILL.md)；本 skill 只负责采集与证据解析。
1. **op_summary（CSV 级）**
   `profiling/PROF_GROUP_*/PROF_*/mindstudio_profiler_output/op_summary_*.csv`
   或任意 `op_summary_*.csv`。按 `Task Duration(us)` 加权聚合 9 个 pipe ratio，
   计算 `wait_ratio`、`cube_utilization`、block 分布。
   `--kernel` 精确过滤 `Op Name`；否则 `--op-name` 子串命中时只取命中行，
   未命中则聚合全部并在 `provenance.selection` 记录。
2. **Chrome trace（指令级）**，按以下顺序尝试：
   - 硬件 `PipeTrace.json`：`pid` 为
     `groupN.cubecore` / `groupN.veccore0|1`（或带
     `processN.resultN.deviceN.replayN.` 前缀）；
   - CANN 仿真 `coreN.cubecoreN/veccoreN` 目录下的 Chrome trace；
   - TileLang simulator trace（`simulator_metadata` 声明 `simulator_cycle`）。
   默认取 core/group 0；多个 launch 只选文件最全的一组，其余写入
   `trace.ignored`。trace 分析复用同目录 `analyze_trace.py` 的
   `load()` + `analyze()`。
3. **pipeline 兜底**：无 CSV/trace 时读取 `<work-dir>/evaluation_results.json`
   的 `evolved.pipeline` / `pipeline` / `profiling_analysis`，复用
   `ascendc-evolution-world-model/scripts/profiling_evidence.py` 的
   `synthesize_analysis_from_pipeline` + `extract_profiling_evidence`。
   空 pipeline 或全无数据时退出码 1，由 `wm_ops` 走原有失败处理。

## 输出字段

核心字段与 `wm_ops`/SELECT/prompt 兼容：

| 字段 | 含义 |
|------|------|
| `bottleneck_type` | 始终落在 `wm_ops._LEGAL_BOTTLENECKS` 内；`balanced`/`unknown` 映射为 `near_optimal` |
| `raw_bottleneck` | 映射前的原始分类，供审计 |
| `suggested_strategies` / `anti_strategies` | 按瓶颈类型映射的 P/D 策略 |
| `overlap_status` | `no_overlap` / `partial_overlap` / `full_overlap` / `unknown` / `wait_dominated`（仅 CSV wait 口径） |
| `d_class_pct` / `c_class_pct` | **固定 0**；trace 驻留无法等价 PMU D/C 类空泡 |
| `dma_efficiency` | `mte2_short_pct`/`mte3_short_pct` 为 null；有 trace 时补 MTE 驻留 |
| `component_diagnosis` | `inefficient_mte` / `inefficient_cube` / `inefficient_vector` / `insufficient_supply_or_overlap` / `mixed_unknown` |
| `confidence` | 0–0.7；CSV+trace 上限 0.7，trace-only 0.5 左右，pipeline 0.3 |
| `synthesis_source` | `ops_profile_pipeline+trace` / `ops_profile_pipeline` / `ops_profile_trace` / `pipeline_csv_fallback` |
| `trace.metrics` | `compute_idle_pct`、各 pipe 驻留、`compute_mte_overlap_fraction`、`mte_active_without_compute_pct`、`lane_coverage`、`unit`、`definition` |

## 分类口径（与 world-model 对齐）

`op_summary` 分类阈值与 `ascendc-evolution-world-model` 的
`classify_bottleneck()` 对齐，不再使用 70/75/80 的单 pipe 阈值：

- `wait_ratio >= 30%` 且无单 pipe >= 75% → `no_overlap`；
- D-class proxy = `max(AIC/AIV MTE2, AIV MTE3) > 30%` → `mte2_stall` / `mte3_stall`；
- C-class proxy = `scalar > 20%` → `scalar_loading`（驻留不等于纯标量计算）；
- `AIV VEC > 70%` → `compute_bound`（Vector）；`AIC MAC > 70%` → `compute_bound`（Cube）；
- 否则 `near_optimal`。

D/C proxy 只用于诊断，不改变 trace 的 `d_class_pct`/`c_class_pct`（仍为 0）。

## msopprof simulator 证据

可单独使用（trace-only），也可与 `op_summary` 合并；合并时 `evidence_source`
为 `ops-profile-pipeline/msopprof_sim`，`synthesis_source` 为
`ops_profile_pipeline+msopprof_sim`。

### 采集

复用 `capture.py cann-sim`（其底层就是 `msopprof simulator`）：

```bash
export ASCEND_HOME_PATH=/usr/local/Ascend/cann-9.1.0
python3 skills/ops-profile-pipeline/scripts/capture.py cann-sim \
  --output <work-dir>/profiling_sim \
  --sim-lib-dir "$ASCEND_HOME_PATH/tools/simulator/<SoC>/lib" \
  --kernel-name <设备核函数名> --timeout 10 \
  --source <kernel 源码/构建产物> \
  --run -- python3 <单 case 运行脚本>
```

`--kernel-name` 必须显式指定，否则仿真器可能采集到第一个 Cast/helper kernel；
`--sim-lib-dir` 保留 `tools/simulator/<SoC>/lib` 符号链接路径，不要预先解析成
`aarch64-linux/simulator/dav_XXXX/lib`，否则 aclnn 初始化会失败。

要求：只跑**一个代表性 case**（稳态，span ≳ 20us），单进程、单核（`--core-id=0`）；
不要在仿真里跑全 case 性能循环。代码行热点需要内核带 `-g` 编译，缺失时
`code_exe.csv` 为空，报告明确标注“无源码映射”。

### 输出字段（挂在 `profiling_evidence.simulator`）

| 字段 | 含义 |
|---|---|
| `metrics.busy` | 每条流水区间并集、覆盖占 span 比例、首末时间 |
| `metrics.compute` | 计算流水（M 或 V）覆盖、首末时间 |
| `metrics.overlap` | compute∩MTE / MTE2 / MTE3、MTE2∩MTE3 |
| `metrics.gaps.compute` | 计算流水内部 gap 并集、最大 gap、Top gap 内其他流水活动与 wait |
| `metrics.waits` | WAIT_FLAG/BAR 区间并集；与执行区间可重叠，不可相加 |
| `metrics.sync_pairs` | 按 `PIPE/TRIGGERPIPE/FLAGID` 聚合的显式同步链（次数、总时长、PC） |
| `metrics.head_tail` | 首条计算前的 head、末条计算后的 tail、占比 |
| `metrics.hotspots` / `metrics.code` | `instr_exe.csv` / `code_exe.csv` Top 热点；缺失时回退 trace 聚合 |
| `metrics.representative` | span ≥ 20us 且 head+tail < 40% 才允许做稳态归因 |
| `causal_chain` | 可直接注入 prompt 的“观察 → 证据”摘要 |
| `limitations` | 单核/驻留/标量语义等边界 |

### 分类与口径

- 先看 `representative.ok`：不满足则 `near_optimal` + 低置信度，提示换稳态 case，
  不输出空泡数字。
- 同步等待 ≥30% span 且 compute/MTE overlap <10% → `no_overlap`；
- 计算覆盖 <70%、内部 gap ≥25%、MTE2 活跃 ≥10% 且 overlap <10% → `no_overlap`；
- 计算覆盖 <70%、内部 gap ≥30% 且 BAR 指令 ≥50 条 → `partial_overlap`
  （barrier 主导；不把 BAR 总和直接当独占 stall）；
- MTE2/MTE3 覆盖 ≥50% 且计算 <40% → `mte2_stall` / `mte3_stall`；
- 计算覆盖 ≥70% 且 gap <20% → `compute_bound`；
- 标量/SCALARLDST 最高且 ≥35% → `scalar_loading`（仍不区分计算与等待）。

`d_class_pct` / `c_class_pct` 继续固定 0：gap 与 wait 是因果线索，不是 PMU
独占 stall 或 D/C 类空泡。单核 trace 不能证明全核尾块或核间不均衡。

### 报告

`run_deep_profiling.py` 默认在输出同目录写 `deep_profiling_report.md`，固定四段：
算子基本信息 / 关键数据 TOP5 / 核心瓶颈 TOP5 / 优化建议 TOP5。优化建议标注
“待验证实验”，与仿真观察分开。

## 语义与限制

- **驻留 ≠ 服务时间**：trace 只给指令区间并集/交集，不证明 PMU 有效执行效率，
  也不能把 wait 与其他 pipe 相加成独占 stall。
- **缺 lane 不判空泡**：只有 compute lane（M；无 M 时 V）与至少一个 MTE lane
  同时存在、且 compute 驻留 ≥ 10% 时才给 `overlap_status`；否则 `unknown`。
- **scalar 驻留不区分计算与等待**：`c_class_pct` 保持 0，`scalar_residency_pct`
  仅作线索；不得据此直接判 scalar compute-bound。
- **无搬运尺寸直方图**：`mte2_short_pct` / `mte3_short_pct` 保持 null。
- **不认证 Roofline**：没有标定的 FLOP/byte work term 时 `roofline.available=false`。
- **不解析私有二进制 trace**：只接受 Chrome `traceEvents` 格式；`PipeTrace.json`
  的 `groupN.*` pid 布局已支持，但其他私有格式会降级并给出 `trace.reason`。
