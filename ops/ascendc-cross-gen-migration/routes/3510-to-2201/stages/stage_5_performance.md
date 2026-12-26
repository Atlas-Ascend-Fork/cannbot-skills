# 阶段 5：性能验证与调优

限时任务使用[验证与回退入口](../references/timed-cycle.md)，每次构建后先验证再计时。同步、缓冲区复用和排序的[实测探针](../references/device-lifetimes.md)可离线复核。

**目标**：把"能跑"做到"A2 上高性能"，并用 arch22 实测证据支撑结论。

## 必读（按需加载，禁止通读冗长文档）

- 运行 `scripts/diagnose_profile.py` 后，**优先只加载脚本命中的 1–3 张 [微卡片](../references/patterns/README.md)**；
- 完整口径与实测探针表查阅 `[LOADED] performance-tuning-a2` 与 `ops-profiling`。

## Step 5.0 干净上下文交接包（防长会话疲劳）

进入阶段 5 且拿到基线 `msprof` 后，先用脚本落盘紧凑交接包 `perf_handoff.json`（含基线 git commit、包摘要、1–5s 快 A/B 命令、`scan_a2_perf_antipatterns.py` 结果、`diagnose_profile.py` P0 症状与命中的微卡片清单）：

```bash
python3 "$ROUTE_DIR/scripts/prepare_perf_handoff.py" \
    --run-dir "$RUN_DIR" --kernel-dir "${OP_DIR}/op_kernel/arch22" \
    --arch-strategy "${ARCH_STRATEGY}" --bound "<compute|memory>" \
    --profile "<baseline_msprof_dir_or_csv>" \
    --build-cmd "<incremental_build_cmd>" --fast-ab-cmd "<1_to_5s_bench_and_smoke_cmd>"
```

- **强制阶段 5 实操优化闭环（禁止未优化或只读纸面评审直接宣告 `DELIVERY=INCOMPLETE`）**：凡基线性能 `TARGET=not-met`、存在未清零 `P0` 症状、或存在未修复的 `static_lint.high` 反模式，**严禁主会话跳过优化直接跳去阶段 6 写 `DELIVERY=INCOMPLETE`，亦严禁在 `static_lint.high > 0` 时下调 `min_efficiency`**（`check_performance.py` 已机检阻断）。只要平台支持派发子代理（如 `Agent`/`Task`），**必须**直接以 `perf_handoff.json` 中生成的 `subagent_handoff_prompt` + 命中的 1–3 张微卡片派发**实际改码重建实测的干净上下文前台优化子代理（`run_in_background=false`），在独立 git 分支上完成结构优化**（**严禁只读/分析型纸面评审**，未改码且 `after_us=null` 的建议型轮次会被 `check_performance.py` 拒计为 0 轮并拦截），收官后由主会话合并并执行终版全量验收，并在 `optimization_evidence.json` 记录 `subagent_handoff_executed: true` 与每轮实测正数 `before_us`/`after_us`/`tier`/`decision`（若运行平台无子代理工具，须写明 `no_subagent_reason` 并在当前会话完成 `≥3` 轮含 Tier-1 `structural_pivot` 的实测结构优化）。
- **前台同步阻塞硬约束**：派发阶段 5 优化子代理时**必须采用前台同步阻塞调用（`run_in_background=false`）**等待其完整返回，**严禁**以异步后台方式派发后让主会话提前结束回合（自动化评测脚本亦建议导出 `CLAUDE_CODE_PRINT_BG_WAIT_CEILING_MS=0`）。

## Step 5.1 口径确认

先在报告首行明确用户指定的性能验收口径（**相对 A2 基线加速比 / 利用率 / 绝对时延**）；**用户未指定时，以瓶颈证据 + 收敛规则**配合[双场景性能契约](../references/performance-contract.md)执行。沿用优化前冻结的模式、所有 performance 用例、工作量与测量范围。先从工程根目录执行 `python3 "$ROUTE_DIR/scripts/cycle.py" check "$RUN_DIR"`，核对功能缺口和失败记录。性能采集由同一脚本的 perf 子命令启动。

## Step 5.2 标杆与优化目标

- **目标规格、统一 Roofline 效率门槛与强制长短序列覆盖**：先用 `python3 "$ROUTE_DIR/scripts/derive_target_spec.py" --out-dir "$RUN_DIR"` 从 CANN `.ini` 生成并校验 `target_spec.json`（杜绝 FLOP/s 或 B/s 单位写错）；若目标算子为访存受限型，可用 `references/probes/stream_bandwidth_probe.py` 获取本机超 L2 HBM 流拷贝天花板作为可复现硬件证据。无 A5 标杆时，按 [性能契约](../references/performance-contract.md) 为每例冻结客观必要计算量 `useful_flops`（零浮点填 `0`）与最小必要显存流量 `hbm_bytes`，脚本自动计算理论最快耗时 `T_ideal = max(T_compute, T_memory)` 并验收物理效率 **`T_ideal / T2`**（默认 **长序列计算受限 `≥ 80%`、访存受限 `≥ 70%`、短序列 `≥ 50%`**；若存在可复核定量硬件/算法证据，可附 `efficiency_basis` 与 `efficiency_evidence` 适当调整交付系数，禁止无证据下调）。**强制同时覆盖短序列（`S1, S2 ≤ 8K`，非序列算子 `T < 8K`，建议含 `1K–4K` 常规短序列且不与 `8K×8K` 长序列重叠）与长序列（`8K ≤ S1, S2 ≤ 256K`，双轴默认 `long_match="all"`；大尺寸参考须沿输出外轴分块流式计算防 OOM，单卡显存受限时仅优先缩减 `Batch` 至 `B=1`，严禁将 `Head`/通道等非序列典型维缩水至 `1`/`2` 等欠饱和畸形值；访存受限长序列须含 `> 256 MB` 超 L2 工作集）**，以及**核数整除与非整除尾块**；禁止仅用极短或短序列通过验收，也禁止在调优后新建目录静默换例。

- `torch` 仅在 A2 910B 实测，用同卡同流的确定性小算子组合。先定位小算子的中间落盘、冗余转换、串行调用与实际热点，逐例采集配对耗时，以 `T_ideal / T2` 判定是否达标，并将同卡加速比（`Ttorch / T2`）作为参考指标写入汇报。
- `a5` 先从源端时间线、有效工作量和对照实验确定限制资源，按两款实际硬件的理论能力折算。检查迁移端是否引入新瓶颈，不得据此调低源端标准。
- 两条路线均保留十组原始样本。下列采集用于诊断和 A5 模式的设备计时，Torch 正式耗时使用配对事件。

## Step 5.3 采集

```bash
# 标准可比较计时（10 组 warmup→target，取中位数）
python3 <ops-profiling>/scripts/collect_perf_application.py ... --out-dir ./perf/a2

# 深度指标
bash <ops-profiling>/scripts/msprof_profile_run.sh --warm-up=3 --output=./msprof_a2 -- <可执行> <args>
python3 <ops-profiling>/scripts/msprof_perf_summary.py ./msprof_a2/PROF_GROUP_* <ops_dir>
```

- **原生 `msprof` 兜底**（当环境未安装 `ops-profiling` 脚本时）：须先 `mkdir -p <out_dir>`（否则报错退出 255）；虚拟环境下将 `<venv>/bin/python3 <script.py>` 作为位置参数传入（避免 `--application="..."` 丢失 venv 路径）：

  ```bash
  mkdir -p ./msprof_a2
  msprof --output=./msprof_a2 --aic-metrics=PipeUtilization --task-time=on "$(which python3)" <bench_script.py>
  ```

- 单流端到端快速摸底可用 `scripts/perf_probe.py`，单流核时 CSV 复算可用 `scripts/profile_probe.py`。
- 保留 `PROF_GROUP_*` 或 `PROF_*` 原始目录。
- 记录 CANN/驱动/`NpuArch`/device/频率稳定性。
- 禁止混用 `msprof` 与 `msprof op` 的数据。

设备单流且每次调用只有一个同名任务时，可按[探针与复算](../references/branch-probes.md) 复算原始 CSV。采样计划须独立于精度计划，按真实发射顺序记录。若多任务、多流或样本不齐，回到原始时间线。主机端到端与设备核时分别报告。

## Step 5.4 脚本自动归因与微卡片路由（强制）

对每个代表用例的 `msprof` 目录运行确定性诊断路由器，自动识别结构空泡并输出**唯一需要加载的微卡片与验证探针**：

```bash
python3 "$ROUTE_DIR/scripts/diagnose_profile.py" "<PROF_DIR_or_op_summary.csv>" \
    --workspace-bytes <total_ws_bytes> --bound <compute|memory> \
    [--det-csv <det_op_summary.csv> --nondet-csv <nondet_op_summary.csv>] \
    --format both --out "$RUN_DIR/profile_diag"
```

- **主 Bound 归因指标**：按 `aiv_vec_ratio` / `aiv_scalar_ratio` / `aiv_mte2_ratio` / `aiv_mte3_ratio` / `aic_mte1_ratio` / `aic_cube_ratio` / `aic_fixpipe_ratio`（及 `aic_mac_ratio`）归因主 Bound。
- **910B 指标校正**：`aic_scalar_ratio` / `aiv_scalar_ratio` 在 910B `msprof` 中包含 `WaitFlag/CrossCoreWaitFlag` 等待周期；脚本通过 `work_max_pipe`、`scalar/work` 比值与 `fixpipe/mac` 比值区分真实标量/串行瓶颈与对端等待。
- **按需加载**：仅阅读 `routed_pattern_cards` 列出的 1–3 张 [微卡片](../references/patterns/README.md)，并结合 `a2_perf_lint.json` 列出前 2 个 P0 结构瓶颈。

## Step 5.5 调优循环

1. **按「搬运 → 计算 → 并行 → 微调」顺序优化，每次只改一件事并做单变量 A/B 对照**（改善不足或精度异常立即回退）。
   - **精度敏感优化先做主机端数值仿真**：凡降低中间 workspace/累加存储精度（如 FP32→FP16/BF16）的改动，先在 Python 参考实现中插入同位置截断并跑边界精度检查，确认不回退再投入设备编译。
   - **流水/多槽预取改动必测 `iter ≥ S+1` 回绕**：避免仅测小步数放过死锁。
   - **快 A/B 节拍与干净上下文子代理深优（解决长会话疲劳）**：
     - **快迭代节拍**：A/B 结构优化期间仅用 **1–2 条 `1–5 ms` 代表用例 + 单例 `msprof`** 做秒级闭环（外加最小冒烟精检），**严禁在每轮结构尝试中都重跑全量 40–60 例 3× 精度或 32K/64K 慢计时**；待全部结构优化收敛后再一次性执行终版全量冻结精度与长短序列终测；
     - **干净上下文子代理接力**：若进入阶段 5 时主会话已消耗较多步数（如上下文偏长）且当前运行平台支持派发子代理（如 `Agent`/`Task` 工具），推荐向**全新干净上下文的优化子代理**移交精简任务包（已通过基线源码路径、构建安装命令、1–5 ms 快测命令、当前 `msprof` 热点表与 `performance-tuning-a2.md` §4.1/§7.1–§7.10），让其以 100% 干净上下文专注完成 **3–5 轮实质结构重构**，完成后由主会话回收代码并执行终版全量验收。
   - **反过早收手硬规则**：**即使已通过下调后的 `min_efficiency`（`TARGET=met`）**，只要实测效率仍低于默认门槛（长计算 80% / 长访存 70% / 短 50%）且 `diagnose_profile.py` 仍识别到结构性空泡（`Block Num < 可用核数`、`work_max_pipe < 65%`、`duration - max_pipe > 25%`、`S=1` 锁步、每 task `SyncAll`、`AIC_SCALAR_OR_SERIAL_STALL`、`FIXPIPE_DOMINATED_LOW_MAC`、`AIV_SCALAR_DOMINATED`、compute-bound 算子 `aic_mac < 20%`、或 `aiv_mte2 + aiv_mte3 > 60%`，注意按 `performance-tuning-a2.md` §4.0 区分 910B 含等待周期的裸 `scalar_ratio`），**严禁提前结束阶段 5**；须为阶段 5 预留 40%–50% 总预算，完成 **≥3–5 轮实质性结构级 A/B 迭代**（数据流/并行度/多槽流水/底层 Mmad/同步粒度/遍历序/计算卸载）。
   - **先流水态微探针定天花板、再按 6 分支结构决策树优化**：严格按 [performance-tuning-a2.md](../references/performance-tuning-a2.md) §4.1、§7.1–§7.10 推进——① 核对 `Event/Dev` 三口径并确保打满全片核数；② 消除逐 tile 高阶 `Matmul::IterateAll()+End()`（改底层 `ND2NZ+LoadData+Mmad+Fixpipe`，§7.10）与冗余小 Cube（迁入 Vector）+ 开启 Fixpipe `reluEn` / 直接量化（`F322F16/F322BF16`）ND 写回 + 多步 `L0C` 原地累加（`cmatrixInitVal=false`，§7.8）；③ MIX 核从 `S=1/2` 进阶到深度 2–3 / `S=4/8` 多槽流水 + `L0A/L0B 2×32 KB` / `L0C 2×64 KB` ping-pong（§7.9）+ Mode-2 分块计数通知（2/4 tile 聚合）+ 最后消费者提前释放 + `SyncAll` 解耦；④ AIV 侧替换逐行 Level-2 归约为批量两段 `WholeReduceSum/Max` 或连续向量归约树 + 外提 `PipeBarrier<PIPE_V>` / 合并 `V_S` + 整块批量 `Exp/Muls/Cast`；⑤ 确定性累加消除逐 task 全工作区清零/归并，改按 batch 私有槽固定序归并或可交换 `int32` 定点原子累加，全局清零改 `InitUB` 前 `≥ 16 KB` 大块突发；⑥ 稀疏/不规则访存（`MTE2+MTE3 > 60%`）改 8–16 KB 批量源载入 + 连续 span/共享索引 super-task 合并 + 紧凑活跃行后处理 + `GetCoreMemSize(CoreMemType::L2)` 自适应遍历序（§7.7）。
   - **退化分诊：无条件退化必回退，跨规模分化收益改 Host Tiling 双路径分发**：凡所有规模均无改善、整体退化或精度异常的改动必须完整回退；但若某项结构优化令**长序列/大工作集获得 ≥20%（甚至数倍）加速、仅短序列小幅回退（>3%）**，**禁止整包回退丢弃长序列收益**，必须在 Host Tiling 按工作集/L2/序列长度阈值分派双路径（长走优化路径、短走轻量路径）并全量复验精度与双档性能。
   - **探针天花板防保守虚低与二次打折**：凡引用独立微探针上限下调 `min_efficiency` 时，微探针必须测**流水重叠/硬件饱和态上限**（禁止把 `S=1` 串行握手 RTT 与串行各段耗时直接相加冒充硬件天花板），须在 `plan.json` 对应性能用例中显式写入 `probe_efficiency`，严禁大幅打折（脚本强制 `long ≥ 0.65 × probe_efficiency`、`short ≥ 0.45 × probe_efficiency`）；低于默认门槛一半时，须提交含 **`≥3` 轮** 实质结构 A/B 的 `optimization_evidence`（JSON `rounds ≥ 3`），且同一构建产物判定 `not-met` 后禁止不改代码仅降门限重冻。
2. 每次代码变更后按阶段 2–4 核对改动、增量重建并复验精度。仅比较验证通过的包，记录摘要、before/after 中位耗时与主指标。
3. **停滞→强制架构跃迁（Stagnation-to-Pivot）状态机**（`check_performance.py` 机检）：
   - 每轮迭代在 `optimization_evidence` 中标明 `tier`（`tier1_structural` / `tier2_micro` / `structural_pivot`）与实测 `gain_pct`；
   - 若 `diagnose_profile.py` 仍有未清零的 **P0 结构空泡**（如 `FIXPIPE_DOMINATED_LOW_MAC`、`AIV_SCALAR_DOMINATED`、`SEVERE_PIPELINE_BUBBLE`、`L2_WORKSPACE_OVERFLOW`、`DET_MODE_ASYMMETRY`），且**连续 2 轮单轮收益均 `<15%`**，**禁止继续做 Tier-2 局部小补丁**——必须基于已冻结基线切出独立 git 分支，针对第一 P0 瓶颈执行 `tier="structural_pivot"` 骨架/数据流重构（参见 [骨架与跃迁微卡片](../references/patterns/architecture_keep_vs_rewrite.md)），用冻结精度脚本验证，成则合并、败则秒退；
   - 仅当所有 P0 空泡已清零（或具可复现探针物理上限证明）且连续 3 轮改善 `<3%` 时方可收敛收工。
   - **全模式对称性门禁**：若算子含 `deterministic` 属性，`plan.json` 的 `performance` 组必须同时包含 `det=False` 与 `det=True` 对应配对用例（`check_cases.py` 强检），且 `check_performance.py` 默认校验 `T(det=True) / T(det=False) ≤ 1.5×`（超限且无定量豁免依据则直接判 `not-met`）；多分发路径（如 prefill/decode、精度模式、不同 tile 模板）须在 `mode_coverage` 中抽样覆盖。
4. A2 恢复项（调优手册 §6）逐项 A/B，失败完整回退并记录原因。
5. 单项时间盒：实现 + ≤5 轮构建-采集。

### 简单/数据搬运类算子的瓶颈自查

**硬性要求**：A5 侧若是通用模板/大 kernel（如 `XxxNormalSiso`），简单搬运类必须在 arch22 文件内**自行实现主循环**（新文件 + 独立 tilingKey），不得只新建文件再 include/调用 A5 通用类；验收以核时为准——只改通用分支或只包一层文件的，视为未完成。

对纯搬运、scatter/gather、cache 更新这类简单算子，正确性通过后，**在会话内对当前已验证的 case 做一次 profiling**，用于初筛瓶颈。正式性能验收仍按约定的全部输入与下述证据清单执行。

1. 用 `msprof` 采集一次 kernel 级数据，看 `Task Duration`、block 数、搬运/对齐是否合理；动态 shape 算子可能没有 `op_summary`，此时用 ACL event 计时并注明口径；
2. 重点判断有没有“本可避免”的开销：
   - 是否直接复用了 A5 的通用 kernel 类/模板（pipe 初始化、模板分支、冗余拷贝会带固定开销），简单算子优先写**专用 arch22 kernel**（模板见 `assets/simple-arch22-kernel.md`）；
   - 是否逐元素标量循环，改为 `DataCopyPad`/向量搬运并检查 512B 对齐；
   - block 数、tiling 切分是否与数据量匹配；
3. 只针对发现的具体缺陷改一版，改完再采一次确认，保留调优过程与正式结果。
4. 无法采集时写明缺失的工具或时间约束，禁止补填测量值。

## Step 5.6 证据齐备

按调优手册 §3 收齐十项证据。由性能驱动在受保护的命令内写出 `measurements.json`，按[字段与复算](../references/performance-contract.md)核对来源。完成后从工程根目录执行

```bash
python3 "$ROUTE_DIR/scripts/check_performance.py" "$RUN_DIR" > "$RUN_DIR/performance.json"
```

退出码 0、1、2 分别对应数值达标、存在慢项、无法核验。若输出 JSON 含 `stage5_closure.status == "OPEN_OPTIMIZATION_REQUIRED"`，**禁止进入阶段 6**，必须先按 `stage5_closure.action_required` 完成 `prepare_perf_handoff.py` 与前台优化子代理闭环并重建复测；进入阶段 6 交付前必须通过 `check_performance.py --require-stage5-closure "$RUN_DIR"`。另须人工核实规格、工作量、源端分段或小算子语义与实测版本，提供调优前后对照或已达上限的证据。禁止仅凭脚本退出码交付。

## Gate

```
[GATE-5] PERF=COLLECTED TARGET=met P0_BUBBLES=0 MODE_SYMMETRY=PASS|EXPLAINED EVIDENCE=10
[GATE-5] PERF=COLLECTED TARGET=not-met P0_BUBBLES=<n> MODE_SYMMETRY=PASS|FAIL EVIDENCE=10   # 附原因与上限证据
[GATE-5] PERF=NOT_COLLECTED TARGET=blocked BLOCKED EVIDENCE=<n>
```

逐项比较未舍入数值，等号通过。证据完整但任一项低于门槛时输出 not-met，列出失败用例和整改项。缺测、不匹配或无法复核时输出 blocked。只有全部通过才能输出 met。
