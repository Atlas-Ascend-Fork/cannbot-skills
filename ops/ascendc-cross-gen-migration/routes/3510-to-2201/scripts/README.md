# 脚本说明

限时任务使用[验证与回退入口](../references/timed-cycle.md)，每次构建后先验证再计时。同步、缓冲区复用和排序的[实测探针](../references/device-lifetimes.md)可离线复核。

扫描与预算脚本仅用 Python 3 标准库，可离线运行。计时探针需要目标 NPU 环境。

## 证据与诊断工具

| 脚本 | 作用 | 使用方法 |
|---|---|---|
| preflight_env.py | 按测试方式区分依赖，核实 OPP 路径和解包目录权限 | [预检](../references/evidence-checks.md) |
| check_cases.py | 冻结输入、交叉覆盖、长短序列、非对齐尾块、反过拟合分布/细粒度与重复执行校验 | [测试进程接入](../references/evidence-checks.md) |
| torch_reference.py、check_performance.py | 仅在 A2 910B 实测 Torch NPU 小算子组合，复算双场景门槛；支持 `--require-stage5-closure` 校验阶段 5 闭环 | [性能契约](../references/performance-contract.md) |
| ../references/probes/review.py | 无参数时复算文档表格。传入实验目录可核对独立采样，`--dependencies` 和 `--torch` 可分开检查 | [依赖探针](../references/dependency-checks.md)与 [Torch 自检](../references/performance-contract.md) |
| check_artifacts.py | 构建前后快照、编译副本、包和安装对象逐项对账 | [安装前后命令](../stages/stage_3_build.md) |
| workspace_probe.py | 以有效字节区间核对工作区读写，可离线运行 | [数据格式和正反例](../references/branch-probes.md) |
| ../references/probes/offset_test.asc、../references/probes/topk_tiling.cpp | 核实偏移、行距、索引来源和临时区 | [实测与复算](../references/branch-probes.md) |
| ../references/probes/ub_path.asc、profile_probe.py | 单核标量和向量对照、离线复算单流设备任务 | [环境、命令和数据](../references/branch-probes.md) |
| derive_target_spec.py | 从 CANN `platform_config/<SoC>.ini` 推导并单位校验 `target_spec.json` | [性能契约](../references/performance-contract.md) |
| ../references/probes/implicit_pipe_s_race.asc | 关闭 auto-sync 下高阶 API 隐式 `PIPE_S` 写的 `V_S` 冒险对照 | [实测与复核](../references/device-lifetimes.md) |
| ../references/probes/slot_wrap_probe.asc | `S=2` 多槽预取在 `steps <= S` 掩盖与 `steps >= S+1` 暴露对照 | [实测与复核](../references/device-lifetimes.md) |
| ../references/probes/cpu_threads_probe.py | 大核数 CPU 宿主机 PyTorch OpenMP 线程过载扫描 | [线程限制](../references/verification-harness.md) |
| ../references/probes/scale_mfu_probe.py | 短/小与长/大稳态规模下 Event MFU vs 设备 MFU 实测对照 | [规模泛化](../references/performance-contract.md) |
| ../references/probes/stream_bandwidth_probe.py | 32–1024 MiB 拷贝的 L2 命中与超 L2 HBM 稳态带宽天花板实测对照 | [带宽探针](../references/performance-contract.md) |
| ../references/probes/pip_isolation_probe.sh | 离线 `pip wheel` 构建隔离与 `PIP_NO_BUILD_ISOLATION=0` 行为矩阵 | [离线构建](../references/build-and-config.md) |
| ../references/probes/tpipe_event_reserve_probe.asc | A2 `TPipe` 预占 `M_MTE1` `EVENT_ID0..2` 死锁与 `AllocEventID` 对照 | [事件冲突探针](../references/device-lifetimes.md) |
| ../references/probes/cv_pipeline_overlap_probe.asc | MIX 核 `S=1` 锁步、`S=2` 双槽重叠与额外 GM 中转的实测耗时与 MFU 对照 | [MIX 流水调优](../references/performance-tuning-a2.md) |
| ../references/probes/fixpipe_epilogue_probe.asc | A2 `Fixpipe` `CFG_ROW_MAJOR` 单核/全片带宽上限与 `reluEn` 硬件后融合零开销实测 | [Fixpipe 后融合](../references/performance-tuning-a2.md) |
| ../references/probes/cv_batched_ring_probe.asc | MIX 核 `S=2` 逐块同步 vs `S=8` 批量跨核通知 + `reluEn` + 延迟 `MTE3_V` 实测对照 | [深队列批量通知](../references/performance-tuning-a2.md) |
| ../references/probes/vec_sync_reduce_probe.asc | AIV 逐行 `PipeBarrier`/`V_S` 合并与窄行 `WholeReduceSum` vs 连续 `Add` 归约树实测 | [AIV 向量调优](../references/performance-tuning-a2.md) |
| ../references/probes/dcci_scalar_read_probe.asc | A2 `MTE3→GM→Scalar` 缺 DCCI 脏读复现与 `DataCacheCleanAndInvalid` 修复实测 | [DCCI 缓存一致性](../references/pitfalls.md) |
| ../references/probes/mte3_atomic_determinism_probe.asc | A2 同核在飞 `MTE3` FP32 原子重排复现、逐行屏障代价与 `int32` 定点可交换原子累加实测 | [确定性原子归约](../references/performance-tuning-a2.md) |
| ../references/probes/level2_reduce_sync_probe.asc | A2 逐行 Level-2 `ReduceSum/ReduceMax` 隐式同步税 vs 批量两段 `WholeReduce` 实测 | [Level-2 归约税](../references/performance-tuning-a2.md) |
| ../references/probes/crosscore_counter_cost_probe.asc | A2 Mode-2 跨核 Flag 计数信号量验证与 `chunk=1/2/4/8` 通知粒度标量成本实测 | [跨核分块通知](../references/performance-tuning-a2.md) |
| ../references/probes/sparse_dma_batch_probe.asc | A2 稀疏索引 16 行 8 KB 批量源载入与紧凑活跃行后处理（1K/256K 行）实测 | [稀疏批量 DMA](../references/performance-tuning-a2.md) |
| ../references/probes/l2_traversal_locality_probe.asc | A2 `GetCoreMemSize(CoreMemType::L2)` 32 MiB vs 256 MiB 原子累加遍历序 L2 局部性拐点实测 | [L2 自适应遍历](../references/performance-tuning-a2.md) |
| ../references/probes/init_zero_burst_probe.asc | A2 `InitUB` 前 `16 KB` 大块清零突发与 4× 共享索引 super-task 复用读取实测 | [大块清零与共享复用](../references/performance-tuning-a2.md) |
| ../references/probes/fixpipe_quant_l0c_accum_probe.asc | A2 Fixpipe `F322F16` 硬件直接降精度与 4 步 `L0C` 原地累加实测对照 | [Fixpipe 量化与 L0C 累加](../references/performance-tuning-a2.md) |
| ../references/probes/cube_l0_double_buffer_probe.asc | A2 Cube `L0A/L0B 2×32 KB` + `L0C 2×64 KB` 双缓冲微流水重叠实测对照 | [Cube L0 双缓冲](../references/performance-tuning-a2.md) |
| ../references/probes/matmul_hl_vs_lowlevel_probe.asc | A2 内层逐 tile 高阶 `Matmul::IterateAll()+End()` vs 底层 `ND2NZ+LoadData+Mmad+Fixpipe` 实测对照 | [高阶 vs 底层 Matmul](../references/performance-tuning-a2.md) |
| ../references/probes/incremental_cache_probe.sh | 离线模拟增量缓存删改头文件、`op_host` 刷新与直调 `--incremental` 拦截验证 | [增量缓存边界](../references/build-and-config.md) |
| scan_a2_perf_antipatterns.py | A2 性能反模式与防套壳静态扫描（含 helper `PIPE_M`、紧贴 `MTE2_MTE1` 串行、512B 对齐、多跳/搬迁套壳 `A2-PERF-11`） | [阶段 2 门禁](../stages/stage_2_implement.md) |
| diagnose_profile.py | `msprof` `op_summary*.csv` 自动诊断与症状微卡片路由（含 910B `scalar_ratio` 校正） | [微卡片索引](../references/patterns/README.md) |
| prepare_perf_handoff.py | 生成阶段 4→5 `perf_handoff.json` 干净上下文交接包 | [阶段 5 交接](../stages/stage_5_performance.md) |
| ../references/probes/l0_serial_barrier_and_atomic_accum_probe.asc | `PipeBarrier<PIPE_M>` + 每 chunk 原子写 vs L0 双缓冲+8-chunk 片上 L0C 累加（`3.26×`） | [L0 串行与片上累加](../references/performance-tuning-a2.md) |
| ../references/probes/sorted_unique_span_scan_probe.asc | UB 8 路展开扫段（较 UB 1× `3.26×`）与单调唯一确定性快路径（`6.42×`, `1/40` 哈希） | [稀疏扫段与确定性快路径](../references/performance-tuning-a2.md) |
| ../references/probes/fixpipe_512b_alignment_probe.asc | A2 `Fixpipe` `512 B` 基址（`+0B` vs `+32B`）与行步长（`1024B` vs `576B`）`3.0×–5.4×` 对齐悬崖实测 | [稀疏 DMA 与 L2 预算](../references/patterns/sparse_dma_and_l2_budget.md) |
| ../references/probes/sparse_l1_nz_direct_gather_probe.asc | A2 稀疏 GM→L1 NZ `DataCopyParams{D/16,1,0,N-1}` 直搬较逐行 `Nd2NzParams(n=1)` `3.32×` 实测 | [稀疏 DMA 与 L2 预算](../references/patterns/sparse_dma_and_l2_budget.md) |
| ../references/probes/deterministic_partition_scatter_probe.asc | A2 32 核波次 Vector-SIMD mod-32 目标分区零原子 UB RMW + 4 槽写合并缓存比特确定性实测 | [确定性加速](../references/patterns/deterministic_and_mode_symmetry.md) |
| perf_probe.py | 主机端到端计时 | [性能口径](../references/performance-tuning-a2.md) |

## build_target.sh

适用于 Linux、Python 3、Bash、GNU coreutils、`flock` 及使用 `build.sh --pkg` 和 `build_out/*.run` 的工程。按 [构建契约](../references/build-and-config.md#build-retry) 在工程根运行。首次 `first` 需要独立、无 build 缓存的工作区。重试 `retry` 检查缓存标记和帮助中的增量选项。脚本不安装包，也不判定 Gate 通过。

设置 `ASCEND_HOME_PATH`（通过 CANN 环境脚本）、`OP_NAME`、`SOC_BUILD`、`CANN_VERSION` 与 `BUILD_SECONDS`。配置不匹配或产物检查失败时返回 2，构建失败保留命令退出码。排查时先看当轮 `status` 和 `build.log`。本地记录不提交。

存在 `build/binary/<soc>/gen` 时，重试会核对残留编译进程，归档停止标记和 PID 列表，刷新指定算子的源码复制（并清理 staged `op_kernel/` 防止删改头文件残留）及编号编译标记；当 `op_host` 或 `CMakeLists.txt` 变化（或 staged 内核目录缺失）时，自动清理过期 `build/autogen` 与 `gen`/`bin/<op>` 触发重建。请对照 `previous-kernels.sha256`、`kernels.sha256` 与安装后的目标文件，核实本次修改实际生效。

## scan_a5_only.py

静态扫描 Ascend C 算子工程中的 A5（DAV_3510 / arch35）专有构造，给出 A2 处置提示与迁移等级初判。

```bash
# 人读报告
python3 scripts/scan_a5_only.py --root /path/to/operator

# 报告落盘（md + json）
python3 scripts/scan_a5_only.py --root . --format both --out migration_scan

# 阶段 2 自检：仍有 blocking/verify 时返回 1
python3 scripts/scan_a5_only.py --root . --fail-on blocking --quiet
```

- `--root`：算子工程根目录。
- `--format`：`md`（默认）/ `json` / `both`；`--out` 为文件名，`both` 时自动加 `.md`/`.json` 后缀。
- `--exclude`：按相对路径正则排除（可重复）。
- `--fail-on`：`none`（默认）/ `blocking`（blocking+verify 命中即退出 1）/ `decision`（再加 decision）。
- 扫描范围：源码/构建文件（含 `.inc/.inl` 等 C/C++ 片段扩展名）；被跳过或超限的文件会在 Markdown/JSON 的 `skipped` 清单中列出，GATE-2 需人工确认该清单里没有 A5 构造。
- `--quiet`：不打印报告正文，只打印落盘路径与 SUMMARY。

**等级初判规则**：命中 RegBase/SIMT → D3；命中通路/同步/dtype/精度 → D2；仅工程接线 → D1；无命中 → D1（仍需人工确认工程接线）。

**规则维护**：规则表在 `scan_a5_only.py` 的 `RULES` 中，每条含 `rule_id/category/severity/level/pattern/message/a2_action`。新增规则时：

1. 正则尽量锚定字面 token（`\b` 边界），避免匹配注释里的普通单词。
2. `severity` 与 `level` 必须和 `references/a5-only-inventory.md` 对应行一致。
3. 加一条最小样例验证（正例命中、反例不命中）。
4. 不确定是否 A2 专有的，用 `verify` 而不是 `blocking`。

**能识别**：字面量 token、目录名、构建脚本字符串。
**不能识别**：宏拼接、运行时字符串、语义依赖（例如"用 GM 中转模拟 L0C→UB"）。这些靠阶段 1 的人工补盲。

## a2_ub_budget.py

按 A2（DAV_2201，典型 192KB/AIV）核算 per-AIV UB 预算，或把 A5 tile 缩放到 A2。

```bash
# 预算核算：name:dtype:elements:copies
python3 scripts/a2_ub_budget.py \
  --buffer in_x:float16:32768:2 \
  --buffer out:float32:32768:2 \
  --reserve-kb 2

# A5 -> A2 tile 缩放（默认 A5 248KB-40KB=208KB，A2 192KB）
python3 scripts/a2_ub_budget.py --scale-from-a5 --tile-elements 32768 --dtype float16 --align-bytes 32

# 机器可读
python3 scripts/a2_ub_budget.py --buffer a:bf16:16384:2 --json
```

- dtype 支持：`float32/fp32`、`float16/fp16/half`、`bfloat16/bf16`、`int8`、`int16`、`int32`、`int64`、`fp8_e4m3`、`fp8_e5m2`、`hifloat8`、`int4`。
- 退出码：`0` 预算通过；`1` 超预算；`2` 参数错误。
- 只做算术：padding、对齐、访问模式、双缓冲策略仍需人判断；PASS 后必须在阶段 3/4 真机确认无 `UB out-of-range`。

**校验口径**：`--ub-kb` 默认 192 是 DAV_2201 典型用户可用值；实际以 `GetCoreMemSize(CoreMemType::UB)` 为准，拿到真值后用 `--ub-kb` 传入。

## 测试建议

- 扫描器：构造一个含 `__VEC_SCOPE__` + `ascend950` 的最小工程，确认输出 D3 且 `--fail-on blocking` 返回 1。
- 预算器：`--buffer a:float32:16384:2`（131072 B）应 PASS；改成 `:65536:` 应 OVER 且退出 1。
