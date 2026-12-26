# A2 症状驱动微卡片路由索引（Progressive Disclosure）

> 本目录将 A2 性能模式拆分为 **≤55 行的单主题微卡片**。阶段 5 调优时**不要通读 400+ 行长手册**，先运行 `scripts/diagnose_profile.py` 与 `scripts/scan_a2_perf_antipatterns.py`，**只加载脚本命中的 1–3 张卡片**。

## 症状 / 静态告警 → 微卡片映射表

| 触发来源（`diagnose_profile.py` / `scan_a2_perf_antipatterns.py` / 阶段闸门） | 加载微卡片 | 对应秒级验证探针（`references/probes/`） |
|---|---|---|
| Stage 1→2 骨架评估 / Stage 5 连续 2 轮 `<15%` 停滞（P0 未清零） | [architecture_keep_vs_rewrite.md](architecture_keep_vs_rewrite.md) | — |
| `FIXPIPE_DOMINATED_LOW_MAC` / `AIC_SCALAR_OR_SERIAL_STALL` / `A2-PERF-01..03` | [cube_l0_serial_and_atomic.md](cube_l0_serial_and_atomic.md) | `l0_serial_barrier_and_atomic_accum_probe.asc`、`cube_l0_double_buffer_probe.asc`、`matmul_hl_vs_lowlevel_probe.asc`、`fixpipe_quant_l0c_accum_probe.asc` |
| `SEVERE_PIPELINE_BUBBLE` / `UNDERUTILIZED_CORES` / `ICACHE_THRASHING` / `A2-PERF-04` | [cv_multislot_pipeline.md](cv_multislot_pipeline.md) | `cv_pipeline_overlap_probe.asc`、`cv_batched_ring_probe.asc`、`crosscore_counter_cost_probe.asc`、`fixpipe_epilogue_probe.asc` |
| `AIV_SCALAR_DOMINATED` / `SCALAR_INCLUDES_WAIT_NOTE` / `A2-PERF-05..06` / `A2-PERF-08` | [aiv_scalar_and_reduction.md](aiv_scalar_and_reduction.md) | `sorted_unique_span_scan_probe.asc`、`level2_reduce_sync_probe.asc`、`vec_sync_reduce_probe.asc` |
| `DET_MODE_ASYMMETRY` / 确定性抖动或慢路径 / `det=False` 误绑重路径 | [deterministic_and_mode_symmetry.md](deterministic_and_mode_symmetry.md) | `mte3_atomic_determinism_probe.asc`、`sorted_unique_span_scan_probe.asc`、`deterministic_partition_scatter_probe.asc` |
| `AIV_DMA_BOUND` / `L2_WORKSPACE_OVERFLOW` / `L2_WORKSPACE_PRESSURE` / `A2-PERF-07` / `A2-PERF-09` / `A2-PERF-10` | [sparse_dma_and_l2_budget.md](sparse_dma_and_l2_budget.md) | `sparse_dma_batch_probe.asc`、`l2_traversal_locality_probe.asc`、`init_zero_burst_probe.asc`、`fixpipe_512b_alignment_probe.asc`、`sparse_l1_nz_direct_gather_probe.asc` |
| 无 P0 结构空泡后继续压榨（读带宽/Fixpipe 合并/跨规模分化） | [l1_double_buffer_and_tile_merge.md](l1_double_buffer_and_tile_merge.md) | `fixpipe_quant_l0c_accum_probe.asc`、`cube_l0_double_buffer_probe.asc` |
