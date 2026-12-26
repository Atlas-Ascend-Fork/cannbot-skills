# DAV_2201 实测微探针索引

本目录存放 `3510-to-2201` 路线各参考文档引用的**可离线独立编译/运行的最小硬件与环境探针源码**（共 39 个文件）。除本目录外，`references/` 其余目录仅保留 Markdown；逐次运行产生的日志、CSV 和二进制产物均放在独立实验目录，不入仓。

## 1. 设备生命周期、同步与偏移探针（`device-lifetimes.md` / `dependency-checks.md` / `branch-probes.md`）

| 探针文件 | 用途 |
|---|---|
| `carry.asc` | 跨轮状态传递与原始索引身份验证 |
| `channel.asc` | 跨核缓冲通道吞吐与同步时延对照 |
| `handoff.asc` | 生产/消费交接事件配对正反例 |
| `implicit_pipe_s_race.asc` | 未显式同步的隐式 `PIPE_S` 竞争复现 |
| `merge_probe.asc` | 小 tile 合并与分块边界核对 |
| `offset_test.asc` | 多维/大偏移地址计算与边界核对 |
| `reuse_probe.asc` | UB/L1 缓冲复用生命周期正反例 |
| `slice_probe.asc` | 切片偏移与尾块越界核对 |
| `slot_wrap_probe.asc` | `S` 槽环形缓冲 `iter >= S+1` 回绕死锁/错槽验证 |
| `slots.asc` | 多槽缓冲错位与覆盖正反例 |
| `stack_fill.asc` | 栈/局部缓冲容量填充边界核对 |
| `tpipe_event_reserve_probe.asc` | `TPipe` 预占 `EVENT_ID0..2` 与 `AllocEventID` 验证 |
| `ub_path.asc` | UB 数据通路及 SHA-256 文档锚点探针 |
| `topk_tiling.cpp` | TopK 多级切分 host tiling 边界复核 |

## 2. Cube / L0 / Fixpipe / MIX 流水探针（`performance-tuning-a2.md` / `patterns/`）

| 探针文件 | 用途 |
|---|---|
| `crosscore_counter_cost_probe.asc` | Mode-2 跨核计数信号量逐 tile vs 聚合通知开销 |
| `cube_l0_double_buffer_probe.asc` | `L0A/L0B 2×32 KB` + `L0C 2×64 KB` 双缓冲微流水 |
| `cv_batched_ring_probe.asc` | `S=8` 深槽环形流水 + 批量通知 + 延迟 `MTE3_V` |
| `cv_pipeline_overlap_probe.asc` | MIX 核 `S=1` 锁步 vs `S=2` 重叠流水 |
| `fixpipe_512b_alignment_probe.asc` | Fixpipe GM 基址与 FP32 `dstStride` `512 B` 对齐悬崖 |
| `fixpipe_epilogue_probe.asc` | Fixpipe 后融合（`reluEn`）与全片中转带宽上限 |
| `fixpipe_quant_l0c_accum_probe.asc` | Fixpipe 硬件降精（`F322F16/BF16`）与多步 L0C 原地累加 |
| `l0_serial_barrier_and_atomic_accum_probe.asc` | 去 `PIPE_M` 串行 + L0 双缓冲 + 片上 L0C 累加（vs 逐块原子写） |
| `matmul_hl_vs_lowlevel_probe.asc` | 高阶逐 tile `MatmulImpl::IterateAll/End` vs 底层直编 |

## 3. AIV 归约、稀疏 DMA、L2 局部性与确定性探针（`performance-tuning-a2.md` / `patterns/`）

| 探针文件 | 用途 |
|---|---|
| `dcci_scalar_read_probe.asc` | `MTE3 写 GM → Scalar 读 GM` 缺 `DCCI` 脏读验证 |
| `deterministic_partition_scatter_probe.asc` | 确定性分区散写 vs 串行归并吞吐对照 |
| `init_zero_burst_probe.asc` | `≥ 16 KB` 大块突发清零与 super-task 复用读 |
| `l2_traversal_locality_probe.asc` | 超 `192 MiB` L2 工作集下目标外层遍历局部性 |
| `level2_reduce_sync_probe.asc` | 逐行 Level-2 `ReduceSum/Max` vs 批量 `WholeReduceSum/Max` |
| `mte3_atomic_determinism_probe.asc` | 可交换 `int32` 定点原子累加与 MTE3 FP32 原子确定性 |
| `sorted_unique_span_scan_probe.asc` | 8 路展开 UB 连续段扫描与严格单调唯一索引快路径 |
| `sparse_dma_batch_probe.asc` | 16 行 `8 KB` 批量源读与紧凑活跃行列表后处理 |
| `sparse_l1_nz_direct_gather_probe.asc` | 稀疏连续行直搬 L1 NZ（vs 逐行 `Nd2NzParams(n=1)`） |
| `vec_sync_reduce_probe.asc` | 外提 `PipeBarrier<PIPE_V>`、批量 `V_S` 与连续向量归约树 |

## 4. 环境、构建、带宽天花板与表格复算工具

| 探针文件 | 用途 |
|---|---|
| `cpu_threads_probe.py` | 大核数宿主机 `OMP_NUM_THREADS` / `torch.set_num_threads` 线程开销验证 |
| `incremental_cache_probe.sh` | 离线模拟增量构建缓存失效、脏头文件与绕过拦截验证 |
| `pip_isolation_probe.sh` | 离线环境 `PIP_NO_BUILD_ISOLATION` 构建隔离行为验证 |
| `review.py` | 离线复算 `references/*.md` 中探针统计表与中位数口径 |
| `scale_mfu_probe.py` | 多规模档位与波次尾块对 Event MFU / 设备 MFU 的影响探针 |
| `stream_bandwidth_probe.py` | 910B3 超 `192 MB` L2 稳态 HBM STREAM 拷贝带宽天花板探针 |
| `torch_smoke.py` | A2 910B Torch NPU 配对事件计时与回读自检 |
