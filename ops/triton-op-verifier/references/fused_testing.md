# 融合 / 分布式算子测试方法与阈值（权威说明）

适用对象：验证目录中存在 `{op_name}_dist.json` 的任务（EP-MoE、融合前反向等）。
无 `_dist.json` 的单卡任务仍走 `verify.py` / `benchmark.py`，行为不变。

## 1. 脚本选择

| 任务形态 | 精度 | 性能 |
|---|---|---|
| 无 `_dist.json` | `scripts/verify.py` | `scripts/benchmark.py` |
| 有 `_dist.json`（`test.harness` 为 `fused` 或 `host`） | `scripts/fused_verify.py` | `scripts/fused_bench.py` |

两条路径共享同一份精度实现 `scripts/accuracy.py`；阈值表只来自 `scripts/eco_limits.py`。
任务文件只能声明输出的 `role`（`float` / `int` / `bool`），不能写 `rtol` / `atol`。

## 2. 精度口径

- 浮点输出：`|actual - golden| <= atol + rtol*|golden|` 的通过率 `>= 0.99`，
  且所有元素满足 `|diff| <= max(lim_const, 32*ULP, atol+rtol*|golden|)`；两项同时成立。
- `role="int"` / `role="bool"`：逐元素严格相等，不做 dtype 提升。
- 比较前形状必须一致；NaN/Inf 由元素上限和 `outputs_finite` 不变量拦截。
- `test.accuracy.outputs[].index` 指定 role；未声明的输出默认按 `float` 比较。

## 3. 分布式运行语义

1. 由 `torchrun --nproc_per_node=$W` 启动，脚本校验 `_dist.json.world_size == W` 实际进程组大小，不一致直接退出 2。
2. 每个 rank 用任务文件给定输入构造 golden 与 impl；同一 case 内 golden 先跑、impl 后跑，均在 `no_grad` 下。
3. 每个 case 结束后 `all_gather_object` 汇总各 rank 的 `status` / `max_abs` / `matched_ratio`：case 状态取 AND，误差取 MAX，匹配率取 MIN。
4. 任一 rank 失败 → 该 case 判 FAIL，且**所有 rank 停止后续 case**（标记 `SKIPPED`），避免集合调用失配挂死。
5. `W=1` 可直接 `python3` 启动；脚本用单 rank 替身跳过 `init_process_group`，路径与多卡一致。
6. 本机 torchrun 不加 `--standalone`（IPv6 c10d 会卡住）；卡隔离只设 `ASCEND_RT_VISIBLE_DEVICES`。

## 4. 不变量（`test.invariants`）

判定逻辑固定在脚本内，任务只提供数值：

| 名称 | 判定 | 任务提供的键 |
|---|---|---|
| `outputs_finite` | 所有浮点输出无 NaN/Inf | 无 |
| `counts_sum` | `sum(send_counts) == num_tokens * top_k` | `send_counts` / `num_tokens` / `top_k` |
| `counts_all_ranks_equal` | 各 rank 的 `send_counts` 完全一致 | `send_counts` 或 `counts` |

数值来自任务模块的可选函数 `get_dist_invariants()`（返回 dict）。缺少该函数时，
需要这些数据的不变量直接判 FAIL，不允许任务自定义判定代码。

## 5. 性能口径

- warmup 默认 5，iterations 默认 50；可由 `_dist.json.test.perf` 或 CLI `--warmup` / `--iterations` 覆盖。
- 时钟：前向默认 `npu_event`（只计 device 侧），反向默认 `host_wall`（含 host 调度）；`--clock` 可覆盖，结果记录实际值。
- 每轮先 `synchronize` + `barrier`，调用后再次同步；每次迭代做一次 `all_reduce`，样本取该轮最慢 rank。
- 统计输出 `min` / `max` / `mean` / `median` / `p95`；单 case `speedup = baseline median / candidate median`。
- 总体 `speedup_vs_torch = geomean(有效 speedup)`；NaN / Inf / 0 / 负数 / 缺失按 `classify_speedup` 分桶，不进入几何平均。
- 达标线 `target_speedup` 默认 `1.0`（同协议下不慢于 Torch 基线）；`_dist.json` 可覆盖，结果写 `threshold_source`。
- `--stage multi_kernel`：任一 case 或几何平均低于 `1.0×(1−0.05)` → exit 2（不得进入融合），与静态门禁的 `PERF_TOLERANCE` 同义。
- `target_reached` 只写报告，不决定退出码；`--check-launch-count` 另跑一次 profiler，
  按实现模块声明的 `DIST_KERNEL_NAMES` 匹配 `kernel_details.csv` 的 `Name`，超过 `test.launch.max_kernel_launches` → exit 2。

## 6. 结果文件

`fused_verify.py` 写 `verify_result.json`，`fused_bench.py` 写 `perf_result.json`。
两者保留下游依赖的 `total_cases` / `passed_cases` / `failed_cases`（bench 另有 `speedup_vs_torch`），
名称与语义同单卡脚本；fused 脚本额外记录 `harness` / `world_size` / `implementation_sha256` / `golden_device_used`。

## 7. 常见失败

| 现象 | 原因 | 处理 |
|---|---|---|
| 启动即报 `world_size 不一致` | `_dist.json` 与实际卡数不同 | 改启动卡数或任务契约 |
| `_dist.json` 校验失败 | 用了顶层 `accuracy`/`perf` 或容差键 | 按 `test` 段 schema 改写 |
| 找不到 `get_dist_invariants()` | 任务没提供路由统计 | 补函数或删掉对应不变量 |
| 某 case FAIL 后续全 SKIPPED | 有 rank 先失败，集合调用已同步停止 | 先修首例，再重跑 |
| launch 计数超限 | 实现仍有多次 jit 启动 | 收敛为单次启动，或确认 `DIST_KERNEL_NAMES` 是否只含实现符号 |
| 运行时报 `clock` / `reduction` 非法 | 契约值与脚本枚举不符 | 使用 `npu_event`/`host_wall` 与 `rank_max`/`rank_min`/`rank_mean` |

方法与阈值的知识库卡片见 CANNBot-knowledge 的 `moe_dist_writing_classification` 与 `moe_dist_constraints` 系列。
