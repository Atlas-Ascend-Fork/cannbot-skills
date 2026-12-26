# 卡片：AIV 标量瓶颈、910B `scalar_ratio` 语义与批量归约

## 触发信号

- `diagnose_profile.py`: `AIV_SCALAR_DOMINATED`、`SCALAR_INCLUDES_WAIT_NOTE`
- `scan_a2_perf_antipatterns.py`: `A2-PERF-05`、`A2-PERF-06`

## 关键事实：如何正确解读 910B `msprof` 的 `scalar_ratio`

- 在 DAV_2201 `msprof` 中，`aic_scalar_ratio` 与 `aiv_scalar_ratio` **包含标量单元等待 `WaitFlag / CrossCoreWaitFlag` 的周期**！
- 若工作流水已饱和（如 `work_max_pipe ≥ 0.30` 且 `aic_mac ≥ 0.20` 或 `aiv_vec ≥ 0.30`），高 `scalar_ratio` 往往是等待对端完成，并非真标量瓶颈；**只有当 `aiv_scalar ≥ 0.35` 且 `aiv_scalar / aiv_work_max ≥ 2.0` 且 `work_max_pipe` 偏低时，才是真实 AIV 标量/同步瓶颈**。

## 最小结构解法

1. **淘汰逐行 Level-2 归约**：严禁在逐行循环内调 Level-2 `ReduceSum<float>` / `ReduceMax<float>`（隐含 `V_S/S_V/S_MTE3` 同步）；宽连续行改用**两段式批量 `WholeReduceSum/Max`** 或 **`PairReduceSum` 逐级折叠**，窄行改用**连续向量 `Add/Mul` 归约树**。
2. **外提循环内 `PipeBarrier<PIPE_V>` 与 `V_S` 回读**：独立行向量运算后在循环外单次 `PipeBarrier<PIPE_V>()`；标量回读写入 32B 对齐 `scratch[j*8]` 后单次 `V_S` 同步批量读取；按实际有效长度动态放大 UB 批处理行数。
3. **索引批量检验与扫描**：UB 扫连续段须配合 **8 路展开**掩盖 UB `GetValue` 延迟（避免 1× 退化 `2.4×`）；对上界 `≤ 2^23` 的稠密合法索引块，可用向量 `Cast<int32→float> + WholeReduceMin/Max` 一次校验整块合法性以跳过逐元素标量过滤。
4. **均衡分块与高精度向量算术**：微超整数倍的块长（如 `129..144` / `257..288`）可均衡切分为 `≤144` 两块（配合 512B 对齐 `Fixpipe` 行距）消除极小尾块空泡；硬件 `Reciprocal<float>` 仅约 10-bit 精度，大动态范围场景须补 1 步 Newton-Raphson（`y = y * (2.0f - x * y)`）恢复 24-bit 精度，且小比例缩放应在降精 `Cast` 至 FP16 **之前**完成。
5. **AIV 真双缓冲预取（消灭假双缓冲串行）与 `bisheng` 循环同步配对铁律**：
   - **识别并修复假双缓冲**：循环内写成 `WaitFlag(V_MTE2[bi]) → DataCopy(buf[bi]) → SetFlag(MTE2_V[bi]) → WaitFlag(MTE2_V[bi]) → Compute(buf[bi])` 会让 `MTE2` 与 `PIPE_V` **100% 串行**；真双缓冲必须在独立向量运算（如 `Brcb + Mul` 缩放）**之前**先预取 `buf[0]`，并在循环体内消费 `buf[bi]` **之前**先发起下一块 `buf[bi^1]` 的 `DataCopy + SetFlag(MTE2_V[bi^1])`；
   - **`bisheng` 静态同步陷阱**：严禁将 `DataCopy + SetFlag<MTE2_V>` 写在 `for` 循环外、而在 `for` 循环内仅保留 `WaitFlag<MTE2_V>` 却缺少匹配的 `SetFlag<MTE2_V>`（即便运行期该循环仅执行 1 次）——`bisheng` 静态同步分析无法消解跨回边的未配对 `WaitFlag`，会保守插入屏障导致内存管线吞吐骤降 **`1.3×–2.3×`**；必须保持循环内外 `SetFlag/WaitFlag` 完整配对，或直接消除循环结构。

## 秒级实测探针（910B3 实测锚点）

- `references/probes/level2_reduce_sync_probe.asc`：批量 `WholeReduceSum/Max` 较逐行 Level-2 快 **`4.07× / 9.46×`**。
- `references/probes/vec_sync_reduce_probe.asc`：外提屏障+批量 `V_S` **`1.32×`**；连续 `Add` 归约树较窄行 `WholeReduceSum` **`2.37×`**。
- `references/probes/sorted_unique_span_scan_probe.asc`（Part A, 40 AIV）：UB 8 路展开扫段较 UB 1× 快 **`3.26×`**，较 GM 1× 快 **`1.35×`**。
