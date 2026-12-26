# SortSelect DSL 能力映射

依据 DSL 公开接口与 [Sort example](example/sort/README.md) 说明能力及实现约束。公共核对项目见 [capability-contract](../../generic/capability-contract.md)。

| 标识 | 映射与边界 |
|---|---|
| `CAP_STABLE_COMPARE` | 整数按全宽数值比较；浮点映射为单调键（±0 同键、NaN 同键），稳定排序保持等值元素的输入次序，输出保留原值位模式 |
| `CAP_LOCAL_SORT` | SIMT 稳定插入排序与 SIMD 字节 Radix（每字节四轮 2-bit 稳定分组生成排列）；two-stage 复用局部 LSD 做批处理，容量受 UB 与桶计数位宽限制 |
| `CAP_MERGE` | 单 kernel 内、整条序列驻留 UB 的浮点归并排序（fp16/bf16/fp32）：稳定排序，块内分组后按 4 路归并树合并，容量满足单行工作集常驻 UB；具体原语映射与选路见 [UB 归并 Tiling](templates/ub-merge/tiling.md) 与 [模板对照](implementation-guide.md#算法模板与支持范围)，参考 [sort_merge_one_core.py](example/sort/sort_merge_one_core.py) |
| `CAP_RADIX_SORT` | 由局部稳定分组组合实现 LSD；局部排列与多核块内排列均由 SIMD 生成，多核在同一 kernel 内完成直方图、前缀与散射 |
| `CAP_BLOCK_SYNC` | 核内同步：SIMT 线程间用 `cb.simt.syncthreads()`；SIMD VF 内对重叠的写后读用 `reg.vmem_bar("vst_vld")`，二者作用域不同 |
| `CAP_GLOBAL_SYNC` | 全核同步：先用 `cb.vec_pipe_barrier(cb.PIPE.ALL)` 等待本核现有流水，再对 `cb.BlockSync("all_vec_to_vec", flag_id=0)` 执行 `arrive(cb.PIPE.V)` 与 `wait(cb.PIPE.S)` 各一次；启动块数不超过当前流可用 AIV 核数，所有启动核调用次数相同。跨阶段 GM 数据由 SIMT L2 读写，生产者在写入 GM 后调用 `cb.simt.threadfence()` 保证可见；lookback 读已发布前缀，未发布时回退到已完成的直方图、不等待；各 digit 状态独立，批首清零后同步 |
| `ALIGN_GRANULARITY` | 存储通过 `cb.Buffer(mem_loc, dtype, cb.make_layout(shape))` 声明，物理字节对齐由编译布局保证；局部宽度向上补齐到 256 元素是容量求解规则，见 [容量预算](tiling.md#容量预算) |
| `LOCAL_MEMORY_BUDGET` | 可用空间为 `cb.get_mem_size("ub")` 减去该 kernel 的保留区：使用 SIMT VF 的路线预留 32768 字节（UB 归并在跨步输入时使用 SIMT，example 对所有路线统一预留）；其余按全部存活 buffer 及其对齐计算 |
| `INDEX_COUNT_DOMAIN` | 全局地址与输出索引为 int64；多核中间原轴索引、计数与前缀在 N<2^30 时用 int32，否则 int64；局部循环 int32、局部排列索引 uint32、局部桶计数 uint16，取值范围由 Host 证明。TensorSpec、分配与写入的 dtype 保持一致 |

## SIMD Radix 映射

[radix.py](example/sort/radix.py) 实现字节 permutation 和局部 LSD 原语，单核、two-stage 与多核模板分别完成构键及原值/索引恢复，文件对应见 [实现指南](implementation-guide.md)。

- `reg.vhistogram_frequency` 每次返回本块频数，多块需显式相加；不能假定目标寄存器自动累加。
- `reg.vhistogram_accumulate` 计算 inclusive 累计直方图，并接回前一块状态；减去频数得到 exclusive 桶起点。u8 的 `bin=0/1` 对应桶 0..127/128..255。
- 四轮 2-bit 稳定分组用位移、比较、`vgather_reg` 与掩码压缩写入：每轮先调用 `reg.vsqueeze_and_storeunalign_init` 初始化，返回参数传给该轮每个 `reg.vsqueeze_and_storeunalign` 调用，按掩码把寄存器元素压缩写入 UB，轮末调用 `reg.vsqueeze_and_storeunalign_finalize` 结束写入并建立 VST/VLD 依赖。四轮位于同一个 SIMD VF，每块原位重排 byte_order。
- 最后按桶起点、块内排序位置和本块桶前缀计算全局 permutation，`vscatter` 写出后再 gather 键和原索引。填充字节置 255 且不参与直方图计数与散射，稳定排序使其排在同值真实元素之后。

共用 `sort_local_keys` 的字节提取与 key/index 重排也使用 SIMD：`extract_key_digit` 通过 uint32 视图、移位和 DeInterleave 提取字节，`update_keys_and_ids` 用元素索引 UB Gather，64 位键按双字 gather/interleave。连续 32 位单核/two-stage 的构键采用 DMA+SIMD；其他构键、最终恢复及窄类型单核特化仍含 SIMT。具体源码映射见 [toolkit Radix 移植](toolkit-radix-port.md)。

Radix 各路线通过下层接口组合排序能力，未使用原生 Sort/Sort32/MrgSort 高阶封装；UB 归并参考实现 [sort_merge_one_core.py](example/sort/sort_merge_one_core.py) 直接使用 `vbitsort`/`vmrgsort4`。`reg.vselect(x, y, cond_mask=mask)` 是 mask 选择，不能代替有序序列归并。
## 多核前缀与数据通道

统计以 SIMD 频数/累计直方图生成局部桶起点，通过 SIMT 原子求和得到全局桶起点。Scatter 在 UB 内稳定排列后，用 L2 接口读前驱缓存前缀；未发布时回退到已完成的 hist，不等待前驱执行。完整状态协议见 [多核 Kernel](templates/radix-more-core/kernel-template.md#3-无等待-lookback)。

全部连续 dtype 的原值/键及后续轮索引通过 `cb.mem_copy` 搬入 UB，寄存器抽取 digit，SIMT 从 UB 收集本 tile 的 key/id；64 位存储通过字节视图 DMA。低层 strided 保留 SIMT L2 加载。这里记录本例的实际数据通道，不由该选择推导其他 dtype 的 DMA 能力或性能保证。
