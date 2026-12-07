# Quantization 通用层能力谓词契约

> 本文件定义量化通用知识层（generic/）引用的语言/硬件能力谓词。通用层文档对平台能力的依赖一律以本文件的谓词表达；各语言适配层的 `capability-mapping.md` 为谓词提供真值与获取方式（ascendc 见 [../adapters/ascendc/capability-mapping.md](../adapters/ascendc/capability-mapping.md)）。

## 谓词定义表

| 谓词 | 含义 | 影响的通用层文档 |
|------|------|------------------|
| `vl-fp32` | 向量寄存器按 fp32 计的单次处理宽度（lane 数）；VF 内分块循环与尾段 mask 裁剪的粒度 | quant-splitting.md（UB tile `baseLen` 对齐粒度） |
| `cacheline` | 平台 cache line 大小（字节）；切核块粒度与 UB 行对齐的基准 | quant-splitting.md（cacheLine 块切核、floorAlign/ceilAlign） |
| `ub-block` | UB 访问块大小（字节）；搬运对齐、32B 对齐约束与 NDDMA 降级判据的基准 | quant-splitting.md（PC_NDDMA 降级按字节判据、PH dim2 切核准入） |
| `ub-capacity` | 平台 UB 总容量（字节）；UB 预算字节模型的总量约束 | quant-splitting.md（maxBase/maxN 推导） |
| `core-num` | 平台可用核数上限；多核切分的最大并行度 | quant-splitting.md（切核公式） |
| `atomic-dtype` | 原子写（AtomicAdd/AtomicMax/AtomicMin）支持的 dtype 集合 | multi-core 原子归约相关结论 |
| `fp8-overflow-ctrl` | 输出为 float8/hifloat8 时需关闭浮点溢出饱和寄存器的平台行为 | quant-model.md（fp8 输出语义）、适配层 kernel 落地 |

## 使用示例

- quant-splitting.md 中 `tileAlign = max(cachelineElems, vl-fp32)` 表达为：UB tile `baseLen` 按 `max(cacheline, vl-fp32)` 向下对齐，保证 VF 整寄存器加载不越出 tile；每核 `blockFactor` 仍按 `cacheline` 对齐。
- quant-splitting.md 中 `尾轴 × sizeof(x) < 32B 降级 PC_NDDMA` 表达为：量化轴总字节数小于 1 个 `ub-block` 时，跨距搬运效率差，切换 NDDMA 多 loop 搬运模板。
- 各谓词真值随平台不同而不同；通用层只使用谓词名，不写死数值。
