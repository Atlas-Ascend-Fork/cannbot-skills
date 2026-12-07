# AscendC 能力谓词真值表

> **层级**：AscendC 语言适配层（adapters/ascendc/）。谓词定义见 [../../generic/capability-contract.md](../../generic/capability-contract.md)，本文给出 AscendC 平台的真值与 API 实体对照。平台参数必须从接口获取，禁止写死。

## 1 平台参数获取接口

```cpp
uint64_t ubSize        = platform.GetUbSize();
uint32_t coreNum       = platform.GetCoreNum();
uint32_t ubBlockSize   = platform.GetUbBlockSize();   // UB_BLOCK_BYTES，32 字节
uint32_t cacheLineSize = platform.GetCacheLineSize();
```

## 2 谓词真值表

| 谓词 | 真值 | AscendC 实体 | 说明 |
|------|------|-------------|------|
| `ONCHIP_TOTAL_BYTES` | 运行时查询 | `platform.GetUbSize()` | UB 总字节 |
| `TRANSFER_MAX_BLOCK_BYTES` | **64KB** | bufferSize 上限项 | `bufferSize = min(ubSize / 2, 64KB)`（[../../generic/tiling.md](../../generic/tiling.md) §5） |
| `CACHE_LINE_BYTES` | 运行时查询 | `platform.GetCacheLineSize()` | startAxis 定位与最小切分因子 |
| `ALIGN_GRANULARITY` | **32B** | `UB_BLOCK_BYTES`（`platform.GetUbBlockSize()`） | UB 侧步距/占用的对齐粒度 |
| `TRANSFER_STACK_LEVELS` | **4 层** | DataCopyPad 栈式四层：blockLen → blockCount → loop1 → loop2 | 硬件固定，不随切分变化；超出用 for 循环驱动 |
| `TRANSFER_MAX_DIMS` | **5 维** | `NdDmaLoopInfo<dim>`，`dim ∈ [1, 5]` | 硬件固定；超出用 for 循环驱动多次 NDDMA |
| `CAP_BLOCK_GAP_TRANSFER` | **true** | DataCopyPad 连续块 + srcStride/dstStride 间隙参数，配合 `SetLoopModePara` 两层硬件循环 | DMA 路径可用性 |
| `CAP_MULTIDIM_TRANSFER` | **true** | `DataCopy<T, dim, config>` 多维模板重载（NdDmaLoopInfo 多维 stride） | NDDMA 路径可用性 |
| `CAP_ZERO_STRIDE_REREAD` | **true** | `loopSrcStride = 0` 源原地重读 | 广播随路回退重读 |
| `MULTIDIM_TRANSFER_DIRECTION` | **仅 GM → UB（CopyIn）** | `DataCopy<T, dim>` 数据通路 GM → VECIN；CopyOut 不支持，仍走 DataCopyPad | CopyOut 统一块搬运的依据 |

## 3 待验证项

无。上表真值均有对应接口文档支撑（[nddma.md](nddma.md)、[datacopy-pad.md](datacopy-pad.md)）；平台相关的量（ubSize / coreNum / cacheLineSize）以运行时查询为准，不预设数值。

## 4 谓词使用示例

通用层闸门判定（[../../generic/scene.md](../../generic/scene.md) §2.2）引用 `CAP_BLOCK_GAP_TRANSFER` / `CAP_MULTIDIM_TRANSFER`；在 AscendC 下二者均为 true，DMA 与 NDDMA 闸门按参数形态判定，无能力缺口。若其他语言适配层某谓词为 false，按 [../../generic/capability-contract.md](../../generic/capability-contract.md) §1 冲突处理规则标注设计影响，不默认换路。
