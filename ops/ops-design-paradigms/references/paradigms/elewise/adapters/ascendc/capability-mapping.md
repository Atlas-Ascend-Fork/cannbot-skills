# EleWise AscendC 能力映射

> 本文为 [generic/capability-contract.md](../../generic/capability-contract.md) 的谓词提供 AscendC 真值。平台参数必须从接口获取，禁止写死（范式规范 §5.5.6）。

---

## 1 谓词真值表

| 谓词 | AscendC 真值 | 常量/接口 | 说明 |
|------|--------------|-----------|------|
| `minCoreSliceBytes` | 4096 bytes（4KB） | `MIN_CORE_SLICE_BYTES = 4096`（单位 bytes） | 每核数据量低于 4KB 不值得开核 |
| `coreSliceAlignElems` | 512 元素 | `ELEM_ALIGN_FACTOR = 512` | 多核切分元素对齐因子 |
| `ubAlignBytes` | 256 bytes | `ALIGN_256 = 256`；对齐因子 `alignFactor = ubAlignBytes / elemBytes`（如 FP32 时 `alignFactor = 256 / 4 = 64` 元素） | UB 按 256B 对齐确保 Vector 指令效率 |
| `ubCapacityBytes` | 运行期平台接口获取，结果需校验非零 | `uint64_t ubSize = 0; ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);` | UB 预算总量输入；不得写死 |
| `maxCoreNum` | 运行期平台接口获取，结果需校验非零 | `availableCoreNum = ascendcPlatform.GetCoreNumAiv();` | 多核切分核数上界；不得写死 |

---

## 2 待验证项

无（当前范式引用的谓词均有确定真值；`ubCapacityBytes` / `maxCoreNum` 分别通过 §1 的 `GetCoreMemSize(CoreMemType::UB, ubSize)` / `GetCoreNumAiv()` 在运行期获取，使用方不得写死或改用其他来源）。
