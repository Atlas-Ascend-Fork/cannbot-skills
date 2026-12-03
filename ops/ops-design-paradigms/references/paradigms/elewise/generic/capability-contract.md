# EleWise 能力契约（谓词定义）

> 本文定义 EleWise 范式 generic 层引用的全部能力谓词。各语言真值见对应适配层 `capability-mapping.md`；新增通用算法引用新能力时，先在此补谓词定义，再补各语言适配层真值。

---

## 1 谓词定义表

| 谓词 | 定义 | 影响的通用层文档 |
|------|------|------------------|
| `minCoreSliceBytes` | 单核最小切片数据量（bytes）：每核处理数据量低于该值时开核无收益 | [tiling.md](tiling.md) §2 |
| `coreSliceAlignElems` | 多核切片元素对齐粒度（元素数）：每核基础元素数须对齐到该值整数倍 | [tiling.md](tiling.md) §2 |
| `ubAlignBytes` | UB 处理量对齐粒度（bytes）：单次向量指令处理宽度，`ubFormer` 须对齐到其整数倍 | [tiling.md](tiling.md) §3、§5 |
| `ubCapacityBytes` | UB 可用容量（bytes）：UB 预算的总量输入 | [tiling.md](tiling.md) §3、§5 |
| `maxCoreNum` | 可用核数上限：多核切分的核数上界 | [tiling.md](tiling.md) §2 |

---

## 2 使用示例

- [tiling.md](tiling.md) §2 Step 1：`coreNum = ceil(dim0 * elemBytes / minCoreSliceBytes)`，其中 `minCoreSliceBytes` 不写具体数值，真值由适配层给出。
- [tiling.md](tiling.md) §3 Step 2：`alignFactor = ubAlignBytes / elemBytes`，随 dtype 变化，但 `ubAlignBytes` 本身是平台常量（真值见适配层）。
- `ubCapacityBytes` 与 `maxCoreNum` 属平台参数：任何语言适配层都必须从平台接口获取，不得写死。
