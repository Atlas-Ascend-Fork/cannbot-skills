# AscendC 适配层总览

> **层级**：AscendC 语言适配层（adapters/ascendc/）。承载本范式的 TilingKey / TilingData 具体编码与分发表、模板分类摘要。通用层模型见 [../../generic/tiling.md](../../generic/tiling.md) §9/§10 与 [../../generic/scene.md](../../generic/scene.md) §1.6；能力真值见 [capability-mapping.md](capability-mapping.md)。

## 1 范式术语

与语言相关的术语（通用层已定义的 ubAxis / ubFactor / 主块 / 尾块等不重复）：

| 术语 | 含义 |
|------|------|
| CopyMode | CopyIn 策略位：DMA（DataCopyPad）/ NDDMA（`DataCopy<T, dim>`） |
| ubAxesInBlock | UB block 内需要处理的物理轴数量 = `合轴后 rank − ubAxis` |
| ASCENDC_TPL_SEL_PARAM | 入口函数中 TilingKey → kernel 模板的分发机制 |

## 2 模板分类摘要

定义源在 [../../generic/scene.md](../../generic/scene.md) §2；AscendC 侧按模板选择键分发到 `templates/{T}/`：

| 模板 | 场景 | 场景模型 | AscendC 落地 |
|------|------|---------|-------------|
| transpose | 转置（DMA / NDDMA 两路） | [../../generic/transpose.md](../../generic/transpose.md) | [templates/transpose/kernel.md](templates/transpose/kernel.md) |
| broadcast | 复制 / 广播 | [../../generic/broadcast.md](../../generic/broadcast.md) | [templates/broadcast/kernel.md](templates/broadcast/kernel.md) |
| slice | 切片（连续 / 跳读） | [../../generic/slice.md](../../generic/slice.md) | [templates/slice/kernel.md](templates/slice/kernel.md) |
| logical-axis | 隐藏 reshape | [../../generic/logical-axis.md](../../generic/logical-axis.md) | DMA 参数换算见 [datacopy-pad.md](datacopy-pad.md)，建模见通用层 |

## 3 TilingKey

### 3.1 TilingKey 定义

TilingKey = `合轴后 rank − ubAxis`，表示 UB block 内包含几个物理轴（切分轴 + 内层轴），kernel 按此值分发到不同模板：

| ubAxis | rank=4 时的 TilingKey | UB 内含物理轴 |
|--------|----------------------|-------------|
| 3 | 1 | o3 |
| 2 | 2 | o2 + o3 |
| 1 | 3 | o1 + o2 + o3 |
| 0 | 4 | o0 + o1 + o2 + o3 |

多 CopyIn 策略时，前加 `copyMode` 位：

| 层 | 何时出现 | 取值 |
|----|---------|------|
| `copyMode` | CopyIn 策略 ≥ 2 种 | `COPY_MODE_DMA` / `COPY_MODE_NDDMA` |
| `ubAxesInBlock` | 固定 | `mergedRank − ubAxis`，范围 `[1, mergedRank]` |

约束（[interface-conventions.md](interface-conventions.md)）：严禁 `TILING_KEY_IS`，必须用 `ASCENDC_TPL_ARGS_DECL` 模板编程；严禁 TilingKey 包含 dtype / format；各字段含义必须有完整注释。

### 3.2 TilingKey 实际分发表

1. **数清 CopyIn 策略数量**：遍历 [../../generic/scene.md](../../generic/scene.md) §2.2 闸门，列出本算子命中哪些路径。每个路径组合 = 一种 CopyIn 策略 = 一个 TilingKey。漏数 → kernel 运行时不分发。
2. 同一算子不同参数可能命中不同分支 → TilingFunc 必须为**每个策略**产出独立 TilingKey，禁止多个 CopyIn 策略共享同一 TilingKey。
3. `TilingFunc` 末尾必须调用 `SetTilingKey()`，否则运行时分发不到正确模板。

## 4 TilingData

### 4.1 TilingData 定义

C++ POD 结构体（禁止宏 DSL，见 [interface-conventions.md](interface-conventions.md) §3.1）。公共字段对应 [../../generic/tiling.md](../../generic/tiling.md) §9：

```cpp
struct XxxTilingData {
    uint8_t  rank;                  // 合轴后的实际轴个数
    int64_t  inShape[AXIS_COUNT];
    int64_t  outShape[AXIS_COUNT];
    uint64_t totalCount;
    uint64_t perCoreCount;
    uint8_t  ubAxis;
    uint32_t ubFactor;
    uint32_t bufferSize;            // 单块字节数，不含 ping-pong
    // 算子特有字段（perm、strides、paddings、block_size 等）
};
```

### 4.2 TilingData 实际对应关系

| 通用层字段 | AscendC 落点 | 填写义务 |
|-----------|-------------|---------|
| rank / inShape / outShape | 合轴后取值（[../../generic/tiling.md](../../generic/tiling.md) §3） | TilingFunc 内填充 |
| totalCount / perCoreCount | 多核切分（[../../generic/tiling.md](../../generic/tiling.md) §7） | 配套 `SetBlockDim(realCoreNum)` |
| ubAxis / ubFactor | §6 遍历最优 | 与 TilingKey 的 `ubAxesInBlock` 一致 |
| bufferSize | §5 Buffer 预算 | `min(ubSize / 2, 64KB)` |
| 路径追加字段 | DMA / NDDMA 无追加；双切分（预留）加 `ubAxisIn` / `ubFactorIn` | 随路径补充 |

填写收尾顺序：`SetBlockDim(realCoreNum)` → 填 TilingData → `SetTilingKey()` → `ASCENDC_TPL_SEL_PARAM` 分发（入口函数形态见 [kernel-fundamentals.md](kernel-fundamentals.md) §3.3）。
