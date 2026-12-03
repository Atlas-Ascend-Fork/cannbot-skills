# base 模板 Tiling（AscendC）

> EleWise 单模板 `base` 的 AscendC 切分落地。算法定义源：[generic/tiling.md](../../../../generic/tiling.md)（本文不重复推导，只写本地化差异与实体）；能力真值见 [../../capability-mapping.md](../../capability-mapping.md)。

## 1 片上存储切分

UB 切分：确保 UB 处理量是 256B（`ALIGN_256`）的整数倍。

```cpp
// Step 1: 计算 UB 能容纳的最大元素数
bufferBytesPerElement = bufferNum * elemBytes;   // 同 dtype；升精度见 §5，混合 dtype 见 §4
maxElemNum = ubSize / bufferBytesPerElement;

// Step 2: 按 256B 对齐（同 dtype：alignFactor = ALIGN_256 / elemBytes，如 FP32 = 64 元素）
alignFactor = ALIGN_256 / elemBytes;
ubFormer = (maxElemNum / alignFactor) * alignFactor;

// Step 3: 计算循环次数
ubLoopOfFormerBlock = (blockFormer + ubFormer - 1) / ubFormer;
ubTailOfFormerBlock = blockFormer - (ubLoopOfFormerBlock - 1) * ubFormer;
```

同 dtype 时对齐按输入 dtype 的 `alignFactor` 计算（升精度分支亦然，见 §5）；混合 dtype 时按各 tensor 的 dtype 分别对齐并取公共元素粒度，见 §4。

## 2 多核切分

```cpp
// Step 1: 计算规划核数（目标为每个核至少处理 4KB 数据）
// 注意：MIN_CORE_SLICE_BYTES 和 elemBytes 统一使用 bytes
coreNum = (dim0 * elemBytes + MIN_CORE_SLICE_BYTES - 1) /
           MIN_CORE_SLICE_BYTES;
coreNum = min(coreNum, availableCoreNum);

// Step 2: 每个 block 的基础元素数，对齐到 512 元素（ELEM_ALIGN_FACTOR）
blockFormer = ((dim0 + coreNum - 1) / coreNum + ELEM_ALIGN_FACTOR - 1) /
               ELEM_ALIGN_FACTOR * ELEM_ALIGN_FACTOR;

// Step 3: 计算 block 数量并确定实际发起核数
blockNum = (dim0 + blockFormer - 1) / blockFormer;
usedCoreNum = blockNum;
```

非空输入下，Host 按 `usedCoreNum = blockNum` 发起，每个启动核对应一个有效 block；`coreNum` 仅用于规划 `blockFormer`，不作为发起核数。

经验约束（真值见 [capability-mapping.md](../../capability-mapping.md)）：

| 经验 | 说明 | 代码模式 |
|------|------|----------|
| 最小粒度 | 每个核至少 4KB 数据，否则不值得开核 | `MIN_CORE_SLICE_BYTES = 4096` |
| 多核对齐 | 元素数对齐到 512 的倍数 | `blockFormer = (原始值 + 511) / 512 * 512` |
| 跨核偏移 | 当前核 GM 偏移 = `blockFormer * blockIdx` | `CalcBlockOffset()`（见 [kernel.md](kernel.md) §3） |

## 3 切分策略微调

不涉及。当前为单一切分策略（先多核、后 UB），无微调项。

## 4 整体切分伪码

> UB 预算参数由调用方按 dtype 组合准备，`ComputeTiling` 只消费这两个独立参数，避免用单一 `elemBytes` 同时表达总 Buffer 字节和对齐粒度：
>
> ```cpp
> constexpr int64_t ALIGN_256 = 256;
>
> // 同 dtype（K=0 为原 dtype 直算；K>0 为升精度，定义见 §5.1）
> bufferBytesPerElement = bufferNum * elemBytes + K * sizeof(float);
> alignFactor = ALIGN_256 / elemBytes;
>
> // 混合 dtype：按实际存活 Buffer 逐 tensor 求和并取公共对齐元素数
> bufferBytesPerElement = Σ_i(bufferNum_i * sizeof(dtype_i)) + K * sizeof(float);
> alignFactor = max_i(ALIGN_256 / sizeof(dtype_i));  // 1/2/4/8B dtype
> ```
>
> 混合 dtype 的完整定义见 [generic/tiling.md](../../../../generic/tiling.md) §3。调用方须先校验 `bufferNum > 0`、`K >= 0` 等参数。

```cpp
bool ComputeTiling(int64_t dim0, int64_t elemBytes, int64_t ubSize,
                   int64_t bufferBytesPerElement, int64_t alignFactor,
                   int64_t availableCoreNum, TilingData& tiling) {
    tiling = {};
    if (dim0 < 0 || availableCoreNum <= 0 || elemBytes <= 0 ||
        bufferBytesPerElement <= 0 || alignFactor <= 0) {
        return false;
    }
    if (dim0 == 0) {
        // 全字段保持 0；Host 按 1 核发起，Kernel 入口直接返回。
        return true;
    }

    // 常量
    constexpr int64_t MIN_CORE_SLICE_BYTES = 4096;   // 单核最小切片数据量：4KB，单位 bytes
    constexpr int64_t ELEM_ALIGN_FACTOR = 512;       // 多核切分元素对齐因子

    // 1. 多核切分（elemBytes 只用于 4KB 阈值的字节换算）
    tiling.coreNum = (dim0 * elemBytes + MIN_CORE_SLICE_BYTES - 1) / MIN_CORE_SLICE_BYTES;
    tiling.coreNum = std::min(tiling.coreNum, availableCoreNum);

    tiling.blockFormer = ((dim0 + tiling.coreNum - 1) / tiling.coreNum + ELEM_ALIGN_FACTOR - 1) / ELEM_ALIGN_FACTOR * ELEM_ALIGN_FACTOR;
    tiling.blockNum = (dim0 + tiling.blockFormer - 1) / tiling.blockFormer;
    // Host 按 usedCoreNum = tiling.blockNum 发起；tiling.coreNum 仅用于规划 blockFormer。

    // 2. UB 切分（预算参数已由调用方按 dtype 组合准备）
    int64_t maxElemNum = ubSize / bufferBytesPerElement;
    tiling.ubFormer = (maxElemNum / alignFactor) * alignFactor;
    if (tiling.ubFormer <= 0) {
        return false;
    }

    // 3. 循环次数
    tiling.ubLoopOfFormerBlock = (tiling.blockFormer + tiling.ubFormer - 1) / tiling.ubFormer;
    tiling.ubTailOfFormerBlock = tiling.blockFormer - (tiling.ubLoopOfFormerBlock - 1) * tiling.ubFormer;

    int64_t blockTail = dim0 - (tiling.blockNum - 1) * tiling.blockFormer;
    tiling.ubLoopOfTailBlock = (blockTail + tiling.ubFormer - 1) / tiling.ubFormer;
    tiling.ubTailOfTailBlock = blockTail - (tiling.ubLoopOfTailBlock - 1) * tiling.ubFormer;

    tiling.dim0 = dim0;
    return true;
}
```

> `ubSize` / `availableCoreNum` 为平台参数，调用方必须从平台接口获取后传入，禁止写死。

## 5 切分后处理

### 5.1 片上存储大小计算

| 分支 | 总 UB 占用 |
|---|--------------|
| 原 dtype 直算 | `bufferNum * ubFormer * elemBytes` |
| 升精度分支 | `bufferNum * ubFormer * elemBytes + K * ubFormer * sizeof(float)` |

K 为 FP32 中间 Buffer 份数，由 Compute 阶段选用的 API 是否支持 dst/src 别名决定，回填后计入 `bufferBytesPerElement`，并代入 §1 与 §4。混合 dtype 时，将 `bufferNum * ubFormer * elemBytes` 替换为 `ubFormer * Σ_i(bufferNum_i * sizeof(dtype_i))`；每元素预算与对齐粒度分别计算，不得复用单一 `elemBytes`。

### 5.2 Workspace 分配

不涉及。

### 5.3 TilingKey 设置

不涉及。直算/升精度按 [../../../../generic/scene.md](../../../../generic/scene.md) 在编译期确定，不经 TilingKey。

### 5.4 TilingData 设置

按 §4 伪码回填 `TilingData` 全部 9 个字段（字段定义与对应关系见 [../../overview.md](../../overview.md) §4）。升精度分支不新增 TilingData 字段。

### 5.5 ScheduleMode 设置

不涉及。

---

## 附：升精度分支的 bufferBytesPerElement 调整

```cpp
// 同 dtype 原直算分支
bufferBytesPerElement = bufferNum * elemBytes;

// 同 dtype 升精度分支：bufferNum 份半精度 + K 份 FP32
bufferBytesPerElement = bufferNum * elemBytes + K * sizeof(float);

maxElemNum = ubSize / bufferBytesPerElement;
alignFactor = ALIGN_256 / elemBytes;       // 同 dtype：对齐按输入 dtype
ubFormer = (maxElemNum / alignFactor) * alignFactor;
```

混合 dtype 时，`bufferBytesPerElement` 按 §4 的逐 tensor 求和计算，`alignFactor` 取各 dtype 对齐元素数的最大值，禁止把总字节数当作 `elemBytes`。
