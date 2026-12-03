# EleWise AscendC 适配层概览

> 依据 [generic/scene.md](../../generic/scene.md) 的模板分类给出 AscendC 侧的 TilingKey / TilingData 具体形态。

## 1 范式术语

- **block**：多核切分产生的分块（`blockFormer` / `blockNum` 定义见 [generic/tiling.md](../../generic/tiling.md) §2）；非空输入下一核处理一个 block，首 block 为 `blockNum` 中除最后一块外的各块，尾 block 为最后一块。
- **核索引**：`GetBlockIdx()`，取值 `[0, blockNum)`；Host 按 `usedCoreNum = blockNum` 发起，规划核数 `coreNum` 不作为发起核数；跨核 GM 偏移按 `blockFormer * GetBlockIdx()` 计算（见 [templates/base/kernel.md](templates/base/kernel.md) §3）。

## 2 模板分类摘要

单一 `base` 模板（1D 展平线性切分）；直算/升精度按 [generic/scene.md](../../generic/scene.md) 在编译期确定，不新增 TilingKey/TilingData 字段，切分差异仅为 `bufferBytesPerElement`。

## 3 TilingKey

### 3.1 TilingKey 定义

不涉及。分支按 [generic/scene.md](../../generic/scene.md) 在编译期确定，不经 TilingKey；**TilingKey 不包含 dtype / format**，dtype 由 `DTYPE_<INPUT_NAME>` 注入，format 由运行时决定。

### 3.2 TilingKey 实际分发表

不涉及。

## 4 TilingData

### 4.1 TilingData 定义

```cpp
struct TilingData {
    int64_t dim0;           // 元素总数量
    int64_t coreNum;        // 规划核数，仅用于计算 blockFormer，不作为发起核数
    int64_t blockFormer;    // 每个 block 的基础数据量
    int64_t blockNum;       // block 数量；非空输入下作为实际发起核数
    int64_t ubFormer;       // UB 基础大小
    int64_t ubLoopOfFormerBlock;
    int64_t ubTailOfFormerBlock;
    int64_t ubLoopOfTailBlock;
    int64_t ubTailOfTailBlock;
};
```

### 4.2 TilingData 实际对应关系

| 字段 | host 计算来源 | kernel 侧消费 |
|------|--------------|---------------|
| `dim0` | 所有维度相乘 | 不直接消费；仅 Host 在 `ComputeTiling` 中用于推算 `blockTail` 并折算为 `ubLoopOfTailBlock` / `ubTailOfTailBlock`（见 [templates/base/tiling.md](templates/base/tiling.md) §4） |
| `coreNum` | `min(ceil(dim0*elemBytes/MIN_CORE_SLICE_BYTES), availableCoreNum)` | 不直接消费；仅用于 Host 规划 `blockFormer`，不作为发起核数 |
| `blockFormer` | 多核切分（[templates/base/tiling.md](templates/base/tiling.md) §2） | 核偏移、首/尾 block 数据量计算 |
| `blockNum` | `ceil(dim0/blockFormer)` | Host 按 `usedCoreNum=blockNum` 发起；Kernel 用于核索引范围及尾 block 判定 |
| `ubFormer` | UB 切分（[templates/base/tiling.md](templates/base/tiling.md) §1） | 单次 UB 块元素数 |
| `ubLoopOfFormerBlock` / `ubTailOfFormerBlock` | 首 block 循环次数/尾部 | 非 last block 的消费循环 |
| `ubLoopOfTailBlock` / `ubTailOfTailBlock` | 尾 block 循环次数/尾部 | last block 的消费循环 |
