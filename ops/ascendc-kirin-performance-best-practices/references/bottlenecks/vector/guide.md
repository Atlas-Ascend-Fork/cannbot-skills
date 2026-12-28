# Vector 计算与执行效率瓶颈优化指南

> 瓶颈类别：`vector`（Vector 计算与执行效率）
> 当前验证状态：`skeleton`（硬件约束引用 `npu-arch`，实测优化手法待沉淀）
> 机制分化：全系为 SIMD-Regbase（无 SIMT），`dav3003`/`dav3113` 向量宽度 **128 B**；具体参数查 `npu-arch`，跨代边界见 [architecture-scope.md](../../common/architecture-scope.md)。

## 1. 症状与判据

- **指标特征**：Vector 流水占比高，或 Vector 执行效率（IPC）/ 有效计算占比偏低、大量时间消耗在 UB 读写与辅助指令上。
- **流水线现象**：Vector 持续占满，MTE2/MTE3 大部分时间已被计算掩盖。
- **优先排除**：若空档等待占大头而非 Vector 自身占满，先转查 [sync](../sync/guide.md) 或 [mte2](../mte2/guide.md)；若伴随标量发射满或指令下发碎片化，先转查 [scalar](../scalar/guide.md)。

## 2. 已升格优化手法

| 根因类别 | 典型触发场景 | 优化方向 | 适用代际 | 验证级别 | 文档 |
|---------|------------|---------|---------|---------|------|
| — | — | 待实测沉淀 | — | — | — |
