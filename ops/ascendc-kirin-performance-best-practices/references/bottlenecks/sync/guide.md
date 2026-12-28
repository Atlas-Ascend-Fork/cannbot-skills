# Sync 流水同步与空档瓶颈优化指南

> 瓶颈类别：`sync`（流水线同步与空档气泡）
> 当前验证状态：`skeleton`（硬件约束引用 `npu-arch`，实测优化手法待沉淀）
> 全系为耦合核心架构（非云端 1:2 CV 分离）；核数与片上容量查 `npu-arch`，跨代边界见 [architecture-scope.md](../../common/architecture-scope.md)。

## 1. 症状与判据

- **指标特征**：流水线空档占比高，各主单元利用率均偏低但总耗时很长。
- **流水线现象**：MTE2 → Vector/Cube → MTE3 呈明显阶梯状串行，存在大量 `SetFlag`/`WaitFlag` 等待或全局 `PipeBarrier<PIPE_ALL>`。
- **优先排除**：若因 UB 放不下双缓冲而被迫单缓冲串行，联动排查 [memory-capacity](../memory-capacity/guide.md)；若空闲集中在核启动或最后尾核，转查 [startup-and-balance](../startup-and-balance/guide.md)。

## 2. 已升格优化手法

| 根因类别 | 典型触发场景 | 优化方向 | 适用代际 | 验证级别 | 文档 |
|---------|------------|---------|---------|---------|------|
| — | — | 待实测沉淀 | — | — | — |
