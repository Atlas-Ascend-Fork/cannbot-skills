# Cube / MTE1 矩阵计算瓶颈优化指南

> 瓶颈类别：`cube`（Cube 矩阵计算与 MTE1 片上搬运）
> 当前验证状态：`skeleton`（硬件约束以 `npu-arch/references/npu-hardware-params.md` 为准，实测优化手法待沉淀）
> 机制分化：`dav3003`/`dav3113` 有 L0A/L0B/L0C（Cube 16×16×16）；具体容量查 `npu-arch/references/npu-hardware-params.md`，跨代边界见 [architecture-scope.md](../../common/architecture-scope.md)。

## 1. 症状与判据

- **指标特征**：Cube 或 MTE1 流水占比高，矩阵/卷积/Attention 主体受限于片上矩阵数据流或分块利用率。
- **流水线现象**：Cube 利用率低且夹杂 MTE1/L1 等待，或 M/N/K 分块与硬件基本块不匹配导致大量无效填充计算。
- **优先排除**：若 GM→L1 读入拉满导致 Cube 饿死，先转查 [mte2](../mte2/guide.md)；若瓶颈在 Cube 结果写回或随路后处理，转查 [fixpipe](../fixpipe/guide.md)；若 AICore 内 Cube 与 Vector 交替等待，联动排查 [sync](../sync/guide.md)。

## 2. 已升格优化手法

| 根因类别 | 典型触发场景 | 优化方向 | 适用代际 | 验证级别 | 文档 |
|---------|------------|---------|---------|---------|------|
| — | — | 待实测沉淀 | — | — | — |
