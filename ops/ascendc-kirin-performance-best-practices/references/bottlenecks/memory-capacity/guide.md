# 片上容量与 Tiling 预算瓶颈优化指南

> 瓶颈类别：`memory-capacity`（片上 UB / L1 / L0 容量受限与 Tiling 预算）
> 当前验证状态：`skeleton`（硬件约束引用 `npu-arch`，实测优化手法待沉淀）
> 片上各级容量有限且全系无 L2 兜底，Tiling 须通过 `PlatformAscendC::GetCoreMemSize(...)` 动态计算；各代际精确容量查 `npu-arch`，跨代边界见 [architecture-scope.md](../../common/architecture-scope.md)。

## 1. 症状与判据

- **指标与代码特征**：通常表现为次生瓶颈（`mte2` 次数暴增、`scalar` 循环开销变大、`sync` 无法开双缓冲、或被迫引入 GM workspace），根因在于单 tile 所需片上缓冲逼近或超过 Kirin 小容量上限。
- **触发信号**：Tiling 算出的单块极小、临时 buffer（`TBuf`）占比过高、无法开启 `BUFFER_NUM=2`、或编译/运行期出现片上内存不足告警。
- **联动分册**：释放片上缓冲空间后，通常直接缓解 [mte2](../mte2/guide.md)、[scalar](../scalar/guide.md) 与 [sync](../sync/guide.md)。

## 2. 已升格优化手法

| 根因类别 | 典型触发场景 | 优化方向 | 适用代际 | 验证级别 | 文档 |
|---------|------------|---------|---------|---------|------|
| — | — | 待实测沉淀 | — | — | — |
