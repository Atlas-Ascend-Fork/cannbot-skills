# Scalar 发射与标量阻塞瓶颈优化指南

> 瓶颈类别：`scalar`（标量编排与指令下发阻塞）
> 当前验证状态：`sim_verified`（`dav3113` 已收录实测 Case；已升格手法见 [technique-eliminate_scalar_setvalue_reorder.md](technique-eliminate_scalar_setvalue_reorder.md)）
> 各代际向量宽度与核数差异（参数查 `npu-arch`，跨代边界见 [architecture-scope.md](../../common/architecture-scope.md)）会影响循环次数与索引计算开销；跨代复用时须按目标代际硬件参数重新确认。

## 1. 症状与判据

- **指标特征**：标量流水占比高、标量发射阻塞频繁或下发队列满，计算与搬运单元因等待标量下发而出现空档。
- **流水线现象**：SCALAR 轨道持续密集，Vector/MTE 指令下发碎片化、单次处理粒度过小。
- **优先排除**：若因单次 tile 太小导致外层循环次数暴增，联动检查 [memory-capacity](../memory-capacity/guide.md)；若标量仅在 kernel 开头集中耗时，转查 [startup-and-balance](../startup-and-balance/guide.md)。

## 2. 已升格优化手法

| 根因类别 | 典型触发场景 | 优化方向 | 适用代际 | 验证级别 | 文档 |
|---------|------------|---------|---------|---------|------|
| 逐元素 SetValue/GetValue 字节级重排 | 建表、layout/对齐 staging 用标量逐元素搬字节（每 tile 数百次，累积吃满 SCALAR） | 首选改 Tiling 让重排不发生（`tileS=S ⇒ sTiles=1` 整块线性搬）；否则用 `DeInterleave`/向量整块搬替代 | `dav3003`/`dav3113` | `sim_verified`（`dav3113`） | [technique](technique-eliminate_scalar_setvalue_reorder.md) |
