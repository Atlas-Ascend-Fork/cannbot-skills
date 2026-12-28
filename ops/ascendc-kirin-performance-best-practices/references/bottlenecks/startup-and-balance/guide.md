# Startup / Tail 与多核负载均衡瓶颈优化指南

> 瓶颈类别：`startup-and-balance`（启动/尾块开销与多核负载均衡）
> 当前验证状态：`sim_verified`（`dav3113` 已收录实测 Case；已升格手法见 [technique-eliminate_giant_class_escape.md](technique-eliminate_giant_class_escape.md)）
> 机制分化：`dav3003`/`dav3113` 为单核（只关注 startup/tail），核数须通过 `GetCoreNumAic()`/`GetCoreNumAiv()` 动态获取；精确核数查 `npu-arch`，跨代边界见 [architecture-scope.md](../../common/architecture-scope.md)。

## 1. 症状与判据

- **指标特征**：小 shape 场景总耗时短但有效计算占比极低；多核场景下各核耗时差异大，长尾核拖慢整体完成时间。
- **流水线现象**：Kernel 头部存在长段初始化/查表/tiling 解包空档；尾部仅个别核或极小尾块在跑，其余核已提前结束。
- **诊断判据**：`vec_busy` 已低于基线而 `total_cycles` 超线、首事件前烧 >2k cyc ⇒ 属上下文逃逸型启动税，见 §2 手法；若全核全程都在等标量指令下发而非仅头尾异常，转查 [scalar](../scalar/guide.md)。

## 2. 已升格优化手法

| 根因类别 | 典型触发场景 | 优化方向 | 适用代际 | 验证级别 | 文档 |
|---------|------------|---------|---------|---------|------|
| 巨型类/引用上下文逃逸阻断 SROA | 类封装内核含数组成员或 `LocalTensor` 句柄 + `noinline` 成员函数；多路径全部内联进单个 `__global__` 巨入口；`vec_busy` 低于基线而总耗时超线的短/中核 | 拆 <128B 纯标量 Ctx + 平坦自由函数（Tensor/数组局部化）+ 流式零栈数组 + O(1) 闭式计划 + 顶层瘦分派标量按值传 `noinline` 子核 | `dav3003`/`dav3113` | `sim_verified`（`dav3113`） | [technique](technique-eliminate_giant_class_escape.md) |
