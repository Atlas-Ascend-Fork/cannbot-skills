# LayoutTransform 范式 CANNBotDSL 设计约束（design-spec）

> **层级**：DSL 语言适配层。语言中立的场景判定见 [../../patterns.md](../../patterns.md)；能力谓词与 API 白名单见 [capability-mapping.md](capability-mapping.md)；实现写法见 [implementation-guide.md](implementation-guide.md)。

## 1 输入与输出

**输入**：算子公式（spec 语义）、公开 Python 参数、shape / dtype / layout 范围、perm / begin-end-stride / reshape 语义、目标平台事实、当前设计问题。

**输出**：场景判定结论（transpose / broadcast / slice / logical-axis 及其组合）、CopyMode 结论（DMA / NDDMA）、视图组合与坐标映射表、Tiling 结果（ubAxis / ubFactor / totalTiles / perCoreCount）、尾块与 64 位处理方案、最小验证计划；文档文件名与章节组织由调用方指定。

## 2 按主题读取

| 主题 | 文档 |
|------|------|
| 场景判定与模板划分 | [../../generic/scene.md](../../generic/scene.md) |
| 转置模型 | [../../generic/transpose.md](../../generic/transpose.md) |
| 广播模型 | [../../generic/broadcast.md](../../generic/broadcast.md) |
| 切片模型 | [../../generic/slice.md](../../generic/slice.md) |
| 隐藏 reshape | [../../generic/logical-axis.md](../../generic/logical-axis.md) |
| Tiling 算法 | [../../generic/tiling.md](../../generic/tiling.md) |
| 能力真值与 API 白名单 | [capability-mapping.md](capability-mapping.md) |
| DSL 场景写法与尾块 | [implementation-guide.md](implementation-guide.md) |
| 值依赖输入 | [../../../common/value-depend-process.md](../../../common/value-depend-process.md) |
| Host/Kernel 结构、布局尾块、Buffer/RingBuffer | 本仓 `ops/cannbot-dsl-best-practice/references/overall-implementation.md`、`references/patterns/layout-tail.md`、`references/patterns/channel-buffer.md` |

## 3 全局产出约束

设计文档必须是自包含的完整文档：

1. **禁止引用式访问**：不得只写“按 §X.X”或“详见 xxx.md”而省略本算子需要的算法、公式与伪码。
2. **视图组合必须可执行**：每个场景都要写出从输入 shape / perm / begin / stride 到视图构造的完整表达式，并说明该视图的 rank 与 UB 声明 rank 一致。
3. **搬运必须显式**：每个视图之后必须写出对应的 `mem_copy`；转置、广播、尾轴跳读必须写出 `copy_options(engine="nddma")`。
4. **尾块必须自包含**：写清名义 tile、实际 extent、UB 有效域和写回范围，禁止把容量余量写出。
5. **Tiling 必须可追溯**：`ubAxis` / `ubFactor` / `bufferSize` / `totalTiles` / `perCoreCount` 的计算来源与平台参数查询方式逐项写出。
6. **待验证项必须声明**：引用 `CACHE_LINE_BYTES`、`TRANSFER_MAX_BLOCK_BYTES`、64 位 NDDMA 能力，或把超过 5 维的逻辑轴拆成多次 NDDMA 时，按 [capability-mapping.md](capability-mapping.md) §3 写假设与验证义务。

## 4 一致性检查

- [ ] 场景判定只使用 `op.paradigms == LayoutTransform` 的单范式入口；不把多 tensor / 含计算语义的算子强行套入
- [ ] CopyMode 结论与通用层闸门一致；选择 NDDMA 的每个调用都显式写了 `engine="nddma"`
- [ ] 每个视图的坐标映射与输出的坐标映射表逐项一致；`permute` / `expand` / 切片 / `reshape` 没有当作已完成搬运
- [ ] 源、目的 `mem_copy` rank 相同；UB Buffer 的 rank 与视图一致
- [ ] 尾块用 `tile_slice` 的实际 extent + `from_tensor` 收窄 UB 有效域；没有写无效尾行
- [ ] `bufferSize` 同时受 `ONCHIP_TOTAL_BYTES / 2` 与 `TRANSFER_MAX_BLOCK_BYTES` 约束；平台参数经 `get_mem_size` / `get_platform_info` 获取
- [ ] 核数、容量非正或不可用时报告缺项，没有用开发机常数代替
- [ ] Host 未使用 `torch` 设备小算子补算、初始化、复制或转换；输出用 `empty` 类分配
- [ ] 64 位 dtype 按字对别名方案处理，未在 Kernel 内做数值转换
- [ ] 空输出在 Host 早退，未发起 `core_num=0` 或空 task 的非法 launch
- [ ] 仅使用 [capability-mapping.md](capability-mapping.md) §5 白名单内的 API；未使用 0.8.3 未导出的 `permute` / `reinterpret` 函数形式
- [ ] 引用的能力谓词在 [capability-mapping.md](capability-mapping.md) 有真值；待验证项已声明假设与验证义务
