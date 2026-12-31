# Group 模板 DSL Tiling

> **层级**：CANNBotDSL 语言适配层模板文档。语言中立算法见 [通用切分算法](../../../../generic/splitting.md) §4 与 [通用同步模型](../../../../generic/sync-model.md) §5；DSL 场景组织见 [../../scenarios.md](../../scenarios.md) §3，切分参数见 [../../tiling-preprocess.md](../../tiling-preprocess.md) §6。

## 1 片上存储切分

- Phase 1：每个 (aChunk, rGroup) 的 R 片按 VL chunk 搬入，partial 写入片上暂存后转 GM workspace
- Phase 2：读 workspace 的 `rGroupCnt` 行做二次归约；UB 中 partial Buffer 的字节行跨步按目标 UB 加载/存储要求对齐
- UB 预算与 Base 相同，但需额外计入 workspace 读取暂存

## 2 多核切分

- 触发判定沿用通用层 `aOuter ≤ maxCores/2` 且 `rOuter > 1`
- `totalOuter = aOuter × rOuter`；`perCoreNum = CeilDiv(totalOuter, maxCores)`；`numBlocks = CeilDiv(totalOuter, perCoreNum)`
- 向上对齐后的块数若超过有效 `maxCores` 就改为向下对齐，得到 `aOuter` 的整数倍。`usedCoreNum = numBlocks`，`rGroupCnt = numBlocks / aOuter`
- DSL 无 2D 调度：kernel 内 `aGroup = block // rGroupCnt`、`rGroup = block % rGroupCnt`
- 跨核栅栏要求本次启动的全部 block 执行 `all_vec_to_vec` 通知与等待。`maxCores` 取实际 launch stream 上 `get_platform_info(stream=stream).vector_core_num`，先检查平台可用、配额大于零并保证 `block_dim ≤ maxCores`

## 3 切分策略微调

- 每组 ≥ 1 个 R chunk，禁止空组；R 方向大小核式分配
- workspace 由普通 Python 入口分配。每个 `(rGroup, aIndex)` 单元有唯一写入者，完整覆盖时可直接使用 `torch.empty`
- Phase 1 的片上同步在栅栏前消费完；Phase 2 读取前必须经过全核栅栏

## 4 整体切分伪码

```text
普通 Python 入口:
  按 UB 预算切分 A，记录每个 aGroup 对应的有效 A 元素
  将 rOuter 个 R chunk 用商和余数均分给 rGroupCnt 个组
  按 Phase 2 的 UB 预算选择 aUbFactorP2，计算 tilesP2 = CeilDiv(aTotal, aUbFactorP2)
  ws = torch.empty((rGroupCnt, aTotal), dtype=compute_dtype, device=x.device)
  由 @host 启动 numBlocks 个 block，传入输入、输出、workspace
kernel(blockIdx):
  aGroup, rGroup = divmod(blockIdx, rGroupCnt)
  for aIndex in aGroup 对应的有效输出下标:
      ws[rGroup, aIndex] = 按 reducer 合并该 R 组对 aIndex 的 partial
  vec_pipe_barrier(PIPE.ALL)
  ready = BlockSync("all_vec_to_vec", flag_id=1)
  ready.arrive(PIPE.MTE3)
  ready.wait(PIPE.S)
  small, extra = divmod(tilesP2, numBlocks)
  first = blockIdx * small + min(blockIdx, extra)
  for tile in range(first, first + small + (blockIdx < extra)):
      aStart = tile * aUbFactorP2
      aEnd = min(aStart + aUbFactorP2, aTotal)
      按 reducer 沿 R 合并 ws[:, aStart:aEnd]
      执行最终归一化 / PostElewise / 类型转换，写回 output[aStart:aEnd]
```

例如 `aTotal=16` 且两个 A tile 各含 8 项时，Phase 1 的两组 A 所有者分别覆盖 workspace 的列 0–7、8–15。Phase 2 的 A tile 数可与 Phase 1 不同。如果采用单寄存器归约 workspace 列的写法，组数超过该 dtype 的 lane 数时须分段合并 partial。参照实现使用 block 0 遍历全部输出行，适用于其固定布局的小样例。

## 5 切分后处理

### 5.1 片上存储大小计算

按实际物理分配计费。复用时，Phase 2 明确使用 Phase 1 的同一块 Buffer 或其合法视图，并满足容量、dtype、对齐及读写范围要求。Phase 1 最后一次访问须在 Phase 2 首次覆写前完成。若分别构造两个 Buffer，则按两份容量预算，直到编译产物证实确实分配于同一片上存储。

### 5.2 Workspace 分配

`workspaceBytes = rGroupCnt × aTotal × 精度宽度`，布局 `[rGroupCnt, aTotal]` 行优先；DSL 用普通 GM `Tensor` 形参传入，host 用 `torch.empty` 分配。

### 5.3 TilingKey 设置

不涉及（DSL 用 kernel 实例特化或 `const_expr` 区分）。

### 5.4 TilingData 设置

不涉及（切分参数由 host 计算后传入/作为编译期常量）。

### 5.5 ScheduleMode 设置

DSL 用 `all_vec_to_vec` 通知与等待 表达跨核栅栏，实际启动规模受同一执行 stream 单波驻留上限约束。
