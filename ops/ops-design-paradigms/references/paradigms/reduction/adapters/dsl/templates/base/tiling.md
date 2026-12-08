# Base 模板 DSL Tiling

> **层级**：CANNBotDSL 语言适配层模板文档。语言中立切分算法见 [通用切分算法](../../../../generic/splitting.md)；DSL 切分参数见 [../../tiling-preprocess.md](../../tiling-preprocess.md) §6，硬规则见 [../../language-rules.md](../../language-rules.md)。

## 1 片上存储切分

- 切分轴：A 方向 `aUbSplitIdx`、R 方向 `rUbSplitIdx`；DSL 用 host 计算的 chunk/factor 表达，命名沿用通用层
- tail-R：每个寄存器块含 `vectorBytes // elemBytes` 个元素，分别用寄存器宽度和元素宽度（字节）计算。UB tile 可含多个寄存器块，尾块按有效元素数和元素位宽调用 `update_mask`
- tail-A 的 GM 行按有效 A0 跨步。UB 按 `stride = CeilAlign(A0 * elemBytes, alignBytes) // elemBytes` 布局，其中 `alignBytes` 为此 UB 访问要求的字节对齐粒度。逐行搬有效 A0 个元素到对应 padded 行，从 `r * stride` 处按 VL 分段加载，掩码只写有效 A lane
- cache/partial Buffer 的起始地址和物理行跨步均须满足 `alignBytes` 对齐，整寄存器加载还须覆盖完整读取范围
- UB 预算：将所有独立分配（含各 RingBuffer 槽位、对齐填充及树缓存）各计一次，总字节数不超过编译目标的 `get_mem_size("ub")`。逐 chunk 吸收法存 L 个树层，两遍法每输出存 M 个 partial；以各自的物理行跨步和整 VL 加载所需的尾部空间核算

## 2 多核切分

- 非空输入以外层 A tile 总数（含尾块）作为 `totalTiles`，`usedCoreNum = min(maxCores, totalTiles)`。空维分支在选择 Base 前处理
- 均分：`baseTiles = totalTiles // usedCoreNum`，`bigCoreCnt = totalTiles % usedCoreNum`；前 `bigCoreCnt` 核各多 1 个 tile
- `get_block_num()` / `get_block_idx()` 在 kernel 内取坐标；未分到任务的核早退
- 启动 block 数必须 ≥ 1；纯 AIV 核数以本次 launch stream 的有效 `vector_core_num` 为上限

## 3 切分策略微调

- 用 `RingBuffer` 做 chunk 预取时，`next_read` 必须在 VF 外；深度按在飞任务与 UB 预算核定
- 单 VF 内可处理多个已驻 UB 的 chunk；跨 VF 累加必须落 UB Buffer
- 整寄存器的掩码用 `create_mask(pattern="all", elem_bits)`，尾块用 `update_mask(n, elem_bits=elem_bits)`

## 4 整体切分伪码

```text
host:
  计算实际 A tile 数 aOuter 及各 R chunk 的有效范围
  blocks = min(aOuter, maxCores)       # 非空输入，maxCores > 0
kernel(blockIdx):
  small, extra = divmod(aOuter, blocks)
  start = blockIdx * small + min(blockIdx, extra)
  end = start + small + (blockIdx < extra)
  for aTile in range(start, end):
    for rChunk in R_chunks:
      mem_copy(stage, gm_tile)        # VF 外
      在 VF 内做 PreElewise，tail-R 归约有效 R lane，tail-A 保留各 A lane
      按 reducer 合并 partial，跨 VF 的中间值写入 UB
    按冻结顺序完成树归约，执行 PostElewise / 转换，写回本 A tile
```

## 5 切分后处理

### 5.1 片上存储大小计算

按 [通用切分算法](../../../../generic/splitting.md) §6 的 pad 尺寸计算；`maxDtypeSize` 取输入与计算精度的宽者。DSL 中 Buffer 形状必须静态，tiling 参数变化时特化 kernel。

### 5.2 Workspace 分配

不涉及（Base 模板核间无依赖，无 workspace）。

### 5.3 TilingKey 设置

不涉及（DSL 用 kernel 实例特化或 `const_expr` 区分模板）。

### 5.4 TilingData 设置

不涉及（切分参数由 host 计算后作为 Python 参数/编译期常量传入）。

### 5.5 ScheduleMode 设置

不涉及（Base 不需要跨核栅栏）。
