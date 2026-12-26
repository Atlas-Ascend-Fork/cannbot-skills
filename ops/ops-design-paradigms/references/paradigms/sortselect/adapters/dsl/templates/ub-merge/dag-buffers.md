# UB 归并（MergeSort）DSL Buffer

本模板的 UB 实际占用由 [容量求解](tiling.md#2-容量求解按平台与设计动态求解) 逐项累加，全部 32B 对齐。下表是**清单与用途**，具体字节数按 `N`、单行容量 `width`、dtype 及 `live` 求解结果实例化。

## 1 排序主体（每遍存活）

| 缓冲 | 元素数 | dtype | 用途 / 说明 |
|---|---|---|---|
| 记录双缓冲 recA / recB | `2·width`（f32 字） | 8B/record（f32 score + u32 index） | `vbitsort` 写 recA，`vmrgsort4` 各级在两份缓冲间 ping-pong；级数为偶数时结果仍在 recA |
| 比较键 score | `width` | float32 | 借用 recB 的后半：有序键的一个 16 位半部取负，尾部空位补 -inf |
| index（`idx`） | `width` | uint32 | 借用 recB 的前半：元素的原位置，作为记录的 index 字段 |
| 当前顺序 ord | `load_width` | uint32 | 每遍从记录抽出的原位置序列；下一遍按它 `vgather` 取键，末遍即排序结果 |
| 有序键 key | `load_width` | uint32 | `ordered_key` 规则的单调键 |
| 原值 raw | `elem_bytes·load_width` 字节 | 原 dtype 视图 | DMA 进入的整行原值；写回时按 ord `vgather` 收集，保留原始位模式 |

其中 `load_width = align(width, 256)`（fp16/bf16）或 `width`。记录区以 **float32 视图**传入 `vbitsort`/`vmrgsort4`；index 数组与比较键借用另一份记录缓冲的 uint32/float32 视图，`vbitsort` 写第一份，两者不重叠，归并树第一级写回时这两个输入已读完。

## 2 写回暂存（排序结束后复用记录区）

| 缓冲 | 用途 |
|---|---|
| recA（uint32/原 dtype 视图） | 按顺序收集的值：fp32 原值直接 `vgather`；fp16/bf16 原值按奇偶位选半字后交织回字 |
| recB（uint32 视图） | (ord, 0) 交织成的 int64 索引 |

两者各一次 DMA 写到 GM 的值与索引输出。

## 3 输入与构键

原值按连续 DMA 搬入 raw（避免逐元素随机 GM 读取），再由向量指令展开成有序键；跨步输入逐元素构键，不占额外暂存缓冲。

## 4 复用与对齐

- 记录双缓冲 recA 与 recB 不能同址（`vmrgsort4` 目的须与源不重叠）；比较键与 index 只能在 `vbitsort` 之前借用 recB，归并树第一级就写回 recB。
- 缓冲区按 64 条记录对齐，向量指令一次处理 64 个 32 位元素，才不会越过缓冲区末端；16 位原值按 256 条对齐，对应解交织指令一次展开的记录数。所有 UB→GM 的 `mem_copy` 源起点须 32B 对齐；GM↔UB 两侧 dtype 必须一致。
- 整条序列超出单核 UB 容量或跨独立序列时由 Radix 承担。
