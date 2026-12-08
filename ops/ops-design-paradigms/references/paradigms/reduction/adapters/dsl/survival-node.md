# Reduction 范式 DSL 存活节点与 Buffer 预算

> **层级**：CANNBotDSL 语言适配层专题文档。语言中立模型见 [../../generic/liveness-fusion.md](../../generic/liveness-fusion.md)；树缓存算法见 [binary-tree.md](binary-tree.md)；Buffer/RingBuffer 用法见 [buffer-sync.md](buffer-sync.md)。

## 1 L/P 模型在 DSL 的映射

| 通用层概念 | DSL 对应 | 说明 |
|------|---------|------|
| 逻辑存活节点 L | 计算图中的数据实体 | 与物理媒介无关；融合/调度改变 L |
| 物理存活节点 P | `Buffer` / `RingBuffer(depth)` | 一个 `Buffer` = 一个物理缓冲；`RingBuffer(depth)` = depth 份 |
| 寄存器中间值 | `vf` 内 RawVReg | 不占片上 Buffer；跨 VF 必须落 UB，重新计入 P |
| 独占分配 | 生命周期内不允许复用的 Buffer | 按全程驻留计 |

阶段归属不能代替物理占用；跨阶段复用须联合检查生命周期与实际分配预算。冻结的算法顺序（如二分树主尾配对块等待尾块）可能要求独占槽，见 [../../generic/liveness-fusion.md](../../generic/liveness-fusion.md) §2。

## 2 Buffer 份数推导

1. 按通用层存活节点模型画出 preReduce / reduce / postReduce 三段（Group 为 Phase 1/Phase 2）。
2. 阶段内临时量（stage、cache、输出暂存）用 `Buffer`；跨 chunk/阶段的多槽流水用 `RingBuffer`。
3. 两遍法每行有 M 个 chunk partial，逐层吸收法每层有 aUnit 个结果。按各自的有效长度、指令一次读取的完整范围及地址对齐，计算物理行跨步 `rowStrideBytes`。两种布局分别占 `rowsPerTile × rowStrideBytes` 和 `L × rowStrideBytes` 字节。单 chunk 直接输出时只计实际暂存。
4. Group Phase 2 可接收 Phase 1 的同一 Buffer 或它的合法视图。核对容量、dtype、行跨步及对齐，保证最后一次读取完成。若为两个阶段分别声明 Buffer，栅栏不会令这两次分配共享地址，预算须相加。
5. Tuple Reduce 的阶段共用一个容量足够的物理 Buffer/workspace 时按一次分配计。只在一个分支使用的独立分配也须计入预算。

## 3 UB 预算不等式

```text
sum(独立普通 Buffer 的物理布局字节数)
  + sum(各 RingBuffer 的每槽物理布局字节数 × depth)
  + 各分配起址的对齐填充 ≤ get_mem_size("ub")
```

- 字节数按实际分配的 dtype 和物理布局计算。f16 输入 staging 用 2 B/元素，f32 partial 用 4 B/元素。别名和视图只计底层分配一次。
- 按访问方式核对 UB 分配起点、各行起点及分段起点的字节对齐；同时为整寄存器读预留足够范围。
- 树缓存、partial 缓存、stage、输出暂存都要计入；不能只算"主 Buffer"。
- 单 Buffer 的可用空间取决于 UB 总预算、其余同时分配的缓冲和对齐填充；搬运分块还要满足所用 DMA 指令约束。

## 4 与 VF 融合的交互

- VF 内 RawVReg 链的中间值不落 UB，不增加 P；跨 VF 必须写回 UB，增加一个物理槽。
- 融合后峰值可能高于未融合基线（多消费者物化）；按 [vf-fusion-rules.md](vf-fusion-rules.md) 重新计数，不能用基线峰值当固定容量。
- Cast 串入链内且中间值驻寄存器时，不单独增加片上槽；独立 Cast 操作按两块 Buffer 计。

## 5 产出要求

设计文档必须给出：

1. 各阶段 `S_pre` / `S_post` 实际分配槽数（不是峰值）
2. 所用算法的 partial 数 M 或树层数 L、行跨步、字节数
3. RingBuffer 深度与在飞任务数
4. Group Phase 2 的槽位复用清单与复用条件
5. Tuple Reduce 各过程的实际共享分配与独有分配
6. UB 预算不等式与余量

## 6 检查清单

- [ ] 树缓存按实际物理布局计算
- [ ] 行跨步、分段偏移与输出缓冲按所用指令要求对齐
- [ ] `RingBuffer(depth)` 的 depth 因子已计入
- [ ] 跨 VF 的中间量已落 UB 并计入 P
- [ ] Group Phase 2 复用条件成立且不重复记账
- [ ] Tuple Reduce 已按物理分配去重，分别声明的缓冲已按实际容量累加

## 7 参照实现的 Buffer 清单

[example/reduction_dsl/entry.py](example/reduction_dsl/entry.py) 的实际分配，全部为 f32。`lanes` 是一个寄存器的 f32 lane 数，`unit` 是对齐单位的 f32 元素数；每个分配按 `unit` 向上取整后累加，与 `get_mem_size("ub")` 比较。

| 路径 | Buffer（shape） | 用途 |
|------|-----------------|------|
| Base tail-R | `_stage`：`RingBuffer` `(1, lanes)`，depth=2 | 逐 chunk 搬入 |
| | `_tail`：`(1, lanes)` | 末 chunk；有效长度不足 `lanes` 时以 `(1, last)` tile 写入前 `last` 个元素 |
| | `_cache`：`(rows_per_block, lanes)` | 每行各 chunk 的标量 partial，第二遍整寄存器读回 |
| | `_out`：`(rows_per_block,)` | 本 tile 的输出暂存 |
| Base tail-A | `_tile`：`(1, tile_rows, a0)`，`tile_rows = r − 1 + ceil(lanes / a0)` | 一个 A1 组的 R×A0 输入 |
| | `_out`：`(1, a0)` | 输出行 |
| Group | `_tile`：`(1, per_block)` | Phase 1：本 block 的 R 组 |
| | `_part`：`(1, 1)` | Phase 1：partial 转存 workspace |
| | `_all`：`(lanes, 1)` | Phase 2：一列 partial |
| | `_out`：`(rows,)` | Phase 2：输出 |
| Empty fill | `_buf`：`(lanes,)` | 常量 0 的搬出源 |

- `tile_rows` 比 R 行多出的 `ceil(lanes / a0) − 1` 行，是给最后一次整寄存器 `vload` 留的空间：`vload` 总读满一个寄存器，最后一行不足时不能越界。
- Group 的 `_all` 按 `(lanes, 1)` 布局，所以参照实现的组数不超过一个寄存器的 f32 lane 数；组数更多时分段合并。
- dav-3510 实测：`lanes=64`、`unit=8`，tail-R 取 `rows_per_block=2` 时 5 个分配合计 1312 字节，UB 为 253952 字节。
- 上表对应 AscendC 各模板 `dag-buffers.md` 的 S_pre/S_post 清单；DSL 中每个 `Buffer` 和 RingBuffer 槽就是一次物理分配，直接作为 §3 不等式的输入。
