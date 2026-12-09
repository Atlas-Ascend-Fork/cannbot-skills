# 稳定化 UB 预算增量

> NumericalStable 叠加到主范式 UB 预算上的增量模型。buffer 语义见 [logdomain-flow.md](logdomain-flow.md) 与 [normdenom-flow.md](normdenom-flow.md)；范式入口见 [../patterns.md](../patterns.md)。

---

## 1 预算模型

```text
ub_total = ub_main + ub_stable
ub_stable = Σ align_up(n_elems × elem_bytes, ub_alignment)
```

- `ub_main` 是主范式实际物理分配计划的字节数，不假设输入、输出和临时量具有相同 dtype。
- 求和仅覆盖**新增且独立分配的 UB 槽**。复用主范式已有槽的项不重复相加；驻留寄存器的标量不计为 UB。
- `n_elems` 是该槽的实际存储元素数，包含布局所需的 padding；`ub_alignment` 取当前平台/分配器的真实对齐要求。零元素项开销为零。
- 以下求和适用于独立槽。若多个中间量按存活区间共享槽，须由主范式统一复算物理槽的大小与峰值，不能把逻辑 buffer 的大小直接求和。

## 2 各场景增量明细

| 命中分支 | 新增项 | 精度（字节宽） | 数量 |
|---------|--------|--------------|------|
| logdomain（T1） | mBuf | fp32（4B） | `m_elems`：实际物化的 max 归约结果数 |
| logdomain（T1） | sBuf | fp32（4B） | `s_elems`：实际物化的 sum 归约结果数 |
| logdomain 且 `needs_dbuf` | dBuf | fp32（4B） | `d_elems`：独立保留的 d 的元素数 |
| logdomain 且 `needs_expbuf` | expBuf | 实际 exp 存储精度 | `exp_elems`：独立物化的 e 的元素数 |
| normdenom 且实际选用 Welford（T4） | meanBuf | fp32（4B） | `mean_elems`：实际物化的独立均值状态数 |
| normdenom 且实际选用 Welford（T4） | m2Buf | fp32（4B） | `m2_elems`：实际物化的独立 M2 状态数 |
| normdenom 两遍均值/方差 | meanBuf / varBuf | fp32（4B） | `mean_elems` / `var_elems`：各自物化的统计量数 |
| T3 需要 Kahan 补偿时 | compensation | fp32（4B） | `compensation_elems`：实际物化的独立补偿状态数 |

计数口径：

- 单行标量归约的逻辑 max/sum 各为 1；并行处理 `rows` 行时通常各为 `rows`。若实现保留分 lane 或分块的部分结果，按实际部分结果布局计数，不直接使用输入 `tile_size`。
- 标量 Welford 的 mean/M2 各有一个运行状态；向量化时按独立行、lane 或并行归约组的状态数计。状态若在寄存器中，对应新增 UB 元素数为 0。
- `needs_dbuf` / `needs_expbuf` 表示所选调度确实需要**额外独立 UB 分配**。复用已有槽、重算或在寄存器内融合时可为 false，但仍须在完整计划中说明暂存、输入存活与额外 Pass。不能只改预算标志而保留原分配。

规则：

1. 仅计入所选实现实际分配的项；入口决策、Compute 物化与预算分支必须一致。
2. 预算超限时可选择复用、重算或分块/online 方案，再同时重算 Compute、存活区间与物理预算；不能只删预算项。
3. 归约工作区、Welford 的计数状态及其他实际 UB 临时量必须在完整清单中计费；已经纳入主范式的项不重复计费。
4. 具体语言的预算示例与分支写法见 [AscendC 实现](../adapters/ascendc/compute-implementation.md#6-ub-预算代码)。

## 3 可复算例子

以下假设 `ub_alignment=32 B`，所有列出的槽均为新增独立槽；真实工程须使用自己的平台参数。

| 方案 | 物化布局 | 新增 UB |
|------|----------|---------|
| 8 行、共 8192 元素的 max/sum | `m_elems=s_elems=8`，FP32 | `align(8×4)+align(8×4)=64 B`，不是两份输入 tile 的 65536 B |
| 同布局额外保留 FP16 exp | `needs_expbuf=true, exp_elems=8192` | 在 max/sum 外再加 `align(8192×2)=16384 B` |
| exp 复用主范式已计费的槽 | `needs_expbuf=false` | exp 的新增独立槽为 0；主范式原槽仍保留原预算 |
| 一组标量 Welford 状态物化到 UB | `mean_elems=m2_elems=1`，FP32 | 两个独立槽共 `32+32=64 B`；有效数据为 8 B |
| 64 组并行 Welford 状态物化到 UB | `mean_elems=m2_elems=64`，FP32 | `256+256=512 B` |
| mean/M2 均驻留寄存器 | 新增 UB 元素数均为 0 | 0 B；寄存器与归约工作区仍按各自资源清单核算 |
