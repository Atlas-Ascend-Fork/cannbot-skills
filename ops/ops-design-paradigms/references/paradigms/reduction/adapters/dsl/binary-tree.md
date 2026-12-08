# Reduction 范式 DSL 二分缓存树落地

> **层级**：CANNBotDSL 语言适配层专题文档。语言中立算法见 [../../generic/tree-reduction.md](../../generic/tree-reduction.md)；VF 边界与融合见 [vf-fusion-rules.md](vf-fusion-rules.md)；Buffer 预算见 [survival-node.md](survival-node.md)。

## 1 通用算法要点

下文以浮点 sum 为例。平衡树把加法链的最大深度从 O(M) 降到 O(log M)，具体舍入误差仍取决于数据。对 max/min，主尾逐元素合并、块内归约和跨块吸收均取对应的 max/min。通用层规则（[../../generic/tree-reduction.md](../../generic/tree-reduction.md) §3-§5）：

```text
M = ceil(N / B)                     # 总 chunk 数
P = FindNearestPower2(M)            # M≥2 时取严格小于 M 的最大 2 幂，M=1 时 P=1
T = M - P                           # 尾段长度
L = log2(P) + 1                     # 缓存树层数

Phase A (i = 0..T-1):  preChunk[i] 与 preChunk[i+P] 配对，逐元素合并后再归约
Phase B (i = T..P-1):  preChunk[i] 单独归约
→ 得到 P 个部分结果，树输入为 2 的幂

for i = 0..P-1:
    k = trailing_ones(i)            # 写入层级
    result = partial_i
    for j = 0..k-1:                 # 正序吸收低层
        result = add(result, cache[j])
    cache[k] = result               # 覆盖写本层
answer = cache[L-1]
```

空 R 先走 Empty 语义，不建树。单 chunk（M=1）时 P=1、T=0、L=1，直接归约得到树根。

两个关键点：

1. **主尾配对**：M 不是 2 的幂时，尾段 T 块先与主段前 T 块配对；M≥2 且是 2 的幂时取 P=M/2，树深少 1 层。
2. **正序覆盖写**：先让本轮结果等于 `partial`，从低层到高层依次吸收，最后只写一次 `cache[k]`；**不能先累加旧 `cache[k]` 再被 `partial` 覆盖**。

## 2 DSL 映射

| 通用层概念 | DSL 实体 | 约束 |
|------|---------|------|
| `cache[0..L-1]` | UB 的 L 行缓存，每行存 aUnit 个有效结果 | 物理行跨步按目标 UB 访问对齐 |
| 单个 partial | `vreduce_*` 的 lane 0 结果 | 必须 `vstore_first`；其余 lane 不可依赖 |
| 跨 chunk 累加 | VF 内读 `cache[j]` + `vadd`，或两遍法 | RawVReg 不能跨 VF；跨 VF 必须落 UB |
| 树根 | `cache[L-1]` | 一个输出位置对应一个 scalar；同时处理多个 A 位置时读对应的有效结果 |

逐 chunk 吸收法缓存 L 层，字节数为 `L × rowStrideElems × precisionBytes`。以元素计的行跨步须覆盖 aUnit 并满足 UB 指令对齐；用整寄存器读缓存时，分配范围还须覆盖实际读到的完整 VL。两遍法按实际保存的 M 个 partial 和并存的输出行数单独计算。两种方法均按实际物理分配计入 UB 预算。见 [survival-node.md](survival-node.md)。

## 3 两遍法（tail-R sum 样例）

每个 chunk 先做与算子对应的块内归约，一个输出位置产生 M 个标量 partial。令 `VL = 向量寄存器字节数/ partial 元素字节数`。下例展示 f32 sum、`1 ≤ M ≤ VL` 的单行路径，`partials` 至少分配一个 VL；`chunk` 是每轮搬入并按 VL 留足空间的 UB 槽。

```python
partials = Buffer(MemLoc.UB, dtypes.float32, make_layout((VL,)))
for i in range(M):
    # 在 VF 外把本轮有效数据搬入 chunk，生成本轮有效元素数 n
    with vf(mode="simd"):
        chunk_mask, _ = update_mask(n, elem_bits=32)
        vstore_first(partials, i, vreduce_sum(vload(chunk, 0), mask=chunk_mask))
with vf(mode="simd"):
    m, _ = update_mask(M, elem_bits=32)
    total = vreduce_sum(vload(partials, 0), mask=m)
    vstore_first(out, 0, total)
```

- 对 max/min，两遍都做对应的 `vreduce_max/min`。例如两块的最大值为 2、3，第二遍应得到 3。
- `M > VL` 时，按 VL 分段归约 partials，保存每段一个结果，再逐轮处理到单个结果。每轮最后一段使用实际有效元素数生成掩码。
- 该方法采用指令内部归约顺序。要求与通用层逐次舍入一致时，使用 §4 的主尾逐元素配对和树吸收；`example/reduction_dsl/entry.py` 的 tail-R 样例展示两遍法。

## 4 逐 chunk 吸收法（按通用层顺序）

```text
M = ceil(N / B)
P = FindNearestPower2(M)          # M≥2 时取严格小于 M 的最大 2 幂，M=1 时 P=1
T = M - P
L = log2(P) + 1
cache = UB 中的 L 行缓存，物理行跨步为 rowStrideElems

for i in 0..P-1:
    if i < T:
        merge(preChunk[i], preChunk[i+P]) -> buf      # Phase A 主尾配对
        partial = reduce(buf)
    else:
        partial = reduce(preChunk[i])                 # Phase B 独立

    k = trailing_ones(i)
    result = partial
    for j in 0..k-1:                                  # 正序吸收低层
        result = add(result, cache[j])
    cache[k] = result                                 # 覆盖写一次

answer = cache[L-1]
```

DSL 落地约束：

- 配对的尾 chunk 不满时，只在两侧有效的 lane 执行合并，保留主 chunk 剩余元素。也可按各算子的单位元补尾，浮点特殊值和有符号零依规格处理。
- `result`、`cache[j]` 的读取与 `cache[k]` 的写入必须在**同一个 VF** 内完成；`cache[j]` 从 UB 读入寄存器，`cache[k]` 用 `vstore_first` 写回。
- 一次处理多个 A 位置时，树缓存每行保存 aUnit 个位置；`cache[k]` 的每个位置必须分别 `vstore_first` 到对应下标，不能用一个标量 `vstore_first` 覆盖整行。
- 若 `partial` 来自另一个 VF，必须先落到 UB 临时槽，再在本 VF 读入；RawVReg 不能跨 VF。
- 采用逐块吸收法时，用固定输入与相同关联顺序的参考实现做逐位对照。`example/reduction_dsl/entry.py` 的 tail-R 使用 §3 两遍法。
- 非 2 幂 M 必须先做 Phase A 配对，再进入 `for i = 0..P-1`；直接对全部 chunk 用 `trailing_ones` 会算错（见 §5）。

## 5 非 2 幂示例

以每个 chunk 含一个标量、M=6、P=4、T=2、L=3 为例：

| 步骤 | 动作 | 写入后的 cache 内容（含已吸收的旧值） |
|------|------|--------------------------|
| 配对 | `r0 = pre[0]+pre[4]`，`r1 = pre[1]+pre[5]`，`r2 = pre[2]`，`r3 = pre[3]` | - |
| i=0, k=0 | `cache[0] = r0` | `[r0]` |
| i=1, k=1 | `result = r1 + cache[0]`，`cache[1] = result` | `[r0, r0+r1]` |
| i=2, k=0 | `cache[0] = r2` | `[r2, r0+r1]` |
| i=3, k=2 | `result = r3 + cache[0] + cache[1]`，`cache[2] = result` | `[r2, r0+r1, r0+r1+r2+r3]` |

最终 `cache[2]` 是 6 个 chunk 的总和。M=10 时 P=8、T=2、L=4，先配对 `pre[0]+pre[8]`、`pre[1]+pre[9]`，再对 8 个结果走同样的树。

下列标量 chunk 用例检查索引及缓存覆盖顺序。见 [example/reduction_dsl/tree_reduction_check.py](example/reduction_dsl/tree_reduction_check.py)。

- 正确算法在 M=6/10/20 等非 2 幂下求和正确；
- 只修覆盖写但不补主尾配对，在 M=6/10/20 下仍会算错；
- 原错误伪码（先累加旧 `cache[k]` 再覆盖）会得到错误结果。

验证冻结的逐元素主尾顺序还需多 lane 用例。例如两个 f32 chunk 为 `[1e20,1]`、`[-1e20,1]` 时，配对再归约得 2，各自归约再合并得 0。另加不满一个 chunk 的尾块，检查主块未配对 lane 保留。

## 6 精度与顺序

| 方法 | 跨 chunk 关联顺序 | 最大加法深度（跨 chunk） |
|------|-------------------|--------------------------|
| 两遍法（§3） | 对各块的标量 partial 再分组归约 | O(log M)，按平衡树归约时 |
| 逐块吸收（§4） | 主尾逐元素配对、trailing-ones 正序吸收 | O(log M) |
| 顺序累加 | 每轮加入一个 partial | O(M) |

记录累加顺序、计算 dtype 与 UB 字节数。对指定切分和树顺序做逐位对照；允许多种累加顺序时，按算子给定的误差容限验证。

## 7 检查清单

- [ ] M、P、T、L 按通用层公式计算；非 2 幂先做 Phase A 配对
- [ ] 吸收顺序为"先取 partial，再正序吸收低层，最后覆盖写 cache[k]"
- [ ] cache 行跨步满足 UB 访问对齐；树缓存字节计入 UB 预算
- [ ] 跨 VF 的 partial 已落 UB；RawVReg 未跨 VF
- [ ] 两遍法与冻结顺序的差异已声明；M>VL 的分段顺序已说明
- [ ] 固定关联顺序的场景已用多 lane 和不满一个 chunk 的尾块逐位对照
