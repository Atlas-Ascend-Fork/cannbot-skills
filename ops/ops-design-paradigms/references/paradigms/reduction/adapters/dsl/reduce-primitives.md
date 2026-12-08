# Reduction 范式 DSL 归约原语配方

容量与 dtype 支持见 [capability-mapping.md](capability-mapping.md)，掩码与对齐见 [language-rules.md](language-rules.md)。

## 1 tail-R：VL 块归约

从目标 SDK 获取向量寄存器字节数，按计算 dtype 得到 `VL = 寄存器字节数 / 每元素字节数`。块内归约与跨块合并须实现同一个算子：

| 算子 | 块内归约、对若干标量 partial 再归约 | 对两个同形向量逐 lane 合并 |
|------|-----------------------------------|----------------------------|
| sum | `vreduce_sum` | `vadd` |
| max | `vreduce_max` | `vmax` |
| min | `vreduce_min` | `vmin` |

以 f32 sum 为例，`n` 是当前块的有效元素数（1 到 VL）：

```python
with vf(mode="simd"):
    m, _ = update_mask(n, elem_bits=32)
    s = vreduce_sum(vload(stage, 0), mask=m)
    vstore_first(cache, slot, s)
```

只有 lane 0 保存归约结果。每行 partials 的起点满足相应 UB 访存指令的对齐要求。第二遍对每行的有效 partials 使用同一归约原语和相应长度的掩码。partial 数量超过 VL 时分段处理，见 [binary-tree.md](binary-tree.md)。用两个最大值分别为 2 和 3 的块检查 max，最终结果应为 3。浮点 max/min 的 NaN 行为也应覆盖块内、跨块及无效尾 lane。

## 2 tail-A：向量累加

输入为连续的 `[R, A0]`，输出有 `A0` 个元素。先分流空轴。以下是 `R > 0` 时的 f32 sum 配方。Host 按目标平台计算常量 `VL`；将 GM 每行的 `A0` 个有效元素分别搬入 UB 的相应行，取 **UB 物理行跨步** `stride ≥ ceil(A0 / VL) × VL`，并保证行起点和每个 VL 分段的起点都满足访存对齐。这样每次整寄存器 `vload` 都有足够空间，尾段仅对有效 lane 计算。GM 保留原始行跨步。

```python
# tile 的 UB 布局为 (R, stride)，out 按 stride 分配。offset 单位为 f32 元素。
with vf(mode="simd"):
    for start in range(0, A0, VL):
        m, _ = update_mask(A0 - start, elem_bits=32)
        acc = vload(tile, start)
        for r in range(1, R):
            acc = vadd(acc, vload(tile, r * stride + start), mask=m)
        vstore(out, start, acc, m)
```

- 每个输出列段参与全部 R 行的归约。输出搬回 GM 时仅拷贝前 `A0` 个元素。对于全 1 输入，选择 `A0 = VL + 1`，最后一个列段也应输出 R。
- 尾段用 `update_mask` 限制有效 lane。输出列数超过一个 VL 必须循环，单次 `vstore` 最多覆盖一个寄存器。
- 当整行补齐或 R 行全驻超过 UB 预算时，按 A0 列段或 R 行组分批搬入，只给当前 tile 分配对齐空间。沿 R 顺序合并会形成深度为 O(R) 的求和链；要求冻结树顺序时按 [../../generic/tree-reduction.md](../../generic/tree-reduction.md) 的配对次序合并向量。

## 3 dtype 与累加顺序

下表描述操作的类型语义。采用某条路径前，应按所选编译目标核实该指令与输入 dtype 的组合，并验证结果。

| 输入及算子 | 路径 | 结果类型与适用条件 |
|-----------|------|--------------------|
| f16/bf16，f32 累加的 sum | `vload_unpack(B16_TO_B32)` + `vcast(f32)`，分别 `vreduce_sum` 后相加 | f32，见 `example/reduction_dsl/dtype_paths.py` |
| int16 sum | `vcast(int32, reg_layout=RegLayout.ZERO/ONE)` 取两组 lane 后分别归约；或 `vreduce_sum_datablock` | int32；有符号值须保留符号，`vload_unpack` 的零扩展不适用 |
| int16 max/min | `vreduce_max/min` 或各自的 datablock 变体 | 结果保留 int16；datablock 变体对每个数据块输出一个 int16 |
| uint16 | `vreduce_sum_datablock` 返回 uint32，max/min datablock 保留源 dtype | 按目标后端核对指令支持，覆盖零与无符号极值 |
| f32、int32、uint32 | 按算子用 `vreduce_sum/max/min` | 结果保留输入 dtype；按所用后端核对各操作的输入类型支持 |

以下是两个各含 VL_F32 个有效元素的 f16/bf16 输入分段（每段解包并转换为一寄存器 f32）的 **sum** 顺序。`VL_F32` 由目标寄存器字节数除以 4 得到：

```python
with vf(mode="simd"):
    m32 = create_mask(pattern="all", elem_bits=32)
    x0 = vcast(vload_unpack(b, 0, unpack_mode=UnpackMode.B16_TO_B32), dtypes.float32, mask=m32)
    x1 = vcast(vload_unpack(b, VL_F32, unpack_mode=UnpackMode.B16_TO_B32), dtypes.float32, mask=m32)
    total = vadd(vreduce_sum(x0, mask=m32), vreduce_sum(x1, mask=m32), mask=m32)
    vstore_first(out_f32, row, total)
```

该配方先对两半各自归约，再相加。交换顺序会改变舍入。例如两个分段的前两项分别是 `[65504, 2^-10]`、`[-65504, 2^-10]`，其余为零：先分段归约的 f32 结果是 0，逐 lane 相加后再归约为 1/512。冻结顺序时要把这一步写进 golden。

输出为 f16 时，每个 VL 分段将有效的 f32 标量一起转回 f16。用 `m, _ = update_mask(n, elem_bits=32)` 生成有效结果数对应的 b32 掩码，调用 `vstore_pack(out, offset, vcast(reg, dtypes.float16, mask=m), m, pack_mode=PackMode.B32_TO_B16)`。各段起点满足 store 对齐要求。

## 4 prod / any / all 的替代路径

0.8.4 的 `ops/reg/reduce.py` 只有 sum/max/min（含 datablock 变体）和 `vpair_reduce_sum`，没有 prod/any/all 原语。以下两条路径已在 dav-3510 实测，`LANES` 为一个寄存器的 f32 lane 数（dav-3510 为 64）。

**any / all**：把 `x != 0` 映射成 1/0，再取 max/min。尾部无效 lane 不参与归约。

```python
with vf(mode="simd"):
    m, _ = update_mask(n, elem_bits=32)
    ind = vselect(vdups(1.0, dtypes.float32, mask=m), vdups(0.0, dtypes.float32, mask=m),
                  cond_mask=vnes(vload(stage, 0), 0.0, mask=m))
    vstore_first(out, 0, vreduce_max(ind, mask=m))   # any
    vstore_first(out, 1, vreduce_min(ind, mask=m))   # all
```

实测语义与 PyTorch 一致：`-0.0` 算零，`NaN` 算非零（any 为真）；空轴不加载，直接写单位元 any=0、all=1。多 chunk 合并仍用同一 reducer。

**prod**：寄存器内用 `vgather_reg` 做 6 级乘法树，多 chunk 再把各 chunk 的积累乘。无效 lane 先置 1。

```python
with vf(mode="simd"):
    mi = create_mask(pattern="all", elem_bits=32)
    mc, _ = update_mask(n, elem_bits=32)
    ones = vdups(1.0, dtypes.float32)
    base = varange(0, dtypes.uint32)                 # vgather_reg 的 f32 源要求 uint32 索引
    top = vdups(LANES - 1, dtypes.uint32)
    acc = vselect(vload(stage, 0), ones, cond_mask=mc)
    for s in (32, 16, 8, 4, 2, 1):
        idx = vmin(vadd(base, vdups(s, dtypes.uint32), mask=mi), top, mask=mi)
        sh = vgather_reg(acc, idx)
        sh = vselect(sh, ones, cond_mask=vlts(base, LANES - s, mask=mi))
        acc = vmul(acc, sh, mask=mi)
    vstore_first(out, 0, acc)
```

- 第 `i` 个 lane 在步长 `s` 时与第 `i + s` 个 lane 相乘；`i + s ≥ LANES` 的 lane 乘 1。索引先钳到 `LANES − 1`，保证 gather 不越界；`base` 取值 0…`LANES−1`，有符号比较无歧义。
- 多 chunk 时每个 chunk 各做一棵树，再用 `vmul` 累乘 lane 0 的结果。
- 实测与 PyTorch `prod()` 一致：正负号、含 0、`NaN`、`inf`、`inf × 0 → NaN`、溢出为 `inf`、`-0.0`、空轴写单位元 1、n=130 跨 3 个 chunk、n=1。

## 5 原语选择速查

- 每个 VL 归成标量，用对应的 `vreduce_*` 和 `vstore_first`。
- 连续输出列逐行合并，用 `vadd/vmax/vmin` 和按列段生成的掩码。
- 每个数据块一个结果，用对应的 datablock 变体；16-bit 整型只有 sum 提升到 32-bit。
- 相邻两个元素求和可用 `vpair_reduce_sum`，输入类型须在该原语支持范围内。
