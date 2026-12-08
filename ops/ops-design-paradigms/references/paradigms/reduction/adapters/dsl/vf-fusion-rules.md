# Reduction 范式 DSL VF 边界与融合规则

> **层级**：CANNBotDSL 语言适配层专题文档。语言中立融合决策见 [../../generic/liveness-fusion.md](../../generic/liveness-fusion.md) §3；Buffer 预算见 [survival-node.md](survival-node.md)；硬规则见 [language-rules.md](language-rules.md)。

## 1 VF 硬边界

| 规则 | 写法 |
|------|------|
| VF 内只做寄存器计算 | 将 `vload/vstore/vcast/vadd/vreduce_*` 等操作放在 `vf(mode="simd")` 中。 |
| 搬运与选槽在 VF 外 | 提前完成 `mem_copy` 和 `RingBuffer.next_write()/next_read()`；VF 只使用选好的 slot。 |
| RawVReg 的作用域是当前 VF | 同一 VF 内的循环可携带寄存器累加器。跨 VF 要先写入 UB，再从 UB 读取。 |

完整硬规则见 [language-rules.md](language-rules.md) §1。

## 2 两种合法组织

- **单 VF 全量驻留**：R 片（或一个 row tile）整体搬入 UB 后，一个 VF 内完成所有 chunk 的 `vload/vadd/vreduce`。适合 R 片 ≤ UB 预算。
- **多 VF + UB 缓存**：每个 chunk 单独 VF，partial 写 UB 缓存；最后再来一个 VF 读缓存求和/吸收。适合 R 片超过 UB 或需要流水。

```python
for each A-chunk / R-chunk:
    mem_copy(stage, gm_tile)          # VF 外：搬入
    with vf(mode="simd"):             # VF 内：仅寄存器操作
        regs = vload(stage, off)
        ... vcast/vadd/vreduce ...
        vstore/vstore_first(ub_out, off, regs, mask)
    mem_copy(gm_out, ub_out)          # VF 外：搬出
```

## 3 融合决策

按 [../../generic/liveness-fusion.md](../../generic/liveness-fusion.md) §3 执行：

1. **穷举所有相邻 Vector 操作对**，不能只检查"看起来像"的一对。
2. **能力约束**：
   - `FUSION_CHAIN_MAX_LEN`：使用所选后端给出的链长或资源约束；未提供上限时，编译实际操作链确认可用。需要拆分时把中间结果写入 UB，再在下一 VF 读回。dav-3510 已实测：f32 加法直线链静态展开到 12,286 个操作仍可编译且正确，约 4k 个操作后编译时间超线性增长；同一累加写成 DSL 循环时编译时间与 R 无关。长链优先用循环，静态展开只用于短链。
   - `CONVERT_IN_CHAIN=true`：`vcast` 是寄存器级操作，可串入链。
   - `FUSED_ARITH`：仅部分融合类接口可用，使用前按 API 文档核对。
3. **多消费者**：`REG_CHAIN_FUSION=true` 且实际采用合法寄存器链时，多消费者不自动打断链；链内把该值写回片上即可，代价是多一个 P 槽。
4. **拆分条件**：链超编译器能力、跨 VF 边界、或 UB 预算超限；拆分后中间量落 UB，增加一个物理槽。
5. **重新计数**：按 [survival-node.md](survival-node.md) 重新核算峰值与分配槽数，不能用融合前基线代替。

## 4 完整示例

### 4.1 f16 tail-R 求和与 f16 输出

每行包含两个完整的输入分段，每段 f16 元素解包并转为一个 f32 寄存器。每一行的最终结果写入同一 f32 暂存区的独立槽位。尾行数按本次输出 tile 的有效行数取掩码。

```python
# f32_lanes 是目标向量寄存器字节数除以一个 f32 的字节数
# 链 1：load -> unpack -> cast -> reduce（全在一个 VF，无中间 UB）
with vf(mode="simd"):
    m32 = create_mask(pattern="all", elem_bits=32)
    x0 = vcast(vload_unpack(stage, 0,  unpack_mode=UnpackMode.B16_TO_B32), dtypes.float32, mask=m32)
    x1 = vcast(vload_unpack(stage, f32_lanes, unpack_mode=UnpackMode.B16_TO_B32), dtypes.float32, mask=m32)
    s = vadd(vreduce_sum(x0, mask=m32), vreduce_sum(x1, mask=m32), mask=m32)
    vstore_first(cache_f32, slot, s)
# 本 tile 的各行均已写入 cache_f32[0:rows]，1 <= rows <= 本目标的 f32 lane 数
with vf(mode="simd"):
    m, _ = update_mask(rows, elem_bits=32)
    converted = vcast(vload(cache_f32, 0), dtypes.float16, mask=m)
    vstore_pack(out_f16, 0, converted, m, pack_mode=PackMode.B32_TO_B16)
```

计数：`stage`（输入 chunk）、`cache_f32`（partial）、`out_f16`（输出暂存）；链 1 的中间 `x0/x1/s` 驻寄存器，不增加 P。此处选择在各行结果就绪后集中转换。输出超过一个 f32 VL 时逐 tile 转换，最后一块使用实际行数。

### 4.2 tail-A 求和的累加器链

此例取一个 f32 VL 以内的有效 A0 元素。输入 UB 的物理行跨步 `a0_stride` 以 f16 元素计，每一行留足一次解包读取的范围，并满足该指令要求的地址对齐。按实际 A0 长度生成 b32 掩码，仅激活有效的 f32 lane。

```python
# 一个 R chunk 内：load -> unpack -> cast -> vadd（acc 是链内 RawVReg）
with vf(mode="simd"):
    a0_mask, _ = update_mask(A0, elem_bits=32)
    acc = vcast(vload_unpack(tile, 0, unpack_mode=UnpackMode.B16_TO_B32), dtypes.float32, mask=a0_mask)
    for r in range(1, r_chunk):
        acc = vadd(acc, vcast(vload_unpack(tile, r * a0_stride, unpack_mode=UnpackMode.B16_TO_B32),
                              dtypes.float32, mask=a0_mask), mask=a0_mask)
    vstore(out_f32, 0, acc, a0_mask)
```

- `acc` 在同一个 VF 内跨 R 行循环，合法；R chunk 超过 UB/编译器链长时，把 `acc` 写回 UB 的 `partial_vec`，下一个 VF 再 `vload` 继续。
- 拆分后多一个 `partial_vec` 物理槽（A0 向量），按 [survival-node.md](survival-node.md) 计入预算。
- 不要把 `acc` 作为跨 VF 的 RawVReg 传递；见 §1。

### 4.3 多消费者：写回 UB 后继续

若链内某个中间值被链外步骤引用：

```python
with vf(mode="simd"):
    t = vcast(vload_unpack(stage, 0, ...), dtypes.float32, mask=m32)
    vstore(tmp_ub, 0, t, m32)          # 多消费者：物化一次
    s = vreduce_sum(t, mask=m32)
    vstore_first(cache, slot, s)
# 另一个 VF / 步骤再读 tmp_ub
```

代价：多一个 `tmp_ub` 槽；链本身不被切断。是否值得物化，按实际消费者数量和 UB 余量决定。

## 5 检查清单

- [ ] 所有相邻 Vector 操作对都检查过，未漏融/误融
- [ ] 链内无 `mem_copy`、无 `RingBuffer` 选槽
- [ ] RawVReg 未跨 VF；跨 VF 的中间量已落 UB
- [ ] Cast 串链与 dtype 转换符合 `CONVERT_IN_CHAIN` 和所用后端约束
- [ ] 拆分点、额外 UB 槽、重新计数已写入设计
- [ ] 对没有已知上限的操作链已检查实际编译结果
