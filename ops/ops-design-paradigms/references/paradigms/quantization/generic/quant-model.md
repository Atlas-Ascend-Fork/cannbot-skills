# 量化数学模型（语言中立）

> **定位**：量化类算子的语言中立数学模型：仿射量化（real-quant / fake-quant，含 scale/zp 与 min/max args 两个变体）、反量化（dequant）、MX 量化概念与量化粒度模型。kernel/tiling 落地实现见适配层（ascendc：[../adapters/ascendc/static-quant-kernel.md](../adapters/ascendc/static-quant-kernel.md)、[../adapters/ascendc/broadcast-quant-kernel.md](../adapters/ascendc/broadcast-quant-kernel.md)、mx 系列）；场景路由见 [../patterns.md](../patterns.md)。
>
> 本文只定义模型与公式；具体语言的 API、TilingKey/TilingData 形态在适配层，不在本文重复。

---

## 1 仿射量化模型（real-quant / fake-quant）

按**参数来源**与**输出形态**分为四支：`scale` / `zero_point` 输入 + 低 bit 输出的 real-quant（§1.1）；`scale` / `zero_point` 输入 + 浮点输出 + mask 的 fake-quant（§1.2）；`min` / `max` / `num_bits` / `narrow_range` 属性驱动 + 浮点输出、无 mask 的 fake-quant（§1.3，TF min/max args 变体）；`scale` / `offset` 属性驱动 + 低 bit 输出的 real-quant（§1.4，AscendQuant 形态）。

### 1.1 Real-quant（输出低 bit）

```
q = round(x / scale) + zero_point
y = clamp(q, quant_min, quant_max)              // 直接落到低 bit
```

### 1.2 Fake-quant（输出仍 float，附 mask）

```
q       = round(x / scale) + zero_point
mask    = (q >= quant_min) AND (q <= quant_max)        // bool / uint8
q_clip  = clamp(q, quant_min, quant_max)
y       = (q_clip - zero_point) * scale                // 反量化回浮点
```

- **mask 输出语义**：mask = `q ∈ [quant_min, quant_max]` 的判定结果，dtype 为 bool（二进制存储 1 byte，uint8 写出直通），shape 与 x 相同。
- **PyTorch 兼容旁路**：`fake_quant_enabled` 为 false 时 `out = x`、`mask = ones_like(x, bool)`；新算子建议显式接收该 attr。ops-nn 的落地方式：aclnn 层在 `fake_quant_enabled < 1` 时直接用 `l0op::ViewCopy`（`out = self.clone()`）与 `l0op::Fill`（mask 全 True）组图，**不启动量化 kernel**，kernel 内不需要旁路分支。
- **round 语义**：与 PyTorch 对齐时 round 为 round-half-to-even；具体语言的舍入模式选择见适配层（ascendc：[../adapters/ascendc/cast-api.md](../adapters/ascendc/cast-api.md)）。

### 1.3 Fake-quant（TF min/max args 变体，输出仍 float，无 mask）

`min` / `max` / `num_bits` / `narrow_range` 全部是属性，只有一个数据输入，输出单 `y`、**没有 mask**，无广播；主范式为 **Elementwise**。完整模型、Nudge 公式、舍入子口径、不变量与判别义务见 [fake-quant-minmax.md](fake-quant-minmax.md)。

| 维度 | §1.2（scale/zp + mask） | §1.3（TF min/max args） |
|------|------------------------|-------------------------|
| 参数化 | `scale` / `zero_point`（输入张量或常量） | `min` / `max` / `num_bits` / `narrow_range`（属性） |
| 主范式 | Broadcast（场景 A；Quantization 只提供量化增量） | Elementwise（单输入、无广播） |
| 输出 | `y` + `mask` | 只有 `y` |
| 零点 | 传入的 `zero_point` | Host Nudge 得到 `nudged_zp` / `quant_zero` |
| 端点 | `quant_min` / `quant_max` | `nudged_min` / `nudged_max` |
| 典型实现 | PyTorch `fake_quantize_per_tensor_affine` / `FakeQuantize` | TensorFlow `fake_quant_with_min_max_args` / CANN `FakeQuantWithMinMaxArgs` |

选择规则：**属性驱动 + 单输入 + 无 mask + 无广播** → §1.3；**scale/zp 输入或带 mask** → §1.2；`min`/`max` 为输入张量 → 不是本变体，按场景 A/B/C 路由。

### 1.4 Real-quant（属性驱动，AscendQuant 形态，输出低 bit）

`scale`、`offset`、`round_mode`、`dst_type`（可选 `sqrt_mode`）全部是属性，只有一个数据输入 `x`，无广播、无归约；主范式 **Elementwise**，由 [../patterns.md](../patterns.md) §1 Step 0 进入，不进场景 A/B/C。

```
scale_eff = scale × scale   if sqrt_mode else scale     # host 侧折算；sqrt_mode=true 表示属性给的是 √scale
q         = x × scale_eff + offset                     # fp32 中间精度，乘法而非除法
y         = CAST_{dst_type, round_mode}(q)             # 量化范围由 Cast 的 SatMode 饱和到 dst 类型，不另做 clamp
```

| 项 | 取值（以 ops-nn `ascend_quant` 为例） |
|------|------|
| `x` dtype | fp16 / fp32 |
| `dst_type` | int8 / int4 / hifloat8 / fp8_e5m2 / fp8_e4m3fn，必须与 `y` dtype 一致 |
| `round_mode` | int8 / int4：Round / Floor / Ceil / Trunc；hifloat8：Round / Hybrid；fp8：仅 Round（RINT） |
| `scale` / `offset` | 有限浮点属性；host 写入 TilingData，kernel 以标量 `Muls` / `Adds` 使用（见适配层 VF-07） |
| Cast 链 | int8：fp32 → int16 → half → int8 三跳；int4：… → half → int4x2；float8 / hifloat8：fp32 一跳，且需关闭溢出饱和（`fp8-overflow-ctrl`） |

与 §1.1 的区别：§1.1 的 scale / zero_point 是**输入张量**且公式为**除法** `x / scale`；本变体**属性驱动**且为**乘法** `x × scale`。两者公式不可互换，判定时看 spec 的参数来源与公式符号。

---

## 2 反量化模型（dequant）

外部输入 scale（weight_scale / activate_scale）将量化数据反量化为浮点，支持可选 bias。根据输入组合提供四类数学变体，所有变体内部统一使用 float32 中间精度：

| 变体 | 输入组合 | 公式 |
|------|---------|------|
| 1 | 仅 weight_scale | `y[m, n] = CAST_RINT(x[m, n] × weight_scale[n])` |
| 2 | weight_scale + activate_scale | `y[m, n] = CAST_RINT(x[m, n] × weight_scale[n] × activate_scale[m])` |
| 3 | + int32 bias（先加后乘） | `y[m, n] = CAST_RINT((x[m, n] + bias[n]) × weight_scale[n] × activate_scale[m])` |
| 4 | + float bias（先乘后加） | `y[m, n] = CAST_RINT(x[m, n] × weight_scale[n] × activate_scale[m] + bias[n])` |

**通用形式**：不带 bias 的仿射反量化 `y = CAST_RINT((x − zp) × scale)` 在代数上等价于变体 3 取 `bias = −zp`（先加后乘）；ops-nn 中没有单独的 `(x − zp) × scale` 算子，同族反量化还有 `AscendDequant`（int32 × `deq_scale`（fp16 / uint64），属性 `sqrt_mode` / `relu_flag` / `dtype`）与 `Dequantize`（TF 风格：qint 输入 + `min_range` / `max_range` + `mode`），本目录未沉淀其实现。

**dtype 推导**：

| 输入 | dtype | shape | 说明 |
|------|-------|-------|------|
| x | int32 | [M, N] | 量化后 INT32 数据 |
| weight_scale | bf16 / fp32 | [N] | per-channel 量化系数，沿 N 广播 |
| activate_scale | fp32（可选） | [M] | per-row 量化系数，沿 M 广播 |
| bias | bf16/fp16/fp32/int32（可选） | [N] | 偏置项，沿 N 广播 |
| y | fp16 / bf16 | [M, N] | ws=fp32→fp16, ws=bf16→bf16 |

---

## 3 MX 量化概念模型

MX（Microscaling）量化：scale 由 kernel 动态计算，走**per-block 共享指数 + E8M0 编码**，输出 FP4 / FP8。

### 3.1 基本概念

- **per-block**：沿一个量化轴，每 `B`（blockSize）个元素共享 1 个 E8M0 scale 字节。
- **E8M0**：8 位纯指数编码（power-of-two 共享指数），输出 scale dtype 为 E8M0（uint8 存储）。
- **scaleAlg**：共享指数计算方式——`mx-floor`（scaleAlg=0）/ `mx-cublas`（scaleAlg=1，仅 FP8）/ `mx-custom-max`（scaleAlg=2，仅 FP4_E2M1 且 B=32）/ NVFP4（scaleAlg=3：固定 B=16、仅尾轴、K 须为偶、x 为 fp16/bf16、E2M1、`dst_type_max=0`；本目录未沉淀其实现）。注意 host 侧对 scaleAlg=2 并不按输出类型拒绝：`dst_type_max` 不属于 FP4 取值时编码为 calcMode=3，与 scaleAlg=1 同走 ceil 语义，详见适配层 `mx-quant-tail-axis-fp8.md` §3.5。
- **约束**：MX 当前只覆盖单轴 per-block；多轴 / per-tensor mx / per-channel mx 不支持。

### 3.2 合轴视图与记号

所有 MX 模板先合轴得到三段视图，再进一步拆出工作视图：

| 维度 | 记号 | 计算 |
|------|------|------|
| 量化轴前 | `P = preAxisSize` | ∏ xShape[0 .. axis-1] |
| 量化轴 | `Q = quantAxisSize` | xShape[axis] |
| 量化轴后 | `M = postAxisSize` | ∏ xShape[axis+1 .. end]（尾轴时 = 1） |

辅助量：

| 记号 | 含义 |
|------|------|
| `B` | blockSize；若 Q < B 则夹紧为 Q |
| `K` | blockNumInAxis = ceil(Q / B)，量化轴沿 B 拆出的 block 个数 |
| `tailB` | 量化轴最后一个 block 实际长度（用于补尾） |
| `isTailAxis` | 量化轴是不是最后一维 |

**关键不变量**：1 个 `(1×B)` block ↔ 1 个 E8M0 scale 字节；量化 block 数为奇数时需补偶（2-pack 约束）。

### 3.3 场景分类

| 场景 | 条件 |
|------|------|
| 尾轴 + B=32 | 量化轴为尾维且 blockSize=32（含 Q<32 夹紧） |
| 非尾轴 大尾 | 非尾轴且 M 超出单次 UB 可容纳量 |
| 非尾轴 小尾 | 非尾轴且 M 可整放 UB、满足优化准入（B=32、M∈[64,128]） |
| 尾轴非 32 / 其他 | 通用兜底路径 |

落地实现（三模板 A/B/C 与 FP8 特化）见适配层：[../adapters/ascendc/mx-quant-tiling.md](../adapters/ascendc/mx-quant-tiling.md)、[../adapters/ascendc/mx-quant-kernel.md](../adapters/ascendc/mx-quant-kernel.md)、[../adapters/ascendc/mx-quant-tail-axis-fp8.md](../adapters/ascendc/mx-quant-tail-axis-fp8.md)。

---

## 4 量化粒度模型

静态量化按 scale 的 shape 与量化轴位置分四类粒度（scale 来自外部输入）。§1.3 与 §1.4 两个属性驱动变体固定为 PT（per-tensor），不参与本节的 scale/zp 粒度判定。

判定只看 **scale 的元素个数**与**量化轴位置**（与 ops-nn `fake_quant_affine_cachemask` 的 `SelectMode` 一致；axis 先规整到 `[0, rank)`，越界拒绝）：

```
if (scale.numel <= 1)             → PER_TENSOR     (PT)
elif (axis == xRank - 1)          → PER_CHANNEL    (PC，运行时可降级 PC_NDDMA)
else                              → PER_HEAD       (PH)
```

准入校验（host，`CheckShape`）：

| 情形 | 要求 |
|------|------|
| `scale.numel > 1`（PC / PH） | `scale.numel == x[axis]` 且 `zp.numel == x[axis]`（zp 必须与 scale 同为逐通道） |
| `scale.numel <= 1`（PT） | zp 允许 `numel == 1` 或 `numel == x[axis]`（scale 为标量时 zp 仍可逐通道） |

| 粒度 | 触发条件 | scale/zp 形态 |
|------|---------|---------------|
| PT（per-tensor） | `scale.numel <= 1` | 标量，整核共享一个 scale；zp 可为标量或逐通道（见上表） |
| PC（per-channel） | `scale.numel == x[-1]`，量化轴 = 尾轴 | 长度 tailDim 向量，沿尾轴量化；zp 同形 |
| PH（per-head） | `scale.numel == x[axis]`，量化轴 ∈ 中间维 | 长度 axisDim 向量，沿中间维量化；zp 同形 |
| PC_NDDMA | PC 的运行时降级（尾轴 < 1 个 ub-block 时），非用户决策 | 同 PC |

其他动态量化（scale kernel 内算、非 mx 公式族）的粒度：per-tensor / per-axis（reduce=尾轴）/ per-axis（reduce=非尾轴），当前为占位分支。

---

## 5 方向与输出

| 方向 | 输出 | 附加输出 |
|------|------|---------|
| real-quant（§1.1，scale/zp 输入） | 低 bit（int8 / uint8 / int4 / int32 / fp8_e4m3fn / fp8_e5m2 等） | — |
| real-quant（§1.4，scale/offset 属性） | int8 / int4 / hifloat8 / fp8_e5m2 / fp8_e4m3fn（由 `dst_type` 决定） | — |
| fake-quant（§1.2，scale/zp） | 与输入同 dtype 的浮点 | mask（bool） |
| fake-quant（§1.3，TF min/max args） | 与输入同 dtype 的浮点 | —（无 mask） |
| dequant | fp16 / bf16 | — |
| dynamic mx | FP4 / FP8 | mxScale（E8M0） |

- fp8 / hifloat8 输出依赖 `fp8-overflow-ctrl` 谓词描述的平台行为（见 [capability-contract.md](capability-contract.md)）。
- 算子卡片与问诊流程见 [intake-checklist.md](intake-checklist.md)。
