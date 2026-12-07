# Fake-quant：TF min/max args 变体（语言中立）

> **定位**：属性驱动的 per-tensor 假量化模型。`min` / `max` / `num_bits` / `narrow_range` 全部来自 OpDef 属性，只有 `x` 一个数据输入，输出单 `y`（与输入同 dtype 的浮点）、**没有 mask**。
>
> **归属**：主范式 **Elementwise**（shape 相同、逐元素、无广播）；Quantization 只提供量化增量知识。由 [../patterns.md](../patterns.md) §1 Step 0 判定，**不进**静态量化场景 A（Broadcast）、MX 场景 B 或动态 Reduce 场景 C。
>
> **权威**：数学语义与数值口径以调用方冻结的 `spec.yaml` 为唯一权威。TensorFlow / Eigen 参考实现只用于解释语义，**不是逐位 oracle**；不同实现的舍入、零点写法与 NaN 策略可以不同（见 §5）。
>
> **并列变体**：`scale` / `zero_point` 输入 + mask 输出的 PyTorch 风格变体见 [quant-model.md](quant-model.md) §1.2。

---

## 1 适用判定

同时满足以下条件时选用本变体：

1. 只有一个数据输入 `x`；没有 `scale` / `zero_point` / 逐块量化参数之类的输入张量。
2. 量化参数全部是标量属性：`min`、`max`、`num_bits`、`narrow_range`。
3. `x` 与 `y` 的 shape 完全相同，无广播、无归约、无跨元素依赖，`broadcast.kind = none`。
4. 输出只有 `y`；**不产生 mask**，也不接受 `fake_quant_enabled` 之类的旁路属性（除非 spec 显式扩展）。

典型算子：TensorFlow `tf.quantization.fake_quant_with_min_max_args`；CANN `FakeQuantWithMinMaxArgs`（`quant/fake_quant_with_min_max_args`）。

**不适用**（走其它变体或范式）：

| 形态 | 差异 | 去向 |
|------|------|------|
| `fake_quant_with_min_max_vars` / `_vars_per_channel` | `min` / `max` 是输入张量，可能逐通道、可能需广播 | Step 1 → 场景 A（Broadcast）或按 Reduce 场景；设备侧 Nudge 的落地口径见 §10 |
| PyTorch `fake_quantize_per_tensor_affine` / `FakeQuantize` 模块 | `scale` / `zero_point` 参数化，可带 mask 输出 | [quant-model.md](quant-model.md) §1.2 |
| MX 量化 | per-block 共享指数 E8M0，输出 FP4/FP8 | 场景 B |
| 反量化 | 输入为低 bit 整数，输出浮点 | [quant-model.md](quant-model.md) §2 |

**选择依据是属性和输入形态，不是算子名或 category**。同名算子在不同框架下的参数化可能不同，必须回到 `spec.yaml` 的输入/属性/公式核对。

---

## 2 属性、支持域与错误

### 2.1 属性

| 属性 | 类型 | 默认值（CANN IR） | 约束 |
|------|------|------------------|------|
| `min` | float | -6.0 | 有限，且 `min < max` |
| `max` | float | 6.0 | 有限，且 `max > min` |
| `num_bits` | int | 8 | `[2, 16]` |
| `narrow_range` | bool | false | true 时 `qmin = 1`，false 时 `qmin = 0` |

默认值是 IR/算子契约的一部分；其它框架的默认值不自动适用。

### 2.2 数据

- `x`：TF / CANN 公开形态为 `float32`、Format ND（连续、无负 stride）、rank 1~8（参考实现以 `MIN_RANK/MAX_RANK` 显式拒绝 rank 0 与 rank > 8）；`y` 与 `x` 同 shape、同 dtype。
- 空 Tensor（`numel == 0`）：返回同 shape 空输出，不启动 kernel。
- 其它 dtype（fp16 / bf16 / int8）不属于本变体的默认支持域；若 spec 要扩展，必须同时补齐 Cast、舍入和精度契约，不能直接套用 fp32 公式。可参照的已验证做法来自 ops-nn `fake_quant_affine_cachemask` 对 fp16 / bf16 `x` 的处理（`D_T_X ∈ {FLOAT16, BF16}`）：搬入后升 fp32 计算，Nudge / 量化常量仍在 host 以 fp32 计算，末尾 `Cast<T, float, {RINT, SAT}>` 以 `DIST_PACK_B32` 写回。该做法有源码依据，但 min/max args 变体本身尚无 fp16 / bf16 的已验证实现，落地前须补设备验证（含 `.5` 边界与饱和用例）。

### 2.3 非法输入

| 条件 | 处置 |
|------|------|
| `x` / `y` dtype 非 spec 声明 | `dtype_not_supported`（或 spec 对应错误码） |
| `min >= max`、`min`/`max` 非有限 | `attribute_value_out_of_range` |
| `(max - min)` 在计算精度下溢出为 inf | `attribute_value_out_of_range` |
| `scale = (max-min)/(qmax-qmin)` 下溢为 0，或 `scale_inv` 溢出 | `attribute_value_out_of_range` |
| `num_bits` 不在 `[2, 16]` | `attribute_value_out_of_range` |
| 输出 shape 与输入不一致 | `shape_mismatch`（仅当 spec 声明该错误码） |

所有校验必须在输出分配和设备启动**之前**完成。

---

## 3 Host 侧 Nudge 预计算（与输入数据无关）

全部常量按 spec 声明的计算精度（TF/CANN fp32 路径为 fp32）计算：

```text
qmin = 1 if narrow_range else 0
qmax = 2**num_bits - 1

scale     = (max - min) / (qmax - qmin)
scale_inv = (qmax - qmin) / (max - min)          # 独立除法，不用 1/scale
zp_from_min = qmin - min / scale                 # 用除法，不乘 scale_inv

nudged_zp = clamp(round_half_away(zp_from_min), qmin, qmax)
            # 严格 < qmin 取 qmin，严格 > qmax 取 qmax；区间内用 half-away 取整

nudged_min = (qmin - nudged_zp) * scale
nudged_max = (qmax - nudged_zp) * scale

quant_zero = floor(-nudged_min * scale_inv + 0.5)   # 由 nudged_min 重算，不直接复用 nudged_zp
```

要点：

1. `scale_inv` 必须是独立除法；用 `1/scale` 会引入二次舍入，属于可判别错误（见 §7）。
2. `zp_from_min` 用除法；乘 `scale_inv` 会改变舍入路径。
3. `nudged_zp` 的取整是 half-away（`std::round` 语义），不是 half-even。
4. 裁剪用开区间判定（严格 `<` / `>`），边界点走取整而不是直接置边界。
5. `quant_zero` 由 `nudged_min` 重算并后移，避免复用 `nudged_zp` 引入的系统性偏差。
6. `nudged_min <= 0 <= nudged_max` 恒成立（由 `qmin <= nudged_zp <= qmax` 推出）；区间跨 0 时 `x == 0` 落在范围内并映射为 0。`quant_zero` 是整数，网格精确时 `nudged_min = -quant_zero * scale`。

---

## 4 逐元素前向

### 4.1 冻结写法（零点后移，推荐）

```text
clamped = clamp(x, nudged_min, nudged_max)                 # 比较 + 选择，不用 min/max
q       = floor((clamped - nudged_min) * scale_inv + 0.5)  # int32
y       = (q - quant_zero) * scale                         # floor 后再相减；q 与 quant_zero 均为精确整数
y       = x if isnan(x) else y                             # NaN 直通
```

要点：

- 截断必须用 **Compare + Select**（或等价的 NaN 安全写法），不要用 `min` / `max` 指令：部分实现会吞掉 NaN，导致 NaN 无法直通。
- `q` 用 int32（或等价整数类型）承载；`q ∈ [0, qmax-qmin]`。
- `floor(z + 0.5)` 是 half-up。由于截断保证 `z = (clamped - nudged_min) * scale_inv >= 0`，它在该域内与 half-away 等价；**不能**把它外推到可能为负的 `z`（那种场景要用显式 half-away 取整）。
- **`-quant_zero` 必须在 `floor` 之后做**：`q` 与 `quant_zero` 都是精确整数（绝对值远小于 2^24），在 int32 域相减与 Cast 回 fp32 后相减逐位等价（两种参考实现均取后者：`Cast<int32, FLOOR>` → `Cast<float, int32>` → `Adds(-quant_zero)`）。把它前移进 `floor` 前的浮点式（`floor(z - quant_zero + 0.5)`）在 `num_bits=16` 时会被 fp32 ULP 吞掉小数位，产生可观测偏差（见 §7）。
- NaN 判定可以用 `x != x`（自比较不等）或语言提供的 `isnan`；NaN 必须在浮点→整数转换之前**净化**（替换为 0 后末尾恢复）或**隔离**（参考实现做法：Compare+Select 截断保留 NaN → `Cast<int32, FLOOR>` 把 NaN 变为 0 → 末尾 `Select(x, y, nanMask)` 恢复），避免非法转换影响输出。
- `±Inf` 经截断落到 `nudged_min` / `nudged_max` 对应格点。

### 4.2 等价的偏移写法

```text
y = q * scale + nudged_min
```

由 `nudged_min = -quant_zero * scale`（网格精确时）可知它与 `(q - quant_zero) * scale` 代数等价。它是 TF / 早期 CANN TBE 实现的常见写法，但最终采用哪种写法以及运算顺序必须由 spec 冻结；不同写法在 fp32 下可能有 1 ULP 级差异。

---

## 5 舍入与零点写法的子口径

同一个“TF 风格”语义，在不同实现里有三套可判别的数值口径。变体文档必须固定采用哪一套，不能混用：

| 子口径 | Host `nudged_zp` | 设备逐元素取整 | 零点处理 | 备注 |
|--------|------------------|----------------|----------|------|
| TF / Eigen 参考 | `std::round`（half-away） | `nearbyint`（默认 half-even） | 偏移写法 `q*scale + nudged_min`；部分版本把 `qmin` 烘焙进偏移，以实际源码为准 | 语义参考，不是逐位 oracle；NaN 行为不保证与本变体一致 |
| CANN A5 / ops-nn（冻结 spec 口径） | `std::round`（half-away） | `floor(z + 0.5)`（half-up，域内等价 half-away） | `(q - quant_zero) * scale`，floor 后相减（Cast 回 fp32 后 `Adds(-quant_zero)`，与 int32 域相减逐位等价） | 推荐口径；独立 `scale_inv`；NaN 末尾 `Select` 直通 |
| 早期 CANN TBE | `(zp_from_min + 0.5) // 1` 类写法 | `floor` | 偏移写法；用 `1/scale` | 历史实现，不应作为新算子依据 |

结论：

- **代数等价不代表逐位相同**。三套口径在 `num_bits=16`、`.5` tie、负值 `zp_from_min` 等场景会产生可判别差异。
- 以 spec 冻结的公式与运算顺序为准；不要因为“TF 也是这样”就替换成另一套口径。
- 如果 spec 只写了语义而没有固定舍入/零点写法，必须在设计阶段补成明确契约，并给出可物化的判别用例（见 §7）。

---

## 6 不变量与边界

| 不变量 / 边界 | 内容 |
|---------------|------|
| 输出范围 | `y ∈ [min - scale/2, max + scale/2]`（Nudge 只把端点移到最近格点） |
| 零映射 | 区间跨 0 时 `x == 0 ⇒ y == 0`（Nudge 的核心性质） |
| 幂等 | `f(f(x)) == f(x)`（第一次输出已在格点上） |
| NaN | 输出 NaN（位置一致） |
| `+Inf` / `-Inf` | 截断到 `nudged_max` / `nudged_min` 对应格点 |
| 空 Tensor | 返回同 shape 空输出，不启动 kernel |
| `num_bits=2` / `16` | 位宽下界/上界，量化格点数分别为 4 / 65536 |
| `narrow_range=true` | `qmin=1`，量化域为 `[1, 2^num_bits-1]` |
| 确定性 | 纯逐元素、无归约、无累加顺序问题；同一输入可重复得到同一输出 |

`min` 与 `max` 的「三区间调整规则」（`0 < min < max`、`min < max < 0`、`min <= 0 <= max`）是 TensorFlow 文档对 Nudge 的一种描述方式；本变体统一使用 §3 的通用 Nudge 公式，不按三区间分支实现。

---

## 7 精度与判别义务

### 7.1 主参考

- 使用独立 CPU 主参考，按冻结 spec 的公式与运算顺序逐步实现；主参考不得导入被测算子或设备库。
- Host 属性必须先量化到 spec 声明的精度（fp32 路径即 `float(np.float32(v))`）再参与高精度计算；否则 `min` / `max` 的非 fp32 精确值会让 `nudged_zp` / `quant_zero` 偏一个格点。
- 比较策略沿用调用方的精度契约；本变体只固定数学语义，不自行选择容差。

### 7.2 必须可判别的错误实现

| 错误实现 | 可物化构造 | 判别依据 |
|----------|------------|----------|
| 用 `1/scale` 代替独立 `scale_inv` | 取使 `1/scale` 与 `scale_inv` 舍入不同的合法属性 | 逐元素结果或格点偏移超出容差 |
| 把 `quant_zero` 前移进 `floor` 前的浮点式 | `min=-6, max=6, num_bits=16`，`x=-6.0`（或普通值 `-3.0028841495513916`） | fp32 吞小数，`rel` 可达 `3e-5` 量级，超过 `1e-6` |
| Host `nudged_zp` 用 half-even 代替 half-away | `min=-2.5, max=0.5, num_bits=2`（`zp_from_min=2.5`） | `nudged_min` / `nudged_max` 整体偏一个格点，`y` 最大差 `1.0` |
| 截断用 `min/max` 指令代替 Compare+Select | 输入含 NaN | NaN 被吞或提前进入整数转换 |
| 属性未先量化到 fp32 | `min=-0.7, max=0.3, num_bits=8` 一类非 fp32 精确值 | `quant_zero` 偏 1，逐元素差一个量化步 |

> 不要在没有探针的情况下宣称某个子项“不可物化”或“逐位等价”；上述构造已证明它们是可观测的。若确实无法用公开输入表达，按调用方的阻塞/交接协议记录，不要默默降级为源码 review。

---

## 8 与相邻变体的关系

| 变体 / 范式 | 与本变体的区别 | 入口 |
|-------------|----------------|------|
| scale/zp + mask 的 fake-quant | 参数来自输入张量，带 mask，round-half-even | [quant-model.md](quant-model.md) §1.2 |
| `_vars` / `_vars_per_channel` | `min` / `max` 为输入张量，可能广播/逐通道 | 场景 A（Broadcast） |
| MX 量化 | per-block 共享指数 E8M0，输出 FP4/FP8 | 场景 B |
| 反量化 | 低 bit 输入 → 浮点输出 | [quant-model.md](quant-model.md) §2 |

本变体固定为 **PT（per-tensor）**：没有 `scale` / `zero_point` 输入，不参与 `quant-model.md` §4 的 scale/zp 粒度判定。

---

## 9 语言适配与参考

### 9.1 通用层与适配层的分工

- §3 / §4 的公式与不变量是**语言中立**的，所有语言都必须遵守。
- 具体语言的实现增量（Cast 指令与舍入模式、Compare/Select 写法、VF/寄存器组织、对齐与切分、NaN 净化或隔离位置）由对应适配层提供。
- 有该语言适配层时，先读其 `index.md` 再按需展开；**不得**把其他语言的适配层当作本语言的实现依据。

### 9.2 AscendC

- **本变体在 AscendC 上的切分、TilingData、Buffer/同步与 VF 形态以 [../adapters/ascendc/example/fake_quant_with_min_max_args_package/README.md](../adapters/ascendc/example/fake_quant_with_min_max_args_package/README.md) 为准**（ops-nn arch35 移植：Host Nudge H1–H5、`CalcTiling`、RegBase Kernel、UT）：一维拉平；`blockFactor` 按 8 元素（32B）对齐、`baseLen` 对齐 64；`TQue` 双缓冲、顺序 CopyIn→Compute→CopyOut；VF 为具名 `__simd_vf__` + `asc_vf_call`（KERNEL-12）；10 字段 TilingData（含 5 个 Nudge 标量）；workspace 0。哪些 static-quant / Elementwise 条款适用见 [../adapters/ascendc/index.md](../adapters/ascendc/index.md) §2.1。
- [../adapters/ascendc/static-quant-kernel.md](../adapters/ascendc/static-quant-kernel.md) 只提供场景 A（scale/zp 输入）的框架；其 §9 fake-quant 专项是 **scale/zp + mask** 变体，与本变体不是同一模型，不得套用。
- Cast 与舍入模式见 [../adapters/ascendc/cast-api.md](../adapters/ascendc/cast-api.md)、[../adapters/ascendc/cast-vf.md](../adapters/ascendc/cast-vf.md)；VF 组织见 [../adapters/ascendc/vf-microapi-patterns.md](../adapters/ascendc/vf-microapi-patterns.md)；公共约束见 [../adapters/ascendc/common-constraints.md](../adapters/ascendc/common-constraints.md)。

### 9.3 CANNBotDSL

- DSL 适配层见 [../adapters/dsl/index.md](../adapters/dsl/index.md)：能力真值、Host 启动与 baseLen/blockFactor 切分、RingBuffer/VF 链与陷阱已沉淀；DSL example 是 AscendC example 的逐项翻译（切分常量与指令顺序一致：NaN 仅末尾 `vselect` 恢复、floor 后 fp32 域减 `quant_zero`）。其他量化场景按该入口声明补证。
- Nudge 公式、舍入子口径与判别义务仍以本文件为准；不得套用 AscendC 的 TilingData、TilingKey、OpDef 或 C++ Kernel 结构。
- 能力谓词（`vl-fp32`、`ub-block`、`ub-capacity`、`core-num` 等）按 [capability-contract.md](capability-contract.md) 表达，DSL 真值见 [../adapters/dsl/capability-mapping.md](../adapters/dsl/capability-mapping.md)。

### 9.4 参考实现

| 来源 | 用途 | 注意 |
|------|------|------|
| TensorFlow `fake_quant_with_min_max_args` / Eigen functor | 语义与 Nudge 参考 | 不是逐位 oracle；`nearbyint` 与 NaN 行为需按实际版本核对 |
| CANN `quant/fake_quant_with_min_max_args`（ascend950 arch35） | Host Nudge + 内核指令链的工程参考 | 以冻结 spec 为准；其实现包含 NaN 直通与 floor 后零点后移 |
| 本目录 `example/fake_quant_with_min_max_args_package` | 本变体的 AscendC 代码级参考（ops-nn arch35 移植 + review 合规改造） | 与 §3/§4 对应；改造清单见包内 README §6 |
| [../adapters/dsl/index.md](../adapters/dsl/index.md) | 本变体的 CANNBot-DSL 落地 | 能力映射 / Host 启动 / VF 链 / 陷阱；不复制 AscendC API |
| [../adapters/dsl/example](../adapters/dsl/example/README.md) | 本变体的 DSL 代码级参考（AscendC 逐项翻译） | 与 §3/§4 对应 |
| 调用方冻结的 `spec.yaml` / `REQUIREMENTS.md` | 唯一权威 | 与上述参考冲突时以 spec 为准，并记录差异 |

---

## 10 `_vars` / `_vars_per_channel` 变体的落地口径（min / max 为输入张量）

**路由**：`min` / `max` 是输入张量 → 不属本变体，按 [../patterns.md](../patterns.md) Step 1 走场景 A（无 Reduce）。量化模型与 §3 相同（TF Nudge），差别只在 **Nudge 的计算位置**：host 读不到张量值，Nudge 必须在设备侧完成。ops-nn `quant/fake_quant_with_min_max_vars*` 的 arch35 源实现给出两种形态：

| 算子 | 形态 | Nudge 位置与写法（ops-nn arch35） |
|---|---|---|
| `FakeQuantWithMinMaxVars`（per-tensor；`min` / `max` 为标量张量，`x` fp32，属性 `num_bits` / `narrow_range`） | 设备侧标量 Nudge | 每核 `Process` 开头把 min / max 经 32B `TQue` 队列 `DataCopyPad` 搬入，`GetValue(0)` 取标量，按 §3 公式在标量代码里算 `scale / invScale / nudged_zp / nudged_min / nudged_max`（`invScale` 独立除法；`nudged_zp = RoundHalfAwayFromZero(zp)` 后裁剪到 `[qmin, qmax]`），再进入逐元素循环；`max == min` 走全零输出分支（`allZeros_`）。该实现未重算 `quant_zero`，用 `nudged_min / nudged_max` 配合 int32 中间量（`CAST_FLOOR` / `CAST_ROUND`）完成取整 |
| `FakeQuantWithMinMaxVarsPerChannel`（逐通道；`min` / `max` 为通道向量） | VF 内向量化 Nudge | 每个 channel 的 Nudge 全部在寄存器里完成（源码为 `__VEC_SCOPE__`，生成时按 KERNEL-12 移入具名 `__simd_vf__`）：`scale = (max − min) / qRange`（用除法，不乘 `1/qRange`）；`(max − min)` 溢出为 inf 时改用防溢出分解 `scale = max/qRange − min/qRange`；`|scale| < FLT_MIN_NORMAL`（含 `max == min`）判为退化通道，`scaleSafe = 1`、输出乘 `keep = 0` 清零；`invScale = qRange / (max − min)`（独立除法）；`zp_from_min = qmin − min / scaleSafe`（除法）；`nudged_zp = floor(clip(zp_from_min, qmin, qmax) + 0.5)`；`nudged_min / nudged_max = (qmin / qmax − nudged_zp) × scaleSafe`；`invQuantRange` 由 host 预算下发。Buffer 只保留 x / y / min / max 四个双缓冲队列 |

**设计要点**：

- Nudge 公式与 §3 一致，但设备侧必须处理 host 侧不会遇到的三类数值情形：`(max − min)` 溢出、退化通道（量程为 0 或次正规）、倒数落入次正规区（FTZ 清零后整通道坍缩到 `nudged_min`）。逐通道变体对三者的处理见上表，新算子需逐项对照源码（`fake_quant_with_min_max_vars_per_channel.h` 阶段 2 注释）。
- 本目录未把这两个算子作为 example 收录，上述口径只到"阶段划分 + 关键分支"粒度，逐段指令以源码为准。
