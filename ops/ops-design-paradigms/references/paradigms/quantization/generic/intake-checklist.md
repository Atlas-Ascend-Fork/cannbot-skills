# Quant 算子轻量问诊清单（Intake Checklist）

> **定位**：量化路由的 Step 0 问诊展开。通过三轮问诊收窄到具体知识入口；不取代需求分析主流程，只负责把分类 / 粒度 / dtype·公式·原型三件事落实到一份**算子卡片**里，作为后续设计的输入上下文。
>
> **执行原则**：每轮一次问诊，用户回复明确后再进下一轮；模糊回复（"应该是…"、"差不多"、"按建议"）必须追问一次，**不允许默认假设**。问诊流程见 [../patterns.md](../patterns.md) §1 场景判定。
>
> **属性驱动 fake-quant 不适用本清单**：`fake_quant_with_min_max_args` 一类算子（`min` / `max` / `num_bits` / `narrow_range` 全为属性、无 `scale` / `zero_point` 输入、无 mask、无广播）按 [fake-quant-minmax.md](fake-quant-minmax.md) 直接落模型，不要走 Q1 的 A/B/C 问诊。

---

## 问诊三轮总览

| 轮次 | 主题 | 决定什么 |
|------|------|---------|
| **Q1** | 子分类：静态 / 动态（非 mx）/ 动态 MX | 进入 §Q2 对应分支，决定主知识文档集合 |
| **Q2** | 量化粒度 | 在子分类内选模板（PT/PC/PH 或 per-block 单轴） |
| **Q3** | dtype + 公式 + 原型细节 | 落算子卡片，确认 scaleAlg / y dtype / inputs·outputs·attrs |

---

## Q1：子分类（必问，三选一）

| 选项 | 判定线索 | 后续 |
|------|---------|------|
| **A. 静态量化 / 反量化** | scale / zp / weight_scale / activate_scale / bias 来自**输入 tensor**（host 不动态算）；典型：Quantize（scale/zp 为张量）/ FakeQuantAffineCachemask；反量化 DequantBias（int32 → fp16/bf16）。**AscendQuant 的 scale / offset 是属性**，不属本类，走 [../patterns.md](../patterns.md) Step 0 的属性驱动 real-quant | 进入 Q2-A（反量化按 [quant-model.md](quant-model.md) §2 四变体选型，不走 PT/PC/PH 粒度问诊，直接到 Q3）；知识入口：[quant-splitting.md](quant-splitting.md) + [../adapters/ascendc/static-quant-tiling.md](../adapters/ascendc/static-quant-tiling.md) + [../adapters/ascendc/static-quant-kernel.md](../adapters/ascendc/static-quant-kernel.md)；反量化另加 [../adapters/ascendc/broadcast-quant-kernel.md](../adapters/ascendc/broadcast-quant-kernel.md) |
| **B. 动态 MX 量化** | scale 由 kernel 动态算出且走**共享指数 + E8M0 编码**；y 输出 FP4 / FP8；典型：DynamicMxQuant / SwigluMxQuant / RmsNormDynamicMxQuant / DynamicDualLevelMxQuant | 进入 Q2-B；知识入口：mx 三件套（[mx-quant-tiling](../adapters/ascendc/mx-quant-tiling.md) / [mx-quant-kernel](../adapters/ascendc/mx-quant-kernel.md) / [mx-quant-tail-axis-fp8](../adapters/ascendc/mx-quant-tail-axis-fp8.md)，均 MUST） |
| **C. 其他动态量化** | scale kernel 动态算但**非** mx 公式族（absmax / minmax / percentile / per-token 等）；输出多为 int8 | 进入 Q2-C（占位：切分骨架可复用 MX 模板 A/B 的模型，公式插槽自实现） |

**模糊回复追问模板**：

- "scale 是从输入 GM 读，还是 kernel 内部算出来写到输出 GM？" → 区分 A vs B/C
- "y dtype 是 FP4 / FP8 / E8M0，还是 int8 / int4？" → FP4·FP8·E8M0 → B；int8·int4 → A 或 C
- "scale 的编码是共享指数（power-of-two，E8M0）还是 fp32/fp16 直接存？" → 共享指数 → B

---

## Q2：量化粒度（按 Q1 结果分支问）

> 不同子分类的合法粒度不同，**只列对应子分类支持的选项**，避免用户在不支持的组合上浪费选择。

### Q2-A（Q1=静态）

| 选项 | 含义 | scale.numel 与 axis | 后续模板 |
|------|------|--------------------|---------|
| **per-tensor (PT)** | 单标量 scale | `scale.numel == 1` | PT 路径，`1 × baseLen` 一维 UB（[quant-splitting.md](quant-splitting.md) §4.1） |
| **per-channel (PC)** | 沿尾轴向量 scale | `scale.numel == tailDim`，axis = rank-1 | PC 路径，`baseN × baseLen` 二选一 UB（§4.2）；尾轴 < 32B 时由 host 自动降级 PC_NDDMA 模板 |
| **per-head (PH)** | 沿中间轴向量 scale | `scale.numel == midDim`，axis ∈ 中间维 | PH 路径，三路切核竞争（§4.3） |

> **PC ⇄ PC_NDDMA 是 host 自动降级**，不是用户决策；用户只需声明 PC，host tiling 会按 `量化轴 < 1 个 ub-block && 切合轴` 自动切到 PC_NDDMA 模板（搬运 API 改 NDDMA 多 loop 整块搬运，UB 切分免 cacheline 对齐）。

### Q2-B（Q1=动态 MX）

| 选项 | 含义 | 约束 |
|------|------|------|
| **per-block 单轴** | 沿一个量化轴每 B 个元素共享一个 E8M0 scale | 仅此一档；axis 可为尾轴 (-1) 或非尾轴；blocksize ∈ {32, 32 的倍数 ≤ 1024}；例外：NVFP4（scaleAlg=3）固定 blocksize=16、仅尾轴且 K 为偶 |

> MX 当前只覆盖**单轴 per-block**（见 [quant-model.md](quant-model.md) §3）。多轴 / per-tensor mx / per-channel mx 不在支持范围；若用户提出，回复"不支持，请走通用动态量化或自定义模板"。
>
> 紧接追问两点把模板定下来：
> 1. **量化轴位置**：尾轴 (-1) / 非尾轴 / 任意（两路都要）—— 决定走模板 A / B / C
> 2. **blocksize**：32 / 32 的倍数（具体值） —— B=32 才能解锁模板 C 与扩展 FP4 路径

### Q2-C（Q1=其他动态）

| 选项 | 含义 |
|------|------|
| **per-tensor** | 单标量 scale，kernel reduce 全张量算 absmax/minmax |
| **per-axis（reduce=尾轴，旧名 per-token）** | 沿尾轴 reduce，每行一个 scale |
| **per-axis（reduce=非尾轴，旧名 per-head/per-channel）** | 沿非尾轴 reduce，matrix-based 合轴 |

> 此分支当前知识为占位，回答时显式告知"切分骨架可复用 MX 模板 A/B 模型，公式插槽需按算子公式自实现"。

---

## Q3：dtype + 公式 + 原型细节（落算子卡片）

> 一次多问题并发即可。目标是产出下方"算子卡片"模板每一行都有值（用户回复或列建议+用户审核）。

### Q3.1 必问字段

| 字段 | 选项 / 说明 |
|------|------------|
| **算子原型** | 算子名 + inputs（name:dtype:shape 列表）+ outputs + attrs（axis / blocksize / scaleAlg / roundMode 等） |
| **x dtype** | FP16 / BF16 / FP32 / 全部 |
| **y dtype** | A：int8 / uint8 / int4 / int32 / fp8_e4m3fn / fp8_e5m2 / 同输入（fake-quant） <br> B：FLOAT4_E2M1 (40) / FLOAT4_E1M2 (41) / FLOAT8_E4M3FN (36) / FLOAT8_E5M2 (35) <br> C：int8 / int4 居多 |
| **scale dtype** | A：与算子约定一致（多为 fp32 / fp16） <br> B：E8M0（uint8 编码） <br> C：fp32 |
| **zp 是否存在** | symmetric（无 zp）/ asymmetric（必传 zp） |
| **scale 公式 / scaleAlg** | A：affine_input（用户直接传） <br> B：mx-floor (scaleAlg=0) / mx-cublas (scaleAlg=1，仅 FP8) / mx-custom-max (scaleAlg=2，仅 FP4_E2M1+B=32) / NVFP4 (scaleAlg=3，B=16，仅尾轴) <br> C：absmax / minmax / percentile / 自定义 |
| **roundMode** | rint / floor / ceil / trunc / 算子默认 |
| **算子方向** | real-quant（输出低 bit）/ fake-quant（输出仍 float + mask）/ dequant（低 bit 输入 → fp16/bf16 输出，变体 1~4 见 [quant-model.md](quant-model.md) §2） |
| **前置融合** | none / smooth / rms-norm / add-rms-norm / swiglu / 自定义；MX 融合算子（Swiglu/RmsNorm/AddRmsNorm/DualLevel）走 B 分支并叠加融合策略 |

### Q3.2 算子卡片模板（Q3 收尾贴出，用户回复"是/否/修改"）

```yaml
op_name: <算子名>
category: static | dynamic_mx | dynamic_other   # Q1
granularity: per_tensor | per_channel | per_head | per_block_single_axis  # Q2（PC 在量化轴<32B 时由 host 自动降级 PC_NDDMA）
direction: real_quant | fake_quant | dequant
fusion: none | smooth | rms_norm | add_rms_norm | swiglu | <custom>

prototype:
  inputs:
    - { name: x,     dtype: <fp16|bf16|fp32>, shape: <…> }
    - { name: scale, dtype: <fp32|e8m0|…>,   shape: <…>, optional: <bool> }
    - { name: zp,    dtype: <int8|…>,        shape: <…>, optional: <bool> }   # symmetric 可省
    - …
  outputs:
    - { name: y,         dtype: <int8|fp4_e2m1|fp8_e4m3fn|…>, shape: <…> }
    - { name: out_scale, dtype: <fp32|e8m0>,                  shape: <…>, only: <dynamic|mx> }
    - { name: mask,      dtype: bool,                          shape: <…>, only: <fake_quant> }
  attrs:
    - { name: axis,       type: int,       value: <…> }
    - { name: blocksize,  type: int,       value: <…>, only: <mx> }
    - { name: scaleAlg,   type: int,       value: <0|1|2>, only: <mx> }
    - { name: roundMode,  type: int|enum,  value: <…> }
    - …

formula: |
  <一段或多段等式，描述 scale 计算 + quant/dequant + fake-quant mask；
   按 direction × scaleAlg 组合，例如：
     scale = floor_pow2(absmax(x_block) / Qmax)        # mx-floor
     y     = clamp(round(x / scale), Qmin, Qmax)
     # fake-quant 追加：
     y_fp  = y * scale
     mask  = (Qmin ≤ round(x/scale)) & (round(x/scale) ≤ Qmax)>

routing_target:
  knowledge_entries:
    - <按 Q1+Q2 命中的量化知识文档列表（本目录 generic/ 与 adapters/）；dequant 额外加 broadcast-quant-kernel.md>
  template:  <模板 A / B / C / PT / PC / PC_NDDMA / PH / DequantBias 变体 1~4 等>
  tilingkey_namespace: <如 100-121 / 1xxxx / 2xxxx / 10-12；静态 quant 为 GET_TPL_TILING_KEY 位域，无固定命名空间>
```

### Q3.3 确认要点（用户回复"是"才算通过）

1. inputs / outputs / attrs 列表完整，**没有 ⚠️ 待确认字段**
2. y dtype 与 scaleAlg 在 [quant-model.md](quant-model.md) §3 的约束内一致（如 scaleAlg=1 仅 FP8；scaleAlg=2 仅 FP4_E2M1 + B=32）
3. formula 段对 real-quant / fake-quant / dequant 分支显式写出，不只用"动态量化"等粒度名词
4. routing_target 与 [../patterns.md](../patterns.md) §1 的场景判定能对上

> 任一项不通过 → 不进知识路由，原地补问。

---

## 与主流程的边界

- 本问诊**只产算子卡片 + 路由命中**，不产需求/设计文档
- 算子卡片产出后，其 YAML + formula 段作为后续设计（主范式 + 量化增量知识）的输入上下文；本清单不接管设计主流程
- 卡片缺字段时只是回炉 Q3 补齐，不中止下游
