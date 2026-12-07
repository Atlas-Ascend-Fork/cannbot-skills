# Quantization 范式 AscendC 语言适配层

> **层级**：AscendC 语言适配层（adapters/ascendc/）。语言中立的量化模型与切分算法见 [../../generic/index.md](../../generic/index.md)；范式入口（场景判定/语言路由）见 [../../patterns.md](../../patterns.md)。

## 1 定位

本目录承载量化知识中**强耦合 AscendC 语言/工具链**的内容：VF MicroAPI 与 Cast/搬运 API 用法、静态量化与 MX 量化的 kernel/tiling 落地、公共约束与调试经验。开发语言为 AscendC 时，与通用知识层组合消费；DSL 侧见 [../dsl/index.md](../dsl/index.md)，两者不互相套用 API：

```
量化模型/切分算法（generic/）× AscendC 落地细节（本目录）→ 量化算子设计与代码产出
```

## 2 阅读路径

```
任务流程                        入口文档
──────────────────────────    ───────────────────────────
设计文档承接                 ──►  design-spec.md（DESIGN.md 章节承接/表格模板/一致性检查）
  │
  ▼
问诊与场景归类              ──►  ../../generic/intake-checklist.md
  │
  ▼
公共约束对齐                ──►  common-constraints.md（VF/对齐/多核/平台约束 + 陷阱速查）
  │
  ▼
┌─ 属性驱动的 per-tensor 量化（无 broadcast，Step 0）───────────────┐
│ 主范式   ──► Elementwise：仅取 1D 展平场景模型；切分/缓冲/VF 形态    │
│            不取其适配层条款（见 §2.1）                              │
│ 参考实现 ──► example/fake_quant_with_min_max_args_package/（权威）  │
│            Tiling 常量与公式、10 字段 TilingData、TQue 双缓冲、     │
│            具名 __simd_vf__ + asc_vf_call（KERNEL-12）              │
│ 量化语义 ──► ../../generic/fake-quant-minmax.md §3/§4               │
│            （Nudge 公式、舍入子口径、不变量）                       │
│ 适用条款 ──► §2.1（fake-quant：static-quant / Elementwise 适用性）  │
│ 属性驱动 real-quant（AscendQuant 形态）──► §2.2                     │
└──────────────────────────────────────────────────────────────────┘
┌─ 张量参数静态量化/反量化（场景 A，可能有广播）─────────────────────┐
│ 切分落地 ──► static-quant-tiling.md（TilingKey/TilingData/拆分）  │
│ Kernel   ──► static-quant-kernel.md（偏移参数/循环嵌套/fake-quant）│
│ 反量化   ──► broadcast-quant-kernel.md（行/列广播、多 dtype bias） │
└─────────────────────────────────────────────────────────────────┘
┌─ MX 量化（场景 B）───────────────────────────────────────────────┐
│ MUST 三件套：mx-quant-tiling.md → mx-quant-kernel.md             │
│            → mx-quant-tail-axis-fp8.md（尾轴 BS=32 + FP8）        │
└─────────────────────────────────────────────────────────────────┘
  │
  ▼
VF/Cast/搬运细节（按需）    ──►  vf-microapi-patterns.md / cast-vf.md / cast-api.md / datacopy-regbase-api.md
  │
  ▼
按需专题                    ──►  multi-core-atomic-reduce.md（ReduceSum 输出）/ debug-experience.md（出错反查）
```

### 2.1 Step 0（属性驱动 per-tensor fake-quant）适用/不适用条款

> 裁决依据：[../../patterns.md](../../patterns.md) §4 规则 5——该变体以 [example/fake_quant_with_min_max_args_package/](example/fake_quant_with_min_max_args_package/README.md) 为准；下表"example 口径"列均可在包内源码定位（`op_host/arch35/*_tiling_arch35.cpp`、`op_kernel/arch35/*_regbase.h`、`*_tilingdata.h`）。

| 条款 | 来源文档 | 对 Step 0 | example 口径 |
|---|---|:---:|---|
| 1D 展平、`broadcast.kind = none`、逐元素无跨元素依赖 | [../../../elewise/patterns.md](../../../elewise/patterns.md) §1 | ✅ 仅场景判定 | `totalLen = ∏ xShape`，kernel 一维线性处理 |
| 多核 `blockFormer` 按 512 元素对齐 | [../../../elewise/adapters/ascendc/templates/base/tiling.md](../../../elewise/adapters/ascendc/templates/base/tiling.md) | ❌ | `numCore = min(coreNum, ceil(n/MIN_BLOCK_FACTOR=64))` → `bf = align_up(ceil(n/numCore), BLOCK_ALIGN_FP32=8)` → `numCore = ceil(n/bf)`；`blockTail = n − bf×(numCore−1)`（须 `0 < blockTail ≤ bf`） |
| UB tile 对齐 256B（64 个 fp32） | 同上 | ✅ 一致 | `maxBaseLen = ((ubSize − UB_RESERVE_BYTES=2048) / (IO_BUFFER_NUM 2 × BUFF_NUM 2 × 4B)) // 64 × 64`；`baseLen = min(DEFAULT_BASE_LEN=8192, maxBaseLen)`；`n < baseLen` 时 `ceil(n/64)×64`（最小 64） |
| Buffer/同步：TBuf 单缓冲 + Mutex | [../../../elewise/adapters/ascendc/templates/base/kernel.md](../../../elewise/adapters/ascendc/templates/base/kernel.md)、[../../../paradigm-dev-rules.md](../../../paradigm-dev-rules.md) §5.5.5 | ❌ | `TQue<VECIN/VECOUT, FAKEQUANT_BUFFER_NUM=2>`，`Process` 内顺序 `CopyIn → Compute → CopyOut`，尾块单独处理 |
| TilingData 15 字段；"scale/zp 标量值不进 TilingData" | [static-quant-tiling.md](static-quant-tiling.md) §三 | ❌ | 10 字段：`totalLen / numCore / blockFactor / blockTailFactor / baseLen` + 5 个 Nudge 标量 `nudgedMin / nudgedMax / scale / scaleInv / quantZero`（host 由属性算出，无 GM 来源，必须进 TilingData） |
| TilingKey `(D_T_X, ZP_DT, MODE, HAS_ZP)`（cachemask）/ `(roundMode, extraBit, offsetZero)`（ascend_quant） | [static-quant-tiling.md](static-quant-tiling.md) §二 | ❌ | 单 key：`GET_TPL_TILING_KEY(FAKE_QUANT_WITH_MIN_MAX_ARGS_TPL_DEFAULT)`，`ASCENDC_TPL_ARGS_DECL(schMode)` |
| 除法/乘法选择（张量 scale 用 `Div`，属性 scale 用 `Muls`） | [common-constraints.md](common-constraints.md) VF-07 | ❌ 本变体无除法 | kernel 直接用 H1 独立除法得到的 `scaleInv` 标量 `Muls` |
| fake-quant 专项（scale/zp + mask：`Div` → `Cast<RINT>` → `Compare/And` → `Clamp`） | [static-quant-kernel.md](static-quant-kernel.md) §九 | ❌ | 无 scale/zp 输入、无 mask；指令链：`Compare<NE>(x,x)` NaN 标记 → `CompareScalar<GT/LT> + Select` 截断 → `Adds(−nudgedMin) → Muls(scaleInv) → Adds(0.5) → Cast<int32, FLOOR> → Cast<float, RINT> → Adds(−quantZero) → Muls(scale) → Select(x, y, nanMask)` |
| PT/PC/PC_NDDMA/PH 粒度模板、cacheLine 切核 | [static-quant-tiling.md](static-quant-tiling.md)、[../../generic/quant-splitting.md](../../generic/quant-splitting.md) | ❌ | 固定 per-tensor 一维拉平；按 8 元素（32B）对齐切核 |
| Workspace 取值 | [static-quant-kernel.md](static-quant-kernel.md) §11.2 | ✅ 一致 | `SYNC_WORKSPACE_SIZE = 0`（逐元素算子无核间同步） |
| Cast 链 / CastTrait / Load·StoreDist / VF 内编码规则 / 对齐与内存约束 | [cast-api.md](cast-api.md)、[cast-vf.md](cast-vf.md)、[datacopy-regbase-api.md](datacopy-regbase-api.md)、[common-constraints.md](common-constraints.md) | ✅ | 但 CastTrait 须定义在 **namespace/file scope** 的 `constexpr static`（才能绑定 `Cast<T, U, const CastTrait&>` 模板参数）：`fp32→int32` 用 `CAST_FLOOR`、`int32→fp32` 用 `CAST_RINT`，均 `RegLayout::ZERO + SatMode::NO_SAT`；`LoadAlign` 用 `DIST_NORM`、`StoreAlign` 用 `DIST_NORM_B32` |
| VF 外壳：禁止 `__VEC_SCOPE__`，必须具名 `__simd_vf__` + `asc_vf_call`（KERNEL-12，高） | [vf-microapi-patterns.md](vf-microapi-patterns.md) §0 | ✅ 必须遵守 | example 已按 KERNEL-12 改造：`FakeQuantWithMinMaxArgsVf`（`_regbase.h:51-114`，自由函数、仅 `__ubuf__` 指针 + 内置标量、返回 void）+ `Compute` 内一次 `asc_vf_call<...>`（`:245`）；bisheng dav-3510 语义编译通过 |
| 校验/边界：rank、dtype、属性、空 Tensor、NaN/±Inf | [../../generic/fake-quant-minmax.md](../../generic/fake-quant-minmax.md) §2/§4/§6 | ✅ | rank ∈ [1,8]、仅 fp32；`min/max` 有限且 `min < max`、`(max−min)` 有限、`num_bits ∈ [2,16]`、Nudge 派生量有限且 `scale > 0`，全部在 `SetBlockDim`/启动前完成；`totalLen == 0` → `numCore = 0`、`SetBlockDim(1)`，kernel `blockLen_ <= 0` 早退；`blockIdx >= numCore` 置零区间 |

### 2.2 属性驱动 real-quant（AscendQuant 形态）落地对照

> 模型见 [../../generic/quant-model.md](../../generic/quant-model.md) §1.4。本表口径来自 ops-nn `quant/ascend_quant`（arch35）：它和 Step 0 的 fake-quant 一样是"单输入 + 属性"，但公式是 `x × scale + offset` 再 Cast，**不得套用** fake-quant 的 Nudge，也不得套用 static-quant 的 scale/zp 张量路径（无除法、无 Div/PC/PH）。

| 项 | ops-nn ascend_quant 口径 |
|---|---|
| 原型 | 输入 `x`（fp16 / fp32）；属性 `scale`、`offset`（Float，必填）、`sqrt_mode`（Bool，默认 false）、`round_mode`（String，默认 "Round"）、`dst_type`（Int，须与 y dtype 一致）；输出 `y` ∈ {int8, int4, hifloat8, fp8_e5m2, fp8_e4m3fn} |
| host 折算 | `sqrt_mode=true` → `scale ← scale × scale`（属性给的是 √scale）；`round_mode` 映射：float8 仅 Round → RINT，hifloat8 Round / Hybrid，int8 / int4 Round / Floor / Ceil / Trunc |
| kernel 公式 | `Muls(x, scale) → Adds(offset)（offset ≠ 0 时）→ Cast 链`；int8 三跳 fp32 → int16 → half → int8，int4 … → half → int4x2，float8 / hifloat8 一跳并 `SetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL>(0)`（PLAT-01） |
| 切分 | 仅 PT：一维拉平、cacheLine 块切核（`blockFactor = ceilDiv(cacheLineNum, actCore) × cacheLineElems`，尾核 `blockTailFactor`）；`baseLen = min(ceilAlign(blockFactor, cacheLineElems), floorAlign(maxBase, cacheLineElems))`——AscendQuant 只按 cacheLine 对齐，fake-quant 系列按 `max(cacheLine, VL)`（[common-constraints.md](common-constraints.md) CORE-04） |
| TilingData | 8 字段：`numCore / dim0 / blockFactor / blockTailFactor / baseLen / roundMode / scale / offset`（scale / offset 属性值进 TilingData，kernel 以标量 `Muls` / `Adds` 使用） |
| TilingKey | `GET_TPL_TILING_KEY(roundMode, extraBit, offsetZero)`：三个 UINT 参数（roundMode 3 bit：ROUND / FLOOR / CEIL / TRUNC / RINT / HYBRID；offsetZero 按 offset 是否为 0）；dtype 不进 key |
| Buffer | `TQue<VECIN / VECOUT, bufferNum_>` 双缓冲，仅 x / y 两个队列，无中间 TBuf |
| workspace | `SYNC_WORKSPACE_SIZE = 0` |
| VF 外壳 | 源码为 `__VEC_SCOPE__`（KERNEL-12 禁止照抄）；生成时移入具名 `__simd_vf__` + `asc_vf_call` |

## 3 文档索引

| 文档 | purpose | read_when |
|------|---------|-----------|
| [design-spec.md](design-spec.md) | 设计文档产出契约：DESIGN.md 章节承接表、分场景最小产出、分段最小阅读集、一致性检查 | 生成或修订 DESIGN.md 时；判断某项量化结论写到哪一节、需要哪些表格时 |
| [common-constraints.md](common-constraints.md) | Quant 公共约束与已知陷阱速查（VF 编码规则 VF-01~10、对齐与内存 MEM、多核切分 CORE、平台架构 PLAT、按现象反查表） | 任何量化设计开始前对齐约束；自检阶段核对未踩坑 |
| [static-quant-tiling.md](static-quant-tiling.md) | 静态量化 Tiling 的 AscendC 落地：TilingResult 函数拆分、TilingKey 编码、15 字段 TilingData、完整计算流、实现反模式 | 静态量化（场景 A）Tiling 编码 |
| [static-quant-kernel.md](static-quant-kernel.md) | 静态量化 Kernel：总框架、UB Queue 分配、PT/PC/PC_NDDMA/PH 偏移参数、fake-quant 专项（scale/zp + mask 变体，不含 Step 0）、SocVersion 分支、aclnn 要点、反模式与测试关注点 | 静态量化（场景 A）kernel 编码与自测；**不用于**属性驱动 fake-quant（走 example + §2.1） |
| [example/fake_quant_with_min_max_args_package/](example/fake_quant_with_min_max_args_package/README.md) | ops-nn `quant/fake_quant_with_min_max_args`（arch35）原样移植：OpDef/InferShape、Host Nudge、Tiling、RegBase Kernel、TF 插件、GEIR 示例与 UT | 属性驱动 per-tensor 假量化编码前对照 Nudge/Cast/NaN/quantZero 落地；核对 H1–H5 精度保障 |
| [broadcast-quant-kernel.md](broadcast-quant-kernel.md) | Broadcast 反量化 Kernel：行/列广播搬运（ReplicateRows/Cols）、NDMA 搬运策略、Tiling 策略、TilingKey 与多 dtype bias 编译期分派、独有约束 BC-01~06 | 反量化算子（int32 → fp16/bf16）设计 |
| [mx-quant-tiling.md](mx-quant-tiling.md) | DynamicMxQuant host tiling 三模板（A 通用 / B 非尾轴优化 / C 尾轴 BS=32）：合轴、TilingKey、切分公式、TilingData 字段、场景路由速查、偏移与数据连续性 | MX 量化（场景 B）Tiling 设计 |
| [mx-quant-kernel.md](mx-quant-kernel.md) | DynamicMxQuant kernel 四实现（A/B-小尾/B-大尾/C）：Tiling 字段需求、核分配与偏移、搬运方式、主循环、连续性与 UB 计算量对照 | MX 量化（场景 B）kernel 编码 |
| [mx-quant-tail-axis-fp8.md](mx-quant-tail-axis-fp8.md) | 尾轴 BS=32 + FP8 最佳实现：整体流水、AutoTiling 二维切核、三段 VF/MicroAPI 逐段写法、前置融合插槽契约、踩坑速查 | 尾轴量化 + FP8 输出场景直接照抄实现；融合 + 量化算子 |
| [vf-microapi-patterns.md](vf-microapi-patterns.md) | VF MicroAPI 操作模式：三段式 Compute 骨架、LoadDist/StoreDist 选择表、Cast 链与 CastTrait、ReduceSum、UpdateMask 机制与 mask 完整性陷阱、VF 内编码规则、标量→VF 迁移、host 预算 | 写任何量化 kernel 的 VF 段之前；VF 编码自检 |
| [cast-api.md](cast-api.md) | Cast RegBase API 参考：函数签名、CastTrait 四字段、RoundMode 语义、类型转换支持矩阵、量化场景常见 Cast 链、mask 注意事项 | 选 Cast 链与 CastTrait 参数时查表 |
| [cast-vf.md](cast-vf.md) | Cast 在 VF 中的使用：CastTrait 生成步骤、搬入搬出 LoadDist/StoreDist 确定、完整 VF 骨架与组装规则 | VF 内含 Cast 的代码生成（与 cast-api.md 配套） |
| [datacopy-regbase-api.md](datacopy-regbase-api.md) | LoadAlign / StoreAlign RegBase API 参考：函数签名、LoadDist/StoreDist 全参数表（含对齐约束）、双搬入搬出、代码示例 | VF 搬入搬出编码时查参数与对齐约束 |
| [multi-core-atomic-reduce.md](multi-core-atomic-reduce.md) | 多核原子归约模式：原子 API 速查、清零→原子归约完整流程、输出 Queue 管理、关键注意事项（size/SyncAll/非确定性）、架构限制、workspace 方案对比 | 算子输出含 ReduceSum 等跨核归约标量时 |
| [debug-experience.md](debug-experience.md) | 量化算子已知陷阱与定位经验：11 个陷阱知识库（VEC_ERROR/TBuf 同步/32B granule/union tail/Align16/stride 单位等）、按现象反查表、调试心法 | 自检后初查；NPU 实测出错时按现象反查 |
| [capability-mapping.md](capability-mapping.md) | 通用层能力谓词的 AscendC 真值与获取方式 | 通用层谓词（vl-fp32/cacheline 等）落地取真值时 |
| [scripts/read_section.py](scripts/read_section.py) | 工具脚本：按 §章节号从本目录 markdown 提取章节内容（cast-vf.md §1 的生成步骤引用） | 按 cast-vf.md §1 步骤生成 CastTrait 时提取 cast-api.md 章节 |
| [scripts/bisheng_kernel_check.sh](scripts/bisheng_kernel_check.sh) | 校验脚本：KERNEL-12 grep 门禁 + 用 bisheng（dav-3510）对 example kernel 做语义编译（wrapper TU 直接包含 `_regbase.h`） | 修改 example kernel 后、或要把 example 当作生成模板前，确认具名 VF + `asc_vf_call` 可编译；不替代二进制构建与上板 |

## 4 公共知识依赖

以下跨范式 AscendC 公共知识位于范式外，按需展开（本目录文档与其重叠主题处已就地互链）：

| 主题 | 位置 |
|------|------|
| VF 编程规则（Load/Store/UpdateMask/硬约束） | [../../../common/vf-programming-rules.md](../../../common/vf-programming-rules.md) |
| Cast 规则（CastTrait 配置、类型矩阵） | [../../../common/cast-rules.md](../../../common/cast-rules.md) |
| NDDMA 规则（MultiCopy 多维搬运） | [../../../common/nddma-rules.md](../../../common/nddma-rules.md) |
| DataCopyPad 规则（stride 单位、padding 陷阱） | [../../../common/datacopypad-rules.md](../../../common/datacopypad-rules.md) |
| 同步与数据一致性（SyncAll、TBuf 跨 pipe） | [../../../common/sync-and-consistency.md](../../../common/sync-and-consistency.md)（核内跨流水同步用其 §2.2.3 的 Mutex Lock/Unlock 写法，见 common-constraints.md PLAT-02） |
| RegBase API 白名单（存在性唯一判据） | [../../../../knowledge/api/regbase_api_whitelist.md](../../../../knowledge/api/regbase_api_whitelist.md) |

## 5 消费规则

| # | 规则 |
|---|------|
| 1 | 语言路由命中本适配层后，**只读本适配层 + 通用层**，不加载其他语言适配层 |
| 2 | 单个子问题最多展开 5 个叶子文档；仍未闭环则拆分子问题 |
| 3 | 主范式归属先看量化参数来源（[../../patterns.md](../../patterns.md) §1 Step 0）：参数**来自属性**（单数据输入、无广播）→ 主范式 Elementwise **只作场景判定**：fake-quant 落地形态以本目录 example 为权威、static-quant 文档只取 §2.1 列出的适用条款；属性驱动 real-quant（AscendQuant 形态）按 §2.2；参数**来自输入张量**且无 Reduce → 场景 A，数据流/buffer/同步骨架由 Broadcast 主范式独占决定 |
| 4 | 先 Read 再 Write：禁止凭记忆写 VF/Cast/切分代码；cast-vf.md 的生成步骤依赖 [scripts/read_section.py](scripts/read_section.py) 提取 cast-api.md 章节 |
| 5 | 通用层能力谓词的真值以 [capability-mapping.md](capability-mapping.md) 为准；平台参数（coreNum/ubSize/blockSize/cacheLineSize）必须从接口获取，禁止写死；标注"待验证"的项须在产出中声明假设并给出验证义务 |
| 6 | 生成或修订设计文档时先读 [design-spec.md](design-spec.md)，按章节承接表填写；禁止把 Kernel/VF/Cast 源码整段搬入 DESIGN.md |
| 7 | 编码属性驱动 per-tensor 假量化时，切分常量、TilingData、Buffer 与指令链均以 [example/fake_quant_with_min_max_args_package/](example/fake_quant_with_min_max_args_package/README.md) 为准（适用/不适用条款见 §2.1）：Host Nudge 的 H1–H5、Kernel 的 floor 后零点后移与 NaN 直通是精度关键，不能按 static-quant 通用模板或 Elementwise 适配层条款改写 |
