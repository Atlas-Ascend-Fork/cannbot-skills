# Quantization 量化路由入口（语言中立）

> **定位声明**：Quantization 是**量化知识路由**，不是独立的设计范式（见 `paradigm-dev-rules.md` §7.1）。它挂在主范式上：判定算子是否涉及量化、涉及哪类量化场景，然后路由到本目录的量化知识文档与相关主范式。本文件是唯一入口：场景判定 + 语言路由 + 知识索引 + 消费规则。
>
> - **通用知识层** `generic/` — 语言中立的量化数学模型、粒度模型、切分算法模型、问诊清单、能力谓词
> - **语言适配层** `adapters/<lang>/` — 强耦合 AscendC 的量化实现知识（API 用法、kernel/tiling 落地、约束与调试经验）
>
> **进入路径**：由上层工作流按 `spec.yaml` 的 `Quantization` 范式标签与计算公式（含 per-block 共享指数 E8M0 的 MX 量化，或属性驱动的 per-tensor 假量化）或人工路由进入本文件。
>
> ⛔ **必须执行场景判定，禁止跳过或默认选择。** 凭算子名或 category 猜测场景——必须看计算公式。

---

## 1 场景判定

先做 Step 0 参数来源判定；参数来自张量时再执行问诊清单收窄分类与粒度（问诊清单见 [generic/intake-checklist.md](generic/intake-checklist.md)），然后按 Step 1 判定场景。属性驱动 fake-quant 不走问诊清单：

```
给定: spec.yaml 计算公式 + 输入/属性清单

Step 0 — 量化参数来自哪里？（先判这一条，决定"主范式归属"）
  ├─ 属性（attr）：min / max / num_bits / narrow_range 等是 OpDef 属性，
  │   只有一个数据输入、无广播、无额外量化参数张量（per-tensor 假量化的典型形态）
  │       → 主范式 Elementwise 仅提供场景模型（1D 展平、逐元素、无跨元素依赖）；
  │         切分/对齐、TilingData（DSL 为编译期常量）、Buffer/同步、VF 形态
  │         一律以本目录 adapters/<lang>/example 参考实现为准（裁决规则见 §4 规则 5）
  │       → 语言适配按 §2 选择（DSL 适配层见 adapters/dsl/index.md；该层对 TF min/max args
  │         变体自包含，Elementwise 主范式缺少 DSL 适配层不影响本分支）
  │       → 按属性组合固定量化模型（看属性名与 spec 公式，二选一）：
  │           ① min / max / num_bits / narrow_range，输出仍为浮点（TF fake-quant）
  │               → 「TF min/max args 变体」generic/fake-quant-minmax.md
  │           ② scale / offset / round_mode / dst_type（可选 sqrt_mode），输出为低 bit
  │               （AscendQuant 形态）→ 「属性驱动 real-quant」generic/quant-model.md §1.4；
  │                 AscendC 落地对照见 adapters/ascendc/index.md §2.2
  │           （属性驱动反量化按 spec 公式单独确认 scale/zp，不复用上述 Nudge / offset 语义）
  │       → 量化增量（Nudge 常量、Cast 链、VF 写法、对齐与公共约束）优先取
  │         本目录 adapters/<lang>/；该语言适配层不存在时，公式取上述 generic 变体，
  │         语言/API 增量按调用方提供的语言资料补证并在产出中声明适配缺口，
  │         不得回退到其他语言的适配层
  │       → 直接结束场景判定，不再进场景 A/B/C，也不走 Step 0 问诊清单
  │
  └─ 张量输入：scale / zero_point / 逐块参数等作为输入张量 → 进 Step 1
```

```
Step 1 — 计算公式是否含 Reduce 操作（ReduceSum / ReduceMax / ReduceMin）？
  ├─ NO  → 场景 A: Broadcast 承接（静态量化 / 反量化，见下；输入间可能需广播对齐）
  │
  ├─ 含 MX 量化（spec.paradigms 含 Quantization 且计算公式为 per-block 共享指数 E8M0）
  │       → 场景 B: MX 专属流程（见下）
  │
  └─ 含特定轴 Reduce（动态 absmax / minmax / percentile 等）
          → 场景 C: 预留（占位）
```

> **归属规则（避免误判）**：主范式由"量化参数是否需要 broadcast 对齐"决定，而不是由"是否含 Reduce"单独决定。属性驱动的 per-tensor 假量化（如 `fake_quant_with_min_max_args`：仅 `x` 一个输入 + 4 个属性，`broadcast.kind = none`）属 **Elementwise**；把这类算子强行按场景 A 走 Broadcast 会引入不存在的 L/P 存活节点与广播预处理步骤。属性驱动 real-quant（如 `AscendQuant`：`scale`/`offset` 为属性，输出 int8/int4/fp8）同样属 Elementwise、同样经 Step 0 进入，但其量化模型是 [generic/quant-model.md](generic/quant-model.md) §1.4（`x × scale + offset` 再 Cast），不是 fake-quant 的 Nudge，也不是 §1.1 的 `x / scale`。注意 Elementwise 在此**只承担场景判定**：其 AscendC 适配层的 512 元素切核对齐、TBuf 单缓冲 + Mutex 等落地条款对本变体**不适用**，切分/缓冲/VF 形态以 example 为准（§4 规则 5）。
>
> **TF min/max args 变体（属性驱动）**：`fake_quant_with_min_max_args` 一类算子只有 `x` 一个输入，`min` / `max` / `num_bits` / `narrow_range` 全为属性，输出单 `y`、**无 mask**；其量化模型、Nudge 公式、舍入子口径与判别义务见 [generic/fake-quant-minmax.md](generic/fake-quant-minmax.md)。`min` / `max` 为输入张量的 `_vars` / per-channel 变体**不适用**本分支，仍按 Step 1 走 Broadcast/Reduce 路由；其设备侧 Nudge 的落地口径见 [generic/fake-quant-minmax.md](generic/fake-quant-minmax.md) §10。

### 场景 A：静态量化 / 反量化（Broadcast 主范式承接）

**判据**：量化参数是**输入张量**，且计算公式不含 Reduce 操作；算子的多个输入之间可能存在 shape 不一致需要广播对齐（量化参数、反量化参数或其他辅助输入）。若量化参数全部来自属性（单输入、无广播），不适用本场景，见上文 Step 0 → Elementwise。

**执行方式**：

⛔ [../broadcast/patterns.md](../broadcast/patterns.md) 是逐步执行的设计方法论，不是参考文档。该文档按 §场景判定 → 语言路由 → 各主题文档的顺序组织，必须先完成语言路由命中适配层，再按其 index 的阅读路径逐文档执行：先 Read 指定文件，再 Write 对应内容，最后 Check 自检通过后才进入下一步。禁止浏览式阅读全文后凭记忆写。

**Broadcast 主范式侧必读文件**（经 [../broadcast/patterns.md](../broadcast/patterns.md) 与其适配层 index 引导）：

| 文件 | 内容 |
|------|------|
| [../broadcast/generic/liveness-fusion.md](../broadcast/generic/liveness-fusion.md) | L/P 存活节点模型、持有法则、VF 融合链长决策 |
| [../broadcast/generic/verification.md](../broadcast/generic/verification.md) | golden/opt 交叉验证方法论与 harness |
| [../broadcast/adapters/ascendc/dag-buffers.md](../broadcast/adapters/ascendc/dag-buffers.md) | 逻辑/物理存活节点、API 能力核对、VF 融合穷举 |
| [../broadcast/adapters/ascendc/kernel-template.md](../broadcast/adapters/ascendc/kernel-template.md) | Cast 一跳/两跳路径、Kernel 骨架/CopyInBrc/CopyOut。其同步已是 Mutex 串行化、VF 已是具名 `__simd_vf__` + `asc_vf_call`，与本目录口径一致；区别只在 buffer：该模板为"全部 TBuf 单缓冲"，场景 A 的 buffer 形态按规则 5（`TQue` 双缓冲 IO + `TBuf` 中间区） |
| [../broadcast/adapters/ascendc/tiling-preprocess.md](../broadcast/adapters/ascendc/tiling-preprocess.md) | 输入预处理（PadAndSqueeze / CheckBroadcastShape） |
| [../broadcast/adapters/ascendc/tiling.md](../broadcast/adapters/ascendc/tiling.md) | 切分（找切分轴 / 多核切分） |
| [../broadcast/adapters/ascendc/overview.md](../broadcast/adapters/ascendc/overview.md) | TilingKey/TilingData 与模板组织 |
| [../broadcast/adapters/ascendc/kernel-entrance.md](../broadcast/adapters/ascendc/kernel-entrance.md) | Kernel 入口注册规范 |
| [../../knowledge/api/regbase_api_whitelist.md](../../knowledge/api/regbase_api_whitelist.md) | RegBase 寄存器指令集白名单，逐条核对 API 存在性 |

**Broadcast 方法论要求的实现交付物**（开发阶段缺少任一项则实现不完整；设计阶段必填项见 [design-spec](adapters/ascendc/design-spec.md) §3）：

1. **L trace**（逻辑存活节点）：计算图 S1..Sn + 调度（每步标注执行前/中/后持有列表）+ 结论表（L 值/峰值/瓶颈）
2. **可用 API 能力表**：API | 能力 | 对物理节点的意义 | 来源（含 dag-buffers.md 的 API 能力核对 + regbase_api_whitelist.md 的存在性核对结果）
3. **VF 融合穷举分析**：相邻 Vector 操作对逐对判定（RegBase 指令存在？非 Cast？链长≤7？）
4. **{dtype} 物理 trace**：每种 dtype 独立 trace（从 spec.yaml dtype_policy 提取），每步标注执行前/中/后持有=[B0,B1,...]，峰值标 `← P_{dtype}=N`
5. **结论表**：汇总各 dtype 的 P 值 + perBufBytes + perBufElems
6. **Kernel 侧交付**（标 `regbase`，非伪码）：Process / Sync / CopyInBrc / CopyOut 代码，每行三态注释，持有数≤P（Buffer 形态按规则 5：`TQue` 双缓冲 IO 队列 + `TBuf` 中间区，Sync 段为 Mutex 临界区）

**编程模型**：

| 要素 | 要求 |
|------|------|
| 编程模型 | **RegBase**（寄存器级编程） |
| Buffer 管理 | **IO 队列 `TQue` 双缓冲**（`TQue<VECIN/VECOUT, 2>`，参考实现形态：ops-nn `fake_quant_affine_cachemask` / `ascend_quant` 与 Step 0 example 均如此）；**中间区 `TBuf` 单缓冲**（只被 V 流水访问）；确需跨 pipe 的 TBuf 按 PLAT-02 用 Mutex 临界区 |
| 数据搬运 | **NDDMA 多维搬运** `DataCopy<T, dim, config>` + `MultiCopyParams<T, dim>`（源步长 = 0 即随路广播）；写法以 [../common/nddma-rules.md](../common/nddma-rules.md) 为准 |
| 计算封装 | **`__simd_vf__` 函数**（Reg:: 寄存器级 API） |
| 流水线同步 | **Mutex 临界区**（dev-rules §5.5.5）：`AscendC::AllocMutexID()` + `AscendC::Mutex::Lock<PIPE_X>(id) … Mutex::Unlock<PIPE_X>(id)`（X = MTE2 / V / MTE3）；同一 Process 共用一个 mutexId，Lock/Unlock 成对且同 PIPE，结束 `ReleaseMutexID`；**不使用 SetFlag / WaitFlag** |

**禁止**：

- 仅读 broadcast 方法论的部分章节
- 凭通用知识替代 broadcast 方法论（如跳过持有法则直接估算 P 值）
- 跳过任何 Read→Write→Check 步骤
- 用伪码替代 regbase 代码（Process/Sync/CopyInBrc/CopyOut 必须标 `regbase`）
- 跳过必读文件阅读（如不读 kernel-template 的 Cast 路径章节直接写 Cast）
- 把 Broadcast 模板的"全部 TBuf 单缓冲"当作场景 A 的强制骨架：buffer 形态按规则 5（`TQue` 双缓冲 IO + `TBuf` 中间区）；同步（Mutex 临界区）与 VF 外壳（具名 `__simd_vf__` + `asc_vf_call`）与 Broadcast 模板一致

**量化增量知识**（在 Broadcast 主范式之上，按需读本目录适配层）：

| 文档 | 内容 |
|------|------|
| [adapters/ascendc/static-quant-tiling.md](adapters/ascendc/static-quant-tiling.md) | 静态量化 Tiling 的 AscendC 落地（TilingKey/TilingData/函数拆分/反模式） |
| [adapters/ascendc/static-quant-kernel.md](adapters/ascendc/static-quant-kernel.md) | 静态量化 Kernel（PT/PC/PC_NDDMA/PH 偏移参数、fake-quant 专项、aclnn 要点） |
| [adapters/ascendc/broadcast-quant-kernel.md](adapters/ascendc/broadcast-quant-kernel.md) | Broadcast 反量化 Kernel（行/列广播搬运、多 dtype bias 分派） |

### 场景 B：MX 量化专属流程

**判据**：`spec.paradigms` 含 Quantization 且计算公式涉及 per-block 共享指数量化（E8M0 编码）。MX 量化概念模型见 [generic/quant-model.md](generic/quant-model.md)。

| 文件 | 内容 | 优先级 |
|------|------|:------:|
| [adapters/ascendc/mx-quant-tiling.md](adapters/ascendc/mx-quant-tiling.md) | MX Tiling 三模板（A/B/C） | **MUST** |
| [adapters/ascendc/mx-quant-kernel.md](adapters/ascendc/mx-quant-kernel.md) | MX Kernel 四实现 | **MUST** |
| [adapters/ascendc/mx-quant-tail-axis-fp8.md](adapters/ascendc/mx-quant-tail-axis-fp8.md) | 尾轴 BS=32 + FP8 实现（含独有约束 MX-01~07） | **MUST** |

### 场景 C：含特定轴 Reduce（动态量化）

> 占位。计算公式中包含沿特定轴的 Reduce 操作（如动态 absmax / minmax / percentile 等）。
>
> **回退规则（命中本场景时必须执行，不得停留在"占位"）**：
> 1. 主范式 **Reduction**（[../reduction/patterns.md](../reduction/patterns.md)）承接切分、跨核归约与同步骨架；
> 2. 通用设计方法兜底：AscendC 用 [../general-methodology.md](../general-methodology.md)，DSL 用 [../general-methodology-dsl.md](../general-methodology-dsl.md)；
> 3. scale 公式（absmax / minmax / percentile / 自定义）以 spec 冻结公式为准自行实现，并在产出中显式声明"量化增量知识为占位，切分与公式未经本目录验证"；
> 4. 输出含 ReduceSum 时参考 [adapters/ascendc/multi-core-atomic-reduce.md](adapters/ascendc/multi-core-atomic-reduce.md) 的多核归约模式。
>
> 源码入口（本目录未沉淀其知识）：ops-nn `quant/dynamic_quant`、`quant/dynamic_quant_v2`（arch35 tiling + kernel），命中场景 C 时可对照其切分与归约实现，但须自行核对公式。
>
> MX 模板 A/B 只能作为切分骨架的**参考模型**（见 [generic/intake-checklist.md](generic/intake-checklist.md) Q2-C），不是场景 C 的已验证实现；公式插槽必须自实现，静态量化模板（scale 为外部输入）不适用于动态 scale。

### 跨场景参考

| 主题 | 文档 |
|------|------|
| 设计文档产出（DESIGN.md 章节承接/表格模板） | [adapters/ascendc/design-spec.md](adapters/ascendc/design-spec.md) |
| 属性驱动 fake-quant 参考实现（AscendC，arch35） | [adapters/ascendc/example/fake_quant_with_min_max_args_package](adapters/ascendc/example/fake_quant_with_min_max_args_package/README.md) |
| 属性驱动 fake-quant 参考实现（DSL） | [adapters/dsl/example](adapters/dsl/example/README.md) |
| Quant 算子轻量问诊清单 | [generic/intake-checklist.md](generic/intake-checklist.md) |
| 多核原子归约模式 | [adapters/ascendc/multi-core-atomic-reduce.md](adapters/ascendc/multi-core-atomic-reduce.md) |
| 量化算子 debug 踩坑经验 | [adapters/ascendc/debug-experience.md](adapters/ascendc/debug-experience.md) |
| Quant 公共约束（VF/对齐/多核/平台） | [adapters/ascendc/common-constraints.md](adapters/ascendc/common-constraints.md) |
| VF MicroAPI 操作模式 | [adapters/ascendc/vf-microapi-patterns.md](adapters/ascendc/vf-microapi-patterns.md) |

---

## 2 语言路由

按开发语言选择适配层。语言由调用方显式提供，或读取 `spec.yaml` 的 `op.language`；缺失或未知时先报告输入缺口，不选择语言适配层。

| 开发语言 | 加载内容 | 入口 |
|------|------|------|
| `ascendc` | 通用知识层 + AscendC 适配层 | [adapters/ascendc/index.md](adapters/ascendc/index.md) |
| `dsl`（CANNBotDSL） | 通用知识层（含 [fake-quant-minmax](generic/fake-quant-minmax.md)）+ [DSL 适配层](adapters/dsl/index.md) | 属性驱动 per-tensor fake-quant 已提供 DSL 落地（能力映射 / Host 启动 / VF 链 / 陷阱）；其他量化场景按适配层声明补证，不读取 AscendC API |

**互斥规则**：一次任务只加载命中语言的适配层；场景 A 命中 Broadcast 主范式时按其语言路由加载同一语言的适配层，不加载其他语言的适配层。

---

## 3 知识索引

### 通用知识层（语言中立）

| 文档 | 覆盖 |
|------|------|
| [generic/quant-model.md](generic/quant-model.md) | 量化数学模型：仿射量化/反量化公式、MX 概念模型、量化粒度模型 |
| [generic/fake-quant-minmax.md](generic/fake-quant-minmax.md) | 属性驱动 per-tensor fake-quant（TF min/max args）：适用判定、Nudge、舍入子口径、不变量与判别义务 |
| [generic/quant-splitting.md](generic/quant-splitting.md) | 静态量化切分算法模型：粒度选择、合轴、UB 预算、四类粒度切分公式 |
| [generic/intake-checklist.md](generic/intake-checklist.md) | 问诊清单：子分类/粒度/dtype·公式·原型三轮问诊与算子卡片 |
| [generic/capability-contract.md](generic/capability-contract.md) | 能力谓词定义（通用层引用的平台能力参数） |

完整检索表见 [generic/index.md](generic/index.md)。

### AscendC 适配层

按主题加载（完整检索表见 [adapters/ascendc/index.md](adapters/ascendc/index.md)）：设计文档产出（[design-spec](adapters/ascendc/design-spec.md)）、公共约束与调试经验（common-constraints / debug-experience）、VF 与 Cast 用法（vf-microapi-patterns / cast-api / cast-vf / datacopy-regbase-api）、静态量化落地（static-quant-tiling / static-quant-kernel）、MX 量化落地（mx-quant-tiling / mx-quant-kernel / mx-quant-tail-axis-fp8）、反量化（broadcast-quant-kernel）、多核归约（multi-core-atomic-reduce）。

### DSL 适配层

属性驱动 per-tensor fake-quant 的 DSL 落地见 [adapters/dsl/index.md](adapters/dsl/index.md)（能力真值 / Host 启动与 baseLen·blockFactor 切分 / RingBuffer 与 VF 链 / 陷阱；DSL example 为 AscendC example 的逐项翻译）。覆盖范围与未覆盖的量化场景以该入口声明为准；不要读取 AscendC API 或模板。

---

## 4 消费规则

1. **按需加载**：先读本文件完成场景判定与语言路由，再读命中适配层的 index，按当前子问题展开叶子文档。
2. **叶子文档限额**：限额按 [design-spec](adapters/ascendc/design-spec.md) §4 的设计分段（bundle）计——每个分段、每个子问题最多展开 5 个叶子文档；场景 A 的"Broadcast 必读 9 个文件 + 量化增量"是跨分段合计，不要求在单个子问题内读完，仍未闭环则拆分为更小的子问题。
3. **先 Read 再 Write**：禁止凭记忆写量化公式——必须先 Read 对应知识文档再写设计产出；禁止同时走多条场景路由。
4. **能力真值**：通用层引用的平台能力（VL、cacheLine、UB 容量、核数、原子类型）以命中语言适配层的能力映射为真值（AscendC：[adapters/ascendc/capability-mapping.md](adapters/ascendc/capability-mapping.md)；DSL：[adapters/dsl/capability-mapping.md](adapters/dsl/capability-mapping.md)）；标注"待验证"的项须在产出中声明假设并给出验证义务。
5. **主范式优先级**：场景 A 的数据流骨架（CopyIn → Compute → CopyOut）与 L/P 存活分析由 Broadcast 主范式决定，本目录只提供量化增量；同一设计点结论冲突时，以主范式指向的必读文件为准。**但 buffer 与同步的落地形态按本目录（A3 裁决）**：IO 用 `TQue` 双缓冲、中间区用 `TBuf` 单缓冲，跨 pipe 的 TBuf 用 Mutex 临界区（PLAT-02）——依据是 ops-nn `fake_quant_affine_cachemask` / `ascend_quant` 与 Step 0 example 的实际形态。这是对 dev-rules §5.5.5"统一 TBuf 单缓冲、不使用 TQue"的有意偏离；Broadcast 模板的"全部 TBuf 单缓冲"不作为场景 A 的落地要求；同步（Mutex 临界区）与 VF 外壳（具名 `__simd_vf__` + `asc_vf_call`）与 Broadcast 模板一致。
   **Step 0（属性驱动 fake-quant）反向裁决**：该变体的切分/对齐、TilingData（DSL 为编译期常量）、Buffer/同步、VF 形态以本目录 `adapters/<lang>/example` 参考实现为准（AscendC：`adapters/ascendc/example/fake_quant_with_min_max_args_package`；DSL：`adapters/dsl/example/fake_quant_with_min_max_args_dsl`）；Elementwise 主范式只提供场景模型，其适配层落地条款与本目录 static-quant 文档中面向 scale/zp 输入的条款均**不适用**。冲突时的优先级：example > 本目录适配层文档 > Elementwise 适配层 > agent 通用知识。适用/不适用条款清单见 [adapters/ascendc/index.md](adapters/ascendc/index.md) §2.1。
6. **范式优先级**：本路由指向的量化知识优先于 agent 通用知识。
7. **设计文档承接**：生成或修订 DESIGN.md 时先读 [adapters/ascendc/design-spec.md](adapters/ascendc/design-spec.md)，按其章节承接表与分场景最小产出填写；设计文档只写决策与表格，完整 Kernel/VF/Cast 源码留到开发阶段。
8. **参考实现即事实源**：本目录文档中的常量、切分公式、指令顺序与 `adapters/<lang>/example` 参考实现不一致时，以 example 为准并在产出中记录差异；静态量化/MX 的数值口径以 ops-nn 上游源实现为准（文档内已标注来源）。
9. **VF 外壳以 KERNEL-12 为准（对规则 5/8 的例外）**：AscendC 生成代码**禁止 `__VEC_SCOPE__`**，VF 任务必须是具名 `__simd_vf__` 函数 + `asc_vf_call`（`ascendc-code-review` KERNEL-12，高）；ops-nn 上游 kernel 中的 `__VEC_SCOPE__` 块只取指令链，生成时原样移入具名 VF。本目录 example 已按 KERNEL-12 改造，外壳形态可直接照抄。

### 阅读确认清单

设计完成前逐项确认：

- [ ] 已完成场景判定：属性驱动 fake-quant（TF min/max args）/ 属性驱动 real-quant（AscendQuant 形态）/ 场景 A / 场景 B / 场景 C
- [ ] （属性驱动 fake-quant）已 Read [generic/fake-quant-minmax.md](generic/fake-quant-minmax.md)，并固定舍入子口径、零点写法与判别构造
- [ ] （属性驱动 real-quant）已 Read [generic/quant-model.md](generic/quant-model.md) §1.4 与 [adapters/ascendc/index.md](adapters/ascendc/index.md) §2.2；公式为 `x × scale_eff + offset` 再按 dst_type Cast，未套用 Nudge 或 `x / scale`
- [ ] （属性驱动 fake-quant）已对照 `adapters/<lang>/example`：切分常量、TilingData/编译期常量、Buffer 与 VF 指令链与 example 一致；未套用 Elementwise 的 512 元素切核对齐 / TBuf 单缓冲，也未套用 static-quant 的"标量不进 TilingData"/15 字段/MB 级 workspace 条款（AscendC 条款清单见 [adapters/ascendc/index.md](adapters/ascendc/index.md) §2.1）
- [ ] （DSL 属性驱动 fake-quant）已 Read [adapters/dsl/index.md](adapters/dsl/index.md) 及其 tiling / kernel / pitfalls 文档
- [ ] （场景 A）已按 [../broadcast/patterns.md](../broadcast/patterns.md) 及其适配层 index 的路径逐步执行（非浏览式阅读）
- [ ] （场景 A）已按设计分段读完上表 Broadcast 主范式侧全部必读文件（每个分段 ≤5 个叶子文档，见 §4 规则 2）
- [ ] （场景 A）设计文档产出按 [design-spec](adapters/ascendc/design-spec.md) §3.1 给出量化契约、模板划分、TilingData、Host 流程、Buffer/UB 五项
- [ ] （场景 A，开发阶段）实现产出包含：L trace + API 能力表 + VF 融合穷举 + 每种 dtype 独立 P trace + 结论表 + regbase 代码（非伪码）的 Process / Sync / CopyInBrc / CopyOut
- [ ] （场景 A）设计使用了 RegBase + `TQue` 双缓冲 IO 队列 + `TBuf` 中间区 + NDDMA + 具名 `__simd_vf__`；跨 pipe 的 TBuf 用 Mutex 临界区，未使用 SetFlag/WaitFlag，未照抄 Broadcast 模板的 TBuf 单缓冲 / `__VEC_SCOPE__` 写法
- [ ] （AscendC）生成代码中无 `__VEC_SCOPE__`；VF 任务均为具名 `__simd_vf__` 函数 + `asc_vf_call`，函数体内无运行时分支（KERNEL-12 / KERNEL-13）
- [ ] （场景 B）已 Read mx-quant 三个 MUST 文件
- [ ] （场景 C）已按回退规则走 Reduction 主范式 + general-methodology 兜底，并在产出中声明"量化增量为占位知识"
- [ ] （按需）涉及 debug 场景时已 Read [adapters/ascendc/debug-experience.md](adapters/ascendc/debug-experience.md)
- [ ] （按需）算子涉及 ReduceSum 输出时已 Read [adapters/ascendc/multi-core-atomic-reduce.md](adapters/ascendc/multi-core-atomic-reduce.md)
- [ ] （按需）张量参数场景的问诊阶段已 Read [generic/intake-checklist.md](generic/intake-checklist.md)（属性驱动 fake-quant 不走清单）
