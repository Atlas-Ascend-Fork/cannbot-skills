# Quantization 设计输出约束（AscendC）

> **层级**：AscendC 语言适配层。把量化知识映射为 `DESIGN.md` 的固定章节与表格，回答"哪条量化结论写到哪一节、写成什么表"。
>
> **定位**：设计文档产出契约，不是实现参考。Tiling/Kernel 的完整代码留在开发阶段；本文只规定设计阶段必须给出的决策、表格与一致性要求。
>
> **配套**：[../../patterns.md](../../patterns.md)（场景判定与语言路由）、[../../generic/quant-model.md](../../generic/quant-model.md)（数学模型）、[../../generic/quant-splitting.md](../../generic/quant-splitting.md)（切分模型）、[static-quant-tiling.md](static-quant-tiling.md)、[mx-quant-tiling.md](mx-quant-tiling.md)、[mx-quant-kernel.md](mx-quant-kernel.md)、[broadcast-quant-kernel.md](broadcast-quant-kernel.md)。

## 1 输入与输出定义

| 项 | 要求 |
|----|------|
| 输入 | `spec.yaml`（dtype/shape/formula/boundary/tolerance 唯一真值）、`REQUIREMENTS.md`（接口与约束）、[../../generic/intake-checklist.md](../../generic/intake-checklist.md) 产出的算子卡片（仅用于补齐缺口，不得覆盖 spec） |
| 输出 | `DESIGN.md` 中量化相关的章节与表格：量化契约、模板划分、TilingKey/TilingData、Host 切分、Kernel 方案、API 映射、Buffer/UB 预算、精度风险、Design Contract |
| 非目标 | 完整 Kernel/VF/Cast 源码、逐行实现注释、测试用例；这些属于开发与测试设计阶段 |

**缺项写法**：spec 缺少量化方向、粒度、axis、scaleAlg、dtype 或 tolerance 时，在对应章节写"待补充 / 需回 spec-generation 修订"，并列出缺失字段；禁止按经验补默认值。

## 2 章节承接表

| DESIGN.md 章节 | 量化内容 | 主要来源 |
|---|---|---|
| §1.3 数学公式 | real-quant / fake-quant / dequant / MX 公式；scale 计算与 round/clamp/mask 语义 | [../../generic/quant-model.md](../../generic/quant-model.md) |
| §1.4 spec 一致性映射 | `paradigms=Quantization`、scale/zp、axis、blocksize、scaleAlg、dtype、tolerance 的承接位置 | `spec.yaml` |
| §2.3 运行视图 | 量化算子的 GM→UB→计算→GM 路径；scale/zp 的加载与复用位置 | 本文 §3 |
| §3.1 技术路径 | AscendC RegBase / 混合路线；VF 与 Cast 链的存在性 | [vf-microapi-patterns.md](vf-microapi-patterns.md)、[cast-api.md](cast-api.md) |
| §3.2 模板划分总览 | 量化场景 → 模板对照：PT/PC/PC_NDDMA/PH 或 MX A/B/C | 本文 §3.1/§3.2 |
| §3.3 TilingData | 量化必需字段及其 Host 来源、Kernel 消费含义 | [static-quant-tiling.md](static-quant-tiling.md) §三、[mx-quant-tiling.md](mx-quant-tiling.md) |
| §3.4 Host Tiling | 粒度选择、合轴、切核、UB 切分、TilingKey 编码、workspace | [../../generic/quant-splitting.md](../../generic/quant-splitting.md) |
| §3.5 Kernel 方案 | 主循环层次、偏移参数、尾块/尾核处理（设计级，不写完整源码） | [static-quant-kernel.md](static-quant-kernel.md)、[mx-quant-kernel.md](mx-quant-kernel.md) |
| §3.6 / §3.7 API | Cast 链、NDDMA、Reduce/Atomic、溢出控制；逐条标注验证状态 | [cast-api.md](cast-api.md)、[datacopy-regbase-api.md](datacopy-regbase-api.md) |
| §3.8 数据流 | 按模板给出搬入→计算→搬出的步骤与 Buffer 生命周期 | 本文 §3 |
| §3.9 / §3.10 内存与 UB | Buffer 清单、字节预算公式、baseN/Align16 约束 | [../../generic/quant-splitting.md](../../generic/quant-splitting.md) §三 |
| §5.2 精度风险 | mask、round、饱和、E8M0/FP8 溢出；对应 spec 的 `numerical_tolerance` | [../../generic/quant-model.md](../../generic/quant-model.md)、`spec.yaml` |
| §8 Design Contract | 上述结论中开发阶段必须逐条遵守的量化约束 | 本文 §5、§6 |

## 3 分场景最小产出

### 3.1 场景 A：静态量化 / 反量化

**必须出现的表**：

1. **量化契约表**（§1.3 + §1.4）

| 项 | 值 |
|---|---|
| 方向 | real-quant / fake-quant / dequant |
| 粒度 | PT / PC / PC_NDDMA / PH |
| scale / zp 形态 | 标量 / 尾轴向量 / 中间轴向量 |
| 量化轴 `axis` | `<spec 值>` |
| round / clamp | `<CAST_RINT 等>` / `<quant_min, quant_max>` |
| mask 输出 | 有 / 无；dtype 与 shape |

2. **模板划分表**（§3.2）

| 模板 ID | 量化场景 | 粒度 | 触发条件 | dtype 覆盖 | shape 覆盖 | 原因 |
|---|---|---|---|---|---|---|
| `<ID>` | 静态量化 | PT/PC/PC_NDDMA/PH | `scale.numel` 与 `axis` 判据 | `<from spec>` | `<from spec>` | `<例如尾轴 < 1 ub-block 降级>` |

PC → PC_NDDMA 属于 Host 自动降级，不是用户可选模板；表中需写明降级判据。

3. **TilingData 表**（§3.3）：字段、来源、含义、各粒度取值。静态量化至少有 `numCore`、`blockAxis`、`ubAxis`、`dim0/dim1/dim2`、`blockUnion`、`blockFactor`、`blockTailFactor`、`baseN`、`baseLen`、`hasZeroPoint`、`axis`、`roundMode`、`sqrtMode` 等；完整 15 字段口径见 [static-quant-tiling.md](static-quant-tiling.md) §三。

4. **Host 流程**（§3.4）：获取平台信息 → 输入校验 → 粒度选择 → 合轴 → 切核 → UB 切分 → TilingKey → workspace，逐步给出本算子采用的公式与分支。

5. **Buffer/UB 表**（§3.9/§3.10）：Buffer 名称、元素/字节公式、是否 double buffer、与行数相关与否；fake-quant 必须计入 mask 与中间 int32/fp32 buffer。

6. **反量化补充**：变体 1~4 的公式选择、bias dtype（int32 先加后乘 / float 先乘后加）、y dtype 推导，见 [../../generic/quant-model.md](../../generic/quant-model.md) §2 与 [broadcast-quant-kernel.md](broadcast-quant-kernel.md)。

### 3.2 场景 B：MX 量化

**必须出现的表**：

1. **MX 视图表**（§1.3）：`P = preAxisSize`、`Q = quantAxisSize`、`M = postAxisSize`、`B = blockSize`、`K = ceil(Q/B)`、`tailB`、`isTailAxis`。
2. **模板划分表**（§3.2）：按 A-1/A-2/A-3、B-小尾/B-大尾、C 分行，触发条件必须包含尾轴性、`B==32`、`M` 阈值与优化准入。
3. **TilingKey 表**（§3.4）：A 段（A-3：100/101；A-1：111；A-2：121——非尾轴恒为末位 1）、B 段（1xxxx/2xxxx）、C 段（10/11/12）与 `K` 奇偶、scale post 的关系。
4. **TilingData 表**（§3.3）：`usedCoreNum`、`blockFactor`、`tailBlockFactor`、`ubDim`、`uo`、`ubFactor`、`tailUbFactor`、`blockSize`、`blockSizeNumInAxis`、`tailBlockSize`、`isPad`、`preAxisSize`、`postAxisSize`、`isTailAxis`、`calcMode`、`scaleAlg`、`dstType` 等，按所选模板裁剪。
5. **输出契约**（§1.4/§3.6）：`y` 为 FP4/FP8，`mxScale` 为 E8M0；`scaleAlg=1` 仅 FP8、`scaleAlg=2` 仅 FP4_E2M1 且 `B=32`；`B` 为 32 的倍数且 ≤1024。
6. **Kernel 方案**（§3.5）：核分配、偏移公式、尾块处理、`K` 奇偶的 scale post 分支；来源见 [mx-quant-kernel.md](mx-quant-kernel.md)。

### 3.3 场景 C / 属性驱动 fake-quant（Step 0）/ DSL

- 场景 C：明确写"动态量化（非 MX）当前为占位知识"，按 [../../patterns.md](../../patterns.md) 场景 C 回退规则走 Reduction 主范式 + general-methodology；可复用骨架（MX A/B 模型）仅作参考模型，公式插槽需自实现，禁止把未知公式写成已支持。
- 属性驱动 fake-quant（Step 0）：设计文档的 TilingData / Buffer / 切分章节按 [index.md](index.md) §2.1 的适用条款填写，数值与结构以 example 为准（10 字段 TilingData、`TQue` 双缓冲、workspace 0）；不得套用 §3.1 的 15 字段 TilingData / PT·PC·PH 模板表 / MB 级 workspace。
- DSL：使用通用层模型 + [../dsl/design-spec.md](../dsl/design-spec.md) 与 [../dsl/index.md](../dsl/index.md)；写明覆盖范围与未覆盖缺口，不引用 AscendC API 或模板。

## 4 按设计分段的最小阅读集

设计文档按 5 个 bundle 并行生成时，按需读取以下文件，避免与"单个子问题 ≤5 叶子文档"的限额冲突：

| 设计分段 | 最小阅读集 |
|---|---|
| `01-overview-contract` | [../../generic/quant-model.md](../../generic/quant-model.md)、`spec.yaml` |
| `02-architecture` | [../../patterns.md](../../patterns.md)、[../../generic/quant-model.md](../../generic/quant-model.md)、[common-constraints.md](common-constraints.md) |
| `03-implementation` | [../../generic/quant-splitting.md](../../generic/quant-splitting.md) + 场景对应 tiling/kernel 文档（场景 A：static-quant-tiling/static-quant-kernel；场景 B：mx-quant-tiling/mx-quant-kernel；反量化：broadcast-quant-kernel） |
| `04-quality-plan` | [common-constraints.md](common-constraints.md)、[debug-experience.md](debug-experience.md)、本文 §6 |
| `05-plan` | 本文 §3 的模板划分与 TilingKey 结论 |

## 5 一致性检查

| # | 检查项 | 通过标准 |
|---|---|---|
| 1 | 方向与公式一致 | real-quant / fake-quant / dequant / MX 的选择与公式、输出 dtype 一致 |
| 2 | 粒度与 scale 形态一致 | PT/PC/PH 判据与 `scale.numel`、`axis` 一致；PC_NDDMA 由 Host 自动降级 |
| 3 | 模板与场景一致 | §3.2 每个模板都有触发条件、dtype/shape 覆盖和存在原因 |
| 4 | TilingKey 契约 | 用 `ASCENDC_TPL_ARGS_DECL`；dtype 只经 `ASCENDC_TPL_DATATYPE_DECL(…, ASCENDC_TPL_INPUT(i))` 或 binary 宏实例化，不手工编成 UINT 位；字段维度与本算子实际分支对应；不使用废弃宏 |
| 5 | TilingData 闭环 | 每个字段有 Host 来源和 Kernel 消费含义，未使用字段显式占位 |
| 6 | Buffer/UB 预算 | 字节公式包含 scale/zp、mask、中间 buffer；行相关与行无关分段正确；与 baseN/Align16 一致 |
| 7 | 精度风险承接 | §5.2 覆盖 spec 的 `numerical_tolerance`、`extreme_inputs` 与量化特有溢出/舍入风险 |
| 8 | 平台适用性 | 标注 arch22/arch35、FP8/FP4/E8M0 能力；不支持的平台给出降级或拒绝结论 |
| 9 | API 可信状态 | 白名单与官方文档可查；未验证项标"待验证"，不写成已支持 |
| 10 | 无实现越界 | 设计文档不整段粘贴 Kernel/VF 源码；代码留到开发阶段 |
| 11 | VF 外壳（KERNEL-12） | 设计中的 VF 任务均为具名 `__simd_vf__` 函数 + `asc_vf_call`，无 `__VEC_SCOPE__`；VF 体内无运行时分支（KERNEL-13）；ops-nn 上游 `__VEC_SCOPE__` 代码只取指令链 |

## 6 产出格式

- 表格使用简体中文表头；字段名、API、dtype 保留英文。
- 结论必须能追溯到 `spec.yaml` 或本文引用的知识文档；无法追溯时写"待补充"。
- 每个量化模板至少给出：触发条件、数据流、TilingKey/TilingData、Buffer/UB 预算、精度风险五项，缺一视为设计不完整。

## 7 权威链与分类口径（冲突裁决）

量化算子的支持域常出现「REG_OP/OpDef 无约束 vs spec 明确约束」的错位，按下表裁决，不得两头各取所需：

| # | 冲突形态 | 裁决 | 落地要求 |
|---|---|---|---|
| 1 | `spec.yaml` 与 REG_OP/OpDef 的支持域不一致（如 spec `rank_range: [1,8]`，proto 无 rank 子句） | **以 `spec.yaml` 为准**；REG_OP 只定义 ABI（输入个数/类型/属性名），不得据此扩大支持域 | 设计文档写"declared domain = spec"，并列出 REG_OP 无约束这一事实及裁决结论 |
| 2 | 支持域边界输入（rank 0、rank > 上限、域外 dtype/format） | 归为**反例**：测试集中必须期望被拒绝，禁止放进正向用例 | L0/L1 正向表不含域外输入；域外输入放异常表并标注期望拒绝原因 |
| 3 | 正向用例与 tiling/infershape 守卫冲突（用例能构造但算子按设计应拒绝） | 用例错，不是实现错；禁止为通过用例放宽实现（改 tiling 守卫、加宽容分支） | 修用例分类并回填覆盖报告；实现侧的拒绝逻辑保持冻结 |
| 4 | 0-D / scalar 输入的 golden 形态 | 若域含 0-D：golden 必须 reshape 回原 shape（`numpy.ascontiguousarray` 会把 0-D 提升为 `(1,)`，需显式 `reshape(x.shape)`）；若域不含 0-D：只作为反例，不做数值比对 | 交付前逐 case 校验 `y.shape == x.shape`，覆盖报告记一条 shape 保形检查 |
| 5 | 知识/规范引用路径 | 引用必须写**相对本目录可解析的完整路径**（如 `adapters/ascendc/static-quant-kernel.md`、`paradigms/common/vf-programming-rules.md`），禁止缩写 | 设计文档末尾的"事实来源"逐条可 resolve；不可解析即视为设计缺陷 |
