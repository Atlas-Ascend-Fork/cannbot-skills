# 6-stage L0 校验规则详解

> 本文件是 `SKILL.md §4` 的详细参考。SKILL.md 只保留 stage 概述表，完整子规则、numpy 子集 API、代码示例在此处。

---

## stage 1 — schema_static

按 `schemas/op-spec.json`（Draft 2020-12）逐字段校验：必填、类型、enum、pattern、additionalProperties。

---

## stage 2 — category_paradigm_consistency

校验 category↔paradigm 必含映射 + 4 套白名单 + paradigm 内部约束，以及**支持与排除声明的一致性**：
检查每个输入、输出的 `dtype_set` / `unsupported_dtypes`、`supported_layouts` / `unsupported_layouts` 是否重叠，
并交叉检查 `supported_combinations`、`layout` 和输入 `format_variants` 是否与支持/排除声明矛盾。
带 `support_universe` 的全量契约还拒绝全集覆盖遗漏和全集外值；无此字段的旧 spec 保持部分排除语义，不强制补齐全集。

对 `support_exclusions.dtype_conflict` 或 `support_exclusions.layout_conflict`，先用可信需求核实当前接口是否支持冲突项。
确认支持就修正排除声明；确认不支持就修正支持声明及引用该值的 dtype 组合、布局或格式变体。
全量契约按确认后的支持范围重新计算补集。依据不足时保留 FAIL，指出冲突字段并请求确认。

| 子规则 | 检查内容 |
|---|---|
| `support_exclusions.dtype_conflict` | I/O 的 `unsupported_dtypes` 与 `dtype_set` 或 `supported_combinations` 重叠 ⇒ ERR |
| `support_exclusions.layout_conflict` | I/O 的 unsupported_layouts 与 layout、supported_layouts 或输入格式变体重叠 ⇒ ERR；NZ / FRACTAL_NZ 先归一再判断 |
| `support_partition.universe` | 未识别的官方全集快照 ⇒ ERR |
| `support_partition.required` | 新契约缺少支持或不支持列表 ⇒ ERR |
| `support_partition.coverage` | 支持/不支持重叠、遗漏、包含全集外值或支持集合为空 ⇒ ERR |
| `support_partition.canonical` | 新契约使用未归一化的枚举名称或 NZ 别名 ⇒ ERR |
| `support_partition.non_tensor` | 将状态/边界标记声明为有效 Tensor 支持值 ⇒ ERR；旧契约的 dtype_set / layout / supported_layouts / supported_combinations 额外拒绝 string / string_ref / resource / variant / dual，避免扩充枚举放宽原有正向声明 |
| `support_partition.chip_scope` | 芯片专属 dtype/format 的芯片范围缺失或不符 ⇒ ERR |
| `support_partition.dtype_contract` | 组合表超出 dtype_set 或输出投影不等于输出 dtype_set ⇒ ERR |
| `support_partition.layout_contract` | layout / 输入 format_variants 超出 supported_layouts ⇒ ERR |
| `required_paradigm_missing` | category → 必含 paradigm 是否齐全 |
| `fused_composite_basics` | category=FusedComposite ⇒ ≥ 2 条基础 paradigm（Elementwise 被其他范式吸收，不计入基础范式计数） |
| `mutually_exclusive` | ScatterUpdate 与 AtomicUpdate 不得共存 |
| `paradigm_constraint.numerical_stable` | NumericalStable ⇒ `numerical_stability.required: true` |
| `paradigm_constraint.fused_composite_*` | FusedComposite ⇒ composition 必填、primitives ≥ 2、op 在白名单、中间不泄漏、dataflow 闭合 |
| `paradigm_constraint.reduction_axis_missing` | Reduction（无 Recurrence）⇒ 必有 axis/dim/axes 输入或属性，或 `reduction.axis_source: fixed`，或 `reduction.axis_source: implicit_all` |
| `paradigm_constraint.argreduce_dtype` | ArgReduce ⇒ 输出 `dtype_rule` 经 numpy_expr 求值得到 `int32` 或 `int64`（典型：`y.dtype = np.int64`） |
| `paradigm_constraint.stateful_state_or_inplace` | Stateful ⇒ 至少一项 `input.role=state` 或 `output.aliasing=inplace_with(...)` |
| `paradigm_constraint.quantization_attrs` | Quantization ⇒ scale + zero_point |
| `paradigm_constraint.variable_output_flag` | VariableOutput ⇒ outputs[].data_dependent_shape: true |
| `paradigm_constraint.random_sampling_seed` | RandomSampling ⇒ seed 属性 |
| `paradigm_constraint.collective_hccl` | CollectiveCommunication ⇒ `op.platform_constraints.requires_hccl: true` |
| `invariant_kind_resolved.*` | invariants[].kind 在白名单 + required_fields + tolerance_inherit 约束（structural 必为 false） |
| `machine_check_kind_unknown` | boundary/extreme 的 machine_check.kind 在白名单 |
| `error_type_unknown` | raises_error.error_type 在错误语义类别枚举内 |
| `synthesize_pattern_unknown` | extreme_inputs.synthesize.patterns[].pattern 在白名单 |
| `synthesize_legacy_format` | 旧顶层 `pattern:` 写法 ⇒ WARN |
| `composition_without_fused_composite` | composition 存在但 paradigms 不含 FusedComposite ⇒ WARN |
| `paradigm_groups.fusion_min_basic` | fusion 组必须含 ≥ 2 条基础范式（Elementwise 不计入） |
| `paradigm_groups.combination_missing_switch` | combination 组必须有 switch 字段 |
| `paradigm_groups.combination_missing_when` | combination 组必须有 when 字段 |
| `paradigm_groups.mismatch` | paradigm_groups 中的 paradigms 必须都在 op.paradigms 中 |
| `paradigm_groups.combination_should_exist` | op.paradigms 含 ≥ 2 个基础范式（排除 NumericalStable / FusedComposite 等修饰符范式）但 paradigm_groups 缺失时 ⇒ WARN；若同时存在 `string_in` / `enum_in` / `int_in_range(lower=0)` 属性，消息会额外指出"强烈暗示横向组合" |
| `paradigm_groups.mode_switch_may_need_combination` | 仅 1 个基础范式但存在模式切换属性且其值包含"直通"语义 ⇒ WARN；提示该值可能使算子退化为 Elementwise，建议补范式 + paradigm_groups。模式切换属性检测范围：`string_in` / `enum_in`（值含 `none` / `identity` / `passthrough`）或 `int_in_range` 且 `lower_inclusive=0`（值 0 通常对应 none/identity 模式） |
| `format_variants.reduction_axes_negative` | format_variants[].reduction_axes 含负值 ⇒ ERR |
| `format_variants.reduction_axes_out_of_rank` | format_variants[].reduction_axes 中某值 ≥ variant.rank ⇒ ERR |
| `format_variants.oracle_kwargs_dim_mismatch` | `format_variants[].oracle_kwargs.dim` 与 `reduction_axes` 不一致 ⇒ WARN |
| `interface_contract.tensor_list_length_missing` | role=tensor_list 必须声明 list_length |
| `interface_contract.list_length_non_list` | 非 tensor_list 接口不得声明 list_length |
| `interface_contract.list_length_negative` | fixed/range 的列表长度必须非负 |
| `interface_contract.list_length_invalid_range` | list_length.range 必须满足 min <= max |
| `interface_contract.list_length_unknown_ref` | list_length.same_as 引用必须指向已声明接口 |
| `interface_contract.list_length_ref_not_list` | list_length.same_as 目标必须是 tensor_list |
| `interface_contract.list_length_cycle` | list_length.same_as 不得形成循环引用，单个环只报告一次 |
| `interface_contract.list_length_expression` | expression 必须遵循受限 DSL 且可证明非负 |
| `interface_contract.semantic_case_duplicate_id` | semantic_cases[].id 必须唯一 |
| `interface_contract.semantic_case_invalid_guard` | semantic_cases[].when 必须遵循受限 guard DSL |
| `interface_contract.semantic_case_unknown_member` | semantic case 只能引用已声明的 input/output |
| `interface_contract.semantic_case_conflicting_members` | 同一 semantic case 不得同时把成员列入正反集合 |
| `interface_contract.semantic_case_input_not_optional` | semantic case 只能改变 optional input 的存在性 |
| `interface_contract.semantic_case_output_not_optional` | semantic case 只能改变 optional output 的存在性 |
| `interface_contract.semantic_case_conflicting_same_guard` | 相同 guard 不得声明冲突的 I/O 存在性 |
| `interface_contract.layout_contract_duplicate_variant_id` | layout_contract.variants[].id 重复 ⇒ ERR |
| `interface_contract.layout_contract_invalid_guard` | layout_contract.variants[].when 未遵循 semantic_cases 的受限 guard DSL ⇒ ERR |
| `interface_contract.layout_contract_unknown_ref` | layout_contract 引用了未声明的 input/output Tensor ⇒ ERR |
| `interface_contract.layout_contract_ref_not_tensor` | layout_contract 引用的接口不是 role=tensor ⇒ ERR |
| `interface_contract.layout_contract_duplicate_tensor_ref` | 同一 layout variant 中重复声明同一 Tensor ⇒ ERR |
| `interface_contract.layout_contract_rank_mismatch` | 固定 rank input 的 logical_axes 数量不等于 rank ⇒ ERR |
| `data_distribution.accumulation_requires_normal` | 累加类算子（Reduction/ReductionComposite/Recurrence/AtomicUpdate/Histogram）的 tensor 输入未声明 `data_distribution: normal` ⇒ ERR |
| `data_distribution.non_accumulation_must_omit` | 非累加类算子声明了 `data_distribution` ⇒ ERR |

### paradigm_groups 字段说明

`op.paradigm_groups` 声明 paradigms 之间的组合关系，区分纵向融合与横向组合：

| kind | 语义 | 示例 |
|------|------|------|
| `fusion` | 纵向融合：多范式按顺序串联执行 | softmax: `[Reduction, Broadcast]` |
| `combination` | 横向组合：多范式择一，由属性值决定 | mse_loss: `[Reduction]` 或 `[Elementwise]`，取决于 `reduction` 属性 |

**规则**：

- 所有组的 paradigms 并集必须是 `op.paradigms` 的子集（未分组的视为修饰符范式，如 NumericalStable、Quantization、FusedComposite）
- `fusion` 组内 ≥ 2 基础范式（Elementwise 被其他范式吸收，不计入）
- `combination` 组必须有 `switch`（属性名）+ `when`（属性值）

**示例**：

```yaml
# softmax: 纯纵向融合
paradigms: [Reduction, Broadcast, NumericalStable, FusedComposite]
paradigm_groups:
  - kind: fusion
    paradigms: [Reduction, Broadcast]

# mse_loss: 横向组合
paradigms: [Reduction, Elementwise]
paradigm_groups:
  - kind: combination
    paradigms: [Elementwise]
    switch: reduction
    when: none
  - kind: combination
    paradigms: [Reduction]
    switch: reduction
    when: "*"
```

---

## stage 3 — shape_closure（numpy_expr 求值）

按 `outputs[].shape_rule_kind` 分流：

- **`numpy_expr`**（默认）— 在受限 AST 沙箱中执行 `outputs[].shape_rule`（numpy 子集表达式），求出每个输出的 SymbolicShape；若 `math_semantics.formula_kind=numpy_expr`，还会在正常边界样例上用具体 shape/attr 校验 formula 输出 shape，防止 `shape_rule` 写成简化/占位版本。
- **`data_dependent`** — 用于输出 shape 由输入数据值决定的算子（nonzero / unique / masked_select 等 VariableOutput，或 `splitv` 等 DynamicShape 的 value-driven 子场景）；不求解，但强制校验 `data_dependent_shape: true` + `shape_bounds.max_elements` + 建议配 `shape_rule_description`。只依赖 input shape / attribute 的输出（如 reshape / `stridedslice` 等 DynamicShape 的 attr-driven 子场景）必须写 `numpy_expr`。
- **`textual_only`** — 用于输出 shape 因数据排布格式而异的算子（如 NCHW/NHWC 的 Channel 轴位置不同）；不求解，但要求 `math_semantics.format_variants` 存在且配 `shape_rule_description`。shape_rule 可含 `${format_variants[].channel_axis}` 等占位符。

确定性 shape 规则必须完整写在 `shape_rule`：当输出 shape 同时依赖 input rank 和 attribute 时，不能只写默认分支再把完整语义放进 notes 或测试约束。纯 `Reduction` 算子不能把输出 shape 写成 `input.shape`，应按 `dim` / `keep_dims` 描述归约轴变化。

### shape_rule 示例

numpy_expr（`matmul`）：

```yaml
outputs:
  - name: c
    shape_rule_kind: numpy_expr
    shape_rule: |
      c.shape = (
          np.broadcast_shapes(a.shape[:-2], b.shape[:-2])
          + ((a.shape[-1] if transpose_a else a.shape[-2]),)
          + ((b.shape[-2] if transpose_b else b.shape[-1]),)
      )
```

data_dependent（nonzero）：

```yaml
outputs:
  - name: indices
    shape_rule_kind: data_dependent
    data_dependent_shape: true
    shape_rule_description: |
      indices.shape = (K, rank(x))，K = count(x != 0)，仅运行时已知
    shape_bounds:
      max_elements: "prod(x.shape) * rank(x)"
      output_rank: 2
      static_dims: [{axis: 1, value: "rank(x)"}]
      dynamic_dims: [{axis: 0, name: K, depends_on_value_of: x}]
```

### 子规则表

Stage 3 在分配样例 Tensor 前，对 `boundary_conditions` / `extreme_inputs` 中显式提供的正常单 Tensor shape 做元数据检查：rank、常量维及 `shape_constraints.symbols[].range`。兼容 `shapes: {x: [...]}` 与 `x.shape`；有布局变体时，按默认属性及样例覆盖选择 `logical_axes`。变秩声明的代表轴无法映射到当前 rank、缺失事实或不支持的 guard 记为未核验，不猜形状或改用默认轴序。该检查不解析 `global_constraints` 自然语言，也不证明全部语义约束。

`raises_error` 为显式负向样例，不要求落入正常支持域；`returns_empty` 仍是正常返回，只有支持域允许空维时才合法。不得仅为通过预检改成错误样例或放宽支持域；负向行为仍须有规格来源依据。非法正常样例不进入边界 shape 对照或极值样例张量生成。未提供具体 shape 的样例、TensorList 和可选缺席输入不伪装成单 Tensor 检查；合法已有结果的复用要求不变。

| 子规则 | 检查内容 |
|---|---|
| `shape_closure.shape_rule_kind_missing` | outputs[].shape_rule_kind 未声明 |
| `shape_closure.shape_rule_kind_unknown` | 不是 numpy_expr / data_dependent / textual_only；后两类仍需满足各自的额外约束 |
| `shape_closure.shape_rule_placeholder` | shape_rule 含 TODO / 占位 / 简化说明 |
| `shape_closure.reduction_shape_identity_suspicious` | 纯 Reduction 的 shape_rule 直接写成 input.shape |
| `shape_closure.sample_shape_unverified` | INFO — 未取得可解析的具体 shape；原有 synthesize 解析告警仍保留 |
| `shape_closure.sample_rank` | ERR — 正常样例 rank 超出声明范围，或与固定/折叠轴数量不匹配 |
| `shape_closure.sample_dimension` | ERR — 正常样例维度违反声明常量或符号闭区间 |
| `shape_closure.sample_layout_unverified` | INFO — 现有属性事实无法唯一选择布局轴映射，不按默认轴序推断合法性 |
| `shape_closure.synthesize_parse_error` | WARN — boundary synthesize 中 shape / attr 字面量无法解析，不能用于 shape oracle |
| `shape_closure.numpy_expr_shape_mismatch` | 正常边界样例下 shape_rule 形状与 formula 实际输出形状不一致 |
| `shape_closure.numpy_expr_formula_eval_error` | 正常边界样例下 formula 不能作为 shape oracle 执行 |
| `shape_closure.dsl_parse_error` | numpy_expr 语法错 |
| `shape_closure.dsl_eval_error` | 求值时 AttributeError / TypeError / 沙箱拒绝 |
| `shape_closure.unresolved_symbol` | 引用了未声明的 input / attribute 名 |
| `shape_closure.incompatible_dims` | 显式维冲突（如 `matmul` K 维同名约束失败） |
| `shape_closure.folded_dim_misuse` | 折叠维 `...x` 重复或不在首位 |
| `shape_closure.unregistered_symbol` | WARN — 显式维未在 `shape_constraints.symbols` 登记 |
| `shape_closure.rank_overflow` | 输出 rank 超过 `inputs[].rank_range` 上限 |
| `shape_closure.data_dependent_flag_missing` | `data_dependent` 但未配 `data_dependent_shape: true` |
| `shape_closure.data_dependent_missing_bounds` | `data_dependent` 但未配 `shape_bounds.max_elements` |
| `shape_closure.data_dependent_missing_description` | WARN — 建议补 `shape_rule_description` |
| `shape_closure.textual_only_requires_format_variants` | `textual_only` 但 `math_semantics.format_variants` 不存在 ⇒ ERR |
| `shape_closure.textual_only_requires_description` | `textual_only` 但缺 `shape_rule_description` ⇒ ERR |

### numpy_expr 支持的子集

按需可扩展，见 `scripts/evaluators/shape_eval.py`：

- `x.shape` / `x.shape[-1]` / `x.shape[:-2]`（切片 + 负索引）
- `tuple` 拼接 `+`（`(a.shape[-1],) + (b.shape[-1],)`）
- `np.broadcast_shapes(*shapes)`（numpy 标准 API 签名）
- `np.reduce_shape(shape, axis=dim, keepdims=keep_dims)`（归约输出 shape；折叠前缀形状需用负 axis 指向显式后缀维）
- `IfExp`：`a if cond else b`（符号求解用 attribute 默认值；具体样例校验用边界样例 attr）

沙箱规则：禁 import / def / class / for / while / lambda / dunder attribute；5 秒超时。

---

## stage 4 — dtype_closure

对 `dtype_policy.supported_combinations` 的每一行，执行 `outputs[].dtype_rule`（numpy 子集表达式）推导输出 dtype，与显式表交叉比对。

### dtype_rule 常见形式

```yaml
# 同 dtype 直传
dtype_rule: "y.dtype = x.dtype"
# 类型提升
dtype_rule: "c.dtype = np.promote_types(a.dtype, b.dtype)"
# 固定 dtype（如 ArgReduce 输出索引）
dtype_rule: "y.dtype = np.int64"
# 条件分支（如 complex_of）
dtype_rule: |
  out.dtype = np.complex64 if real.dtype == np.float32 else np.complex128
```

### 子规则表

| 子规则 | 检查内容 |
|---|---|
| `dtype_closure.combination_mismatch` | dtype_rule 推得 X 但显式表写 Y（典型："锁定意图"机制：当 numpy promote 表升级时，spec 不会被静默改语义） |
| `dtype_closure.combination_missing_output` | 组合行未声明某 output 的 dtype |
| `dtype_closure.dsl_parse_error` / `dsl_eval_error` | 表达式语法错 / 求值错 |
| `dtype_closure.unresolved_symbol` | dtype_rule 引用的 input 不在该组合内 |
| `dtype_closure.dtype_rule_kind_unknown` | 非 numpy_expr 的 dtype_rule_kind |

### numpy 子集支持

- `x.dtype`（input 的 dtype 字符串）
- `np.promote_types(a, b)` / `np.result_type(*xs)` — 复用 promote 表
- `np.int8 / int16 / int32 / int64 / uint8 / uint16 / uint32 / uint64 / float16 / float32 / float64 / bfloat16 / complex64 / complex128 / bool_` dtype 常量
- 比较与 IfExp：`a.dtype == np.float32`、`x if cond else y`

Promotion 表覆盖 fp16 / fp32 / fp64 / bf16 / int8 / int16 / int32 / int64 / uint* / bool / complex64 / complex128 + 窄浮点 fp4_e2m1 / fp8_e4m3fn / fp8_e5m2 / hifloat8（见 `scripts/evaluators/promote.py`）。

---

## stage 5 — boundary_min_set

按 op.paradigms 提示尚未登记的候选边界。数据源：registries/boundary_min_cases.yaml。

| 子规则 | 检查内容 |
|---|---|
| boundary_min_set.candidate_not_documented | info：候选未登记，须核对适用性，不直接导致失败，--strict 亦如此 |

tag 或关键词命中仅说明存在条目，不证明适用性或语义正确。执行、自检和独立验收必须核对：域内适用边界及明确要求的域外行为已覆盖；域外且未规定行为时在既有记录说明不适用，不新增报错或结果承诺。适用性未决先澄清。其他阶段对已声明条目的 schema、支持域和错误类型仍严格检查。

覆盖的 paradigms 见 `registries/boundary_min_cases.yaml`（当前覆盖 Reduction / NumericalStable / SlidingWindow / Padding / IndexGather / ScatterUpdate / AtomicUpdate / MaskPredicate / SortSelect / ArgReduce / Histogram / Spectral / DynamicShape / RandomSampling / Quantization / Stateful / VariableOutput / Sparse / Contraction / Elementwise / Broadcast）。

---

## stage 6 — tolerance_coverage

| 子规则 | 检查内容 |
|---|---|
| `tolerance_coverage.uncovered_output_dtype` | `dtype_policy.supported_combinations` 中所有出现的输出 dtype 必须在 `numerical_tolerance.per_dtype` 中声明容差（FAIL） |
| `tolerance_coverage.tolerance_too_tight` | `rtol` 显著低于 dtype 单步舍入量级（fp32 < 1e-7、fp16 < 1e-4、bf16 < 1e-3）⇒ WARN |
| `tolerance_coverage.per_output_unknown_output` | `numerical_tolerance.per_output` 的键必须是 supported_combinations 中已声明输出名（FAIL） |
| `tolerance_coverage.per_output_in_use` | info：spec 使用 per_output 覆盖，提示下游消费端需支持该语义 |

`per_output[输出名]` 覆盖该输出对应 `per_dtype[dtype]` 的容差；用于同 dtype 多输出需不同阈值。

---
