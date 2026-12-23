# Spec 作者契约（spec-authoring.md）

本文是 spec.yaml 作者的**唯一契约面**：每个顶层字段填什么、合法取值、何时适用、由哪个 stage 检查。
不需要读校验器源码即可判断"怎么写能过"。与 schemas/op-spec.json、validate_spec.py
冲突时以代码为准并修本文档（test_doc_drift.py 守卫）。

校验 stage 一览（共 6 个，见 SKILL.md §4）：

| stage | rule_id 前缀 | 检查内容 |
|---|---|---|
| 1 | schema_static | JSON Schema 结构校验 |
| 2 | category_paradigm_consistency | category↔paradigm 一致性 + 声明白名单 + 支持与排除声明一致性（全量契约下互斥并覆盖官方全集） |
| 3 | (evaluator) | shape DSL 符号求解与闭包 |
| 4 | (evaluator) | dtype DSL 求解与闭包 |
| 5 | boundary_min_set | 范式边界候选覆盖（advisory） |
| 6 | tolerance_coverage | 输出容差声明覆盖 |

**校验器共 6 个 stage，默认运行完整流程**。stage 3 的受限公式小样例仅检查形状；
完整数值正确性、oracle 对拍和特殊值行为由下游 Golden/黑盒与 runner 验证。

## finding 严重级

| severity | 含义 | 门禁效果 |
|---|---|---|
| error | schema 违反 / 自相矛盾 / 声明缺失 | FAIL，阻断 |
| warning | 启发式风险提示 | 不阻断 |
| info | 建议性提示（如 stage5 候选覆盖） | 不阻断 |
| not_applicable | 该检查对 spec 声明域不适用 | 不阻断，保留痕迹 |

工具能力缺口不应写进 spec.yaml 造假通过；登记到
`.workflow/reports/spec-validation-exceptions.yaml`（由任务契约管理）。

## 顶层字段（17 个）

标注 ✱ 为 schema required。

### schema_version ✱

固定版本号字符串（当前 `"1.0"`），stage 1 校验。

### op ✱

算子身份与范式声明。

- `op.name`：算子名（snake_case）。
- `op.category`：算子类别，决定 stage 2 必需的 paradigm 集合。
- `op.paradigms`：范式列表（Elementwise / Reduction / Broadcast / Contraction /
  Indexing / Stateful / Quantization / FusedComposite / VariableOutput / ConvDX 等），
  驱动 stage 5 边界候选和 stage 2 一致性检查。**shape_rule 中引用跨输入广播语义时
  需声明 Broadcast**（paradigm_constraint.shape_rule_broadcast_requires_paradigm）。
- `op.error_codes`：声明有来源依据的报错语义。只有声明后，stage 5 的
  `*_raises` 候选才适用（applies_when: error_semantics_declared）。
- `op.paradigm_groups`：必须是 `op.paradigms` 的子集（stage 2）。

### inputs ✱ / outputs ✱

张量列表，每项至少 `name`、`dtype`、`shape`（或 `shape.symbolic`）。

- `inputs[].rank_range: [min, max]`：可选；下界含 0 才激活 stage 5 的
  `rank_zero_scalar` 候选（applies_when: rank_can_be_zero）。
- `inputs[].role=state`、`outputs[].aliasing=inplace_write`：Stateful 范式
  二选一必填（stage 2）。
- `outputs[].shape_rule`：输出形状推导式，跨输入形状关系（含广播）在此表达；
  由 stage 3 shape evaluator 符号求解。**没有独立的 broadcast 顶层字段**（已移除）。

### attributes ✱

算子属性（axis、keep_dim、eps 等），含 dtype/默认值/取值域。

### shape_constraints ✱

- `symbols`：维度符号 → `{kind, range: [min, max], relation?}`。
  range 下界为 0 的符号激活 stage 5 的 `*_zero`/`empty_tensor` 候选
  （applies_when: dim_can_be_zero）。
- 符号关系、rank 约束等按 schema；stage 3 求解闭包与矛盾。

### dtype_policy ✱

- `supported_combinations`：输入/输出 dtype 组合枚举；stage 4 推导，
  stage 6 以其中输出名为覆盖判定基准。

### math_semantics ✱

- `formula`：可执行公式声明（numpy_expr / python_block / textual_only），供下游执行。
- `reference_oracle`：oracle 声明（framework/api/`kwargs`），供下游 Golden 对拍。

写公式时保留可观察的数值语义，如掩码范围、量化取整和特殊值处理。独立参考所需的计算顺序、累加类型和舍入点应标明适用于参考计算。只有用户或权威规格明确约束生产实现时，才将相应细节写成实现要求并注明依据。允许满足相同语义和精度契约的等价算法，不得为适配候选实现改写独立参考或放宽阈值。

### numerical_stability ✱

稳定性声明（算法级说明），按 schema 结构。

### numerical_tolerance ✱

- `per_dtype` ✱：`{dtype: {rtol, atol, metric}}` —— 每个声明输出 dtype 必须覆盖
  （stage 6 error）。
- `per_output`：可选，`{output_name: {rtol, atol, metric}}` —— 按输出名覆盖
  per_dtype（如同 dtype 多输出需不同阈值）。键必须是 supported_combinations
  中已声明的输出名，否则 stage 6 error。使用 per_output 时 stage 6 给出 info：
  下游消费端须支持 per_output 语义。
- `metric` 合法取值见 `$defs.tolerance_metric`（含 `staged_relative`、`max_absolute`（配有限非负 `atol`）、`cosine_similarity`（配 `min_similarity`）、`bitwise_equal`、`max_relative`、`mean_relative`，各有必需参数）。

### boundary_conditions ✱

边界 case 数组。stage 5 按 paradigm 注册表提示覆盖——**只提示域内可达的**：

- `dim_can_be_zero`（symbols 下界含 0）→ `*_zero`/`empty_tensor` 适用
- `rank_can_be_zero`（rank_range 含 0）→ `rank_zero_scalar` 适用
- `error_semantics_declared`（op.error_codes 非空）→ `*_raises`/`index_out_of_bounds` 适用
适用但未写 → info 提示；不适用 → not_applicable 记录。**不得为消除提示而新增
来源未承诺的行为声明**。

### extreme_inputs ✱

极端输入 case（NaN/inf/极值）声明，供下游黑盒执行使用。

### determinism ✱

确定性声明（atomics/nondeterministic 等），按 schema。

### 可选字段

`layout_contract`（布局契约）、`reduction`（归约轴/累加顺序，Reduction 范式时
stage 2 要求 reduction_axes）、`semantic_cases`（语义用例）、`support_universe`
（支持域全集声明）、`support_exclusions` 相关约束、format_variants 下的
`data_distribution`（accumulation 仅 layout=normal 时合法，非 accumulation
分布不得携带 accumulation 字段）。

## 修复指引

- stage 1 schema error：按 `field_path` 定位字段并对照本文/schema 修正取值或结构。
- evaluators 子包不可用时 stage 3/4 报 SKIP；仅缺 numpy 时，stage 3 的具体形状交叉检查报 SKIP 及原因，符号 shape 校验与 stage 4 仍执行，已有错误仍为 FAIL。补齐对应依赖后重跑；SKIP 不等于通过。
- stage 5 info/not_applicable：先判断候选在声明域内是否可达，可达才补 case，
  不可达保持现状（N/A 已留痕）。
- stage 6 error：为未覆盖输出补 per_dtype 条目或声明 per_output。
