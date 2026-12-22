# 公式与算子搜索使用指南

公式生成器用于验证收缩计算的轴、访问区域和循环程序。固定实现与搜索空间分别写入 `definition/` 与 `optimize/search.yaml`。

## 从公式提交算法描述

普通寻优由 agent 整理原始语义、提出实现族并生成实验配置。公式、可观察输出、输入域、允许的数值误差和重排约束来自用户。评估固定配置或固定图调参时遵守用户指定的范围。已约定独立推导时先封存算法描述，再对照参考库。

本入口支持有限的稠密 FP32 矩阵收缩、逐元素运算、广播和按轴归约。原始 `semantic.yaml` 使用现有参数化语义格式。实验中各族共用这一文件及相同的逻辑输入、物理输入面板约定、硬件和计时边界。`algorithm.yaml` 的顶层由 `axes` 和 `families` 两个必填字段组成。迁移旧描述时，删除顶层的 `version` 字段即可。以下是按行分块的两个矩阵逐元素相加的完整算法描述，行数 R 和列数 C 在原始语义中声明。

```yaml
axes: {A: [R, C], B: [R, C], Y: [R, C]}
families:
  rows:
    basis: 每个输出行仅读取两份输入的对应行。
    tiles: {R: {widths: [4, 8]}}
    outer: [R]
    body:
      - vf: add_rows
        body:
          - {name: result, op: add, args: [A, B]}
    outputs: {Y: result}
```

`axes` 列出每个外部输入和输出的逻辑轴。`tiles` 按轴声明非空正整数域，`widths` 表示片宽，`parts` 表示目标片数，后者使用向上取整的片宽。`outer` 的独立矩形片覆盖输出，尾片取实际有效范围。其余轴的迭代在 `body` 中显式描述。每个块是具名值的顺序定义，引用只允许已就绪的输入或值。

| 指令 | 字段和依赖 |
|---|---|
| 矩阵收缩 | `{name, op: contraction, args: [A, B]}`。两块均为二维，左末轴和右首轴相同。 |
| 向量调用 | `{vf: 名称, body: [原语…]}`。每条原语有 name、op 和可选 args。支持 add、sub、mul、div、maximum、copy、exp、rsqrt。sum/max 用 axis 指定消去的轴，broadcast 用 axes 指定目标轴，fill 用 axes 和 value 指定形状及常量。value 可为有限数、维度名或 `{rsqrt: 维度名}`。`materialize: true` 要求任务边界的中间值写入 GM。需要在 VF 中途写回时，在该值处拆成两个 VF。 |
| 独立分片 | `{map: 分片轴, name, leaf}`。leaf 含 body 与 yield 映射。后续同一区间可用 `名称.字段` 读取局部值，允许保存第一遍的中间结果。 |
| 有序状态 | `{fold: 分片轴, name, first, step}`。first 直接初始化首个非空片，step 用 `prev.字段` 读取前缀。每个块都给出 body 和 yield。 |
| 独立分片后归并 | `{reduce: 分片轴, name, leaf, merge}`。leaf 独立，merge 读 `left.字段` 和 `right.字段`。按相邻不相交区间生成二叉树，奇数尾片进入下一层。 |
| 状态和输出 | yield 将状态字段映射到块内值，所有更新或归并保持字段、轴和类型一致。归约状态须已消去分片轴。`outputs` 将原始可观察输出映射到结果，回放按逻辑区域核对覆盖与数值。 |

同一原语的两个输入边需要不同的值名。对平方这类重复使用同一个值的表达式，可以在 VF 内先定义一个 `copy`，再把原值和副本传给 `mul`。这个 `copy` 计入当前 VF 成本。

族的 `basis` 说明等价依据，`requires` 可按输入名声明数值区间。相同 case 中全部实现族使用同一组 `input_bounds`。已知反例应保留为单独用例。报告限定到实际回放的具体输入。声明的区间和抽样结果分别记录。将一般实数恒等式用于有限精度归约时，需另核对溢出、舍入和归约次序。

实验清单指定以下字段。文件路径相对清单解析。硬件可以是公共配置名或实际的 YAML 路径。

```yaml
kind: algorithm_search
semantic: semantic.yaml
algorithm: algorithm.yaml
hardware: hardware.yaml
costs: vector_costs.yaml
input_domain:
  dimensions: {R: {min: 1, max: 32}, C: {values: [8, 9]}}
  required: [{name: rows, params: {R: 7, C: 9}, seed: 23}]
  holdouts: [{name: first_tail, params: {R: 9, C: 8}}]
  budget: {development: 5, holdouts: 2}
  predicates: [{feature: R, op: divisible, value: 8}]
dispatch: {max_depth: 2}
mapping: {cores: [1, 2], storage: [local, gm], l0_slots: [2], budget: 8}
pipeline: {shortlist: 2, max_swaps: 2, budget: 8}
```

`costs` 引用带来源的 `vf_analytic_v1` 配置，给出实际调用成本、每种原语的吞吐和时延。可显式给出硬件的 `notifications` 成本参数。可选的 `panels` 用物理轴次序声明在 GM 中已按当前分块备好的输入面板，计时从面板就绪到全部输出写回。普通输入使用原轴顺序。上游重排需要计入计时窗口时，应显式建模该工作。验证点的 `inputs` 可显式绑定标量填充值或张量数据，其他张量按该点的 `seed` 生成，`input_bounds` 约束输入范围。

分核可比较 `affinity`、`staged` 和 `round_robin` 放置、核组配额、真实驻留与 L0 槽配置。分片几何和缓冲改变各自产生一份配置。入围的不同映射保存为可核验的 checkpoint。在该布局上，流水搜索比较同核同流水合法的相邻独立发射顺序。报告按 case 和族记录实际完成的评分和未通过的候选。缺少数值或物理执行证据的候选不能进入最终流水排名。

```bash
python -m accel_model.app.cli.graph_search --experiment "$EXPERIMENT" --output "$NEW_OUTPUT"
python -m accel_model.app.cli.graph_search --apply-domain-policy "$NEW_OUTPUT/policy.json" --input "$INPUT" --output "$REPLAY_OUT"
python -m accel_model.app.cli.graph_search --replay-pipeline "$PLAN"
```

每次执行使用新输出目录。实验产出一份跨族的 `policy.json`。给它形如 `{params: {R: 11, C: 9}, seed: 23}` 的 YAML 即可重新构图和回放。顶层 `report.json` 给出输入覆盖、冻结规则的逐点结果和性能差距。逐族 `result.json` 与入围的固定流水 `plan.json` 用于追查具体配置。[输入域、分派与证据字段](multi-case-search.md)
