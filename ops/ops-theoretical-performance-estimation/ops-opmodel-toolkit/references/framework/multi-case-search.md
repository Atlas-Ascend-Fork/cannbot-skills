# 统一方案的多 case 搜索与交付判定

搜索对象是同一份规则及其按输入重新构造的实现。`ResearchSession` 保存规则、实例、
模型评价和外部设备证据；逐 case 探索赢家不会拼接成设备交付方案。

## 建模前模板分析记录

先给出算子语义、硬件以及合法输入域。按任务图中的生产者与消费者、归约顺序、可观察状态、跨阶段活跃值和每个物理 owner 的资源推导候选模板。同一结构可按形状产生不同数量的节点。更换片宽、核数或槽深后仍遵守同一依赖与数据通路的配置保留在族内。

可在算子目录保存 `case_plan.yaml` 作为设计记录。用稳定标识记录各模板的构图规则、必要条件、预期收益、额外开销和能推翻收益假设的输入。列出覆盖重叠区和缺口。逐点关联必测项、开发样本、留出样本、实际选择及其证据。参数化域只需定义一次。历史交付清单按原有联合输入、权重、分组和数据种子保存。

## 模板搜索的输入域

用 `graph_search --experiment` 运行 `kind: algorithm_search`。实验必须提供 `input_domain`。单个输入也可以是只有一项的联合枚举。

| 输入字段 | 执行含义 |
|---|---|
| `points` | 每项有唯一的 `name` 和完整 `params`，可附 `seed`、`inputs`、正 `weight`、`group`、`basis`。精确保留每个元组及数据绑定。有限清单中用 `role: holdout` 留出整种形状。 |
| `dimensions` | 每个参数声明整数闭区间 `{min, max}` 或有限 `{values: [...]}`。省略 `max` 表示开放上界。跨轴约束放在 `where` 中。此形式可附 `required` 和 `holdouts` 两个命名验证点清单。 |
| `features`、`where`、`predicates` | 输入派生量和结构条件沿用分派谓词，例如用 `ceildiv` 推导任务波次，或按实际分核推导一核的活跃字节后声明容量阈值。整数支持比较和整除，类别支持等值和集合，复合条件支持 `all/any/not`。树只读取调用前可得的特征。 |
| `scenarios` | 对未绑定数据或种子的点展开具名数值场景。场景可带 `inputs`、`seed`、`weight`，权重与点权重相乘。相同形状的不同数组保留各自原始证据，整个形状只属于开发或留出中的一个集合。 |
| `budget`、`seed` | 维度域默认取至多 8 个开发点、2 个留出点，必选点占用相应配额。原始维度积至多 `enumeration_limit`（默认 4096）时枚举合法元组，否则探查阈值邻域和有限个种子生成的组合。代表点优先补充分片、尾块、核波次和显式谓词边界。`tensor_elements` 限定公式数值样本规模，默认 100000。 |

`points` 与 `dimensions` 选其一。例如下列输入域只有两个合法联合元组，交换两个输入的列数会被域检查拒绝。

```yaml
input_domain:
  points:
    - {name: small_tail, params: {R: 3, C: 7}, seed: 7, weight: 2}
    - {name: aligned, params: {R: 16, C: 32}, seed: 11, role: holdout}
```

公式族的可选 `when` 声明调用前的结构条件，`requires` 声明原始张量的数值区间前提。共用的 `input_bounds` 须能推出前提。相邻整除边界、并行度或容量阈值可用于选择验证点。某个槽配置放不下时要继续核对该族其他配置。公式研究的完整示例见[公式搜索指南](algorithm-search.md)。

原生算子使用相同的输入域、输出和执行入口。实验以 `operator` 指向算子目录，以 `families.<id>.adapter` 引用 `PolicyAdapter`，两者共同绑定真实硬件与执行模型。各族须提供一致的输入接口和计时范围。模板参数可来自显式有限域，也可由现有适配器的 `seed` 构图后使用其发现空间。适配器可提供 `sample_inputs(params, seed)`，也可以使用点中提供的实际张量。原生顺序由适配器参数决定，入围配置重新物化并经 SimPy 与 Replay 核对。尚缺整图实现的候选可填写 `unavailable` 的具体原因并保留 `when`。

`mapping.budget` 限定每族每点尝试的配置数，`pipeline.shortlist` 和 `pipeline.budget` 限定入围数和流水实评次数。开发点按相同硬件、成本、数值来源和完整计时范围比较。在预算内选择分派特征、模板和配置，先覆盖可执行点，再最小化按权重汇总的相对周期。可用 `dispatch.max_depth` 控制学习的树深，用 `dispatch.max_ratio` 约束相对逐点搜索最佳周期的最大比值。必要的模板适用条件随选定规则冻结。

| 输出 | 如何解读 |
|---|---|
| `template_analysis`、`ranking`、`winner` | 公式结构签名包含计算、控制流、VF 边界及物化点，排除可调片宽。逐点列出每族的候选、实际试过的配置、拒绝原因和预算内最佳族。 |
| `policy.json`、`dispatch_checks` | 叶子保存模板、参数、映射和可重建的发射顺序。在开发点上冻结后，逐一重建开发点和独立留出点。给新输入执行该策略时，重新检查输入与源身份，按该输入生成程序。 |
| `coverage` | 分列声明谓词的并集、至少一组配置通过实际核验、冻结规则成功执行三种覆盖。无条件谓词可证明声明层面的覆盖。小域即使只运行少量模型，也会枚举全部合法元组核对谓词并保留空洞的具体输入。执行证据分别标为枚举、采样或有缺口，并列明已覆盖与未观测的边界。数值证据对应实际数组与原语义。 |
| `performance` | 分别给出开发、留出及总体相对耗时的加权几何平均，保存最坏比值、相对退化、对应输入和缺少同口径对照的项。完整周期要求成本齐全。设备目标另按原目标验收。 |

对于以耗时为目标的任务，可约定相对已探索候选的容差。记 `B(c)` 为 case 在同一硬件、后端、成本与计时范围内已评合法候选的最短正耗时，`T(c)` 为选定实现或实际分派规则在该项上的耗时。逐项结果完整时，报告最坏差距 `max_c(T(c) / B(c) - 1)` 及其对应 case。单项时直接报告该比值减一；仅评过一个实现时注明参照仅有自身。缺少完整结果的项保留待评，整批达标结论保持待定。若目标还要求减少模板数，按容差找出每个 case 可接受的候选，再检查保留的模板能否由同一套可执行规则覆盖全部输入。业务目标若使用生产基线或其他指标，沿用其原有参照和约束。

## 矩阵乘加偏置的跨形状实验

[实验配置](../../assets/examples/algorithm-search/experiment.yaml)声明两个开发点和一个留出形状。`rows` 按行处理完整收缩，`partials` 沿 K 轴计算部分积再按树归并，偏置在归并后只加一次。两族共用[原始语义](../../assets/examples/algorithm-search/semantic.yaml)、[数值容差与算法描述](../../assets/examples/algorithm-search/algorithm.yaml)和[合成成本](../../assets/examples/algorithm-search/costs.yaml)。仅当原任务允许对应的浮点重排时才使用部分积方案。

```bash
E="$OPMODEL_SKILL_DIR/assets/examples/algorithm-search"
OUT="$OPMODEL_WORKSPACE/families"
python -m accel_model.app.cli.graph_search --experiment "$E/experiment.yaml" --output "$OUT"
python -m accel_model.app.cli.graph_search --apply-domain-policy "$OUT/policy.json" \
  --input "$E/input.yaml" --output "$OPMODEL_WORKSPACE/rebuilt"
```

在 `report.json` 分别检查 `ranking` 的逐族搜索、`dispatch_checks` 的冻结规则表现及 `performance` 的开发和留出对照。留出点的逐族最佳仅作诊断，禁止反向调规则后继续当作独立验证。用 [input.yaml](../../assets/examples/algorithm-search/input.yaml) 重建同一输入，核对 `rebuilt/replay.json` 的 `recipe`、`params`、`cycles`、`resources_released` 及 `event_times_equal`。输入域之外或原始配置、成本身份已变时，重新构造对应实验，不能手改签名。

实验和计划可能引用绝对路径。交接时保留语义、成本、参数、种子与重建命令，并在接收目录重新生成、回放。自定义目标及统一策略会话另见[目标](objectives.md)与[策略](policies.md)。
