# VF 解析估算与整体切分联合搜索

`search_joint_vf` 接受同一完整 case 的 `CandidateState` 与 `ConstructionTemplate`。在
`cube`、`partitions`、缓冲与发射声明中提供整体搜索维度，在 `vf` 中为每个 VF 声明
`JointVFConstruction`。其 `tiles` 与 `lanes` 参与整图候选枚举，`plans` 声明每次
调用可用的展开与交错计划。各计划共用同一个 VF 输入输出、分区与存储契约。

以下为接入片段，需先提供实际 `base`、`template`、`vf_task`、基础计划 `whole` 和 `cann_root`。确认编译环境及接受的预测等级。示例显式接受估算，仅适用于允许该资格的任务。

```python
import os
from pathlib import Path
from dataclasses import replace

from accel_model.optimize.graph.global_search.construction import JointVFConstruction
from accel_model.optimize.graph.global_search.search_runner import search_joint_vf

interleaved = replace(whole, name="interleaved", unroll=2, interleave=2, order="interleaved")
template = replace(template, vf=(
    JointVFConstruction(vf_task, tiles=(64, 128), axis=1, lanes=(1, 2),
                        plans=(whole, interleaved)),
))
report = search_joint_vf(base, template, sdk=cann_root, work_dir=Path(os.environ["OPMODEL_WORKSPACE"]) / "vf-joint", top_k=3,
                         accept_estimated=True)
```

候选先按整体参数构造全核图。解析器按每次实际分片遍历本地计划，用最短可行周期构造
VEC 指令，并保存胜出计划、时间线与各计划的周期或拒绝原因。具有不同调用边界或
UB／就绪契约的实现各自构造整图。相同调用的满块与尾块可以选择不同的局部排程，
后续分别生成对应的函数。初筛直接使用结果中的 `screening.analytic_ranking`，
声明空间截断及候选失败保存在初筛账本中。

初筛结束后，声明空间首点通过解析评分时作为基线，与前 `top_k` 名去重后进入编译
复评。报告记录各次调用的制品和验证证据、编译整图耗时、`compiled_ranking` 与
`rejected`。同一轮内相同程序、布局与胜出计划只准备一次制品。详见
[联合搜索的编译复评](vf-costs.md)。

仅比较单一区域的显式计划见[Vec 计划](vec-plans.md)。联合搜索需要额外验证 SDK 和自动代码生成，缺少条件时按[逐调用成本](../new-operator/vf-source-prediction.md)保留解析初筛和未编译状态。明确区分不同函数体、调用次数、尾片、UB 占用以及整图计时。
