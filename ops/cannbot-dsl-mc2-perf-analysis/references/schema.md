# 数据读取和判定

v2 在单次报告目录中存放 compute-flow.json、graph.json、instances.jsonl、dependencies.jsonl 和 correlations.jsonl。入口提供摘要、文件指纹、记录数及数据身份。采集会话上层另有 index.json、evidence 和 provenance（含脚本快照与收据），整体保存以便复算。离线导入记录的精度和证据仍由导入者核实，摘要防止意外改动，不提供来源认证。

| 记录 | 语义和限制 |
|---|---|
| graph | 源码摘要、调用、行号、符号参数、循环、分支、候选读写。静态存在不等于动态执行。相同符号可能有别名、复用和特化。按版本重新建立对应 |
| instances | capture、call、rank、launch、node、tile、block、core、引擎、局部时钟和时间语义。附加 loops、k、ticket、parent、subblock 等。v1 核组不升级为物理核 |
| dependencies | from、to、kind、reason、evidence。相邻标记仅能提示候选顺序。等待必须有 wait_event。K 循环不自动证明依赖同一累加器 |
| correlations | 原始事件引用、轨道、PC、候选集合、两端位置与判据。unique 为模型下唯一，cross 的首尾不属于同一实例，ambiguous 保留多个可能，structural 只有结构关系 |
| coverage | 观测 Tile、预期 Tile、实际记录的 K 数、Vector 分片数。期望 K 或采样母数未知时不填覆盖百分比。零行、分支跳过与采样缺失分开。原始 tick 未提供频率不能换算微秒 |

~~~sh
python3 scripts/compute_flow.py validate REPORT
python3 scripts/compute_flow.py view REPORT --out flow.html
python3 scripts/compute_flow.py migrate OLD/compute-flow.json --out NEW
~~~

通过 Python 只分析需要的记录。以下在 Skill 根目录执行，REPORT 为验证过的单次路径。

~~~python
import json
from collections import Counter
from pathlib import Path
work = Counter()
with (Path('REPORT')/'instances.jsonl').open() as rows:
    for line in rows:
        x = json.loads(line)
        if 'k' in x:
            work[x['rank'],x['block'],x['core']] += 1
print(work)
~~~

配对使用 dataset.new、instance、link 和 dependency.transfer。双方独立解码同一 capture、call、group（含组代次）、sequence、protocol、source、destination、tile 和 payload 摘要。UB 增加 slot 与 generation。先验证消息范围和发布/观察事件的唯一对应，再连边。集合通信的批摘要需要同时核对切片布局。不得伪造逐 Tile 网络耗时。

双 Rank 校时使用 dependency.calibrate。每组样本按 [本端发前, 对端收后, 对端回前, 本端收后, 序号]，计数速率应先统一。依赖组内偏移近似稳定、设备内计数器可比，区间交集取中点并分段插值。gap 的 margin_ticks 是组内最大半宽，未覆盖组间突变。只对同次运行、有效时间窗调用。无校时仅有协议判序，误差范围内保持 ambiguous。不能套用到其他节点、运行或重放。

## 按消息身份汇合多个 Rank

从同一次操作的接收端、发送端采集归一化出一份只含本地边的 v2 报告。将两端分别产出的记录写为 JSONL，每行有 instance（实例 ID）、role（publish 或 observe）和 message（上面的消息字段）。确认载荷实际相等、数据范围和组代次可验证后运行以下命令。

~~~sh
python3 scripts/compute_flow.py join local --endpoints endpoints.jsonl --out joined
~~~

可附加 --clock-model 指向 calibrate 的 JSON 输出，仅在 0/1 双卡且发布、观察边界已标明时适用。输入顺序任意。缺少一端时保留 unmatched 缺口。一个端点服务多条边时需要先按方向及切片拆分。禁止只依据时间邻近构造或复制消息证据。

## 派生与复查

通过 join 或 correlate 从含 raw_hash 的报告派生新报告时，输出目录会携带 evidence/capture.raw 和 evidence/plan.json。整体移动目录后运行 validate。保留原采集会话用于 verify-session，派生包只复验引用数据和报告一致性。原始数据与计划可能包含敏感信息，禁止直接上传。校时证据缺失时 timing.order 为 unknown，省略时间差与误差。

v2 通信端点兼容单条对象和多条记录，详见[通信关系](communication.md)。用 dataset.read_call(path, rank_count) 核对完整 Rank 集合并取得报告、实例索引和逐实例前驱。旧 v1 经 migrate 后仍保留候选依赖属性。不要复用静态 graph.json 存储活动图。
