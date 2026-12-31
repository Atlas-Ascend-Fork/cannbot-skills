# 公开复现与分享

从 Skill 根目录运行。Python 3.9+，仅使用标准库。以下是刻意构造的离线测试，未编译算子。重复领取使用独立票号，不能用 Tile 作唯一键。示例实现见 [领取源码](../assets/claim/claim_kernel.py)、[扩展模块](../assets/claim/claims.py)和[故障测试](../tests/test_review.py)。

~~~sh
python3 -B -m unittest discover -s tests
out=$(mktemp -d)
PYTHONPATH=scripts:assets/claim python3 -B - "$out" <<'PY'
from pathlib import Path
import sys
from claims import analyze
from dataset import save
queue = [[i % 16, 4] for i in range(32)]
rows = [[tile, i%4, i%4, i*10, i*10+5, i, size]
        for i,(tile,size) in enumerate(queue)]
r = analyze(rows, queue, "synthetic", Path("assets/claim/claim_kernel.py"))
r["meta"]["synthetic"] = True
assert [x["ticket"] for x in r["instances"] if x["tile"] == 0] == [0,16]
save(r, Path(sys.argv[1]) / "demo")
PY
python3 -B scripts/compute_flow.py validate "$out/demo"
python3 -B scripts/compute_flow.py view "$out/demo" --out "$out/demo.html"
echo "$out/demo.html"
~~~

预期有 32 个实例。筛选 Tile 0，两个实例的 ticket 分别为 0、16。核与时钟为合成数值，不能说明设备调度。实际设备测试另见[扩展练习](extension.md)。

工具读取 DSL 源码、设备标记和用户提供的采样，依据及限制见[数据契约](schema.md)。需要端到端基准和性能指标时，配合开源仓 ops-profiling。需要实现或优化 DSL 算子时，配合 cannbot-dsl-code-impl。本 Skill 侧重把逻辑节点与动态实例及硬件候选关联。单靠一条指令样本不能决定优化收益。

分享前在新目录仅用合成输入重建结果。检查文件名、路径、源码、设备标识、命令、账号和通信组。不要上传会话、二进制、内部样例、补丁、原始日志或其中生成的 HTML。修改明细会使摘要失效，不能用脱敏后的文件冒充实测原件。

## 双 Rank 业务选区与硬件候选

以下所有时间、PC、消息、核号和硬件事件都是合成数据。从 Skill 根目录运行，无需设备或其他 Skill。

~~~sh
out=$(mktemp -d)
PYTHONPATH=scripts python3 -B -S assets/pair.py "$out/pair"
cd "$out/pair"
pwd
cat instances/dependencies.jsonl instances/correlations.jsonl
cd - >/dev/null
python3 scripts/compute_flow.py join "$out/pair/local" --endpoints "$out/pair/endpoints.jsonl" --out "$out/joined"
python3 scripts/compute_flow.py validate "$out/joined"
echo "$out/pair/review.html"
~~~

1. 打开 review.html，在 Rank 0 的 AIC 行框选 10 到 11 µs，复制上下文至 selection.json。点“选区下钻”，Tile 7 的 ticket 0 和 16 各有 K0、K1。切换票号，K0 实例分别为 i1、i4。Rank 1 的消费者使用本地票号 3。
2. 查看 instances/dependencies.jsonl。两条归约边与一条通信边可核查。没有对齐证据，通信边的 timing.order 为 unknown，不能报告跨卡时间差。删去 endpoints.jsonl 的一端再从 local 汇合，只留下 unmatched 和两条归约边。
3. 查看 instances/correlations.jsonl。PC 8 在给定队列中唯一对应 i1。PC 12 有 i2、i4、i5 三个候选，duration 为 null。若去掉区分首个位置的 PC 特征，将脚本副本的模板与事件全部改成 12，首条也不再唯一。独立 Pipe 回放只作结构对照。
4. 保持同一终端，在 Skill 根目录运行下列命令。把任一子行票号改为另一次领取时，保存前验证应失败。换用其他实例报告或省略硬件附件也应拒绝。

```bash
python3 scripts/flow.py "$out/pair/stage.json" --context selection.json \
  --instances "$out/pair/instances" --hardware "$out/pair/samples.json"
```

可按此格式交付。观察到 Rank 0 两次领取同一分片，各执行两次归约。证据为当前选区、i1 至 i5 及通信边。无法确认跨卡延迟或 PC 12 的唯一归属。下一步仅在该问题影响优化决策时补充两侧边界校时或独立指令锚点。
