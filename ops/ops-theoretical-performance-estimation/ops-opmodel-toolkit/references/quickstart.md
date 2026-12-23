# 最小 MatMul 示例

本例仅供参考，用 BF16 输入、FP32 累加、BF16 输出的矩阵乘演示如何运行基线、读取周期并复评分核。已有模型可直接用自己的 case 调用[对应的 Python 入口](python-api.md)。

复现本例时，先完成[安装与工作区设置](install.md)，再从用户项目运行下列命令。

## 准备模型并运行基线

复制示例到新目录。模型已声明公共配置 `ascend_950DT`，`costs.yaml` 使用同一来源标签，示例无需额外的成本系数。

```bash
mkdir -p work
test ! -e work/my_matmul
cp -R "$OPMODEL_SKILL_DIR/assets/examples/matmul" work/my_matmul
chmod -R u+w work/my_matmul
python "$OPMODEL_SKILL_DIR/scripts/run_case.py" work/my_matmul \
  --case work/my_matmul/case.yaml --output work/baseline
```

## 查看结果并复评分核

`M=N=256, K=128`，输出块为 `128 × 128`。基线有四个输出任务，查看实际活跃核数及完整 case 总周期。

```bash
python - <<'PY'
import json
from pathlib import Path
r = json.loads(Path('work/baseline/result.json').read_text())
print(r['summary']['active_cores'], r['total_cycles'], r['evaluation']['bottleneck_pipe'])
PY
python -m accel_model.app.cli.split_run work/my_matmul \
  --config work/my_matmul/optimize/split.yaml --out work/split --verify-simpy
python "$OPMODEL_SKILL_DIR/scripts/run_case.py" work/my_matmul \
  --case work/my_matmul/case.yaml --plan work/split/split_demo/split_plan.rank1.yaml \
  --output work/with_split
```

比较 `baseline/result.json` 和 `with_split/result.json` 的 `total_cycles`；候选可能同分。继续调 tile 和 slots 时，复用这个模型及基线进入[联合搜索与复评](joint-optimization/wheel-commands.md)。
