# 使用 wheel 完成模型侧联合寻优

实际寻优使用目标算子的模型、case 和基线结果。复现以下命令时，使用[最小 MatMul 示例](../quickstart.md)生成的 `work/my_matmul`、它的 `case.yaml` 和 `work/baseline/result.json`。给新的搜索、候选和复评结果分别使用新的目录。

## 显式联合搜索

下面调用二进制包内的 `joint_search`，比较四组 K 内层块与 L0A 槽数配置。
矩阵乘示例只声明一个 `C1` stage，因此本次阶段划分和发射策略固定；这不是多阶段搜索。
实际模型支持多种合法阶段方案时，应显式扩充 `phase_candidates`，保持 stage 完整覆盖。

```bash
python - <<'PY'
from pathlib import Path
import json
import yaml
from accel_model.model.case.config import load_config
from accel_model.optimize.dag.hooks import OpHooks
from accel_model.optimize.dag.search import joint_search

model = 'work/my_matmul'
shape = yaml.safe_load(Path('work/my_matmul/case.yaml').read_text())
cfg = load_config(model)
out = Path('work/joint_search')
out.mkdir(exist_ok=False)
report = joint_search(
    cfg, OpHooks(model), shape,
    phase_candidates=[cfg['operator']['pipeline']['phases']],
    parameter_candidates=[
        {'K_L0': 64, 'slots_l0a_c1': 1},
        {'K_L0': 64, 'slots_l0a_c1': 2},
        {'K_L0': 128, 'slots_l0a_c1': 1},
        {'K_L0': 128, 'slots_l0a_c1': 2},
    ],
    issue_policies=('default',), top_k=4, max_evaluations=4,
)
(out / 'search.json').write_text(json.dumps(report, ensure_ascii=False, indent=2))
print(report['coverage'])
for row in report['rows']:
    print(row['candidate_id'], row['cycles'], row['requested_params'])
PY
```

此段仅声明实验输入并调用 wheel 接口；候选按下一节单独运行完整 case 复评。
检查 `coverage.complete`、`by_status` 和每条 `audit`，区分已评价、非法契约、容量或依赖
淘汰以及 `budget_skipped`。`rows` 受 `top_k` 截断，不能以它的长度当作实际覆盖总数。
候选被 hook 重新派生后还要检查生效参数；不存在可行候选时保留原因并停止采纳步骤。

## 采纳模型候选并复评完整 case

本例只变化 `K_L0` 和 `slots_l0a_c1`，两者分别属于 case 输入和执行配置。
复制基线模型后应用候选；对其他模型，先按字段契约分类，不要照搬字段名。

```bash
python - <<'PY'
from pathlib import Path
import json
import shutil
import yaml
from accel_model.app.case.native_case import run_native_case

report = json.loads(Path('work/joint_search/search.json').read_text())
if not report['rows']:
    raise RuntimeError('没有可采纳候选，先检查 audit')
chosen = report['rows'][0]
target = Path('work/joint_selected')
out = Path('work/joint_reevaluated')
if target.exists() or out.exists():
    raise FileExistsError('请选择新的候选和输出目录')
shutil.copytree('work/my_matmul', target)
op_file = target / 'definition/operator.yaml'
op = yaml.safe_load(op_file.read_text())
op.setdefault('params', {})['slots_l0a_c1'] = chosen['params']['slots_l0a_c1']
op['pipeline']['phases'] = chosen['phases']
op['pipeline']['issue_policy'] = chosen['issue_policy']
op_file.write_text(yaml.safe_dump(op, sort_keys=False, allow_unicode=True))
shape = yaml.safe_load(Path('work/my_matmul/case.yaml').read_text())
shape['K_L0'] = chosen['params']['K_L0']
(target / 'case.yaml').write_text(yaml.safe_dump(shape, sort_keys=False))
result = run_native_case(target, shape, output_dir=out, derive=True, export_trace=True)
baseline = json.loads(Path('work/baseline/result.json').read_text())
print('完整 case 基线/候选周期:', baseline['total_cycles'], result['total_cycles'])
PY
```

候选没有改善时保留基线；局部搜索周期不直接与完整 case 周期比较。
模型候选还需按任务范围交给实现者，完成原正确性和同口径设备计时后才能报告设备收益。

分核方案和单独的 DAG 参数实验分别见[最小示例](../quickstart.md)和[参数寻优](../optimization.md)。

## 图动作与搜索会话

```bash
python -m accel_model.app.cli.graph_search --actions work/my_matmul
python -m accel_model.app.cli.graph_search --help
python -m accel_model.app.cli.agent_search --help
```

动作发现不等于实际应用或完成搜索。多轮比较可采用 `agent_search`；下面只演示固定基线
登记和评价，不能把会话创建本身计为结构搜索。

```bash
python - <<'PY'
from pathlib import Path
import yaml
shape = yaml.safe_load(Path('work/my_matmul/case.yaml').read_text())
spec = dict(name='matmul_model_session',
    requirements=dict(semantic='C=A@B，bf16 输入输出，fp32 累加',
                      numerical='保持模型原数值契约；本例不执行设备数值验收'),
    cases=[dict(name='base', params=shape, weight=1)],
    objective=dict(metric='weighted_geomean_ratio'), budget=dict(case_attempts=4))
with Path('work/joint_session.yaml').open('x') as f:
    yaml.safe_dump(spec, f, sort_keys=False, allow_unicode=True)
with Path('work/joint_options.yaml').open('x') as f:
    yaml.safe_dump(dict(derive=True), f)
PY
python -m accel_model.app.cli.agent_search init \
  --spec work/joint_session.yaml --output work/joint_session
python -m accel_model.app.cli.agent_search register \
  --session work/joint_session --id baseline --kind native \
  --source work/my_matmul --options work/joint_options.yaml --baseline
python -m accel_model.app.cli.agent_search evaluate \
  --session work/joint_session --candidates baseline
python -m accel_model.app.cli.agent_search status --session work/joint_session
python -m accel_model.app.cli.agent_search close --session work/joint_session \
  --reason planned_scope_complete --evidence '已完成本例固定基线评分'
```

本例显式选择兼容的耗时目标，不表示所有任务都采用它。修改目标与复用已有评价见
[外部目标接口](../framework/objectives.md)；本例的 `joint_search` 不直接接受 provider。

`requirements.numerical` 是契约说明，填写文字不会启动数值检查。
本例最后关闭会话。需要继续候选研究时，在关闭前用
`propose/register/evaluate/note/retain/defer` 维护证据；先查看对应子命令帮助。
`cases.params` 在会话中固定，不能用同一契约覆盖本来需要由候选改变的输入；固定参数
妨碍比较时，应先重新定义公平的比较契约，而不是修改已冻结会话。
候选模型目录与会话目录应分开，原目录编辑不会自动更新已登记快照。
`close` 需要真实结束原因和证据；预算耗尽或用户暂停不表示目标达成。
