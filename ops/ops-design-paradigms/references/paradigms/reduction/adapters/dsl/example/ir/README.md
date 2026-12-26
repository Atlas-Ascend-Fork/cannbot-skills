# Reduction NumpyIR 阶段样例

本目录按单算子组织 Reduction 范式的阶段样例，每个算子目录覆盖 ①/③/④/⑤/⑥/⑦，供 Fusion 设计流程按阶段查阅。样例是结构参考，不是被测算子的 golden。模板目录 `binary-base`、`binary-group` 对应本适配层的 Base、Group 模板，目录名沿用 IR 模板名。

> **登记说明**：本目录按设计阶段供 Fusion 设计流程查阅，不是范式命中时注入的参考实现，因此不在 `example-routes.yaml` 登记（见[范式资料维护](../../../../../README.md)“注册与校验”第 3 条）；查阅入口写在[适配层索引](../../index.md)的阅读路径和消费规则中。

## 目录

```text
example/ir/
├── README.md
└── reduce_sum/                 # 单算子 ReduceSum
    ├── common/                 # 阶段 ①/③，模板无关，该算子的所有模板共用
    │   ├── ir_after_dag.py
    │   └── ir_after_preprocess.py
    ├── binary-base/            # 阶段 ④/⑤/⑥/⑦
    │   ├── ir_after_tiling.py
    │   ├── ir_after_p0.py
    │   ├── ir_after_vf.py
    │   └── ir_after_buffer.py
    ├── binary-group/
    │   └── ...
    └── empty/
        └── ...
```

## 算子清单

| 算子目录 | 单算子 | 算子语义 | 覆盖模板 |
|---|---|---|---|
| `reduce_sum/` | `ReduceSum` | 沿归约轴求和 | `binary-base`、`binary-group`、`empty` |

各步按以下规则从算子清单选取样例：选择覆盖当前模板的单算子样例；有多个时优先选取语义同类的样例；没有样例覆盖当前模板时跳过。

## 阶段与模板

| 阶段 | 位置 | 内容 |
|---|---|---|
| ① DAG | `reduce_sum/common/ir_after_dag.py` | 纯数学 ReduceSum DAG，模板无关 |
| ③ preprocess | `reduce_sum/common/ir_after_preprocess.py` | axes/pattern、A/R 轴信息、空 tensor 标记，模板无关 |
| ④ tiling | `reduce_sum/<template>/ir_after_tiling.py` | 模板特定 `TilingData` 与 `compute_tiling` |
| ⑤ p0 | `reduce_sum/<template>/ir_after_p0.py` | `init_buffer` + 无 VF 计算流；P0 参考值见文件头 |
| ⑥ vf | `reduce_sum/<template>/ir_after_vf.py` | `vf_*` 链或 `VF_CHAINS = []`；P1 参考值见文件头 |
| ⑦ buffer | `reduce_sum/<template>/ir_after_buffer.py` | `UB_BUFFERS`、`PHASE_PLAN`、物理槽与最终访问 |

模板覆盖：

| 模板 | ④~⑦ 覆盖 |
|---|---|
| `binary-base` | 非空、A 轴分核、A 尾块、R 整根驻留；空 tensor 明确拒绝 |
| `binary-group` | 非空、A/R 双轴分核、A/R 尾块、R 分片、workspace 两阶段；空 tensor 明确拒绝 |
| `empty` | EMPTY_A / EMPTY_R，零 UB、零 IO、输出全 0/空 tensor |

P0/P1 参考值：

| 模板 | P0 | P1 |
|---|---:|---:|
| `binary-base` | 2 | 2 |
| `binary-group` | 4 | 4 |
| `empty` | 0 | 0 |

P0/P1 只作为结构参考，不通过校验脚本打印，也不作为被测算子的 golden。

## 验证方法

本目录不提供，也不要求把验证脚本落盘。生成或修改样例后，可在仓库根目录执行以下内联检查：

```bash
python3 -m py_compile \
  ops/ops-design-paradigms/references/paradigms/reduction/adapters/dsl/example/ir/reduce_sum/common/*.py \
  ops/ops-design-paradigms/references/paradigms/reduction/adapters/dsl/example/ir/reduce_sum/*/*.py

python3 - <<'PY'
import importlib.util
from pathlib import Path

root = Path("ops/ops-design-paradigms/references/paradigms/reduction/adapters/dsl/example/ir")
required = {
    "reduce_sum/common/ir_after_dag.py": ["reduce_sum_dag"],
    "reduce_sum/common/ir_after_preprocess.py": ["reduce_sum_dag", "preprocess", "Meta"],
    "reduce_sum/binary-base/ir_after_tiling.py": ["preprocess", "compute_tiling", "TilingData"],
    "reduce_sum/binary-base/ir_after_p0.py": ["preprocess", "compute_tiling", "init_buffer", "simulate_kernel"],
    "reduce_sum/binary-base/ir_after_vf.py": ["preprocess", "compute_tiling", "init_buffer", "simulate_kernel", "VF_CHAINS"],
    "reduce_sum/binary-base/ir_after_buffer.py": ["preprocess", "compute_tiling", "init_buffer", "simulate_kernel", "ir_after_buffer", "UB_BUFFERS"],
    "reduce_sum/binary-group/ir_after_tiling.py": ["preprocess", "compute_tiling", "TilingData"],
    "reduce_sum/binary-group/ir_after_p0.py": ["preprocess", "compute_tiling", "init_buffer", "simulate_kernel"],
    "reduce_sum/binary-group/ir_after_vf.py": ["preprocess", "compute_tiling", "init_buffer", "simulate_kernel", "VF_CHAINS"],
    "reduce_sum/binary-group/ir_after_buffer.py": ["preprocess", "compute_tiling", "init_buffer", "simulate_kernel", "ir_after_buffer", "UB_BUFFERS", "PHASE_PLAN"],
    "reduce_sum/empty/ir_after_tiling.py": ["preprocess", "compute_tiling", "TilingData"],
    "reduce_sum/empty/ir_after_p0.py": ["preprocess", "compute_tiling", "init_buffer", "simulate_kernel"],
    "reduce_sum/empty/ir_after_vf.py": ["preprocess", "compute_tiling", "init_buffer", "simulate_kernel", "VF_CHAINS"],
    "reduce_sum/empty/ir_after_buffer.py": ["preprocess", "compute_tiling", "init_buffer", "simulate_kernel", "ir_after_buffer", "UB_BUFFERS", "PHASE_PLAN"],
}
for rel, names in required.items():
    path = root / rel
    spec = importlib.util.spec_from_file_location("sample_" + path.parent.name + "_" + path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    missing = [name for name in names if not hasattr(mod, name)]
    assert not missing, (rel, missing)
print("reduction ir samples OK")
PY
```

检查规则：

- 阶段 ①/③ 不区分模板，必须与同一算子目录内三个模板的阶段 ④/⑤/⑥/⑦ 保持同一 ReduceSum 语义。
- 同一算子目录的同一模板，阶段文件必须按 ④→⑤→⑥→⑦ 递增，后一阶段包含前一阶段内容。
- base/group 遇到空 tensor 明确拒绝；empty 只接受空 tensor。
