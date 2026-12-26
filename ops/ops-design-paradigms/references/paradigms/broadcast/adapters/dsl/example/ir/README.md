# Broadcast NumpyIR 阶段样例

本目录按单算子组织 Broadcast 范式的阶段样例，每个算子目录覆盖 ①/③/④/⑤/⑥/⑦，供 Fusion 设计流程按阶段查阅。样例是结构参考，不是被测算子的 golden。

> **登记说明**：本目录按设计阶段供 Fusion 设计流程查阅，不是范式命中时注入的参考实现，因此不在 `example-routes.yaml` 登记（见[范式资料维护](../../../../../README.md)“注册与校验”第 3 条）；查阅入口写在[适配层索引](../../index.md)的阅读路径和消费规则中。

## 目录

```text
example/ir/
├── README.md
└── add/                        # 单算子 Add
    ├── common/                 # 阶段 ①/③，模板无关，该算子的所有模板共用
    │   ├── ir_after_dag.py
    │   └── ir_after_preprocess.py
    └── standard/               # 阶段 ④/⑤/⑥/⑦，Standard 模板
        ├── ir_after_tiling.py
        ├── ir_after_p0.py
        ├── ir_after_vf.py
        └── ir_after_buffer.py
```

## 算子清单

| 算子目录 | 单算子 | 算子语义 | 覆盖模板 |
|---|---|---|---|
| `add/` | `Add` | 逐元素相加，输入形状不同时按 NumPy 广播规则相加（样例为 `a + b + c`） | `standard` |

各步按以下规则从算子清单选取样例：选择覆盖当前模板的单算子样例；有多个时优先选取语义同类的样例；没有样例覆盖当前模板时跳过。

## 阶段与内容

| 阶段 | 文件 | 内容 |
|---|---|---|
| ① DAG | `add/common/ir_after_dag.py` | 纯数学 DAG |
| ③ preprocess | `add/common/ir_after_preprocess.py` | DAG + 广播 shape/pattern/stride/dtype 归一化 |
| ④ tiling | `add/standard/ir_after_tiling.py` | DAG + preprocess + `TilingData` + `compute_tiling` |
| ⑤ p0 | `add/standard/ir_after_p0.py` | 增加 `init_buffer` 与无 VF 的 `simulate_kernel` |
| ⑥ vf | `add/standard/ir_after_vf.py` | 增加 `vf_*` 链 |
| ⑦ buffer | `add/standard/ir_after_buffer.py` | 增加 `UB_BUFFERS`、`PHASE_PLAN` 与最终访问 |

## 验证方法

本目录不提供，也不要求把验证脚本落盘。生成或修改样例后，可在仓库根目录执行以下内联检查：

```bash
python3 -m py_compile \
  ops/ops-design-paradigms/references/paradigms/broadcast/adapters/dsl/example/ir/add/common/*.py \
  ops/ops-design-paradigms/references/paradigms/broadcast/adapters/dsl/example/ir/add/standard/*.py

python3 - <<'PY'
import importlib.util
from pathlib import Path

root = Path("ops/ops-design-paradigms/references/paradigms/broadcast/adapters/dsl/example/ir")
required = {
    "add/common/ir_after_dag.py": ["broadcast_add_dag"],
    "add/common/ir_after_preprocess.py": ["broadcast_add_dag", "preprocess"],
    "add/standard/ir_after_tiling.py": ["preprocess", "compute_tiling", "TilingData"],
    "add/standard/ir_after_p0.py": ["preprocess", "compute_tiling", "init_buffer", "simulate_kernel"],
    "add/standard/ir_after_vf.py": ["preprocess", "compute_tiling", "init_buffer", "simulate_kernel"],
    "add/standard/ir_after_buffer.py": ["preprocess", "compute_tiling", "init_buffer", "ir_after_buffer", "UB_BUFFERS"],
}
for rel, names in required.items():
    path = root / rel
    spec = importlib.util.spec_from_file_location("sample_" + path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    missing = [name for name in names if not hasattr(mod, name)]
    assert not missing, (rel, missing)
print("broadcast ir samples OK")
PY
```

检查规则：

- 阶段 ①/③ 不区分模板，必须与同一算子目录内 Standard 模板的阶段 ④/⑤/⑥/⑦ 保持同一算子语义。
- 同一算子目录的同一模板，阶段文件必须按 ④→⑤→⑥→⑦ 递增，后一阶段包含前一阶段内容。
