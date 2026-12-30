# ir_after_tiling 阶段规则：Tiling 构建

> 本文件定义融合算子设计工作流**步骤 4（ir_after_tiling）** 的构建规则：如何在
> `ir_after_preprocess.py` 基础上**增量式**新增 `compute_tiling` 方法，产出 numpy 脚本 `ir_after_tiling.py`（纯 IR，IR 与验证分离，运行校验由算子验证文件承担）。
> Tiling = 依据切分算法做**多核切分 / UB 切分**，产出 `TilingData`（切分参数载体），并规范切分
> for 的循环边界与 workspace 使用信息。
> 本阶段的切分 IR 计算切分参数和存储需求，不申请 buffer。

---

## 1. 阶段定位与职责边界

### 1.1 本阶段做什么

- 在 `ir_after_preprocess.py` 基础上**增量式**新增 `compute_tiling` 方法（保留 DAG、preprocess 不变）。
- 依据本 kernel 的准入条件、切分契约和平台字段，计算**多核切分**与 **UB 切分**，产出 `TilingData`。
- 明确体现：TilingData 定义、多核/UB 切分轴与切分因子、多核切分均衡（base/rem）、切分 for 的循环边界与遍历约定、
  workspace 使用信息。

### 1.2 与上下游的关系

- **上游**：`ir_after_preprocess`（提供 pattern / merged_shape / dtype）。
- **下游**：`ir_after_p0`（消费 `TilingData` 做 buffer 申请与模板计算流）。

---

## 2. 输入与输出

### 2.1 输入

| 输入 | 说明 |
|---|---|
| `ir_after_preprocess.py` | 上游预处理 IR（提供归一切分信息） |
| 切分契约与目标平台依据 | 按当前模板落实：① TilingData 定义；② 多核切分轴 / UB 切分轴（轴索引 + 切分因子）；③ for 循环嵌套要求；④ workspace 使用信息 |

### 2.2 输出：`ir_after_tiling.py`

- = `ir_after_preprocess.py` 的 DAG + preprocess 部分 + 新增 `compute_tiling`（增量式）。
- 纯 numpy 实现（纯 IR，不含验证）；运行校验由算子验证文件（`xxx_ir_after_tiling_check.py`）与公共校验脚本承担，详见 `CHECK.md`。

---

## 3. compute_tiling 实现

沿本 kernel 的准入条件和预处理结果确定可切轴、多核与 UB 切分因子、工作覆盖、主尾分配和 workspace。入口直接实现切分契约中的计算顺序、整数运算、单位和失败条件，返回字段供下游只读消费。需要实际分配后才能定值的量保持符号，验证时经 `consts` 绑定有依据的测试值。

按候选 tile 的形状、dtype、对齐和已绑定的容量项计算所需字节，核对适用的 UB 预算。若每增加一个元素的开销恒定，其余开销固定，可用 `(ub_size − reserved) // 每元素字节数` 反解元素数上界。

---

## 4. TilingData 定义

`compute_tiling` 的产物是 **`TilingData`**（用 `dataclass` 承载，供下游只读引用）。
TilingData 的**成员因算子而异**，由切分算法及下游循环实际需要的量决定；常见通用成员的命名
**参考** `common/ir-rule.md` §2.2 / §2.3 / §2.4，不做强制限制，按算子实际生成。

### 4.1 多核切分命名

- 多核切分核索引 / 核数等参数**参考** common 的 `block_idx` / `block_dim` 命名，不做强制限制；
  按该算子已定的字段契约命名（如 `block_dim_r`、`base` / `rem` 等）。
- 若算子采用“按可切块数缩减核数”的切分算法，可写成 `block_dim = min(平台核数, 可切块数)`；
  具体以算子切分代码为准。

### 4.2 UB 切分命名

- `ub_inner`（每片大小 / 切轴内因子）、`ub_outer`（片数 / 切轴外因子 = `ceil(len / ub_inner)`）。
  无后缀字段按声明的整轴计算，核内循环按本核实际片数执行。
- 需区分多轴时可加轴后缀（`ub_inner_a`、`ub_outer_r` 等）；UB 可二维切分，多核通常单轴。
  多轴场景的切分参数按算子实际生成，轴范围与片数按 `CHECK.md` C05 核对。
- `ub_inner` 由 UB 预算决定，但预算必须按**实际分配的 UB 字节**核算，不能只用一维元素数：
  - `ub_bytes = Σ_存活槽 (db × 槽元素数 × itemsize) + sharedTmp + reserved`；
  - `reserved` 为 workspace、对齐、预留等；DB 系数由当前范式/决策侧给定，不能默认 2；
  - 二维 tile 使用 `ub_inner_axis0 × ub_inner_axis1` 的乘积，不能用单轴长度代替；
  - 混合精度时，搬入槽按 input dtype、计算槽按 compute dtype、输出槽按 output dtype 分别计；
  - 先分核再切片时，`ub_inner` 相对每核最大分片计算（均衡分核为 `base + int(rem > 0)`）。先切片再分核时，按整轴确定切片，再按实际分配给本核的切片核算容量；
  - 公式结果必须与 `init_buffer` 的实际 `np.empty` 形状逐项对账。
  `reserved` 只**预留空间**，双缓冲的槽位轮换属 p0；但预算中必须计入 p0 将声明的 DB 份数。

实际字段可采用算子专用命名。反解、扩展和最终接受候选须使用同一容量计算。

### 4.3 多核切分均衡（示例）

- 若算子采用大小核均衡切分，令 `len` 为参与多核分配的工作量（以切分契约的单位计），用每核基础量 `base`（= `len // block_dim`）、余量 `rem`（= `len % block_dim`）
  表达；命名按算子实际处理。
- 前 `rem` 个核处理 `base + 1`，其余 `block_dim − rem` 个核处理 `base`（最大负载差 1）。
- 不变式：`rem × (base + 1) + (block_dim − rem) × base == len`；整除时 `rem = 0`。

### 4.4 切分轴索引

- 记录切分轴索引（如 `ub_split_axis`）及对应因子，供下游寻址与循环边界使用。

## 5. 切分 for 的循环边界和遍历约定

切分循环**仅描述边界与遍历顺序**，不含数据搬入/计算（那属 p0/kernel）：

```python
# 多核循环：每核处理一段连续数据
for block_idx in range(block_dim):
    length = base + 1 if block_idx < rem else base    # 大小核均衡
    offset = block_idx * base + min(block_idx, rem)   # 本核起始

    # 先分核再切片：以本核长度计算循环次数
    core_tiles = (length + ub_inner - 1) // ub_inner
    for i in range(core_tiles):
        off_i = i * ub_inner                         # 本片起始
        len_i = min(ub_inner, length - off_i)        # 主片 / 尾片
```

- 上例为大小核均衡写法；若算子采用主块 + 尾块兜底或其它切分算法，按实际参数命名改写，
  核心要求是主/尾分流而非元素级 mask。
- 循环边界与遍历顺序须与本步向计算流交付的遍历契约一致。

---

## 6. workspace 使用信息

- **只记录使用信息，不实际申请 buffer**（申请属 p0）。
- 若需要 workspace，在 IR 中实现用户及系统部分的字节数计算，并说明布局和使用者；设备所需的偏移或长度按字段契约交付。即使用户部分为零，平台预留仍按来源契约计入总量。

---

## 7. 脚本结构模板

```python
"""<算子名> Tiling IR（ir_after_tiling）"""

import numpy as np
from dataclasses import dataclass

# ---- 常量 ----
...

# ---- DAG（来自 ir_after_dag.py，保持不变）----
def xxx_dag(...):
    ...

# ---- 预处理（来自 ir_after_preprocess.py，保持不变）----
def preprocess(...):
    ...
    return pattern, merged_shape, stride, dtype  # 首四约定；可按实际追加扩展项（不强制恰好 4 项）

# ---- 切分（本阶段新增：按切分契约构建 TilingData）----
@dataclass
class TilingData:
    block_dim: int
    ub_inner: int
    ub_outer: int
    base: int
    rem: int
    ub_split_axis: int

def compute_tiling(pattern, merged_shape, stride, dtype, *extra, platform=None, consts=None):
    # 段 1 多核切分
    # 段 2 UB 切分
    # 段 3 大小核均衡
    # 段 4 循环边界
    # 段 5 workspace 信息
    return TilingData(...)

```

## 8. 自检清单

写完 `ir_after_tiling.py` 后逐条核对：

- [ ] 保留 `xxx_dag`、`preprocess` 不变，`compute_tiling` 以增量方式追加。
- [ ] `TilingData` 用 dataclass 承载多核/UB 切分因子与切分均衡参数（命名按算子实际）。
- [ ] 多核切分轴、UB 切分轴索引与切分因子显式可查。
- [ ] 若采用大小核均衡，满足不变式 `rem*(base+1) + (block_dim−rem)*base == len`；`ub_outer == ceil(len/ub_inner)`
      在对应参数存在时成立。
- [ ] 实际 UB 字节（含 DB、二维 tile、partial/sharedTmp、input/compute/output dtype）不超过 `ub_size`；
      先分核再切片时，`ub_inner` 相对每核最大分片计算。

- [ ] 反解、扩展及最终接受候选使用同一容量计算；取整后的 tile 在各自预算内。
- [ ] 切分 for 循环边界与遍历约定已写明，按算子切分算法分流、无元素级掩码。
- [ ] workspace 用途、布局、用户和系统字节数的公式及单位与实际 IR 计算一致。
