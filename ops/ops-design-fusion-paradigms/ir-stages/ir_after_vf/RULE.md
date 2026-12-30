# ir_after_vf 阶段规则：VF 融合构建

> 本文件定义融合算子设计工作流**步骤 6（ir_after_vf）** 的构建规则：如何在
> `ir_after_p0.py` 基础上**增量式**表达 VF（Vector Function）融合，产出 numpy 脚本 `ir_after_vf.py`（纯 IR，IR 与验证分离，运行校验由算子验证文件承担）。
> VF 链及断链、拆链选择由融合决策确定。根据这些选择将 VF 链
> 表达成numpy代码（链内中间值留寄存器），更新具名UB实体及生命周期，记录由原生计数器取得的P1，
> 并校验 `P1 ≤ P0 + tol`（不通过则返回决策侧）。
> 本阶段仍不做同步。

---

## 1. 阶段定位与职责边界

### 1.1 本阶段做什么

- 在 `ir_after_p0.py` 基础上替换已选可融计算及必要读写；保留DAG、预处理、切分、基线绑定、非VF动作、完整控制流和输出。
- 将任务与决策侧给出的 **VF 链**（枚举相邻 Vector 操作、VF-safe 校验、断链 / 拆链决策的产物）**忠实表达**为 numpy 代码。
- 封装 VF 链（`vf_` 前缀函数），**链内中间值留寄存器、不落 UB**。
- 更新具名UB实体和内容生命周期，保留声明DB成员及真实范围；链内寄存器中间值不再占UB。
- 记录由任务与决策侧直接编制原生JSON、调用physical_p得到的P1，即当前代码UB实体同时需求峰值。
- 校验 **`P1 ≤ P0 + tol`**，不通过则返回任务与决策侧重新融合（缩链 / 拆链 / 回退）。
- 保持 `@host` / `@kernel` 标注：`preprocess` / `compute_tiling` 为 `@host`，`init_buffer` / `simulate_kernel` /
  新增 `vf_xxx` 为 `@kernel`；`xxx_dag` 不标侧别。

### 1.2 职责边界：本阶段只「表达」，不「判断 / 计算」

VF 融合涉及的判断与计算均在**任务与决策侧**完成，IR 阶段不做、也不重复做：

| 任务与决策侧负责（IR 不重复） | IR 阶段负责 |
|---|---|
| 枚举相邻 Vector 操作、VF-safe 校验、断链 / 拆链决策 | 忠实把给定 VF 链表达成 `vf_` 函数 |
| 融合后UB实体及生命周期分析 | 按实际链更新UB声明，保留DB成员和作用域 |
| 原生JSON、P1计算及IR对应审核 | 纯数值IR保持完整计算，算子验证文件复算 P1，核验 `P1 ≤ P0 + tol` |

### 1.3 与上下游的关系

- **上游**：`ir_after_p0`（无 VF 基线、P0 值、计算流）。
- **下游**：物理buffer规划消费完整融合后IR；同步消费已落实实际存储的物理IR。

---

## 2. 输入与输出

### 2.1 输入

| 输入 | 说明 |
|---|---|
| `ir_after_p0.py`及其计数结论 | 上游完整计算流、声明DB、P0机器结果及基线绑定 |
| VF 融合决策 | 相邻 Vector 操作及 VF-safe 判定、选定的 VF 链、全部写回和 UB 实体变化。P1 按§5依据完成的 IR 计算。 |
| `vf_list.md`、`survival_p1.md` 及原生计数 JSON | 核对各链实际读写、必须保留的链外写回及 P₁ |

### 2.2 输出：`ir_after_vf.py`

- 包含沿用的DAG、预处理和切分，以及用VF调用替换可融动作后的完整计算流。
- 纯 numpy 实现（纯 IR，不含验证）；运行校验由算子验证文件（`xxx_ir_after_vf_check.py`）与公共校验脚本承担，详见 `CHECK.md`。

---

## 3. VF 链（VF-safe 校验 + 成链）

### 3.1 VF 链来源：直接采用任务与决策侧的结果

「相邻 Vector 操作能否融合（VF-safe 校验）、断链与拆链」的判断**都在任务与决策侧完成**。IR 阶段不重复判断，只把决策侧给定的 VF 链忠实地表达出来：

- 决策侧判定「能成链」的相邻逐元素操作 → IR 封装为一条 `vf_` 链。
- 决策侧判定「不成链」（如归约、被搬移 / 同步隔断、超链长而拆链）的操作 → IR 平铺表达，或封装为
  计算 helper / API（不封装成 `vf_` 链）。

### 3.2 VF 链封装（`vf_` 前缀）

- VF-safe 的相邻操作封装成 **`vf_<语义名>` 函数**，如 `vf_cast_add_cast`：

  ```python
  def vf_cast_add_cast(ub_dst, ub_a, ub_b, m):
      a32 = ub_a[:m].astype(np.float32)       # vf_cast（链内临时量 a32，寄存器）
      b32 = ub_b[:m].astype(np.float32)       # vf_cast
      b32 += a32                               # vf_add（dst∩src1 in-place，复用 b32）
      ub_dst[:m] = b32.astype(np.float16)      # vf_cast
  ```

- **链内中间值留寄存器、不落 UB**：函数内局部临时量（`a32`、`b32`）表达，全部链输入和仍被链外消费的结果是 UB 接口。
- 函数体按已核实的操作顺序表达寄存器数据流，Load、每个计算步及所需 Store 均可定位。
- **链头 Load 的 dtype 必须与 UB 载体 dtype 一致**（承 `ir_after_p0` §4.1/§5.1）：
  - 载体是输入 dtype（D_T，P0 的正例形态）→ 链头第一条必须是升位 Cast
    （IR 侧写 `ub_x[:m].astype(np.float32)`，硬件对应 `vload_unpack(B16_TO_B32)` → `vcast(dtypes.float32)`），
    **不得**假定载体已是 fp32；
  - 载体已是 fp32 → 直接读（`vload`），**不得**重复 cast。
  - 反例：上游把 `.astype(COMPUTE_DTYPE)` 挂在搬入语句上、链内又对同一 buffer 做 `vload_unpack`——
    同一份数据被解释两次 dtype，数值必错。

### 3.3 不成链平铺 / 封装

- 决策侧判定不成链的操作（归约、被搬移 / 同步隔断、超链长拆分后的独立操作）可**平铺**书写，也可封装为
  计算 helper / API；两者都不得封装成 `vf_` 链。

---

## 4. UB实体与生命周期更新

- VF 融合后，**链内中间量（cast 临时量等）从 UB 移到寄存器**，不再占用 UB buffer。
- 更新实际UB实体声明，注明哪些独立中间值被寄存器传递替代；不规划不同实体的物理共槽或最终容量布局。
- 更新生命周期：消失的 buffer 不再计入存活峰值。
- 沿用步骤5的声明DB组、全部成员及保留范围，当前承载数据成员不重复计数；不能因只执行成员0而漏成员1，也不补未来可能新增的DB。

---

## 5. P1值（融合后代码UB实体同时需求峰值）

- 任务与决策侧依据当前完整IR直接编制physical_p原生JSON，保留给定程序序、每次VF全部输入/Store和适用声明DB成员；不先配槽，不手填峰值。
- 算子check调用现有脚本复算，记录P1、peak_step、trace、warnings及输入版本；峰值集合取during与pinned并集。独立审核核IR/JSON真实对应及循环/分支范围，hash不替代语义核对。
- IR只含数值计算和必要声明，不嵌入计数器、验证或动态读取结果文件。P0/P1不是最终分配槽数或字节预算。

---

## 6. P1 ≤ P0 + tol 校验与回退

- 校验：**`P1 ≤ P0 + tol`**。`tol` 为允许的容差个数，**由任务与决策侧给定**，IR 阶段只执行该不等式校验，不自行决定 `tol`。
- tol取任务已确认值或适用范式来源；来源缺失时报告缺项，不自行取0或其他默认值。
- 校验不通过时，返回任务与决策侧**重新缩 VF 链 / 拆 VF 链 / 回退重新 VF 融合**，IR 不自行改链。

---

## 7. 脚本结构模板

```python
"""<算子名> VF IR（ir_after_vf）"""

import numpy as np
from dataclasses import dataclass

# ---- 侧别标注（来自 p0，保持不变；@host / @kernel 为纯可读性装饰器）----
def host(fn):
    return fn

def kernel(fn):
    return fn

# ---- 常量 ----
...

# ---- DAG / preprocess / compute_tiling（沿用上游实现及基线绑定）----
def xxx_dag(...): ...       # DAG 数学参考，不标侧别
@host
def preprocess(...): ...
@dataclass
class TilingData: ...
@host
def compute_tiling(...): ...

# ---- UB声明（按融合结果更新，保留声明DB成员及范围）----
@kernel
def init_buffer(...): ...

# ---- VF 链（本阶段新增）----
@kernel
def vf_xxx(ub_dst, ub_src0, ub_src1, m):
    # 链内中间值留寄存器；链外仍需的结果写回 UB
    ...

# ---- 计算流（更新：调用 VF 链替换平铺计算）----
@kernel
def simulate_kernel(...):
    ...
    vf_xxx(...)   # 替换原平铺的多条计算
```

## 8. 自检清单

写完 `ir_after_vf.py` 后逐条核对：

- [ ] 已选可融动作已由VF调用替换；预处理、切分、基线绑定及非VF计算/控制流保持，完整输出未遗漏。
- [ ] 保持 `@host` / `@kernel` 标注（`xxx_dag` 除外），新增 `vf_xxx` 用 `@kernel`。
- [ ] 只忠实表达任务与决策侧给定的 VF 链，未自行做 VF-safe 判断或拆链。
- [ ] 决策侧判定成链的逐元素操作封装为 `vf_`；判定不成链的（归约 / 搬移隔断）平铺或 helper/API 封装。
- [ ] VF 链用 `vf_` 前缀封装，链内中间值留寄存器（不落 UB）。
- [ ] 按⑤的分支－动作矩阵覆盖编译期和运行期分支；操作序列不同的分链声明，序列相同的保留各自调用绑定。
- [ ] UB实体与生命周期已更新，真实寄存器中间值消除，声明DB成员与范围保持。
- [ ] 原生JSON、P1机器结果及当前代码版本一致，P1 ≤ P0 + tol校验通过；完整回退时空VF声明与完整无VF代码一致，P1=P0。
