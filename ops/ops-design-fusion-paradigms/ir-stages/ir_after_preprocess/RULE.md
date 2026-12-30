# ir_after_preprocess 阶段规则：预处理构建

> 本文件定义融合算子设计工作流**步骤 3（ir_after_preprocess）** 的构建规则：如何在
> `ir_after_dag.py` 基础上**增量式**新增预处理方法，产出 numpy 脚本 `ir_after_preprocess.py`（纯 IR，IR 与验证分离，运行校验由算子验证文件承担）。
> 预处理 = **归一化输入 + 算子相关推导**（去一 / 补轴 / 合轴 / pattern / shape / dtype / stride），
> 完成后为下游（tiling 等）提供**显式可查**的轴、shape、stride、dtype 信息。
> 本阶段仍是**纯数学 IR**，不引入任何硬件与存储概念。

---

## 1. 阶段定位与职责边界

### 1.1 本阶段做什么

- 在 `ir_after_dag.py` 基础上**增量式**新增预处理方法：**保留 DAG 不变，追加 `preprocess`**。
- 预处理做「归一化输入 + 算子相关推导」：shape 去一 / 补轴 / 合轴、pattern 推导、
  shape / dtype / stride 推导（见 §3、§4）。
- 预处理完成后，**显式**为下游明确轴（pattern）、shape、stride、dtype 信息。

### 1.2 与上下游的关系

- **上游**：`ir_after_dag`（步骤 1）——纯数学 DAG。
- **下游**：`ir_after_tiling`（步骤 4）——消费预处理产出的 **pattern / merged_shape / stride /
  dtype** 做切分预算与寻址；请不要在本阶段做切分。

---

## 2. 输入与输出

### 2.1 输入

| 输入 | 说明 |
|---|---|
| `ir_after_dag.py` | 上游 DAG IR（纯数学 DAG，本阶段保留不动） |
| 算子 Host 契约及范式依据 | 本步确定的接口、原始轴与派生轴、各段变换、早退条件和执行顺序 |

### 2.2 输出：`ir_after_preprocess.py`

- = `ir_after_dag.py` 的 DAG 部分 + 新增 `preprocess` 方法（增量式）。
- 纯 numpy 实现（纯 IR，不含验证）；运行校验由算子验证文件（`xxx_ir_after_preprocess_check.py`）与公共校验脚本承担，详见 `CHECK.md`。

---

## 3. preprocess 方法：按已定契约实现

### 3.1 预处理方式与 numpy 表达

按算子真实接口和范式条件落实每个适用操作及其依赖。

| 预处理方式 | 说明 | 例 |
|---|---|---|
| 输入校验 | rank 上限、空张量、dtype 支持、shape 元素数边界等合法性检查 | rank ≤ 8、非空、dtype 在支持集内 |
| axis 归一化 | 负 axis 转正、axis 排序去重、keepdim 约定 | `-1` → `rank-1`；`axes=[2,1,1]` → `[1,2]` |
| shape 去一 | 消除 size=1 的轴 | `(2,1,3)` → `(2,3)` |
| shape 补轴 | broadcast 右对齐补 1 到共同 rank | `(3,)` + `(2,3)` → `(1,3)` |
| pattern 推导 | 每轴标注类别 | `A`（对齐/不变）/ `R`（归约）/ `B`（广播） |
| axis 重排 | transpose 到规范轴序、perm 归一化（负 index、默认逆序） | 归约轴移到末尾；`perm=(-1,-2)` 转正 |
| shape 合轴 | 合并连续同类 pattern 轴（长度相乘） | `(2,3,4,5)` 合 RR → `(2,12,5)` |
| 参数归一化 | tile/broadcast 重复次数归一化（标量→列表、对齐 rank）、标量常量 dtype 对齐 | `repeats=2` → `[2,2,2]`；`scale=0.5` 转 tensor dtype |
| dtype 推导 | 多输入 type promotion（`np.result_type`）、升/降精度、累加 dtype 与输出 dtype | fp16 输入升 fp32 计算；int8 累加到 int32 |
| shape 推导 | 推导输出 shape / 合并后 shape | 广播输出 shape；reduce 去轴后 shape |
| stride 计算 | 合并坐标系各轴步长 | 见 §4.3 |

- 每种预处理方式都有**明确的实现规则**（如「去一」只删 size=1 的轴；「合轴」只合并连续同类
  pattern 轴；「axis 归一化」负 index 按 `rank + axis` 转正并去重排序）。

### 3.2 preprocess 方法的构成

- 按当前算子契约确定合法性校验、形态变换和早退分支的先后关系。实际返回与各分支的有效字段可据契约独立验证。

```text
preprocess():
    # 按已定契约顺序实现：
    # 段 1 → 某预处理方式
    # 段 2 → 某预处理方式
    # ...
    return pattern, merged_shape, stride, dtype
```

---

## 4. 预处理产物：为下游明确的信息

预处理结果承载以下信息（用**明确的字段/返回值**命名，供下游引用时显式可查）：

### 4.1 轴（pattern）

- `pattern`：一维字符串，每个字符对应合并后一个轴，标注类别（如 `"ARA"`、`"AA"`、`"AB"`）。
- 例：`shape=(2,3,4,5), axes=[1,2]` → 去一合轴后 `(2,12,5), "ARA"`。

### 4.2 shape

- `merged_shape`：归一化（去一/补轴/合轴）后的合并 shape。
- **元素数守恒**：对仅去一或合轴的变换，比较同一张量变换前的 `raw_shape` 与变换后的 `merged_shape`，两者元素总数相等。涉及广播时按算子契约核对源形状与目标形状。

### 4.3 stride

- `stride`：合并坐标系（`merged_shape`）下各轴的**元素步长**（行优先累积乘积）。
- 例：`merged_shape=(2,12,5)` → `stride=(60,5,1)`。
- 供下游 tiling / 搬运寻址使用，本阶段只算出来、**不用于实际寻址**。

多输入广播按实际操作数交付各自的 pattern 和轴映射；涉及转置时交付各操作数在当前轴序的实际 stride，广播轴取零步长。按契约将扩展项追加在首四项之后，算子检查须覆盖其语义。

### 4.4 dtype

预处理返回值第四项默认表示计算 dtype。算子契约明确规定第四项为输入 dtype 时，保留该含义，并写明计算、累加和输出 dtype 的来源。例如 FP16 归约可按输入 dtype 搬入、按 FP32 计算部分和。逐槽使用实际存储 dtype 与元素数计算字节数。

第四项接受 NumPy dtype 或 spec 规范名字符串。用规范名对照接口和计算图中的类型转换，按相应操作确认精度；打包类型按位宽核算容量。

---

## 5. 脚本结构模板

```python
"""<算子名> 预处理 IR（ir_after_preprocess）"""

import numpy as np

# ---- 常量 ----
...

# ---- DAG（来自 ir_after_dag.py，保持不变）----
def xxx_dag(x, gamma):
    u = x + gamma
    ...
    y = ...
    return y

# ---- 预处理（本阶段新增：按预处理契约实现）----
def preprocess(inputs):
    # 按契约顺序实现预处理方式，例如：
    # 段 1：axis 归一化
    # 段 2：shape 去一 / 合轴
    # 段 3：pattern 推导
    # 段 4：shape / dtype / stride 推导
    ...
    return pattern, merged_shape, stride, dtype  # 首四约定；可按实际追加扩展项（不强制恰好 4 项）

```

## 6. 自检清单

写完 `ir_after_preprocess.py` 后逐条核对：

- [ ] 保留 `xxx_dag` 不变，`preprocess` 以增量方式追加。
- [ ] 预处理操作、顺序及分支与接口契约一致、显式可查。
- [ ] 预处理结果为下游明确 pattern / merged_shape / stride / dtype。
