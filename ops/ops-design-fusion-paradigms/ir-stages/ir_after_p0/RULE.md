# ir_after_p0 阶段规则：P0 基线构建

> 本文件定义融合算子设计工作流**步骤 5（ir_after_p0）** 的构建规则：如何在
> `ir_after_tiling.py` 基础上**增量式**新增完整UB计算流，产出numpy脚本`ir_after_p0.py`（纯IR，IR与验证分离，运行校验由算子验证文件承担）。
> 将切分循环实例化为搬入、计算和搬出，显式表达UB实体、声明DB及真实产生/消费，形成无VF基线。
> 执行 Agent 依据本 IR直接编制计数器原生JSON，计算P0，即单核UB实体同时需求峰值；值及机器证据在正式计数结论和算子验证中对账。
> 本阶段**开始引入 buffer 与计算流**（不再是纯数学），但不做 VF 融合、不做同步。

---

## 1. 阶段定位与职责边界

### 1.1 本阶段做什么

- 在`ir_after_tiling.py`基础上增量式新增完整UB计算流，保留已有DAG、预处理、切分算法及依赖；待计数参数按实际接口由基线验证绑定。
- 按 Tiling 的循环约定**实例化**三段流水（CopyIn → 计算 → CopyOut）。
- 体现本模板所需的全部代码分支。编译期和运行期选择都进入分支－动作矩阵，注明选择时机。
- 引入具名UB实体、实际申请和有依据的DB声明，明确内容生命周期及已采用的合法原地更新。
- 给出无VF代码基线，按可独立产生、消费或覆盖 UB 值的实际操作逐项表达。
- 执行 Agent 直接编制原生JSON并计算P0，保留当前代码、输入及结果的版本对应；不同实体的物理共槽布局由物理规划表达。

### 1.2 与上下游的关系

- **上游**：`ir_after_tiling`（切分循环边界与遍历约定、TilingData）。
- **下游**：`ir_after_vf`（在 P0 基线上做 VF 融合，得到 P1）。

---

## 2. 输入与输出

### 2.1 输入

| 输入 | 说明 |
|---|---|
| `ir_after_tiling.py` | 上游 Tiling IR（含 DAG / preprocess / compute_tiling），其中[切分循环的边界与遍历约定](../ir_after_tiling/RULE.md#5-切分-for-的循环边界和遍历约定)是本阶段实例化计算流的依据 |
| `template_spec.md` | 本步的动作分支、物化或重算、广播路线、API 及已声明 DB 成员 |
| 原生计数 JSON | 实际调度的 steps、读写及 pinned 对象，供算子检查器复算 P₀ |

### 2.2 输出：`ir_after_p0.py`

- = tiling的DAG、预处理、切分及必要依赖，加完整无VF的UB计算流。
- 纯 numpy 实现（纯 IR，不含验证）；运行校验由算子验证文件（`xxx_ir_after_p0_check.py`）与公共校验脚本承担，详见 `CHECK.md`。

---

## 3. 计算流实例化（按 Tiling 循环约定）

把 tiling 阶段「循环边界示意」实例化成真正的三段流水循环：

```python
for block_idx in range(block_dim):
    # 运行时分支：主尾块分流（大小核均衡）
    length = base + 1 if block_idx < rem else base
    offset = block_idx * base + min(block_idx, rem)

    # CopyIn（membase）：搬入本核数据分片
    for i in range(ub_outer):
        ...
        ub_x[:la, :lr] = gm_x[offset:offset + la, :lr]   # 搬入

    # Compute（regbase）：计算
    ub_partial[:la] = ub_x[:la, :lr].sum(axis=-1)         # reduce
    ub_sum[oa:oa + la] += ub_partial[:la]                 # 累加

    # CopyOut（membase）：搬出
    gm_y[offset:offset + length] = ub_sum[:length]         # 搬出
```

- **运行时分支**：例如 `length = base + 1 if block_idx < rem else base` 按核索引区分块大小。若 dtype 决定是否执行 Cast，按实际选择时机将各分支列入分支－动作矩阵。
- **dtype 与 Cast**：按实际输入、计算和输出 dtype 实现所需转换，各合法 dtype 均须验证。Cast 独立成语句，落点见 §4.1。
- 循环边界与遍历顺序须与 tiling 阶段的循环约定一致。

---

## 4. 动作表达（搬运 / 对齐 / API 广播 / 物化分支）

### 4.1 搬入、搬出与布局

- CopyIn / CopyOut **独立表达**，每处使用当前核、当前块的逻辑索引、偏移、有效范围与源/目标排布；
  workspace 写出、搬回及消费进入同一计算流。
- **搬运只做同 dtype 搬移，不承载 Cast**：本级无 VF 基线将搬移和类型转换作为独立动作，
  `ub_x[...] = gm_x[...]` 的源与目标 dtype 必须一致，**禁止**在搬入/搬出语句上挂 `.astype(...)`
  （如 `ub_x[...] = gm_x[...].astype(np.float32)`、`np.broadcast_to(gm_p[...].astype(np.float32), ...)`、
  `gm_y[...] = ub_y[...].astype(in_dtype)` 均为反例）。
- 升精度/降精度一律**拆成两条语句**：先按输入 dtype 搬入 staging（`ub_x`），再用独立 Cast 语句升位
  （`ub_x32[...] = ub_x[...].astype(np.float32)`）；搬出侧先 Cast 到输出 dtype 的具名 UB 槽，再同 dtype 搬出。
  Cast 的目的槽与源槽分别计 UB 容量（见 §5.1）。
- **具体范式规定优先**：先读取当前模板对buffer布局、对齐、padding、分配域及实际使用方式的明确要求，核适用条件并在IR落实；本节通用MTE规则不覆盖范式的具体规定。真实冲突按来源与交付规则处理，不凭静态命名或通用常量重设计。
- **MTE对齐按实际搬运范围核验**：定位GM↔UB实际源、目标、视图、偏移及行距；参与搬运的buffer按适用范式／API要求声明布局和分配，padding计入实际预算。通用32B行距规则不无条件施加于纯计算中间量，纯计算量仍须满足范式、指令和分配约束。
  - 默认通用MTE布局下，搬运实际使用的行距、地址偏移和分配字节按32B要求核；单行／小buffer及int8等dtype按真实itemsize与使用方式确定，不能只看shape或名字含pad。
  - 公共C08只筛查可识别直接搬运及视图别名中的确定不符；符号shape／dtype、helper或实际布局不明时列明待核项，交算子验证和审核。静态筛查通过不证明真实对齐或范式合规。
  - 算子验证按范式明确规定优先，对实际搬运及相应分配检查真实数组、视图、偏移、stride、字节与预算；不对所有`init_buffer`返回值机械套用MTE行距。
- 范式要求的轴聚合或排布转换在搬运 helper 内执行，计算消费搬运后的形态；不得仅在注释登记，
  不要求具体物理地址或完整 DMA 硬件参数。

### 4.2 对齐、padding 与清零

- 表达**对齐后形态、有效/无效区、跨度、填充值及清零**的条件、范围和程序序，使其影响实际读写与消费。
- 不用「只算有效切片」或「其他操作碰巧数值相同」省略动作；API 填充行为以范式为准。

### 4.3 API 与广播

- 计算按实际动作表达，注明操作数、源与目的、dtype、轴、有效范围及读写。单动作 helper 可封装数值仿真；多步计算和中间 UB 值须在计算流可见。已经核实的目标 API 可标注，仅影响拼写的绑定可后置。
- 广播按真实搬运后排布判断尾轴属性：

  | 方式 | 表达 |
  |---|---|
  | 随 GM→UB 搬运展开 | GM 源、展开后的 UB 目标形态、广播轴及当前目标支持该动作的依据 |
  | UB 内广播 | 具名 UB 源、目标形态、广播轴、尾轴/非尾轴及标量属性 |

- 两种方式输出都须真实参与计算；**不得用 numpy 隐式广播代替路线表达**。

### 4.4 物化 / 重算与分支（决策侧给出，IR 忠实落点）

- **物化**：一次产生、后续消费点复用结果；**重算**：各消费点从源值重新计算（临时 UB 仍计 P0）；
  **直接覆盖源**：in-place 且源原值无后续消费者时，目的与源表达为同一 UB 值的更新。
- **分支**：互斥分支的共有动作外提、仅部分分支需要的动作由条件守卫；全部代码分支（主尾块、
  dtype、广播尾轴等）在 IR 中可达落地，不省略分支。

---

## 5. UB Buffer（具名、Double Buffer、生命周期、复用）

### 5.1 具名申请

- UB buffer 用 **`ub_` 前缀 + 语义名**，语义上对应 kernel 侧（InitBuffer）、**每核一份**；
  从本阶段起按 `common/ir-rule.md` §3 用 `@host` / `@kernel` 显式标注函数所属侧：
  - `ub_x`：输入分片（搬入 buffer）
  - `ub_partial`：每片 reduce 的临时结果
  - `ub_sum`：本核累加器
  - `ub_tmp`：临时量（如 cast 中间量）
- **搬入/搬出槽的 dtype = 接口输入/输出 dtype**（`in_dtype` / `out_dtype`），计算载体另用具名槽
  （如 `ub_x32`，fp32）；**不得**用计算 dtype 变量声明搬入槽——那会把「搬入 + Cast」挤成一条语句，
  并按计算 dtype 多占一倍容量。`init_buffer` 显式接收输入 dtype 参数（如 `init_buffer(td, in_dtype)`）。
- 标注约定：`xxx_dag` 是数学参考，不标侧别；`preprocess` / `compute_tiling` 标 `@host`；
  `init_buffer` / `simulate_kernel` 标 `@kernel`。`@host` / `@kernel` 为纯可读性装饰器，无运行时语义。
- 用 `np.empty`（不初始化），**累加器在每核起始显式清零**（`ub_sum[:] = 0.0`），
  其余 buffer 读写前必被整段覆盖、无需清零。

### 5.2 Double Buffer

- DB是否启用及份数取当前范式和已确定的计算流要求；禁止DB的模板不声明DB。采用双成员声明时可写：

  ```python
  ub_x = np.empty((2, ub_inner, ...), dtype=in_dtype)   # 第一维 = 槽位（db=2）；dtype 取输入 dtype
  ```

- 只在「预取写槽」与「计算读槽」能由两个硬件单元并行的 buffer 上开 DB；
  仅本轮计算内产消的中间量（`ub_partial` 等）**不开 DB**。
- 声明注明组、成员数、实际选择及保留范围。P0基线可以只使用成员0，但适用范围内全部已声明成员均计入P0；未写入备用成员不补假写入，当前成员不重复计数。
- 声明和实际计算区分；实际轮换与物理布局按物理规划结果表达，不用未来可能开启的DB成员补本级计数。

### 5.3 内容生命周期与原地更新

- **生命周期**：即产即用（轮内产消）的中间量 vs 跨片/跨核累加的累加器。
- 已明确采用且符合具体API条件的原地更新保留真实目的写入，旧内容不能仍有后续消费者；仅有API许可不自动合并实体。
- 不同UB值的分时共槽、物理别名和最终容量布局不混入无VF基线。申请数组与视图的身份须清楚，不能用同名或重新赋值假装原地。

### 5.4 GM buffer

- GM buffer 用 **`gm_` 前缀 + 语义名**：`gm_x`（输入，外部传入）、`gm_y`（输出，
  本阶段在计算流内 `np.empty` 分配）。
- 输入 `gm_x` 由外部传入；输出 `gm_y` 在 simulate_kernel 内分配（对应后续 SetGlobalBuffer 的输出绑定）。

---

## 6. 无VF计算流基线

- P0 阶段**不做 VF 融合**：按产生、消费或覆盖 UB 值的计算动作逐项表达，可**平铺**书写，也可封装为计算 helper / API
  （不封装成 `vf_` 链）。
- 例：`ub_partial[:la] = ub_x[:la, :lr].sum(axis=-1)`（reduce）、
  `ub_sum[oa:oa+la] += ub_partial[:la]`（累加）各是一条计算。
- 该基线供`ir_after_vf`同口径比较；融合不保证峰值严格下降，按既定`P1 ≤ P0 + tol`条件核验。

---

## 7. P0值（代码UB实体同时需求峰值）

- P0只计当前无VF代码的UB实体个数，包含适用范围内已声明DB的全部成员；不按字节或核数加权，不等同实际分配槽数。
- 执行Agent根据完整IR直接编制physical_p.py的原生`steps/id/op/reads/writes`输入，保留程序序及真实读写；已声明成员的保留通过适用范围的pinned表达，不先配槽，不手工加减份数。
- 保存计数器原始输入、结果和当前版本。算子验证直接调用现有脚本复算，并打印机器取得的`P0 = N`；IR保持纯数值计算，不加入计数或验证脚手架。

```text
P0 = 给定单核程序序下，活动UB实体与适用保留成员取并集的峰值
```

- 生命周期判定：

| buffer 类型 | 生命周期 |
|---|---|
| 搬入 buffer（`ub_x`） | 轮内产消（搬入 → 计算消费），db 槽位展开计数 |
| 临时量（`ub_partial`） | 每片产消，与搬入 / 累加器重叠 |
| 累加器（`ub_sum`） | 跨片 / 整个 block 存活 |

- 例：ub_x已声明两个DB成员，计数输入pinned列出ub_x.0和ub_x.1；同时需要ub_partial和ub_sum时，工具并集计数为4，不再补一份备用成员。
- 循环/分支归约须有闭合、跨轮消费者、背景保留及峰值覆盖依据；不能无条件只取一轮。未表达的算法必要UB关系先补全IR，不从注释常数或其他表补出节点。

---

## 8. 脚本结构模板

```python
"""<算子名> P0 IR（ir_after_p0）"""

import numpy as np
from dataclasses import dataclass

# ---- 侧别标注（@host / @kernel 为纯可读性装饰器，无运行时语义）----
def host(fn):
    return fn

def kernel(fn):
    return fn

# ---- 常量 ----
...

# ---- DAG / preprocess / compute_tiling（来自前面阶段，保持不变）----
def xxx_dag(...): ...       # DAG 数学参考，不标侧别
@host
def preprocess(...): ...
@dataclass
class TilingData: ...
@host
def compute_tiling(...): ...

# ---- UB buffer 申请（本阶段新增，@kernel 语义）----
@kernel
def init_buffer(td, in_dtype, dtype):
    ub_x = np.empty((2, td.ub_inner, ...), dtype=in_dtype)  # db=2 搬入槽位：输入 dtype
    ub_x32 = np.empty((td.ub_inner, ...), dtype=dtype)      # Cast 目的槽：计算 dtype（无转换时可省）
    ub_partial = np.empty((td.ub_inner,), dtype=dtype)      # 每片 reduce 临时
    ub_sum = np.empty((td.base + 1,), dtype=dtype)          # 累加器（+1 兜底大小核均衡主核）
    return ub_x, ub_x32, ub_partial, ub_sum

# ---- 计算流（本阶段新增：三段流水 + 运行时分支）----
@kernel
def simulate_kernel(gm_x, td, in_dtype, dtype):
    gm_y = np.empty((a_len,), dtype=in_dtype)
    for block_idx in range(td.block_dim):
        ub_x, ub_x32, ub_partial, ub_sum = init_buffer(td, in_dtype, dtype)
        length = td.base + 1 if block_idx < td.rem else td.base
        ub_sum[:] = 0.0                                  # 累加器清零
        # CopyIn / Compute / CopyOut 三段流水
        ...
    return gm_y

```

## 9. 自检清单

写完 `ir_after_p0.py` 后逐条核对：

- [ ] 保留 DAG / preprocess / compute_tiling 不变，物理计算流以增量方式追加。
- [ ] 函数已按 `@host` / `@kernel` 标注所属侧（`xxx_dag` 除外）。
- [ ] 三段流水（CopyIn → 计算 → CopyOut）按 tiling 循环约定实例化。
- [ ] 矩阵覆盖本模板代码中的运行期判定和编译期特化分支；各合法 dtype 的动作及结果已核对。
- [ ] UB buffer 具名（`ub_` 前缀），累加器清零，db 槽位声明正确（ping/pong 轮换不在本阶段要求）。
- [ ] UB生命周期、已采用原地关系及声明DB保留范围明确；未规划不同实体的物理共槽。
- [ ] 搬入搬出独立表达，逻辑索引 / 偏移 / 有效范围 / 排布显式可查；对齐 / padding / 清零的条件与范围已表达。
- [ ] 搬入/搬出只做同 dtype 搬移，语句上无 `.astype(...)`；升/降精度已拆成「同 dtype 搬运 + 独立 Cast」。搬入槽声明为输入 dtype，Cast 目的槽独立计容量。
- [ ] 当前范式的具体布局／对齐要求已优先落实；实际搬运的地址、行距与分配按适用规则核验，纯计算中间量按自身约束检查；符号量和视图的待核项已在算子验证闭合，pad计入预算。
- [ ] 广播路线（随搬入展开或 UB 内显式展开）已按真实排布选定并表达，未用 numpy 隐式广播代替。
- [ ] 物化 / 重算 / 直接覆盖源已按决策落点表达；分支共有动作外提、仅部分分支需要的动作由条件守卫。
- [ ] 计算边界清楚，P0由原生JSON实际调用计数器取得，输入、结果、峰值和版本对账。
