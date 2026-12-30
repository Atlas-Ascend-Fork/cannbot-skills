# numpyIR 编写规则与 IR→DSL 映射规则

> 本文定义 numpyIR 的**通用规则**与 IR↔DSL 映射规则，不绑定具体算子。ReduceSum（Reduce）以及Add（Broadcast）作为
> 样例放在附录 A/B
>
> 本规范描述 **codegen 前的最终 IR**，供 codegen 参考。`ir-stages/` 下的增量脚本不要求实现
> `NumpyIR` 类，`TilingData` 也不必是子类成员；DAG 仅存在于 stage 表达中，不属于本规范的最终
> IR 结构。各 stage 的 `@host` / `@kernel` 标注从 p0 阶段起按本规范补充。
>
> **收录范围**：§1-§9 numpyIR 编写规则、§10 DSL ↔ IR 构件映射、§11 IR→DSL 生成映射
> （§11.1-§11.7、§11.9 验证方法论）。
> **另册**：《IR→DSL 代码转换经验》（§1 踩坑记录与同步映射速查、§2 启动与性能、§3-§26 各轮实证、
> 附录 C-Y 各算子类样例）见
> 主技能的 `{abs_skill}/references/common/ir2dsl-experience.md`。引用约定：本文指向另册的节号一律带「另册」前缀；另册自引格式「§N-M」=另册 §N 节第 M 条、
> `R<k>`=Round k（=另册 §(k+1)）、裸「§11.x」指本文。「A.x / B.x」指本文附录 A/B（ReduceSum /
> broadcast_add 样例，另册不重复收录，以本文为准）。

---

## 1. IR 整体结构规则

### 1.1 IR 的抽象组成

IR 整体结构指**一个算子 IR 的抽象组成**（而非文件内容排列）。一个算子的 IR 是
一个 `NumpyIR` 类（及配套 `@host` 预处理函数），以下抽象部分**用 `@host` / `@kernel`
装饰器标注所属侧**（见 §3）：

```text

NumpyIR
├─ TilingData        # 切分参数（嵌套 @dataclass 子类成员，只读下发）
├─ preprocess()      # @host：预处理，归一化输入、算子相关推导
├─ compute_tiling()  # @host：算切分参数（不碰数据）
└─ simulate_kernel()         # @kernel：执行期 kernel 体
     ├─ init_buffer()  # @kernel：UB 申请与初始化（对应 InitBuffer）
     ├─ vf_xxx()        # @kernel：VF 计算（成链封装 vf_xxx；非 VF 链平铺或封装为 helper）
     └─ data_copy_*()   # @kernel：membase 搬运（CopyIn / CopyOut，可选封装）
```

- **preprocess**（`@host`）：预处理，归一化输入、算子相关推导（见 §4.1）。
- **TilingData**：切分参数载体（`block_dim`、`ub_inner`、`ub_outer`、主尾块等），
  作为 IR 的嵌套子类成员（见 §2、§4.2）。
- **compute_tiling**（`@host`）：构造期切分计算，产出 `TilingData`。
- **init_buffer**（`@kernel`）：UB 申请与初始化（见 §5）。
- **vf_xxx**（`@kernel`）：VF 计算，成链封装 `vf_xxx`；非 VF 链平铺或封装为 helper/API（见 §7）。
- **data_copy_\***（`@kernel`）：membase 搬运（CopyIn / CopyOut），可选封装，见 §7.4。
- **simulate_kernel**（`@kernel`）：kernel 执行体，搬运 + 计算 + 调度（见 §6.2）。

### 1.2 一次调用的执行流

```text
NumpyIR(算子输入)              # @host
  ├─ 预处理（由算子决定）
  └─ compute_tiling()         # 产出 TilingData（只读下发）

simulate_kernel(...)                  # @kernel
  ├─ ① GM buffer 分配
  ├─ ② UB buffer 申请（np.empty，对应 InitBuffer，每核一份）
  ├─ ③ （多核）计算单核三段流水：CopyIn → 计算 → CopyOut
  └─ ④ （多核归约类算子）跨核汇总，如 workspace + SyncAll 两阶段
```

IR 的全核 CPU 顺序模拟函数统一命名为 `simulate_kernel`。阶段固定入口（如 `ir_after_buffer`、`ir_after_sync`）沿用原名和签名。Ascend C 的 `Process` 执行当前 block 的完整工作范围。

### 1.3 语句组织

- 一条 IR 语句 = 一个 Ascend C 搬运或计算 API（§9 映射）；循环体即 IR 模板。

---

## 2. 变量命名

### 2.1 buffer 命名（前缀区分存储层级）

| 存储 | 前缀 | 说明 |
|---|---|---|
| GlobalMemory | `gm_` | `gm_x`（输入）、`gm_y`（输出）、`gm_workspace`（跨核交换区） |
| Unified Buffer（片上） | `ub_` | 输入分片 / 中间结果 / 累加器 / 临时量等 |
| L1 | `l1_` | `l1_x` 等（预留） |

- 前缀后接**语义名**（操作数字母或用途），如 `ub_x`、`ub_partial`、`ub_sum`、
  `ub_workspace`、`ub_tmp`（sharedTmpBuffer）。
- UB buffer 在 **kernel 侧（`init_buffer`）申请**（对应 `TPipe.InitBuffer`，每核一份），不在 host 构造期申请。CPU 顺序模拟中各 block 使用独立分配，同一物理槽的视图沿用本核分配。

### 2.2 block（多核）切分命名

- 多核切分以 **`block_idx`**（核索引）为准；切分轴、每核因子大小由**算子自己指定**，
  命名不做统一限制（如 ReduceSum 的 `block_dim_r`、broadcast_add 的 `block_dim`）。

### 2.3 UB 切分命名

- 通用名为 **`ub_inner`** / **`ub_outer`**（不带后缀）：
  - `ub_inner`：每片大小（切轴内因子）。
  - `ub_outer`：所声明轴范围的片数（`ceil(len / ub_inner)`）。整轴片数用于分配任务，核内循环按本核片数执行。
- 需要区分多轴时才加轴后缀（`ub_inner_a`、`ub_outer_r` 等）。
- UB 切分可二维（同时切两个轴）；多核切分通常单轴。

### 2.4 主尾块命名

- 主块（满段）/ 尾块的参数命名**不强制**：如 `main` / `tail`、`base` / `rem` 等，按算子切分算法与
  代码的实际命名书写；下文示例统一用 `main` / `tail`。
- 不变式：`len = (outer − 1) × inner + tail`；整除时 `tail = inner`（尾段为满段）。
- **`tail_tail`**（尾块的尾块）：用在「尾块还需再切」的嵌套主尾结构。
- kernel 内体现：`seg_len = inner if 非尾段 else tail` —— 主/尾块分流，无元素级掩码。

### 2.5 切片形式

- 多核及各片数据的寻址用 **numpy 切片形式**（如 `gm[oa:oa+la, or_:or_+lr]`），
  不做 offset / length 命名要求；不展开成一维索引，也不用 `slice` 对象预存传递（见 §6.1）。

---

## 3. host / kernel 代码如何区分

用 `@host` / `@kernel` 装饰器**显式标注**（`broadcast_add` 风格），**不依赖「在
`__init__` 里 = host」的隐含约定**——buffer 初始化即便在 `__init__` 内被调用，
加 `@kernel` 标注即明确它属 kernel 侧。

| 装饰器 | 标注对象 | 落点 |
|---|---|---|
| `@host` | host 侧函数 | 预处理、tiling 计算（归一化、算切分参数，不碰数据） |
| `@kernel` | kernel 侧函数 | buffer 初始化（`InitBuffer`）、GM buffer 分配、搬入 / 计算 / 搬出 |

- **预处理** → `@host`：归一化输入、推导 pattern（如 ReduceSum 的 axes）。
- **tiling 计算** → `@host`：算切分参数，产出 `TilingData`（只读下发）。
- **初始化 buffer** → `@kernel`：申请 UB（`InitBuffer`，每核一份）。
- **GM buffer 分配** → `@kernel`：分配输出与跨核交换区（`gm_y`、`gm_workspace`）。
- **搬入 / 计算 / 搬出** → `@kernel`：kernel 执行体。

判定流程：归一化输入、算切分参数 → `@host`；申请 buffer、搬运、计算 → `@kernel`。

---

## 4. 预处理与 tiling（@host）

### 4.1 预处理（按算子决定）

- 输入从**实际算子的输入**而来（形状、约束参数等由算子定义）。是否需要预处理、
  如何归一化，由算子决定，通用规则不规定具体输入。
- 示例：ReduceSum 由 `axes` 推导 reduce pattern（附录 A.1）。

### 4.2 tiling（`compute_tiling`）

1. 依据切分轴长度与资源预算，确定 `block_dim`、`ub_inner`、`ub_outer`（及主尾块）。
2. 多核切分算法与主/尾块（或 `base` / `rem` 等）参数按算子切分契约确定，命名不做统一限制；
   采用等长主块 + 尾块兜底时，可用 `main = len // block_dim`、`tail = len − (block_dim − 1) × main` 表达。
3. UB 切分：`ub_outer = ceil(len / ub_inner)`。
4. 封装 `TilingData`（`@dataclass` 子类成员），kernel 执行期**只读**。

---

## 5. ub / gm 内存申请（@kernel）

### 5.1 UB

- **申请**：在 **kernel 侧（`init_buffer`）** 申请（对应 `InitBuffer`，每核一份），
  不在 host 构造期。
- **用 `np.empty`（不初始化）**，不用 `np.zeros`：

```python
self.ub_x = np.empty((inner, tail_or_len), dtype=dtype)
self.ub_partial = np.empty((inner,), dtype=dtype)
self.ub_sum = np.empty((out_len,), dtype=dtype)
```

- `np.empty` 下，凡作累加器的 buffer 必须在每核起始显式清零（`ub_sum[:] = 0.0`）；
  其余 buffer（分片/中间量）读写前必被整段覆盖，无需清零。

### 5.2 GM

- GM buffer 分配同样归 **kernel 侧（`simulate_kernel`）**：输入由外部传入；`simulate_kernel` 内分配
  输出与跨核交换区（`gm_y`、`gm_workspace`），同为 `np.empty`。

---

## 6. 分核与 kernel 执行体（@kernel）

### 6.1 分核（numpy 切片形式）

- 沿切分轴把数据分给 `block_dim` 个核，当前核的索引是 `block_idx`（切分轴/因子算子自定），每核负责连续的轴区间；
  多核切分算法按算子切分契约确定（主块 + 尾块兜底、大小核均衡等均可）。
- 寻址用 **numpy 切片形式**（起止索引命名不限），不展开成一维索引，不用 `slice` 对象存中间量。
  下例以主块 `main` / 尾块 `tail` 示意；若算子采用 `base` / `rem` 等命名，按实际命名替换。

```python
for block_idx in range(block_dim):
    offset = block_idx * main                      # 本核起始（命名不限）
    length = main if block_idx < block_dim - 1 else tail   # 主块 / 尾块
    ...
    for i in range(ub_outer):
        off_i = i * ub_inner                       # 本片起始
        len_i = min(ub_inner, len - off_i)         # 主片 / 尾片
```

- 搬入/搬出写作多维切片 `gm[off_i:off_i+len_i, offset:offset+length]`（命名不限，
  只需切片形式，不预存、不传递 `slice` 对象）。
- 主尾块分流而非掩码：`length` 用 `main/tail`（或 `base`/`rem` 等实际命名）条件取，无元素级 mask。

### 6.2 kernel 执行体（三段流水 + 跨核汇总）

结构：GM buffer 分配 → UB buffer 申请（InitBuffer）→ 计算循环（单核三段流水）→ （归约类）跨核汇总。

- 切分寻址一律在循环内现场计算，不预存切片列表（host 只下发主尾块参数，kernel 用
  `block_idx` 现算，对应 `GetBlockIdx()`）。
- 搬入（membase）：GM→UB 赋值；如封装为 helper，命名 `data_copy_gm_to_ub_*`（见 §7.4）。
- 计算（regbase）：非 VF 链平铺在循环内，或封装为 helper/API（见 §7.3，如 reduce → 累加）。
- 搬出（membase）：UB→GM 赋值；如封装为 helper，命名 `data_copy_ub_to_gm_*`（见 §7.4）。
- **多核归约规则**：跨核汇总只能在 UB 上做，**不能直接从 GM 上 `sum`**——先搬入 UB
  再 reduce、再搬出（如 workspace 搬入 → `sum` → 搬出 gm_y）。

---

## 7. VF 函数如何表示

### 7.1 `vf_` 前缀约定

- `vf_` 前缀标识 VF（Vector Function）向量函数。一个 VF 函数可包含按执行顺序组织的多条计算语句；搬运原语不带 `vf_`（对应 `DataCopy` / NDDMA）。
- 一条 `vf_` 语句 = 一个计算 API，参数 `dst` 在前（对应 `AscendC::XXX(dst, src0, ...)`）。

### 7.2 `vf_` 原语写法（示例）

| 原语 | numpy 写法 | 对应 API | 约束 |
|---|---|---|---|
| `vf_add(ub_dst, ub_src0, ub_src1, m)` | `c = a + b` | `Add`（dst 在前） | 生效元素数由切片/长度表达（`x[:m]`）；支持 dst∩src1 100% 地址重叠（in-place 加） |
| `vf_cast(ub_dst, ub_src, m)` | `x.astype(dtype)` | `Cast` | 降精度 RN；**不可 in-place**（字节量不同，须独立 buffer） |
| `vf_mul(...)` / `vf_max(...)` … | `a*b` / `np.maximum(a,b)` … | `Mul` / `Max` … | 更多映射见 §9 |

### 7.3 计算怎么组织：成链封装 `vf_`，不成链平铺

计算代码按**是否属于同一个 VF 函数**二分，组织方式唯一：

**规则一：属于同一个 VF 函数的计算，必须封装成 `vf_` 前缀函数。**

- 一个 `vf_` 函数 = 一条 VF 链：**链内中间值留寄存器、不落 UB**（用函数内局部
  临时量表达，链的头尾才是 UB 接口）；函数体语句顺序即寄存器数据流，一条语句 =
  一个 API（§9）。注意：本条只约束 IR 的**计算表达**；buffer 的**登记与分配**
  以最终 IR 的 `init_buffer` 为准。B.4 的 `ub_a32/ub_b32` 属于 **p0 基线**中显式
  落 UB 的示例；若 `ir_after_vf` 已将对应 cast 融合为链内寄存器值并从最终 IR 的
  `init_buffer` 删除，则最终 IR 不再要求这些槽，P1 与预算按删除后的实际槽计。
  若最终 IR 仍登记这些槽，则 IR→DSL 必须逐块保留并物化（§11.1 buffer 一致性
  契约）。不得为已删除的槽补造，也不得删除仍登记的槽。
- 命名 `vf_<语义名>`（如 `vf_cast_add_cast`），regbase 层。
- 是否成链由 VF 融合分析决定，IR 按分析结果划分函数边界。

样例（一条 VF 链，`fp16` 三 API 成链；ReduceSum 当前样例不含 VF 链）：

```python
def vf_cast_add_cast(ub_dst, ub_a, ub_b, m):
    a32 = ub_a[:m].astype(np.float32)       # vf_cast（链内临时量 a32，寄存器）
    b32 = ub_b[:m].astype(np.float32)       # vf_cast
    b32 += a32                               # vf_add（dst∩src1 in-place，复用 b32）
    ub_dst[:m] = b32.astype(np.float16)      # vf_cast
```

**规则二：不属于同一个 VF 函数的计算，默认平铺写在 kernel（`simulate_kernel`）里；stage 中允许封装为
计算 helper 或 API 函数。**

- 单个 API 调用、被搬运（membase 读写）/ 同步隔断的计算，可直接内联在 `simulate_kernel` 的流水循环里，
  也可封装为 helper 或 API 函数。
- 封装时仍须满足「一条 IR 语句 = 一个 API」：helper 内部逐 API 表达，调用处一条语句对应一个 API；
  不得把多条计算与中间 UB 值藏在 helper 内而不表达。
- 判定口诀：**成链封装 `vf_`，不成链可平铺可封装；封装不改变一条语句 = 一个 API**。

### 7.4 membase / regbase 分层与搬运封装

| 类别 | 内容 | 落点 |
|---|---|---|
| membase | CopyIn / CopyOut（`gm↔ub` 赋值） | 可封装为 `data_copy_*` 函数，也可内联；封装时注释标 `（membase）` |
| regbase | 计算（VF 计算） | VF 链封装为 `vf_` 函数；非 VF 可平铺或封装为 helper/API（§7.3），注释标 `（regbase）` |

- membase 搬运**不强制封装**：可内联为 `gm↔ub` 赋值，也可封装为 `data_copy_*` 函数。
- 若封装，统一命名为 **`data_copy_*` 函数**，命名 `data_copy_<源>_to_<目的>_<搬运方式>`：
  - `data_copy_gm_to_ub_movealignv2`：GM→UB，MoveAlignV2 搬运（普通 DataCopy / DataCopyPad）
  - `data_copy_gm_to_ub_nddma`：GM→UB，NDDMA（随路广播搬入）
  - `data_copy_ub_to_gm_movealignv2`：UB→GM，MoveAlignV2 搬运（普通 DataCopy / DataCopyPad）
  - `data_copy_ub_to_l1_nd2nz`：UB→L1，ND2NZ（格式转换）
- stage 中已有的 `*_copy_in_part_rows` 一类 helper，按上述规则归一为 `data_copy_gm_to_ub_<对象>`；
  例如 `_copy_in_part_rows` → `data_copy_gm_to_ub_part_rows`（`*` 表示被搬运对象）。
- 随路广播搬入的参数约定：`data_copy_gm_to_ub` 的 `bcast_view` 形参为
  `(merged_src, merged_out)` 元组（合并坐标系下「源 shape / 广播目标 shape」，随
  IR 成员 `a_bcast/b_bcast` 透传，实现内解包取目标 shape）；`None` = 该操作数
  pattern 全 'A'，走连续切片搬运（样例见 B.5）。
- 一条语句 = 一个 API（§9）；count mask 由切片/长度表达（`x[:n]`），不写逐点循环体。

## 8. double buffer 怎么开

- 与单 buffer 版的**唯一差异**只在搬入 buffer 开双槽；计算/输出/其它结构一致。
- **声明**：输入分片开双槽位 `ub_x = np.empty((2, inner, ...))`（第一维 = 槽位，DB=2）；
  即产即用或跨片累加的 buffer 不开 DB。
- **开 DB 判据**：buffer 跨 MTE↔Vector 主链路（预取写槽与计算读槽并行）→ 开；只在
  本轮计算内产消的中间量 → 不开。
- **槽位写法**：`ping = i % 2`，`pong = (i + 1) % 2`（由循环序号直接算，不维护交换态）。
- **流水结构**（prologue → steady）：

```python
# Prologue：预取第 0 片到槽 0
ub_x[0, :len0, :lr] = gm_x[0:len0, ...]

# Steady：算 ping 槽 + 预取下一片到 pong 槽
for i in range(ub_outer):
    ping = i % 2
    pong = (i + 1) % 2
    # 计算（regbase）：reduce + 累加，非 VF 链平铺（算 ping 槽）
    for j in range(len_a):
        ub_partial[j] = ub_x[ping, j, :lr].sum()
    ub_sum[...] += ub_partial[:len_a]
    if i + 1 < ub_outer:                             # 预取下一片（与计算逻辑重叠）
        ub_x[pong, :nxt_len, :lr] = gm_x[...]
```

- 该层不引入细粒度同步（SetFlag/WaitFlag 暂不表达）；DB 代价是 buffer 峰值翻倍。
- 术语对照：本节 IR 侧 prologue / steady / 末轮只算（§11.6 的 drain）在 feature-dsl-map.md 记作 warmup / steady / drain，同一结构。

---

## 9. numpy 表达 ↔ API 映射（paradigm-api-inventory.md 吸纳）

### 9.1 总纲

- **一条 IR 语句 = 一个 Ascend C API**；numpy 表达按映射逐条对照，**不得想当然
  一对一**（复合表达式按 §9.5 拆条或换融合 API）。
- 需传 config 的 API（`Div/Sqrt/Exp/Ln…`）映射时注意参数。

### 9.2 搬运

| numpy 表达 | API | 备注 |
|---|---|---|
| `ub = x[off:off+n]` / `y[off:off+n] = ub` | `DataCopy` | 连续搬运，需 32B 对齐 |
| `ub = x[a0:a1, b0:b1]` | `DataCopy` | 高维切分（blockCount/blockLen/stride） |
| `ub = x[tuple(slices)]` | `DataCopy` | 切片搬运（多维子集） |
| `ub = np.broadcast_to(x, shape)[tile]` | NDDMA `DataCopy` | 随路广播，前置 `NdDmaDci` |
| `ub = x[gm_slice]` / `y[gm_slice] = ub` | `DataCopyPad` | 非对齐搬入/搬出（补 pad 至 32B） |

- `DataCopy` 与 `DataCopyPad` 按切片**对齐属性**分派（行首/行长是否 32B 对齐，由 tiling 与元素宽推出）——IR 语句语法不区分两者；DSL 侧 mem_copy 自动按对齐正确搬运（§11.4）。

### 9.3 逐元素算术 / 逻辑 / 比较 / 转换（要点）

- `a+b`→`Add`；`a-b`→`Sub`；`a*b`→`Mul`（`x*x` 即 Square）；`a/b`→`Div`（需 config）。
- tensor⊗标量：`a+c`→`Adds`、`a*c`→`Muls` 等（标量可前可后）。
- `np.maximum(a,b)`→`Max`；`np.abs`→`Abs`；`np.sqrt`→`Sqrt`（需 config）；
  `np.exp`→`Exp`（需 `ExpConfig`）；`np.log`→`Ln`（需 config）；
  `np.tanh`→`Tanh`（RegBase 白名单内，见 `regbase_api_whitelist.md`）。
- `np.sin/cos` 不在 RegBase 白名单内；遇到须由范式/决策侧提供替代实现，不能按 §9.3 直接映射。
- `a & b`→`And`；`a | b`→`Or`；`~x`→`Not`；`x<<k`→`ShiftLeft`（移位位数为标量或 tensor 均同一 API）。
- 比较：`a==b`→`Compare`（CMPMODE）；`x==0`→`Compares`；`np.where(m,a,b)`→`Select`。
- 转换：`x.astype(dtype)`→`Cast`（**不可 in-place**，字节量不同）。

### 9.4 归约

| numpy 表达 | API | 备注 |
|---|---|---|
| `x.sum(axis=k)` / `x.max(axis=k)` / `x.prod(axis=k)` | 高阶 `ReduceSum`/`ReduceMax`/`ReduceProd` | `Pattern::Reduce::AR`/`RA` |
| `x.sum()` / `x.max()` / `x.min()` | 基础 `ReduceSum`/`ReduceMax`/`ReduceMin` | 需 sharedTmpBuffer |
| `x.reshape(-1, R).sum(-1)` | `ReduceRepeat` | R 恰为 repeat 长度时单条 |
| 多核归约（跨核汇总 partial） | **workspace GM + `SyncAll` 两阶段** | 不走原子累加 |

### 9.5 拆条规则（一条 numpy 原语 ≠ 一条 API）

| numpy 表达 | API 数 | 拆成 |
|---|---|---|
| `x.mean(axis=k)` | 2 | 高阶 `ReduceSum` → `Muls`(×1/R) |
| `1.0/np.sqrt(v+eps)` | 2 | `Adds`(+eps) → `Rsqrt` |
| `(x*x).sum(axis=k)` | 2 | `Mul`（两 src 同）→ 高阶 `ReduceSum` |
| `np.maximum(a+b, 0)` | 1 | `AddRelu`（不是 `Add`+`Relu`） |
| `d += a * b` | 1 | `MulAddDst`（省中间 buffer） |
| `x[m.astype(bool)]` | 1 | `GatherMask` |
| `np.where(a>b, a, b)` | 1 | `Max`（不拆 Compare+Select） |
| `np.where(x>0, x, 0)` | 1 | `Relu` |

### 9.6 特殊映射

- `np.broadcast_to` **不是计算 API**：GM 源用 NDDMA `DataCopy` 随路广播；UB 源按 VF
  是否同链消费决定 load 广播或真实展开。
- `reshape/tile/repeat/concat` **无 API**：属视图 / 搬运参数问题，不产生 IR 语句。
- 语义由别的机制承担：多核归约→workspace+`SyncAll`；尾块 padding→`DataCopyPad`+
  `SetPadValue`；轴切分/UB 分块/核数→host tiling。
- 确认不存在（遇到即停下换写法）：`np.log2/log10`（只有 `Ln`）、`x**y`（无 `Pow`）、
  `np.sign/floor/ceil/round`、`np.sin/cos/tan`（不含 `np.tanh`；`np.tanh` 按 §9.3 映射 `Tanh`）、`np.mod/fmod`、显式 `Broadcast`、
  沿轴 `argmax`（全量用 `ReduceMax` 出值+索引）、`Where`（用 `Select`）。
- 旧名→新名（CANN 9.1.0）：`BlockReduceXxx`→`ReduceDataBlock`、`WholeReduceXxx`→
  `ReduceRepeat`、`RepeatReduceSum`→`ReduceRepeat`、`CompareScalar`→`Compares`、
  `CastDeq`→`CastDequant`、`SetAtomicNone`→`DisableDmaAtomic`。

---

## 10. DSL ↔ IR 构件映射

> §7–§9 定义 **IR 表达 → Ascend C API** 方向；本节补齐 **DSL 实现 → IR 表达** 的
> 逆向对照（DSL→IR 转换的构件翻译依据）。正向 **IR → DSL 生成映射**见 §11。

| # | DSL 构件（源码形态） | IR 构件（numpyIR 表达） | 差异要点 |
|---|---|---|---|
| 1 | `Channel(MemLoc.UB, shape, dtype, depth=2)` + `produce/consume` 时序（warmup→steady→drain） | `np.empty((2, tile_elems))`（第一维 = DB 槽位）+ `ping = i % db`/`pong = (i+1) % db` 轮换（§8） | 开 DB 判据同源（跨 MTE↔Vector 主链路）；即产即用中间量**两侧同样落 UB**：IR 显式申请（db=1，B.4），DSL 须申请同条目槽并物化（§11.1 buffer 一致性契约）；槽声明须**一维平铺**（2D UB 切片 mem_copy 物理映射错位，另册 §1 坑 1）；Channel 在 `__call__` 内申请（每核一份）；正向时序展开见 §11.6 |
| 2 | 有效步长（广播轴 stride=0）+ 搬入三形态 flat / repeat / bcast | `data_copy_gm_to_ub(..., bcast_view)`：全 'A' 连续切片；含 'B' 在 `np.broadcast_to(gm, merged_out)` 视图上切片（§9.6/B.5） | DSL 步长参数化的三种逐行拷贝，IR 归并为「连续切片 / 广播视图切片」两种；UB 单元素源的 VF load 广播见 §9.6。正向生成扩展为**四形态** full/seg_repeat/col_unit/col_part（前三者与 flat/repeat/bcast 同义；right 区含本操作数广播轴 → col_part，host 物化降级 full），判定条件与各形态循环结构见 §11.4 |
| 3 | fp16 链 `vload_unpack→vcast→vstore(ub_a32/ub_b32)→vload→vadd→vstore(ub_b32 in-place)→vload→vcast→vstore_pack` | `vf_cast` 升 fp32 ×2 → `vf_add`（dst∩src1 in-place）→ `vf_cast` 降 RN（§7.2/B.3） | IR 显式 UB 中间量 `ub_a32/ub_b32`（db=1）与「加法结果复用 `ub_b32`、省 `ub_c32`」（B.4）在 DSL 侧**同样落 UB**：链在这些位置经同名 Buffer 物化（store→load），不得以寄存器直通省略（§11.1 buffer 一致性契约） |
| 4 | 编译变体键（dtype/classes/b/d/rows_cap/row_pitch）+ 运行期标量（sh/sa/sb/主尾因子） | 单一 `TilingData`（`@dataclass`）只读下发（§4.2） | 编译期/运行期判定：与形状无关的静态量（dtype/pattern/切轴/容量）编译期定，随形状变化的量（长度/步长/主尾因子）运行期传；IR 不做该区分，全部进 TilingData；**形状全特化**（sh/sa/sb/尾块标记全进编译键，`__call__` 零标量）同样可行且分支全 `const_expr` 化，代价为每新形状一次 ~2.5s JIT 编译；取舍见 §11.2 |
| 5 | `rows_cap/row_pitch` 二维 UB 几何（row_pitch 留 VL 余量做 count mask） | `tile_elems` 一维预算 = `(ub − reserved) // ub_per_elem`（B.4） | DSL 为 mask_counter 预留 VL guard；IR count mask 由切片长度表达（§7.2），无 guard，预算为一维元素数 |
| 6 | UB 内段只收 class'0' 轴 + 32B 对齐 | UB 切轴不限类别（从右往左自动选轴，B.2）+ 256B 对齐优先（尽力而为） | 两侧 tiling 约束不同（IR 更宽）。「只收 class'0' 轴」是**充分非必要**约束——右扫亦可吸收广播轴（段轴落广播轴 → 该操作数成 seg_repeat/col_unit 反而省搬运；right 区含广播轴 → col_part 物化，§11.4），但吸收停止阈值须收紧为 `2×(acc+VL)>cap`（d==b 退化时两行×(内段+VL) 的预算矛盾，原 `acc>cap` 过松）；完整换算算法见 §11.3 |
| 7 | tile 级主尾分流 + 段级 `mask_counter`/`update_mask` 元素掩码 | tile 级与段级均主尾分流（§2.4），count mask 由切片 `x[:m]` 表达 | DSL 元素级掩码 ↔ IR 尾段长度截断；IR 无掩码语句 |
| 8 | GM flat `(1,n)` 视图 + `sh/sa/sb` 参数化寻址（`_geom` 反解坐标） | `gm.reshape(merged)` 多维合并视图 + `tile_box` 切片寻址（B.1/B.3） | 合并坐标系两侧一致；DSL 压平 + 步长表，IR 保留多维 numpy 切片（§2.5）；两侧 reshape 均零拷贝（SetGlobalBuffer） |

---

## 11. IR → DSL 生成映射（broadcast_add 全链）

> 本节是 **IR → DSL 正向生成** 的实操映射，补齐 §10 条 6 所留的「换算算法」。DSL 实现采用 `@host/@kernel/@jit` +
> `Channel` + raw VF。命名对照：§10 的 flat/repeat/bcast ↔ 本节
> full/seg_repeat/col_unit（+新增 col_part）。

### 11.1 整体结构映射

| IR 构件 | DSL 落点 |
|---|---|
| `NumpyIR` 类 + host 入口 `broadcast_add(a,b,c)` | torch 门面 `broadcast_add(a, b, c=None)`（纯 Python 不追踪）：校验 → 布局/tiling/形态判定 → `_HOST_CACHE[参数元组]` 缓存 → `host_op.run(a.view(-1), b.view(-1), c.view(-1))` → 返回 c |
| `preprocess`（@host 纯推导） | 纯 Python 函数原样移植：`broadcast_out_shape` / `merged_layout` / `_effective_strides`（广播轴步长置 0） |
| `compute_tiling`（@host） | 纯 Python `compute_tiling(...)` → `TilingParams`（§11.3） |
| `TilingData`（单类只读下发） | 拆两半：编译期键 → `Kernel.__init__` 参数；运行期值 → `__call__` 参数（§11.2） |
| `simulate_kernel`（@kernel） | `@kernel class`：`__call__(self, a: Tensor, b: Tensor, c: Tensor)` 设备入口（无返回） |
| `init_buffer`（UB 每核一份） | `Channel(MemLoc.UB, shape, dtype, depth=...)` / `Buffer(MemLoc.UB, dtype, make_layout((元素数,)))` 在 **`__call__` 体内**申请（每核一份；rms_norm 样例放 `__init__` 亦可）；**逐块 1:1，受下方 buffer 一致性契约约束** |
| `vf_xxx` / `data_copy_*` / `tile_box`（@kernel 函数） | `@jit` 方法（可读 `self._*` 编译期常量）：`_tile_geom`（几何寻址）/ `_load_tile`（搬入）/ `_vf_step`（计算）/ `_out_step`（搬出） |
| （IR 无对应） | `Host` 类 `@host def run`：体内 `op = Kernel(编译键...)` → `op[block_dim](a, b, c)` 启动（kernel 实例只能在 @host 体内构造启动） |

- DSL `@host` 函数必须无返回值（torch 门面为纯 Python、不追踪，不受此限，可返回 c）；`@kernel` 内只能调 `@jit`；host 之间不能互调。

**buffer 一致性契约（硬性；优先级高于一切性能/容量裁量，违者视为转换不一致）：**

DSL 的 UB buffer 分配必须与 IR `init_buffer` **完全一致**——数量、命名、dtype、
逻辑尺寸（一维平铺元素数）与复用/产消关系逐块对应。禁止事项与唯一豁免：

- **禁止并槽复用**：多个 IR 具名 buffer 不得共享一个 DSL `Buffer`/`Channel` 槽；
  「产消区间不重叠」「阶段间已死」不构成合并理由。
- **禁止丢弃**：IR 登记的每个 buffer 都必须有对应槽，含值语义为空、仅作 API
  操作数登记的 sharedTmpBuffer 槽（如 ReduceSum 的 sharedTmp）与即产即用
  中间量（db=1）；DSL 对应 API（如寄存器归约）无该操作数时，仍须申请占位槽
  并在文件头映射表登记。
- **禁止寄存器直通省略（仅限最终 IR 仍登记的槽）**：最终 IR 在 `init_buffer`
  中显式落 UB 的中间量（如 p0 基线 B.4 的 `ub_a32/ub_b32`；若 `ir_after_vf`
  已将其寄存器化并从最终 IR 删除，则不在本项范围），DSL 必须经同名 Buffer
  物化（vstore→vload），不得以「链内中间量留寄存器」为由跳过物化点。
- **禁止 dtype 换域**：IR 的 fp32 物化槽（`astype` 结果落点）不得改设为源
  dtype 槽 + 链内 Cast。
- **唯一允许的偏离（不改分配 identity）**：
  ①**VL 尾段读覆盖（垫宽决策树）**——vload
  无 mask 固定读满 256B，末行末段读取终点 `(rows−1)×row_pitch +
  ceil(r_len/VL)×VL` 可越出 vload 类读槽逻辑尺寸 `(VL−row_pitch%VL)%VL ≤
  VL−1` 个元素（越界 lane 由 update_mask 全部掩出计算；写侧**按场景分化**：
  VL 对齐槽上 masked vstore/vstore_pack 未见越界。按序决策：
  (a) 预算允许（字面 Σ＋垫宽 ≤ 平台 ub_size）→ 仅对 vload 读类槽（masked
  写/mem_copy 类槽与单元素广播读/lane0 写槽**不垫**）追加最小尾垫
  `pad_ar=(VL−row_pitch%VL)%VL`，槽边界与复用关系不变，文件头映射表登记
  公式；**禁止 +2×VL 式统一垫宽**（预算贴顶用例会因此超容，坑 9）；
  (b) 预算贴顶（坑 9）→ **尺寸零偏离**：不垫任何槽，改为声明顺序收口——
  把永不越界的槽（如 cacheBuf，层内终点 ≤ lanes 有算术证明）声明在最后，
  末槽无越界读 ⇒ 任何读都不越过 arena 末端；k 体注释给出四条安全论证
  （越界 lane 全掩出 / 读只越槽界不越 arena 界 / 末槽无越界读 / 写侧有界）；
  (c) IR init_buffer 字面足迹本就 > ub（预算按存活峰值槽计、字面按全量
  声明，口径差）→ 属 IR tiling 继承：不改 IR 公式，校验器独立核算字面
  足迹并标注 expected-ub-overflow，与转换缺陷区分；
  ②**跨 dtype 搬入的源 dtype 暂存槽**——IR 的 `ub_f32 = gm_b16.astype(f32)`
  一类语句在 DSL 受 mem_copy 同 dtype 硬约束，须增设源 dtype 暂存槽承载
  搬入、再经 VF 链 Cast 写入 IR 同名槽；增设槽**只增不减**、独立命名并在
  文件头映射表登记，不得反向吞并 IR 原槽。
- **UB 预算口径以 IR 为准**：`ub_per_elem=Σ(db×宽度)` 含全部中间量/登记槽
  （fp32 24B / fp16 20B，§11.3），不得因寄存器化压缩预算。

### 11.2 编译期 vs 运行期参数判定

- 判据：**值变 → 生成代码变 → 进编译键**。取**形状全特化**：
  dtype/VL/rows_cap/row_pitch/块四元组/步长表 sh·sa·sb/形态 a_form·b_form/
  尾块标记/n_tiles/block_dim 全进 `__init__`；`__call__` 只收 3 个 flat GM
  Tensor（零标量）。
- 符号义：**sh**=合并坐标系逐轴形状表；**sa/sb**=操作数 a/b 的逐轴有效步长表（广播轴置 0，其余取该操作数紧凑步长）；**sc**=输出 c 的逐轴紧凑步长表；三基址=tile 坐标×步长点积（§11.7）。
- 收益：kernel 体内一切分支 `const_expr` 化（形态/尾块/dtype 分支零运行期
  开销，divmod 除数全为编译期常量）；代价：**每新形状一次
  ~2.5s JIT 编译**，首调延迟随形状种类线性增长（同形状经 `_HOST_CACHE` +
  @host 内部编译缓存命中）。
- 与 IR 取舍：IR `TilingData` 单类 = 一份代码任意形状（全运行期）。DSL 侧
  对应物是「收缩键 + 运行期标量」（§10 条 4 的 sh/sa/sb 方案，或
  `Dim`/`TensorSpec` 符号 shape）。**正确性优先/形状集可控 → 全特化；
  形状开放（serving）→ 把 sh/sa/sb/主尾因子降为 `__call__` 运行期参数**
  （尾块/形态分支退化为普通 if）。编译期/运行期拆分本身属**结构性等价改写**（IR 的 TilingData 不区分，DSL 必选一档）：档位按上判据取——IR 用例集形状可控取全特化、IR 明示形状开放取收缩键，不构成对 IR tiling 定案的重决策。
- host 常量陷阱：`get_vf_len()` 只能在 kernel/jit 追踪内调（host 裸调抛
  "No current Location"）→ **VL 取 host 常量**（fp32=64；fp16 经 unpack 后
  计算域亦 64 lane）。

### 11.3 tiling 映射（一维预算 → 行列几何）

| 项 | IR（B.2/B.4） | DSL |
|---|---|---|
| 预算 | `budget=(ub−reserved)//ub_per_elem`，`ub_per_elem=Σ(db×宽度)`；**按最终 IR 的 `init_buffer` 实际槽计**。p0 基线 fp16 主链 3×db2×2B＋cast 中间量 2×db1×4B=20B；若 `ir_after_vf` 已将 cast 槽寄存器化并从最终 IR 删除，则按删除后的实际宽度计（如 12B） | **与最终 IR 同口径**（§11.1 buffer 一致性契约）：最终 IR 仍登记的 cast 中间量槽照落 UB，`cap=(ub−reserved)//ub_per_elem` 按实际槽计；**不得对最终 IR 已删除的槽继续按 20B 强制，也不得对仍登记的槽按寄存器化压缩预算** |
| UB 槽 | 一维 `tile_elems` 元素数上界 | **(rows_cap, row_pitch) 二维几何**：rows_cap=块内行数上界（留 1 行余量，block_inner 上限 = rows_cap−1；d==b 退化取 2），row_pitch=cols_cap+VL |
| 对齐 | 256B 优先放大段长（尽力而为，B.2） | row_pitch **32B 对齐**（`byte_align=32//itemsize`，向上取整后回缩进预算）+ 行尾 **VL pad**（vload 无 mask 固定读满 256B 的物理覆盖，§11.5） |
| 核切分轴 b | 左扫：第一根 prefix×轴长>核数 | 同；核数取 `get_platform_info().core_num`（fail-soft 兜底）——【裁量】设备自适应做法，仅适用原始迁移场景；忠实承接定案 IR 时核数照抄 IR，不采本条 |
| UB 切分轴 d | 右扫（>b）：acc×轴长>budget 停 | 右扫（可达 b）：**吸收阈值 `2×(new_acc+VL)>cap` 停**——d==b 退化时须容纳 DB 双槽两行×(内段+VL)，原 `new_acc>cap` 阈值过松会预算矛盾；`new_acc×itemsize%32≠0` 停（32B）；**广播轴不回避**（见下行） |
| 广播轴 | 合并坐标系天然容纳（视图） | **右扫不回避 'a'/'b' 轴**：d 落广播轴 → 该操作数段间源不变（seg_repeat 反而省搬运）；right 区含部分广播 → 只改形态（col_part 物化，§11.4），不改切分 |
| 派生 | target/block_inner/block_outer/mid_prod/n_tiles（B.2） | 同名移植；`right=prod(merged[d+1:])` **按 d+1: 重算**（右扫无 break 时 acc 误含 b 轴）；d==b 时 cols_cap∈[right, (cap//2−VL) 对齐内收]（对齐内收=区间上界向下对齐 32B），d>b 时 cols_cap=max(right, min(natural, max(VL,√cap))) 后预算回缩（natural=切轴自然宽（轴长，未受预算钳位）；预算回缩=cols_cap 定稿后按 rows_cap×(cols_cap+VL)≤cap 回算 rows_cap；R1-2 样例 `max_cols=(cap//rows_cap−VL)//byte_align×byte_align` 即 d==b（rows_cap=2）分支） |
| 尾块 | TilingData 字段运行期读 | `has_block_tail/has_ub_tail` 布尔编译键 + `const_expr` 分支（d==b 时 ub_tail 不被消费） |

### 11.4 搬运映射（两种模式 → 四形态）

IR `data_copy_gm_to_ub` 两模式（`bcast_view=None` 连续切片 / 元组广播视图切片）
→ DSL 按「段轴 class × right 区 class」**四形态**（host `_classify_form` 判定，
作编译期键；classes=合并坐标系逐轴 class 表（'0' 双方对齐 / 'a' / 'b'，定义见 B.1），my_bc=本操作数自有广播类（无则恒 full），right=d 右侧轴长积（§11.3 派生））：

| 形态 | 判定 | mem_copy 循环结构（行基址 row=i×row_pitch，源行距 s_b） | IR 对应 |
|---|---|---|---|
| full | classes[d]≠my_bc 且 right 区无 my_bc | `for i in range(rows): mem_copy(slot[row:row+cols,], gm[off+i·s_b : +cols,])`（d==b 时 rows=1 退化单次） | `bcast_view=None` 连续切片 |
| seg_repeat | classes[d]==my_bc、right 区无 my_bc、right>1 | 行内 `for s in range(seg_len): mem_copy(slot[row+s·right : +right,], gm[off:off+right,])`（同一 GM 源区间逐段复制——有效步长 sa[d]=0） | `bcast_view` 广播视图切片 |
| col_unit | classes[d]==my_bc、right==1（d 为末轴） | 每行仅 `mem_copy(slot[row:row+1,], gm[off:off+1,])`，整行由计算侧 `vload_broadcast` 物化（§11.5） | 同上（末轴广播退化） |
| col_part | right 区含 my_bc 轴（行内不连续） | **host 物化降级**：`x.expand(out_shape).contiguous()` 后按 full 下传（步长表改紧凑步长，仅影响该操作数；不做 kernel 内行 gather） | （IR 视图天然容纳，无对应） |

- 行侧（b 及其左）广播不换形态，仅体现为**行步长 s_b=0**（源行复用）；a/b
  形态独立判定，同一 tile 可异形态。
- **GM flat (1,n) 绑定**：门面把 a/b/c 各 `.view(-1)` 一维直传（对应 IR
  reshape(merged)+SetGlobalBuffer 零拷贝）；kernel 内一切寻址是一维区间
  `[base, base+w)`，切片用**元组键语法 `x[off:off+w,]`**（开放切片 `:` 已禁用，
  `None`=保留整轴；端点可为运行期 SSA，契约 `0≤start<stop≤extent` 无检查）。
- 搬出 c 恒 full：`for i: mem_copy(c[off+i·sc_b : +cols,], slot[row:row+cols,])`，
  pitch 尾巴不参与搬运；非 32B 对齐的行首/行长按 DataCopyPad 等价正确搬运。
- `mem_copy` 返回 **None**（不接返回值）；mem_copy 与 Channel 选槽一律在
  `with vf():` 之外（区域边界契约）。

### 11.5 计算映射（vf_xxx → raw VF 寄存器块）

`@jit` 方法内 `with vf(mode="simd")`；行×VL 段双重 `cannbotdsl.range`（scf.for，
运行期边界）：`for i in range(rows) × for s in range(ceil(cols/VL))`，
`off = i×row_pitch + s×VL`。

| IR | DSL |
|---|---|
| `vf_add`（fp32 一条，B.3） | `xa=vload(a_v, off)` → `acc=vadd(xa, xb, mask=m)` → `vstore(c_v, off, acc, m)` |
| fp16 `vf_cast`×2 → `vf_add` → `vf_cast`（UB 中间量 ub_a32/ub_b32，db=1，B.4） | `vload_unpack(B16_TO_B32)` → `vcast(f32)` → `vstore(ub_a32)` / `vstore(ub_b32)`（**IR 显式中间量落 UB**，§11.1 buffer 一致性契约）→ `vload(ub_a32/ub_b32)` → `vadd`（结果按 B.4 复用 `ub_b32`，in-place）→ `vload(ub_b32)` → `vcast(fp16, RN)` → `vstore_pack(B32_TO_B16)`。每段 **64 个 fp16 元素**、偏移步进 64（fp16 元素单位）、**mask 恒 elem_bits=32**（计算域 b32）；预算与 IR 同口径（20B，§11.3） |
| count mask 切片 `x[:m]`（无掩码语句，§7.2） | 整段 `full_mask()`；尾段 `cnt=mask_counter(cols)` → 每段 `m, cnt = update_mask(cnt, elem_bits=32)`（rms_norm 惯用法） |
| UB 单元素源 VF load 广播（§9.6） | col_unit 取数：`vload_broadcast(槽, row)` 从行首单元素物化整向量；fp16 时 brc 填满 b16 位、`vcast(f32)` 从偶位取值仍得整向量副本 |
| Add dst∩src1 / Cast 不可 in-place（§7.2） | 寄存器链无此约束（dst 即新寄存器） |

- **vload 无 mask、固定读满 256B**——mask 只约束计算/存储，不能缩短 load
  → 尾段 UB 物理覆盖按 §11.1 豁免① 垫宽决策树（预算允许时 row_pitch 的
  VL pad；贴顶时尺寸零偏离 + 末槽声明收口，**不再一律 row_pitch VL pad**）。
- **mask 口径按「op 是否写 UB」二分，勿按 API 名望文生义**：
  - `vcast` 等**寄存器域 cast 用 full mask**——缩位/扩位的位重排实现
    （b16↔b32 unpack/pack 语义）需全 lane 参与，但产物只留寄存器、无效
    lane 不产生访存足迹，full/count 数值等价；此处「pack」指 cast 内部
    位重排，**与 `vstore_pack` 的 mask 选择无关**；
  - **凡写 UB 的 store（`vstore`/`vstore_pack` 等带 mask 形参的写侧 API）
    一律用段 mask `m`**：整段可 full，尾段必须 `update_mask` 收窄到有效
    长度；**禁止对 store 不经判断，直接传 full mask**。
- 传参签名：`vstore(c_v, off, val, m)` 的 mask 是第 4 个**位置**参数；
  `vadd` 的 mask 只能关键字传。

**wheel 0.8.x 实测前端/API 硬约束：**

- 前端（FE 错误码 → 正确写法）：
  - **FE303** 动态 `range` 禁负步长 → `cannbotdsl.range_constexpr(a, b, -2)`
    （负步长合法）或 `tuple(range(...))` 静态循环；
  - **FE202** if 区域内赋值的值不得逃逸区域 → 区域外预置初值再赋值
    （`a_start = 0` 后入区域，qkv 惯用法）；
  - **FE201** 运行期 SSA 不得索引追踪期 Python list → 循环体内 `//`/`%`
    divmod 现算（`divmod` 内建本身不可用）；
  - `with vf` 区域内禁 `while`（scf.while 带 vf_group tag 报错）→ `range`
    循环；动态 IfExp 受限 → 语句式 if，编译期分支 `const_expr`；
  - **GM↔GM mem_copy 不支持**（必须一侧为 UB）；**GM2UB DMA 要求 UB 侧
    dst 32B 对齐** → 行 stride 抬 `CeilAlign(laneA, 8)`（如 ub_mrg）。
- API 实测（修订/补充，与上表口径并用）：
  - `vrint(x, mask=)` **存在**（fp32 rint，RNE）——修订「rint 无 VF-safe
    指令、保留 kernel 侧 Round」的旧口径，按等义改写登记使用；
  - `vdivs` **不存在**：Divs 等义 `vdups(标量)+vdiv(precision_mode=True)`
    （0ULP 逐位；**禁** `vmuls(1/r)` 替代除法，舍入不等价）；
  - `vcast` 的 `saturate=True` **仅限 narrowing**（f16→i32 等 widening 带
    saturate 报错；SAT 语义由前置 clamp 承担）；
  - 非负 Int64 运行期标量 `x` 需要用取模表达低位掩码时，令 `m = 1 << k`（`k ≥ 0`，`m` 在所用类型内可表示）：
    - **低 k 位的数值**：`x % m` 等价于 `x & (m - 1)`，结果为整数。
    - **低 k 位是否全为 1**：`(x % m) == m - 1` 等价于 `(x & (m - 1)) == m - 1`，结果为布尔值。
  - `vselect(src_true, src_false, *, cond_mask=)`（true 在前）；
    `vstore_first(ub, off, val)` **无 mask 形参**；`vload_broadcast` 单元素
    读（无 256B 读）；masked 写侧有界性**按场景分化**（VL 对齐槽 arndq 实证
    未见越界；pack 槽近端 512B 物理足迹见 experience §18-2，按 §11.1①
    决策树留余量）；
  - runtime 标量类型由 `cannbotdsl.compile` 尾参 dtype 决定；VL 取 host
    常量 64（`get_vf_len()` host 不可调）。

### 11.6 流水映射（ping/pong → Channel produce/consume）

| IR（§8/B.3） | DSL |
|---|---|
| `np.empty((2, tile_elems))` 手工双槽 | `Channel(MemLoc.UB, shape=(rows_cap×row_pitch,), dtype, depth=2, capacity=(...))`——**一维平铺声明**（另册 §1 坑 1）；a/b/c 三流各一条（OUT 也开 DB） |
| `ping=i%2; pong=(i+1)%2` 手工轮换 | `ch.produce()`（选写槽+推写游标）/ `ch.consume()`（选读槽+推读游标），轮转天然保证；两游标独立 `% depth` |
| prologue 装槽 0 | warmup：`_load_tile(ch_a.produce(), ch_b.produce(), ..., start, 0)` |
| steady：算 ping + 预取 pong（预取守卫 `nxt<tile_end`） | `for i in range(1, count): IN i（produce×2 预取）→ VF i−1（consume a/b + produce c）→ OUT i−1（consume c）`；拉平序 `count=(end−start)×ub_outer`——tile×段二层循环拉平为单层，段号按 ub_outer 取模在 tile 边界回绕，预取恒指向全局下一有效段，故免预取守卫 |
| 末轮只算（drain） | 循环外补 VF/OUT `count−1` |

- MTE↔Vector 重叠同步由编译器按实际 Tensor 访问自动生成（无显式
  SetFlag/WaitFlag）；OUT i 与 VF i+2 的 depth=2 回绕槽覆写自动正确（无需 vmem_bar）。

### 11.7 多核映射（tile_range → kernel 内 bi/bn 现算）

- IR host 预派发 `tile_range(block_idx)` → DSL kernel 体内现算：
  `bi=get_block_idx(); bn=get_block_num()`；`base, rem = n_tiles//block_dim,
  n_tiles%block_dim`；`start = bi×base+min(bi,rem)`；
  `end = (bi+1)×base+min(bi+1,rem)`（均衡区间，负载差 ≤1，公式与 IR 逐字同）。
- **空核守卫（FE102）**：`return` 不能跨动态区域边界（kernel 体内裸 return
  报错）→ IR 的「空区间防御式返回」**不可直译**，改
  `if bi < block_dim and start < end:` 守卫包裹整条流水线。
- tile 几何 `_tile_geom(t, j)`（对应 IR `tile_box`）：`divmod` 不可用 → 拆
  `q=x//d; r=x%d`；t 三段分解 left/block/mid（除数全编译期常量）；left/mid
  坐标展开用 `range_constexpr`（前端完全展开，不生成循环）；三基址 =
  坐标×步长点积（a/b 用有效步长 sa/sb，c 用紧凑步长 sc）。
- **同步映射选型**（IR `SyncAll` / 阶段边界 → DSL 等价物；汇总自另册各轮实证）：

| IR 构件 / 场景 | DSL 等价物 | 约束（另册出处） |
|---|---|---|
| 跨核同步（一般） | Channel/Tensor 数据流自动生成 lock/unlock + FFTS arrive/wait，多数场景无需显式调用 | §9-3 |
| `SyncAll` / 阶段边界（AIC→AIC、AIV→AIC 向） | `sync.global_sync_all()` 四相位；phase-major（栅栏移出工作项循环，各核屏障计数恒定） | pair 形态（cube_sync_all+vec_sync_all）多核失配（§13-1） |
| AIC→AIV 向（fixpipe→GM→vector MTE2 回读） | 分相位 kernel + host 屏障（kernel 边界即硬件级全核屏障） | in-kernel global_sync_all 该向有形态边界竞态（§14-1、§25-8） |
| 两阶段结构（拷贝→散射、partial→merge） | 双 kernel 先后启动（同流 launch 边界即串行） | §5-2、§7-2 |
| P 跨核往返（v2c 方向 flag 对） | `vec_sync_block_arrive`(v2c) + `cube_sync_block_wait`(c2v) | 仅 v2c 方向语义成立，反向配对死锁（§17-6） |

### 11.9 验证方法论（分层推进）

1. **无卡全链追踪**：`CANNBOTDSL_PIPE_STAGE=translate`（+`DUMP_ASCENDC`）——
   不依赖 device 跑通 前端→host IR→translate 全链，先冒烟语法/追踪错误。
2. **host 模拟器对拍**：纯 Python 复刻 tiling/基址/覆盖（tile 遍历、区间
   覆盖、核间不重叠）——先排除纯逻辑错。
3. **探针二分**：最小复现逐项 toggle（1D vs 2D、Buffer vs Channel、纯
   mem_copy 往返 vs +vf 链）。
4. **NPU golden 逐位**：fp32 `a+b`；fp16 `(a.float()+b.float()).half()`——
   与 kernel unpack→cast→vadd→RN→pack **同链**，逐位可等；`torch.equal`
   严格断言，失败打 flat 首错索引（定位启发：仅 lane0 对 = 掩码错；
   仅块边界对 = 寻址/形态错）。
5. **性能回归**：正确性 PASS 后必测稳态 `ms/iter`（warm 100 次），与
   原始实现/内置算子对照；启动路线问题见另册 §2。

---

# 附录 A：ReduceSum（AR pattern）样例

> 以下均为 **ReduceSum 特有**，用于演示通用规则如何落地；不代表通用约定。

## A.1 输入与预处理（ReduceSum 特有）

- 输入：`shape`（张量形状）+ **`axes`**（ReduceSum 第二个 const 输入，reduce 轴列表，可负）。
- 推导 `pattern`：`axis in axes → 'R'`，否则 `'A'`。
- 预处理两步：① 消除 size=1 的轴；② 合并连续的 A 轴 / 连续的 R 轴（shape 相乘）。
- 例：`shape=(2,3,4,5), axes=[1,2]` → `"ARRA"` → 合并 RR → `(2,12,5), "ARA"`。

## A.2 A/R 轴信息（ReduceSum 特有）

- `a_axes` / `r_axes`：A 轴（normal） / R 轴（reduce）的 axis 索引。
- `a_len` / `r_len`：A 轴 / R 轴的长度（对应轴乘积）。

## A.3 TilingData 的轴后缀变体（ReduceSum 特有）

- 因 ReduceSum 需区分 A/R 轴，通用 `block_dim` / `ub_inner` / `ub_outer` 均加轴后缀：
  - `block_dim_a` / `block_dim_r`（多核单轴：一个 =1，另一个 >1）
  - `ub_inner_a` / `ub_inner_r`、`ub_outer_a` / `ub_outer_r`（UB 可二维切分）
  - `main_r` / `tail_r`（R 轴主块 / 尾块长度）

## A.4 simulate_kernel 样例（一阶段 + 二阶段 reduce）

- 一阶段：沿 R 轴分 `block_dim_r` 核，每核现场算 `offset_r/length_r`，沿 A 轴
  UB 切分 `ub_outer_a` 片，`CopyIn → reduce + 累加 → CopyOut` 写 workspace。
- 二阶段（**仅 block 0 执行**）：`gm_workspace` 搬入 `ub_workspace` → 沿 block 轴
  `sum`（不能在 GM 上直接 `sum`）→ 搬出 `gm_y`。

## A.5 映射清单（ReduceSum 特有）

| 代码（numpy 表达） | API |
|---|---|
| `ub_x[:la, :lr] = gm_x[oa:oa+la, or_:or_+lr]` | `DataCopy`（高维切分搬运） |
| `ub_partial[j] = ub_x[j, :lr].sum()` | 高阶 `ReduceSum`（`Pattern::Reduce::AR`，tail-R） |
| `ub_sum[oa:oa+la] += ub_partial[:la]` | `Add` |
| `gm_workspace[block_idx, :] = ub_sum` | `DataCopy`（UB→GM） |
| `ub_workspace[:, :] = gm_workspace`（二阶段） | `DataCopy`（GM→UB） |
| `ub_sum[:] = ub_workspace.sum(axis=0)`（二阶段） | 高阶 `ReduceSum`（沿 block 轴，`RA`） |
| 跨核汇总 partial | workspace GM + `SyncAll` 两阶段（非原子） |

## A.6 基准数值约定

- `shape=(10, 10240), axes=[1]`（减最后一轴），`block_dim=64`（沿 R），`ub_inner_a=3`。
- 预处理后 `pattern='AR'`，`a_axes=(0,) r_axes=(1,) a_len=10 r_len=10240`。
- tiling：`block_dim_a=1`、`block_dim_r=64`，`ub_inner=(a=3, r=160)`，`ub_outer=(a=4, r=1)`，
  `main_r=160 tail_r=160`。
- 结果 `np.allclose(gm_y, np.sum(gm_x, axis=r_axes))`。

---

# 附录 B：broadcast_add 样例

> 以下均为 **broadcast_add 特有**，演示通用规则在逐元素 broadcast 算子上的落地；
> 与附录 A（reduce 类）互补：无跨核汇总、无二阶段，重点是合轴归一化、box 切分
> 与随路广播搬入。

## B.1 输入与预处理

- 输入：`a`、`b`（dtype 须一致，fp32 / fp16，输出 rank ≤ 8，numpy 广播兼容）。
- 预处理（`@host`，三步）：
  1. **推输出形状**：按 numpy 广播规则（右对齐补 1，逐轴取长度）；
  2. **逐轴 pattern**（按操作数分别描述）：`'A'` 轴不变（对齐）/ `'B'` 需广播
     （该维为 1）；两操作数各一条 pattern，任意组合（AA/AB/BA/BB…，含相互广播）；
  3. **补轴 / 去轴 / 合轴** → 公共合并坐标系。
- 合轴 class（合轴前的逐轴归类）：`'0'` 双方对齐 / `'a'` A 广播 / `'b'` B 广播；
  一段可合并 iff 两个操作数各自在该段内字母相同（两 pattern run 边界的**公共
  细化**），合并后源维要么 1 要么等于输出维 → 单一坐标系对两操作数同时成立。
- GM 张量以**合并 shape 视图**传入。

## B.2 Tiling：切分

- **自动选切轴** `ub_split_axis`：最外层使内轴乘积 ≤ 预算的轴；最坏退到尾轴
  （`ub_inner_prod=1` 逐行切段）——单方案覆盖所有形状，无需第二套 kernel。
- 命名对照通用 §2.3 / §2.4（单切分轴，不加轴后缀）：
  - `ub_inner` / `ub_outer`：切分轴**内因子**（每段切轴长）/ **外因子**（段数）；
  - `ub_tail`：尾块；不变式 `shape[d] = (ub_outer−1) × ub_inner + ub_tail`；
  - 轴乘积：`ub_inner_prod`（内轴乘积 = 切轴一个单位的元素数）、
    `ub_outer_prod`（外轴乘积 = 外轴坐标数）。
- 派生量：`tile_elems = ub_inner × ub_inner_prod`（UB 尺寸上界）、
  `n_tiles = ub_outer_prod × ub_outer`、`block_dim = min(平台核数, n_tiles)`。
- **核切分轴**（从左往右）：轴乘积累乘，第一根使 前缀×轴长 > 核数 的轴（左侧各轴全量枚举；整个乘积始终 ≤ 核数时退化为尾轴）；目标块数 T = ceil(核数/左侧乘积)，`block_inner = min(ceil(轴长/T), budget)`（受 UB 预算封顶，封顶后每核多块由大小核均衡兜底，见 B.3）。
- **对齐优先（尽力而为）**：连续段（`ub_inner × ub_inner_prod`）字节数不足搬运对齐要求（样例 256B）时优先放大段长逼近（不超过轴长）——同轴（d==b；d=UB 切分轴、b=核切分轴）放大块宽重算主尾，异轴（d>b）提段长并压 `block_inner = budget // (ub_inner × ub_inner_prod)` 保预算；整轴仍不足对齐值时不报错，整轴一段继续。

## B.3 simulate_kernel 样例（连续分块 + DB 三段流水）

- **分核**（连续分块）：每核认领**连续** tile 区间
  `[tile_start, tile_end)`；**大小核均衡**——前 `n_tiles % block_dim` 个核各多
  1 块（最大负载差 ≤ 1，相对通用 §6.1「主尾块兜底」的均衡化变体）。
- tile 内寻址（numpy 切片形式现算，§2.5 / §6.1）：`outer_idx, seg =
  divmod(t, ub_outer)`（外轴坐标扁平序号 / 切轴段号，外轴坐标经 unravel 成
  多维整数索引——不产生 IR 语句）；`seg_offset = seg × ub_inner`；
  `seg_len = ub_inner if 非尾段 else ub_tail`（主/尾块分流，无掩码）；
  `seg_end = seg_offset + seg_len`；`m = seg_len × ub_inner_prod`。

```python
# ---- 预热: 本核第 1 个 tile 搬入槽 0 (membase) ----
ub_a[0, :m0] = gm_a_view[外轴坐标..., s0:e0, :].ravel()          # 全 'A': 连续切片搬运
ub_b[0, :m0] = np.broadcast_to(gm_b_view, out)[外轴..., s0:e0, :].ravel()  # 含 'B': NDDMA 随路广播

# ---- steady: 算 ping 槽 + 预取下一 tile 到 pong 槽 ----
for k, t in enumerate(range(tile_start, tile_end)):
    ping, pong = k % 2, (k + 1) % 2
    outer_idx, seg = divmod(t, ub_outer)                    # 现算 (不产生 IR 语句)
    seg_offset = seg * ub_inner
    seg_len = ub_inner if seg + 1 < ub_outer else ub_tail   # 主块 / 尾块
    seg_end = seg_offset + seg_len
    m = seg_len * ub_inner_prod
    if t + 1 < tile_end:                                    # 预取 (MTE, 与计算重叠)
        ub_a[pong, :m_n] = ...gm_a...[..., s_n:e_n, :]...   # 同上两种搬入形式
        ub_b[pong, :m_n] = ...gm_b...[..., s_n:e_n, :]...
    vf_add(ping, m, ...)                                   # 计算 (regbase)；fp16 用 vf_cast_add_cast
    gm_c[外轴坐标..., seg_offset:seg_end, :] = ub_c[ping, :m].reshape(box_shape)  # 搬出
```

- 计算（regbase，成链封装 `vf_`）：
  - fp32：`vf_add` 一条（`ub_c[:m] = ub_a[:m] + ub_b[:m]`）；
  - fp16：`vf_cast_add_cast`（`vf_cast` 升 fp32 ×2 → `vf_add`（`b32 += a32`，**dst∩src1
    in-place** 复用 `ub_b32`，省独立结果 buffer）→ `vf_cast` 降 fp16，RN）。

## B.4 UB 申请与 buffer 复用

> 注：本节描述 **p0 基线**的 buffer 变体。`ir_after_vf` 将 cast 融合为寄存器链后，可从最终 IR 的
> `init_buffer` 删除 `ub_a32/ub_b32`，P1/预算按删除后的最终 IR 计；若保留显式槽，则按 §11.1 物化。

- UB 申请在 kernel 侧（`init_buffer`，每核一份），按 dtype 取变体：
  - fp32：三个主链路 buffer `ub_a/ub_b/ub_c`（db=2，第一维槽位）；
  - fp16：主链路 fp16（db=2）+ 两个 fp32 cast 中间量 `ub_a32/ub_b32`
    （db=1，即产即用不开 DB）。
- **复用决策**：cast 中间量轮内产消 → 不开 DB；`Cast` 不可 in-place（16/32bit
  字节量不同）→ 升精度必须独立 buffer；`Add` 支持 dst∩src1 → 加法结果复用
  `ub_b32`。
- 预算：`ub_per_elem = Σ(db × 元素宽度)`（p0 基线 fp32 24B / fp16 20B；VF 后按最终 IR 实际槽计），
  `budget = (ub_size − reserved) // ub_per_elem`。

## B.5 映射清单

| 代码（numpy 表达） | API |
|---|---|
| `ub[:m] = gm_src[..., o:e, :].ravel()` | `DataCopy`（切片搬运） |
| `ub[:m] = np.broadcast_to(gm_src, out)[..., o:e, :].ravel()` | NDDMA `DataCopy`（随路广播）+ `NdDmaDci` |
| `gm_c[..., o:e, :] = ub[:m].reshape(box_shape)` | `DataCopy` / `DataCopyPad`（非对齐） |
| `ub_c[:m] = ub_a[:m] + ub_b[:m]` | `Add`（count mask 切片；dst∩src1 in-place 例外） |
| `ub_dst[:m] = ub_src[:m].astype(dtype)` | `Cast`（降精度 RN，不可 in-place） |
