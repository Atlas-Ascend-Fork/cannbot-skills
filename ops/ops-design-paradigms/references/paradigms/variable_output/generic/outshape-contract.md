# 输出定形契约（outshape-contract）

> VariableOutput 的 shape 定形链路契约：一个输出维长是**对输入数据的统计量**（非零个数、各标签计数、去重个数），执行前不存在，必须由 kernel 计数后在执行后回传。本文按四阶段生命周期给出各阶段硬约束。场景判定与选型见 [../patterns.md](../patterns.md)；计数定形算法见 [counting-skeletons.md](counting-skeletons.md)。

---

## 四阶段总览

以 DynamicPartition（K 个输出 `[m_k] + x.shape[P:]`，m_k = partitions 中值 k 的计数）为例：

```
构图:   动态输出创建接口声明 K 个输出        # 输出个数 = attr，此时已知
  ↓
编译:   InferShapeRange → 每输出 [min,max]   # min=0, max=partitions 元素总数
        输出内存按 max 预分配                 # m_k ≤ max 必须成立（内存契约）
  ↓
tiling: 只读 x/partitions 的 shape/dtype     # 输出 shape 不存在，任何决策只围绕输入
        规划 user workspace（跨核计数缓冲）
  ↓
执行:   kernel 边搬边数 → 末核把真实 shape 写 yshape
  ↓
回传:   框架读回 yshape，刷新各输出真实 shape → 交给下游
```

| 阶段 | 契约 | 反例后果 |
|------|------|---------|
| 1 输出声明（op_def） | 依赖计算的输出声明"shape 由计算决定"；列表输出再加列表形态声明；动态能力开关按需打开（能力开关非范式标识）。部分实现还在 IMPL 注册侧同时声明同名单（可选，见 op-def 节） | 不声明 → 框架按静态 shape 编排，无 outshape 通道 |
| 2 infershape | 推不出精确 shape，只能给范围：注册 range（min/max）；能定 rank 的（含 attr 信息）再加 InferShape（未知维 -1）。**max = 运行期预分配内存大小，真实 shape 必须 ⊆ [min, max]** | max 给小 → 运行期越界写；max 给大 → 内存浪费 |
| 3 tiling | **只看输入**（输出 shape 此时不存在）；多核时为跨核计数规划 user workspace（布局按算子设计，单核速决则不留计数缓冲，勿死预留）。outshape 场景须按 ABI 保留 workspace 参数槽：无其他 workspace 需求时保留 1 个大小为 0 的槽；有用户/系统 workspace 时按实际槽数对齐，并在对应槽写入实际所需总大小 | tiling 试图读输出 shape → 拿到的是 -1/max；槽位数或大小不匹配 → kernel 参数错位或工作区不足 |
| 4 kernel | 框架在参数表自动附加 outshape 指针（紧跟输出、workspace 之前）；kernel 必须把每个输出的真实 shape 按协议写出；唯一核写出（惯例末核，亦可指定核）；user workspace 一律从用户 workspace 区起用（裸 workspace 基址前是系统保留区，大小按目标 CANN/核架构核对） | 不写 → 框架拿不到真实 shape；写裸基址 → 踩系统 workspace |

---

## op-def

输出参数声明契约（阶段 1）：

- 依赖计算的输出逐个声明"**shape 由计算决定**"（框架的输出参数声明 API，非 infershape 注册块）；单输出算子（MaskedSelectV3、NonZero）配单输出形态（REQUIRED），列表输出（DynamicPartition）配列表形态（DYNAMIC，等价旧构图接口的 DYNAMIC_OUTPUT 声明）。
- **输出个数恒由属性/构图决定**（如 DynamicPartition 的 K=num_partitions），个数声明与"shape 依赖计算"声明相互独立、可组合。
- **动态能力开关是能力开关，不是范式标识**：动态 shape 开关服务 -1 维编排（本范式通常必备）；动态 rank 开关（-2）与动静态编译开关按是否支持未知 rank/动静态编译选取。非本范式的算子也可全开（GroupedMatmul、NonZeroWithValue 实证）——范式标识只有"shape 由计算决定"声明。
- **第二处注册位（可选）**：IMPL 注册侧可同时声明同名的依赖计算输出单（按输出索引列表）。当前已核实的案例为：UniqueDim/UniqueConsecutive 在 `IMPL_OP_INFERSHAPE` 侧声明 `{0,1,2}`；DynamicPartition 在 `IMPL_OP_INFERSHAPE` 侧声明 `{0}`；NonZero 在 `IMPL_OP` 侧声明 `{0}`；MaskedSelectV3 仅在输出参数侧声明。框架对两处的生效差异未查实；MaskedSelectV3 证明**与其相同的注册路径**仅声明输出参数侧即可建立 outshape 通道，两处同时声明亦有存量实证。**边界**：只有目标工程已确认相同注册路径可建立通道时才仅声明输出参数侧；否则按目标框架和工程惯例决定是否追加 IMPL 侧，不把“可选”理解为所有框架版本均可省略。AscendC 代码见 [../adapters/ascendc/op-def-and-registration.md](../adapters/ascendc/op-def-and-registration.md)。

---

## range

`InferShapeRange`（min/max）推导契约（阶段 2）：

**两种注册风格**：

| 风格 | 适用 | 实例 |
|------|------|------|
| 仅 range | rank 也推不出 | — |
| InferShape（未知维 -1）+ range | rank 可由输入（含 attr）推出（包括列表输出），仅维长未知 | DynamicPartition、MaskedSelectV3、NonZero、UniqueDim、UniqueConsecutive、StatelessRandomChoiceWithMask |

风格 B 的 InferShape：未知维一律 `-1`，不得给猜测值；rank 已知的维照常填（NonZero 的 `[dim, -1]` / `[-1, dim]` 随 transpose 变化）。

**min/max 推导要点**（按案例已证实实现归纳）：

- **min**：语义允许空输出就取 0（分区可能一个条目分不到；NonZero 全 false 输出 0 行；MaskedSelectV3 全 false 同样输出 0 个元素）。存量 MaskedSelectV3 `InferShapeRange` 写的是 `min=1`，但其 kernel 在全 false 时可写出 `[0]`，与该 range 及本节契约冲突，属于**不可照搬的存量反例**，新设计不得继承。
- **max**：真实上界，三个来源类别——
  1. 输入含 -1（unknown dim）→ max 也只能 -1 或按各维上限乘积；
  2. 标签/计数输入的元素总数（shape 元素规模），标量取 1；
  3. 组合值依赖：上界还受输入值影响时（StatelessRandomChoiceWithMask 的 count），max = max(shapeSize, count)，count 本身是值依赖输入。
- 列表输出的 K 份 range 无信息可区分 → 每份复制同一个 [min, max]。
- 混合输出形态：Range 可全输出注册，静态输出的份取 min=max。
- **契约**：运行期真实 shape 必须 ⊆ [min, max]；max 同时是预分配大小，越界 = 越界写内存。

---

## workspace

计数 workspace 契约（阶段 3）：

- 入口只取输入的 shape/dtype（输出 shape 此刻是 -1/max，读了也没用）。
- **user workspace 规划**是本范式 tiling 的特征项（多核时）：跨核计数需要协调缓冲，但布局因算子而异（各算子具体公式见 [../adapters/ascendc/workspace-layouts.md](../adapters/ascendc/workspace-layouts.md)）。共性：**多核写同一输出就必须规划协调缓冲**；单核速决（见 [counting-skeletons.md](counting-skeletons.md) 退化与兜底分支）则无此需求。
- **kernel 侧基址契约**：计数缓冲一律从**用户 workspace** 区起用——裸 workspace 基址前是系统保留区，大小按目标 CANN/核架构核对，直接绑定会踩系统 workspace（存量反例：unique_consecutive 的多核 kernel 把计数区绑到裸基址）。
- **outshape 场景的 workspace 参数槽对齐**：无其他 workspace 需求时，仍需按 ABI 保留 1 个大小为 0 的槽（BroadcastGradientArgs 单核速决即此场景）；这不表示 outshape 必须与用户 workspace 分成两个槽。存在用户/系统 workspace 时，按实际槽数对齐并写入实际所需总大小。DynamicPartition 在存在 outshape 的同时仍只调用 `GetWorkspaceSizes(1)`，该槽大小为 `usrWorkspaceSize + SYS_WORKSPACE_SIZE`，不能统一置 0，也不能再额外虚增一个 outshape 槽；槽位数或大小不匹配均会破坏 kernel 参数/工作区契约。
- **跨核计数缓冲按核数条件化**：多核写同一输出才需要协调缓冲；数据量极小走单核速决时**不留**计数缓冲——声明了 kernel 不消费的区段即死预留。
- 退化分支在 tiling 期定形：K=1 时 dim0=H 已知，tiling data 直接预填 dim0 与常量尾维，kernel 照抄进 yshape——**能提前知道的，实现就应该提前知道**。

---

## yshape

outshape 回传通道契约（阶段 4）：

**隐藏形参（图模式 op_def 路径）**：声明了"shape 由计算决定"的输出，框架在 kernel 参数表**自动附加**一个 outshape 指针（形参名常见为 `yshape` / `shapeout`），位置约定：**紧跟最后一个输出之后、workspace 之前**。框架执行完读回这块内存刷新输出 shape。AscendC 形参签名见 [../adapters/ascendc/kernel-impl.md](../adapters/ascendc/kernel-impl.md)。

**内存编码协议**：

| word 位置 | 内容 |
|-----------|------|
| word[0] | 真实维数 dimNum；若该槽按 uint64 写 rank 字段，则叠加 B64_FLAG（1UL << 31，即 0x8000'0000） |
| word[1..dimNum] | 按输出语义顺序依次写真实 `dim0 … dim(dimNum-1)`；哪些维由运行期计算取决于算子语义，可位于任意位置，其余维写真实静态值 |

- 框架按 word[0] 的 **dimNum** 解析，其后写多少 word 跟随 dimNum。`SHAPE_GAP = 9`（dimNum + 最多 8 维）是 DynamicPartition 的保守整块布局（不足位填 1、按批 DMA），**不是硬协议**：masked_select_v3 单维输出只写 2 个 word。
- **B64_FLAG 标记该输出槽的 rank 字段按 uint64 语义写入，按输出槽记录**：置位时在 `word[0]` 的 bit31 置 1；使用该标志时，宿主 shape buffer 按 int64 注册，`UpdateTensorShape<int64_t>` 解析前用 `dimNum & 0xffffffff7fffffff` 清掉 bit31，再按 dimNum 读取后续维长。该标志只在 int64 shape buffer 路径有效，float/int32 buffer 不应设置。存量写法：DynamicPartition 只在全局第一个输出槽置位，写完恢复裸 `dimNum`；UniqueDim 全部输出槽置位，其中 y 槽为 `0x80000000` 与实际 rank 按位或，idx/count 槽为 `0x80000001`；UniqueConsecutive 的 y 槽置位，idx/count 槽写裸 `dimNum`。复用时须同时匹配 dtype、输出语义、槽位和分支；同一输出槽跨分支保持一致（证据见 [../adapters/ascendc/kernel-impl.md](../adapters/ascendc/kernel-impl.md#2-编码写法与存量分歧)）。
- **三要素分层（dtype 标记 vs 布局惯例）**：word[0] 的 dimNum|B64_FLAG 是 **uint64 标记**，按输出槽的 rank 写入类型确定；word 数（SHAPE_GAP 整块 vs dimNum+1 精确）与填充值（补 0/补 1）是**布局惯例**，可与 B64 标记独立组合（SortedNMS：9-word 整块 + B64 + 补 0，与 DynamicPartition 的补 1 并存且均正常工作）。
- **唯一写者原则**：只有一个核写 yshape（避免写冲突 + 值正确）。默认末核（DynamicPartition：非末核提前返回——末核前缀和终值恰为全局总数，正确性来源见 [counting-skeletons.md](counting-skeletons.md) 两遍法）；非前缀和结构可指定其他唯一核（SortedNMS 收敛到 0 号核写出；masked_select_v3、UniqueDim、UniqueConsecutive 同为末核写者）。
- **多输出的槽位布局**：注入缓冲按**每个输出一个 SHAPE_GAP 槽位**顺序排布——不仅列表输出，固定个数的多输出同构（BroadcastGradientArgs 的 y2 槽位在偏移 9；列表输出第 k 个槽位偏移 `k × SHAPE_GAP`，K > 4096 分批时偏移 = `批号 × 4096 × 9`）。存量实证中**未声明依赖计算的输出也占槽并写出**（SparseSlice 为静态的 y_shape 写第 3 槽）；框架按全部输出数还是已声明数分配缓冲未查实——**新写算子按全部输出数排布槽位、逐槽写出**（与实证一致），声明子集决定框架消费哪些槽。
- **空输出由语义决定哪些维为 0**：依赖计算的动态维写 0，已知静态维仍写真实值；例如 NonZero 可按输出布局写 `[0, dim]` 或 `[dim, 0]`，不能一律理解为 `dim0=0`，更不能把所有维清零。**空输入不豁免写 shape**；也可在 tiling 期拒绝空输入（masked_select_v3），两种策略二选一并保持同一算子的空输入策略一致。混合输出形态下，仅依赖计算的输出按自身动态维写 0，静态输出照常写真实 shape（SparseSlice 空模板：`y_indices=[0, rank]`、`y_shape=[rank]`）。

**ACLNN 单算子路径（aclnn L2 接口）模式变体**：host 侧不使用图模式的自动 outshape 挂接，而由 executor 通过 `AllocTensor + OP_OUTSHAPE` 显式分配并挂接 shape 缓冲，执行后由框架刷新 out。**这只是 host 侧挂接方式不同**：AICore kernel 仍在最后一个输出之后、workspace 之前接收 `shape_out`，并按编码协议写出，不能省略该形参。AscendC 代码见 [../adapters/ascendc/kernel-impl.md](../adapters/ascendc/kernel-impl.md#4-aclnn-op_outshape-变体)。该路径的 out 由调用方按上界传入（PyTorch 风格）；该路径实现阶段**不得**同步等待数据来“提前知道 shape”——主线路径 shape 一律执行后回传。

---

## 常见误区

1. **列表输出当 VariableOutput**——列表输出 ≠ shape 依赖计算；判定看维长来源，不看输出个数。决定性判据：kernel 签名有没有框架注入的 shapeout 形参（MemSetV2 无 → 必然不是）。
2. **想让 tiling 读输出 shape**——它此时是 -1/max；本范式 tiling 只能围绕输入设计。
3. **range max 随手给**——max 是预分配内存大小也是协议上界：给小运行期越界写，给大浪费内存；含 -1 输入时 max 的推导要按各维上限乘积，不能直接乘 -1。
4. **多个核都写 yshape**——写冲突 + 值错误；唯一写者（惯例末核）是前缀和结构的副产品，不是随意的。
5. **自创 shapeout 编码**——按输出槽的 rank 写入类型选择：uint64 写 rank 时置 bit31，非 uint64 写裸 `dimNum`。复用存量写法时须匹配 dtype、输出语义、槽位和分支，不能跨槽任意互换。word 数与填充值仍按布局惯例处理（三要素分层）。
6. **空输入忘了统一策略**——"按语义写空输出 shape（动态维为 0、静态维保持真实值）"与"tiling 拒空"都是合法实现，但同一算子内必须一致，且空分支的 rank 也要与 infershape 结论一致。
7. **ACLNN 路径里同步等数据定 shape**——主线路径不支持也不应阻塞等 device 结果；shape 一律执行后回传。
8. **与值依赖混用**——值依赖输入（如 count）参与的是 range 上界推导（编译期/运行期推导前），不能替代 kernel 计数；两者职责不同、可共存。
9. **忘记 Σ m_k = H 类守恒不变式**——它是多核前缀和正确性的可测断言，测试用例必须覆盖。
10. **kernel 写 shape 与 infershape 静态结论矛盾**——哑输出（形状随算子及分支而定，如 UniqueConsecutive 非空分支 `idx=[1]`、空输入分支 `idx=[0]`）、静态可推输出（恒 [numInp]）、空输入分支最易翻车；逐分支核对两边说的 rank/维长是否同一个故事。
11. **计数缓冲绑到裸 workspace 基址**——必须从用户 workspace 区起用，裸基址前是系统保留区，大小按目标 CANN/核架构核对（存量反例：unique_consecutive）。
12. **tiling 预留 kernel 不消费的 workspace 区段**——每个声明区段都应被 kernel 使用，死预留既浪费又误导后续维护（单核速决时不要照多核模板预留计数缓冲）。
13. **kernel 运行期读输入值做切分/定位，当成本范式**——几乎所有算子的 kernel 都会读输入值（GroupedMatmul 读 group_list 推进每组行区间）；范式分界是**输出 shape 何时在 host 定形**：GroupedMatmul 的 y[g] 在 infershape/tiling 执行前已定形并完成内存分配，kernel 只是向预分配内存写入——"kernel 是否读值"不具判别力，"shape 是否 host 期定形"才是。
14. **把动态能力 flag 当范式标识**——动态能力开关是能力配置，非本范式算子也常全开（NonZeroWithValue、GroupedMatmul）；范式标识只有"shape 由计算决定"声明，反向判据是 kernel 无 shapeout 形参（见误区 1）。

---

## 自包含声明

- 本范式是**自包含知识**：给定算子规格（语义 + 输入输出表）+ 本范式文档，即可完成 VariableOutput 判定与四阶段全链路设计。**不需要、也不应去查阅算子库或任何存量实现**——判定依据是 [../patterns.md](../patterns.md) 的 shape 可知时点判据与本文档的四阶段契约，不是"库里怎么写的"。
- 案例库（[../adapters/ascendc/cases.md](../adapters/ascendc/cases.md)）与文中出现的算子名仅作**形态举证**：佐证判定法则、写法分歧与退化分支的真实存在；"位置"列是溯源信息，不是必读入口。禁止把"逐字抄某参考实现"当作设计方法——写法分歧处按本文档边界取舍：IMPL 侧是否追加由目标框架和工程惯例决定；B64 按输出槽复用相同 dtype、输出语义的已证实写法，同一槽跨分支一致，不跨槽任意删改。
- 若分析中对某算子是否属于本范式拿不准，回到 [../patterns.md](../patterns.md) 三类判定（"不看数据能否算出输出 shape"）与判定法则重新推导，而不是找类似算子的实现来仿写。
