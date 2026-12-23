# 输出计数定形骨架

> kernel 侧"先数数、再定形"的算法骨架：两遍法（排他前缀和）、免同步替代（重复扫描）、前序决策依赖的定序骨架、退化与兜底分支。回传协议契约见 [outshape-contract.md](outshape-contract.md)；AscendC 实现要点见 [../adapters/ascendc/kernel-impl.md](../adapters/ascendc/kernel-impl.md)。

---

## 1 两遍法（多核写同一输出的标准解法）

问题：多核并行搬运时，谁写 y[k] 的哪一段？答案：先数数、再做排他前缀和、最后按预定偏移搬运。

```
Step 1 本地计数:  每核扫自己行段的标签（分批进片上缓存），按分区值做向量计数
                  → 每分区计数写入 user workspace 本核区段
Step 2 同步 + 排他前缀和: 每核把排在它前面的核的计数累加 → 本核在分区 k 的起始行号
                  （无需归约核，核数少开销可控）
Step 3 搬运:      把命中行压实成行号表，整行块拷到 y[k] 的 baseOffset 处；
                  分区起始行号边搬边涨
Step 4 末核写 shape: 末核起始行号终值 = 前面所有核 + 自己 = 全局总数 m_k → 写 yshape
```

关键不变式（可手算验证）：`Σ m_k = H`（条目守恒）；末核终值恰为全局计数是"末核写 shape"的正确性来源。

## 2 免同步替代（重复扫描）

W 切分：每核**扫全量**标签但只搬自己的列段——每核都见过全量数据，各自的分区计数天然是全局值，零跨核协调；代价是标签被重复读核数遍（tiling 决策给 W 切分设 2 倍惩罚）——以标签重复读的带宽开销换取零跨核同步。

## 3 前序决策依赖输出的定序骨架（并行预处理 + 单核按序 append）

两遍法/排他前缀和既可用于无序 scatter，也可用于有序压实：只要各元素是否选中及其相对顺序能够独立确定，前缀和就能在保持原顺序的同时给出全局写出偏移，DynamicPartition、MaskedSelect、NonZero 均属此类。若**选中资格依赖前序选择结果**（如 SortedNMS 按分数序贪心抑制），则不能直接把独立元素的前缀和当作决策过程，标准解法换为以下形态：

```
Step 1 多核并行预处理:  O(N²) 的成对关系预计算成掩码矩阵（如成对 IoU 抑制位图），
                         按全局并行单元切分，写 user workspace
Step 2 全核同步:         掩码矩阵"产完/消费"的分界
Step 3 单核串行决策:    按序贪心，计数器边选边涨——偏移即计数器，天然单写者按序 append，
                         无需前缀和；终计数 = 输出维长
Step 4 唯一核写 shape:  决策核（如 0 号核）写 yshape
```

判别条件：**选中资格依赖前序决策** → 走本骨架；**仅要求保持既有相对顺序，但各元素资格及顺序可独立确定** → 仍可使用两遍法/排他前缀和。SortedNMS 属于前者（多核成对掩码 + 单核贪心，跨核协调仅一个广播字 + 同步）。

## 4 退化与兜底分支

| 分支 | 条件 | 定形方式 |
|------|------|---------|
| tiling 期定形 | K=1（dim0 恒 H）/ shape 可提前算 | tiling data 预填，kernel 照抄 |
| infershape 期定形 | 值依赖输入为编译期常量 | host 读值直接推出精确 shape；kernel 仍照写 outshape（BroadcastGradientArgs 实证。框架如何取舍两处来源未查实——保守做法：kernel 无条件照写，运行期路径不依赖 host 侧结论） |
| 单核速决 | 有效数据量极小（rank 级/个位数元素） | 单核顺序计数，唯一写者天然成立，无需 user workspace 计数缓冲（BroadcastGradientArgs：标量路径边扫边数 / 向量路径压缩 + 寄存器计数） |
| 空输入仍计数 | x 空、partitions 非空 | 无数据可搬但 dim0 仍要数，写 [m_k, ...] |
| 空输入短路 | tiling 期拒绝空输入 | 报错返回（masked_select_v3 策略；与"按语义写空输出 shape（动态维为 0、静态维保持真实值）"二选一，全算子一致） |
| 全空 | x、partitions 均空 | 计数清零，写全 0 dim0 的 yshape |
| 标量 | x、partitions 均标量 | y[p]=[·] 其余 [0]，单核速决 |
| 小尾块 | 行宽 ≤ 一个 block | 降到元素级 gather（窄 dtype 需 pack 索引） |
| K > 4096 | 分区数超单核缓冲 | 分批循环，每批独立前缀和 + yshape 按批偏移落位 |

多输出的混合形态（UniqueDim/UniqueConsecutive/SparseSlice 实证）：并非每个输出都依赖计算——idx 可能静态可推（恒 [numInp]），甚至是不支持的哑输出（如 UniqueConsecutive 非空分支 `idx=[1]`、空输入分支 `idx=[0]`，须逐分支核对），也可能三个输出中两个依赖计算、一个纯静态（SparseSlice 的 y_shape）。**每个输出独立回答"维长何时可知"**（判定规则见 [../patterns.md](../patterns.md) 逐输出裁决），但只要有一个依赖计算，算子整体进本范式；kernel 写出的 shape 不得与 infershape 的静态结论矛盾（哑输出、空输入分支最容易翻车——存量代码里 infershape 说 rank=n、kernel 写 rank=1 的矛盾是真实缺陷）。

## 5 与主范式 Compute 的分工

计数/定形链路（本范式）与数据搬运/计算（主范式）在同一 kernel 内并存：主范式决定搬入/计算/搬出的数据流，本范式叠加"计数器、workspace 前缀和、唯一核 shape 写出"。片上缓存规划要同时满足两者（DynamicPartition 三池分时复用：process/after/sync）。

## 6 测试要点

- 范围契约：随机数据下，每个输出的所有真实维长均分别满足 `min ≤ dim_i ≤ max`；必须覆盖动态维不在 `dim0` 的用例
- 守恒不变式：Σ m_k = H（构造可手算的小用例——如两核各分得若干条目——推演各核排他前缀和与末核终值恰好等于全局计数）
- 空输出/空输入/全空/标量/K=1/K>4096 各分支的 shape 编码正确性（rank 与 infershape 一致）
- 多核偏移不重叠（数据竞争检测）
- 按输出槽逐个断言 `dimNum` 与 `B64_FLAG` 的位组合：B64 只应出现在按 uint64 写 rank 字段的槽；int64 解析路径会清 bit31。复用存量写法时同时核对 dtype、输出语义、槽位和分支（见 [outshape-contract.md](outshape-contract.md#yshape)）
- 哑输出/静态可推输出的 shape 与 infershape 静态结论一致
- 双模算子（常量输入 infershape 期定形 + kernel 照写 outshape）两处结论一致性——同一输入下 host 推导值与 kernel 计数值必须相同
