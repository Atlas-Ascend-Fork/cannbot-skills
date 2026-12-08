# Reduction 范式 DSL 设计与验证

> **层级**：CANNBotDSL 语言适配层专题文档。设计知识见 [index.md](index.md) 的阅读路径；硬规则见 [language-rules.md](language-rules.md)。

## 1 设计产出必须回答

1. **场景判定**：EMPTY/COPY/AR/ARA、Base/Group/Empty、tail-R/tail-A
2. **模板与切分**：给出目标架构、启动 stream 的有效核数、UB 查询值、每个寄存器的元素数及由此得到的切分参数
3. **VF 组织**：单 VF 全量还是多 VF 缓存；跨 VF 数据如何落 UB；是否存在 RawVReg 跨边界
4. **dtype 路径**：列出算子实际支持的输入、计算与输出 dtype，以及对应转换 API 和 golden
5. **树缓存**：按实现列出 M 个 partial 或 L 层缓存的实际字节数、对齐行距和累加顺序。超过一个寄存器的 partial 分段合并
6. **同步**：Group 单波驻留约束、栅栏参与集、workspace 完整写读范围与同 pipe 覆盖
7. **待验证假设**：列出所用 reducer、dtype 或融合链中尚无目标支持依据的组合
8. **Tuple Reduce**（如适用）：`N_REDUCES`、processIdx 分发、Buffer/workspace 复用、Group 轮末栅栏

## 2 验证义务最低集

- **归约语义**：用不同极值的两个 chunk 检查 max/min 的块内及块间 combine。分别在 mask 范围内外放 NaN，按规格检查 sum/mean/max/min。空 R 检查最终输出（含后处理），空 A 检查输出形状
- **dtype 矩阵**：按算子声明的 dtype 及所选原语覆盖输入、计算与输出类型。如同时支持 f16/bf16，两条路径分别使用预填哨兵的独立输出；取能区分两种舍入的输入，按输入 dtype 量化后再用 f32 求参考和。使用 int16 datablock 归约时分别按所选 sum 或 max/min 检查结果 dtype 与有效 lane
- **尾块**：围绕目标 VL 检查短一项、恰满和多一项。tail-A 同时覆盖多 VL 与逻辑 A0 不对齐，预填输出哨兵以检查漏写
- **prod / any / all**：按 [reduce-primitives.md](reduce-primitives.md) §4 的替代路径，覆盖 `-0.0`、NaN、inf、含 0、空轴（单位元分别为 1 / false / true）和多 chunk
- **多核/Group**：覆盖单 block、多 A tile、多 R 组和 A 分配有余数。独立 stream 变更核配额后重新查询并规划；超出驻留上限的请求在启动前拒绝或重切分
- **对齐**：按目标访存指令的字节对齐要求检查 tail-A 的 UB 行跨步、cache 行跨步及实际起始地址
- **确定性**：算子要求逐位可复现时，固定切分和树顺序，对同一输入重复运行比对
- **反向用例**：检查目标指令未支持的 dtype 路径、违反目标对齐要求的地址、RawVReg 跨 VF 和 VF 内推进 RingBuffer 游标。在规划或编译阶段确认拦截不合法用法；同时补查零次迭代的循环体和 VF 内运行期分支的值逸出（见 [language-rules.md](language-rules.md) §8）

## 3 二分树专项

- [ ] 非 2 幂 M 先做主尾配对，再走 `for i = 0..P-1`
- [ ] 吸收顺序为"先取 partial，再正序吸收低层，最后覆盖写 cache[k]"
- [ ] 两遍法与通用层吸收法的累加顺序差异已声明；冻结顺序时使用吸收法
- [ ] partial 超过单寄存器时的分段顺序已说明；冻结树顺序时以逐步 f32 舍入核对多 lane 主尾配对及短尾，例如两块 `[1e20, 1]`、`[-1e20, 1]` 对位相加后块内求和应为 2
- [ ] 纯 Python 对照脚本 `example/reduction_dsl/tree_reduction_check.py` 通过

## 4 Host 预处理专项

- [ ] axes 归一化顺序正确（空语义、越界、负数、重复、排序）
- [ ] EMPTY_A/EMPTY_R 在合轴之前判定。对 `shape=(3,0,4), axes=[1]` 验证 12 个输出都被写入；COPY 已确认前后处理和输出 dtype 均允许透传
- [ ] 四步合轴顺序不可换；纯 A 且 A>1 走 ARA
- [ ] 模板判定使用 UB 切分后的 `aOuter/rOuter`
- [ ] 从 `example/reduction_dsl/` 运行 `python host_preprocess.py`。仓内路由单测只检查示例注册，CPU 脚本需单独运行

## 5 Tuple Reduce 专项

- [ ] 确认属于本范式，不与 ArgReduce 位置流混淆
- [ ] `N_REDUCES` 不进模板选择键、不进 Buffer/workspace shape
- [ ] 对分支核对实际物理分配。显式共享同一分配的串行分支按最大需求计，独立分配的 Buffer 按实际总字节计
- [ ] Group 每轮 Phase 1 写完 partial 后全体同步，Phase 2 的全部读取结束后再同步复用 workspace；每个过程的 UB 与 GM 输出视图 rank、dtype、有效范围匹配

## 6 VF 融合专项

- [ ] 穷举所有相邻操作对，未漏融/误融
- [ ] 链内无搬运/选槽；RawVReg 不跨 VF
- [ ] 拆分点、额外 UB 槽、重新计数已写入设计
- [ ] 链长超过实测范围时声明待验证
- [ ] 长累加链用 DSL 循环而非静态展开；静态展开超过约 4k 个操作时核对编译时间（已实测数据见 [vf-fusion-rules.md](vf-fusion-rules.md) §3）

## 7 参照实现回归

在 [example/reduction_dsl/](example/reduction_dsl/) 目录运行，命令与参数含义见其 README。dav-3510 实测的通过基线：

| 脚本 | 通过标志 | 覆盖 |
|------|---------|------|
| `host_preprocess.py` | `host preprocess: PASS` | axes 归一化、空维、合轴、模板选择 |
| `tree_reduction_check.py` | `tree reduction: PASS` | M=1..1024 树根恰好消费每个块一次 |
| `entry.py` | 9 行 `PASS` | tail-R 对齐/尾块/奇数行、tail-A、Group 两阶段、EMPTY_R、EMPTY_A |
| `dtype_paths.py` | 4 行 `PASS` | f16/bf16 扩位求和、int16 符号扩展、datablock 归约 |

边界补测同样通过：tail-A `r=1`（零次迭代的累加循环）、tail-R 单 chunk（M=1）、tail-R 恰好一个 VL。
