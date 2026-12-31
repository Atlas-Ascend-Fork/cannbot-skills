# Reduction 范式 DSL Tuple Reduce 落地

> **层级**：CANNBotDSL 语言适配层专题文档。语言中立模型见 [../../generic/tuple-reduce.md](../../generic/tuple-reduce.md)；存活节点分析见 [survival-node.md](survival-node.md)；同步见 [buffer-sync.md](buffer-sync.md)。

## 1 场景定义

**Tuple Reduce**（本范式术语）= 对同一输入（或同一组输入）沿**相同归约轴**做 N 次独立归约的算子形态（典型：多输出归约算子）。

- `N_REDUCES` = 独立归约过程数；由算子公式固定，是算子级常量。
- 一次归约过程内部可产出多个分叉输出；分叉输出不增加 `N_REDUCES`。
- **Tuple Reduce 属于本范式**；不在本范式内的是 ArgReduce 的**位置流**（索引/位置输出），见其独立 DSL 适配层。

## 2 与标准 Reduction 的关系

| 维度 | 是否变化 | DSL 处理 |
|------|---------|---------|
| 模板选择键 | 不变 | 按 Group/Empty 两个条件选择 Base、Group 或 Empty；`N_REDUCES` 不进选择键 |
| 合轴/切分/多核/二分树 | 不变 | 沿用标准 Reduction 的 Host/kernel 结构 |
| Buffer/workspace 容量 | 共享存储按实际分配计 | N 次串行过程显式传入并复用同一份足够大的 Buffer/workspace |
| 过程独有计算 | 增加 | 按 `processIdx` 分发；见 §3 |
| 输出 | 增加 | 每个过程写自己的输出指针/输出行；见 §3 |
| 同步 | 与模板有关 | Base/Empty 复用同一自动同步链；Group 每轮含 Phase 1 完成和 workspace 复用两道栅栏；见 §4 |

> Host 与 kernel 都只分配一份共享存储，在各过程中传入同一对象或其视图。多个过程分别创建的 Buffer 即使处于互斥分支，也须按编译器的实际分配核算总字节数。

## 3 DSL 结构

| 结构 | 做法 | 约束 |
|------|------|------|
| 过程循环 | `N_REDUCES` 为编译期常量时用 `range_constexpr(N_REDUCES)` 静态展开，并用 `const_expr` 选择过程；普通 `range` 对应 DSL 运行期循环 | `processIdx` 为运行时变量时，过程独有 elementwise 用运行时 if/else，不能产生跨 region 赋值 |
| 过程独有计算 | 按 `processIdx` 分支，分支粒度 = 归约过程 | 显式共享槽位时取各分支所需容量的最大值；独立分配的存储分别计入预算 |
| 输出选择 | 多个 GM Tensor 形参，或一个带前导维的输出 Tensor；按过程选择目标 | 输出指针/行与过程一一对应；不要把所有过程写到同一输出 |
| Buffer 复用 | 所有过程共用同一份 stage/cache/out | Buffer 形状不含 `N_REDUCES`；生命周期不重叠 |
| Group 同步 | 每轮 Phase 1 后和轮末各一次 `all_vec_to_vec` 通知与等待 | 所有启动 block 同序参与，两处分别保护本轮读和下一轮写 |

## 4 结构示意

以下 Group 伪代码以共享精度的两个或多个归约过程为例。设每个 A tile 至多有 `aTile` 个有效输出，`gm_y` 布局为 `[N_REDUCES, aTotal]`。Host 用 `get_platform_info(stream=torch.npu.current_stream(x.device))` 查询启动流的配额，确认平台可用且 `vector_core_num > 0`，再选取 `aGroups × rGroups` 个可同时驻留的 block。将有效 A tile 分给 aGroup，R chunk 分给 rGroup，每个有效输入只归属一个 (aGroup, rGroup)。

```text
分配一次共享的 stage、cache、partial、out
    out 的 UB 布局为 (1, aTile)，gm_ws 布局为 (rGroups, aTotal)
aGroup = blockIdx // rGroups
rGroup = blockIdx % rGroups

for p in range_constexpr(N_REDUCES):
    for t in 本 aGroup 负责的所有 A tile:
        start = t * aTile
        n = min(aTile, aTotal - start)
        用共享 stage/cache 对本 rGroup 所有 R chunk 做过程 p 的归约前运算和局部归约
        将 n 个结果写入 gm_ws[rGroup:rGroup+1, start:start+n]

    vec_pipe_barrier(PIPE.ALL)
    ready = BlockSync("all_vec_to_vec", flag_id=1)
    ready.arrive(PIPE.MTE3)
    ready.wait(PIPE.S)
    if rGroup == 0:                          # 每个 aGroup 有一个输出写者
        for t in 本 aGroup 负责的所有 A tile:
            start = t * aTile
            n = min(aTile, aTotal - start)
            读取 gm_ws[:, start:start+n]，沿全部 rGroups 按过程 p 的算子归约
            将归约后运算结果写入共享 out 的前 n 个位置
            mem_copy(gm_y[p:p+1, start:start+n], out[0:1, 0:n])
    vec_pipe_barrier(PIPE.ALL)
    ready = BlockSync("all_vec_to_vec", flag_id=1)
    ready.arrive(PIPE.MTE3)
    ready.wait(PIPE.S)
```

- 目标和源都是形状为 `(1, n)` 的二维视图。多 GM 输出参数时也须让源与目标 rank 和有效长度一致。
- 两道栅栏均在块选择分支外，闲置 block 也须参加。本轮写入覆盖 workspace 所有随后读取的位置。
- `range_constexpr` 来自 `cannbotdsl`，用于静态展开；使用普通 `range` 时按运行期 `processIdx` 定义分支，留在各分支内消费局部值。参见 [language-rules.md](language-rules.md)。
- Base 逐过程执行本核负责的 A tile，直接写对应过程的输出。其片上数据交接由编译器按对同一 Buffer 的访问建立同步。

## 5 同步与容量

| 模板 | 跨过程同步 | 说明 |
|------|-----------|------|
| Base | 核内自动同步 | 同一 Buffer 的 WAR/RAW 由编译器插入；入口循环不额外加栅栏 |
| Empty | 按算子语义处理 | EMPTY_A 早退；EMPTY_R 生成归约初值，继续执行各自的归约后段 |
| Group | 每轮两次 `all_vec_to_vec` 通知与等待 | 覆盖跨核读写依赖；共享 UB 内的流水访问还需核内同步 |

容量：

- 同布局、同 dtype 时，`workspaceBytes = rGroupCnt × aTotal × 精度宽度`；不同精度或布局须先设计各过程可用的共享视图，按最大实际字节需求分配。
- 片上 Buffer 份数按 [survival-node.md](survival-node.md) 的 L/P 模型计算；共享槽的容量取各过程需求的最大值，按实际分配验证。
- CopyIn 次数是标准 Reduction 的 N 倍；这是带宽/性能特征，不是容量特征。

## 6 设计产出要求

对应 [../../generic/tuple-reduce.md](../../generic/tuple-reduce.md) §4：

1. 场景判定：是否 Tuple Reduce、`N_REDUCES` 取值
2. 分发结构：过程独有 elementwise 的 `processIdx` 分支表；输出映射
3. 复用声明：Buffer/workspace 与标准范式一致、N 次复用、禁止乘 N
4. 同步段链：Base/Empty 的自动同步覆盖；Group 栅栏及其保护的本轮 workspace 读、跨过程覆盖写
5. 输出契约：多输出 Tensor 或带前导维输出的映射关系

## 7 检查清单

- [ ] 确认 Tuple Reduce 在本范式内；不要与 ArgReduce 位置流混淆
- [ ] `N_REDUCES` 不进模板选择键、不进 Buffer/workspace shape
- [ ] 为互斥分支显式传入共享存储，按实际分配复核峰值
- [ ] 每个过程写自己的输出指针/行
- [ ] Group 每轮含 Phase 1 完成和 workspace 复用两道栅栏，全部 block 参与
- [ ] 无 Python 动态列表绕过 DSL 参数契约
