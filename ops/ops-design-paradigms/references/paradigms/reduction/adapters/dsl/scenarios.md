# Reduction 范式 DSL 场景与模板

> **层级**：CANNBotDSL 语言适配层专题文档。语言中立模板定义见 [../../generic/scene.md](../../generic/scene.md)；Host 预处理与切分参数见 [tiling-preprocess.md](tiling-preprocess.md)；模板 tiling 细则见 [templates/](templates/)。

## 1 模板选择键

模板选择键与通用层一致：**是否 Group、是否 Empty**；dtype 不进选择键，但决定 kernel 内的精度路径。

```text
EMPTY_A / EMPTY_R
  → COPY（逐元素原值直拷满足算子语义及 dtype/布局要求）
  → Base（A 够分核）
  → Group（A 不够分核，借 R 补并行度）
```

判定输入是 UB 切分后的 `aOuter/rOuter`，不是原始 A/R 元素总数；公式见 [tiling-preprocess.md](tiling-preprocess.md) §5 与 [../../generic/splitting.md](../../generic/splitting.md) §4。

## 2 Base（tail-R / tail-A）

| 子场景 | 判定 | DSL 实现骨架 |
|------|------|------|
| tail-R（如 `AR`、`ARAR`） | 最内 R 连续、输出沿全部 A 轴保留 | A 方向分核；每核把 R 切成 VL 块搬入 UB；每块 `vreduce_*` 得 scalar，partial 写 UB 缓存，按相同 reducer 的 combine 合并各块。mean 在最终求和后除以有效 R 元素数 |
| tail-A（如 `ARA`、`ARARA`） | R 在外、A0 连续 | 沿各 A 轴的 tile 分核；按预算搬入 R×A0 tile。在 VF 内沿 R 对每个有效 A lane 执行 combine，sum/mean 用加、max/min 用对应极值操作，mean 在全部 R 合并后归一化，再写回向量 |
| 纯 A 或原 R 轴长度全为 1 | 合轴后补 `[A=1, R=1]` 或 `[R=1]` | 先确认单元素归约及前后处理、dtype 转换的语义，仅当结果允许原值拷贝时用 COPY |

Base 的 tiling 公式见 [templates/base/tiling.md](templates/base/tiling.md)；归约原语见 [reduce-primitives.md](reduce-primitives.md)；二分缓存树见 [binary-tree.md](binary-tree.md)。

## 3 Group（A 不够分核，借 R）

```text
Host:
  aOuter, rOuter 按通用层计算
  纯 AIV 的 cores 取实际 launch stream 的有效 vector_core_num
  若 aOuter > cores/2 或 rOuter <= 1，走 Base
  Group 按 aOuter 的倍数选 numBlocks（≤ cores），rGroupCnt = numBlocks / aOuter
  普通 Python 入口按计算 dtype 分配 ws[rGroupCnt, aTotal]，传给 @host 启动 kernel
Kernel:
  blockIdx → (aGroup, rGroup)
  Phase 1: 本核归约该 R 分组，为 aGroup 负责的每个 A 元素写入 ws[rGroup, aIndex]
  vec_pipe_barrier(PIPE.ALL)
  ready = BlockSync("all_vec_to_vec", flag_id=1)
  ready.arrive(PIPE.MTE3)
  ready.wait(PIPE.S)
  Phase 2: 在全部 block 间分配覆盖 [0, aTotal) 的 A tile，各自逐 tile 归约全部 workspace 行，再做后处理并写出
```

- 本适配层用一维启动入口 `op[blocks](...)`：`(aGroup, rGroup)` 必须由一维 `block_idx` 手工编码
- `all_vec_to_vec` 通知与等待 不能在互斥分支内；`block_dim` 不得超过 launch stream 的有效 AIV 配额
- 每个 partial 有独立的 workspace 单元，Phase 1 覆盖 Phase 2 需要的所有单元，workspace 可用 `torch.empty` 分配
- Phase 2 的第二次归约按 `RA` pattern 处理，无 R 切分、无二分树；槽位复用规则见 [survival-node.md](survival-node.md)

Group 的 tiling 公式与 workspace 大小见 [templates/group/tiling.md](templates/group/tiling.md)；同步规则见 [buffer-sync.md](buffer-sync.md)。

## 4 Empty

| 子场景 | 处理 |
|------|------|
| EMPTY_A（A 含 0） | 输出为空 tensor；host 直接返回，不 launch（或 launch 1 block 在 kernel 首行早退） |
| EMPTY_R（R 含 0，A 全正） | 按有效 A 输出切分并 launch。kernel 用 `empty_r_output_value` 作为归约结果，有后处理时执行后再写回；纯填充可用 `vdups`、`vstore`、`mem_copy` |

EMPTY_R 的归约结果由算子语义决定（sum 为 0，浮点 mean 通常为 NaN）。若有 PostElewise 或额外输入，kernel 在写最终结果前继续执行这些步骤。见 [templates/empty/tiling.md](templates/empty/tiling.md)。

## 5 模板与文档对应

| 模板 | 组织形态 | tiling | kernel 原语 |
|------|---------|--------|------------|
| Base | 沿 A 分核，核内 R 切 chunk | [templates/base/tiling.md](templates/base/tiling.md) | [reduce-primitives.md](reduce-primitives.md) |
| Group | 两阶段 + workspace + 跨核栅栏 | [templates/group/tiling.md](templates/group/tiling.md) | [reduce-primitives.md](reduce-primitives.md)、[buffer-sync.md](buffer-sync.md) |
| Empty | host 短路 / fill kernel | [templates/empty/tiling.md](templates/empty/tiling.md) | `vdups`、`vstore`、`mem_copy` |

## 6 入口与模板分发

[example/reduction_dsl/entry.py](example/reduction_dsl/entry.py) 的组织方式：

| 职责 | DSL 写法 | 参照实现 |
|------|---------|---------|
| 公开入口 | 普通 Python 函数：校验 shape/dtype/设备，`torch.empty` 分配输出，空 tensor 短路，查询核配额，检查 UB 预算，再调用 launcher | `reduce_sum_last_dim`、`reduce_sum_mid_dim`、`group_sum_last_dim` |
| 模板分发 | Python 层按场景直接选择 launcher，没有运行期三路分发 | tail-R → `ReduceLastTailR`，tail-A → `ReduceMidTailA`，Group → `GroupSumLast`，Empty → `FillZero` |
| Launcher | `@host` 方法：用编译期常量构造 `@kernel` 类并 `op[blocks](...)` | 各 launcher 的 `run` |
| Kernel | `@kernel` 类：`__init__` 的常量决定 Buffer 形状和循环边界，`__call__` 写核内流程 | `_ReduceLastKernel` 等 |
| 编译期参数 | 切分参数、`lanes`、`blocks` 全部经 `__init__` 传入；取值不同即不同的 kernel 实例 | — |
