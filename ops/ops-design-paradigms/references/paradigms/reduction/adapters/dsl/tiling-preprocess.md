# Reduction 范式 DSL Host 预处理与 Tiling

> **层级**：CANNBotDSL 语言适配层专题文档。语言中立算法见 [../../generic/axis-preprocessing.md](../../generic/axis-preprocessing.md) 与 [../../generic/splitting.md](../../generic/splitting.md)；本文只写 Host 侧元数据操作与 DSL 落地边界。

## 1 Host 职责与边界

普通 Python 入口读取 PyTorch tensor 的元数据、计算 tiling、分配输出与 workspace。将分配好的 tensor 传给 `@host` 方法，由该方法构造 kernel 并执行 `op[blocks](...)`。在 `@host` 源函数中，形参已是 DSL Tensor，将其中新建的 `torch.empty` 作为 kernel 动态实参会在 staging 时报错。

| 职责 | DSL 做法 | 约束 |
|------|---------|------|
| shape/dtype 检查 | Python 元数据校验 | 不读设备数据 |
| axes 归一化 | Python 整数集合运算 | 见 §2；顺序不可换 |
| 空 tensor 短路 | EMPTY_A 直接返回空输出；EMPTY_R 走 fill kernel | 见 §3；优先级 EMPTY_A > EMPTY_R |
| 四步合轴 | 纯 Python 列表运算 | 见 §4；产出 pattern/tail |
| 模板选择 | EMPTY → COPY → AR/ARA → Base/Group | 见 §5；判定顺序固定 |
| 输出/workspace 分配 | `torch.empty` / `empty_like` | 禁止 `torch.zeros` 补算 |
| 切分参数 | Python 计算后作为编译期常量或 kernel 形参 | 见 §6；Buffer 形状必须静态 |
| launch | `@host` 内 `op[blocks](...)` | block 数 ≥ 1；EMPTY_A 可 host 短路 |

> **Host 不做设备计算**：公开入口不能调用 `torch.add/zeros/full/cast/...` 补算；只能读元数据、分配输出/workspace、建立零拷贝视图、launch。硬规则见 [language-rules.md](language-rules.md) §6。

## 2 axes 归一化

按 [../../generic/axis-preprocessing.md](../../generic/axis-preprocessing.md) §1 的 6 步执行，顺序不可换：

1. 空 axes 语义判定（按算子规格给出单一结论）
2. axes dtype 解析
3. 越界校验（转正之前）
4. 负数转正
5. 重复轴处理（按算子规格）
6. 去重后升序排序

DSL 侧补充：

- `axes` 通常是 Python `int` / `list[int]` / `None`；`None` 与显式空列表的语义必须由算子规格固定，不能在不同算子间混用。
- 归一化结果只参与 Host 计算，不产生设备端数据。
- shape 推导端与 tiling 端必须复用同一份归一化结果，避免口径漂移。

## 3 空 tensor 短路

在四步合轴之前检查 `axisShape`：

| 判定 | 条件 | DSL 处理 |
|------|------|---------|
| EMPTY_A | 任一 A 轴 size == 0 | host 返回空输出，不 launch；必须 launch 时用 1 block + kernel 首行早退 |
| EMPTY_R | 任一 R 轴 size == 0 且所有 A 轴 > 0 | 走 fill kernel 写 `empty_r_output_value`；有 PostElewise 时继续执行归约后段 |
| 非空 | 所有轴 ≥ 1 | 进入四步合轴 |

优先级 EMPTY_A > EMPTY_R。EMPTY_R 只短路归约段，不短路归约后段；具体语义见 [../../generic/axis-preprocessing.md](../../generic/axis-preprocessing.md) §2。

## 4 四步合轴

| 步骤 | 操作 | DSL 侧注意 |
|------|------|-----------|
| 1 去 1 轴 | 删除 size==1 的整根轴 | 全 1 退化时保留占位 `A=1` |
| 2 合轴 | 连续 A 轴合并、连续 R 轴合并 | size 取乘积 |
| 3 补 leading A | 第 0 轴是 R 时前置 `A=1` | 合成 A=1 的 stride = 整段元素数 |
| 4 补 R 增广 | 纯 A：A=1 末尾补 `R=1`；A>1 前置 `[A=1, R=1]` | 纯 A 且 A>1 必须前置 ARA，不能末尾补 AR |

合轴后 pattern 必然 A 起头、A/R 严格交替；轴数为偶数 → tail-R，奇数 → tail-A。完整算法与样例见 [../../generic/axis-preprocessing.md](../../generic/axis-preprocessing.md) §3-§5。

## 5 模板选择

判定顺序固定：

```text
EMPTY_A / EMPTY_R
  → COPY（算子语义允许原值拷贝）
  → Base / Group（其余非空形态，按 A/R 切分）
```

COPY 需满足 `rTotal == 1`、逐元素结果等于输入原值、输入输出 dtype 与布局允许直接拷贝。仅由 shape 无法判定这些语义。例如沿长度 1 的轴求欧氏范数仍需计算绝对值。不能证明可直拷时保留算子规定的前后处理及类型转换。

`ShouldUseGroup` 的输入是 UB 切分后的 `aOuter` 与 `rOuter`，不是原始 A/R 元素总数：

```text
if aOuter > maxCores / 2 → Base
else if rOuter <= 1      → Base
else                     → Group
```

- `aOuter` / `rOuter` 的计算与 UB 切分因子相关，必须按 [../../generic/splitting.md](../../generic/splitting.md) §2-§4 推导，不能直接用合轴后的轴 size 代替。
- Base/Group/Empty 的具体 kernel 组织见 [scenarios.md](scenarios.md)；模板 tiling 细则见 [templates/base/tiling.md](templates/base/tiling.md)、[templates/group/tiling.md](templates/group/tiling.md)、[templates/empty/tiling.md](templates/empty/tiling.md)。
- 可运行样例 `example/reduction_dsl/host_preprocess.py` 用 `aTotal/rTotal` 作为模板判定的**简化代理**，只用于演示 shape+axes 到 pattern/模板的流程；生产实现必须替换为 `aOuter/rOuter`。

## 6 切分参数

普通 Python 入口在输入所属设备、实际 launch stream 上获取资源。纯 AIV kernel 使用 `cannbotdsl.ops.info.get_platform_info(stream=stream)` 的 `vector_core_num`，该值受 stream 的 AIV 配额限制。在普通 Python 入口中完成设备和 stream 选择，然后在同一上下文内规划和启动：

```python
import torch
import torch_npu
from cannbotdsl.ops.info import get_mem_size, get_platform_info

# x 为传入的 NPU tensor
with torch.npu.device(x.device):
    stream = torch.npu.current_stream(x.device)
    with torch.npu.stream(stream):
        info = get_platform_info(stream=stream)
        max_cores = info.vector_core_num
        ub_bytes = get_mem_size("ub")
        if not info.available or max_cores <= 0 or ub_bytes <= 0:
            raise RuntimeError("有效 AIV 核数或目标 UB 容量不可用")
        # 在此用 max_cores、ub_bytes 规划并分配输出/workspace，再调用 @host 入口。
```

`cannbotdsl.ops.info.get_mem_size("ub")` 按编译目标的 SDK 容量表返回字节数。表项为 0 时须解决目标配置再做预算。kernel 可用 `cannbotdsl.ops.arch.get_vf_len()` 查询向量长度，按目标 SDK 定义的单位折算为 `vectorBytes`（单个向量寄存器的字节数）。普通 Python 入口在特化静态 Buffer 时，取对应编译目标的 SDK 配置获得同一宽度。dav-3510 已实测 `get_vf_len()`=256，即 `vectorBytes=256`（64 个 f32 lane）；SDK 注释写的“bits”与之不符，以实跑 example 的 `--vector-bytes` 为准。对齐访问所需的字节粒度记为 `alignBytes`，依据目标 load/store 指令及 UB 布局约束确定；一块 Buffer 有多种访问时须同时满足各自的对齐约束。

| 通用层量 | DSL 取值/做法 |
|------|------|
| `CACHELINE_SIZE` 爬坡上界 | 单寄存器容纳 `lanes = vectorBytes // elemBytes` 个当前 dtype 的元素，超过 `lanes` 时分段处理 |
| `ALIGN_GRANULARITY` | `alignBytes`。将元素偏移换算为字节，确保对齐访问的每个起始地址以及跨行使用的 UB 字节跨步均满足该粒度 |
| `TREE_CACHE_CAPACITY` | 逐 chunk 吸收法分配 L 个缓存层，按 `L × 物理行跨步字节数` 预算。两遍法为每个并行输出保留 M 个 partial（M 为 chunk 数），按实际行跨步、整 VL 读取覆盖范围与并存行数计费。两种算法分别核算，详见 [binary-tree.md](binary-tree.md) |
| Buffer 形状 | 必须编译期静态；tiling 参数变化时按 shape/constexpr 特化 kernel，或用 max-capacity 静态 Buffer + 动态 view |

多核 A 分核：

```text
block = get_block_idx()
blocks = get_block_num()
small, extra = divmod(aLoopTotal, blocks)
start = block * small + min(block, extra)
end = start + small + (block < extra)
if start >= end: return                # Base，无跨核栅栏
process tiles in [start, end)
```

- 前 `extra` 个 block 各多处理一份。Group 内所有启动 block 都要执行栅栏。
- EMPTY_A：host 短路不启动；必须启动时用 1 个 block + kernel 早退。
- 实际启动时设 `1 ≤ blocks ≤ vector_core_num`，使用本次 launch stream 的有效配额。

Group 的 2D 编码：

```text
# host: numBlocks 对齐到 aOuter；rGroup = numBlocks / aOuter
# kernel:
aGroup = block // rGroup
rGroupIdx = block % rGroup
```

## 7 完整 Host 预处理示例

[example/reduction_dsl/host_preprocess.py](example/reduction_dsl/host_preprocess.py) 提供纯 Python 的 `plan_reduction(shape, axes, max_cores)`：

```python
plan = plan_reduction(shape=(2, 3, 4, 5, 6), axes=[1, 3], max_cores=max_cores)
# plan.normalized_axes == (1, 3)
# plan.pattern == "ARARA"
# plan.tail == "A"
# plan.template in {"Base", "Group"}
# plan.a_total == 48; plan.r_total == 15
```

示例覆盖：

- axes 归一化（`None` / 空列表 / 负数 / 重复 / 越界）
- EMPTY_A / EMPTY_R 短路
- 去 1 轴、合轴、补 leading A、补 R 增广
- pattern / tail 推导
- 模板选择与 Base launch 参数
- 非 2 幂/非对齐 shape 的规划输出

示例边界：它是 Host 规划的**结构示意**，不包含 UB 预算反解与完整 Group 切分；生产实现必须按 [../../generic/splitting.md](../../generic/splitting.md) 计算 `aOuter/rOuter/aUbFactor/rUbFactor`。

## 8 检查清单

- [ ] axes 归一化顺序与通用层一致，shape 推导与 tiling 复用同一结果
- [ ] EMPTY_A / EMPTY_R 在合轴之前判定，优先级正确
- [ ] 四步合轴顺序不可换；纯 A 且 A>1 走 ARA
- [ ] 模板判定使用 UB 切分后的 `aOuter/rOuter`，不是原始元素总数
- [ ] Buffer 形状静态；block 数 ≥ 1；EMPTY_A 短路
- [ ] Host 不调用设备计算 API；输出/workspace 用 `torch.empty`
