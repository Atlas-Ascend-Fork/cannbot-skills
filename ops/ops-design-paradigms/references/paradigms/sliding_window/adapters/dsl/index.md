<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
You may refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# SlidingWindow 范式 CANNBotDSL 语言适配层

> **层级**：CANNBotDSL 语言适配层（adapters/dsl/）。语言中立的算法与模型见 [../../generic/index.md](../../generic/index.md)；范式入口与语言路由见 [../../patterns.md](../../patterns.md)。
>
> 本适配层基于 **CANNBotDSL SIMT 编程模型**（`vf(mode="simt")`，整数规则窗口聚合与反向梯度路由的标准选择）。权威依据：cannbot-dsl 仓（开源：https://gitcode.com/cann/cannbot-dsl ，docs/zh/guide/ 与 samples/，DSL 0.8.0，Ascend 950PR/950DT）。

## 1 定位

本目录承载 SlidingWindow 范式中**强耦合 CANNBotDSL（下文简称 DSL）**的知识：入口与编译组织、窗口枚举与 argmax 双输出落地、能力真值与陷阱。开发语言为 `dsl` 时，与通用知识层组合消费：

```text
通用算法/模型（generic/）× DSL 实现细节（本目录）→ DSL 设计与代码产出
```

DSL 与 AscendC 适配层的范式级差异（详见各叶子文档）：

| 差异 | DSL 形态 | 影响 |
|------|---------|------|
| 无 TilingData/TilingKey 载体 | 窗口参数与维度经 **params Tensor（GM int64 数组）+ 手工 ABI** 传递；布局（NCHW/NHWC）与索引 dtype 档等场景分派 = host 侧路径选择 + 独立编译实例（或 `cb.const_expr` 编译期分支） | [kernel-entrance.md](kernel-entrance.md) §1/§3 |
| 同 stream 顺序 launch 天然有序 | 反向分支 C 零初始化 + 原子散射拆两次 launch（stream 排序免栅栏）；AscendC 侧「SyncAll + SetScheduleMode(1) 成对」检查在 DSL 两段 launch 形态下不存在对应物 | [kernel-entrance.md](kernel-entrance.md) §4 |
| 无 `UintDiv` 快除函数族 | 坐标分解与反窗口端点用 `//` / `%` 直接表达；生成开销未登记，热点场景（反向 inSize 大）实测或 params Tensor 手工 magic/shift | [window-ops.md](window-ops.md) §1/§4 |
| `simt.fmax` 是 **NaN 抑制**语义 | 仅一个输入为 NaN 时返回另一个输入——与本范式 max 族「NaN 优先传播」契约（[../../generic/window-math.md](../../generic/window-math.md) §3）**冲突，禁用**；NaN 优先须走 `(val > acc) or simt.isnan(val)` 比较链（运行期等价性待验证） | [window-ops.md](window-ops.md) §3；[capability-mapping.md](capability-mapping.md) §3 V1 |
| 设备控制流硬约束 | 不能 `break`/`continue`/`return`/`raise`；空窗短路靠空区间循环零迭代表达；dilation 负起点 `while` 推进可用（运行期 while 属支持形态），上机形态待验证 | [pitfalls.md](pitfalls.md) §2.2；[capability-mapping.md](capability-mapping.md) §3 V3 |
| 构图期 host 不能读运行期 GM 值 | 本范式窗口参数均为 host 已知标量（无值依赖摩擦）；反向 mask / orig_input 等值依赖张量 kernel 内运行期直读是正解 | [kernel-entrance.md](kernel-entrance.md) §5 |

**硬规则：DSL 路由下，AscendC 的实测数值与做法不得搬用。** cannbot-dsl 仓查不到的量按 [capability-mapping.md](capability-mapping.md) §3 登记「待验证 + 验证义务」，严禁回退到 AscendC 侧数值充数。已核定的四处差异逐条点名（出处均为 cannbot-dsl 仓 `文件:行号`，HEAD 6114d920）：

1. **线程上限 1024（非 AscendC 侧 2048）**：纯 SIMT 启动每块 1~1024 线程。精确口径：`thread_num` 可填 2048，但**按 1024 启动**。出处：`docs/zh/guide/programming/model/simt-architecture.md:70`、`docs/zh/guide/programming/model/simt-programming.md:113`、`samples/vector/gather_v2/gather_v2.py:66`（`PURE_SIMT_THREAD_CAP = 1024`）、`samples/vector/gather_v2/README.md:30`。两条限定：① 档位建议从 32 的整数倍开始选择，再通过性能分析比较（`simt-architecture.md:70`）；② 个别 API 另有更紧限制（如 `docs/zh/api/simt/math/special/jn.md:35`、`yn.md:36`「每个逻辑块的线程数不超过 256」）→ 须逐 API 核定，不得把 1024 当成所有 API 的上限。
2. **入参形态走 params Tensor（非「≤28 标量直接入参」）**：窗口参数与维度经 **params Tensor（GM int64 数组，手工 ABI）**运行期传递，编译期配置走 `cb.Constexpr`（见 [kernel-entrance.md](kernel-entrance.md) §1/§3）。先例：`samples/vector/scatter_elements/scatter_elements.py:70`（槽位数常量）、`:335-337`（kernel 侧 `params[...]` 直读）、`:1358-1361`（host 侧打包 torch int64 张量）。
3. **空输出 `totalOut=0` 不 launch，且设备代码不得 `return`**：host 侧直接不发起（`dim3(0)` 非法——`dim3` 各维须为正，`docs/zh/guide/programming/model/simt-programming.md:87`；空输入不 launch 先例 `samples/vector/scatter_elements/scatter_elements.py:1942`）；设备侧不能通过 `break`/`continue`/`return`/`raise` 提前退出运行时控制流——结束条件写入循环范围或条件，返回结果写在函数体最外层（`docs/zh/guide/programming/compilation/staging.md:72`、`:107`）。AscendC「下限 1 核短路 + kernel 内 return」在 DSL 侧无对应物，空窗一律用空区间循环零迭代表达。
4. **核数取 `vector_core_num`（非 `GetCoreNumAiv()`）**：核数必须来自设备属性查询、**必须带可用性守卫**、严禁写死。两种合法调用形态并存（写的是契约，不限定单一形态）：**(i) torch_npu 形态**——`torch.npu.get_device_properties(idx)` → `getattr(properties, "vector_core_num", 0)`，带 `available <= 0 → 1` 兜底与 `device_index is None → torch.npu.current_device()` 解析（`samples/vector/scatter_elements/scatter_elements.py:300-308`）；**(ii) 平台对象形态**——`get_platform_info(stream=stream).vector_core_num`，带 `available` 守卫（`samples/vector/add/add.py:150`、`samples/vector/cross_entropy/cross_entropy.py:341`、`samples/mc2/moonep/moonep_context.py:94-95`；字段定义与守卫见 `docs/zh/api/utils/platform/get-platform-info.md:38`/`:40`/`:42`）。

## 2 能力映射

本语言对通用层能力谓词的真值见 [capability-mapping.md](capability-mapping.md)。通用层算法中引用的谓词（−Inf 哨兵、NaN 传播、直除/快除、线程上限、原子能力等）一律以该文件填值为准。

## 3 阅读路径

| 任务阶段 | 入口 | 内容 |
|------|------|------|
| Kernel 入口与编译 | [kernel-entrance.md](kernel-entrance.md) | `@kernel`/`@host` 结构、params Tensor ABI、`cb.compile`+`lru_cache`、launch 几何、正向单段 vs 反向两段 launch、值依赖处理 |
| 窗口枚举与聚合 | [window-ops.md](window-ops.md)（本范式专有文档） | grid-stride 坐标分解、窗口边界与 dilation 负起点推进、max 聚合与 argmax 双输出、反向三分支的 DSL 表达 |
| 陷阱与定位 | [pitfalls.md](pitfalls.md) | `simt.fmax` NaN 抑制、设备控制流硬约束、launch 形态、Constexpr 爆炸、UB 预算等错题集 |

## 4 基准样例（cannbot-dsl 仓实测）

本适配层结论蒸馏自以下 cannbot-dsl 样例（路径相对仓根 `samples/`），编码前可对照源码组织方式：

| 样例 | 关键特征 |
|------|---------|
| vector/scatter_elements ★ | 纯 SIMT 数据面、params Tensor ABI（torch int64 数组）、多路径 host 分派、`cb.simt.atomic_add(ptr, value)`、初始化 + 散射两段 launch、`cb.compile`+`lru_cache` 编译实例管理——本范式反向分支 C 与 launch/编译组织的直接先例 |
| vector/gather_v2 | 索引驱动离散读、host 线程分档（thread_num 32~1024 档位）——反向 mask 命中检查段的对照 |
| conv（跨范式，仅对照） | 本仓 `conv/forward/adapters/dsl/`；其 capability-mapping §3.1/§5 G1 记录了 `cannbotdsl.ops.conv` 专用高层接口的**实测数值缺陷**（N 方向尾块 NaN/maxdiff）——「避开未经验证的高层专用接口、走底层接口」的先例，本范式示例只用底层 SIMT 标量接口 |

★ = 新算子接入前必读对照（SIMT 数据面完整先例）。SIMT 标量数学与比较 API（`simt.floor` / `simt.fma` / `simt.fmin` / `simt.fmax` / `simt.isnan` / `simt.isfinite` / `simt.cast` / `simt.bitcast`）见 cannbot-dsl 仓 `docs/zh/api/simt/math/`（arithmetic / rounding / comparison 子目录）与 `docs/zh/api/simt/conversion/`。

**内嵌样例**：与 AscendC 侧同算子对齐的 DSL 结构草稿见 [example/max_pool_with_argmax_simt_draft/](example/max_pool_with_argmax_simt_draft/)（**DRAFT 未验证**——正向 max 聚合 + argmax 双输出骨架：grid-stride 坐标分解、dilation 负起点 while 推进、−Inf 哨兵、NaN 优先比较链；语义契约对照 [../ascendc/example/max_pool_with_argmax_simt_package/](../ascendc/example/max_pool_with_argmax_simt_package/)，golden 口径对齐其 `tests/assets/golden.py`，实现载体按语言）。cannbot-dsl 仓当前没有池化类算子样例，草稿填补「从文档到首例」之间的结构空白。**反向 grad 本轮只有文档、无内嵌示例代码**（DSL 表达见 [kernel-entrance.md](kernel-entrance.md) §4 与 [window-ops.md](window-ops.md) §4）。

## 5 公共知识依赖

| 主题 | 位置 |
|------|------|
| 值依赖处理 | [../../../common/value-depend-process.md](../../../common/value-depend-process.md)（DSL 差异见 kernel-entrance §5） |
| 同步与一致性 | [../../../common/sync-and-consistency.md](../../../common/sync-and-consistency.md)（DSL 差异见 kernel-entrance §4） |

## 6 消费规则

1. 语言路由命中本适配层后，**只读本适配层 + 通用层**，不加载 ascendc 适配层、不参考其 API 与代码模板
2. 单个子问题最多展开 5 个叶子文档；仍未闭环则拆分子问题
3. 能力谓词以 [capability-mapping.md](capability-mapping.md) 为真值；标注「待验证」的项（NaN 优先比较链、−Inf 哨兵表示、while 推进、除法开销、寄存器分档）作为假设输出并附验证义务
4. 编码前对照 §4 基准样例核实 API 用法；样例的具体参数（线程数、核数）须按当前算子规格重新核定
5. DSL 权威资料：cannbot-dsl 仓（开源：https://gitcode.com/cann/cannbot-dsl ）docs/zh/guide/（编程模型）与 docs/zh/api/（API 详情）；引用接口时以目标版本 API 文档为准
6. 工作流要求产出以 AscendC 产物命名的形状文档（TilingKey / TilingData / HostTiling / Interface / Kernel）时，文件名与章节骨架从工作流，**内容载体按 §7 映射表以 DSL 对等物填写**；AscendC 实测数值与做法一律不得搬用（§1 硬规则）

## 7 工作流产物名映射（AscendC 形状文档的 DSL 填写口径）

部分算子开发 workflows 会要求产出以 AscendC 产物命名的设计文档。DSL 路由下逐行对等关系如下（素材：[kernel-entrance.md](kernel-entrance.md) §1 三层结构映射表）：

| AscendC 形状文档 | DSL 对等物（内容载体） | 依据 |
|--------------|---------------------------|------|
| `TilingKey`（场景档划分） | host 侧 Python 路径选择 + 每路径独立编译实例（NCHW/NHWC、int32/int64 索引档、正向/反向分支各一实例），或 `cb.const_expr(...)` 编译期分支；档维度 =「影响代码生成的量」进 `cb.compile`+`lru_cache` 缓存键，窗口数值参数不进缓存键 | [kernel-entrance.md](kernel-entrance.md) §1/§3 |
| `TilingData`（host 可算标量打包） | **params Tensor（GM int64 数组，手工 ABI）**——窗口参数（k/s/pad/dilation × 轴）、输入/输出维、count；编译期配置（布局档、索引 dtype 档、路径开关）走 `cb.Constexpr` | [kernel-entrance.md](kernel-entrance.md) §1/§3；cannbot-dsl `samples/vector/scatter_elements/scatter_elements.py:70`、`:335-337`、`:1358-1361` |
| `HostTiling`（host tiling 函数） | 构图期纯 Python 逻辑（DSL host 就是 Python）：元数据校验（shape/rank/dtype、窗口参数越界）、属性归一化（SAME/VALID → 数值 pad，ceil/floor → 输出尺寸公式取整档）、输出尺寸推导、核数查询（`vector_core_num`，两种形态见 §1 硬规则第 4 条）与 launch 几何 | [kernel-entrance.md](kernel-entrance.md) §1/§5/§6 |
| `Interface`（OpDef / C++ 算子注册片段） | DSL 无 OpDef / C++ 注册对等物：公开接口 = Python 函数签名（Tensor 形参 + `cb.Constexpr[int]` 编译期配置），参数契约由实际 Python/DSL 调用确定；该文档的代码片段栏按此口径填写，不产出 C++ `OpDef` 片段 | [../../../general-methodology-dsl.md](../../../general-methodology-dsl.md)；[kernel-entrance.md](kernel-entrance.md) §2 |
| `Kernel`（C++ `__global__ __aicore__` kernel） | `@kernel` 函数 + `with cb.vf(mode="simt")` 数据面；launch 语句 `kernel[dim3(block), dim3(thread)]` 直接位于 `@host` 函数体 | [kernel-entrance.md](kernel-entrance.md) §1/§2；cannbot-dsl `samples/vector/scatter_elements/scatter_elements.py:102`（`@kernel`）、`:138-139`（`cb.simt.thread_idx()/thread_dim()`）；内嵌草稿 [example/max_pool_with_argmax_simt_draft/](example/max_pool_with_argmax_simt_draft/) |
