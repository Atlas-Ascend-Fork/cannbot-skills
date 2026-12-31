<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You should not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# Spectral 范式 CANNBotDSL 能力映射

> **层级**：CANNBotDSL（下文简称 DSL）语言适配层。对 [../../generic/capability-contract.md](../../generic/capability-contract.md) 中全部能力谓词给出 DSL 真值与 API 实体。
>
> **真值状态声明**：本表依据目标版本 CANNBotDSL 的公开 API 文档整理。**确定真值**给出可用 API 实体或明确的平台/API 约束；**待确认**项给出最小验证义务，不得当作已验证事实。
>
> **平台范围**：仅支持 Ascend 950（arch35）及之后设备；更早设备不支持。Cube:Vector 配比在生成设计/代码时从目标平台信息获取并固化；核数与片上容量在代码运行期从平台信息/容量接口查询，不写死。

## 1 谓词真值表

| 谓词 | DSL 真值 | 依据 / 验证义务 |
|------|------|------|
| `COMPLEX_LAYOUT` | **可用**：实/虚分平面（两个 Buffer/Tensor）与实虚交错 GM 输出均可表达；复数运算拆 real/imag 标量进行，布局通过 `make_layout`、切片与视图维护 | `Tensor`/`Buffer`/`make_layout`、`cb.from_tensor`/`tile_slice` 官方接口；实虚分平面与交错输出为设计约定 |
| `TRIG_GEN` | **可用**：`cb.simt.sincos(x)` 返回 `(sin, cos)`（float32），`cb.simt.sin/cos` 可用；相位先在整数域按 `(k*t) % n` 或 `(k*k) % (2n)` 归约，再转为角度 | `cannbot-dsl/docs/zh/api/simt/math/trigonometric/sincos.md`、`sin.md`、`cos.md`；`cb.simt.sincos` 返回顺序为 `(sin, cos)` |
| `NORM_FOLD` | **可用**：Host 按 norm 计算 `scale`（1、1/n、1/√n），作为 kernel 实例的编译期常量传入，或在系数生成/kernel 输出阶段乘入；R2C/C2R 的归一化位置与接口约定一致 | DSL 标量运算与常量捕获/传参；与独立 golden 对齐 |
| `CUBE_MATMUL` | **可用**：`cb.matmul` 支持 `float32` 输入/累加；GM→L1 用 `mem_copy`（ND→NZ），L1→L0A/L0B，右输入用 `b_l1.permute(1, 0)` 组织为 `(N, K)`；`matmul(init=...)` 支持累加；L0C 有效列可通过 `cb.from_tensor(acc, layout=...)` 取视图后搬出 | `matmul.md` 的 float32 组合与 `init` 语义；`mem_copy` 的 ND→NZ/NZ→NZ 搬运条款；`from_tensor` 视图约束 |
| `MATMUL_TILE` | **可用（需满足对齐/容量约束）**：可按 N、K 方向分块循环并用 `init=(k_tile == 0)` 累加；`M/N` 按 16 对齐、`K` 按 `32B/元素字节` 对齐（float32 为 8），未对齐需补齐/置零；`M/N/K` 取值 [0, 4095]；L0A/L0B/L0C/L1 容量运行时从 `get_mem_size` 查询，tile 按运行时容量与接口约束推导 | `matmul.md` 的通用/内存使用约束；`matrix-memory.md` 分形布局；`get_mem_size` 查询接口 |
| `SIMT_VF` | **可用**：`cb.vf(mode="simt", thread=N)` 启动 SIMT 区域；`cb.simt.thread_idx()`、`cb.simt.syncthreads()`、`cb.simt.thread_dim()`/`block_idx()`/`grid_dim()` 可用；`@cb.jit` 方法可复用阶段逻辑，`cb.range_constexpr` 展开编译期循环；混合 kernel 的 block 号在 `vf` 外用 `get_block_idx()` 取得 | `simt-programming.md`、`simt-cooperation.md`、`cb.jit`/`range_constexpr` 设计用法；阶段内跨线程依赖须用 `syncthreads()` |
| `THREAD_MAX` | **纯 SIMT 可用范围确认；混合 VF 上限待运行时核定**：纯 SIMT 文档约束每块线程 1..1024；混合 SIMT 区域由 `vf(mode="simt", thread=N)` 指定，实际上限按目标编译环境与 launch 几何核定（运行时项） | 官方 SIMT 编程文档（纯 SIMT 1..1024）；混合 VF 上限保留验证义务，不把 256 当作平台上限 |
| `CORE_NUM` | **可用（代码运行期查询）**：通过 `get_platform_info()` 的 `core_num`（以及 `cube_core_num` / `vector_core_num`）获取可用核数；区分逻辑任务组、Cube 核与 Vector 核，不写死 | `get-platform-info.md` |
| `CUBE_VECTOR_RATIO` | **生成期平台事实**：生成设计/代码时从目标平台信息（如 `get_platform_info()` 的 `cube_core_num` / `vector_core_num` 或目标平台资料）获取实际配比并固化（如 1:1 或 1:2）；不得假设固定 1:2；示例可明确以 950 1:2 为目标 | `get-platform-info.md`；设计记录平台来源与目标版本 |
| `UB_BUDGET` | **可用（运行时查询）**：`Buffer(MemLoc.UB, dtype, make_layout(shape))` 分配静态 shape 片上缓冲区；UB 容量从 `get_mem_size("ub")` 运行时查询，可用预算再扣除混合 SIMT 的数据缓存/诊断等运行资源；不写死容量数值 | `Buffer`/`get_mem_size` 官方接口与 `simt-memory.md`；验证义务：实际可用预算与多 Buffer 总占用按目标程序或平台核对 |
| `L0AB_BUDGET` | **可用（运行时查询）**：L0A/L0B/L0C 容量运行时从 `get_mem_size("l0a"/"l0b"/"l0c")` 查询；tile 元素数 × dtype 字节数（含分形补齐）不得超过对应容量；不足时缩小 tile 或分块 | `get_mem_size` 查询接口；`matmul.md` 内存使用约束；`matrix-memory.md` 分形格式 |
| `L1_BUDGET` | **可用（运行时查询）**：L1 容量运行时从 `get_mem_size("l1")` 查询，不写死；GM→L1 的 A/B 块及分形补齐须不超过 L1 容量；不足时增加 L1 分块轮次 | `get_mem_size` 查询接口；`matrix-memory.md` 与 `matrix-data-movement.md` |
| `GM_WORKSPACE` | **可用**：Host 用 `torch.empty` 分配输出、workspace/plan Tensor 并作为 GM Tensor 传给 `@kernel`；kernel 直接读写或经 `mem_copy` 搬运；plan、临时区、输出区可分离规划；不得在入口用 torch 设备算子补算公开结果 | `torch-interop.md` 的输出/工作空间准备原则；生产代码规范关于禁止设备补算的约束 |
| `SYNC_ALL` | **可用**：`global_sync_all(flag_ids=...)` 可表达全核同步；本范式优先采用不需要跨核发布的方案：plan 由同 stream 前序 kernel 生成，或每 block 独立生成所需 plan 子集 | 官方同步接口条款；验证义务：若方案使用全核同步，核对参与核集合、驻留前提和版本约束 |
| `CROSS_CORE_SYNC` | **可用**：`BlockSync.arrive/wait`、`vec_sync_notify/wait`、`cube_sync_notify/wait`、`vec_pipe_barrier`/`cube_pipe_barrier` 等可表达跨核/块内同步；本范式不强制跨核发布：Bluestein 的 `ctBeta` 可每 block 独立生成，或由前序 kernel 同 stream 生成 | 官方同步章节；若采用跨核发布，核对参与集、配对与目标版本接口 |
| `MTE_COPY` | **可用**：`cb.mem_copy` 支持 GM↔UB、GM→L1（ND→NZ）、L1→L0A/L0B、L0C→GM，以及 `copy_options`；切片、视图和 `tile_slice` 决定搬运有效范围 | `mem-copy.md`、`matrix-data-movement.md`、`tile-and-copy.md`；搬运两端 shape/布局/对齐须满足约束 |
| `NONALIGNED_COPY` | **可用（组合实现）**：用显式切片/`tile_slice`、`pad` 视图与 `mem_copy` 的 shape/stride 推导表达尾块、非对齐范围；搬运两端形状、对齐与有效范围须一致 | `tile-and-copy.md`、`multidimensional-layout.md`、`mem-copy.md`；验证义务：尾块有效范围与结果核对 |
| `DEINTERLEAVE` | **可用**：`cbd.reg.vdeinterleave` / `vinterleave`（SIMD VF 内）提供数据解交织/交织；也可用实虚分平面 Buffer/双 Buffer 与逐元素操作实现 | `vdeinterleave.md`、`vinterleave.md`、`vload-deinterleave.md`、`vstore-interleave.md`；实虚分平面为设计约定 |
| `WINDOW_FRAME` | **可用（组合实现）**：无专用 STFT/窗原语；用视图/切片 + `mem_copy` + SIMT 逐元素操作实现分帧、窗居中补零与窗预乘；窗长不足 `nfft` 的居中补零、步长与预乘位置由设计约定 | `tile-and-copy.md`、`multidimensional-layout.md` 与 SIMT API；STFT 实现时验证非整窗、补零、hop 边界与多帧布局 |
| `PLAN_GEN` | **可用**：设备侧在 `cb.vf(mode="simt")` 内用 `cb.simt.sincos` 生成 DFT 矩阵、twiddle、chirp（alpha/conjBeta/ctBeta 等）；可在主 kernel 内生成（如每 block 独立生成），也可用独立 SIMT kernel 生成到 GM plan；相位与布局由设计确定 | `simt` 三角函数与 `Buffer`/GM 访问；验证义务：plan 尺寸、对齐、相位归约与消费端索引一致 |
| `DOUBLE_BUFFER` | **可用**：可用多 Buffer（如 A/B 两套 UB 缓冲）手动切换，或使用 `RingBuffer`（`next_write()`/`next_read()`/`depth`）做多槽位流水；深度按容量与在途数据依赖核定，不固定取值 | `ring-buffer.md`、`ring-buffer/overview.md` 官方接口；本范式的 CT/Bluestein 阶段交替可用双 Buffer 表达 |

## 2 通用术语 → DSL 实体对照

| 通用层术语 | DSL 实体 |
|------|------|
| 片上临时区 / 双缓冲 | `Buffer(MemLoc.UB, dtype, make_layout(shape))`；多阶段复用建立多 Buffer，跨阶段多槽交接可用 `RingBuffer` |
| 片上矩阵乘缓存 | `Buffer(MemLoc.L1/L0A/L0B/L0C, ...)`；GM→L1→L0 由 `mem_copy` 搬运，`cb.matmul` 完成乘加 |
| 设备侧 kernel | `@cb.kernel`（类或函数）与 `@cb.jit` 阶段方法；`@cb.host` 为 Host launcher |
| Host 侧调度 | 公开 Python 入口 + `@cb.host` launcher；`cb.compile` + `TensorSpec` 生成并缓存可调用程序 |
| 运行期元数据 | params Tensor（GM 数组）或 kernel 实例属性/常量；编译期配置用 `Constexpr`/Python 常量捕获 |
| 搬入/搬出/布局转换 | `cb.mem_copy`（GM↔UB、GM→L1 ND→NZ、L1→L0、L0C→GM）与 `copy_options` |
| 有效范围/尾块视图 | `tile_slice`、显式切片、`cb.from_tensor(tensor, layout=...)` |
| 线程并行 | `cb.vf(mode="simt", thread=N)` + `cb.simt.thread_idx()`/`thread_dim()`；跨线程依赖用 `cb.simt.syncthreads()` |
| 核间/核号 | `get_block_idx()`（混合 kernel 在 `vf` 外使用）、`cb.simt.block_idx()`/`grid_dim()`（纯 SIMT）；平台核数/容量经平台信息接口查询 |
| 三角/系数生成 | `cb.simt.sincos` / `cb.simt.sin` / `cb.simt.cos`；相位整数模归约后转 `float32` |
| 矩阵乘 | `cb.matmul(acc, lhs, rhs, init=...)`；L0B 右操作数按 `(N, K)` 组织（可用 `permute(1,0)`） |
| 同步原语 | `cb.simt.syncthreads()`（块内）；`global_sync_all`、`BlockSync.arrive/wait`、`vec_sync_notify/wait`、`cube_sync_notify/wait`、`vec_pipe_barrier`/`cube_pipe_barrier` 按目标版本与参与集使用 |

## 3 待确认项的使用与收敛规则

1. **产出声明**：引用任一“待确认”谓词支撑的设计必须显式标注“该结论依赖待确认假设”，写出验证义务（目标版本 API、目标设备、目标 shape）。
2. **禁止虚假确定**：不得把“接口类别存在”或单一 shape 的可用性写成“所有场景已验证”；混合 VF 线程上限、混合 SIMT 可用 UB 预算、跨核同步的参与集/行为等须按目标程序或目标版本运行时核定。
3. **真值收敛**：取得目标 DSL 权威资料或目标设备验证结果后逐项替换“待确认”；某谓词长期无法填值时，回到通用层抽象修订而非编造 API。
4. **替代方案**：
   - `SYNC_ALL`/`CROSS_CORE_SYNC` 不便使用时：plan 由同 stream 前序 kernel 生成，或每 block 独立生成所需 plan 子集；
   - `DEINTERLEAVE` 无专用原语/不适用时：用实/虚分平面两个 Buffer 与逐元素操作；
   - `WINDOW_FRAME` 通用实现：用视图/切片 + `mem_copy` + SIMT 逐元素组合实现并补充边界验证；
   - `NONALIGNED_COPY` 受限时：将长度/列数补齐到对齐边界，输出按有效范围搬出。

## 4 关键语言级附加约束

1. **设备计算归属**：规格/设计规定在设备上完成的变换、系数生成、重排、复数乘、归一化与输出组织必须在 DSL kernel 内完成；禁止在公开入口、Host launcher 或其可达辅助函数中用 torch 设备小算子补算公开结果。Host 仅做元数据校验、输出/workspace 分配、零拷贝视图和 kernel 启动。
2. **静态 shape 与有效范围**：`Buffer`/`TensorSpec` 的形状按编译期确定；动态长度用 params Tensor/Constexpr 传入并配合切片、`tile_slice`、`from_tensor` 使用有效范围，Tail 之外不读写。
3. **切片规则**：Tensor 全开放 `:` 切片不受支持，需给出显式起止或使用 `None`/`tile_slice`；L0C 取有效列/行时用 `from_tensor` 缩小布局视图，再 `mem_copy` 到 GM。
4. **同步规则**：`cb.simt.syncthreads()` 必须由同一 block 内所有线程到达，不得放在仅部分线程进入的分支或不同循环次数路径；阶段间 GM/片上读写依赖由 Buffer 访问和显式同步共同保证。
5. **SIMT 数值规则**：`cb.simt.sincos` 返回 `(sin, cos)`；大相位先在整数域取模 `(k*t)%n` 或 `(k*k)%(2n)` 再转角度；累加精度与 Kahan/直接累加按设计选择，保证与独立 golden 一致。
6. **矩阵乘对齐**：`cb.matmul` 的 `M/N` 按 16、`K` 按 `32B/元素字节` 对齐，未对齐需补零/补齐；tile 需满足 L0A/L0B/L0C 与 L1 容量；输出只搬有效列/行。
7. **编译实例与缓存**：路径、shape、batch、norm、线程/核配置变化时编译实例变化；用 `cb.compile` + `TensorSpec` 缓存程序对象，缓存键覆盖影响代码生成的参数，避免在 kernel 内做运行期算法分支。
8. **plan 生成**：设备侧系数用 SIMT 三角函数生成；先约定 plan 布局、对齐、有效范围和消费端索引；优先采用每 block 独立生成或同 stream 前序 kernel，避免未确认的跨核发布。
9. **无 example 约定**：本适配层不携带 example 目录或示例包；设计所需 API 细节按调用方提供的目标版本资料与能力映射核实。
10. **平台事实获取口径**：`CUBE_VECTOR_RATIO` 在生成设计/代码时从目标平台信息获取并固化；`CORE_NUM`、UB/L0/L1 容量在代码运行期通过 `get_platform_info()` / `get_mem_size()` 查询；均不写死；核映射与 tile/预算按实际值推导。
