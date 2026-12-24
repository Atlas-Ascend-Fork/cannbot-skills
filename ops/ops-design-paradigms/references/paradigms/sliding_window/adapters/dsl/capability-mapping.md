<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
You may refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# SlidingWindow 范式 CANNBotDSL 能力映射

> 通用层 [capability-contract.md](../../generic/capability-contract.md) 谓词在 CANNBotDSL（下文简称 DSL，0.8.0，Ascend 950PR/950DT / NPU ARCH 3510 口径）下的真值。其他 SoC 须重新核实，禁止外推。
>
> 依据：cannbot-dsl 仓 `docs/zh/api/simt/math/`（arithmetic/fmax·fmin·fma、rounding/floor、comparison/isnan·isfinite·gt）、`docs/zh/api/simt/conversion/`（cast / bitcast）、`docs/zh/api/simt/atomic/atomic-add.md`、`docs/zh/guide/`（compute / compilation/staging（控制流，原 control-flow） / limitations / synchronization / hardware-model）与 `samples/vector/scatter_elements`。SIMT 需 CANN ≥ 9.2.0（cannbot-dsl 仓配套 9.2.1）。

## 1 真值表

| 谓词 | 真值（DSL 0.8.0 / 3510） | 依据 |
|------|---------------------------|------|
| `CAP_SIMT_GM_DIRECT` | ✅ `vf(mode="simt")` 内 Tensor 下标读写直访 GM 离散地址；每个线程独立计算地址、可走不同控制流——窗口元素离散读（dilation 跨行）与正向逐位直写成立 | scatter_elements 全部 SIMT kernel；simt-programming.md:22「根据线程编号定位数据」；simt-architecture.md:24「数据访问路径」 |
| `CAP_FP_NEG_INF` | ✅（表示法**待验证**，§3 V2）−Inf 哨兵候选表示：`simt.bitcast(dtypes.uint32(0xFF800000), dtype=dtypes.float32)` 位模式路线——bitcast 同位宽（32 位行 uint32↔float32）重解释已文档化，且**不接受裸 Python 数值字面量**（须先构造成类型化标量） | conversion/bitcast.md「功能说明/约束说明」；AscendC 侧 `F32_NEG_INF = 0xff800000` 同款位模式（[../ascendc/capability-mapping.md](../ascendc/capability-mapping.md) §1） |
| `CAP_FP_MAX_NAN` | **待验证**（§3 V1）——`simt.isnan(x)`（fp16/bf16/fp32 → bool）已文档化，NaN 优先比较链 `(val > acc) or simt.isnan(val)` 语法可表达（设备侧 `and`/`or` 属支持的控制流语法）；但 **`simt.fmax` 不可用**：仅一个输入为 NaN 时返回另一个输入（NaN 抑制），与通用层 NaN 优先传播契约冲突。比较链的运行期行为（`or` 求值、NaN `>` 比较恒 false）未上机实测 | comparison/isnan.md；arithmetic/fmax.md「返回值说明」NaN 表；staging.md:14「条件判断」行（`and`/`or`/`not` 及比较运算受支持）；window-math §3 契约 |
| `CAP_INT_DIV_COST` | **待验证**（§3 V4）——`//` 与 `%` 直接表达（scatter_elements 坐标分解先例）；生成路径的除法开销未登记。快除替代：host 预计算 magic/shift 入 params Tensor 手工乘移（无 `UintDiv` 对等函数族） | scatter_elements `_scatter_direct_add_simt` 分解段；同 Interpolation DSL 登记 |
| `CAP_SIMT_ATOMIC_ADD_DTYPE_SET` | 标量 `cb.simt.atomic_add(tensor.ptr(off), value)`：`{int32, uint32, float32, float16, bfloat16}`（UB+GM）、`{int64, uint64}`（仅 GM）；fp16/bf16 返回值不准确勿用；双分量 `float16x2/bfloat16x2` 走 `vatomic_add`；批量 `mem_copy(dst_gm, src_ub, options=copy_options(atomic="add"))` 另轨。**口径差异提示**：Interpolation/Sparse 适配层登记为「无 fp16/bf16」，本表以 cannbot-dsl `atomic-add.md` 主源为准，跨范式口径统一留待仓维护 | atomic/atomic-add.md「参数说明/约束说明」；scatter_elements:639 `output.ptr(off)` 用法先例 |
| `CAP_SYNC_ALL` | ✅ `global_sync_all()`（模式 2→0→0→2 四次同步，代价高，禁入内层循环；内部占用 flag id 0/1/2，与手写 block 同步协议共存时须避开或 `flag_ids=` 显式指定） | synchronization.md「核间同步」 |
| `CAP_SYNC_SCHEDULE_MODE` | ✅（语义变化）DSL 无 `SetScheduleMode` 概念：替代惯用法是同 stream 顺序 launch 两次 kernel（stream 排序天然有序，免栅栏）——反向分支 C 零初始化 + 散射的标准形态；AscendC「漏配 SetScheduleMode(1)」事故在 DSL 两段 launch 形态下无对应物 | synchronization.md；scatter_elements `_launch_scatter_direct_add`（同 `@host` 内 `_copy_simt` → `_scatter_direct_add_simt` 两段顺序 launch） |
| `CAP_SIMT_THREAD_MAX` | 1024（纯 SIMT：`kernel[dim3(block), dim3(thread)]`，`thread.x*y*z ∈ [1,1024]`）；block 上限 65535；混合 SIMD+SIMT：`vf(mode="simt", thread=N)` 由 VF 参数定。gather_v2 公开入口的 thread_num 档位 32~1024（可填 2048，但按 1024 启动）；**个别 API 另有更紧限制**（如 `math/special/jn.md:35`、`yn.md:36`「每个逻辑块的线程数不超过 256」）→ 须逐 API 核定，不得把 1024 当成所有 API 的上限。档位建议从 32 的整数倍起选，再通过性能分析比较 | 上限 1024：`model/simt-architecture.md:70`、`model/simt-programming.md:113`、`samples/vector/gather_v2/gather_v2.py:66`（`PURE_SIMT_THREAD_CAP = 1024`）、`samples/vector/gather_v2/README.md:30`；32 倍数起评：`simt-architecture.md:70`；block 65535：scatter_elements `MAX_CORE_NUM = 65535`；启动规则：`model/simt-programming.md:61`（纯 SIMT）/`:115`（混合） |
| `CAP_STACK_PER_THREAD` | **待验证**（§3 V5）——SIMT 寄存器文件总容量固定，线程数翻倍、每线程寄存器减半；窗口循环局部变量（坐标 + maxval/maxidx + 边界约 8~10 个 int64/fp32 标量）的寄存器压力未量化。验证义务：首例按 256 档起评实测 | simt-architecture.md:60「线程数与资源占用」（寄存器溢出 Register Spilling 与权衡表）；simt-memory.md:121「寄存器与栈空间」（:135「栈空间与资源压力」） |
| `CAP_VF_PARAM_MAX` | 无硬上限文档化——kernel 形参自由（Tensor + `cb.Constexpr[int]`）；窗口参数（k/s/pad/dilation × 2 轴 + 维度，≈ 14 标量）走 **params Tensor（GM int64 数组，手工 ABI）**，与 AscendC「≤28 标量直接入参」形态不同；`Constexpr` 个数放大编译变体数 | scatter_elements params ABI 先例（`DEVICE_PARAM_COUNT` int64 数组）；jit-arguments.md（参数规格与形状）；Constexpr 编译期常量参数见 compilation/type-system.md:47-86 |
| `CAP_UB_HYBRID_SIZE` | SIMD 口径 248 KB（`get_mem_size("ub")`=253952，不要再减顶部预留）；开 SIMT 后按 **216 KB** 口径（SIMT Data Cache 划走 ~32 KB，不反映在 `get_mem_size` 里，要自己留；新文档明示 216KiB 非所有配置的固定可用值，混合编程须计入合计占用） | appendix/hardware-specifications.md:67（256KiB 物理 / 253952 字节）与 :81（SIMT 从 UB 划出 Data Cache，216KiB 非固定可用值）；advanced/onchip-memory.md:12；model/simt-memory.md:105-119「UB空间与容量规划」 |

## 2 派生事实

- **launch 形态二选一且编译器校验**：纯 SIMT `kernel[dim3(block), dim3(thread)]`（device 侧禁写死 `vf(mode="simt", thread=N)`）；混合 `kernel[block_count]`（thread 在 VF 参数）。混用即编译失败；launch 语句必须直接位于 `@host` 函数体（`@jit` 内 launch 不支持）
- **线程分档映射**：AscendC 实测档（正向 256 / 反向 1024 / 分支 C 散射 512，[../ascendc/capability-mapping.md](../ascendc/capability-mapping.md) §2）在 DSL 无实测对应——按同档起评、首例实测复核；正反向不同档仍是预期形态
- **坐标分解的整除/取模**：`//` 与 `%` 直接表达；反向（inSize 大、THREAD 高档）是热点候选，必要时 host 预计算 magic/shift 入 params Tensor 手工快除（AscendC 反向 UintDiv 8 参数表的 DSL 对等物）
- **场景分派**：NCHW/NHWC 布局、argmax 索引 int32/int64 档 = host 侧 Python 路径选择（各自独立编译实例）或 `cb.const_expr(...)` 编译期分支——对齐 AscendC TilingKey 编码维度的 DSL 对等物；shape/窗口参数**不进** Constexpr（走 params Tensor，同 shape 档位复用编译实例）
- **−Inf 哨兵 + 混合精度**：fp16/bf16 输入经 `simt.cast` 升 fp32 比较域（与 fp32 −Inf 哨兵同域），出口按输出 dtype 落型；空窗输出 −Inf 直写（不转 0）、mask 初值口径与 golden 一致（[window-ops.md](window-ops.md) §3）
- **原子 dtype 双轨**（反向分支 C）：离散点加 `cb.simt.atomic_add(tensor.ptr(off), value)`；fp16/bf16 输出域文档已支持但返回值不准确，保守路线升 fp32 原子或批量 `mem_copy(dst_gm, src_ub, options=copy_options(atomic="add"))` 轨；浮点原子累加顺序非确定（scatter_elements README：float32 原子加法求和顺序可与 CPU 顺序参考不同）→ 对拍走容差口径（[../../generic/verification.md](../../generic/verification.md) §1 分支 C 行）
- **设备控制流硬约束**：`if/for/while` 运行期条件均属设备支持形态，但不能 `break/continue/return/raise`（staging.md:72 `while` 行 / `:107`「提前结束处理」行）、循环变量不能直接带出循环、设备循环体内禁推导式/lambda/嵌套函数——空窗「短路 return」直觉不合法，用空区间 `range(start, end, step)`（start ≥ end）零迭代表达

## 3 待验证项

| # | 项 | 验证义务 |
|---|----|---------|
| V1 | **NaN 优先策略在比较链下的等价性**：`simt.fmax` 已证 NaN 抑制（不可用）；`(val > acc) or simt.isnan(val)` 比较链的运行期行为（`or` 求值次序、NaN 参与 `>` 恒 false 是否如 IEEE 预期、winner 同步更新）未上机实测 | 首例以 NaN 埋点用例（[../../generic/verification.md](../../generic/verification.md) §3「NaN 传播」行：`(1,1,5,5) k(2,2) s(2,2) p(0,0) d(1,1)`）与 golden 对拍：NaN 恒成 winner 且 mask 指向 NaN 位；未判定前禁写 `simt.fmax` 单调用形态 |
| V2 | **−Inf 哨兵表示与 half→fp32 升位口径**：`bitcast(uint32(0xFF800000) → float32)` 的字面量构造能否过 tracer（bitcast 不接受裸 Python 字面量，类型化标量构造 `dtypes.uint32(...)` 的运行期行为未实测）；`simt.cast` fp16→fp32 对 ±Inf/NaN 的保持性未实测；出口 `y[i] = maxval` 按输出 dtype 的隐式 cast 路径未核对 | 首例以空窗用例（verification.md §3「空窗」行：`(1,1,2,2) k(2,2) s(1,1) p(1,1) d(3,3)`，−Inf 直写与 golden 逐位一致）+ fp16 输入含 Inf/NaN 样本对拍；必要时改走 host 侧哨兵张量或 `dtypes.float32` 常量路线并回写本表 |
| V3 | **dilation 负起点窗口枚举边界**：`while hstart < 0: hstart += dh` 的设备运行期 while 形态（推进变量定义在循环外、循环内修改、循环后消费）文档属支持写法（staging.md:106「循环后保留迭代中的值」行——「在循环前初始化另一个变量，在循环中更新它」同款结构；运行期 while 见 :72），但本范式组合（while 嵌在 grid-stride for 内、边界来自 params Tensor）未上机实测 | 首例以「负起点 × dilation>1」用例（verification.md §3：`(1,1,7,13) k(3,3) s(2,2) p(1,1) d(2,2)`）与 golden while 推进序逐位对拍；同时验证 clamp 分歧域（while 推进后起点仍在格点上） |
| V4 | 整除/取模生成路径的性能档位 | 坐标分解热点算子（反向 inSize 大）实测；必要时手工 magic/shift（host 预计算入 params Tensor） |
| V5 | 每线程寄存器/栈分档量化值 | 窗口循环首例按 256/1024 双档实测（正向/反向），异常时按 [../../generic/splitting.md](../../generic/splitting.md) §4 重分档并回写本表 |
