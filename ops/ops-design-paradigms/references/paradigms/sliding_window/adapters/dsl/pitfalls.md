<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
You may refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# SlidingWindow 范式陷阱与错题集（DSL）

> AscendC 侧错题集（[../ascendc/pitfalls.md](../ascendc/pitfalls.md)）的语义根因在 DSL 同样存在；本文件只列 DSL 特有形态 + DSL 侧新增的待验证风险。按「现象 → 根因 → 规避」组织。

## 1 正确性类（语义同源，形态不同）

### 1.1 `simt.fmax` 做 max 聚合——NaN 静默漏传播（DSL 新增，比 AscendC 侧更隐蔽）

- **现象**：窗口含 NaN 时输出非 NaN、mask 不指向 NaN 位；违反通用层 NaN 优先契约
- **根因**：`simt.fmax` 文档化语义是 **NaN 抑制**——仅一个输入为 NaN 时返回另一个输入（fmax.md 返回值表）；它是看起来可用的文档化 API，直觉上「max 就用 fmax」正好踩反
- **规避**：NaN 优先一律 `(val > acc) or simt.isnan(val)` 比较链（[window-ops.md](window-ops.md) §3）；比较链运行期等价性实测前保持待验证声明（[capability-mapping.md](capability-mapping.md) §3 V1），NaN 埋点用例必测

### 1.2 dilation 负起点 clamp 错位（同源）

- **现象**：dilation > 1 且 pad 使窗口起点为负时，窗口混入非格点元素
- **根因**：负起点 `max(start, 0)` clamp 到 0——格点序列是 `start + i·d`
- **规避**：`while start < 0: start += d` 推进（[window-ops.md](window-ops.md) §2）；推进次序与 golden 同序（先定 end 再推进 start）；while 组合形态上机验证（V3）

### 1.3 mask 索引口径漂移（同源，DSL 风险更高）

- **现象**：反向 argmax 路由命中率为 0 或乱命中
- **根因**：正向 mask 记录的线性索引含/不含批次通道偏移与反向比较口径不一致，或 int32/int64 档不齐；DSL 下正反向是**独立编译实例、无 TilingKey 载体强约束**，口径漂移缺少编译期拦截
- **规避**：口径契约（批次内 `h·W + w` + dtype 档 + tie-break 首遇）写进两算子规格与设计文档（[kernel-entrance.md](kernel-entrance.md) §4 契约四条）；平局/NaN 用例正反向联动对拍

### 1.4 平局 tie-break 与竞品不一致（同源）

- **现象**：mask 与竞品逐位不一致（值同 winner 位不同）
- **根因**：更新条件用 `>=`（末遇）而契约是首遇
- **规避**：严格大于才替换（[window-ops.md](window-ops.md) §3）；平局构造数据验证

### 1.5 反窗口区间与正向窗口公式不同源（同源）

- **现象**：反向梯度漏路由/重路由（和 ≠ grad_output 和）
- **根因**：pStart/pEnd 推导未与正向 start/end 互逆核对（span 用 k、pad 漏项）
- **规避**：同源核对列入设计检查项（window-math §4）；梯度守恒用例必测

## 2 DSL 特有

### 2.1 launch 形态混用

- **现象**：编译失败
- **根因**：`kernel[dim3, dim3]`（纯 SIMT）与 `kernel[block_count]` + `vf(thread=N)`（混合）混用；或 launch 语句不在 `@host` 函数体直下（`@jit` 内 launch 不支持）
- **规避**：本范式默认纯 SIMT 形态；device 侧禁写死 `vf(mode="simt", thread=N)`

### 2.2 设备控制流硬约束违规

- **现象**：编译失败或语义错——`break`/`continue`/`return`/`raise` 出现在设备 `if/for/while`；循环变量带出循环；设备循环体里写推导式/lambda/嵌套函数
- **根因**：设备控制流硬约束（staging.md:72 `while` 行 / :107「提前结束处理」行 / :97「使用约束」表：分支前初始化、循环变量不带出循环等；launch 位置限制见 limitations.md「Kernel启动位置」；「循环体内禁推导式/lambda/嵌套函数」一项出自重排前旧版控制流文档，HEAD 6114d920 未见对应条目——保守沿用、上机核对）；「空窗就 return」「命中就 break」是 AscendC/普通 Python 直觉，在 DSL 不合法
- **规避**：空窗 = 空区间 `range(start, end, step)` 零迭代自然表达（[window-ops.md](window-ops.md) §2）；提前退出 = 将结束条件写入循环范围或条件、返回结果写在函数体最外层（staging.md:107 官方改法）

### 2.3 构图期读 GM

- **现象**：host 函数里试图读 mask/orig_input 内容做分派或算 tiling，拿不到值
- **根因**：DSL host 是构图期执行，无运行期 GM 读取能力
- **规避**：值依赖张量 kernel 内运行期直读是正解；确需 host 侧值的形态走 AI CPU 或入口预解析（[kernel-entrance.md](kernel-entrance.md) §5）

### 2.4 Constexpr 滥用导致变体爆炸

- **现象**：编译缓存膨胀、首编译时间失控
- **根因**：shape/窗口参数（k/s/pad/dilation）等运行期量设成 `Constexpr` 进缓存键——每个窗口组合一个编译实例
- **规避**：只有影响代码生成的量（布局档、索引 dtype 档、路径开关）进 Constexpr；窗口参数走 params Tensor（对照 AscendC TilingKey 实例爆炸教训；[kernel-entrance.md](kernel-entrance.md) §3）

### 2.5 UB 预算误算

- **现象**：SIMT kernel 混用 SIMD 段时 UB 超限
- **根因**：`get_mem_size("ub")` 返回 248 KB 口径，开 SIMT 后实际 216 KB（Data Cache 划走 ~32 KB，不反映在接口）
- **规避**：SIMT 场景按 216 KB 手工留额（[capability-mapping.md](capability-mapping.md) §1）

### 2.6 分支 C 同步形态错位

- **现象**：散射结果偶发数据错乱，或多余栅栏拖慢
- **根因**：把 AscendC「SyncAll + SetScheduleMode(1) 成对」错题直接搬进 DSL——两段顺序 launch 本不需要栅栏（stream 排序）；反之把两段并进单 kernel 又漏 `global_sync_all()`
- **规避**：分支 C 首选两段顺序 launch（[kernel-entrance.md](kernel-entrance.md) §4）；确需单 kernel 跨段依赖才用 `global_sync_all()`（代价高、禁内层循环、占 flag id 0/1/2，手写 block 同步协议须避开）

### 2.7 高层专用接口数值缺陷（跨范式先例）

- **现象**：专用封装接口在尾块/边界规格上数值错误
- **根因**：`cannbotdsl.ops.conv` 专用接口有 **N 方向尾块实测数值缺陷**（NaN / maxdiff≈4.65，conv/forward/adapters/dsl/capability-mapping.md §3.1/§5 G1 记录）——封装越厚，边界语义越难核对
- **规避**：本范式只用底层 SIMT 标量接口（Tensor 下标读写、`simt.*` 数学/比较、`atomic_add(ptr, value)`、`mem_copy`）；池化域当前无专用高层接口，若未来出现，先核对边界规格数值再采用

## 3 性能类

### 3.1 整除/取模热点

- **现象**：反向（inSize 大）坐标分解与反窗口端点除法占比异常
- **根因**：`//`/`%` 生成路径的除法开销未登记（无 AscendC UintDiv 对等函数族）
- **规避**：热点算子实测；必要时 host 预计算 magic/shift 入 params Tensor 手工快除（[capability-mapping.md](capability-mapping.md) §3 V4）

### 3.2 线程档错配

- **现象**：正向高档不升反降 / 反向低档偏慢
- **根因**：AscendC 实测档（正向 256 / 反向 1024 / 散射 512）源于其寄存器压力形态，DSL 无实测对应；窗口循环 + 比较链的寄存器占用未量化
- **规避**：按 AscendC 同档起评、首例双档实测（V5）；正反向不同档仍是预期形态，分档依据写设计文档

### 3.3 分支 B 无效扫描占比失控（同源）

- **现象**：mask 命中率低（大窗口少重叠）时反向耗时与窗口重叠度不匹配地涨
- **根因**：反窗口枚举大量 mask 不命中扫描
- **规避**：命中率低于阈值时评估 scatter-to-winner 形态（输出驱动，每窗口一次路由写）——两形态等价性见 grad-routing §4，不得混用

## 4 工程类

- **空输出**：`totalOut = 0` 时不 launch（`dim3(0)` 非法）——与 AscendC「下限 1 核短路」不同，DSL 直接不发起；反向分支 C 的零初始化段对空输出同理不发起
- **散射原子 dtype/返回值**：`atomic_add` 的 fp16/bf16 返回值文档明示不准确——勿消费返回值；跨范式登记口径不一致（Interpolation/Sparse 记「无 fp16/bf16」），以 cannbot-dsl atomic-add.md 主源为准并在设计文档声明所选口径
- **缓存键漂移**：`lru_cache` 键漏掉影响代码生成的 Constexpr → 复用错实例；键设计对照 [kernel-entrance.md](kernel-entrance.md) §3
- **params Tensor 跨 stream 复用**：缓存的 params 张量被另一 stream 复用前，须保证一次性 host-to-device 初始化已完成（scatter_elements `_cached_params` 的 `torch.npu.synchronize` 先例）
