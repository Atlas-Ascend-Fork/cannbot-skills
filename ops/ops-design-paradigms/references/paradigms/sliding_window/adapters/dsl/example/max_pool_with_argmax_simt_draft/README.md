<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
You may refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# max_pool_with_argmax_simt_draft —— DRAFT 参考实现说明

> **状态：DRAFT（未编译、未上板、未实测）**。SlidingWindow 范式正向 max 聚合 + argmax 双输出的 DSL 结构参考实现，**与 AscendC 侧同算子对齐**（[../../../ascendc/example/max_pool_with_argmax_simt_package/](../../../ascendc/example/max_pool_with_argmax_simt_package/)，语义契约一致，golden 口径对齐其 [tests/assets/golden.py](../../../ascendc/example/max_pool_with_argmax_simt_package/tests/assets/golden.py)，实现载体按语言）；cannbot-dsl 仓当前没有池化类算子样例，本文件填补「从文档到首例」之间的结构空白。

## 结构展示点

| 文件位置 | 展示内容 | 依据文档 |
|---------|---------|---------|
| `_max_pool_with_argmax_simt`（@kernel） | grid-stride 输出元素级遍历 + `(n, c, ph, pw)` 整除/取模坐标分解（int64 全程承载，`n*C+c` 合并商降维） | [../../window-ops.md](../../window-ops.md) §1 |
| `hstart/hend` + `while hstart < 0` | 窗口边界推导（span 口径、先定 end 再推进 start 与 golden 同序）+ dilation 负起点 while 推进（非 clamp） | [../../window-ops.md](../../window-ops.md) §2；generic/window-math.md §2 |
| `cb.simt.bitcast(uint32(0xFF800000) → float32)` | −Inf 哨兵的位模式表示（fp32 比较域；空窗输出 −Inf 直写不转 0） | [../../capability-mapping.md](../../capability-mapping.md) §1/§3 V2 |
| `if (val > maxval) or cb.simt.isnan(val)` | NaN 优先 + 平局首遇的比较链更新（**禁 `simt.fmax`**——NaN 抑制语义） | [../../window-ops.md](../../window-ops.md) §3；capability-mapping.md §3 V1 |
| `y[i]` + `argmax[i]` 双写 | argmax 双输出＝第二输出 Tensor（批次内线性索引 `h*W+w`，int64 档），无专用机制 | [../../kernel-entrance.md](../../kernel-entrance.md) §1/§4 |
| `params[...]`（GM int64 数组） | 窗口参数/维度经 params Tensor 手工 ABI 运行期读取（替代 TilingData；不进编译缓存键） | [../../kernel-entrance.md](../../kernel-entrance.md) §1/§3 |
| `max_pool_with_argmax`（@host） | 空输出不 launch（`dim3(0)` 非法）；cores 经 Constexpr、核数按 `vector_core_num` 查询禁写死 | [../../kernel-entrance.md](../../kernel-entrance.md) §6 |
| 正向无零初始化段 | 逐位直写；反向分支 C 才有两段顺序 launch（本草稿不含反向） | [../../kernel-entrance.md](../../kernel-entrance.md) §4 |

## 语义覆盖范围

覆盖 AscendC 侧模板包 I/O 契约（x 4D NCHW，fp32/fp16；y 同 x；argmax 线性索引 `h*W+w` 批次内；ksize/strides/pads/dilations 对称 pad；floor 模式）的正向公共骨架。**不含**：NHWC 布局档、argmax int32 档、ceil_mode、多 dtype 分档编译实例管理（`cb.compile`+`lru_cache` 键设计，见 [../../kernel-entrance.md](../../kernel-entrance.md) §3）、反向 grad（两段 launch / argmax 路由骨架见 [../../kernel-entrance.md](../../kernel-entrance.md) §4 与 [../../window-ops.md](../../window-ops.md) §4，本轮无示例代码）。

### 未覆盖形态的 DSL 落点（本适配层内指引）

| 形态 | DSL 落点 | 依据 |
|------|---------|------|
| NHWC 布局档 | 坐标分解改 c 在内次序（`//`/`%` 逐维顺序按 NHWC 内存序），两布局各建独立编译实例（host 侧路径选择），不在 kernel 内做运行期布局分支 | [../../window-ops.md](../../window-ops.md) §1「NCHW / NHWC 分解顺序不同」；[../../kernel-entrance.md](../../kernel-entrance.md) §1/§3 |
| argmax int32 档（目标算子默认路径） | argmax 输出 Tensor 的 dtype（`idx_dtype`）是编译实例维度之一，进 `cb.compile`+`lru_cache` 缓存键；窗口线性索引仍是纯整数算术（int64 域计算，出口按 int32 档落型） | [../../kernel-entrance.md](../../kernel-entrance.md) §3 缓存键；[../../window-ops.md](../../window-ops.md) §3「int32 档另建编译实例」 |
| ceil_mode | 构图期纯 Python 属性归一化：ceil/floor 模式 → 输出尺寸公式取整档，kernel 只见数值（经 params Tensor），kernel 骨架无需改动 | [../../kernel-entrance.md](../../kernel-entrance.md) §1「属性归一化在 host tiling」行 |
| bf16 输入 | 与 fp16 同一 `simt.cast` 升位路径已覆盖：bf16→fp32 升位比较为文档化合法转换（cannbot-dsl 仓 `docs/zh/api/simt/conversion/cast.md:39`），`cb.const_expr` 裁剪恒等转换，出口按输出 dtype 落型 | 本草稿 py 头注第 5 条与比较段；[../../capability-mapping.md](../../capability-mapping.md) §2「−Inf 哨兵 + 混合精度」 |

上述形态的语义契约（窗口公式、tie-break 首遇、空窗 −Inf + mask 初值口径）语言中立，以 [generic/window-math.md](../../../../generic/window-math.md) 与 [generic/verification.md](../../../../generic/verification.md) 为准；DSL 实现细节以本适配层各文档为准，不回指 AscendC 样例包。

## 待验证点（首例接入时逐项闭环，对应 capability-mapping §3）

| # | 待验证项 | 说明 |
|---|---------|------|
| C1 | NaN 优先比较链的运行期等价性（V1） | `(val > maxval) or simt.isnan(val)` 的 `or` 求值与 NaN 比较行为上机实测；NaN 埋点用例与 golden 对拍 |
| C2 | −Inf 哨兵表示与升位口径（V2） | `bitcast(dtypes.uint32(0xFF800000) → float32)` 字面量构造过 tracer；`simt.cast` fp16→fp32 的 ±Inf/NaN 保持；`y[i] = maxval` 隐式 cast 落型路径 |
| C3 | dilation 负起点 while 推进上机形态（V3） | while 嵌 grid-stride for、边界来自 params Tensor 的组合；「负起点 × dilation>1」用例与 golden 推进序逐位对拍 |
| C4 | `//` / `%` 坐标分解的除法开销档位（V4） | 大 totalOut 热点实测；必要时 params Tensor 手工 magic/shift |
| C5 | 线程档与核数（V5） | THREADS=256 / CORES 示意值按目标核数与形状重核定（generic/splitting.md §3/§4） |

## 首例验证义务（generic/verification.md 双轨）

1. **空窗**：`(1,1,2,2) k(2,2) s(1,1) p(1,1) d(3,3)` —— −Inf 直写 + mask 初值口径与 golden 一致，不转 0
2. **负起点 × dilation>1**：`(1,1,7,13) k(3,3) s(2,2) p(1,1) d(2,2)` —— while 推进后起点仍在格点上
3. **NaN 传播**：窗口含 NaN 时 NaN 恒成 winner 且 mask 指向 NaN 位
4. **平局 tie-break**：重复最大值首遇保留，与 golden 逐位一致
5. **与 AscendC 样例包 golden 对拍**：同 seed/同输入，fp32 逐位一致（双方同为标量比较链路径，tie-break 契约一致才可比对）；边界用例行按 generic/verification.md §3 正向行全量落位
6. **设备测试前提**：NPU（Ascend 950PR/950DT）+ CANN ≥ 9.2.0 + `cannbotdsl`/`torch`/`torch_npu` 环境；本草稿为结构参考，不在仓库普通 CI 执行
