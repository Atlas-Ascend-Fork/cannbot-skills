<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
You may refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# Padding 范式 CANNBotDSL 能力映射

> **层级**：CANNBotDSL（下文简称 DSL）语言适配层。对 [../../generic/capability-contract.md](../../generic/capability-contract.md) 中全部能力谓词给出 DSL 真值与 API 实体。
>
> **真值状态声明**：已实测证实的能力谓词填 API 实体并标注来源（`cb.simt` / `cb.vf` / `mem_copy` / `rr`（reg））；尚未实测的标**待验证**。DSL 有 **SIMT VF**（`cb.vf(mode="simt")`）与 **SIMD VF**（`cb.vf(mode="simd")`），二者可同一 `@kernel` 串接混用（数据经 UB Buffer 交接），其线程/block/grid 模型与 AscendC SIMT 高度对应，见 §1 各行。

## 1 谓词真值表

| 谓词 | DSL 真值 | 依据 / 验证义务 |
|------|------|------|
| `SIMT_THREAD_COUNT` | ✔（`cb.vf(mode="simt", thread=N)` + `cb.simt.thread_dim()`） | 每 block（核）SIMT 线程数由 `cb.vf(mode="simt", thread=N)` 启动时给定、`cb.simt.thread_dim()` 读取（默认 `thread=256`，按性能测试结果调整）。对应通用层「核内 blockDim 跨步」 |
| `GRID_DIM` | ✔（`get_block_idx`/`get_block_num` 已实测） | 核数/核索引由 `ops.arch.get_block_idx/get_block_num` 提供（已实测）。subblock 是 cube 相关概念，本范式不依赖 |
| `GRID_STRIDE_LOOP` | ✔（SIMT VF 内 `for i in range(tid, out_size, blockDim*gridDim)`） | 输出驱动 grid-stride 遍历，`cb.simt.thread_idx()/thread_dim()/grid_dim()` 组合，已实测 |
| `UINT_DIV_FAST` | ✔（构图期预计算 magic/shift + kernel 侧整数乘移位） | magic/shift 由 host 构图期纯 Python 预计算（同 AscendC `GetUintDivMagicAndShift` 算法）；kernel 侧 SIMD 用 `rr.vmul/vshr`、SIMT 用整数乘移位表达（random_sampling `CAP_FAST_DIV` 类目成立、待首例登记） |
| `MODE_INDEX_MAP` | ✔（纯标量整数/取整，DSL kernel 内普通表达式） | 五种 mode 公式（abs/clamp/取模）是纯标量运算，SIMT VF 内 `abs`/`min`/`max`/`%` 表达式即可 |
| `GM_DIRECT_COPY` | ✔（GM tensor 点赋值） | SIMT VF 内 GM tensor 点赋值（`y[idx] = x[src]` / `y[idx] = fill`）不受限；DCache 一致性由 DSL 编译器自动同步 |
| `VECTOR_LOAD_WIDTH` | 256 字节（`cb.get_vf_len()`） | 单次向量化宽度 = 256 字节（dav-3510）；元素数 = 256 / sizeof(T)。SIMT 侧经 `cb.simt.ShortVector` 向量加载，SIMD 侧经 `rr.vload` |
| `UB_CAPACITY` | SIMD 口径 248 KB / SIMT 口径 216 KB（混用按最紧侧 216 KB） | `cb.get_mem_size("ub")` 返回总容量 253952 B（SIMD 口径 248 KB）；开 SIMT 后须扣 SIMT Data Cache ~32 KB（`get_mem_size` 返回内不含该扣减，设计侧自行扣除）→ 216 KB。混用按最紧侧（random_sampling `CAP_LOCAL_MEM_HYBRID_SIZE`） |
| `ALIGN_GRANULARITY` | 32 字节（UB block） | 与 AscendC 一致（dav-3510 UB 最小搬运/对齐块）；SIMD 分 tile 形态行宽对齐据此 |
| `DATA_COPY_PAD` | ✔（`mem_copy(dst, src, ...)`，GM↔UB 批量搬运；左右 padding 经掩码/非对齐写补齐） | `mem_copy` 是 DSL 的 MTE 批量搬运原语（histogram 已实测 atomic_add 变体）；padding 的左右边界经 `rr.create_mask/update_mask` + 非对齐写协议补齐（cannbot-dsl-best-practice vf.md VF15） |
| `DUPLICATE_FILL` | ✔（`rr.vdups(value, dtype, mask)` + `rr.vstore`） | 常量填充用 reg 的 `rr.vdups`（常量广播）+ `rr.vstore`（vf.md VF01/VF15） |
| `REG_MASK_PAD` | ✔（`rr.create_mask`/`rr.update_mask`/`rr.mask_counter`） | 尾块/边界列用 `rr.create_mask(pattern="all")` + `rr.update_mask(remaining)`/`rr.mask_counter` 逐向量推进（vf.md VF09） |
| `REG_GATHER` | ✔（`rr.vgather`/`rr.vgather_reg`） | 小尾维按 index 收集用 `rr.vgather`（UB 索引）/ `rr.vgather_reg`（寄存器索引）（vf.md VF14） |
| `REG_SCATTER` | **待验证**（reg 接口未确认 `vscatter` 原语） | 需核对 DSL reg 接口是否提供 scatter；若无则回退 SIMT 逐元素展开，须在产出声明假设 |
| `HARD_EVENT_SYNC` | ✔（SIMD VF 边界 + DSL 编译器自动同步；VF 内 `rr.vmem_bar`；跨核 `global_sync_all()`） | VF 边界由 DSL 编译器自动插同步；VF 内访存依赖用 `rr.vmem_bar("vst_vld"/"vld_vst"/"vst_vst")`；跨核用 `global_sync_all()`（vf.md 内存屏障；random_sampling `CAP_CORE_SYNC_ALL`） |
| `DOUBLE_BUFFER` | ✔（`RingBuffer(MemLoc.UB, dtype, make_layout((N,)), depth=2)` + `next_write()`/`next_read()`） | 分 tile 计数/搬运跨阶段流水用 `RingBuffer`（depth=2 双缓冲已实测，histogram 先例） |
| `LOOP_MODE` | **能力缺失**（DSL 无 DataCopyPad Loop 模式对等原语） | 分 tile 多轴搬运在 kernel 内用 `cb.range` 循环替代，不依赖 MTE 硬件循环 |
| `DTYPE_IMPROVE` | **待验证** | SIMT 尾维无 pad 的宽 dtype 重解释依赖 DSL 的位宽重解释/打包能力，待验证；fp8/fp4 跳过 |
| `FP4_PACK` | **待验证** | 需核对 DSL 是否支持 fp4 packed dtype 判定与 `DT_INT8` 重解释（尾轴 //2 + 尾轴/pad 偶数校验），且须在 host tiling 全模式路径统一归一（见 [../../generic/pad-model.md](../../generic/pad-model.md) §4）；验证前产出引用该谓词须显式标注「依赖待验证假设」并写出验证义务，不可用则回退 host 侧校验/报错 |

## 2 通用术语 → DSL 实体对照

| 通用层术语 | DSL 实体 |
|------|------|
| SIMT VF（输出驱动逐元素直拷） | `cb.vf(mode="simt", thread=N)` 内核 |
| SIMD VF（分 tile 批量搬运） | `cb.vf(mode="simd")` 作用域 + `rr.*`（reg）向量算子 |
| 混合形态（SIMD + SIMT 串接） | 同一 `@kernel` 内并置 `vf(mode="simd")` 与 `vf(mode="simt")` 作用域，数据经 UB Buffer 交接 |
| 批量搬运（DataCopyPad 对等） | `mem_copy(dst, src, ...)`（GM↔UB、GM↔GM） |
| 片上 buffer | `Buffer(MemLoc.UB, dtype, make_layout((N,)))` / `RingBuffer(MemLoc.UB, dtype, make_layout((N,)), depth=2)` |
| 常量填充（Duplicate 对等） | `rr.vdups(value, dtype, mask)` + `rr.vstore` |
| 边界列补齐（Reg mask 对等） | `rr.create_mask`/`rr.update_mask`/`rr.mask_counter` + `rr.vdups/vstore` |
| 小尾维收集（Reg::Gather 对等） | `rr.vgather`/`rr.vgather_reg` |
| 输出驱动 grid-stride | `for i in range(thread_idx, out_size, thread_dim * grid_dim)` |
| 逐维坐标解码 | 构图期预计算 magic/shift + kernel 侧整数乘移位（或 `//`/`%`） |
| 逐维源索引映射 | `abs`/`min`/`max`/`%` 普通表达式 |
| GM 直拷 | GM tensor 点赋值（`y[i] = x[src]` / `y[i] = fill`） |
| 设备侧计算 | `@kernel`（设备函数）/ `@host`（宿主 launcher）装饰器 |
| Host 侧调度 | 公开入口（torch 张量参数）+ `@host` launcher |

## 3 待验证谓词的使用与收敛规则

1. **产出声明**：设计/代码产出引用任一待验证谓词支撑的通用层公式时，必须显式标注「该结论依赖待验证假设」并写出验证义务
2. **禁止虚假确定**：不得把「职责类目存在」写成「能力已验证」——API 分类只描述代码职责，不证明硬件支持、算法适用性或运行时行为（API 分类的证据边界）
3. **真值收敛**：CANNBotDSL 权威材料（wheel API 提取索引、官方文档、实测结论）就位后，逐项替换待验证真值并删除对应验证义务；某谓词长期填不出真值时，按 [../../generic/capability-contract.md](../../generic/capability-contract.md) §1 规则 3 修订通用层抽象而非绕过

## 4 关键语言级附加约束

1. **设备计算归属**：spec / DESIGN 规定在设备上完成的逐维解码、mode 映射、搬运与写回必须落在 CANNBotDSL kernel 内；禁止在公开入口、Host launcher 或其可达辅助函数中用 `torch` / `torch.nn.functional.pad` 等小算子补全实现。Host 仅限：读取 shape/dtype/device 元数据、分配输出、建立零拷贝视图、发起 DSL kernel
2. **SIMT VF 内整数运算**：SIMT VF 内不能走标量 arith 路径，整数拓宽用 `cb.simt.cast`（`dtypes.int64(x)` 需改 `cb.simt.cast(x, dtype=dtypes.int64)`）；逐维解码优先用构图期预计算 magic/shift
3. **GM tensor 点赋值**：SIMT VF 内 GM tensor 点赋值不受限（`y[i] = ...`）；UB Buffer 点赋值只允许在 `cb.vf(mode="simt")` 内，普通 `cb.range`/`if` 控制流里对 UB 点赋值会报 `NotImplementedError`（SIMD 侧统一用 `rr.vstore`）
4. **VF 不可嵌套**：一个 VF 作用域只选一种模式（`simd` 或 `simt`）；SIMD 与 SIMT 串接须拆成两个并置的 `vf` 作用域，数据经 UB Buffer 交接，寄存器值不跨 VF（vf.md；random_sampling `CAP_SIMT_IN_VEC`）
5. **模板选择**：五 mode 分支、负 padding 裁剪、空 tensor 早退均在 kernel 内按通用层 [../../generic/index-mapping.md](../../generic/index-mapping.md) / [../../generic/template-selection.md](../../generic/template-selection.md) 落地，不因 DSL 而改变语义；DSL 无 TilingKey，模板由 Host launcher 按 mode/shape 分支决定（传参或编译分支）
6. **fp4 packed dtype 宿主校验边界**：fp4/hifloat8 打包表示 dtype（torch.uint8）**不得进入真实 dtype 校验集合**（`_FP8_FP4_DTYPES`/fp8_fp4 校验集合）；dtype 判定必须基于**原始 dtype**（打包重解释之前），否则真 uint8 被误套 fp4 约束（非负 pad/尾轴偶数）→ dtype_not_supported 误拒（见 [../../generic/scene.md](../../generic/scene.md) §4）
7. **dim3 编译期正整数限制**：DSL `dim3` 要求编译期正整数，无法表达运行时 `core_num=min(64, ceil(out_numel/thread_num))` 等动态值。推荐替代：固定 `core_num`（如 64）+ grid-stride 平铺（`for i in range(tid, out_size, thread_dim * grid_dim)`），对任意 `out_numel` 正确；核率调优属性能阶段事项
8. **高秩逐维标量参数栈溢出（`SIMT_SCALAR_PARAM_LIMIT`）**：rank ≥ 7 时逐维标量（inShape/outShape/padFront/padBack 等）作为 kernel 形参触发 device error 354（`The VEC SIMT stack overflows`）。须将逐维几何打包为一个 int64 张量传入（每维 stride 固定，如 `GEOM_STRIDE=8`），kernel 内按偏移读取。模式见 implementation-guide.md §3.1
