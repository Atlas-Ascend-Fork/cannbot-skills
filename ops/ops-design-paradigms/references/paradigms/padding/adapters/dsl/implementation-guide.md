<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
You may refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# Padding 范式 CANNBotDSL 实现指引

> **层级**：CANNBotDSL 语言适配层叶子文档。通用层算法见 [../../generic/index.md](../../generic/index.md)；谓词真值见 [capability-mapping.md](capability-mapping.md)。
>
> 本指引结合 DSL 公开入口、Host、Kernel 的职责和 Padding 通用层模型（SIMT 逐元素 + SIMD 分 tile 两形态，可混用）。具体 API 签名与设备能力以调用方提供的 DSL 资料为准，本文不复制 API 签名。

## 1 两形态数据流骨架 → DSL 三层映射

按 [../../generic/template-selection.md](../../generic/template-selection.md) §2 的 SIMT/SIMD 分派阈值，两形态落到 DSL 入口/Host/Kernel：

| 形态 | 通用层阶段 | DSL 落地 | 关键约束 |
|------|-----------|---------|---------|
| SIMT 逐元素（小 shape/高维/负 padding） | 输出驱动 grid-stride + 逐维 mode 映射 + GM 直拷 | Kernel 内 `cb.vf(mode="simt")` 逐元素处理 | 依赖 `` `GM_DIRECT_COPY` ``；无片上 buffer、无同步点 |
| SIMD 分 tile（大 shape） | 分 tile + 批量搬入 + 填常量 + 边界列补齐 + 写回 | Kernel 内 `cb.vf(mode="simd")` + `mem_copy` + Buffer + 掩码 | 依赖 `` `DATA_COPY_PAD` ``/`` `DUPLICATE_FILL` ``（`mem_copy`/`rr.vdups`）；片上容量按 216 KB 最紧侧 |
| 混合形态（SIMD + SIMT 串接） | 搬运段 SIMD、逐元素计算段 SIMT | 同一 `@kernel` 内并置 `vf(mode="simd")` 与 `vf(mode="simt")`，数据经 UB Buffer 交接 | VF 不可嵌套；寄存器值不跨 VF（capability-mapping.md §4 规则 4） |

## 2 代码组织（三层职责）

| 层 | 职责 | 边界 |
|------|------|------|
| 公开入口 | 检查 dtype / shape / layout / device 参数组合；校验 `paddings` 与 `mode`；准备输出并委托 Host/Kernel | 不把设备计算藏在入口或可达辅助函数 |
| Host launcher | 读 shape/dtype/device 元数据、分配输出/workspace、建立零拷贝视图、按阈值/mode 分支发起 DSL kernel | 只做元数据 / 分配 / 零拷贝视图 |
| Kernel | 按 mode 分派：逐元素解码映射 / 分 tile 搬运写回；空 tensor 早退 | 模板选择、边界条件、越界/镜像/取模、边界列补齐均在 kernel 内 |

## 3 SIMT 逐元素 VF 内核骨架

```python
@kernel
def pad_kernel(x, paddings, y, mode, fill_value, ...):
    out_size = prod(y.shape)
    with cb.vf(mode="simt", thread=N):
        tid = cb.simt.thread_idx()
        for i in range(tid, out_size, cb.simt.thread_dim() * cb.simt.grid_dim()):
            # 1) flat index -> 多维输出坐标（构图期预计算 magic/shift 快除，或整除/取模）
            # 2) 逐维 t = o_d - padFront[d]，按 mode 映射源坐标 i_d
            #    constant: 任一维越界 -> y[i] = fill_value
            #    edge:     i_d = clamp(t, 0, n_d - 1)
            #    reflect:  i_d = |t| - |t-(n_d-1)| - t + (n_d-1)
            #    symmetric:i_d = (|2t+1| - |2(t-(n_d-1))-1|)/2 - t + (n_d-1)
            #    circular: i_d = t mod n_d
            # 3) 源在界内 -> y[i] = x[src]；越界 -> y[i] = fill_value
            ...
```

- **逐维解码**：flat index → 多维坐标用构图期预计算 magic/shift + kernel 侧整数乘移位（`` `UINT_DIV_FAST` ``），或普通 `//`/`%`。
- **mode 映射**：`abs`/`clamp`/`%` 普通表达式，见 [../../generic/index-mapping.md](../../generic/index-mapping.md) §2~§5。
- **GM 直拷**：`y[i] = x[src]` / `y[i] = fill_value`，SIMT VF 内 GM 点赋值不受限。

### 3.1 高秩几何张量打包回退（rank ≥ 7）

rank ≥ 7 时逐维标量（inShape/outShape/padFront/padBack/n_eff 等）作为 kernel 形参会触发 device error 354（`The VEC SIMT stack overflows`）。须将逐维几何打包为一个 int64 张量传入，kernel 内按固定 stride 偏移读取：

```python
# Host 侧打包：SoA 布局，5 段各长 GEOM_STRIDE（GEOM_STRIDE=8），段顺序 dims/ins/fronts/crops/effs，不足补 0
GEOM_STRIDE = 8
def _pack_seg(seg):
    return list(seg) + [0] * (GEOM_STRIDE - len(seg))
geometry = _pack_seg(out_dim) + _pack_seg(in_dim) + _pack_seg(front) + _pack_seg(crop) + _pack_seg(n_eff)
geom_tensor = torch.tensor(geometry, dtype=torch.int64)  # 长度恒为 5 * GEOM_STRIDE

# Kernel 侧读取：
@kernel
def pad_kernel(x, geom, y, ...):
    with cb.vf(mode="simt", thread=N):
        for i in range(tid, out_size, thread_dim * grid_dim):
            for d in cb.range(rank):
                out_dim = geom[d]
                in_dim  = geom[GEOM_STRIDE + d]
                front   = geom[2 * GEOM_STRIDE + d]
                crop    = geom[3 * GEOM_STRIDE + d]
                n_eff   = geom[4 * GEOM_STRIDE + d]
                ...
```

- **变体键**仍为 `(rank, w)`，几何张量长度 `5 * GEOM_STRIDE` 编译期固定
- **stride 常量**（`GEOM_STRIDE=8`）在 kernel 内可安全引用（同文件模块级常量，非 kernel 形参）
- rank ≤ 6 时逐维标量形参方案仍可用，无需打包

## 4 SIMD 分 tile VF 内核骨架（`mem_copy` + Buffer + 掩码）

```python
@kernel
def pad_kernel_simd(x, paddings, y, fill_value, ub_axis, ub_factor, ...):
    tile_buf = Buffer(MemLoc.UB, dtype, make_layout((UB_BUF_ELEMS,)))
    # 每 tile：填常量 -> 搬界内输入 -> 边界列补齐 -> 写回
    for idx in cb.range(n_tiles):
        with cb.vf(mode="simd"):
            m = rr.create_mask(pattern="all", elem_bits=BITS)
            rr.vstore(tile_buf, 0, rr.vdups(fill_value, dtype, mask=m), m)   # 填常量（DUPLICATE_FILL）
        mem_copy(tile_buf[0:copy_len,], x_slice)                            # 搬界内输入（DATA_COPY_PAD）
        # 边界列补齐：mask 指定 pad 列，rr.vdups/vstore 填常量（REG_MASK_PAD）
        with cb.vf(mode="simd"):
            pad_mask, _ = rr.update_mask(pad_len, elem_bits=BITS)
            rr.vstore(tile_buf, pad_off, rr.vdups(fill_value, dtype, mask=pad_mask), pad_mask)
        mem_copy(y_tile_slice, tile_buf[0:out_len,])                        # 写回 GM
```

- **分 tile 参数**（`ub_axis`/`ub_factor`/单 tile 容量）由 Host 按 [../../generic/pad-model.md](../../generic/pad-model.md) §5 计算；片上容量按 SIMT 最紧侧 216 KB。
- **边界列补齐**用 `rr.create_mask`/`rr.update_mask`/`rr.mask_counter`（capability-mapping.md §1 `REG_MASK_PAD`）。
- **小尾维收集**（gather 子模板）用 `rr.vgather`/`rr.vgather_reg`；**散射展开**（scatter 子模板）的 `vscatter` 原语待验证，缺失则回退 SIMT 逐元素展开。
- **`LOOP_MODE` 能力缺失**：分 tile 多轴搬运在 kernel 内用 `cb.range` 循环替代，不依赖 MTE 硬件循环。

## 5 混合形态（SIMD 搬运 + SIMT 逐元素计算串接）

需要「SIMD 批量搬运 + SIMT 逐元素模式映射」结合的场景，同一 `@kernel` 内并置两个 VF 作用域、数据经 UB Buffer 交接（对照 DSL 混合编程原生形态）：

```python
@kernel
def pad_kernel_mixed(x, y, fill_value, ...):
    buf = Buffer(MemLoc.UB, dtype, make_layout((TILE_ELEMS,)))
    with cb.vf(mode="simd"):          # ① 搬运/填充段（SIMD）
        ... mem_copy + rr.vdups/vstore ...
    with cb.vf(mode="simt", thread=N):# ② 逐元素映射段（SIMT，读 buf 写 GM）
        i = cb.simt.thread_idx()
        ... y[i] = map(buf[i]) ...
```

- **VF 不可嵌套**：一个 VF 只选一种模式，SIMD 与 SIMT 拆两个并置 `vf` 作用域，数据经 UB Buffer 交接，寄存器值不跨 VF。
- **片上容量**：混用按 SIMT 最紧侧 216 KB 口径。

## 6 mode 映射与边界

1. 逐维映射独立：每维 `t = o_d - padFront[d]` 后按 mode 公式（[../../generic/index-mapping.md](../../generic/index-mapping.md)）；constant 任一维越界即填常量
2. 负 padding（裁剪）：全负 pad 整体走 slice 合成路径（[../../generic/template-selection.md](../../generic/template-selection.md) §4）；其中 circular 子键（`10400`）用「有效尺寸 + 偏移」表达源行起点，映射仍为取模
3. 空 tensor 早退：`out_size == 0` 时 kernel 直接返回
4. dtype improve（尾维无 pad 位宽重解释）依赖 DSL 位宽重解释能力，**待验证**；fp8/fp4 跳过

## 7 同步与一致性

1. SIMT 逐元素直拷无片上 buffer、无阶段切换、无同步点；输出元素无冲突写、输入只读
2. SIMD 分 tile 的 VF 边界由 DSL 编译器自动插同步；VF 内访存依赖用 `rr.vmem_bar("vst_vld"/"vld_vst"/"vst_vst")`；跨核用 `global_sync_all()`
3. GM 直拷的 DCache 一致性由 DSL 编译器自动同步（SIMT VF 边界）

## 8 产出与验证义务

每个 DSL 实现决策按如下格式回答（micro-patterns 纪律）：

```text
适用前提 → 最小代码位置/伪代码 → 生命周期或同步不变量 → 对应 Unit 测试
```

- 数学语义（`y[outIdx] = mode 映射源或填充常量`）、shape/dtype 以当前算子规格为准
- 引用待验证谓词的结论，按 [capability-mapping.md](capability-mapping.md) §3 声明假设并给出验证义务
- 用独立 Golden 覆盖五种 mode、支持的 dtype/shape、pad=0、pad=n-1（reflect）/n（symmetric/circular）、负 padding、空 tensor、多维 high-dim 极值、SIMT 与 SIMD 两形态边界（阈值两侧）
