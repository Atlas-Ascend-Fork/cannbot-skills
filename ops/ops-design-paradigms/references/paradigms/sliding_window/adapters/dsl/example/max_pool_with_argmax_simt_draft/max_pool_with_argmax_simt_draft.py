# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Reference implementation DRAFT: MaxPoolWithArgmax (forward, NCHW) via SIMT VF.

!!! DRAFT —— 未编译、未上板、未实测 !!!

SlidingWindow 范式正向 max 聚合 + argmax 双输出的 DSL 结构参考实现，与
AscendC 侧 example/max_pool_with_argmax_simt_package 同算子对齐（语义契约
一致，golden 口径对齐其 tests/assets/golden.py，实现载体按语言）：
  1. grid-stride 输出元素级遍历 + int64 坐标分解（(n, c, ph, pw) 整除/取模，
     n*C+c 合并商降维；DSL 无 UintDiv 函数族，热点场景实测除法开销）
  2. 窗口边界先定 end 再推进 start（与 golden 同序）；dilation 负起点用
     while 逐格推进——不是 clamp 到 0（clamp 会引入非格点元素）
  3. −Inf 哨兵经 simt.bitcast 位模式构造（uint32 0xFF800000 → float32）；
     空窗 = 枚举区间为空、零迭代自然表达（设备控制流禁 break/return），
     输出 −Inf 直写 + mask 初值口径与 golden 一致
  4. NaN 优先 + 平局首遇：(val > maxval) or simt.isnan(val) 比较链——
     禁用 simt.fmax（仅一个输入为 NaN 时返回另一个，NaN 抑制语义，
     与本范式契约冲突，capability-mapping §3 V1）
  5. fp16/bf16 输入经 simt.cast 升 fp32 比较域（const_expr 编译期分支裁剪
     恒等转换）；出口按输出 dtype 落型
  6. argmax 双输出 = 第二输出 Tensor（批次内线性索引 h*W+w，int64 档）；
     正向逐位直写——无零初始化段、无原子（反向才有两段 launch，
     kernel-entrance §4，本草稿不含反向）
  7. 窗口参数与维度经 params Tensor（GM int64 数组，手工 ABI）运行期读取，
     替代 AscendC TilingData；不进编译缓存键（kernel-entrance §3）

覆盖 I/O 契约（x 4D NCHW fp32/fp16，y 同 x，argmax int64，对称 pad，
floor 模式）的正向公共骨架。首例接入前完成 README.md 待验证点 C1~C5
与 verification.md 边界用例对拍。

未覆盖档的扩展方式（DSL 落点详见 README.md「未覆盖形态的 DSL 落点」表；
均为 host 侧编译实例维度，本文件 kernel 骨架不改或仅局部改）：
  - NHWC 布局档：坐标分解改 c 在内次序（//、% 逐维顺序按 NHWC 内存序），
    另建独立编译实例（host 路径选择，不在 kernel 内做运行期布局分支）
  - argmax int32 档（目标算子默认路径）：argmax Tensor 的 dtype 换成
    dtypes.int32，idx_dtype 进编译缓存键；maxidx 纯整数算术不变，
    int64 域计算结果出口按 int32 档落型
  - ceil_mode：host 构图期纯 Python 归一化改输出尺寸公式取整档，
    kernel 只见数值（经 params Tensor），无需改动
  - bf16 输入：与 fp16 同一 simt.cast 升位路径已覆盖（bf16→fp32 为
    文档化合法转换，cannbot-dsl 仓 docs/zh/api/simt/conversion/cast.md:39）

依据：window-ops.md §1/§2/§3 · kernel-entrance.md §1/§2/§6 ·
capability-mapping.md §1/§3（V1 NaN 优先比较链 / V2 −Inf 哨兵与升位 /
V3 while 推进 均待验证）
"""

import cannbotdsl as cb
from cannbotdsl import Tensor, dtypes
from cannbotdsl.lang.host import host
from cannbotdsl.lang.kernel import kernel

THREADS = 256  # 正向窗口聚合档起评值（AscendC 实测同档参照；DSL 无实测对应，重核定）
CORES = 8  # 示意值；按 splitting.md 两步法核定（vector_core_num 查询，禁写死）

# params Tensor 槽位（GM int64 数组，host 构图期打包；窗口参数不进编译缓存键）
P_IN_H = 0
P_IN_W = 1
P_OUT_H = 2
P_OUT_W = 3
P_CHANNELS = 4
P_KH = 5
P_KW = 6
P_SH = 7
P_SW = 8
P_PAD_H = 9
P_PAD_W = 10
P_DIL_H = 11
P_DIL_W = 12
PARAM_COUNT = 13

F32_NEG_INF_BITS = 0xFF800000  # −Inf 位模式（AscendC 侧 F32_NEG_INF 同款）


@kernel
def _max_pool_with_argmax_simt(x: Tensor, y: Tensor, argmax: Tensor, params: Tensor):
    """正向：y[i], argmax[i] = 窗口 max 与 winner 线性索引 —— 输出元素级 grid-stride。

    坐标经整除/取模分解（int64 全程承载）；窗口参数运行期从 params Tensor
    直读（host 构图期不可读 GM 值）；语义逐句对齐 golden.py。
    """
    with cb.vf(mode="simt"):
        tid = dtypes.int64(cb.simt.thread_idx()[0])
        blk = dtypes.int64(cb.simt.block_idx()[0])
        tpb = dtypes.int64(cb.simt.thread_dim()[0])
        nblk = dtypes.int64(cb.simt.grid_dim()[0])
        start = blk * tpb + tid
        step = nblk * tpb
        in_h = params[P_IN_H]
        in_w = params[P_IN_W]
        out_h = params[P_OUT_H]
        out_w = params[P_OUT_W]
        params[P_CHANNELS]
        kh = params[P_KH]
        kw = params[P_KW]
        sh = params[P_SH]
        sw = params[P_SW]
        pad_h = params[P_PAD_H]
        pad_w = params[P_PAD_W]
        dil_h = params[P_DIL_H]
        dil_w = params[P_DIL_W]
        hspan = (kh - 1) * dil_h + 1  # 有效窗口跨度（span 而非 k）
        wspan = (kw - 1) * dil_w + 1
        total = y.shape[0]  # = N*C*out_h*out_w（1D 平铺视图口径）
        for i in range(start, total, step):
            pw = i % out_w  # NCHW 直除分解；c 在外、w 最内
            t = i // out_w
            ph = t % out_h
            nc = t // out_h  # n*C + c 合并商（首维整除降维）
            hstart = ph * sh - pad_h  # 可为负（pad 区）
            wstart = pw * sw - pad_w
            hend = min(hstart + hspan, in_h)  # 先以未推进的 start 定 end
            wend = min(wstart + wspan, in_w)
            while hstart < 0:  # 负起点按 dilation 逐格推进（非 clamp，V3 待验证）
                hstart += dil_h
            while wstart < 0:
                wstart += dil_w
            # −Inf 哨兵：bitcast 位模式路线（V2 待验证）；空窗零迭代时直写
            maxval = cb.simt.bitcast(
                dtypes.uint32(F32_NEG_INF_BITS), dtype=dtypes.float32
            )
            maxidx = hstart * in_w + wstart  # 空窗 mask 初值口径 = golden.py
            base = nc * in_h * in_w  # (n,c) 平面基址，int64 域防溢出
            for hh in range(hstart, hend, dil_h):  # 空区间零迭代 = 空窗短路
                for ww in range(wstart, wend, dil_w):
                    val = x[base + hh * in_w + ww]
                    if cb.const_expr(x.dtype != dtypes.float32):
                        val = cb.simt.cast(
                            val, dtype=dtypes.float32
                        )  # half→fp32 升位比较（V2）
                    # NaN 优先 + 平局首遇（严格大于才替换）；禁 simt.fmax（V1）
                    if (val > maxval) or cb.simt.isnan(val):
                        maxval = val
                        maxidx = hh * in_w + ww  # 批次内线性索引 h*W+w
            y[i] = maxval  # 出口按输出 dtype 落型（隐式 cast 路径核对，V2）
            argmax[i] = maxidx


@host
def max_pool_with_argmax(
    x: Tensor,
    y: Tensor,
    argmax: Tensor,
    params: Tensor,
    cores: cb.Constexpr[int],
) -> None:
    """host 入口：单路径正向 launch（grid-stride 免核间协调，空输出直接不发起）。

    x/y/argmax 以 1D 平铺视图传入（numel 分别为 N*C*H*W 与 N*C*outH*outW）；
    params 由调用方构图期打包为 torch int64 张量（发布前完成 host-to-device
    初始化，scatter_elements _cached_params 先例）；多 dtype/布局/索引档实例
    经 cb.compile + lru_cache 管理（缓存键 = 路径/shape/dtype/cores，
    kernel-entrance §3）。
    """
    if y.shape[0] > 0:  # dim3(0) 非法，空输出不 launch
        _max_pool_with_argmax_simt[cb.dim3(cores), cb.dim3(THREADS)](
            x, y, argmax, params
        )
