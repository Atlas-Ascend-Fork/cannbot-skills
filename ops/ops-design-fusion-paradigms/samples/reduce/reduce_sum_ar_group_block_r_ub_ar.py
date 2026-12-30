# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""
numpyIR demo: ReduceSum（AR pattern，通用 tiling：block 优先切 A，ub 按 UB 容量自动算）

本文件场景（blockR_ubAR）:
    - AR pattern，全核同步，多核切 R，ub 同时切 A 和 R（R 轴多核切完剩下的）
    - 输入 shape=(10, 10240)：block 既切 A 也切 R（a=10, r=6，共 60 核不满 64）

通用 tiling 规则:
    - block 切分自动决策：优先切 A（normal），A 不够切 R（reduce），允许不满核
    - 切了 R 轴（block_dim_r > 1）则全核同步（workspace + 二阶段归约），否则各核独立
    - UB 切分自动决策：优先 R 全载，A 占剩余容量；R 全载不下才切 R

流水线:
    numpyIR（IR 类） -> axes 推导 pattern + 预处理 -> TilingData -> CPU 模拟对拍

命名规则: 见 rule.md
"""

import sys
from dataclasses import dataclass

import numpy as np

DTYPE = np.float32
UB_SIZE_BYTES = 256 * 1024


# ============================ host / kernel 标注装饰器（纯透传，无运行时语义） ============================
def host(fn):
    """@host：标注 host 侧函数（预处理、tiling 计算）。"""
    return fn


def kernel(fn):
    """@kernel：标注 kernel 侧函数（buffer 初始化、搬入/计算/搬出）。"""
    return fn


class NumpyIR:
    """ReduceSum（AR pattern，通用 tiling）。"""

    @dataclass
    class TilingData:
        """切分参数（A / R 双轴）。

        - block_dim_a/r: 多核切分份数（优先切 A，不够切 R，允许不满核）
        - main_a / tail_a: A 轴多核主块 / 尾块长度
        - main_r / tail_r: R 轴多核主块 / 尾块长度
        - ub_inner_a / r : UB 每片大小（按 UB 容量自动算）
        - ub_outer_a / r : UB 外层循环次数
        """

        block_dim_a: int
        block_dim_r: int
        main_a: int
        tail_a: int
        main_r: int
        tail_r: int
        ub_inner_a: int
        ub_inner_r: int
        ub_outer_a: int
        ub_outer_r: int

    def __init__(
        self, shape, axes, block_dim, ub_size_bytes=UB_SIZE_BYTES, dtype=DTYPE
    ):
        self.orig_shape = tuple(shape)
        self.orig_axes = list(axes)

        shape, pattern = self.preprocess(self.orig_shape, self.orig_axes)
        self.shape = shape
        self.pattern = pattern

        self.a_axes = tuple(i for i, p in enumerate(pattern) if p == "A")
        self.r_axes = tuple(i for i, p in enumerate(pattern) if p == "R")
        self.a_len = (
            int(np.prod([shape[i] for i in self.a_axes], dtype=np.int64))
            if self.a_axes
            else 1
        )
        self.r_len = (
            int(np.prod([shape[i] for i in self.r_axes], dtype=np.int64))
            if self.r_axes
            else 1
        )

        # 支持 AR（单 A 单 R）或 R（全量 reduce，a_len 视为 1）
        is_ar = len(self.a_axes) == 1 and len(self.r_axes) == 1 and pattern == "AR"
        is_full = len(self.a_axes) == 0 and len(self.r_axes) == 1 and pattern == "R"
        if not (is_ar or is_full):
            raise NotImplementedError(
                f"当前 demo 仅支持单 A + 单 R 的 AR，或全量 reduce R，预处理后 "
                f"pattern='{pattern}' shape={shape}"
            )

        self.dtype = dtype
        self.block_dim = block_dim
        self.ub_size_bytes = ub_size_bytes

        self.tiling = self.compute_tiling()

    # ---- 预处理（@host）----
    @host
    def preprocess(self, shape, axes):
        """根据 ReduceSum 的 axes 推导 pattern，再做预处理。"""
        ndim = len(shape)
        axes = set(int(a) % ndim for a in axes)
        pattern = "".join("R" if i in axes else "A" for i in range(ndim))

        filtered = [(int(s), p) for s, p in zip(shape, pattern) if int(s) != 1]

        out_shape, out_pattern = [], []
        for s, p in filtered:
            if out_pattern and out_pattern[-1] == p:
                out_shape[-1] *= s
            else:
                out_shape.append(s)
                out_pattern.append(p)

        return tuple(out_shape), "".join(out_pattern)

    # ---- TilingData（@host）----
    @host
    def compute_tiling(self) -> TilingData:
        a_len, r_len = self.a_len, self.r_len
        block_dim = self.block_dim
        ub_cap = self.ub_size_bytes // np.dtype(self.dtype).itemsize

        # ① block 切分：优先切 A，不够切 R（允许不满核）
        block_dim_a = min(block_dim, a_len)
        block_dim_r = block_dim // block_dim_a

        # ② 主尾块
        main_a = (a_len + block_dim_a - 1) // block_dim_a
        tail_a = a_len - (block_dim_a - 1) * main_a
        main_r = (r_len + block_dim_r - 1) // block_dim_r
        tail_r = r_len - (block_dim_r - 1) * main_r

        # ③ UB 切分：优先 R 全载，A 占剩余容量；R 全载不下才切 R
        ub_inner_r = min(main_r, ub_cap)
        ub_inner_a = max(1, min(main_a, ub_cap // ub_inner_r))
        ub_outer_a = (main_a + ub_inner_a - 1) // ub_inner_a
        ub_outer_r = (main_r + ub_inner_r - 1) // ub_inner_r

        return NumpyIR.TilingData(
            block_dim_a,
            block_dim_r,
            main_a,
            tail_a,
            main_r,
            tail_r,
            ub_inner_a,
            ub_inner_r,
            ub_outer_a,
            ub_outer_r,
        )

    # ---- buffer 初始化（@kernel）----
    @kernel
    def init_buffer(self):
        ia = self.tiling.ub_inner_a
        ir = self.tiling.ub_inner_r
        self.ub_x = np.empty(
            (ia, ir), dtype=self.dtype
        )  # 搬入分片 [ub_inner_a, ub_inner_r]
        self.ub_partial = np.empty(
            (ia,), dtype=self.dtype
        )  # 每片 reduce 结果 [ub_inner_a]
        self.ub_sum = np.empty(
            (self.tiling.main_a,), dtype=self.dtype
        )  # 每核 A 段累加器 [main_a]
        # 二阶段 workspace 搬入 [block_dim_r, main_a]（group 场景固定申请）
        self.ub_workspace = np.empty(
            (self.tiling.block_dim_r, self.tiling.main_a), dtype=self.dtype
        )

    # ---- 搬运封装（membase，@kernel）----
    @kernel
    def data_copy_gm_to_ub_movealignv2(
        self, ub_dst, gm_src, length_a, length_r, offset_a, offset_r
    ):
        """GM→UB 搬入（MoveAlignV2）：gm_src[oa:oa+la, or_:or_+lr] → ub_dst[:la, :lr]。"""
        end_a = offset_a + length_a
        end_r = offset_r + length_r
        ub_dst[:length_a, :length_r] = gm_src[offset_a:end_a, offset_r:end_r]

    @kernel
    def data_copy_ub_to_gm_movealignv2(self, gm_dst, ub_src, length):
        """UB→GM 搬出（MoveAlignV2）：ub_src[:length] → gm_dst[:length]。"""
        gm_dst[:length] = ub_src[:length]

    # ---- simulate_kernel 入口（@kernel）----
    @kernel
    def simulate_kernel(self, gm_x):
        a_len, r_len = self.a_len, self.r_len
        t = self.tiling
        block_dim_a = t.block_dim_a
        block_dim_r = t.block_dim_r
        main_a = t.main_a
        main_r = t.main_r
        ub_inner_a = t.ub_inner_a
        ub_inner_r = t.ub_inner_r

        # GM buffer 分配（group 场景固定使用 workspace）
        gm_y = np.empty((a_len,), dtype=self.dtype)
        gm_workspace = np.empty((block_dim_a, block_dim_r, main_a), dtype=self.dtype)

        # ================================================================
        # 一阶段：扁平 block 循环（block_idx 经 divmod 分解成 A/R 维坐标）
        # ================================================================
        block_num = block_dim_a * block_dim_r
        for block_idx in range(block_num):
            # UB buffer 初始化
            self.init_buffer()
            ba, br = divmod(block_idx, block_dim_r)
            offset_a = ba * main_a
            length_a = min(main_a, a_len - offset_a)  # A 尾块 tail
            ub_outer_a = (length_a + ub_inner_a - 1) // ub_inner_a
            offset_r = br * main_r
            length_r = min(main_r, r_len - offset_r)  # R 尾块 tail
            ub_outer_r = (length_r + ub_inner_r - 1) // ub_inner_r

            # 本核 A 段累加器清零
            self.ub_sum[:] = 0.0

            # ---- UB 二维切：A 轴 + R 轴 ----
            for i in range(ub_outer_a):
                oa = i * ub_inner_a
                la = min(ub_inner_a, length_a - oa)  # A 片长（尾片 tail）

                for k in range(ub_outer_r):
                    or_ = k * ub_inner_r
                    lr = min(ub_inner_r, length_r - or_)  # R 片长（尾片 tail）

                    # CopyIn（membase）
                    self.data_copy_gm_to_ub_movealignv2(
                        self.ub_x, gm_x, la, lr, offset_a + oa, offset_r + or_
                    )
                    # Compute（regbase）：reduce R（非 VF 链，平铺）
                    self.ub_partial[:la] = self.ub_x[:la, :lr].sum(axis=-1)
                    sum_end = oa + la
                    self.ub_sum[oa:sum_end] += self.ub_partial[:la]

            # CopyOut（membase）：partial 写 workspace
            gm_workspace[ba, br, :length_a] = self.ub_sum[:length_a]

        # ================================================================
        # 二阶段归约（group 场景固定，全核同步；串行模拟隐含 SyncAll）
        # ================================================================
        for ba in range(block_dim_a):
            self.init_buffer()
            offset_a = ba * main_a
            length_a = min(main_a, a_len - offset_a)

            # CopyIn（membase）：workspace[ba] 搬入 ub_workspace
            self.data_copy_gm_to_ub_movealignv2(
                self.ub_workspace, gm_workspace[ba], block_dim_r, main_a, 0, 0
            )
            # Compute（regbase）：沿 block_dim_r 轴 reduce
            self.ub_sum[:length_a] = self.ub_workspace[:block_dim_r, :length_a].sum(
                axis=0
            )
            # CopyOut（membase）
            end_a = offset_a + length_a
            self.data_copy_ub_to_gm_movealignv2(
                gm_y[offset_a:end_a], self.ub_sum, length_a
            )

        return gm_y


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    rng = np.random.default_rng(42)
    shape = (10, 10240)  # A=10 < 64，既切 A 也切 R
    axes = [1]  # 减最后一轴（R 轴），推导 pattern="AR"
    block_dim = 64

    gm_x = rng.standard_normal(shape).astype(DTYPE)

    ir = NumpyIR(shape, axes, block_dim)

    gm_y = ir.simulate_kernel(gm_x)

    print(f"shape        : {shape}")
    print(f"block_dim  : a={ir.tiling.block_dim_a}, r={ir.tiling.block_dim_r}")
    print(f"ub_inner     : a={ir.tiling.ub_inner_a}, r={ir.tiling.ub_inner_r}")
    print(f"ub_outer     : a={ir.tiling.ub_outer_a}, r={ir.tiling.ub_outer_r}")
    print(f"output shape : {gm_y.shape}")
    ref = np.sum(gm_x, axis=tuple(axes))
    print(
        "allclose vs np.sum(axis=r_axes):", np.allclose(gm_y, ref, rtol=1e-4, atol=1e-5)
    )


if __name__ == "__main__":
    main()
