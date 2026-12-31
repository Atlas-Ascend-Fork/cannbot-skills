# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with
# the License.
# THIS SOFTWARE IS PROVIDED BY ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


"""单核 UB 归并排序：vbitsort 分组排序后按 4 路归并树合并。"""

import cannbotdsl as cb
from cannbotdsl import reg

from merge import (
    align_up,
    build_keys,
    merge_tree_plan,
    run_merge_tree,
    sort_groups,
)
from radix import LOCAL_RADIX_THREADS
from sort_common import dtype_bytes, ordered_key


@cb.kernel
class MergeOneCore:
    """每核逐行排序；width 是单行容量（按 64 条记录对齐）。"""

    def __init__(self, dtype, width, descending, ordered_keys=False):
        self.dtype = dtype
        self.width = int(width)
        self.descending = descending
        self.size = dtype_bytes(dtype)
        self.passes = 1 if self.size == 2 else 2
        self.wide = self.size == 4
        self.numeric_float = dtype == cb.dtypes.float32 and not ordered_keys
        self.plan = merge_tree_plan(self.width)
        self.load_width = align_up(self.width, 256) if self.size == 2 else self.width
        u32, f32 = cb.dtypes.uint32, cb.dtypes.float32
        raw_words = self.load_width * self.size // 4
        self.raw = cb.Buffer(cb.MemLoc.UB, u32, cb.make_layout((raw_words,)))
        self.raw_f = self.raw.view(f32)
        self.key = cb.Buffer(cb.MemLoc.UB, u32, cb.make_layout((self.load_width,)))
        self.ord = cb.Buffer(cb.MemLoc.UB, u32, cb.make_layout((self.load_width,)))
        self.rec_a = cb.Buffer(cb.MemLoc.UB, f32, cb.make_layout((2 * self.width,)))
        self.rec_b = cb.Buffer(cb.MemLoc.UB, f32, cb.make_layout((2 * self.width,)))
        self.result = self.rec_a if len(self.plan) % 2 == 0 else self.rec_b
        # scores/ids 借用 rec_b；vbitsort 写 rec_a，不重叠。
        self.scores = self.rec_b[self.width:2 * self.width]
        self.ids = self.rec_b.view(u32)[0:self.width]

    @cb.jit
    def _load_raw(self, x, row_base, total):
        raw = cb.from_tensor(self.raw, self.dtype, cb.make_layout((self.load_width,)))
        cb.mem_copy(raw[0:total], x[row_base:row_base + total])
        cb.vec_pipe_barrier(cb.PIPE.ALL)

    @cb.jit
    def _load_vector(self, x, row_base, total):
        self._load_raw(x, row_base, total)
        if not self.numeric_float:
            build_keys(self.raw, self.key, self.load_width, self.dtype, self.descending)

    @cb.jit
    def _load(self, x, row_base, inner, total):
        if inner == 1:
            self._load_vector(x, row_base, total)
        else:
            with cb.vf(mode="simt", thread=LOCAL_RADIX_THREADS):
                tid = cb.dtypes.int32(cb.simt.thread_idx()[0])
                for axis in range(tid, total, LOCAL_RADIX_THREADS):
                    key = ordered_key(
                        x[row_base + cb.dtypes.int64(axis) * inner],
                        self.dtype,
                        self.descending,
                    )
                    self.key[axis] = cb.dtypes.uint32(key)

    @cb.jit
    def _score(self, total, p: cb.Constexpr[int]):
        u32, i32, f32 = cb.dtypes.uint32, cb.dtypes.int32, cb.dtypes.float32
        with cb.vf(mode="simd"):
            dense = reg.create_mask(elem_bits=32)
            counter = reg.mask_counter(total)
            lane = reg.varange(0, i32)
            pad = reg.vneg(
                reg.vreinterpret(reg.vdups(0x7F800000, u32), f32), mask=dense
            )
            for seg in range(self.width // 64):
                valid, counter = reg.update_mask(counter, elem_bits=32)
                position = reg.vreinterpret(lane, u32)
                if cb.const_expr(p > 0):
                    position = reg.vload(self.ord, seg * 64)
                k = reg.vload(self.key, seg * 64)
                if cb.const_expr(p > 0):
                    k = reg.vgather(self.key, position, mask=valid)
                if cb.const_expr(self.wide):
                    k = reg.vbitwise_and(
                        reg.vshr(k, 16 * (p % 2), mask=valid),
                        reg.vdups(0xFFFF, u32),
                        mask=valid,
                    )
                value = reg.vneg(
                    reg.vcast(reg.vreinterpret(k, i32), f32, mask=valid),
                    mask=valid,
                )
                reg.vstore(
                    self.scores,
                    seg * 64,
                    reg.vselect(value, pad, cond_mask=valid),
                    dense,
                )
                if cb.const_expr(p == 0):
                    reg.vstore(
                        self.ids,
                        seg * 64,
                        reg.vselect(
                            reg.vreinterpret(lane, u32),
                            reg.vdups(0, u32),
                            cond_mask=valid,
                        ),
                        dense,
                    )
                else:
                    reg.vstore(self.ids, seg * 64, position, dense)
                lane = reg.vadds(lane, i32(64), mask=dense)

    @cb.jit
    def _score_numeric(self, total):
        u32, i32, f32 = cb.dtypes.uint32, cb.dtypes.int32, cb.dtypes.float32
        with cb.vf(mode="simd"):
            dense = reg.create_mask(elem_bits=32)
            counter = reg.mask_counter(total)
            lane = reg.varange(0, i32)
            pad = reg.vneg(
                reg.vreinterpret(reg.vdups(0x7F800000, u32), f32), mask=dense
            )
            for seg in range(self.width // 64):
                valid, counter = reg.update_mask(counter, elem_bits=32)
                value = reg.vload(self.raw_f, seg * 64)
                if not self.descending:
                    value = reg.vneg(value, mask=valid)
                reg.vstore(
                    self.scores,
                    seg * 64,
                    reg.vselect(value, pad, cond_mask=valid),
                    dense,
                )
                reg.vstore(
                    self.ids,
                    seg * 64,
                    reg.vselect(
                        reg.vreinterpret(lane, u32),
                        reg.vdups(0, u32),
                        cond_mask=valid,
                    ),
                    dense,
                )
                lane = reg.vadds(lane, i32(64), mask=dense)

    @cb.jit
    def _sort(self):
        cb.vec_pipe_barrier(cb.PIPE.ALL)
        sort_groups(self.rec_a, self.scores, self.ids, self.width)
        cb.vec_pipe_barrier(cb.PIPE.ALL)
        run_merge_tree(self.rec_a, self.rec_b, self.plan)

    @cb.jit
    def _extract(self):
        u32 = cb.dtypes.uint32
        with cb.vf(mode="simd"):
            dense = reg.create_mask(elem_bits=32)
            for seg in range(self.width // 64):
                _scores, index = reg.vload_deinterleave(self.result, seg * 128)
                reg.vstore(self.ord, seg * 64, reg.vreinterpret(index, u32), dense)

    @cb.jit
    def _write_vector(self, values, indices, row_base, total):
        u32 = cb.dtypes.uint32
        out_idx = self.rec_b.view(u32)
        out_val = self.rec_a.view(u32)
        with cb.vf(mode="simd"):
            dense = reg.create_mask(elem_bits=32)
            zero = reg.vdups(0, u32)
            one = reg.vdups(1, u32)
            for seg in range(self.width // 64):
                reg.vstore_interleave(
                    out_idx, 128 * seg, reg.vload(self.ord, 64 * seg), zero
                )
            if self.size == 2:
                low = reg.vdups(0xFFFF, u32)
                for m in range(self.load_width // 128):
                    even, odd = reg.vload_deinterleave(self.ord, 128 * m)
                    we = reg.vgather(
                        self.raw, reg.vshr(even, 1, mask=dense), mask=dense
                    )
                    wo = reg.vgather(
                        self.raw, reg.vshr(odd, 1, mask=dense), mask=dense
                    )
                    we = reg.vselect(
                        reg.vshr(we, 16, mask=dense),
                        reg.vbitwise_and(we, low, mask=dense),
                        cond_mask=reg.vnes(
                            reg.vbitwise_and(even, one, mask=dense), 0, mask=dense
                        ),
                    )
                    wo = reg.vselect(
                        reg.vshr(wo, 16, mask=dense),
                        reg.vbitwise_and(wo, low, mask=dense),
                        cond_mask=reg.vnes(
                            reg.vbitwise_and(odd, one, mask=dense), 0, mask=dense
                        ),
                    )
                    word = reg.vbitwise_or(reg.vshl(wo, 16, mask=dense), we, mask=dense)
                    reg.vstore(out_val, 64 * m, word, dense)
            else:
                for seg in range(self.width // 64):
                    g = reg.vgather(self.raw, reg.vload(self.ord, seg * 64), mask=dense)
                    reg.vstore(out_val, seg * 64, g, dense)
        cb.vec_pipe_barrier(cb.PIPE.ALL)
        layout = cb.make_layout((self.width,))
        idx_view = cb.from_tensor(out_idx, cb.dtypes.uint64, layout)
        val_view = cb.from_tensor(out_val, self.dtype, layout)
        cb.mem_copy(indices[row_base:row_base + total], idx_view[0:total])
        cb.mem_copy(values[row_base:row_base + total], val_view[0:total])

    def __call__(
        self,
        x: cb.Tensor,
        values: cb.Tensor,
        indices: cb.Tensor,
        rows: cb.dtypes.int64,
        length: cb.dtypes.int64,
        inner: cb.dtypes.int64,
        blocks: cb.dtypes.int64,
    ):
        if self.load_width > self.width:
            with cb.vf(mode="simd"):
                zero = reg.vdups(0, cb.dtypes.uint32)
                for seg in range(self.load_width // 64):
                    reg.vstore(self.ord, seg * 64, zero, reg.create_mask(elem_bits=32))
        for row in range(cb.get_block_idx(), rows, blocks):
            total = cb.dtypes.int32(length)
            row_base = row // inner * length * inner + row % inner
            if self.numeric_float and inner == 1:
                self._load_raw(x, row_base, total)
                self._score_numeric(total)
                self._sort()
                self._extract()
            else:
                self._load(x, row_base, inner, total)
                for p in cb.range_constexpr(self.passes):
                    self._score(total, p)
                    self._sort()
                    self._extract()
            cb.vec_pipe_barrier(cb.PIPE.ALL)
            if inner == 1:
                self._write_vector(values, indices, row_base, cb.dtypes.int64(length))
            else:
                with cb.vf(mode="simt", thread=LOCAL_RADIX_THREADS):
                    tid = cb.dtypes.int32(cb.simt.thread_idx()[0])
                    for axis in range(tid, total, LOCAL_RADIX_THREADS):
                        original = cb.dtypes.int64(self.ord[axis])
                        destination = row_base + cb.dtypes.int64(axis) * inner
                        values[destination] = x[row_base + original * inner]
                        indices[destination] = original
