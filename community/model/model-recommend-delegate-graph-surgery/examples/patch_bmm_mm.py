#!/usr/bin/env python3
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""广播型 bmm 降维成普通 GEMM (bmm→mm): 彻底消除 GE 的广播 B 物化。

背景: bmmfp16 后, 48 个 matmul 仍是 [N,1,K]x[1,K,M] 广播形态, GE BatchMatMulV3
仍会把 B 复印成 [N,K,M] 逐 tile 搬入 (fp16 后字节减半但仍在)。
数学上 [N,1,K]x[1,K,M] ≡ [N,K]x[K,M] 普通 GEMM: B 只装一次, 无广播。
新增的 reshape 开销 (N,1,K)->(N,K) 与出 (N,M)->(N,1,M) 的字节比广播 B 小
K 倍 (K=16/24/128/256/300)。

匹配: A [N,1,K] x B [1,K,M] (N>1), 只动广播型 (bmmfp16 后为 fp16;
物化 B [N,50,16] 的 24 个不动)。

改动 (对每个匹配的 matmul):
  1. 插 reshape(A, (N,K));  B 插 reshape(B, (K,M)) (同源共享一份)
  2. matmul 节点原地改 2D 调用 -> (N,M)
  3. 插 reshape(out, (N,1,M)) 接回原消费者, 下游形状不变

用法: python3 patch_bmm_mm.py <in.pt2> [out.pt2]
"""

import os
import sys

os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")

import torch

_MM = torch.ops.aten.matmul.default
_RE = torch.ops.aten.reshape.default


def _val(n):
    v = n.meta.get("val")
    return v if isinstance(v, torch.Tensor) else None


def patch_bmm_mm(ep) -> tuple[int, int]:
    g = ep.graph
    patched = 0
    b2d_cache = {}

    for mm in list(g.nodes):
        if mm.op != "call_function" or mm.target is not _MM:
            continue
        a, b = mm.args
        va, vb = _val(a), _val(b)
        if va is None or vb is None:
            continue

        # 符号维 (norm 图运行期分支行数 u) 参与布尔比较会触发数据依赖求值,
        # 全部走静态类型判断; 符号只做同对象比较
        def _eq(x, y):
            if isinstance(x, int) and isinstance(y, int):
                return x == y
            return x is y  # 同一 SymInt 对象

        sa, sb = va.shape, vb.shape
        if not (
            va.dim() == 3
            and vb.dim() == 3
            and isinstance(sa[1], int)
            and sa[1] == 1
            and isinstance(sb[0], int)
            and sb[0] == 1
            and _eq(sa[-1], sb[1])
        ):
            continue  # 只动 [N,1,K] x [1,K,M] 广播型
        rows = sa[0]
        if isinstance(rows, int) and not (rows > 1):
            continue  # 静态 N==1 无收益; 符号 N 直接接受
        # K/K2/M 将作为字面量写入 reshape 常量, 必须是静态 int:
        # SymInt 会被 FX 当字面量渲染, recompile 生成自由名 NameError
        # 或静默固化成 trace 常量, md5 对拍均无法发现
        k_dim, k2_dim, m_dim = sa[-1], sb[1], sb[-1]
        if not all(isinstance(x, int) for x in (k_dim, k2_dim, m_dim)):
            continue

        # A -> (N,K)
        with g.inserting_after(a):
            a2d = g.call_function(_RE, (a, (-1, k_dim)), {})
            a2d.meta["val"] = va.reshape(-1, k_dim)

        # B -> (K,M) 同源共享
        if b not in b2d_cache:
            with g.inserting_after(b):
                nb = g.call_function(_RE, (b, (k2_dim, m_dim)), {})
                nb.meta["val"] = vb.reshape(k2_dim, m_dim)
            b2d_cache[b] = nb
        b2d = b2d_cache[b]

        # matmul 原地改 2D
        mm.args = (a2d, b2d)
        mm.meta["val"] = a2d.meta["val"] @ b2d.meta["val"]

        # 出 (N,M) -> (N,1,M)
        with g.inserting_after(mm):
            out3d = g.call_function(_RE, (mm, (-1, 1, m_dim)), {})
            out3d.meta["val"] = mm.meta["val"].reshape(-1, 1, m_dim)
        for u in list(mm.users):
            if u is not out3d:
                u.replace_input_with(mm, out3d)
        patched += 1

    if patched:
        g.lint()
        ep.graph_module.recompile()
    return patched, len(b2d_cache)


def main(argv=None) -> int:
    argv = argv or sys.argv[1:]
    if len(argv) < 1:
        print(__doc__)
        return 1
    in_path = argv[0]
    out_path = (
        argv[1] if len(argv) > 1 else (os.path.splitext(in_path)[0] + "_bmm2d.pt2")
    )
    print(f"[patch] load: {in_path}")
    ep = torch.export.load(in_path)
    n, ncast = patch_bmm_mm(ep)
    print(f"[patch] 广播型 bmm 降维 2D GEMM: {n} 处 (B reshape 去重后 {ncast} 份)")
    if n == 0:
        print("[patch] 警告: 没匹配到广播型 matmul")
        return 1
    torch.export.save(ep, out_path)
    print(f"[patch] saved: {out_path} ({os.path.getsize(out_path)} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
