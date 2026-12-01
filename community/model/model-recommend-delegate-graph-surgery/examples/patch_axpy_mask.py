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

"""axpy 前置物化链删除: rsub(1-mask) 不再经过 to(bool)->expand->to(f32)。

背景 (GE dump 观察): 转图后 36 个 Axpy 中 24 个为 softmax 前 mask 加法,
其 mask 侧保留了 Cast_f32(BroadcastTo_bool(Cast_bool(mask[1,L]), Pack)) 物化链
—— PyTorch expand 零拷贝视图被 GE 物化成完整数据复制 (bool+f32 两份全量)。
Axpy/AddV2/MulV2 均原生支持广播, 物化链冗余。

pt2 侧对应结构 (每 site):
  R   = reshape(mask_f32[1,L])            # float32
  B   = to.dtype(R, bool)                 # [1,L]
  E   = expand.default(B, [dim, L])       # [u,L]   <- 广播物化 (GE BroadcastTo)
  F1  = to.dtype(E, float32)              # [u,L]
  F2  = to.dtype(to.device(F1), float32)  # no-op 链
  rs  = rsub.Scalar(F2, 1)                # 1-mask
  改写: rs.args[0] = R  (rsub 直接吃 [1,L] float mask, 标量减法天然广播)
  下游 unsqueeze/mul meta 同步 dim0 -> 1; add/softmax 广播结果 shape 不变。
  死链 (B/E/F1/F2 及其专属上游) DCE。

数值: mask 实测仅 0/1 (input/inputs.npz 9 个 mask unique 均为 {0,1}),
bool roundtrip 恒等, 标量广播逐位等价 —— eager 输出与原版完全一致。

用法: python3 patch_axpy_mask.py <in.pt2> [out.pt2]
"""

import os
import sys

os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")

import torch
from torch._subclasses.fake_tensor import FakeTensorMode

_ADD = torch.ops.aten.add.Tensor
_EXPAND = torch.ops.aten.expand.default
_TO = torch.ops.aten.to.dtype
_TO_DEV = torch.ops.aten.to.device
_RSUB = torch.ops.aten.rsub.Scalar


def _tname(t):
    return str(t).split("(")[0].replace("torch.ops.aten.", "")


def _is_float_to(n, dt=torch.float32):
    return n.op == "call_function" and n.target is _TO and n.args[1] == dt


def _dce(graph) -> int:
    removed = 0
    while True:
        dead = [n for n in graph.nodes if n.op == "call_function" and not n.users]
        if not dead:
            return removed
        for n in reversed(dead):
            graph.erase_node(n)
            removed += 1


def patch_axpy_mask(ep) -> tuple[int, int]:
    g = ep.graph
    patched = 0
    fake_mode = FakeTensorMode(allow_non_fake_inputs=True)

    def fake_like(old, new_shape=None):
        if new_shape is None:
            new_shape = tuple(int(d) for d in old.shape)
        return fake_mode.from_tensor(torch.empty(tuple(new_shape), dtype=old.dtype))

    for rs in list(g.nodes):
        if rs.op != "call_function" or rs.target is not _RSUB:
            continue
        if rs.args[1] != 1:
            continue
        x = rs.args[0]
        # 沿 no-op cast 链下钻到 expand; 链上任何 to.dtype 真实改变 dtype 的
        # 转换 (如 fp32->fp16 往返, 值有损) 都使改写非逐位等价, 跳过该 site
        e = x
        hop_ok = True
        while e.op == "call_function" and e.target in (_TO, _TO_DEV):
            if e.target is _TO and e.args[1] is not torch.float32:
                hop_ok = False
                break
            e = e.args[0]
        if not hop_ok:
            continue
        if not (e.op == "call_function" and e.target is _EXPAND):
            continue
        b = e.args[0]
        if not (
            b.op == "call_function" and b.target is _TO and b.args[1] is torch.bool
        ):
            continue
        r = b.args[0]
        rv = r.meta.get("val")
        xv = x.meta.get("val")
        # rv 与 xv 均须为 float32: 确保下钻的 to 链确实是无操作 cast,
        # 否则改写会静默改变 rsub 输出 dtype (伪等价改写)
        if not (
            isinstance(rv, torch.Tensor)
            and isinstance(xv, torch.Tensor)
            and rv.dtype == torch.float32
            and xv.dtype == torch.float32
            and rv.dim() == xv.dim()
        ):
            continue
        # rsub 直接吃 float mask (reshape [1,L])
        rs.args = (r,) + tuple(rs.args[1:])

        # 下游 meta 修正: 手工将 expand 维 (dim0) u -> 1, 只覆盖 rsub/unsqueeze/mul;
        # add(广播)/softmax 结果形状由另一操作数主导, meta 不变。
        with fake_mode:
            rs.meta["val"] = fake_like(rv)
            for u in rs.users:
                if u.op != "call_function" or not isinstance(
                    u.meta.get("val"), torch.Tensor
                ):
                    continue
                uo = u.meta["val"]
                u.meta["val"] = fake_like(uo, (1,) + tuple(uo.shape[1:]))
                for w in u.users:
                    if w.op != "call_function" or not isinstance(
                        w.meta.get("val"), torch.Tensor
                    ):
                        continue
                    wo = w.meta["val"]
                    # 仅当另一操作数是标量 (非 Node) 时形状随之变化, 否则停
                    other = [a for a in w.args if a is not u]
                    if all(not isinstance(a, torch.fx.Node) for a in other):
                        w.meta["val"] = fake_like(wo, (1,) + tuple(wo.shape[1:]))
        patched += 1

    removed = _dce(g)
    g.lint()
    ep.graph_module.recompile()
    return patched, removed


def main(argv=None) -> int:
    argv = argv or sys.argv[1:]
    in_path = argv[0]
    out_path = (
        argv[1] if len(argv) > 1 else (os.path.splitext(in_path)[0] + "_axpy.pt2")
    )
    print(f"[patch] load: {in_path}")
    ep = torch.export.load(in_path)
    n, d = patch_axpy_mask(ep)
    print(f"[patch] rsub(1-mask) 物化链删除: {n} 处; DCE 删除 {d} 个节点")
    if n == 0:
        print("[patch] 警告: 没匹配到 mask expand 物化链")
        return 1
    torch.export.save(ep, out_path)
    print(f"[patch] saved: {out_path} ({os.path.getsize(out_path)} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
