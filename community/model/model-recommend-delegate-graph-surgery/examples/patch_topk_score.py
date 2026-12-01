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

"""topk(key) -> topk(score): 删除 key=score*L+rev 编码链, 位置解码改用 indices。

前提假设 (对拍验证): topk 对相等值的平局裁决按低索引优先 (稳定),
与 key 编码的 rev 等价 —— topk(key).indices == topk(score).indices。
另: 有效性改写 ge(key>=L)->ge(score>=1) 仅当 score 为整数值域时等价
(score 可取小数时, round(score*L+rev) 可能进位跨越阈值); 运行前先核对
score 值域 (如打印 unique 确认离散整数), 非整数域需对齐阈值后改写。

改动 (每个 2D 大 topk, k=50):
  1. topk 输入: add(mul(score,L), rsub(arange,L-1))  ->  score
  2. 位置解码链 round->to.int32->remainder(L)->rsub(L-1)->to.int64 整链废弃,
     消费者 (embedding 查表) 改接 topk 的 indices (本就存在, int64)
  3. 有效性 ge(round(key).int>=L)  ->  ge(score>=1)   [key>=L ⟺ score>=1,
     前提: score 为整数值域 (见上)]
  4. DCE 清死节点

用法: python3 patch_topk_score.py <in.pt2> [out.pt2]
"""

import operator
import os
import sys

os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")

import torch

_TOPK = torch.ops.aten.topk.default
_TO = torch.ops.aten.to.dtype
_ADD_T = torch.ops.aten.add.Tensor
_MUL_T = torch.ops.aten.mul.Tensor
_RSUB_S = torch.ops.aten.rsub.Scalar
_ARANGE = torch.ops.aten.arange.default
_ROUND = torch.ops.aten.round.default
_GE_S = torch.ops.aten.ge.Scalar
_REM_S = torch.ops.aten.remainder.Scalar
_GETITEM = operator.getitem


def _is_2d(n):
    v = n.meta.get("val")
    return isinstance(v, torch.Tensor) and v.dim() == 2


def _match_key(inp):
    """识别 key = add(mul(score,L), rsub(arange,L-1)), 返回 (score, L) 或 None。"""
    if inp.op != "call_function" or inp.target is not _ADD_T:
        return None
    for lhs, rhs in (inp.args, inp.args[::-1]):
        # rhs 必须是 rsub.Scalar(arange, L-1)
        if not (rhs.op == "call_function" and rhs.target is _RSUB_S):
            continue
        if not (lhs.op == "call_function" and lhs.target is _MUL_T):
            continue
        s, lv = lhs.args
        if not isinstance(s, torch.fx.Node) or not isinstance(lv, int):
            continue
        if not (
            rhs.args[0].op == "call_function"
            and rhs.args[0].target is _ARANGE
            and rhs.args[1] == lv - 1
        ):
            continue
        return s, lv
    return None


def _sole_user(node, target):
    """取 node 的唯一用户且 target 匹配; 用户不唯一或 target 不符返回 None。

    解码链每个中间节点被多消费时 (如 top-50 分数另作输出), 改写会静默
    改变其他消费者拿到的语义, 故全部跳过。
    """
    users = list(node.users)
    if len(users) != 1 or users[0].target is not target:
        return None
    return users[0]


def patch_topk_score(ep) -> tuple[int, int]:
    g = ep.graph
    patched = 0
    dce = 0

    for t in list(g.nodes):
        if t.op != "call_function" or t.target is not _TOPK:
            continue
        if len(t.args) < 3 or not _is_2d(t.args[0]):
            continue
        m = _match_key(t.args[0])
        if m is None:
            continue
        score, seq_len = m

        # 找 values(idx=0) / indices(idx=1) 两个 getitem
        val_n = idx_n = None
        for u in t.users:
            if u.op == "call_function" and u.target is _GETITEM:
                if u.args[1] == 0:
                    val_n = u
                elif u.args[1] == 1:
                    idx_n = u
        if val_n is None or idx_n is None:
            continue

        # values -> round -> to.int32 -> { ge(L) 有效性,  remainder(L) 解码 }
        rnd = _sole_user(val_n, _ROUND)
        if rnd is None:
            continue
        to_i32 = _sole_user(rnd, _TO)
        if to_i32 is None or to_i32.args[1] is not torch.int32:
            continue
        ge_n = rem_n = None
        for u in to_i32.users:
            if u.target is _GE_S:
                ge_n = u
            elif u.target is _REM_S:
                rem_n = u
        if ge_n is None or rem_n is None:
            continue
        # remainder -> rsub(L-1) -> to.int64 = pos
        rsub_n = _sole_user(rem_n, _RSUB_S)
        if rsub_n is None or rsub_n.args[1] != seq_len - 1:
            continue
        pos64 = _sole_user(rsub_n, _TO)
        if pos64 is None or pos64.args[1] is not torch.int64:
            continue

        # ---- 动刀 ----
        # 1) topk 吃 score
        t.args = (score,) + tuple(t.args[1:])
        # 2) 位置消费者改接 indices (int64 对 int64)
        pos64.replace_all_uses_with(idx_n)
        # 3) 有效性: ge(round(key).int, L) -> ge(score_fp32, 1)
        # 等价前提: score 为整数值域 (小数 score 会令 round 进位翻转该位)
        ge_n.args = (val_n, 1)
        patched += 1

    # ---- DCE ----
    while True:
        dead = [
            n
            for n in g.nodes
            if n.op == "call_function"
            and not n.users
            and n not in [u for u in g.nodes if u.op == "output"]
        ]
        if not dead:
            break
        for n in dead:
            g.erase_node(n)
            dce += 1

    graph_changed = patched > 0
    if graph_changed:
        g.lint()
        ep.graph_module.recompile()
    return patched, dce


def main(argv=None) -> int:
    argv = argv or sys.argv[1:]
    if len(argv) < 1:
        print(__doc__)
        return 1
    in_path = argv[0]
    out_path = (
        argv[1] if len(argv) > 1 else (os.path.splitext(in_path)[0] + "_tscore.pt2")
    )
    print(f"[patch] load: {in_path}")
    ep = torch.export.load(in_path)
    n, d = patch_topk_score(ep)
    print(f"[patch] topk(key)->topk(score): {n} 处; DCE 删除 {d} 个死节点")
    if n == 0:
        print("[patch] 警告: 没匹配到 key 编码的 2D topk")
        return 1
    torch.export.save(ep, out_path)
    print(f"[patch] saved: {out_path} ({os.path.getsize(out_path)} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
