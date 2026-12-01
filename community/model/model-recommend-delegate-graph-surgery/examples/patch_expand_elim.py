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

"""消除 pt2 里 expand 的物化浪费: 把 expand 的消费者直接改接到未展开的源上。

背景 (GE profiling, NPU 容器 / 目标模型):
  图里 160 个 aten.expand.default, eager 下是零成本 view, GE 下每个都被
  物化成 BroadcastTo 真实展开 (全图 BroadcastTo 56ms/iter, 占 45%)。
  4 个分支的旧版注意力代码 (state 里存的是 expand 后的视图), 消费者分 5 类:

  1. select(E, 0, 0) -> embedding:  state.key[0] 模式, E=[1,2000,16]->[N,2000,16]
     后 select 回 [2000,16]。改 select 源, BroadcastTo 整个消失。(x24, 最大头)
  2. eq(E, other[N,1]): 类目匹配广播比较, [1,2000] eq [N,1] GE Equal 原生支持
     (同款结构), 直接把 eq 的 E 参数换成源。(x36)
  3. transpose(E, -1, -2) -> matmul: K^T 注意力, 改 transpose 源 [1,Lv,16]
     -> [1,16,Lv], matmul 按 batch 维广播。(x24)
  4. matmul(other[N,1,Lv], E): V 投影, E 参数换源 [1,Lv,16], bmm 广播。(x24)
  5. gather(E, 1, idx[N,50]): 展开行全同, 等价 embedding(select(源,0,0), idx)
     (历史 opt7 同款, Index->GatherV2)。(x12)

  全部为语义等价变换 (broadcast 语义), eager 对拍必须逐位一致。
  未动: expand->to.dtype 链 (x36, ~2ms, 下游链复杂) 和 expand->cat (x4, 极小)。

用法:
  python3 patch_expand_elim.py <in.pt2> [out.pt2]
"""

import os
import sys

os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")

import torch

_EXP = torch.ops.aten.expand.default
_SEL = torch.ops.aten.select.int
_EQ = torch.ops.aten.eq.Tensor
_GATHER = torch.ops.aten.gather.default
_TRANSPOSE = torch.ops.aten.transpose.int
_MATMUL = torch.ops.aten.matmul.default
_EMBEDDING = torch.ops.aten.embedding.default
_TO = torch.ops.aten.to.dtype


def _sub(spec, node, val):
    if isinstance(spec, torch.fx.Node):
        return val if spec is node else spec
    if isinstance(spec, tuple):
        return tuple(_sub(a, node, val) for a in spec)
    if isinstance(spec, list):
        return [_sub(a, node, val) for a in spec]
    if isinstance(spec, dict):
        return {k: _sub(v, node, val) for k, v in spec.items()}
    return spec


def _mval(node):
    return node.meta.get("val")


def _set_meta(node, val):
    node.meta["val"] = val


def patch_expand_elim(ep) -> dict:
    graph = ep.graph
    stats = {
        "select": 0,
        "eq": 0,
        "transpose": 0,
        "matmul": 0,
        "gather": 0,
        "to_select": 0,
        "skipped": [],
    }
    expands = [n for n in graph.nodes if n.op == "call_function" and n.target is _EXP]

    for e in list(expands):
        src = e.args[0]
        for u in list(e.users):
            if u.target is _SEL and u.args[1] == 0 and u.args[2] == 0:
                # select(E,0,0) -> select(源,0,0), meta 不变
                u.args = (src, 0, 0)
                stats["select"] += 1
            elif u.target is _EQ:
                # eq 广播: E 参数 -> 源, meta 不变
                u.args = tuple(src if a is e else a for a in u.args)
                stats["eq"] += 1
            elif u.target is _TRANSPOSE:
                u.args = (src,) + tuple(u.args[1:])
                v = _mval(src)
                _set_meta(u, v.transpose(u.args[1], u.args[2]))
                stats["transpose"] += 1
            elif u.target is _MATMUL:
                # 广播等价改写: 输出 shape 不变, meta 保留原值
                # (符号图上对假张量重算 torch.matmul 会触发 u1 特化求值)
                u.args = tuple(src if a is e else a for a in u.args)
                stats["matmul"] += 1
            elif (
                u.target is _TO
                and len(list(u.users)) == 1
                and next(iter(u.users)).target is _SEL
                and next(iter(u.users)).args[1] == 0
                and next(iter(u.users)).args[2] == 0
            ):
                # 模式 B (sim masks): expand->to.dtype->select(0,0)
                # cast 源 [1,2000] 后 select, BroadcastTo 消失 (x12)
                # (dim/index 与直接 select 分支同前提: 只接受 dim0 取第 0 行,
                #  否则源仅 1 行会越界/维度不符)
                u.args = (src,) + tuple(u.args[1:])
                v = _mval(src)
                _set_meta(u, v.to(u.args[1]))
                stats["to_select"] += 1
            elif u.target is _GATHER and u.args[1] == 1:
                # gather(E,1,idx) -> embedding(select(源,0,0).unsqueeze(-1), idx).squeeze(-1)
                # (NPU 的 embedding 要求 2D weight, 历史 opt7 同款)
                with graph.inserting_before(u):
                    w1 = graph.create_node("call_function", _SEL, (src, 0, 0))
                    _set_meta(w1, _mval(src)[0])
                    w2 = graph.create_node(
                        "call_function", torch.ops.aten.unsqueeze.default, (w1, -1)
                    )
                    _set_meta(w2, _mval(w1).unsqueeze(-1))
                    idx = u.args[2]
                    emb3 = graph.create_node("call_function", _EMBEDDING, (w2, idx))
                    _set_meta(emb3, _mval(w2)[_mval(idx).long()])
                    emb = graph.create_node(
                        "call_function", torch.ops.aten.squeeze.dim, (emb3, -1)
                    )
                    _set_meta(emb, _mval(emb3).squeeze(-1))
                u.replace_all_uses_with(emb)
                graph.erase_node(u)
                stats["gather"] += 1
            else:
                stats["skipped"].append((e.name, str(u.target)))
        # e 若还有用户 (to.dtype/cat), 保留

    # 删除失去全部用户的 expand
    dead = [
        n
        for n in graph.nodes
        if n.op == "call_function" and n.target is _EXP and not n.users
    ]
    for n in reversed(dead):
        graph.erase_node(n)
    stats["dce_expand"] = len(dead)

    graph.lint()
    ep.graph_module.recompile()
    return stats


def main(argv=None) -> int:
    argv = argv or sys.argv[1:]
    if len(argv) < 1:
        print(__doc__)
        return 1
    in_path = argv[0]
    out_path = (
        argv[1] if len(argv) > 1 else (os.path.splitext(in_path)[0] + "_noexpand.pt2")
    )

    print(f"[patch] load: {in_path}")
    ep = torch.export.load(in_path)
    stats = patch_expand_elim(ep)
    print(
        f"[patch] 重写: select={stats['select']} eq={stats['eq']} "
        f"transpose={stats['transpose']} matmul={stats['matmul']} "
        f"gather={stats['gather']} to_select={stats['to_select']} "
        f"| DCE expand={stats['dce_expand']}"
    )
    if stats["skipped"]:
        from collections import Counter

        c = Counter(t for _, t in stats["skipped"])
        print(f"[patch] 保留 (未处理): {dict(c)}")
    changed = sum(
        stats[k] for k in ("select", "eq", "transpose", "matmul", "gather", "to_select")
    )
    if changed == 0:
        print("[patch] 警告: 没匹配到任何 expand 消费模式")
        return 1
    torch.export.save(ep, out_path)
    print(f"[patch] saved: {out_path} ({os.path.getsize(out_path)} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
