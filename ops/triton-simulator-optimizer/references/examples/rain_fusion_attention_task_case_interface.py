# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------
# 【参照格式实例】task 输入构造模块:单 case 构建接口 get_input_case 模式
# 来源: 202_RainFusionAttention opt-round-1(2026-10-21 接入, torch.equal 双路对拍 12/12 PASS)
# 约束: 每 case 独立播种(SEED0+下标)为前提; 加法式接入(get_input_groups 缺省行为不变);
#       verify/benchmark 仍走 get_input_groups() 原路径。规范见 ../driver-acceleration.md

import json
import os

import torch
import torch.nn as nn


class Model(nn.Module):
    """RainFusionAttention (RFA) 块稀疏注意力前向 — PyTorch 参考实现。

    由 202_RainFusionAttention_ori.py 的 rain_fusion_attention_forward
    (ATK CPU golden) 转换为标准 benchmark 基线格式。算子语义
    (aclnnRainFusionAttention, TND layout):

      - query/value: [total_q_tokens, num_heads, head_size]
        key:          [total_kv_tokens, num_kv_heads, head_size] (GQA 分组)
      - 序列按 block_shape=(sx, sy) 分块; 第 t 个 q 块 × 第 h 个头经
        select_idx[t, h, :select_num_idx[t, h]] 无放回选中若干 **kv 块号**，
        仅对这些 kv 块做 softmax(Q·K^T * scale)·V，其余 kv 块不参与
        (块号 -1 或 ≥ 该 batch kv 块数则跳过；块内超出 kv_seqlen 的
        padding 位置不计入 softmax)。
      - 输出 [total_q_tokens, num_heads, head_size] float32；
        无任何可见 kv 块的行 (select_num==0 / 全 -1) 输出 0。

    与 ATK golden (ori) 的差异(均为数值口径调整, 逐点语义不变):

      1. fp32 组合精度预言机: ori 对 16-bit 输入在线 softmax 的中间量
         (S/P/O/alpha) 逐块舍回输入 dtype, 独立实现难以逐位复现且引入
         ~2^-8 相对噪声。本基准将 q/k/v 一次性升 fp32, 全程 fp32 计算
         (softmax 为块序无关的数学等价形式), 输出 fp32 —— 与
         1_LSTM 的"确定性 fp32 参照"先例一致, 使任何 fp32 累加的
         标准实现 (含 Triton flash attention) 都能在 verify 容差内对齐。
         ori 的 fp32 输入分支 (_online_softmax_attention_torch_high)
         即为本实现的逐块循环版本。
      2. 向量化: 逐 q 块循环、按头批处理 (bmm), 选中 kv 块经扁平行号
         index_select 一次性 gather, 替代 ori 的逐 (块, 头) Python 循环
         —— NPU 上框架基线需在 profiling (warmup+repeats) 内完成。
      3. 输入在 NPU 上计算 (ori 强制 .cpu() 仅用于 ATK 三方对拍)。

    inner_precise==1 时 ATK 将 scale 先舍入 fp16, 此处保留该口径
    (本 benchmark 全部 case inner_precise==0)。
    """

    def __init__(self):
        super().__init__()

    def forward(
        self,
        query,
        key,
        value,
        select_idx,
        select_num_idx,
        block_shape,
        q_seqlen_list,
        kv_seqlen_list,
        scale_value,
        q_input_layout="TND",
        kv_input_layout="TND",
        inner_precise=0,
    ):
        """RFA 前向。参数含义与 aclnnRainFusionAttentionGetWorkspaceSize
        的 inputs/attr 一一对应 (无 mask / 无 blockTable case)。

        q_seqlen_list / kv_seqlen_list: 每 batch 的序列长度 (变长, TND 拼接)。
        block_shape: [block_shape_x, block_shape_y]。
        返回: [total_q_tokens, num_heads, head_size] float32。
        """
        if q_input_layout != "TND" or kv_input_layout != "TND":
            raise NotImplementedError(
                f"仅支持 TND layout, got {q_input_layout}/{kv_input_layout}"
            )

        if torch.is_tensor(q_seqlen_list):
            q_seqlen_list = q_seqlen_list.tolist()
        if torch.is_tensor(kv_seqlen_list):
            kv_seqlen_list = kv_seqlen_list.tolist()
        q_seqlen_list = [int(x) for x in q_seqlen_list]
        kv_seqlen_list = [int(x) for x in kv_seqlen_list]

        s_block_x, s_block_y = int(block_shape[0]), int(block_shape[1])
        scale = float(scale_value)
        if int(inner_precise) == 1:
            # ATK: inner_precise==1 时 scale 舍入到 fp16 参与计算
            scale = float(torch.tensor(scale, dtype=torch.float16).item())

        device = query.device
        num_heads = query.shape[1]
        kv_heads = key.shape[1]
        head_size = query.shape[2]
        group_size = num_heads // kv_heads

        q32 = query.to(torch.float32)
        k32 = key.to(torch.float32)
        v32 = value.to(torch.float32)

        out = torch.zeros(
            query.shape[0], num_heads, head_size, dtype=torch.float32, device=device
        )

        # 每个 q 头 h 使用第 h // group_size 个 kv 头; 扁平行号空间按
        # [kv_head, kv_block, token_in_block] 布局, 一次 index_select gather
        head_kv = torch.arange(num_heads, device=device) // group_size  # [H]

        q_token_offset = 0
        kv_token_offset = 0
        q_block_offset = 0
        for q_seqlen, kv_seqlen in zip(q_seqlen_list, kv_seqlen_list):
            num_q_blocks = (q_seqlen + s_block_x - 1) // s_block_x
            num_kv_blocks = (kv_seqlen + s_block_y - 1) // s_block_y
            if num_q_blocks > 0 and num_kv_blocks > 0:
                # 尾块补零到整块; q 侧补零行结果被切片丢弃,
                # kv 侧补零位置经 token_global < kv_seqlen 掩为 -inf
                q_pad = num_q_blocks * s_block_x
                kv_pad = num_kv_blocks * s_block_y
                q_b = torch.zeros(
                    q_pad, num_heads, head_size, dtype=torch.float32, device=device
                )
                q_start = q_token_offset
                q_stop = q_start + q_seqlen
                q_b[:q_seqlen] = q32[q_start:q_stop]
                k_b = torch.zeros(
                    kv_pad, kv_heads, head_size, dtype=torch.float32, device=device
                )
                kv_start = kv_token_offset
                kv_stop = kv_start + kv_seqlen
                k_b[:kv_seqlen] = k32[kv_start:kv_stop]
                v_b = torch.zeros(
                    kv_pad, kv_heads, head_size, dtype=torch.float32, device=device
                )
                v_b[:kv_seqlen] = v32[kv_start:kv_stop]

                # K/V 块化: [kv_pad, KH, D] -> [KH*NB_kv*sy, D] 连续存储,
                # 行号 = (kvh * num_kv_blocks + blk) * s_block_y + t_in_blk
                k_blk = (
                    k_b.view(num_kv_blocks, s_block_y, kv_heads, head_size)
                    .permute(2, 0, 1, 3)
                    .reshape(-1, head_size)
                )
                v_blk = (
                    v_b.view(num_kv_blocks, s_block_y, kv_heads, head_size)
                    .permute(2, 0, 1, 3)
                    .reshape(-1, head_size)
                )
                # Q 块化: [H, NB_q, sx, D] 连续, 逐块取 [H, sx, D] 进 bmm
                q_blk = (
                    q_b.view(num_q_blocks, s_block_x, num_heads, head_size)
                    .permute(2, 0, 1, 3)
                    .contiguous()
                )

                blk_start = q_block_offset
                blk_stop = blk_start + num_q_blocks
                sel = select_idx[blk_start:blk_stop]
                num = select_num_idx[blk_start:blk_stop]
                sel = sel.to(device=device, dtype=torch.int64)
                num = num.to(device=device, dtype=torch.int64)
                num_kv_blocks_t = torch.tensor(num_kv_blocks, device=device)

                # 每 q 块的槽位数上限 (head 间 padding), 一次同步取出
                n_per_t = num.max(dim=1).values.tolist()

                cols_sy = torch.arange(s_block_y, device=device)  # [sy]
                for t in range(num_q_blocks):
                    n_t = int(n_per_t[t])
                    if n_t <= 0:
                        continue  # 该 q 块所有头均无可见 kv 块 -> 输出 0
                    # [H, n_t]: 前 select_num 个槽位有效(块号域内), 其余忽略
                    idx = sel[t, :, :n_t]  # [H, n_t]
                    slot_valid = (
                        (torch.arange(n_t, device=device)[None, :] < num[t, :, None])
                        & (idx >= 0)
                        & (idx < num_kv_blocks_t)
                    )
                    # gather 安全钳位; 越域/-1 槽位由 slot_valid (基于原始 idx) 掩除
                    idx_safe = idx.clamp(min=0, max=num_kv_blocks - 1)
                    # [H, n_t, sy] 的块内全局 token 号与 gather 行号
                    token_global = (
                        idx_safe[:, :, None] * s_block_y + cols_sy[None, None, :]
                    )
                    token_valid = slot_valid[:, :, None] & (
                        token_global < kv_seqlen
                    )  # 尾块补零掩除
                    flat_rows = (
                        head_kv[:, None, None] * num_kv_blocks + idx_safe[:, :, None]
                    ) * s_block_y + cols_sy[None, None, :]
                    rows1d = flat_rows.reshape(-1)
                    n_rows = n_t * s_block_y
                    k_rows = torch.index_select(k_blk, 0, rows1d).view(
                        num_heads, n_rows, head_size
                    )  # [H, n_t*sy, D]
                    v_rows = torch.index_select(v_blk, 0, rows1d).view(
                        num_heads, n_rows, head_size
                    )

                    s_t = torch.bmm(q_blk[:, t], k_rows.transpose(1, 2))
                    s_t = s_t * scale
                    s_t = s_t.masked_fill(
                        ~token_valid.reshape(num_heads, 1, n_rows), float("-inf")
                    )
                    p_t = torch.softmax(s_t, dim=-1)
                    # 全 -inf 行 (select_num==0/全 -1) softmax 为 NaN -> 置 0,
                    # 与 ori "无可见块跳过、输出保持 0" 一致
                    p_t = torch.nan_to_num(p_t, nan=0.0)
                    o_t = torch.bmm(p_t, v_rows)  # [H, sx, D]

                    rows_out = min((t + 1) * s_block_x, q_seqlen) - t * s_block_x
                    row_lo = q_token_offset + t * s_block_x
                    row_hi = row_lo + rows_out
                    out[row_lo:row_hi] = o_t.permute(1, 0, 2)[:rows_out]

            q_token_offset += q_seqlen
            kv_token_offset += kv_seqlen
            q_block_offset += num_q_blocks

        return out


def get_input_groups(case_idx=None):
    """构建输入组。case_idx=None(缺省)时全量构建全部 case(与历史 verify/benchmark
    契约一致);传入 1-based case_idx 时仅构建该 case——每 case 独立播种
    (3407 + 0 起下标),与顺序/子集无关,单 case 构建结果与全量构建取
    [case_idx-1] 逐字节一致。供 simulator 采集驱动避免全量构建开销。
    """

    def json_path():
        # 验证/性能脚本会把本文件拷贝成 {op_name}_torch.py,
        # 因此除同名 .json 外还需回退到去掉 _torch 后缀的名字。
        here = os.path.dirname(os.path.abspath(__file__))
        stem = os.path.splitext(os.path.basename(__file__))[0]
        names = [stem]
        if stem.endswith("_torch"):
            names.append(stem[: -len("_torch")])
        for name in names:
            path = os.path.join(here, name + ".json")
            if os.path.isfile(path):
                return path
        raise FileNotFoundError(f"case 描述文件未找到: {names} @ {here}")

    with open(json_path(), "r", encoding="utf-8-sig") as f:
        cases = [json.loads(line) for line in f if line.strip()]

    dtype_map = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "int64": torch.int64,
    }

    input_groups = []
    wanted = range(len(cases)) if case_idx is None else (case_idx - 1,)
    for case_idx, case in [(i, cases[i]) for i in wanted]:
        # 每 case 独立播种, 保证输入可复现且与 case 顺序/子集无关
        gen = torch.Generator().manual_seed(3407 + case_idx)

        shapes, dtypes, values, attrs = {}, {}, {}, {}
        for inp in case["inputs"]:
            name = inp.get("name", "")
            if inp.get("type") == "tensor":
                shapes[name] = inp["shape"]
                dtypes[name] = dtype_map[inp["dtype"]]
                if "value" in inp and inp["value"] is not None:
                    values[name] = inp["value"]
            else:
                attrs[name] = inp.get("value")

        block_shape = attrs["blockshape"]
        q_seqlen_list = attrs["actual_seq_qlen"]
        kv_seqlen_list = attrs["actual_seq_kvlen"]
        scale = attrs["scale"]
        q_layout = attrs["q_input_layout"]
        kv_layout = attrs["kv_input_layout"]
        inner_precise = attrs["inner_precise"]

        sx, sy = int(block_shape[0]), int(block_shape[1])
        total_q_tokens = shapes["query"][0]
        num_heads = shapes["query"][1]
        assert sum(q_seqlen_list) == total_q_tokens
        assert sum(kv_seqlen_list) == shapes["key"][0]

        # 标准正态输入: scale = 1/sqrt(head_size) 下 scores ~ N(0,1),
        # softmax 数值条件良好 (不饱和/不溢出); fp32 生成后舍入到目标 dtype
        def randn(shape, dtype):
            return torch.randn(shape, generator=gen, dtype=torch.float32).to(dtype)

        query = randn(shapes["query"], dtypes["query"])
        key = randn(shapes["key"], dtypes["key"])
        value = randn(shapes["value"], dtypes["value"])

        # select_num_idx: JSON 给出逐 (q块, 头) 的可见块数
        if "select_num_idx" in values:
            select_num_idx = torch.tensor(values["select_num_idx"], dtype=torch.int64)
            assert list(select_num_idx.shape) == shapes["select_num_idx"]
        else:
            raise ValueError("select_num_idx 需在 JSON 中显式给值")

        # select_idx: [total_q_blocks, H, max_kv_block_num]。
        # 语义要求: 前 select_num 个槽位为该 batch kv 块号域内的无重复块号
        # (模拟 indexer 输出, 散射分布, 升序排列), 其余槽位填 -1 (不读取)。
        total_q_blocks = shapes["select_idx"][0]
        max_kv_block_num = shapes["select_idx"][2]
        select_idx = torch.full(
            (total_q_blocks, num_heads, max_kv_block_num), -1, dtype=torch.int64
        )
        q_blk_off = 0
        for q_seqlen, kv_seqlen in zip(q_seqlen_list, kv_seqlen_list):
            nb_q = (q_seqlen + sx - 1) // sx
            nb_kv = (kv_seqlen + sy - 1) // sy
            for t in range(nb_q):
                for h in range(num_heads):
                    n = min(
                        int(select_num_idx[q_blk_off + t, h]), max_kv_block_num, nb_kv
                    )
                    if n > 0:
                        picks = torch.randperm(nb_kv, generator=gen)[:n].sort().values
                        select_idx[q_blk_off + t, h, :n] = picks
            q_blk_off += nb_q
        assert q_blk_off == total_q_blocks

        input_groups.append(
            [
                query,
                key,
                value,
                select_idx,
                select_num_idx,
                block_shape,
                q_seqlen_list,
                kv_seqlen_list,
                scale,
                q_layout,
                kv_layout,
                inner_precise,
            ]
        )
    return input_groups


def get_input_case(case_idx):
    """构建单个 case(1-based)。语义与 get_input_groups()[case_idx-1] 逐字节一致
    (每 case 独立播种, 见 get_input_groups 文档)。simulator 采集驱动专用,
    避免全量构建; verify/benchmark 仍走 get_input_groups() 原路径。
    """
    return get_input_groups(case_idx)[0]


def get_init_inputs():
    return []
