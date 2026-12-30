# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Softmax Sync IR（ir_after_sync）

在 ir_after_vf 基础上增量式表达同步。Softmax 为复杂算子：max 归约 → sub+exp（链1）→ sum 归约 →
scale 乘法（链2），含两次标量归约结果读取，同步点比单归约算子更丰富。

同步点（任务与决策侧按物理槽位分析 RAW/WAR 依赖后给出，本 IR 只忠实表达）：
1. RAW MTE2→V   保护 ub_x  ：MTE2 写 ub_x → V（max 归约）读 ub_x。
2. RAW V→S      保护 maxv  ：V（max 归约）写标量 → S 读 maxv。
3. RAW S→V      保护 maxv  ：S 算得标量 → V（链1 sub）用，mutex 段顺序保证。
4. RAW V→S      保护 sumv  ：V（sum 归约）写标量 → S 读 sumv。
5. RAW S→V      保护 scalev：S 算得标量 → V（链2 mul）用，mutex 段顺序保证。
6. RAW V→MTE3   保护 ub_y  ：V（链2）写 ub_y → MTE3 读 ub_y。

同步实现按 A5 mutex 方法展开：单 mutex_id 串起 MTE2 → V → S → V → S → V → MTE3 七段。
"""

import threading
from dataclasses import dataclass

import numpy as np

MUTEX_IDS = {}
sync_state = {}
sync_trace = []
_mutex_serial = 0


def alloc_mutex_id(buf_slot):
    global _mutex_serial
    if buf_slot in MUTEX_IDS:
        raise RuntimeError(f"物理槽重复申请：{buf_slot}")
    mutex_id = f"mutex_{_mutex_serial}"
    _mutex_serial += 1
    MUTEX_IDS[buf_slot] = mutex_id
    sync_state[mutex_id] = {"slot": buf_slot, "lock": threading.Lock(), "pipe": None}
    sync_trace.append(("alloc", buf_slot, mutex_id))
    return mutex_id


def mutex_lock(pipe, mutex_id):
    if mutex_id not in sync_state:
        raise RuntimeError(f"未申请或已归还：{mutex_id}")
    st = sync_state[mutex_id]
    if not st["lock"].acquire(blocking=False):
        raise RuntimeError(f"同 id 重复获取：{mutex_id}")
    st["pipe"] = pipe
    sync_trace.append(("lock", st["slot"], mutex_id, pipe))


def mutex_unlock(pipe, mutex_id):
    if mutex_id not in sync_state:
        raise RuntimeError(f"未申请或已归还：{mutex_id}")
    st = sync_state[mutex_id]
    if st["lock"].locked() and st["pipe"] != pipe:
        raise RuntimeError(f"解锁流水不匹配：{mutex_id}")
    st["lock"].release()
    st["pipe"] = None
    sync_trace.append(("unlock", st["slot"], mutex_id, pipe))


def release_mutex_id(mutex_id):
    if mutex_id not in sync_state:
        raise RuntimeError(f"未申请或重复归还：{mutex_id}")
    st = sync_state[mutex_id]
    if st["lock"].locked():
        raise RuntimeError(f"仍持有锁：{mutex_id}")
    sync_trace.append(("release", st["slot"], mutex_id))
    del MUTEX_IDS[st["slot"]]
    del sync_state[mutex_id]


# ---- 侧别标注（@host / @kernel 为纯可读性装饰器，无运行时语义）----
def host(fn):
    return fn


def kernel(fn):
    return fn


# ---- 常量 ----
VECTOR_CORE_NUM = 56
UB_SIZE = 256 * 1024


# ---- DAG（来自 ir_after_dag.py，保持不变）----
def softmax_dag(x):
    max_x = x.max(axis=-1)
    shifted = x - max_x[..., None]
    exp_x = np.exp(shifted)
    sum_exp = exp_x.sum(axis=-1)
    y = exp_x / sum_exp[..., None]
    return y


# ---- 预处理（来自 ir_after_preprocess.py，保持不变）----
def _stride(shape):
    s = [1] * len(shape)
    for i in range(len(shape) - 2, -1, -1):
        s[i] = s[i + 1] * shape[i + 1]
    return tuple(s)


@host
def preprocess(x):
    shape = tuple(x.shape)
    rank = len(shape)
    assert 2 <= rank <= 8
    pattern = "A" * (rank - 1) + "R"
    merged_shape = shape
    dtype = x.dtype
    stride = _stride(merged_shape)
    return pattern, merged_shape, stride, dtype


# ---- 切分（来自 ir_after_tiling.py，保持不变）----
@dataclass
class TilingData:
    block_dim: int
    base: int
    rem: int
    ub_split_axis: int
    ub_inner: int
    ub_outer: int
    h: int


@host
def compute_tiling(pattern, merged_shape, stride, dtype):
    n = merged_shape[0]
    h = int(np.prod(merged_shape[1:]))
    block_dim = min(VECTOR_CORE_NUM, n)
    base = n // block_dim
    rem = n % block_dim
    return TilingData(block_dim, base, rem, 0, 1, n, h)


# ---- UB buffer 申请（来自 ir_after_vf.py，保持不变）----
@kernel
def init_buffer(td):
    ub_x = np.empty((2, td.h), dtype=np.float32)
    ub_exp = np.empty((td.h,), dtype=np.float32)
    ub_y = np.empty((td.h,), dtype=np.float32)
    return ub_x, ub_exp, ub_y


# ---- VF 链（来自 ir_after_vf.py，保持不变）----
@kernel
def vf_sub_exp(ub_exp, ub_x, maxv, m):
    shifted = ub_x[:m] - maxv
    ub_exp[:m] = np.exp(shifted)


@kernel
def vf_mul_scale(ub_y, ub_exp, scalev, m):
    ub_y[:m] = ub_exp[:m] * scalev


# ---- 计算流（更新：插入 A5 mutex Lock/Unlock 段）----
@kernel
def simulate_kernel(gm_x, td):
    gm_y = np.empty(gm_x.shape, dtype=gm_x.dtype)

    for block_idx in range(td.block_dim):
        ub_x, ub_exp, ub_y = init_buffer(td)
        alloc_mutex_id("ub_work")  # 单槽位示例；正式产物按 ⑦ 物理槽逐槽申请
        length = td.base + 1 if block_idx < td.rem else td.base
        offset = block_idx * td.base + min(block_idx, td.rem)
        for local_i in range(length):
            row = offset + local_i
            # ---- CopyIn 段（PIPE_MTE2）----
            # 依赖：RAW MTE2→V  保护 ub_x
            mutex_lock("MTE2", MUTEX_IDS["ub_work"])
            ub_x[0, : td.h] = gm_x[row, : td.h]
            mutex_unlock("MTE2", MUTEX_IDS["ub_work"])

            # ---- 归约段1（PIPE_V）：max 归约 ----
            mutex_lock("V", MUTEX_IDS["ub_work"])
            maxv = ub_x[0, : td.h].max()
            mutex_unlock("V", MUTEX_IDS["ub_work"])

            # ---- 标量段（PIPE_S）：读 max 归约结果 ----
            # 依赖：RAW V→S  保护 maxv
            mutex_lock("S", MUTEX_IDS["ub_work"])
            maxv_s = maxv
            mutex_unlock("S", MUTEX_IDS["ub_work"])

            # ---- 链1 + 归约段2（PIPE_V）：sub+exp + sum 归约 ----
            mutex_lock("V", MUTEX_IDS["ub_work"])
            vf_sub_exp(ub_exp, ub_x[0], maxv_s, td.h)
            sumv = ub_exp[: td.h].sum()
            mutex_unlock("V", MUTEX_IDS["ub_work"])

            # ---- 标量段（PIPE_S）：读 sum 归约结果算 scale ----
            # 依赖：RAW V→S  保护 sumv
            mutex_lock("S", MUTEX_IDS["ub_work"])
            scalev = 1.0 / sumv
            mutex_unlock("S", MUTEX_IDS["ub_work"])

            # ---- 链2（PIPE_V）：scale 乘法 ----
            mutex_lock("V", MUTEX_IDS["ub_work"])
            vf_mul_scale(ub_y, ub_exp, scalev, td.h)
            mutex_unlock("V", MUTEX_IDS["ub_work"])

            # ---- CopyOut 段（PIPE_MTE3）----
            # 依赖：RAW V→MTE3  保护 ub_y
            mutex_lock("MTE3", MUTEX_IDS["ub_work"])
            gm_y[row, : td.h] = ub_y[: td.h]
            mutex_unlock("MTE3", MUTEX_IDS["ub_work"])
        release_mutex_id(MUTEX_IDS["ub_work"])

    return gm_y
