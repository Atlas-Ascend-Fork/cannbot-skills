# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""LayerNorm Sync IR（ir_after_sync）

在 ir_after_vf 基础上增量式表达同步：单 mutex_id 串起 MTE2 → V → MTE3 三段流水。
LayerNorm 的 mean/var/rstd 标量派生属 V 流水内（读归约结果、算 rstd），同流水免同步，故在
V 段内表达。跨迭代 WAR（ub_x 单槽复用）由三段流水 mutex 自然覆盖。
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
EPS = 1e-5
VECTOR_CORE_NUM = 56
UB_SIZE = 256 * 1024


# ---- DAG（来自 ir_after_dag.py，保持不变）----
def layer_norm_dag(x, gamma, beta):
    mean = x.mean(axis=-1)
    centered = x - mean[..., None]
    sq = centered * centered
    var = sq.mean(axis=-1)
    var_eps = var + EPS
    sqrt_var = np.sqrt(var_eps)
    rstd = 1.0 / sqrt_var
    normed = centered * rstd[..., None]
    scaled = normed * gamma
    y = scaled + beta
    return y


# ---- 预处理（来自 ir_after_preprocess.py，保持不变）----
def _stride(shape):
    s = [1] * len(shape)
    for i in range(len(shape) - 2, -1, -1):
        s[i] = s[i + 1] * shape[i + 1]
    return tuple(s)


@host
def preprocess(x, gamma, beta):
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
    ub_x = np.empty((2, td.h), dtype=np.float32)  # [Buffer:UB,STREAMING,preInBuf]
    ub_centered = np.empty((td.h,), dtype=np.float32)  # [Buffer:UB,STREAMING,tmpBuf]
    ub_sq = np.empty((td.h,), dtype=np.float32)  # [Buffer:UB,STREAMING,tmpBuf]
    ub_gamma = np.empty((td.h,), dtype=np.float32)  # [Buffer:UB,RESIDENT,paramBuf]
    ub_beta = np.empty((td.h,), dtype=np.float32)  # [Buffer:UB,RESIDENT,paramBuf]
    ub_y = np.empty((td.h,), dtype=np.float32)  # [Buffer:UB,STREAMING,outBuf]
    return ub_x, ub_centered, ub_sq, ub_gamma, ub_beta, ub_y


# ---- VF 链（来自 ir_after_vf.py，保持不变）----
@kernel
def vf_norm_scale_bias(ub_y, ub_centered, ub_gamma, ub_beta, m, rstd):
    normed = ub_centered[:m] * rstd
    scaled = normed * ub_gamma[:m]
    ub_y[:m] = scaled + ub_beta[:m]


# ---- 计算流（更新：插入 A5 mutex Lock/Unlock 段）----
@kernel
def simulate_kernel(gm_x, gm_gamma, gm_beta, td):
    gm_y = np.empty(gm_x.shape, dtype=gm_x.dtype)

    for block_idx in range(td.block_dim):
        ub_x, ub_centered, ub_sq, ub_gamma, ub_beta, ub_y = init_buffer(td)
        ub_gamma[: td.h] = gm_gamma[: td.h]  # [API:DataCopy, 基础]
        ub_beta[: td.h] = gm_beta[: td.h]  # [API:DataCopy, 基础]
        alloc_mutex_id("ub_work")  # 单槽位示例；正式产物按 ⑦ 物理槽逐槽申请
        length = td.base + 1 if block_idx < td.rem else td.base
        offset = block_idx * td.base + min(block_idx, td.rem)
        for local_i in range(length):
            row = offset + local_i
            # ---- CopyIn 段（PIPE_MTE2）----
            # 依赖：RAW MTE2→V  保护 ub_x
            mutex_lock("MTE2", MUTEX_IDS["ub_work"])  # [API:Mutex::Lock, 基础]
            ub_x[0, : td.h] = gm_x[row, : td.h]  # [API:DataCopy, 基础]
            mutex_unlock("MTE2", MUTEX_IDS["ub_work"])  # [API:Mutex::Unlock, 基础]

            # ---- Compute 段（PIPE_V）：归约 + 归一化 VF 链（标量派生 V 段内）----
            mutex_lock("V", MUTEX_IDS["ub_work"])  # [API:Mutex::Lock, 基础]
            mean = ub_x[0, : td.h].sum() / td.h  # [API:ReduceSum, 基础]
            ub_centered[: td.h] = ub_x[0, : td.h] - mean  # [API:Sub, 基础]
            ub_sq[: td.h] = ub_centered[: td.h] * ub_centered[: td.h]  # [API:Mul, 基础]
            var = ub_sq[: td.h].sum() / td.h  # [API:ReduceSum, 基础]
            var_eps = var + EPS  # [API:Adds, 基础]
            rstd = 1.0 / np.sqrt(var_eps)  # [API:Rsqrt, 基础]
            # [API:vf_norm_scale_bias, 基础]
            vf_norm_scale_bias(ub_y, ub_centered, ub_gamma, ub_beta, td.h, rstd)
            mutex_unlock("V", MUTEX_IDS["ub_work"])  # [API:Mutex::Unlock, 基础]

            # ---- CopyOut 段（PIPE_MTE3）----
            # 依赖：RAW V→MTE3  保护 ub_y
            mutex_lock("MTE3", MUTEX_IDS["ub_work"])  # [API:Mutex::Lock, 基础]
            gm_y[row, : td.h] = ub_y[: td.h]  # [API:DataCopy, 基础]
            mutex_unlock("MTE3", MUTEX_IDS["ub_work"])  # [API:Mutex::Unlock, 基础]
        release_mutex_id(MUTEX_IDS["ub_work"])

    return gm_y
