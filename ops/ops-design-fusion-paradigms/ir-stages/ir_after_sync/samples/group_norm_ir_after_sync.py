# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""group_norm 物理 IR：每核私有 UB，顺序模拟各核独立任务。"""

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


def sync_scope(fn):
    from functools import wraps

    active = threading.Lock()

    @wraps(fn)
    def run(*args, **kwargs):
        if not active.acquire(blocking=False):
            raise RuntimeError("Sync CPU simulation is already running")
        try:
            return fn(*args, **kwargs)
        except BaseException:
            MUTEX_IDS.clear()
            sync_state.clear()
            raise
        finally:
            active.release()

    return run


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
def group_norm_dag(x, gamma, beta):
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
    assert rank == 3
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
    g: int
    cpg: int


@host
def compute_tiling(pattern, merged_shape, stride, dtype):
    n = merged_shape[0]
    g = merged_shape[1]
    cpg = merged_shape[2]
    block_dim = min(VECTOR_CORE_NUM, n)
    base = n // block_dim
    rem = n % block_dim
    return TilingData(block_dim, base, rem, 0, 1, n, g, cpg)


_sync_x_slots = ("ub_x0", "ub_x1")


UB_BUFFERS = [
    {
        "name": "ub_x",
        "role": "输入",
        "stages": ["CopyIn", "Vector"],
        "residency": "STREAMING",
        "resident_scope": None,
        "db": 2,
        "shape": "(td.g, td.cpg)",
        "dtype": "float32",
        "slots": ["ub_x0", "ub_x1"],
        "capacity_bytes": "td.g * td.cpg * 4",
        "alignment": "32",
    },
    {
        "name": "ub_centered",
        "role": "centered",
        "stages": ["Vector"],
        "residency": "STREAMING",
        "resident_scope": None,
        "db": 1,
        "shape": "(td.g, td.cpg)",
        "dtype": "float32",
        "slots": ["ub_centered"],
        "capacity_bytes": "td.g * td.cpg * 4",
        "alignment": "32",
    },
    {
        "name": "ub_sq",
        "role": "sq",
        "stages": ["Vector"],
        "residency": "STREAMING",
        "resident_scope": None,
        "db": 1,
        "shape": "(td.g, td.cpg)",
        "dtype": "float32",
        "slots": ["ub_sq"],
        "capacity_bytes": "td.g * td.cpg * 4",
        "alignment": "32",
    },
    {
        "name": "ub_gamma",
        "role": "gamma",
        "stages": ["CopyIn", "Vector"],
        "residency": "RESIDENT",
        "resident_scope": "block",
        "db": 1,
        "shape": "(td.g, td.cpg)",
        "dtype": "float32",
        "slots": ["ub_gamma"],
        "capacity_bytes": "td.g * td.cpg * 4",
        "alignment": "32",
    },
    {
        "name": "ub_beta",
        "role": "beta",
        "stages": ["CopyIn", "Vector"],
        "residency": "RESIDENT",
        "resident_scope": "block",
        "db": 1,
        "shape": "(td.g, td.cpg)",
        "dtype": "float32",
        "slots": ["ub_beta"],
        "capacity_bytes": "td.g * td.cpg * 4",
        "alignment": "32",
    },
    {
        "name": "ub_y",
        "role": "y",
        "stages": ["Vector", "CopyOut"],
        "residency": "STREAMING",
        "resident_scope": None,
        "db": 1,
        "shape": "(td.g, td.cpg)",
        "dtype": "float32",
        "slots": ["ub_y"],
        "capacity_bytes": "td.g * td.cpg * 4",
        "alignment": "32",
    },
    {
        "name": "ub_mean",
        "role": "mean",
        "stages": ["Vector"],
        "residency": "STREAMING",
        "resident_scope": None,
        "db": 1,
        "shape": "(td.g, 1)",
        "dtype": "float32",
        "slots": ["ub_mean"],
        "capacity_bytes": "td.g * 4",
        "alignment": "32",
    },
    {
        "name": "ub_var",
        "role": "var",
        "stages": ["Vector"],
        "residency": "STREAMING",
        "resident_scope": None,
        "db": 1,
        "shape": "(td.g, 1)",
        "dtype": "float32",
        "slots": ["ub_var"],
        "capacity_bytes": "td.g * 4",
        "alignment": "32",
    },
    {
        "name": "ub_var_eps",
        "role": "var_eps",
        "stages": ["Vector"],
        "residency": "STREAMING",
        "resident_scope": None,
        "db": 1,
        "shape": "(td.g, 1)",
        "dtype": "float32",
        "slots": ["ub_var_eps"],
        "capacity_bytes": "td.g * 4",
        "alignment": "32",
    },
    {
        "name": "ub_sqrt",
        "role": "sqrt",
        "stages": ["Vector"],
        "residency": "STREAMING",
        "resident_scope": None,
        "db": 1,
        "shape": "(td.g, 1)",
        "dtype": "float32",
        "slots": ["ub_sqrt"],
        "capacity_bytes": "td.g * 4",
        "alignment": "32",
    },
    {
        "name": "ub_rstd",
        "role": "rstd",
        "stages": ["Vector"],
        "residency": "STREAMING",
        "resident_scope": None,
        "db": 1,
        "shape": "(td.g, 1)",
        "dtype": "float32",
        "slots": ["ub_rstd"],
        "capacity_bytes": "td.g * 4",
        "alignment": "32",
    },
]
BLOCK_DIM = "td.block_dim"
PHASE_PLAN = [
    {
        "name": "rows",
        "role": "mixed",
        "domain": "td.block_dim",
        "partition": "work_begin/length",
        "publish": [],
        "consume": [],
        "sync_after": "NONE",
    },
]


def _ub_alloc(name, shape, dtype):
    return np.empty(shape, dtype=dtype)


# ---- UB buffer 申请（每核一份）----
@kernel
def init_buffer(td):
    shape = (td.g, td.cpg)
    group_shape = (td.g, 1)
    ub_x0 = _ub_alloc("ub_x0", shape, np.float32)
    ub_x1 = _ub_alloc("ub_x1", shape, np.float32)
    ub_x = (ub_x0, ub_x1)
    ub_centered = _ub_alloc("ub_centered", shape, np.float32)
    ub_sq = _ub_alloc("ub_sq", shape, np.float32)
    ub_gamma = _ub_alloc("ub_gamma", shape, np.float32)
    ub_beta = _ub_alloc("ub_beta", shape, np.float32)
    ub_y = _ub_alloc("ub_y", shape, np.float32)
    ub_mean = _ub_alloc("ub_mean", group_shape, np.float32)
    ub_var = _ub_alloc("ub_var", group_shape, np.float32)
    ub_var_eps = _ub_alloc("ub_var_eps", group_shape, np.float32)
    ub_sqrt = _ub_alloc("ub_sqrt", group_shape, np.float32)
    ub_rstd = _ub_alloc("ub_rstd", group_shape, np.float32)
    return (
        ub_x,
        ub_centered,
        ub_sq,
        ub_gamma,
        ub_beta,
        ub_y,
        ub_mean,
        ub_var,
        ub_var_eps,
        ub_sqrt,
        ub_rstd,
    )


# ---- VF 链 ----
@kernel
def vf_norm_scale_bias(ub_y, ub_centered, ub_gamma, ub_beta, rstd):
    normed = ub_centered * rstd  # vf_muls（寄存器，rstd (g,1) 广播）
    scaled = normed * ub_gamma  # vf_mul（寄存器）
    ub_y[:, :] = scaled + ub_beta


# ---- 计算流 ----
@sync_scope
@kernel
def ir_after_sync(gm_x, gm_gamma, gm_beta, td):
    gm_y = np.empty(gm_x.shape, dtype=gm_x.dtype)
    row_bytes = (td.g * td.cpg * 4 + 31) // 32 * 32
    group_bytes = (td.g * 4 + 31) // 32 * 32
    if 7 * row_bytes + 5 * group_bytes > UB_SIZE:
        raise ValueError("GroupNorm 样例的整行 UB 分配超出容量")
    for block_idx in range(td.block_dim):
        work_begin = block_idx * td.base + min(block_idx, td.rem)
        length = td.base + int(block_idx < td.rem)
        process_block(gm_x, gm_gamma, gm_beta, gm_y, work_begin, length, td)
    return gm_y


def process_block(gm_x, gm_gamma, gm_beta, gm_y, work_begin, length, td):
    alloc_mutex_id("ub_x0")
    alloc_mutex_id("ub_x1")
    alloc_mutex_id("ub_centered")
    alloc_mutex_id("ub_sq")
    alloc_mutex_id("ub_gamma")
    alloc_mutex_id("ub_beta")
    alloc_mutex_id("ub_y")
    alloc_mutex_id("ub_mean")
    alloc_mutex_id("ub_var")
    alloc_mutex_id("ub_var_eps")
    alloc_mutex_id("ub_sqrt")
    alloc_mutex_id("ub_rstd")
    (
        ub_x,
        ub_centered,
        ub_sq,
        ub_gamma,
        ub_beta,
        ub_y,
        ub_mean,
        ub_var,
        ub_var_eps,
        ub_sqrt,
        ub_rstd,
    ) = init_buffer(td)
    mutex_lock("MTE2", MUTEX_IDS["ub_gamma"])
    ub_gamma[:] = gm_gamma
    mutex_unlock("MTE2", MUTEX_IDS["ub_gamma"])
    mutex_lock("MTE2", MUTEX_IDS["ub_beta"])
    ub_beta[:] = gm_beta
    mutex_unlock("MTE2", MUTEX_IDS["ub_beta"])
    for local_i in range(length):
        row = work_begin + local_i
        slot = local_i % 2
        ub_x_tile = ub_x[slot]
        # ---- CopyIn 段（PIPE_MTE2）----
        # 依赖：RAW MTE2→V  保护 ub_x
        mutex_lock("MTE2", MUTEX_IDS[_sync_x_slots[slot]])
        ub_x_tile[:] = gm_x[row]
        mutex_unlock("MTE2", MUTEX_IDS[_sync_x_slots[slot]])
        # ---- Compute 段（PIPE_V）：组内归约 + 归一化 VF 链 ----
        mutex_lock("V", MUTEX_IDS[_sync_x_slots[slot]])
        mutex_lock("V", MUTEX_IDS["ub_mean"])
        ub_mean[:, 0] = ub_x_tile.sum(axis=-1) / td.cpg
        mutex_unlock("V", MUTEX_IDS["ub_mean"])
        mutex_unlock("V", MUTEX_IDS[_sync_x_slots[slot]])
        mutex_lock("V", MUTEX_IDS[_sync_x_slots[slot]])
        mutex_lock("V", MUTEX_IDS["ub_centered"])
        mutex_lock("V", MUTEX_IDS["ub_mean"])
        ub_centered[:] = ub_x_tile - ub_mean
        mutex_unlock("V", MUTEX_IDS["ub_mean"])
        mutex_unlock("V", MUTEX_IDS["ub_centered"])
        mutex_unlock("V", MUTEX_IDS[_sync_x_slots[slot]])
        mutex_lock("V", MUTEX_IDS["ub_centered"])
        mutex_lock("V", MUTEX_IDS["ub_sq"])
        ub_sq[:] = ub_centered * ub_centered
        mutex_unlock("V", MUTEX_IDS["ub_sq"])
        mutex_unlock("V", MUTEX_IDS["ub_centered"])
        mutex_lock("V", MUTEX_IDS["ub_sq"])
        mutex_lock("V", MUTEX_IDS["ub_var"])
        ub_var[:, 0] = ub_sq.sum(axis=-1) / td.cpg
        mutex_unlock("V", MUTEX_IDS["ub_var"])
        mutex_unlock("V", MUTEX_IDS["ub_sq"])
        mutex_lock("V", MUTEX_IDS["ub_var"])
        mutex_lock("V", MUTEX_IDS["ub_var_eps"])
        ub_var_eps[:] = ub_var + EPS
        mutex_unlock("V", MUTEX_IDS["ub_var_eps"])
        mutex_unlock("V", MUTEX_IDS["ub_var"])
        mutex_lock("V", MUTEX_IDS["ub_var_eps"])
        mutex_lock("V", MUTEX_IDS["ub_sqrt"])
        ub_sqrt[:] = np.sqrt(ub_var_eps)
        mutex_unlock("V", MUTEX_IDS["ub_sqrt"])
        mutex_unlock("V", MUTEX_IDS["ub_var_eps"])
        mutex_lock("V", MUTEX_IDS["ub_sqrt"])
        mutex_lock("V", MUTEX_IDS["ub_rstd"])
        ub_rstd[:] = 1.0 / ub_sqrt
        mutex_unlock("V", MUTEX_IDS["ub_rstd"])
        mutex_unlock("V", MUTEX_IDS["ub_sqrt"])
        mutex_lock("V", MUTEX_IDS["ub_centered"])
        mutex_lock("V", MUTEX_IDS["ub_gamma"])
        mutex_lock("V", MUTEX_IDS["ub_beta"])
        mutex_lock("V", MUTEX_IDS["ub_y"])
        mutex_lock("V", MUTEX_IDS["ub_rstd"])
        vf_norm_scale_bias(ub_y, ub_centered, ub_gamma, ub_beta, ub_rstd)
        mutex_unlock("V", MUTEX_IDS["ub_rstd"])
        mutex_unlock("V", MUTEX_IDS["ub_y"])
        mutex_unlock("V", MUTEX_IDS["ub_beta"])
        mutex_unlock("V", MUTEX_IDS["ub_gamma"])
        mutex_unlock("V", MUTEX_IDS["ub_centered"])
        # ---- CopyOut 段（PIPE_MTE3）----
        # 依赖：RAW V→MTE3  保护 ub_y
        mutex_lock("MTE3", MUTEX_IDS["ub_y"])
        gm_y[row] = ub_y
        mutex_unlock("MTE3", MUTEX_IDS["ub_y"])
    release_mutex_id(MUTEX_IDS["ub_rstd"])
    release_mutex_id(MUTEX_IDS["ub_sqrt"])
    release_mutex_id(MUTEX_IDS["ub_var_eps"])
    release_mutex_id(MUTEX_IDS["ub_var"])
    release_mutex_id(MUTEX_IDS["ub_mean"])
    release_mutex_id(MUTEX_IDS["ub_y"])
    release_mutex_id(MUTEX_IDS["ub_beta"])
    release_mutex_id(MUTEX_IDS["ub_gamma"])
    release_mutex_id(MUTEX_IDS["ub_sq"])
    release_mutex_id(MUTEX_IDS["ub_centered"])
    release_mutex_id(MUTEX_IDS["ub_x1"])
    release_mutex_id(MUTEX_IDS["ub_x0"])
