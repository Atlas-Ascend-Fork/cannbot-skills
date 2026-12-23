# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

"""``fused_verify.py`` / ``fused_bench.py`` 共用的任务装载与输入工具。

只做路径解析、模块导入与张量搬运；不 import torch_npu / triton，便于在 CPU 上单测。
"""

import hashlib
import importlib
import json
import os
import sys

DEFAULT_IMPL_NAME = "triton_ascend_impl"


class DistGroup:
    """``torch.distributed`` 的薄适配层：把属性式读取改成公开接口。

    torch.distributed 只有 ``get_rank()`` / ``get_world_size()`` 函数，没有
    ``.rank`` / ``.world_size`` 属性；直接把它当替身用会在多卡下 AttributeError。
    """

    def __init__(self, dist):
        self._dist = dist

    def get_rank(self) -> int:
        return self._dist.get_rank()

    def get_world_size(self) -> int:
        return self._dist.get_world_size()

    def all_gather_object(self, out, obj):
        self._dist.all_gather_object(out, obj)

    def all_reduce(self, tensor, op=None, group=None):
        self._dist.all_reduce(tensor, op=op, group=group)

    def barrier(self):
        self._dist.barrier()


class SingleRankGroup:
    """W=1 直接运行时的进程组替身：集合调用只在本 rank 上完成。"""

    def get_rank(self) -> int:
        return 0

    def get_world_size(self) -> int:
        return 1

    def all_gather_object(self, out, obj):
        out[0] = obj

    def all_reduce(self, tensor, op=None, group=None):
        return None

    def barrier(self):
        return None

    def destroy_process_group(self):
        return None


def apply_contract_env(contract) -> None:
    """把 ``_dist.json.env`` 白名单里的键落到进程环境（不覆盖已显式设置的值）。"""
    import os

    for key, value in dict(getattr(contract, "env", {}) or {}).items():
        if isinstance(value, bool):
            text = "1" if value else "0"
        else:
            text = str(value)
        os.environ.setdefault(key, text)


def load_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: str, data) -> None:
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def _task_stem(op_name: str) -> str:
    return op_name.removesuffix("_torch")


def resolve_sibling(verify_dir: str, op_name: str, suffix: str) -> str | None:
    """定位任务旁文件：``{op}`` 与 ``{op}_torch`` 两个命名都接受。"""
    stem = _task_stem(op_name)
    for name in (stem, f"{stem}_torch"):
        path = os.path.join(verify_dir, name + suffix)
        if os.path.isfile(path):
            return path
    return None


def dist_contract_path(verify_dir: str, op_name: str) -> str | None:
    return resolve_sibling(verify_dir, op_name, "_dist.json")


def resolve_contract(verify_dir: str, op_name: str, world_size: int):
    """定位并加载任务契约，校验 ``world_size`` 与实际进程组一致。"""
    import dist_contract

    path = dist_contract_path(verify_dir, op_name)
    if path is None:
        path = dist_contract.find_dist_contract(verify_dir)
    if path is None:
        raise RuntimeError(f"{verify_dir} 下找不到 {op_name}_dist.json")
    contract = dist_contract.load_dist_contract(path)
    if contract.world_size != world_size:
        raise RuntimeError(
            f"world_size 不一致: _dist.json={contract.world_size} HCCL={world_size}"
        )
    return contract, path


def parse_cases(spec, total: int) -> list[int]:
    """解析 ``all`` / ``0-13`` / ``0,3,5`` 形式的用例下标。"""
    if spec in (None, "", "all"):
        return list(range(total))
    out = []
    for part in str(spec).split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part[1:]:
            lo, hi = part.split("-", 1)
            out.extend(range(int(lo), int(hi) + 1))
        else:
            out.append(int(part))
    return [i for i in out if 0 <= i < total]


def as_output_list(out) -> list:
    if isinstance(out, (tuple, list)):
        return list(out)
    return [out]


def import_module(verify_dir: str, name: str):
    verify_dir = os.path.abspath(verify_dir)
    if verify_dir not in sys.path:
        sys.path.insert(0, verify_dir)
    return importlib.import_module(name)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def module_sha256(module) -> str:
    path = getattr(module, "__file__", None)
    return sha256_file(path) if path and os.path.isfile(path) else ""


def _clone_tree(inputs, storage_map=None):
    """深拷贝输入树，同时保留输入之间的共享存储关系。

    逐个 ``x.clone()`` 会把同一底层 Tensor 的重叠切片拆成互不相干的存储，
    使"参考实现写 A 切片、被测实现漏写但读 B 切片"的作弊行为无法被测出。
    这里按存储对象去重克隆，再在同一份存储上重建每个视图的 offset/stride。
    """
    import torch

    if storage_map is None:
        storage_map = {}
    if not isinstance(inputs, torch.Tensor):
        if isinstance(inputs, list):
            return [_clone_tree(item, storage_map) for item in inputs]
        if isinstance(inputs, tuple):
            return tuple(_clone_tree(item, storage_map) for item in inputs)
        return inputs
    tensor = inputs
    key = tensor.untyped_storage().data_ptr()
    if key not in storage_map:
        storage_map[key] = tensor.untyped_storage().clone()
    new_storage = storage_map[key]
    view = torch.empty(0, dtype=tensor.dtype, device=tensor.device)
    return view.set_(new_storage, tensor.storage_offset(), tensor.size(), tensor.stride())


def clone_inputs(inputs):
    """隔离输入但保留输入间共享存储关系（别名/重叠切片）的语义。"""
    import torch

    tree = _clone_tree(inputs)
    if isinstance(tree, (list, tuple)):
        return list(tree) if isinstance(tree, list) else tree
    return [tree]


def move_to_device(inputs, device):
    return _move_tree(inputs, device)


def _move_tree(x, device):
    import torch

    if isinstance(x, torch.Tensor):
        return x.to(device)
    if isinstance(x, list):
        return [_move_tree(item, device) for item in x]
    if isinstance(x, tuple):
        return tuple(_move_tree(item, device) for item in x)
    return x


def _load_model_class(module, primary, fallback=None):
    cls = getattr(module, primary, None)
    if cls is None and fallback:
        cls = getattr(module, fallback, None)
    if cls is None:
        raise RuntimeError(
            f"模块 {getattr(module, '__name__', module)!r} 未提供 {primary} 类"
            + (f"（或 {fallback}）" if fallback else "")
        )
    return cls


def load_models(base_mod, impl_mod):
    """实例化金标与实现；实现统一按 ModelNew 约定加载（兼容旧 Model）。"""
    base_cls = _load_model_class(base_mod, "Model")
    impl_cls = _load_model_class(impl_mod, "ModelNew", "Model")
    base_init = getattr(base_mod, "get_init_inputs", None)
    impl_init = getattr(impl_mod, "get_init_inputs", None)
    if not callable(base_init) and not callable(impl_init):
        raise RuntimeError("任务模块未提供 get_init_inputs()")
    base_params = base_init() if callable(base_init) else impl_init()
    impl_params = impl_init() if callable(impl_init) else base_init()
    base_model = base_cls(*base_params)
    impl_model = impl_cls(*impl_params)
    return base_model, impl_model


def load_task_cases(base_mod) -> list:
    """优先 ``get_input_groups()``，回落 ``get_inputs()``（单 case 视为一组）。"""
    if hasattr(base_mod, "get_input_groups"):
        return list(base_mod.get_input_groups())
    return [list(base_mod.get_inputs())]


def resolve_output_roles(outputs_declared, n_outputs: int) -> list[str]:
    """``_dist.json.test.accuracy.outputs`` → 每个输出下标的角色；未声明的按 float。"""
    roles = ["float"] * n_outputs
    for item in outputs_declared or ():
        index = item.get("index")
        role = item.get("role")
        if isinstance(index, int) and 0 <= index < n_outputs and role:
            roles[index] = role
    return roles


def apply_task_binding(verify_dir: str, op_name: str, result: dict) -> dict:
    """把正式门禁要求的任务绑定/输入绑定字段写入报告。

    与 verify.py / benchmark.py 的 `_check_baseline_integrity` 同一套口径：
    报告须携带 `launch_contract_sha256`（已 lock 的任务才要求）与
    `input_sha256`（冻结输入摘要），否则 `check_launch_path.py --phase fusion`
    会拒绝这份融合报告。
    """
    from pathlib import Path as _Path

    try:
        from _baseline_integrity import _check_baseline_integrity
    except ImportError:
        return result
    try:
        task = _check_baseline_integrity(verify_dir, op_name)
    except Exception:
        return result
    for key, value in (task or {}).items():
        result.setdefault(key, value)
    return result
