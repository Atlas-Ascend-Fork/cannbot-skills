# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""设备查询子进程的只读隔离与路径边界。"""

import ctypes
import os
from pathlib import Path
import platform
import stat


class ProbeBoundaryError(ValueError):
    """错误码可公开输出，异常中不携带本机路径。"""


def safe_path(value):
    """在探测文件前拒绝系统临时路径及指向该目录的链接。"""
    absolute = Path(os.path.abspath(os.fspath(value)))
    forbidden = Path("/tmp")
    if absolute == forbidden or forbidden in absolute.parents:
        raise ProbeBoundaryError("forbidden_temporary_path")
    # 逐段解析，链接一旦指向禁用目录即停止，不对其中目标执行 stat/readlink。
    pending, resolved, links = list(absolute.parts[1:]), Path("/"), 0
    while pending:
        part = pending.pop(0)
        if part in ("", "."):
            continue
        if part == "..":
            resolved = resolved.parent
            continue
        candidate = resolved / part
        if candidate == forbidden or forbidden in candidate.parents:
            raise ProbeBoundaryError("forbidden_temporary_path")
        try:
            is_link = stat.S_ISLNK(candidate.lstat().st_mode)
        except FileNotFoundError:
            is_link = False
        if is_link:
            links += 1
            if links > 40:
                raise ProbeBoundaryError("path_symlink_loop")
            target = Path(os.readlink(candidate))
            if target.is_absolute():
                resolved = Path("/")
            pending = (
                list(target.parts[1:] if target.is_absolute() else target.parts)
                + pending
            )
        else:
            resolved = candidate
    return resolved


def install_readonly_guard():
    """限制当前进程及后继：普通文件只读，禁止访问系统临时目录。

    仅开放现有 NPU 管理字符节点的读写打开与 ioctl；调用方仍须使用查询
    API 白名单。Linux Landlock 不等于任意程序的完整安全沙箱。
    """
    if platform.system() != "Linux" or platform.machine().lower() not in (
        "x86_64",
        "amd64",
        "aarch64",
        "arm64",
    ):
        raise ProbeBoundaryError("read_only_guard_unsupported_platform")
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    # Linux x86-64／AArch64 的公开 Landlock 系统调用号，独立于 CANN 版本。
    abi = libc.syscall(444, 0, 0, 1)
    if abi < 3:
        raise ProbeBoundaryError("read_only_guard_unavailable")

    class Ruleset(ctypes.Structure):
        _fields_ = [("handled_access_fs", ctypes.c_uint64)]

    class Beneath(ctypes.Structure):
        _pack_ = 1
        _fields_ = [("allowed_access", ctypes.c_uint64), ("parent_fd", ctypes.c_int32)]

    execute, write_file, read_file, read_dir = (1 << n for n in range(4))
    handled = (1 << 15) - 1  # ABI 3：包括截断、创建、删除和重命名。
    ioctl_device = (1 << 15) if abi >= 5 else 0
    attr = Ruleset(handled | ioctl_device)
    ruleset = libc.syscall(444, ctypes.byref(attr), ctypes.sizeof(attr), 0)
    if ruleset < 0:
        raise ProbeBoundaryError("read_only_guard_creation_failed")

    def allow(path, access):
        handle = os.open(path, os.O_PATH | os.O_CLOEXEC)
        try:
            rule = Beneath(access, handle)
            if libc.syscall(445, ruleset, 1, ctypes.byref(rule), 0) != 0:
                raise ProbeBoundaryError("read_only_guard_rule_failed")
        finally:
            os.close(handle)

    try:
        for path in Path("/").iterdir():
            if path.name == "tmp":
                continue
            resolved = path.resolve()
            if resolved == Path("/tmp") or Path("/tmp") in resolved.parents:
                continue
            allow(path, read_file | execute | (read_dir if path.is_dir() else 0))
        devices = list(Path("/dev").glob("davinci*")) + [
            Path("/dev/devmm_svm"),
            Path("/dev/hisi_hdc"),
        ]
        for path in devices:
            if path.exists() and stat.S_ISCHR(path.stat().st_mode):
                allow(path, read_file | write_file | ioctl_device)
        if libc.prctl(38, 1, 0, 0, 0) != 0:
            raise ProbeBoundaryError("read_only_guard_privilege_failed")
        if libc.syscall(446, ruleset, 0) != 0:
            raise ProbeBoundaryError("read_only_guard_activation_failed")
    finally:
        os.close(ruleset)
    return {
        "filesystem": "read_only",
        "temporary_path": "denied",
        "device_access": "query_apis_only",
        "landlock_abi": abi,
    }
