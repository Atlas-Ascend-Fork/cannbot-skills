# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

"""Cache deterministic CPU reference outputs for the operator's precision runners."""

from __future__ import annotations

import hashlib
import io
import json
import os
import pickle
import platform
import sys
import warnings
import zipfile
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from time import perf_counter_ns

import numpy as np

MAX_CACHE_BYTES = 1 << 30
MAX_BYPASS_HINTS = 128


def _file_digest(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _tensor(value, content):
    """Describe the numerical interpretation and expose contiguous bytes for hashing."""
    if isinstance(value, (np.ndarray, np.generic)):
        array = np.asarray(value)
        if array.dtype.kind not in "biufc":
            raise TypeError("golden cache requires numerical arrays")
        raw = (
            np.ascontiguousarray(array).reshape(-1).view(np.uint8) if content else None
        )
        return ("numpy", array.dtype.str, array.shape, array.strides), raw
    torch = sys.modules.get("torch")
    if torch is not None and isinstance(value, torch.Tensor):
        if (
            value.device.type != "cpu"
            or value.layout != torch.strided
            or value.is_quantized
        ):
            raise TypeError("golden cache requires dense CPU tensors")
        raw = (
            (
                value.detach()
                .resolve_conj()
                .resolve_neg()
                .contiguous()
                .reshape(-1)
                .view(torch.uint8)
                .numpy()
            )
            if content
            else None
        )
        return (
            "torch",
            str(value.dtype).split(".")[-1],
            tuple(value.shape),
            value.stride(),
        ), raw
    return None


def _identity(value, content=True):
    if isinstance(value, dict):
        if not all(isinstance(k, str) for k in value):
            raise TypeError("input names must be strings")
        return ["dict", {k: _identity(v, content) for k, v in value.items()}]
    if isinstance(value, (tuple, list)):
        return [type(value).__name__, [_identity(v, content) for v in value]]
    if isinstance(value, Path):
        return [
            "file",
            value.name,
            _file_digest(value) if content else value.stat().st_size,
        ]
    tensor = _tensor(value, content)
    if tensor is not None:
        desc, raw = tensor
        return [desc, hashlib.sha256(raw).hexdigest()] if content else desc
    if isinstance(value, float):
        return ["float", value.hex()]
    if value is None or isinstance(value, (str, bool, int)):
        return value
    raise TypeError(f"unsupported CPU reference input: {type(value).__name__}")


def _runtime():
    info = [
        platform.system(),
        platform.machine(),
        platform.python_version(),
        np.__version__,
        [
            os.environ.get(name)
            for name in (
                "OMP_NUM_THREADS",
                "MKL_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "MKL_CBWR",
            )
        ],
    ]
    torch = sys.modules.get("torch")
    if torch is not None:
        info.extend(
            [
                str(torch.__version__),
                torch.__config__.show(),
                str(torch.get_default_dtype()),
                torch.get_num_threads(),
                torch.get_float32_matmul_precision(),
                torch.backends.mkldnn.enabled,
                torch.backends.cpu.get_cpu_capability(),
                torch.are_deterministic_algorithms_enabled(),
            ]
        )
    return info


def _read(path, key, names):
    with zipfile.ZipFile(path) as archive:
        stored_key, _, duration = archive.comment.partition(b":")
        if stored_key != key.encode() or len(archive.namelist()) != len(names):
            raise ValueError("incomplete golden cache entry")
        values = {}
        for i, name in enumerate(names):
            if f"{i}.npy" in archive.namelist():
                with archive.open(f"{i}.npy") as member:
                    values[name] = np.load(member, allow_pickle=False)
            else:
                import torch

                value = torch.load(
                    io.BytesIO(archive.read(f"{i}.pt")),
                    map_location="cpu",
                    weights_only=True,
                )
                if not isinstance(value, torch.Tensor):
                    raise ValueError("expected a CPU tensor")
                values[name] = value
        return values, int(duration)


@contextmanager
def _cache_lock(directory, *, shared=False):
    # OS locks are released even when a runner is interrupted.
    with (directory / ".lock").open("a+b") as lock:
        if os.name == "nt":
            import msvcrt

            lock.seek(0)
            msvcrt.locking(
                lock.fileno(), msvcrt.LK_RLCK if shared else msvcrt.LK_LOCK, 1
            )
        else:
            import fcntl

            fcntl.flock(lock, fcntl.LOCK_SH if shared else fcntl.LOCK_EX)
        yield


class _BudgetWriter:
    """Stream a trial ZIP within the same disk budget as published entries."""

    def __init__(self, file, directory, limit):
        self.file = file
        self.limit = limit
        entries = [(p.stat(), p) for p in directory.glob("*.zip") if _owned(p)]
        self.oldest = sorted(
            entries, key=lambda pair: pair[0].st_mtime_ns, reverse=True
        )
        self.free = limit - sum(st.st_size for st, _ in entries)
        self.make_room(0)

    def make_room(self, size):
        if size > self.limit:
            raise _TooLarge
        while size > self.free:
            stat, path = self.oldest.pop()
            path.unlink()
            self.free += stat.st_size

    def write(self, data):
        self.make_room(self.file.tell() + len(data))
        return self.file.write(data)

    def flush(self):
        self.file.flush()


class _TooLarge(Exception):
    """The actual serialized ZIP exceeds the project quota."""


def _owned(path):
    return len(path.stem) == 64 and all(c in "0123456789abcdef" for c in path.stem)


@lru_cache(maxsize=128)
def _prepare(directory, limit):
    directory.mkdir(parents=True, exist_ok=True)
    with _cache_lock(directory):
        (directory / ".pending").unlink(missing_ok=True)
        (directory / ".gitignore").write_text("*\n", encoding="ascii")
        _BudgetWriter(None, directory, limit)  # Trim older caches on first use.


def _skip(hint, dest):
    dest.unlink(missing_ok=True)
    hint.touch()
    hints = sorted(
        (p for p in hint.parent.glob("*.skip") if _owned(p)),
        key=lambda p: p.stat().st_mtime_ns,
    )
    for expired in hints[:-MAX_BYPASS_HINTS]:
        expired.unlink()


def _output_bytes(value):
    if isinstance(value, np.ndarray) and not value.dtype.hasobject:
        return value.nbytes
    torch = sys.modules.get("torch")
    if (
        torch is not None
        and isinstance(value, torch.Tensor)
        and value.device.type == "cpu"
    ):
        return value.numel() * value.element_size()
    raise TypeError("expected a NumPy array or CPU tensor")


def _encode(stream, key, names, values, compute_ns):
    with zipfile.ZipFile(stream, "w") as archive:
        archive.comment = f"{key}:{compute_ns}".encode()
        for i, name in enumerate(names):
            value = values[name]
            if isinstance(value, np.ndarray) and not value.dtype.hasobject:
                with archive.open(f"{i}.npy", "w", force_zip64=True) as member:
                    np.save(member, value, allow_pickle=False)
            else:
                import torch

                with archive.open(f"{i}.pt", "w", force_zip64=True) as member:
                    torch.save(value.detach().clone(), member)


def _hash(parts):
    return hashlib.sha256(
        json.dumps(parts, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def cached_golden(
    project,
    inputs,
    compute,
    *,
    outputs,
    target="operator",
    dependencies=(),
    settings=None,
    refresh=False,
    validate=None,
):
    """Return named CPU outputs. compute() runs the reference on private inputs.

    inputs contains all tensor values, initial states and attributes. For intermediate
    outputs use a distinct target. Include helper sources and any extra numerical settings.
    refresh=True remeasures admission. validate(values) checks a fresh result outside
    the timed reference call and must raise on failure.
    """
    project = Path(project)
    names = sorted(outputs)
    if (
        not names
        or len(set(names)) != len(names)
        or not all(isinstance(n, str) and n for n in names)
    ):
        raise ValueError("declare the expected output names")
    directory = project / "reference/.golden-cache"

    def calculate():
        begin = perf_counter_ns()
        values = compute()
        elapsed = perf_counter_ns() - begin
        if not isinstance(values, dict) or set(values) != set(names):
            raise ValueError("the CPU reference must return the declared outputs")
        size = sum(_output_bytes(value) for value in values.values())
        if validate is not None:
            validate(values)
        return values, elapsed, size

    if validate is not None and not refresh:
        raise ValueError("independent validation requires refresh=True")
    try:
        if not directory.is_dir():
            _prepare.cache_clear()
        _prepare(directory, MAX_CACHE_BYTES)
    except OSError as exc:
        warnings.warn(
            f"CPU golden cache unavailable: {exc}", RuntimeWarning, stacklevel=2
        )
        return calculate()[0]
    start = perf_counter_ns()
    source_paths = ("reference/reference.py", *dependencies)
    sources = [_file_digest(project / path) for path in source_paths]
    context = [2, target, names, sources, _runtime(), _identity(settings)]
    hint = directory / (_hash([context, _identity(inputs, False)]) + ".skip")
    if not refresh and hint.is_file():
        return calculate()[0]
    key = _hash([context, _identity(inputs)])
    dest = directory / f"{key}.zip"
    lookup_ns = perf_counter_ns() - start
    if not refresh and dest.is_file():
        try:
            with _cache_lock(directory, shared=True):
                values, prior_compute_ns = _read(dest, key, names)
            try:
                if perf_counter_ns() - start >= prior_compute_ns:
                    with _cache_lock(directory):
                        _skip(hint, dest)
                else:
                    os.utime(dest, None)
            except OSError:
                pass  # A concurrent writer may have evicted the entry.
            return values
        except (
            OSError,
            EOFError,
            ValueError,
            TypeError,
            KeyError,
            ImportError,
            pickle.UnpicklingError,
            RuntimeError,
            zipfile.BadZipFile,
        ):
            pass

    values, compute_ns, size = calculate()
    try:
        with _cache_lock(directory):
            pending = directory / ".pending"
            pending.unlink(missing_ok=True)
            try:
                if lookup_ns >= compute_ns:
                    _skip(hint, dest)
                    return values
                if size > MAX_CACHE_BYTES:
                    raise _TooLarge
                with pending.open("wb") as output:
                    _encode(
                        _BudgetWriter(output, directory, MAX_CACHE_BYTES),
                        key,
                        names,
                        values,
                        compute_ns,
                    )
                begin = perf_counter_ns()
                _read(pending, key, names)
                if lookup_ns + perf_counter_ns() - begin >= compute_ns:
                    _skip(hint, dest)
                else:
                    os.replace(pending, dest)
                    hint.unlink(missing_ok=True)
            except _TooLarge:
                _skip(hint, dest)
            finally:
                pending.unlink(missing_ok=True)
    except OSError as exc:
        warnings.warn(
            f"could not store CPU golden: {exc}", RuntimeWarning, stacklevel=2
        )
    return values
