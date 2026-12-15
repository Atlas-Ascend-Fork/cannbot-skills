#!/usr/bin/env python3
# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------
"""Bind locally imported Python sources to verification and timing."""

import hashlib
import linecache
import sys
from contextlib import contextmanager
from importlib.machinery import PathFinder, SourceFileLoader
from importlib.util import decode_source
from pathlib import Path


class SourceMismatch(ValueError):
    """Local Python source does not match the verified snapshot."""


def check_sources(root, hashes):
    """Check every verified file, including helpers used only by unselected cases."""
    root = Path(root).resolve()
    if not isinstance(hashes, dict):
        raise SourceMismatch("invalid local_source_sha256 in verification report")
    for name, expected in hashes.items():
        try:
            if not isinstance(name, str) or Path(name).is_absolute():
                raise SourceMismatch("invalid local source path")
            path = (root / name).resolve()
            if not path.is_relative_to(root) or path.suffix != ".py" or not path.is_file():
                raise SourceMismatch(f"missing or invalid local source: {name}")
            if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise SourceMismatch(f"local source SHA-256 mismatch: {name}")
        except OSError as exc:
            raise SourceMismatch(f"cannot check local source: {name}") from exc


@contextmanager
def trace_sources(entry, source, reference, verified=None):
    """Compile local imports from hashed bytes, including lazy imports in forward."""
    root = entry.resolve().parent
    hashes = {entry.name: hashlib.sha256(source).hexdigest()}
    if verified is not None:
        check_sources(root, verified)
        if verified.get(entry.name) != hashes[entry.name]:
            raise SourceMismatch("verification does not cover the executed entry")
        hashes.update(verified)

    rejected = []

    class LocalLoader(SourceFileLoader):
        def get_code(self, fullname):
            path = Path(self.path).resolve()
            raw = path.read_bytes()
            key = str(path.relative_to(root))
            digest = hashlib.sha256(raw).hexdigest()
            if path != reference:
                if (verified is not None and key not in verified) or hashes.get(key, digest) != digest:
                    rejected.append(key)
                    raise SourceMismatch(f"unverified local import: {key}")
                hashes[key] = digest
            # Triton decorators use inspect.getsource during module execution.
            linecache.cache[self.path] = (len(raw), None, decode_source(raw).splitlines(True), self.path)
            return self.source_to_code(raw, self.path)

    class LocalFinder:
        @staticmethod
        def find_spec(fullname, path=None, target=None):
            # Only intercept Python files from the verifier's own import root.
            if path is not None and not any(Path(item).is_relative_to(root) for item in path):
                return None
            spec = PathFinder.find_spec(fullname, path, target)
            if (spec and isinstance(spec.loader, SourceFileLoader)
                    and Path(spec.origin).resolve().is_relative_to(root)):
                spec.loader = LocalLoader(fullname, spec.origin)
            return spec

    reference = Path(reference).resolve()
    sys.meta_path.insert(sys.meta_path.index(PathFinder), LocalFinder)
    try:
        yield hashes
        if rejected:  # A per-case runner may have caught the import error.
            raise SourceMismatch(f"unverified local import: {rejected[0]}")
        check_sources(root, hashes)
    finally:
        sys.meta_path.remove(LocalFinder)
