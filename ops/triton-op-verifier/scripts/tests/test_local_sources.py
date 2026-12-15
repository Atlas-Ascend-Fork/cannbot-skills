# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

"""Coverage for local helpers and the corresponding performance evidence."""

import hashlib
import importlib
import json
import os
import py_compile
import sys

import pytest

from _common_utils import load_implementation
from _local_sources import SourceMismatch, trace_sources
from check_launch_path import check_multikernel_perf_floor


@pytest.fixture
def task(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(tmp_path))
    entry = tmp_path / "sample_impl.py"
    entry.write_bytes(b"def run():\n    import sample_helper\n    return sample_helper.value\n")
    helper = tmp_path / "sample_helper.py"
    helper.write_bytes(b"value = 1\n")
    yield entry, helper
    sys.modules.pop("sample_helper", None)
    sys.modules.pop("sample_impl", None)


def test_lazy_import_hashes_executed_bytes_not_old_pyc(task):
    entry, helper = task
    stamp = helper.stat().st_mtime_ns
    py_compile.compile(str(helper), doraise=True)
    helper.write_bytes(b"value = 8\n")
    os.utime(helper, ns=(stamp, stamp))
    before = list(sys.meta_path)
    with trace_sources(entry, entry.read_bytes(), entry.parent / "ref.py") as hashes:
        model = load_implementation(entry, entry.read_bytes())
        assert model.run() == 8
    assert hashes[helper.name] == hashlib.sha256(helper.read_bytes()).hexdigest()
    assert sys.meta_path == before


@pytest.mark.parametrize("event", ["before", "during", "deleted", "unknown", "outside", "same"])
def test_local_dependency_gate(task, event):
    entry, helper = task
    source = entry.read_bytes()
    verified = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in task}
    if event == "before":
        helper.write_bytes(b"value = 8\n")
    if event == "deleted":
        helper.unlink()
    if event == "unknown":
        verified.pop(helper.name)
    if event == "outside":
        verified["../other.py"] = "f" * 64
    entered = []
    before = list(sys.meta_path)

    def time_case():
        with trace_sources(entry, source, entry.parent / "ref.py", verified) as actual:
            entered.append(True)
            assert importlib.import_module("sample_helper").value == 1
            if event == "during":
                helper.write_bytes(b"value = 8\n")
        return actual

    if event == "same":
        assert time_case() == verified
    else:
        with pytest.raises(SourceMismatch):
            time_case()
        if event in ("before", "deleted", "outside"):
            assert not entered
    assert sys.meta_path == before


@pytest.mark.parametrize("phase", ["fusion", "final"])
@pytest.mark.parametrize("event", ["matching", "missing", "different"])
def test_multifile_evidence(tmp_path, phase, event):
    it = tmp_path / "output/iter_0"
    it.mkdir(parents=True)
    sources = {"entry.py": "a" * 64, "helper.py": "b" * 64}
    verification = dict(path="output/iter_0/verify/verify_result.json", total_cases=1,
                        executed_baseline_sha256=sources["entry.py"], local_source_sha256=sources)
    perf = dict(total_cases=1, implementation_sha256=sources["entry.py"],
                per_shape_results=[dict(case_idx=1, speedup_vs_torch=1.2, status="pass")])
    if event != "missing":
        perf["local_source_sha256"] = dict(sources)
        if event == "different":
            perf["local_source_sha256"]["helper.py"] = "c" * 64
    (it / "perf_result.json").write_text(json.dumps(perf), encoding="utf-8")
    if event == "matching":
        assert check_multikernel_perf_floor(tmp_path, phase, 1, verification=verification)["iter"] == "iter_0"
    else:
        with pytest.raises(ValueError, match="local sources"):
            check_multikernel_perf_floor(tmp_path, phase, 1, verification=verification)
