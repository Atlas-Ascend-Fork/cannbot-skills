# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

"""CPU golden cache behavior across development and precision validation."""

import json
import os
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
import golden_cache as cache


@pytest.fixture
def clock(monkeypatch):
    class Clock(threading.local):
        elapsed = 0

    ticks = Clock()
    monkeypatch.setattr(cache, "perf_counter_ns", lambda: ticks.elapsed)
    return ticks


@pytest.fixture
def cached_golden(clock):
    # Existing correctness tests exercise cases in which caching pays off.
    def run(project, inputs, compute, **kwargs):
        def reference():
            clock.elapsed += 1_000_000
            return compute()

        return cache.cached_golden(project, inputs, reference, **kwargs)

    return run


@pytest.fixture
def project(tmp_path):
    ref = tmp_path / "reference"
    ref.mkdir()
    (ref / "reference.py").write_text("def golden(x): return x * 2\n", encoding="utf-8")
    return tmp_path


def test_reuse_and_invalidation(project, cached_golden):
    calls = []
    inputs = {
        "x": np.arange(6, dtype=np.float32),
        "axis": 0,
        "initial_state": np.array(1),
    }
    helper = project / "helper.py"
    helper.write_text("scale = 2", encoding="utf8")

    def run(**kw):
        def compute():
            calls.append(1)
            return {"y": inputs["x"] * 2}

        return cached_golden(
            project, inputs, compute, outputs=("y",), dependencies=[helper], **kw
        )["y"]

    fresh = run(refresh=True)
    assert np.array_equal(run(), fresh) and len(calls) == 1
    inputs["x"][2] += 1
    assert run()[2] == 6
    inputs["axis"] = 1
    run()
    inputs["initial_state"] += 1
    run()
    (project / "reference/reference.py").write_text(
        "def golden(x): return x + x\n", encoding="utf8"
    )
    run()
    helper.write_text("scale = 2.0", encoding="utf8")
    run()
    run(target="T01/S0")
    run(settings={"precision": "other"})
    assert len(calls) == 8
    run()
    assert len(calls) == 8


def test_same_bytes_different_contracts_do_not_share_outputs(project, cached_golden):
    data = np.zeros(6, dtype=np.float32)
    calls = []

    def sample(x, names=("out",)):
        def run():
            calls.append(1)
            return {n: np.asarray(len(calls)) for n in names}

        return cached_golden(project, {"x": x}, run, outputs=names)

    for value in (data, data.view(np.int32), data.reshape(2, 3), data[::-1]):
        sample(value)
        sample(value)
    sample(data, ("out", "state"))
    assert len(calls) == 5

    with pytest.raises(ValueError, match="declared outputs"):
        cached_golden(project, {}, lambda: {"out": data}, outputs=("out", "state"))


def test_bad_cache_and_failed_refresh(project, cached_golden):
    def good():
        return {"y": np.array([2.5], dtype=np.float64)}

    def fail():
        raise AssertionError("alignment failed")

    def run(fn, **kw):
        return cached_golden(project, {}, fn, outputs=["y"], **kw)

    run(good)
    (entry,) = (project / "reference/.golden-cache").glob("*.zip")
    entry.write_bytes(b"torn")
    assert run(good)["y"].item() == 2.5
    with pytest.raises(AssertionError, match="alignment failed"):
        run(fail, refresh=True)
    assert run(fail)["y"].dtype == np.float64
    assert not any(p.is_dir() for p in entry.parent.iterdir())


def test_concurrent_writers_publish_complete_entries(project, cached_golden):
    def run():
        return cached_golden(
            project, {}, lambda: {"y": np.arange(1024)}, outputs=["y"]
        )["y"]

    with ThreadPoolExecutor(max_workers=4) as pool:
        assert all(
            np.array_equal(v, np.arange(1024))
            for v in pool.map(lambda _: run(), range(12))
        )
    assert len(list((project / "reference/.golden-cache").glob("*.zip"))) == 1


def test_torch_state_and_v1_compare(project, cached_golden):
    torch = pytest.importorskip("torch")
    sys.path.insert(0, str(SCRIPTS.parents[1] / "catlass-op-test/scripts"))
    from compare_precision import compare_case

    initial = torch.tensor([1, 2], dtype=torch.bfloat16)
    args = {"state": initial, "optional": None}

    def compute():
        state = initial.clone().add_(1)
        return {"out": state.to(torch.float64) * 2, "state": state}

    names = ("out", "state")
    baseline = cached_golden(project, args, compute, outputs=names, refresh=True)

    def unexpected():
        pytest.fail("warm cache called the CPU reference")

    hit = cached_golden(project, args, unexpected, outputs=names)
    assert torch.equal(initial, torch.tensor([1, 2], dtype=torch.bfloat16))
    for name in names:
        assert torch.equal(baseline[name], hit[name])
        assert baseline[name].dtype == hit[name].dtype
    policy_file = SCRIPTS.parent / "templates/precision-policy.json"
    policy = json.loads(policy_file.read_text(encoding="utf-8"))
    tensor_spec = {"dtype": "bfloat16", "shape": [2], "required_regions": []}
    expected = {name: tensor_spec.copy() for name in names}
    actual = {n: t.to(torch.bfloat16) for n, t in hit.items()}
    masks = {n: np.ones(2, dtype=bool) for n in names}
    regions = {n: {} for n in names}

    def compare():
        return compare_case(
            actual,
            hit,
            case="warm",
            expected_outputs=expected,
            policy=policy,
            valid_masks=masks,
            regions=regions,
        )

    assert compare()["pass"]
    actual["out"][0] += 10
    assert not compare()["pass"]


@pytest.mark.parametrize(
    "lookup,read,compute,keep",
    [(6, 2, 6, False), (6, 3, 9, False), (6, 4, 9, False), (6, 2, 9, True)],
)
def test_measured_admission_and_hint(
    project, monkeypatch, clock, lookup, read, compute, keep
):
    inputs = {"x": np.arange(8)}
    original_id, original_read = cache._identity, cache._read
    full_checks, reads, calls = [], [], []

    def identity(value, content=True):
        if value is inputs and content:
            clock.elapsed += lookup
            full_checks.append(1)
        return original_id(value, content)

    def read_entry(*args):
        clock.elapsed += read
        reads.append(1)
        return original_read(*args)

    def reference():
        clock.elapsed += compute
        calls.append(1)
        return {"y": inputs["x"] + 3}

    def alignment(values):
        clock.elapsed += 1000
        assert values["y"][0] == 3

    monkeypatch.setattr(cache, "_identity", identity)
    monkeypatch.setattr(cache, "_read", read_entry)

    def run(**kw):
        return cache.cached_golden(project, inputs, reference, outputs=["y"], **kw)

    run(refresh=True, validate=alignment)
    folder = project / "reference/.golden-cache"
    assert bool(list(folder.glob("*.zip"))) == keep
    assert len(reads) == int(lookup < compute)
    assert np.array_equal(run()["y"], inputs["x"] + 3)
    assert len(calls) == (1 if keep else 2)
    assert len(full_checks) == (2 if keep else 1)
    if not keep:
        inputs["x"][0] = 88
        assert run()["y"][0] == 91
        compute = 100
        run(refresh=True)
        assert list(folder.glob("*.zip")) and not list(folder.glob("*.skip"))


def test_quota_eviction_and_peak(project, clock, monkeypatch):
    folder = project / "reference/.golden-cache"

    def sample(n, size=200, **kw):
        def compute():
            clock.elapsed += 500
            return {"out": np.full(size, n, dtype=np.uint8)}

        return cache.cached_golden(project, {"case": n}, compute, outputs=["out"], **kw)

    sample(1)
    (first,) = folder.glob("*.zip")
    item_bytes = first.stat().st_size
    budget = item_bytes * 2
    monkeypatch.setattr(cache, "MAX_CACHE_BYTES", budget)
    original = cache._BudgetWriter.write

    def checked(writer, data):
        result = original(writer, data)
        assert (
            writer.file.tell() + sum(p.stat().st_size for p in folder.glob("*.zip"))
            <= budget
        )
        return result

    monkeypatch.setattr(cache._BudgetWriter, "write", checked)
    sample(2)
    (second,) = set(folder.glob("*.zip")) - {first}
    os.utime(second, (1, 1))
    sample(1)
    sample(3)
    assert first.exists() and not second.exists()
    assert len(list(folder.glob("*.zip"))) == 2
    assert sample(4, budget + 1)["out"].size == budget + 1
    assert len(list(folder.glob("*.zip"))) == 2
    assert not (folder / ".pending").exists()
    # Archive headers alone can put an otherwise small payload over budget.
    monkeypatch.setattr(cache, "MAX_CACHE_BYTES", 32)
    sample(5, 1)
    assert not list(folder.glob("*.zip")) and not (folder / ".pending").exists()


def test_later_slow_hit_retires_entry(project, cached_golden, clock, monkeypatch):
    def run():
        return cached_golden(project, {}, lambda: {"out": np.ones(1)}, outputs=["out"])

    run()
    read = cache._read

    def slow(*args):
        clock.elapsed += 2_000_000
        return read(*args)

    monkeypatch.setattr(cache, "_read", slow)
    assert run()["out"].item() == 1
    folder = project / "reference/.golden-cache"
    assert list(folder.glob("*.skip")) and not list(folder.glob("*.zip"))


def test_concurrent_processes_share_one_budget(project):
    script = """
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, sys.argv[1])
import golden_cache as cache
cache.MAX_CACHE_BYTES = 7000
ticks = [0]
cache.perf_counter_ns = lambda: ticks[0]
i = int(sys.argv[3])
def calculate():
    ticks[0] += 1000
    return {"y": np.full(4096, i, dtype=np.uint8)}
value = cache.cached_golden(Path(sys.argv[2]), {"i": i}, calculate, outputs=["y"])
assert np.all(value["y"] == i)
"""

    def run(i):
        subprocess.run(
            [sys.executable, "-B", "-c", script, str(SCRIPTS), str(project), str(i)],
            check=True,
        )

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(run, range(4)))
    folder = project / "reference/.golden-cache"
    (entry,) = folder.glob("*.zip")
    assert entry.stat().st_size <= 7000 and not (folder / ".pending").exists()


def test_alignment_failure_preserves_previous_entry(project, cached_golden):
    args = {"outputs": ["y"], "refresh": True}

    def result():
        return {"y": np.ones(1)}

    cached_golden(project, {}, result, **args)

    def reject(_values):
        raise ValueError("independent comparison failed")

    with pytest.raises(ValueError, match="independent comparison"):
        cached_golden(project, {}, result, validate=reject, **args)
    assert (
        cached_golden(project, {}, lambda: pytest.fail("lost golden"), outputs=["y"])[
            "y"
        ].item()
        == 1
    )
