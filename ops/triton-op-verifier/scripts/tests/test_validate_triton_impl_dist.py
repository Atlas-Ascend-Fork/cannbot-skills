# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

"""分布式任务的 AST 白名单条件化（仅存在 `_dist.json` 时放行分布式库）。"""

import textwrap

import pytest

import validate_triton_impl as vti

DIST_CODE = textwrap.dedent(
    """
    import torch
    import torch.nn as nn
    import triton
    import triton.language as tl
    import triton_dist

    @triton.jit
    def add_kernel(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        x = tl.load(x_ptr + offs, mask=offs < n)
        tl.store(y_ptr + offs, x + 1, mask=offs < n)

    class ModelNew(nn.Module):
        def forward(self, x):
            y = torch.empty_like(x)
            add_kernel[(1,)](x, y, x.numel(), BLOCK=128)
            return y
    """
)


@pytest.fixture(autouse=True)
def _reset_dist_mode():
    original = vti._DIST_MODE_ENABLED
    yield
    vti._DIST_MODE_ENABLED = original


def test_has_dist_sidecar_detects_sibling(tmp_path):
    code = tmp_path / "generated_code.py"
    code.write_text("", encoding="utf-8")
    (tmp_path / "0_Op_dist.json").write_text("{}", encoding="utf-8")
    assert vti._has_dist_sidecar(str(code))


def test_has_dist_sidecar_searches_ancestors(tmp_path):
    nested = tmp_path / "output" / "iter_0"
    nested.mkdir(parents=True)
    code = nested / "generated_code.py"
    code.write_text("", encoding="utf-8")
    (tmp_path / "0_Op_dist.json").write_text("{}", encoding="utf-8")
    assert vti._has_dist_sidecar(str(code))


def test_has_dist_sidecar_false_for_plain_single_card(tmp_path):
    code = tmp_path / "generated_code.py"
    code.write_text("", encoding="utf-8")
    assert not vti._has_dist_sidecar(str(code))
    assert not vti._has_dist_sidecar("<unknown>")


def test_allowed_import_roots_are_conditional(monkeypatch):
    monkeypatch.setattr(vti, "_DIST_MODE_ENABLED", False)
    assert "triton_dist" not in vti._allowed_import_roots()
    monkeypatch.setattr(vti, "_DIST_MODE_ENABLED", True)
    assert "triton_dist" in vti._allowed_import_roots()
    assert "shmem" in vti._allowed_import_roots()


def test_triton_dist_import_rejected_without_dist_task(monkeypatch):
    monkeypatch.setattr(vti, "_DIST_MODE_ENABLED", False)
    result = vti.validate(DIST_CODE, "<unknown>")
    check = result["checks"]["no_external_delegation"]
    assert not check["passed"]
    assert any("triton_dist" in item["call"] for item in check["violations"])


def test_triton_dist_import_allowed_with_dist_task(tmp_path, monkeypatch):
    (tmp_path / "0_Op_dist.json").write_text("{}", encoding="utf-8")
    code_path = tmp_path / "generated_code.py"
    code_path.write_text(DIST_CODE, encoding="utf-8")
    result = vti.validate(DIST_CODE, str(code_path))
    check = result["checks"]["no_external_delegation"]
    assert check["passed"], check.get("violations")


def test_collective_calls_are_loop_allowed():
    assert vti._resolved_call_allowed(("dist", "all_to_all_single"))
    assert vti._resolved_call_allowed(("torch.distributed", "all_reduce"))
    assert not vti._resolved_call_allowed(("torch", "matmul"))
