# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

import importlib.util
from pathlib import Path

import pytest
import torch

_spec = importlib.util.spec_from_file_location("validate_task", Path(__file__).parents[1] / "validate_task.py")
task = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(task)


def test_zero_groups_differ_from_a_case_with_an_empty_tensor():
    _, _, error = task._resolve_input_groups({"get_input_groups": lambda: []}, [])
    assert not error["passed"] and error["cases_tested"] == 0
    groups, _, error = task._resolve_input_groups({"get_input_groups": lambda: [[torch.empty(0)]]}, [])
    assert error is None and len(groups) == 1 and groups[0][0].numel() == 0


@pytest.mark.parametrize("rows", [1, 3])
def test_repeated_forward_preserves_shared_views_and_initial_values(rows):
    base = torch.arange(rows * 7).reshape(rows, 7)
    x, y = base[:, 1:5], base[:, 2:6]
    starts = []

    def forward(a, b, same):
        assert a is same and a.stride() == (7, 1)
        assert (a.storage_offset(), b.storage_offset()) == (1, 2)
        starts.append(b[0, 0].item())
        a[0, 1] = 99
        assert b[0, 0].item() == 99
        return a

    def move(inputs):
        return task._copy_case_inputs(inputs, torch.device("cpu"))

    ok, error = task._run_single_case(forward, [x, y, x], 0, move)
    assert ok, error
    assert starts == [2, 2] and base[0, 2].item() == 2


def test_copy_preserves_view_semantics_for_detach():
    base = torch.ones(4)
    plain, view = task._copy_case_inputs([base, base[1:]], torch.device("cpu"))
    plain.detach_()
    with pytest.raises(RuntimeError, match="detach"):
        view.detach_()
    plain[1] = 7
    assert view[0].item() == 7 and base[1].item() == 1


@pytest.mark.parametrize("sliced", [False, True])
def test_inplace_forward_on_non_leaf_input(sliced):
    x = torch.ones(3, requires_grad=True) * 2
    if sliced:
        x = x[::2]

    def move(inputs):
        return task._copy_case_inputs(inputs, torch.device("cpu"))

    ok, error = task._run_single_case(lambda v: v.clamp_min_(3.0), [x], 0, move)
    assert ok, error
    assert x.tolist() == [2.0] * x.numel()
