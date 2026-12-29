# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

import pytest
import torch

import verify


def run(reference, candidate, *inputs):
    verify.run_single_case(
        verify.ModelPair(reference, candidate, "cpu"),
        inputs,
        "cpu",
        verify.CaseContext(1, 1),
    )


def test_wrong_inplace_return_fails_and_source_can_be_retried():
    x = torch.tensor([2.0, 3.0])

    def reference(v):
        return v.add_(1)

    with pytest.raises(AssertionError):
        run(reference, lambda v: v.add_(99), x)
    run(reference, reference, x)
    assert x.tolist() == [2.0, 3.0]


@pytest.mark.parametrize("result", ["input", "copy", "view"])
def test_correct_result_cannot_hide_extra_write(result):
    def candidate(x):
        x.add_(1)
        if result == "input":
            return x
        return x.clone() if result == "copy" else x.view_as(x)

    x = torch.zeros(2)
    with pytest.raises(AssertionError):
        run(lambda v: v + 1, candidate, x)
    assert x.tolist() == [0, 0]


def test_candidate_return_checks_writeback_even_when_reference_returns_copy():
    def reference(x):
        x.add_(1)
        return {"out": x + 5}

    with pytest.raises(AssertionError):
        run(reference, lambda x: {"out": x.add_(6)}, torch.zeros(2))


def test_extra_write_through_alias_next_to_declared_cache():
    def reference(cache, group):
        cache.add_(1)
        return cache.clone()

    def candidate(cache, group):
        result = reference(cache, group)
        group["x"][0].data.fill_(-0.0)
        return result

    reference.verify_mutable_inputs = (0,)
    x = torch.zeros(4)
    group = {"x": [x, x[1:]]}
    run(reference, reference, torch.zeros(2), group)
    with pytest.raises(AssertionError):
        run(reference, candidate, torch.zeros(2), group)


def test_readonly_check_allows_unchanged_bytes_and_shared_updates():
    def update(a, b):
        a.add_(1)
        return b.clone()

    x = torch.zeros(5)
    run(update, update, x[:3], x[1:])
    run(lambda a: a.clone(), lambda a: a.add_(0).clone(), x)
    run(lambda a: a.clone(), lambda a: a, torch.tensor([float("nan"), -0.0]))


def test_extra_write_next_to_implicit_update_in_same_storage():
    def update(a, b):
        return a.add_(1).clone()

    def candidate(a, b):
        result = update(a, b)
        b[-1] = 2
        return result

    x = torch.zeros(5)
    run(update, update, x[:2], x[2:])
    with pytest.raises(AssertionError, match="未改写的输入视图"):
        run(update, candidate, x[:2], x[2:])


@pytest.mark.parametrize("change", ["data", "set", "offset", "transpose"])
def test_readonly_alias_must_keep_storage_and_layout(change):
    def reference(cache, other):
        return cache.add_(1)

    def candidate(cache, other):
        if change == "data":
            other.data = other + 2
        elif change == "set":
            other.set_(other + 2)
        elif change == "offset":
            other.set_(other.untyped_storage(), 0, other.shape, other.stride())
        else:
            other.transpose_(0, 1)
        return cache.add_(1)

    x = torch.arange(12.0).reshape(4, 3)
    run(reference, reference, x[:2], x[2:])
    with pytest.raises(AssertionError):
        run(reference, candidate, x[:2], x[2:])


def test_readonly_nested_tensor_cannot_be_replaced_behind_a_copy():
    def reference(group):
        return group["items"][0] + 1

    def wrong(group):
        group["items"][0] = reference(group)
        return group["items"][0].clone()

    group = {"items": [torch.zeros(2)]}
    with pytest.raises(AssertionError):
        run(reference, wrong, group)

    def consume(group):
        return group["items"].pop().clone()

    run(consume, consume, group)


@pytest.mark.parametrize("bug", ["correct", "missing", "wrong_slot", "guard"])
def test_none_return_checks_writes_and_untouched_storage(bug):
    base = torch.full((9,), -3.0)
    cache = base[1::2]

    def reference(x):
        x[1] = 7

    def candidate(x):
        if bug != "missing":
            x[2 if bug == "wrong_slot" else 1] = 7
        if bug == "guard":
            x.as_strided((1,), (1,), 0).fill_(-3.000001)

    if bug == "correct":
        run(reference, candidate, cache)
    else:
        with pytest.raises(AssertionError):
            run(reference, candidate, cache)
    assert torch.equal(base, torch.full((9,), -3.0))


def test_nested_aliases_keep_offset_stride_and_identity():
    base = torch.arange(12)
    view = base[1:9:2]

    def forward(x, pair):
        other, same = pair
        assert same is x
        assert x.stride() == (2,) and x.storage_offset() == 1
        x[1] = 99
        assert other[3].item() == 99

    run(forward, forward, view, (base, view))
    assert base.tolist() == list(range(12))


def test_declared_writeback_with_separate_output():
    def reference(cache, x):
        cache.copy_(x)
        return x + 1

    reference.verify_mutable_inputs = (0,)
    x = torch.ones(4)
    run(reference, reference, torch.zeros_like(x), x)
    with pytest.raises(AssertionError):
        run(reference, lambda cache, x: x + 1, torch.zeros_like(x), x)


def test_declared_inplace_return_requires_object_identity():
    def reference(x):
        return x.add_(1)

    reference.verify_mutable_inputs = (0,)
    with pytest.raises(AssertionError, match="原地输入"):
        run(reference, lambda x: x.add_(1).clone(), torch.zeros(2))


def test_declared_dict_output_matches_tensor_by_key():
    def reference(d):
        d["x"].add_(1)
        return d

    reference.verify_mutable_inputs = (0,)
    data = {"x": torch.zeros(2), "y": torch.ones(2)}
    run(reference, lambda d: {"y": d["y"], "x": d["x"].add_(1)}, data)
    with pytest.raises(AssertionError, match="原地输入"):
        run(reference, lambda d: {"x": d["x"].add_(1).clone(), "y": d["y"]}, data)
    with pytest.raises(AssertionError):
        run(reference, lambda d: {"x": d["x"].add_(1)}, data)


@pytest.mark.parametrize(
    "shape, wrong_shape",
    [((2, 3), (6,)), ((2, 3), (3, 2)), ((0, 3), (0, 4)), ((), (1,))],
)
def test_compute_output_rejects_same_numel_wrong_shape(shape, wrong_shape):
    def reference(x):
        return x + 1

    x = torch.zeros(shape)
    run(reference, reference, x)
    with pytest.raises(AssertionError, match="输出形状不一致"):
        run(reference, lambda v: (v + 1).reshape(wrong_shape), x)


def test_nested_output_checks_writeback_and_other_results():
    def reference(x):
        return {"results": [(x.add_(1), x + 2)]}

    x = torch.zeros(2, 3)
    run(reference, reference, x)
    with pytest.raises(AssertionError, match="输出形状不一致"):
        run(reference, lambda v: {"results": [(v.add_(1), (v + 2).flatten())]}, x)
    with pytest.raises(AssertionError):
        run(reference, lambda v: {"results": [(v + 1, v + 3)]}, x)
    with pytest.raises(AssertionError):
        run(reference, lambda v: {"results": [(v.add_(1), v + 20)]}, x)
    with pytest.raises(AssertionError):
        run(reference, lambda v: {"results": [(v.add_(1), 3)]}, x)


@pytest.mark.parametrize(
    "result", [{}, [], (), {"state": []}, [{}], {"state": None}, (None, [None])]
)
def test_empty_or_none_outputs_check_writeback(result):
    def update(cache):
        cache.add_(1)
        return result

    cache = torch.zeros(2)
    run(update, update, cache)
    with pytest.raises(AssertionError):
        run(update, lambda x: result, cache)


@pytest.mark.parametrize("size", [0, 2])
def test_nested_optional_output_with_result_keeps_declared_scope(size):
    def update(cache):
        cache.add_(1)
        return {"state": None, "out": torch.ones(size)}

    def missed(cache):
        return {"state": None, "out": torch.ones(size)}

    run(update, missed, torch.zeros(2))
    update.verify_mutable_inputs = (0,)
    with pytest.raises(AssertionError):
        run(update, missed, torch.zeros(2))


def test_lazy_buffer_probe_after_inplace_relu(monkeypatch):
    class Model(torch.nn.Module):
        def __init__(self, last):
            super().__init__()
            self.last = last

        def forward(self, x):
            x.relu_()
            if not hasattr(self, "gain"):
                self.register_buffer("gain", x.new_tensor([1.0, self.last]))
            return x * self.gain

    monkeypatch.setattr(verify, "_HIDDEN_STATE_PROBE_ARMED", True)
    with torch.enable_grad():
        x = torch.tensor([1.0, -1.0], requires_grad=True).clone()
        # ReLU 后第二个输出总为零，只有真实探针能发现 gain 不一致。
        with pytest.raises(verify.HiddenStateMismatch, match="gain"):
            run(Model(1.0), Model(2.0), x)
        run(Model(1.0), Model(1.0), x)
        assert x.tolist() == [1.0, -1.0]


def test_probe_warmup_cannot_change_formal_inputs(monkeypatch):
    monkeypatch.setattr(verify, "_HIDDEN_STATE_PROBE_ARMED", True)

    def probe(fw, impl, *, sample_inputs, run_fn, options):
        run_fn(fw, sample_inputs)
        run_fn(impl, sample_inputs)
        return {"status": "SKIP"}

    monkeypatch.setattr(verify, "_hidden_state_probe", probe)
    starting_values = []

    def forward(x):
        starting_values.append(x.tolist())
        x.add_(1)

    run(forward, forward, torch.tensor([2, 3]))
    assert starting_values == [[2, 3]] * 4


def test_zero_writes_preserve_nan_guards_and_empty_views():
    def no_writes(cache, empty):
        assert empty.numel() == 0

    cache = torch.tensor([float("nan"), -0.0])
    run(no_writes, no_writes, cache, cache[2:])


def test_mixed_dtype_views_share_an_isolated_backing():
    raw = torch.arange(9, dtype=torch.uint8)
    words = raw[:8].view(torch.int32)

    def forward(x, bytes_):
        x.zero_()
        assert bytes_.tolist() == [0] * 8 + [8]

    run(forward, forward, words, raw)
    assert raw.tolist() == list(range(9))


def test_changed_float_slots_use_existing_compute_tolerance():
    def reference(cache):
        cache.fill_(1.0)

    def candidate(cache):
        cache.fill_(1.0000001)

    run(reference, candidate, torch.zeros(4))


def test_repeated_slice_checks_one_window_and_both_guards(monkeypatch):
    cache = torch.zeros(4096)[100:116]
    calls = []
    compare = verify.compare

    def record(ref, impl, *args, **kwargs):
        calls.append(ref.numel())
        return compare(ref, impl, *args, **kwargs)

    def reference(x, other):
        x.fill_(1.0)

    def rounded(x, other):
        x.fill_(1.0000001)

    monkeypatch.setattr(verify, "compare", record)
    run(reference, rounded, cache, [cache])
    assert calls == [16]
    for slot in (99, 116):
        def corrupt(x, other, slot=slot):
            rounded(x, other)
            x.as_strided((1,), (1,), slot).fill_(1)

        with pytest.raises(AssertionError, match="保护字节"):
            run(reference, corrupt, cache, [cache])


def test_duplicate_argument_still_checks_later_identity():
    def reference(x, group):
        x.add_(1)

    def replaced(x, group):
        x.add_(1)
        group[0] = x.detach()

    x = torch.zeros(2)
    with pytest.raises(AssertionError, match="对象被替换"):
        run(reference, replaced, x, [x])


def test_exact_writeback_only_covers_the_same_output_pair():
    def reference(x):
        return x.add_(1)

    def wrong_output(x):
        x.add_(1)
        return x + 2

    with pytest.raises(verify.AccuracyError):
        run(reference, wrong_output, torch.zeros(4))


def test_odd_byte_guard_after_typed_view():
    words = torch.arange(9, dtype=torch.uint8)[:8].view(torch.int32)

    def reference(x):
        x.zero_()

    def wrong(x):
        x.zero_()
        tail = x.view(torch.uint8).as_strided((1,), (1,), 8)
        tail.zero_()

    run(reference, reference, words)
    with pytest.raises(AssertionError, match="尾部保护字节"):
        run(reference, wrong, words)


def test_nested_cache_isolated_and_checked():
    cache = {"state": torch.zeros(4)}

    def reference(arg):
        arg["state"][1] = 3

    run(reference, reference, cache)
    with pytest.raises(AssertionError):
        run(reference, lambda arg: None, cache)
    assert not cache["state"].any()


@pytest.mark.parametrize("declaration", [(), (0,)])
def test_no_output_cannot_drop_second_cache(declaration):
    def reference(a, b):
        a.fill_(1)
        b.fill_(2)

    def missing_second(a, b):
        a.fill_(1)

    reference.verify_mutable_inputs = declaration
    args = (torch.zeros(3), torch.zeros(3))
    run(reference, reference, *args)
    with pytest.raises(AssertionError):
        run(reference, missing_second, *args)


def test_declared_cache_does_not_hide_a_returned_input():
    def reference(x, cache):
        cache.fill_(2)
        return x.add_(1)

    def wrong(x, cache):
        cache.fill_(2)
        return x + 1

    reference.verify_mutable_inputs = (1,)
    with pytest.raises(AssertionError):
        run(reference, wrong, torch.zeros(4), torch.zeros(4))


def test_rebinding_preserves_object_but_breaks_external_alias():
    def reference(x):
        return x.add_(1)

    def wrong(x):
        x.set_(x + 1)
        return x

    reference.verify_mutable_inputs = (0,)
    run(reference, lambda x: x.copy_(x + 1), torch.zeros(3))
    with pytest.raises(AssertionError, match="底层存储"):
        run(reference, wrong, torch.zeros(3))


def test_nested_rebinding_cannot_replace_shared_storage():
    def reference(group):
        group["cache"].add_(1)

    def wrong(group):
        group["cache"] = group["cache"] + 1

    with pytest.raises(AssertionError, match="底层存储"):
        run(reference, wrong, {"cache": torch.zeros(3)})


@pytest.mark.parametrize("container", [list, tuple, dict])
def test_returned_nested_input_must_be_written_back(container):
    tensor = torch.zeros(3)
    key = "cache" if container is dict else 0
    group = {key: tensor} if container is dict else container([tensor])

    def reference(arg):
        return arg[key].add_(1)

    run(reference, reference, group)
    with pytest.raises(AssertionError):
        run(reference, lambda arg: arg[key] + 1, group)
    reference.verify_mutable_inputs = (0,)
    with pytest.raises(AssertionError, match="原地输入"):
        run(reference, lambda arg: arg[key].add_(1).clone(), group)


def test_reference_cannot_replace_storage_behind_an_alias():
    def reference(x, alias):
        x.set_(x + 1)
        return x

    base = torch.zeros(3)
    with pytest.raises(AssertionError, match="参考实现.*底层存储"):
        run(reference, lambda x, alias: x.add_(1), base, base[:])


@pytest.mark.parametrize("step", [0, 2])
def test_integer_position_is_exact_even_with_float_inputs(step):
    def reference(x, pos):
        pos.add_(1)
        return x.round().int()

    def candidate(x, pos):
        pos.add_(step)
        return x.round().int()

    reference.verify_mutable_inputs = (1,)
    with pytest.raises(AssertionError, match="整数写回"):
        run(reference, candidate, torch.ones(3), torch.tensor([12], dtype=torch.int32))


def test_ordinary_quantized_output_retains_tolerance():
    run(lambda x: x.int(), lambda x: x.int() + 1, torch.ones(4))


@pytest.mark.parametrize("dtype", [torch.uint8, torch.int32])
def test_disjoint_mixed_views_use_their_own_dtype(dtype):
    raw = torch.zeros(6)
    header = raw[:2].view(dtype)
    cache = raw[2:]

    def reference(meta, values):
        values.fill_(1.0)

    def candidate(meta, values):
        values.fill_(1.00000036)

    def corrupt(meta, values):
        candidate(meta, values)
        meta[0] = 1

    run(reference, candidate, header, cache)
    with pytest.raises(AssertionError):
        run(reference, corrupt, header, cache)


def test_integer_alias_of_float_write_remains_exact():
    raw = torch.zeros(2)

    def reference(values, header):
        values.fill_(1.0)

    def candidate(values, header):
        values.fill_(1.0000001)

    run(reference, reference, raw, raw.view(torch.int32))
    with pytest.raises(AssertionError):
        run(reference, candidate, raw, raw.view(torch.int32))


def test_plain_tensor_can_detach_in_place():
    def forward(x):
        x.detach_()
        return x + 1

    run(forward, forward, torch.zeros(3))


@pytest.mark.parametrize("declared", [True, False])
def test_unselected_integer_view_protects_only_its_own_bytes(declared):
    raw = torch.zeros(8)
    cache = raw[1::2]

    def reference(values, extra):
        values.fill_(1.0)
        return values.clone() if declared else values

    def candidate(values, extra):
        values.fill_(1.0000001)
        return values.clone() if declared else values

    if declared:
        reference.verify_mutable_inputs = (0,)
    words = raw.view(torch.int32)
    run(reference, candidate, cache, {"header": [words[::2]]})
    run(reference, reference, cache, {"header": [words[3:4]]})
    with pytest.raises(AssertionError):
        run(reference, candidate, cache, {"header": [words[3:4]]})


def test_each_writeback_has_its_own_accuracy_threshold():
    raw = torch.zeros(100)

    def reference(small, large):
        small.fill_(1.0)
        large.fill_(1.0)

    def wrong(small, large):
        small.fill_(1.005)
        large.fill_(1.0)

    run(reference, reference, raw[:1], raw[1:])
    with pytest.raises(verify.AccuracyError):
        run(reference, wrong, raw[:1], raw[1:])
    with pytest.raises(verify.AccuracyError):
        run(reference, wrong, raw[:1].clone(), raw[1:].clone())


@pytest.mark.parametrize("detach_storage", [False, True])
def test_replacing_nested_input_cannot_change_return_identity(detach_storage):
    def reference(group):
        return group["x"].add_(1)

    def wrong(group):
        old = group["x"]
        group["x"] = old.detach()
        if detach_storage:
            old.set_(old.clone())
        return group["x"].add_(1)

    reference.verify_mutable_inputs = (0,)
    with pytest.raises(AssertionError, match="原地输入"):
        run(reference, wrong, {"x": torch.zeros(2)})
    with pytest.raises(AssertionError, match="原地输入"):
        run(wrong, reference, {"x": torch.zeros(2)})


def test_byte_alias_only_protects_bytes_within_its_view():
    raw = torch.zeros(2)
    cache = raw[:1]
    header = raw.view(torch.uint8)

    def reference(x, meta):
        x.fill_(1.0)

    def candidate(x, meta):
        x.fill_(1.0000001)

    run(reference, candidate, cache, header[3:4])
    with pytest.raises(AssertionError):
        run(reference, candidate, cache, header[:1])


@pytest.mark.parametrize("name,near", [("float8_e4m3fn", 1.125), ("float8_e5m2", 1.25)])
def test_fp8_writeback_uses_original_threshold_and_exact_bits(name, near):
    dtype = getattr(torch, name, None)
    if dtype is None:
        pytest.skip("FP8 dtype unavailable")

    def fill(value):
        def forward(x):
            x.copy_(torch.tensor([value], dtype=dtype))
            return x
        return forward

    x = torch.zeros(2, dtype=dtype)[1:]
    run(fill(1.0), fill(near), x)
    with pytest.raises(verify.AccuracyError):
        run(fill(1.0), fill(8.0), x)
    with pytest.raises(verify.AccuracyError):
        verify.run_single_case(
            verify.ModelPair(fill(1.0), fill(near), "cpu"),
            [x], "cpu", verify.CaseContext(1, 1), non_compute=True,
        )


def test_overlapping_view_counts_each_written_slot_once():
    def reference(windows):
        windows[0].fill_(1.0)
        windows[1:, -1].fill_(1.0)

    def wrong(windows):
        reference(windows)
        windows[0, 0] = 1.005

    windows = torch.zeros(19).unfold(0, 10, 1)
    run(reference, reference, windows)
    with pytest.raises(verify.AccuracyError):
        run(reference, wrong, windows)


@pytest.mark.parametrize("dtype", [torch.float32, torch.complex64])
def test_same_storage_bytes_cannot_hide_changed_view_flags(dtype):
    def reference(x):
        x.add_(1)

    def wrong(x):
        x.add_(1)
        x.data = x.conj() if x.is_complex() else x._neg_view()

    x = torch.full((2,), 1j if dtype.is_complex else 1, dtype=dtype)
    run(reference, reference, x)
    with pytest.raises(AssertionError, match="负号或共轭"):
        run(reference, wrong, x)
