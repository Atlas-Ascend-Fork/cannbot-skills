# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Run from the dynamic_prefix example directory; requires CANNBotDSL and an NPU."""

import os
import sys
import unittest
from pathlib import Path
from unittest import mock

import torch
import torch_npu  # noqa: F401

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import dynamic_prefix as example


class DynamicPrefixTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.npu.set_device(int(os.environ.get("CANNBOT_TEST_DEVICE", "0")))
        cls.device = torch.device("npu", torch.npu.current_device())

    def tearDown(self):
        example.clear_program_cache()

    def test_input_value_changes_output_shape_without_recompilation(self):
        x = torch.arange(1025, dtype=torch.float32, device=self.device)
        count = torch.tensor([1], dtype=torch.int64, device=self.device)
        with mock.patch.object(
            example.cb, "compile", wraps=example.cb.compile
        ) as compile_fn:
            for length in (1, 3, 255, 256, 257, 1025, 7):
                count.fill_(length)
                y = example.dynamic_prefix(x, count)
                self.assertEqual(tuple(y.shape), (length,))
                self.assertTrue(torch.equal(y.cpu(), torch.arange(length).float()))
            self.assertEqual(compile_fn.call_count, 1)

    def test_input_shape_and_count_dtype(self):
        for dtype in (torch.int32, torch.int64):
            for size in (1, 17, 4097):
                with self.subTest(dtype=dtype, size=size):
                    x = torch.arange(size, dtype=torch.float32, device=self.device)
                    count = torch.tensor(size, dtype=dtype, device=self.device)
                    self.assertTrue(
                        torch.equal(example.dynamic_prefix(x, count).cpu(), x.cpu())
                    )

    def test_copy_preserves_bits_and_input(self):
        x = torch.tensor(
            [0.0, -0.0, float("inf"), -float("inf"), float("nan"), 1.5],
            dtype=torch.float32,
            device=self.device,
        )
        before = x.cpu().view(torch.int32)
        y = example.dynamic_prefix(x, torch.tensor(6, device=self.device))
        self.assertTrue(torch.equal(y.cpu().view(torch.int32), before))
        self.assertTrue(torch.equal(x.cpu().view(torch.int32), before))
        self.assertNotEqual(y.data_ptr(), x.data_ptr())

    def test_empty_does_not_compile(self):
        with mock.patch.object(
            example.cb, "compile", side_effect=AssertionError("unexpected compile")
        ):
            for size in (0, 8):
                x = torch.empty(size, dtype=torch.float32, device=self.device)
                y = example.dynamic_prefix(x, torch.tensor(0, device=self.device))
                self.assertEqual(y.numel(), 0)

    def test_invalid_counts(self):
        x = torch.empty(4, device=self.device)
        for value in (-1, 5):
            with self.subTest(value=value), self.assertRaises(ValueError):
                example.dynamic_prefix(x, torch.tensor(value, device=self.device))
        with self.assertRaises(TypeError):
            example.dynamic_prefix(x, torch.tensor(2.0, device=self.device))
        with self.assertRaises(ValueError):
            example.dynamic_prefix(x, torch.tensor([1, 2], device=self.device))

    def test_invalid_inputs(self):
        count = torch.tensor(1, device=self.device)
        with self.assertRaises(ValueError):
            example.dynamic_prefix(torch.empty(3), count)
        with self.assertRaises(ValueError):
            example.dynamic_prefix(torch.empty((2, 2), device=self.device), count)
        with self.assertRaises(ValueError):
            example.dynamic_prefix(torch.empty(8, device=self.device)[::2], count)
        with self.assertRaises(TypeError):
            example.dynamic_prefix(
                torch.empty(3, dtype=torch.float16, device=self.device), count
            )


if __name__ == "__main__":
    unittest.main()
