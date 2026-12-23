# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Device checks against CPU float64 sigmoid of the actual quantized inputs."""

import os
import sys
import unittest
from pathlib import Path
from unittest import mock

import torch
import torch_npu  # noqa: F401

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import stable_sigmoid as example

TOLERANCES = {
    torch.float16: (2**-9, 2**-9),
    torch.bfloat16: (2**-6, 2**-6),
    torch.float32: (2**-10, 2**-16),
}


class StableSigmoidTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.npu.set_device(int(os.environ.get("CANNBOT_TEST_DEVICE", "0")))
        cls.device = torch.device("npu", torch.npu.current_device())

    def tearDown(self):
        example.clear_program_cache()

    def check_case(self, values, dtype):
        cpu_input = values.to(dtype)
        x = cpu_input.to(self.device)
        y = example.stable_sigmoid(x)
        golden = torch.sigmoid(cpu_input.double())
        rtol, atol = TOLERANCES[dtype]
        torch.testing.assert_close(
            y.cpu().double(), golden, rtol=rtol, atol=atol, equal_nan=True
        )
        self.assertEqual(y.shape, x.shape)
        self.assertEqual(y.dtype, dtype)
        return y.cpu()

    def test_finite_values_and_tail(self):
        values = torch.linspace(-120, 120, 4097)
        for dtype in TOLERANCES:
            with self.subTest(dtype=dtype):
                y = self.check_case(values, dtype)
                self.assertTrue(torch.isfinite(y).all())
                self.assertTrue(((y >= 0) & (y <= 1)).all())

    def test_zero_extremes_nan_and_infinity(self):
        for dtype in TOLERANCES:
            maximum = torch.finfo(dtype).max
            with self.subTest(dtype=dtype):
                y = self.check_case(
                    torch.tensor(
                        [
                            -maximum,
                            -float("inf"),
                            -0.0,
                            0.0,
                            float("inf"),
                            maximum,
                            float("nan"),
                        ]
                    ),
                    dtype,
                )
                self.assertTrue(
                    torch.equal(y[:6].float(), torch.tensor([0, 0, 0.5, 0.5, 1, 1]))
                )
                self.assertTrue(torch.isnan(y[6]))

    def test_shape_changes_reuse_program(self):
        with mock.patch.object(
            example.cb, "compile", wraps=example.cb.compile
        ) as compile_fn:
            for shape in ((), (1,), (17,), (3, 257)):
                self.check_case(
                    torch.linspace(-10, 10, max(1, torch.Size(shape).numel())).reshape(
                        shape
                    ),
                    torch.float32,
                )
            self.assertEqual(compile_fn.call_count, 1)

    def test_empty_does_not_compile(self):
        with mock.patch.object(
            example.cb, "compile", side_effect=AssertionError("unexpected compile")
        ):
            x = torch.empty((2, 0, 3), dtype=torch.float32, device=self.device)
            self.assertEqual(example.stable_sigmoid(x).shape, x.shape)

    def test_input_is_not_modified_and_repeat_is_stable(self):
        x = torch.linspace(-20, 20, 1025, device=self.device)
        before = x.cpu().view(torch.int32)
        first = example.stable_sigmoid(x).cpu()
        second = example.stable_sigmoid(x).cpu()
        self.assertTrue(torch.equal(first.view(torch.int32), second.view(torch.int32)))
        self.assertTrue(torch.equal(x.cpu().view(torch.int32), before))

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            example.stable_sigmoid(torch.zeros(3))
        with self.assertRaises(TypeError):
            example.stable_sigmoid(torch.ones(3, dtype=torch.int32, device=self.device))
        with self.assertRaises(ValueError):
            example.stable_sigmoid(torch.ones((2, 3), device=self.device).t())


if __name__ == "__main__":
    unittest.main()
