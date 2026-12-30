# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""C09 distinguishes axis arithmetic from operations on tensor data."""

import unittest

from check_ir_after_dag import c_broadcast_index, c_no_chain


class AxisMetadataTests(unittest.TestCase):
    def test_keepdims_metadata_and_data_uses(self):
        prefix = "reduced = x.sum(axis=-1, keepdims=True)\n"
        for attribute in ("shape", "ndim", "size", "dtype"):
            with self.subTest(attribute=attribute):
                self.assertTrue(
                    c_broadcast_index(prefix + f"meta = reduced.{attribute}")[0]
                )
        for expr in ("reduced + x", "np.sqrt(reduced)", "reduced.astype(x.dtype)"):
            with self.subTest(expr=expr):
                self.assertFalse(c_broadcast_index(prefix + "result = " + expr)[0])

    def test_axis_arithmetic(self):
        for expr in (
            "np.sum(x, axis=x.ndim - 1)",
            "np.sum(x, x.ndim - 1)",
            "x.sum(x.ndim - 1)",
            "np.mean(x, axis=(0, len(x.shape) - 1))",
            "np.sum(x, axis=-1)",
        ):
            with self.subTest(expr=expr):
                self.assertTrue(c_no_chain("y = " + expr)[0])

    def test_data_arithmetic_still_counts(self):
        for expr in (
            "np.sum(x + z, axis=x.ndim - 1)",
            "(x + z).sum(axis=-1)",
            "np.sum(x, axis=(x + z).ndim - 1)",
            "np.sum(x, axis=-1, where=x > 0)",
            "np.add(x, z + 1)",
            "np.sum(x, axis=x + z)",
            "x.sum(a + b)",
            "custom_op(x, axis=a + b)",
            "np.sum(x, axis=x.ndim + z)",
            "np.sum(x, axis=(x.shape[0], a + b))",
        ):
            with self.subTest(expr=expr):
                self.assertFalse(c_no_chain("y = " + expr)[0])
