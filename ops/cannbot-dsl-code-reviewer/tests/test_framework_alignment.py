# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

"""Keep review evidence rules on current Buffer and RingBuffer semantics."""

import unittest
from pathlib import Path


SKILL = Path(__file__).resolve().parents[1]


class FrameworkAlignment(unittest.TestCase):
    def test_removed_channel_api_is_not_required_as_evidence(self):
        methodology = (SKILL / "core/methodology.md").read_text(encoding="utf-8")
        execution = (SKILL / "references/execution-rules.md").read_text(
            encoding="utf-8"
        )
        self.assertNotIn("Channel", methodology)
        self.assertNotIn("Channel", execution)
        self.assertIn("Buffer/RingBuffer 自动同步", methodology)
        self.assertIn("实际 Tensor 读写及生成的同步操作", methodology)
        self.assertIn("Buffer/RingBuffer 的资源身份", execution)


if __name__ == "__main__":
    unittest.main()
