# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

"""Pin current synchronization APIs in the best-practice examples."""

import unittest
from pathlib import Path


PATTERNS = Path(__file__).resolve().parents[1] / "references/patterns"


class FrameworkAlignment(unittest.TestCase):
    def test_cross_core_guidance_uses_block_sync(self):
        content = (PATTERNS / "synchronization.md").read_text(encoding="utf-8")
        self.assertIn(
            'BlockSync("all_vec_to_vec", flag_id=STAGE_SYNC_FLAG_ID)', content
        )
        self.assertIn("vec_pipe_barrier()", content)
        self.assertIn("cube_pipe_barrier()", content)
        self.assertNotIn("global_sync_all", content)

    def test_pipe_ordering_uses_current_barrier(self):
        content = (PATTERNS / "memory_optimization.md").read_text(encoding="utf-8")
        self.assertIn("vec_pipe_barrier(cb.PIPE.MTE2)", content)
        self.assertNotIn("vec_sync_pipe", content)


if __name__ == "__main__":
    unittest.main()
