# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Exercise the public DSL Host entry with Torch inputs; replace only the device dispatch."""

import runpy
import unittest
from unittest.mock import Mock, patch

from integration_support import require_plugin


class PublicRouteTests(unittest.TestCase):
    def test_torch_metadata_and_single_dispatch(self):
        plugin = require_plugin()
        try:
            import cannbotdsl
            import torch
        except ModuleNotFoundError as exc:
            if exc.name not in {"torch", "cannbotdsl"}:
                raise
            raise unittest.SkipTest("requires Torch and CANNBotDSL") from exc
        example = (
            plugin / "agents/design-ir2dsl-coder/examples/dua_quantize_add_layer_norm"
        )
        module = runpy.run_path(str(example / "ir_after_merge_dsl.py"))
        entry = module["ir_after_merge"]
        ns = entry.__globals__
        target = (16, 253952, 32, 256, 256, 16777216)
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            for platform in (None, target):
                with self.subTest(dtype=dtype, platform=platform):
                    x = torch.ones((2, 8), dtype=dtype)
                    v = torch.ones(8, dtype=dtype)
                    args = [x, x, v, v, v, v, v]
                    expected = ns["route_info"](args, platform=target)
                    with patch.dict(ns):
                        query = Mock(return_value=target)
                        route = Mock(wraps=ns["route_info"])
                        launch = Mock(return_value=(x, x, x))
                        ns.update(
                            _get_npu_platform=query,
                            route_info=route,
                            _execute_route=launch,
                        )
                        result = entry(args, platform=platform)
                        self.assertEqual(query.call_count, int(platform is None))
                        route.assert_called_once()
                        self.assertEqual(result["kernel"], "base")
                        self.assertEqual(result["tiling"], expected["tiling"])
                        self.assertIs(
                            launch.call_args.args[0]["tiling"], result["tiling"]
                        )
                        self.assertIs(launch.call_args.args[1], x)
                        self.assertIs(result["outputs"][0], x)
