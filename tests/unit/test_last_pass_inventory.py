# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------
import contextlib
import importlib.util
import io
import json
import pathlib
import sys
import tempfile
import unittest
from unittest import mock


SCRIPT = (
    pathlib.Path(__file__).resolve().parents[2]
    / "ops/triton-simulator-optimizer/scripts/ir_ops.py"
)
SPEC = importlib.util.spec_from_file_location("ir_ops", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class LastPassInventoryTest(unittest.TestCase):
    def run_inventory(self, ir):
        with tempfile.TemporaryDirectory() as tmp:
            source = pathlib.Path(tmp) / "last_pass.mlir"
            output = pathlib.Path(tmp) / "inventory.json"
            source.write_text(ir)
            with mock.patch.object(
                sys, "argv", [str(SCRIPT), str(source), "--json", str(output)]
            ):
                with contextlib.redirect_stdout(io.StringIO()):
                    MODULE.last_pass_inventory_main()
            return json.loads(output.read_text())

    def test_a5_llvm_intrinsics_aggregate_all_outlined_functions(self):
        result = self.run_inventory("""module {
  llvm.func @k_main_fused_0_outlined_vf_0() {
    %0 = \"hivm_regbaseintrins.intr.hivm.vldsx1.v64f32\"() : () -> vector<64xf32>
    \"hivm.intr.hivm.SET.FLAG.IMM\"() : () -> ()
    llvm.return
  }
  llvm.func @k_main_fused_1_outlined_vf_0() {
    %0 = \"hivm_regbaseintrins.intr.hivm.vadd.s.x\"() : () -> vector<64xf32>
    \"hivm.intr.hivm.WAIT.FLAG.IMM\"() : () -> ()
    llvm.return
  }
}
""")

        self.assertEqual(result["kernel_body"], "llvm.module")
        self.assertEqual(result["total_call_sites"], 4)
        self.assertEqual(result["pipes"]["VECTOR"]["sites"], 2)
        self.assertEqual(result["pipes"]["SYNC"]["sites"], 2)
        self.assertEqual(result["sync"], {"set_flag": 1, "wait_flag": 1})

    def test_func_call_inventory_remains_supported(self):
        result = self.run_inventory("""module {
  func.func @k_main() {
    func.call @load_gm_to_ubuf() : () -> ()
    func.call @vcast() : () -> ()
    return
  }
}
""")

        self.assertEqual(result["kernel_body"], "k_main")
        self.assertEqual(result["total_call_sites"], 2)
        self.assertEqual(result["pipes"]["MTE2"]["sites"], 1)
        self.assertEqual(result["pipes"]["VECTOR"]["sites"], 1)


if __name__ == "__main__":
    unittest.main()
