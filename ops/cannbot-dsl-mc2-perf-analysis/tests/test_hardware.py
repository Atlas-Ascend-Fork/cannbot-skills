# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------
import json
import hashlib
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from compiler_map import mappings
from drilldown import pipe_summary
from dataset import file_hash


class Hardware(unittest.TestCase):
    def test_intervals(self):
        with tempfile.TemporaryDirectory() as root:
            p = Path(root)
            trace = p / "trace.json"
            binary = p / "aicore_binary.o"
            binary.write_bytes(b"fixture")
            trace.write_text(
                json.dumps(
                    dict(
                        traceEvents=[
                            dict(pid="track", ph="X", ts=t, dur=5, tid="CUBE")
                            for t in (1, 3, 10)
                        ]
                    )
                )
            )
            self.assertEqual(
                pipe_summary(p, file_hash(binary), file_hash(trace), "us", "fixture")[
                    "tracks"
                ][0]["observed_union"],
                12,
            )
            with self.assertRaises(ValueError):
                pipe_summary(p, "other", file_hash(trace), "us", "fixture")

    def test_origins(self):
        with tempfile.TemporaryDirectory() as root:
            p = Path(root)
            src = p / "tiny.py"
            src.write_text("call()\n")
            a = p / "kernel.asc"
            body = "abc\n"
            data = dict(
                generated_source_sha256=hashlib.sha256(body.encode()).hexdigest(),
                sources={"a": dict(first_line=1, filename="tiny.py", source="call()")},
                ranges=[
                    dict(
                        start_line=1,
                        end_line=1,
                        origins=[dict(filename="tiny.py", line=1)],
                    )
                ],
            )
            a.write_text(body + "// CANNBOTDSL_PYTHON_SOURCE_MAP " + json.dumps(data))
            config = dict(asc_sha256=file_hash(a), source_sha256=file_hash(src))
            self.assertEqual(
                mappings(a, src, config)({"args": {"code": "kernel.asc:1"}})[0]["line"],
                1,
            )
            src.write_text("other()")
            with self.assertRaises(ValueError):
                mappings(a, src, config)
