# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------
"""Exercise both public commands using only a copied Skill and Python's standard library."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest


class OfflineReportTest(unittest.TestCase):
    def test_standalone_report_and_selection(self):
        skill = Path(__file__).resolve().parents[1]
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for folder in ("scripts", "assets"):
                shutil.copytree(
                    skill / folder,
                    root / folder,
                    ignore=shutil.ignore_patterns("__pycache__"),
                )
            command = [sys.executable, "-E", "-S", "scripts/flow.py"]
            render = command + ["assets/events.json", "-o", "report"]
            subprocess.run(render, cwd=root, check=True)
            output = root / "report/compute-flow.json"
            data = json.loads(output.read_text(encoding="utf-8"))
            html = output.with_suffix(".html").read_text(encoding="utf-8")
            self.assertEqual(
                json.loads(html.split('id="data">')[1].split("</script>")[0]), data
            )
            selection = {
                k: data[k]
                for k in (
                    "identity",
                    "version",
                    "capture",
                    "call",
                    "clock",
                    "time_unit",
                )
            }
            selection.update(
                rank=0, core=None, interval=[10, 11], tasks=["b"], edges=["e0"]
            )
            (root / "selection.json").write_text(
                json.dumps(selection), encoding="utf-8"
            )
            selected = subprocess.check_output(
                command + ["report/compute-flow.json", "--context", "selection.json"],
                cwd=root,
            )
            self.assertEqual(
                {task["id"] for task in json.loads(selected)["tasks"]}, {"a", "b"}
            )
            predecessor = next(
                t for t in json.loads(selected)["tasks"] if t["id"] == "a"
            )
            self.assertEqual(
                (predecessor["evidence"], predecessor["end"]), ("inferred", 8)
            )
            self.assertIn("确认完成", predecessor["reason"])
            ascii_output = subprocess.check_output(
                [
                    sys.executable,
                    "-S",
                    "scripts/flow.py",
                    "report/compute-flow.json",
                    "--context",
                    "selection.json",
                ],
                env=dict(os.environ, PYTHONIOENCODING="ascii"),
                cwd=root,
            )
            self.assertEqual(json.loads(ascii_output), json.loads(selected))
            again = subprocess.run(render, cwd=root, capture_output=True)
            self.assertNotEqual(again.returncode, 0)
            self.assertEqual(json.loads(output.read_text(encoding="utf-8")), data)

    def test_non_utf8_report_templates(self):
        skill = Path(__file__).resolve().parents[1]
        env = dict(
            os.environ, LC_ALL="C", PYTHONCOERCECLOCALE="0", PYTHONPATH="scripts"
        )
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for args in (
                ["scripts/flow.py", "assets/events.json", "-o", root / "report"],
                ["assets/pair.py", root / "pair"],
                [
                    "scripts/compute_flow.py",
                    "view",
                    root / "pair/instances",
                    "--out",
                    root / "view.html",
                ],
            ):
                subprocess.run(
                    [sys.executable, "-B", "-S", "-X", "utf8=0", *args],
                    cwd=skill,
                    env=env,
                    check=True,
                )
            for name in ("report/compute-flow.html", "pair/review.html", "view.html"):
                self.assertIn("计算", (root / name).read_text(encoding="utf-8"))
