# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""在独立用户工作区运行检查，确保结果不会进入安装目录。"""

import os
from pathlib import Path
import shutil
import stat
import tempfile

import pytest


@pytest.fixture
def tmp_path(monkeypatch):
    base = Path(os.environ.get("OPMODEL_WORKSPACE") or Path.home()).resolve()
    if base.is_relative_to("/tmp") or base.is_relative_to(
        Path(__file__).resolve().parents[1]
    ):
        pytest.fail("请在 Skill 和系统临时目录之外指定 OPMODEL_WORKSPACE")
    base.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="opmodel-test-", dir=base) as work:
        for key in ("OPMODEL_WORKSPACE", "TMPDIR", "TMP", "TEMP"):
            monkeypatch.setenv(key, work)
        monkeypatch.chdir(work)
        yield Path(work)


@pytest.fixture
def root(tmp_path):
    return tmp_path / "plan"


@pytest.fixture
def copy_example():
    """只让新建的测试副本可编辑，兼容 Skill 以只读权限安装。"""

    def copy(source, target):
        root = Path(shutil.copytree(source, target))
        for path in (root, *root.rglob("*")):
            path.chmod(path.stat().st_mode | stat.S_IWUSR)
        return root

    return copy
