# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------
"""Compact standalone v2 evidence browser with local tick axes."""

from pathlib import Path
from dataset import encode, require


def render(report, destination):
    require("meta" in report, "use flow.py for v1")
    dest = Path(destination)
    template = (
        Path(__file__).resolve().parents[1] / "assets" / "instances.html"
    ).read_text(encoding="utf-8")
    with dest.open("x", encoding="utf8") as f:
        f.write(
            template.replace("__FLOW_DATA__", encode(report).replace("<", "\\u003c"))
        )
