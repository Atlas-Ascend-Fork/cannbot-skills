#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""只接受测试所需的两条只读查询，从同目录的 JSON 读取模拟设备信息。"""

import json
from pathlib import Path
import sys
import time


def main():
    if sys.argv[1:] == ["-h"]:
        print("info")
        return 0
    if sys.argv[1:] != ["info"]:
        return 2
    fixture = json.loads(
        Path(__file__).with_suffix(".json").read_text(encoding="utf-8")
    )
    if fixture["slow"]:
        time.sleep(1)
    print(json.dumps(fixture["response"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
