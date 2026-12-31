# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------
"""Optional compiler-generated source map with strict build and content checks."""

import hashlib
import json
import re
from pathlib import Path

from dataset import file_hash, require


def mappings(asc, source, config):
    source = Path(source)
    asc = Path(asc)
    require(
        file_hash(asc) == config["asc_sha256"]
        and file_hash(source) == config["source_sha256"],
        "stale source map",
    )
    generated, raw = asc.read_text().split("// CANNBOTDSL_PYTHON_SOURCE_MAP ")
    data = json.loads(raw)
    require(
        hashlib.sha256(generated.encode()).hexdigest()
        == data["generated_source_sha256"],
        "modified compiler output",
    )
    lines = source.read_text().splitlines()
    verified = set()
    for record in data["sources"].values():
        if Path(record["filename"]).name != source.name:
            continue
        begin = record["first_line"] - 1
        span = record["source"].splitlines()
        end = begin + len(span)
        require(
            begin >= 0 and span and lines[begin:end] == span,
            "changed DSL function",
        )
        verified.update(
            (record["filename"], line)
            for line in range(begin + 1, begin + len(span) + 1)
        )
    require(verified, "no matching DSL source")

    def resolve(event):
        code = event.get("args", {}).get("code", "")
        found = {}
        for number in re.findall(r"kernel\.asc:(\d+)", code):
            for item in data["ranges"]:
                if not item["start_line"] <= int(number) <= item["end_line"]:
                    continue
                for origin in item["origins"]:
                    point = origin.get("callee", origin)
                    loc = (
                        point.get("filename", origin.get("filename")),
                        point.get("line"),
                    )
                    if loc in verified:
                        key = (number, loc[1])
                        found[key] = dict(
                            file=source.name,
                            line=loc[1],
                            asc=int(number),
                            statement=lines[loc[1] - 1].strip(),
                            source_sha256=config["source_sha256"],
                        )
        return list(found.values())

    return resolve
