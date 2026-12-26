#!/usr/bin/env python3
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""catlass-python 主流程门禁检查。

只读脚本：不写状态文件，不执行算子，只校验工作区产物与 ITERATIONS.md 记录。
阶段顺序：design -> develop -> full test #1 -> merge -> full test #2 -> optimize ->
full test #3 -> benchmark -> finish。

用法:
    python3 gate.py design    --workspace <dir>
    python3 gate.py develop   --workspace <dir>
    python3 gate.py fulltest  --workspace <dir>
    python3 gate.py merge     --workspace <dir>
    python3 gate.py optimize  --workspace <dir>
    python3 gate.py benchmark --workspace <dir>
    python3 gate.py finish    --workspace <dir>
    python3 gate.py status    --workspace <dir>

退出码：0 通过，1 未通过。
"""

import argparse
import ast
import csv
import hashlib
import json
import math
import os
import re
from pathlib import Path

DESIGN_FILES = (
    "DESIGN.md",
    "reference.py",
    "definition.json",
    "workload.jsonl",
    "workload_dev.jsonl",
)
DEV_MIN = 30
DEV_MAX = 40
ORDER = (
    "design",
    "develop",
    "fulltest",
    "merge",
    "optimize",
    "benchmark",
    "finish",
)

# quality-review 不再是工作流阶段：catlass-python-code-review skill 由用户显式
# 调用（"review 代码 / 整改代码 / 规范代码"等），按 skill 自身流程执行与落账，
# gate 不校验。
MODES = ("remote-detached", "remote-connected", "local")
REMOTE_DETACHED = "remote-detached"
MODE_PATTERN = re.compile(r"执行模式[\s*`]*[:：][\s*`]*([A-Za-z\-]+)")
PERF_REQUESTED = "requested"
PERF_NONE = "none"
PERF_PATTERN = re.compile(r"性能要求[\s*`]*[:：][\s*`]*([A-Za-z\-]+)")
OPERATOR_TYPE_PATTERN = re.compile(
    r"^\s*[-*]?\s*(?:\*\*)?算子类型\s*[:：]\s*(?:\*\*)?[\s*`]*([A-Za-z_\-]+)",
    re.MULTILINE | re.IGNORECASE,
)
TOPOLOGY_PATTERN = re.compile(
    r"^\s*[-*]?\s*(?:\*\*)?通信拓扑\s*[:：]\s*(?:\*\*)?\s*(.+?)\s*$",
    re.MULTILINE,
)
TRANSPORT_PATTERN = re.compile(
    r"^\s*[-*]?\s*(?:\*\*)?传输后端\s*[:：]\s*(?:\*\*)?\s*(.+?)\s*$",
    re.MULTILINE,
)
SAMPLES_COMMIT_PATTERN = re.compile(
    r"^\s*[-*]?\s*(?:\*\*)?样例仓提交\s*[:：]\s*(?:\*\*)?[\s*`]*"
    r"([0-9a-fA-F]{40})[\s*`]*$",
    re.MULTILINE,
)
COMM_TYPES = ("communication", "fused_compute_comm")
COMM_KINDS = ("p2p", "collective", "fused_compute_comm", "custom")
COMM_TRANSPORTS = ("mte", "udma", "rdma", "auto", "shmem", "hccl")
REUSE_PROTOCOLS = ("stateless", "epoch", "counter", "preserved")
MEGA_MOE_FAMILY = "mega_moe"
MEGA_MOE_VARIANTS = ("a8w4", "bf16")
MEGA_MOE_KERNEL_MODES = ("single_mix", "multi_kernel")
MEGA_MOE_FEATURES = ("mx_quant", "shared_expert", "epoch", "double_bank")
MEGA_MOE_RESOURCE_LEVELS = ("UB", "L1", "L0A", "L0B", "L0C")
MEGA_MOE_RESOURCE_LIMITS = {
    "UB": 256 * 1024,
    "L1": 512 * 1024,
    "L0A": 64 * 1024,
    "L0B": 64 * 1024,
    "L0C": 256 * 1024,
}
MEGA_MOE_NUMERIC_LIMITS = {
    "gmm1": {"atol": 0.5, "rtol": 0.016},
    "gmm2": {"atol": 0.5, "rtol": 0.016},
    "activation": {"atol": 0.0078125, "rtol": 0.008},
    "shared_expert": {"atol": 0.5, "rtol": 0.016},
}
MEGA_MOE_COMMON_STAGES = (
    ("pack", "exact"),
    ("route", "exact"),
    ("count_prefix", "exact"),
    ("dispatch", "exact"),
    ("gmm1", "numeric"),
    ("activation", "numeric"),
    ("gmm2", "numeric"),
    ("combine", "exact"),
    ("unpermute", "exact"),
)
MEGA_MOE_COMMON_EXACT_CHECKS = (
    "signed_zero",
    "sentinel",
    "combine_transfer",
    "unpermute_output",
)
MEGA_MOE_MX_EXACT_CHECKS = ("mx_data", "mx_scale", "weight_layout")
MEGA_MOE_COMM_API_NAMES = {
    "put",
    "put_nbi",
    "get",
    "get_nbi",
    "signal_op",
    "signal_wait",
    "quiet",
    "barrier",
    "sync",
    "sync_all",
}
HOST_COLLECTIVE_API_NAMES = {
    "all_gather_object",
    "broadcast_object_list",
    "all_reduce",
    "all_gather",
    "reduce_scatter",
    "all_to_all",
    "broadcast",
    "barrier",
    "gather_object",
    "scatter_object_list",
}
HOST_CACHE_CONDITION_TOKENS = (
    "cache",
    "windows_ready",
    "window_ready",
    "shmem_ready",
    "layout_ready",
    "artifact",
    "compiled",
    "fast_path",
    "cache_hit",
    "cache_key",
)
COMM_COVERAGE_MECHANISMS = (
    "standard_path",
    "fast_path",
    "second_slot",
    "wrap",
    "shape_switch",
    "window_switch",
    "slow_rank",
    "window_rebuild",
    "exception_recovery",
)
COMM_COVERAGE_PATTERN = re.compile(
    r"^\s*[-*]?\s*(?:\*\*)?通信覆盖机制\s*[:：]\s*(?:\*\*)?[\s*`]*(.+?)\s*$",
    re.MULTILINE | re.IGNORECASE,
)
STRESS_REQUIRED_RECORD_BOOLEANS = (
    "sentinel_passed",
    "overwrite_check_passed",
    "oob_check_passed",
)
SINGLE_RANK_FAILURE_SCENARIOS = (
    "single_rank_config_change",
    "single_rank_epoch_change",
    "single_rank_duplicate_id",
    "cold_start_single_rank_invalid_id",
    "single_rank_compile_cache_miss",
)
VERIFICATION_REQUIRED_KEYS = (
    "host_cache",
    "output_ownership",
    "abi",
    "cleanup",
    "layout",
    "rank_consistency",
    "failure_propagation",
    "dynamic_shape",
    "capacity",
)
MEGA_MOE_NAME = re.compile(r"mega[\s_-]*moe", re.IGNORECASE)
KNOWLEDGE_ENV_KEY = "CANNBOT_KNOWLEDGE_ROOT"
KNOWLEDGE_ENV_LINE = re.compile(
    r"^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*?)\s*$"
)
HEADING = re.compile(r"^##\s+(.+?)\s*$")


class GateError(Exception):
    """门禁未通过。"""


def fail(message):
    raise GateError(message)


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    return sha256_bytes(path.read_bytes())


def strip_ticks(value):
    return str(value).strip().strip("`").strip()


def sha_match(recorded, actual):
    recorded = strip_ticks(recorded).lower()
    if len(recorded) < 8:
        return False
    actual = actual.lower()
    return (
        recorded == actual or actual.startswith(recorded) or recorded.startswith(actual)
    )


def sha_exact(recorded, actual):
    value = strip_ticks(recorded).lower()
    return len(value) == 64 and value == actual.lower()


def load_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        fail("{} 不是合法 JSON: {}".format(path.name, exc))


def load_jsonl(path):
    rows = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            fail("{} 第 {} 行不是合法 JSON: {}".format(path.name, lineno, exc))
    return rows


def read_iterations(ws):
    path = ws / "ITERATIONS.md"
    if not path.is_file():
        fail("缺少 ITERATIONS.md")
    text = path.read_text(encoding="utf-8")
    sections = []
    current = None
    for index, line in enumerate(text.splitlines()):
        match = HEADING.match(line)
        if match:
            current = (match.group(1).strip(), [])
            sections.append(current)
        elif current is not None:
            current[1].append((index, line))
    return text, sections


def table_rows(lines):
    rows = []
    for index, line in lines:
        stripped = line.strip()
        if not stripped.startswith("|"):
            continue
        cells = [cell.strip() for cell in stripped.strip("|").split("|")]
        if all(set(cell) <= set("-: ") for cell in cells):
            continue
        if cells[0].lower() in ("iter", "round"):
            continue
        rows.append((index, cells))
    return rows


def markdown_tables(text):
    """Parse simple Markdown tables as (header cells, data rows)."""
    lines = text.splitlines()
    tables = []
    index = 0
    while index + 1 < len(lines):
        if not lines[index].strip().startswith("|"):
            index += 1
            continue
        start = index
        while index < len(lines) and lines[index].strip().startswith("|"):
            index += 1
        block = [
            [cell.strip() for cell in line.strip().strip("|").split("|")]
            for line in lines[start:index]
        ]
        if len(block) < 2:
            continue
        separator = block[1]
        if not separator or not all(
            cell and set(cell) <= set("-: ") for cell in separator
        ):
            continue
        tables.append((block[0], block[2:]))
    return tables


def require_design_table(text, required, description):
    matched = False
    for header, rows in markdown_tables(text):
        normalized = [re.sub(r"\s+", "", cell).lower() for cell in header]
        if not all(any(label in cell for cell in normalized) for label in required):
            continue
        matched = True
        for row in rows:
            if len(row) < len(header) or not all(cell.strip() for cell in row[: len(header)]):
                continue
            if any(
                re.fullmatch(r"<[^>]+>", cell.strip())
                or cell.strip().upper() in ("TODO", "TBD")
                for cell in row[: len(header)]
            ):
                continue
            return
    if matched:
        fail("{} 只有空表或占位行，必须填写实际资源与条件".format(description))
    fail("DESIGN.md 缺少{}".format(description))


def normalize_identifier(value):
    return re.sub(r"[\s-]+", "_", str(value).strip().lower())


def _design_table_for_headers(design_text, required_headers):
    labels = [re.sub(r"\s+", "", label).lower() for label in required_headers]
    for header, rows in markdown_tables(design_text):
        normalized = [re.sub(r"\s+", "", cell).lower() for cell in header]
        if all(any(label in cell for cell in normalized) for label in labels):
            return header, rows
    return None


def _require_design_table_rows(
    design_text, required_headers, required_row_groups, description
):
    found = _design_table_for_headers(design_text, required_headers)
    if found is None:
        fail("DESIGN.md 缺少{}".format(description))
    header, rows = found
    valid = []
    for row in rows:
        if len(row) < len(header):
            continue
        if any(
            not cell.strip()
            or re.fullmatch(r"<[^>]+>", cell.strip())
            or cell.strip().upper() in ("TODO", "TBD")
            for cell in row[: len(header)]
        ):
            continue
        valid.append(row)
    if not valid:
        fail("{} 只有空表或占位行，必须填写实际条件与验证".format(description))
    joined = "\n".join(" | ".join(row) for row in valid).lower()
    for group in required_row_groups:
        if isinstance(group, str):
            group = (group,)
        if not any(token.lower() in joined for token in group):
            fail(
                "{} 缺少必需行/字段: {}".format(
                    description, " / ".join(group)
                )
            )


def _design_mechanisms(design_text):
    match = COMM_COVERAGE_PATTERN.search(design_text)
    if not match:
        fail(
            "DESIGN.md 缺少独立行 `通信覆盖机制：<机制列表>`；通信算子必须登记实际覆盖的路径"
        )
    tokens = []
    raw = re.sub(r"[*`]", "", match.group(1)).strip()
    for item in re.split(r"[,，、;；\s]+", raw):
        if not item.strip():
            continue
        token = normalize_identifier(item)
        if token not in COMM_COVERAGE_MECHANISMS:
            fail(
                "通信覆盖机制包含未知项 {}（允许 {}）".format(
                    token, " / ".join(COMM_COVERAGE_MECHANISMS)
                )
            )
        if token not in tokens:
            tokens.append(token)
    for required in ("standard_path", "shape_switch", "slow_rank"):
        if required not in tokens:
            fail(
                "通信覆盖机制至少必须包含 {}（标准路径、Shape 切换与快慢 Rank 不可省略）".format(
                    required
                )
            )
    lowered = design_text.lower()
    if any(
        token in lowered
        for token in ("双缓冲", "dual bank", "ping-pong", "pingpong", "slot", "槽")
    ):
        for required in ("window_switch", "second_slot", "wrap"):
            if required not in tokens:
                fail(
                    "DESIGN 描述了双缓冲/槽位复用，但通信覆盖机制缺少 {}".format(
                        required
                    )
                )
    if any(
        token in lowered
        for token in ("快速启动", "fast_start", "fast start", "fast-path", "fast path")
    ):
        if "fast_path" not in tokens:
            fail("DESIGN 描述了快速启动路径，但通信覆盖机制缺少 fast_path")
    if any(token in lowered for token in ("窗口重建", "window rebuild", "换窗")):
        if "window_rebuild" not in tokens:
            fail("DESIGN 描述了窗口重建/换窗，但通信覆盖机制缺少 window_rebuild")
    if any(token in lowered for token in ("异常恢复", "exception recovery", "异常注入")):
        if "exception_recovery" not in tokens:
            fail("DESIGN 描述了异常恢复，但通信覆盖机制缺少 exception_recovery")
    return tokens


def _definition_is_quantized(definition):
    text = json.dumps(definition, ensure_ascii=False).lower()
    return any(
        token in text
        for token in (
            "hifloat8",
            "hi_float8",
            "float8",
            "fp8",
            "fp4",
            "mxfp",
            "mx_fp",
            "a8w4",
        )
    )


def _check_communication_contract_tables(design_text, definition):
    _require_design_table_rows(
        design_text,
        ("依赖", "生产者", "远端消费者", "完成条件", "覆盖前安全条件", "验证用例"),
        (("跨轮", "下一轮", "覆盖"), ("完成", "ready"), ("分片", "slice", "逐片")),
        "跨 Launch 通信安全分析表（依赖/生产者/远端消费者/完成条件/覆盖前安全条件/验证用例，"
        "含分片级 Ready/Free 或整轮 barrier 的不适用说明）",
    )
    _require_design_table_rows(
        design_text,
        (
            "资源",
            "所有者",
            "写者",
            "读者",
            "就绪条件",
            "消费完成",
            "可复用条件",
            "释放条件",
            "异常回收",
        ),
        (("ready", "就绪", "槽", "跨 rank"), ("释放", "消费完成")),
        "缓冲区生命周期表（资源/所有者/写者/读者/就绪/消费完成/可复用/释放/异常回收）",
    )
    _require_design_table_rows(
        design_text,
        ("项目", "键", "所有权", "失效", "验证场景"),
        (
            ("快速启动",),
            ("输出",),
            ("abi",),
            ("异常",),
        ),
        "Host 启动与所有权契约表（快速启动缓存/输出 Tensor/ABI/异常清理）",
    )
    _require_design_table_rows(
        design_text,
        ("场景", "构造", "标准路径", "快速路径", "边界", "验证"),
        (
            ("连续",),
            ("切片", "slice"),
            ("转置", "transpose"),
            ("storage offset", "存储偏移", "storage_offset"),
            ("padding",),
            ("动态 shape", "动态shape", "动态 shape"),
            ("world size", "world_size", "多卡"),
            ("n-1", "n−1"),
            ("n+1",),
        ),
        "输入布局与动态泛化表（连续/切片/转置/Storage Offset/Padding/动态 Shape/World Size/N-1/N/N+1）",
    )
    _require_design_table_rows(
        design_text,
        ("决策点", "集合调用", "顺序", "各 rank 一致性", "异常传播", "验证"),
        (
            ("集合",),
            ("缓存", "cache"),
            ("异常", "失败", "退出"),
        ),
        "多 Rank 一致性与异常传播表（决策点/集合调用/顺序/各 Rank 一致性/异常传播/验证）",
    )
    if _definition_is_quantized(definition):
        _require_design_table_rows(
            design_text,
            ("阶段", "格式", "独立", "逐字节", "容差", "验收"),
            (
                ("量化", "quant"),
                ("传输", "transport"),
                ("scale",),
            ),
            "量化通信验收表（阶段/格式/独立 Golden/传输逐字节/容差/验收）",
        )


def positive_int(value, context):
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        fail("{} 必须是正整数".format(context))
    return value


def nonnegative_int(value, context):
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        fail("{} 必须是非负整数".format(context))
    return value


def finite_number(value, context):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        fail("{} 必须是有限数值".format(context))
    if not math.isfinite(value):
        fail("{} 必须是有限数值".format(context))
    return float(value)


def safe_workspace_path(ws, relative, context):
    if not isinstance(relative, str) or not relative.strip():
        fail("{} 必须填写工作区内的相对路径".format(context))
    candidate = Path(relative.strip())
    if candidate.is_absolute():
        fail("{} 不得使用绝对路径: {}".format(context, relative))
    root = ws.resolve()
    path = (root / candidate).resolve()
    try:
        path.relative_to(root)
    except ValueError:
        fail("{} 越出工作区: {}".format(context, relative))
    return path


def _parse_knowledge_env_file(path):
    values = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        match = KNOWLEDGE_ENV_LINE.match(line)
        if not match:
            continue
        key, value = match.group(1), match.group(2).strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        values[key] = value
    return values


def _find_project_knowledge_env(start=None):
    current = Path(start or os.getcwd()).expanduser().resolve()
    for parent in (current, *current.parents):
        candidate = parent / ".cannbot" / "knowledge.env"
        if candidate.is_file():
            return candidate
    return None


def _catccos_reference_dir():
    configured = None
    env_value = os.environ.get(KNOWLEDGE_ENV_KEY)
    if env_value and env_value.strip():
        configured = (Path(env_value.strip()), "环境变量 CANNBOT_KNOWLEDGE_ROOT")
    else:
        env_file = _find_project_knowledge_env()
        if env_file is not None:
            values = _parse_knowledge_env_file(env_file)
            value = values.get(KNOWLEDGE_ENV_KEY)
            if value:
                configured = (Path(value), str(env_file))

    candidates = []
    if configured is not None:
        candidates.append(configured)
    else:
        script = Path(__file__).resolve()
        cwd = Path.cwd().resolve()
        for ancestor in (*script.parents, *cwd.parents):
            candidates.append((ancestor / "cannbot-knowledge", "sibling checkout"))
            candidates.append(
                (
                    ancestor
                    / ".cannbot"
                    / "dependencies"
                    / "catlass-python-generator"
                    / "cannbot-knowledge",
                    "installed dependency",
                )
            )
        candidates.append((Path.home() / ".cannbot" / "cannbot-knowledge", "home dependency"))

    for raw_path, source in candidates:
        try:
            path = raw_path.expanduser().resolve()
        except OSError:
            continue
        if path.name == "references":
            references = path
        else:
            root = path
            if root.name == "knowledge" and (root / "ops" / "catlass-dsl").is_dir():
                root = root.parent
            references = root / "references"
        if (references / "catccos-source-manifest.json").is_file() and (
            references / "catccos-sample-index.json"
        ).is_file():
            return references

    if configured is not None:
        fail(
            "知识仓配置 {} 无效：未找到 references/catccos-source-manifest.json 与 "
            "references/catccos-sample-index.json；请将 CANNBOT_KNOWLEDGE_ROOT 指向包含 "
            "references/ 的 cannbot-knowledge 仓根".format(configured[1])
        )
    fail(
        "缺少 cannbot-knowledge 的 references/（catccos-source-manifest.json、"
        "catccos-sample-index.json）；请安装知识仓或设置 CANNBOT_KNOWLEDGE_ROOT"
    )


def catccos_source_manifest():
    reference_dir = _catccos_reference_dir()
    manifest_path = reference_dir / "catccos-source-manifest.json"
    index_path = reference_dir / "catccos-sample-index.json"
    if not manifest_path.is_file() or not index_path.is_file():
        fail("cannbot-knowledge/references 缺少 CATCCOS 来源 manifest 或样例索引，无法校验样例仓提交")
    manifest = load_json(manifest_path)
    index = load_json(index_path)
    if not isinstance(manifest, dict) or not isinstance(index, dict):
        fail("CATCCOS 来源 manifest/样例索引顶层必须是对象")
    commit = str(manifest.get("source_commit") or "").lower()
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        fail("CATCCOS 来源 manifest 的 source_commit 非法")
    if str(index.get("source_commit") or "").lower() != commit:
        fail("CATCCOS 样例索引与来源 manifest 的 source_commit 不一致")
    files = manifest.get("files")
    if not isinstance(files, list) or not files:
        fail("CATCCOS 来源 manifest 缺少 files")
    paths = {}
    for entry in files:
        if not isinstance(entry, dict):
            fail("CATCCOS 来源 manifest.files 包含非对象项")
        path = entry.get("path")
        digest_value = str(entry.get("sha256") or "").lower()
        if not isinstance(path, str) or not path or not re.fullmatch(
            r"[0-9a-f]{64}", digest_value
        ):
            fail("CATCCOS 来源 manifest.files 包含非法 path/sha256")
        if (
            path.startswith("/")
            or "\\" in path
            or any(part in ("", ".", "..") for part in path.split("/"))
        ):
            fail("CATCCOS 来源 manifest.files 包含非法相对路径: {}".format(path))
        if path in paths:
            fail("CATCCOS 来源 manifest 包含重复路径: {}".format(path))
        paths[path] = digest_value
    samples = (index.get("python_dsl") or {}).get("samples") or []
    for sample in samples:
        if not isinstance(sample, dict):
            fail("CATCCOS 样例索引包含非对象项")
        sample_id = sample.get("id", "<unknown>")
        if sample_id != "mega_moe":
            continue
        for field in ("path", "support", "tests"):
            values = sample.get(field) or []
            if isinstance(values, str):
                values = [values]
            for item in values:
                if not isinstance(item, str) or not item:
                    fail("CATCCOS 样例 {} 的 {} 存在非法路径".format(sample_id, field))
                if item.endswith("/"):
                    if not any(path.startswith(item) for path in paths):
                        fail(
                            "CATCCOS 样例 {} 的目录 {} 未被来源 manifest 覆盖".format(
                                sample_id, item
                            )
                        )
                elif item not in paths:
                    fail(
                        "CATCCOS 样例 {} 的路径 {} 未被来源 manifest 覆盖".format(
                            sample_id, item
                        )
                    )
    return {"commit": commit, "paths": paths}


def check_catccos_source_provenance(design_text, ws=None):
    manifest = catccos_source_manifest()
    match = SAMPLES_COMMIT_PATTERN.search(design_text)
    if not match:
        fail("通信算子 DESIGN.md 缺少独立行 `样例仓提交：<40 位 commit>`")
    recorded = match.group(1).lower()
    if recorded != manifest["commit"]:
        fail(
            "样例仓提交 {} 与工作流固定 CATCCOS manifest {} 不一致；"
            "禁止引用未登记的源码版本".format(recorded, manifest["commit"])
        )
    if ws is not None:
        snapshot_root = ws / ".catlass-python" / "references" / "catccos"
        if snapshot_root.is_dir():
            missing = []
            mismatched = []
            for relative, expected in sorted(manifest["paths"].items()):
                target = safe_workspace_path(
                    snapshot_root, relative, "CATCCOS 本地样例快照"
                )
                if not target.is_file():
                    missing.append(relative)
                elif sha256_file(target) != expected:
                    mismatched.append(relative)
            if missing:
                fail(
                    "CATCCOS 本地样例快照缺少 manifest 文件: {}".format(
                        ", ".join(missing[:5])
                    )
                )
            if mismatched:
                fail(
                    "CATCCOS 本地样例快照 SHA-256 不一致: {}".format(
                        ", ".join(mismatched[:5])
                    )
                )
    return manifest["commit"]


def resource_plan_peak(profile):
    plan = profile.get("resource_plan")
    if not isinstance(plan, dict):
        fail("definition.json.operator_profile.resource_plan 必须是对象")
    raw_phases = plan.get("phases")
    if not isinstance(raw_phases, list) or not raw_phases:
        fail("MegaMoE resource_plan.phases 必须是非空列表")
    phases = []
    for item in raw_phases:
        if not isinstance(item, str) or not item.strip():
            fail("MegaMoE resource_plan.phases 只能包含非空字符串")
        normalized = normalize_identifier(item)
        if normalized in phases:
            fail("MegaMoE resource_plan.phases 包含重复阶段: {}".format(item))
        phases.append(normalized)
    required_stages = set(mega_moe_required_stages(profile, with_mode=False))
    missing_phases = sorted(required_stages - set(phases))
    if missing_phases:
        fail(
            "MegaMoE resource_plan.phases 未覆盖必需生命周期阶段: {}".format(
                missing_phases
            )
        )
    raw_levels = plan.get("levels")
    if not isinstance(raw_levels, dict):
        fail("MegaMoE resource_plan.levels 必须是对象")
    levels = {}
    for raw_level, value in raw_levels.items():
        level = str(raw_level).upper()
        if level in levels:
            fail("MegaMoE resource_plan.levels 包含重复层级: {}".format(raw_level))
        levels[level] = value
    required_levels = set(MEGA_MOE_RESOURCE_LEVELS)
    missing_levels = sorted(required_levels - set(levels))
    extra_levels = sorted(set(levels) - required_levels)
    if missing_levels:
        fail("MegaMoE resource_plan 缺少存储层级: {}".format(missing_levels))
    if extra_levels:
        fail(
            "MegaMoE resource_plan 含未支持的存储层级: {}（允许 {}）".format(
                extra_levels, " / ".join(MEGA_MOE_RESOURCE_LEVELS)
            )
        )
    active_by_stage = {phase: 0 for phase in phases}
    peaks = {}
    seen_names = set()
    for level in MEGA_MOE_RESOURCE_LEVELS:
        spec = levels[level]
        context = "MegaMoE resource_plan.levels.{}".format(level)
        if not isinstance(spec, dict):
            fail("{} 必须是对象".format(context))
        capacity = positive_int(spec.get("capacity_bytes"), context + ".capacity_bytes")
        limit = MEGA_MOE_RESOURCE_LIMITS[level]
        if capacity > limit:
            fail(
                "{} 容量 {} B 超过 CATCCOS 950 可用上限 {} B；"
                "不得通过放大 capacity 绕过容量检查".format(context, capacity, limit)
            )
        reserved = nonnegative_int(spec.get("reserved_bytes"), context + ".reserved_bytes")
        if reserved > capacity:
            fail("{} 的 reserved_bytes 超过 capacity_bytes".format(context))
        buffers = spec.get("buffers")
        if not isinstance(buffers, list) or not buffers:
            fail("{}.buffers 必须是非空列表".format(context))
        level_bytes = {phase: reserved for phase in phases}
        for index, buffer in enumerate(buffers):
            buffer_context = "{}.buffers[{}]".format(context, index)
            if not isinstance(buffer, dict):
                fail("{} 必须是对象".format(buffer_context))
            name = buffer.get("name")
            if not isinstance(name, str) or not name.strip():
                fail("{}.name 必须是非空字符串".format(buffer_context))
            name = name.strip()
            if name in seen_names:
                fail("MegaMoE resource_plan 缓冲名重复: {}".format(name))
            seen_names.add(name)
            count = positive_int(buffer.get("count"), buffer_context + ".count")
            unit_bytes = positive_int(
                buffer.get("unit_bytes"), buffer_context + ".unit_bytes"
            )
            alignment = positive_int(
                buffer.get("alignment_bytes"), buffer_context + ".alignment_bytes"
            )
            if alignment & (alignment - 1):
                fail("{}.alignment_bytes 必须是 2 的幂".format(buffer_context))
            raw_active = buffer.get("phases")
            if not isinstance(raw_active, list) or not raw_active:
                fail("{}.phases 必须是非空列表".format(buffer_context))
            active = []
            for item in raw_active:
                if not isinstance(item, str) or not item.strip():
                    fail("{}.phases 只能包含非空字符串".format(buffer_context))
                normalized = normalize_identifier(item)
                if normalized not in active_by_stage:
                    fail(
                        "{}.phases 引用了未在 resource_plan.phases 登记的阶段: {}".format(
                            buffer_context, item
                        )
                    )
                if normalized in active:
                    fail("{}.phases 包含重复阶段: {}".format(buffer_context, item))
                active.append(normalized)
            aligned_unit = ((unit_bytes + alignment - 1) // alignment) * alignment
            total = aligned_unit * count
            for phase in active:
                level_bytes[phase] += total
                active_by_stage[phase] += 1
        peak_phase = max(level_bytes, key=lambda phase: level_bytes[phase])
        peak = level_bytes[peak_phase]
        if peak > capacity:
            fail(
                "{} 峰值 {} B（阶段 {}，含预留 {} B）超过容量 {} B".format(
                    context, peak, peak_phase, reserved, capacity
                )
            )
        peaks[level] = {
            "peak_bytes": peak,
            "capacity_bytes": capacity,
            "peak_phase": peak_phase,
        }
    unplanned = sorted(
        phase for phase in required_stages if active_by_stage.get(phase, 0) == 0
    )
    if unplanned:
        fail(
            "MegaMoE resource_plan 未给以下必需阶段登记任何活跃缓冲: {}".format(
                unplanned
            )
        )
    return peaks


def mega_moe_required_stages(profile, *, with_mode=True):
    stages = list(MEGA_MOE_COMMON_STAGES)
    features = profile["features"]
    if features["mx_quant"]:
        insert_at = next(
            index for index, (stage, _) in enumerate(stages) if stage == "dispatch"
        )
        stages.insert(insert_at, ("weight_dequant", "exact"))
        activation_index = next(
            index for index, (stage, _) in enumerate(stages) if stage == "activation"
        )
        stages.insert(activation_index + 1, ("quant", "exact"))
    if features["shared_expert"]:
        stages.append(("shared_expert", "numeric"))
    return stages if with_mode else [stage for stage, _ in stages]


def read_mega_moe_profile(ws, design_text=None, operator_type=None):
    definition = load_json(ws / "definition.json")
    if not isinstance(definition, dict):
        fail("definition.json 顶层必须是对象")
    profile = definition.get("operator_profile")
    intent = operator_type in COMM_TYPES and (
        MEGA_MOE_NAME.search(str(definition.get("name") or "")) is not None
        or (
            design_text is not None
            and MEGA_MOE_NAME.search(design_text) is not None
        )
    )
    if profile is None:
        if intent:
            fail(
                "算子是 MegaMoE，但 definition.json 缺少 operator_profile；"
                "必须声明 family/variant/kernel_mode/features/resource_plan"
            )
        return None
    if not isinstance(profile, dict):
        fail("definition.json.operator_profile 必须是对象")
    family = normalize_identifier(profile.get("family") or "")
    if family != MEGA_MOE_FAMILY:
        if intent:
            fail(
                "设计声明为 MegaMoE，但 operator_profile.family={!r}".format(family)
            )
        return None
    variant = normalize_identifier(profile.get("variant") or "")
    if variant not in MEGA_MOE_VARIANTS:
        fail(
            "MegaMoE operator_profile.variant 必须为 {}".format(
                " / ".join(MEGA_MOE_VARIANTS)
            )
        )
    kernel_mode = normalize_identifier(profile.get("kernel_mode") or "")
    if kernel_mode not in MEGA_MOE_KERNEL_MODES:
        fail(
            "MegaMoE operator_profile.kernel_mode 必须为 {}".format(
                " / ".join(MEGA_MOE_KERNEL_MODES)
            )
        )
    features = profile.get("features")
    if not isinstance(features, dict):
        fail("MegaMoE operator_profile.features 必须是对象")
    normalized_features = {}
    for name in MEGA_MOE_FEATURES:
        value = features.get(name)
        if not isinstance(value, bool):
            fail("MegaMoE operator_profile.features.{} 必须是布尔值".format(name))
        normalized_features[name] = value
    unknown_features = sorted(set(features) - set(MEGA_MOE_FEATURES))
    if unknown_features:
        fail(
            "MegaMoE operator_profile.features 含未知字段: {}".format(
                unknown_features
            )
        )
    expected_mx = variant == "a8w4"
    if normalized_features["mx_quant"] != expected_mx:
        fail(
            "MegaMoE variant={} 必须令 features.mx_quant={}".format(
                variant, str(expected_mx).lower()
            )
        )
    if not normalized_features["epoch"] or not normalized_features["double_bank"]:
        fail(
            "MegaMoE 必须启用 features.epoch 与 features.double_bank；"
            "跨轮保留状态不能降级为无 epoch"
        )
    normalized = {
        "family": family,
        "variant": variant,
        "kernel_mode": kernel_mode,
        "features": normalized_features,
        "resource_plan": profile.get("resource_plan"),
    }
    peaks = resource_plan_peak(normalized)
    normalized["resource_summary"] = peaks
    return normalized


def dotted_name(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        prefix = dotted_name(node.value)
        return "{}.{}".format(prefix, node.attr) if prefix else node.attr
    return ""


def parse_python_contract(source, context):
    try:
        tree = ast.parse(source, filename=context)
    except SyntaxError as exc:
        fail("{} 不是合法 Python: {}:{} {}".format(context, exc.lineno, exc.offset, exc.msg))
    top_functions = {}
    kernels = []
    imported = set()
    referenced_names = set()
    calls = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            top_functions[node.name] = node
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for decorator in node.decorator_list:
                if dotted_name(decorator).split(".")[-1] == "kernel":
                    kernels.append(node.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            imported.add(module)
            for alias in node.names:
                imported.add("{}.{}".format(module, alias.name).strip("."))
        elif isinstance(node, ast.Name):
            referenced_names.add(node.id)
            if node.id in ("tla", "tla_dist"):
                imported.add(node.id)
        elif isinstance(node, ast.Attribute):
            name = dotted_name(node)
            if name.startswith(("tla.", "tla_dist.")):
                imported.add(name)
        elif isinstance(node, ast.Call):
            name = dotted_name(node.func)
            if name:
                calls.add(name)
                calls.add(name.split(".")[-1])
    function_calls = {}
    function_refs = {}
    for name, node in top_functions.items():
        calls_for = set()
        refs_for = set()
        for child in ast.walk(node):
            if isinstance(child, ast.Call):
                call_name = dotted_name(child.func)
                if call_name:
                    calls_for.add(call_name)
                    calls_for.add(call_name.split(".")[-1])
            elif isinstance(child, ast.Name):
                refs_for.add(child.id)
            elif isinstance(child, ast.Attribute):
                refs_for.add(dotted_name(child))
        function_calls[name] = calls_for
        function_refs[name] = refs_for
    return {
        "tree": tree,
        "functions": top_functions,
        "kernels": kernels,
        "imports": imported,
        "names": referenced_names,
        "calls": calls,
        "function_calls": function_calls,
        "function_refs": function_refs,
    }


def _function_call_last_names(node):
    names = set()
    for child in ast.walk(node):
        if isinstance(child, ast.Call):
            full = dotted_name(child.func)
            if full:
                names.add(full.split(".")[-1])
    return names


def _function_contains_host_collective(node):
    for child in ast.walk(node):
        if not isinstance(child, ast.Call):
            continue
        full = dotted_name(child.func)
        if not full or full.startswith(("tla.", "tla_dist.")):
            continue
        if full.split(".")[-1] in HOST_COLLECTIVE_API_NAMES:
            return True
    return False


def _condition_names(test):
    names = set()
    for item in ast.walk(test):
        if isinstance(item, ast.Name):
            names.add(item.id.lower())
        elif isinstance(item, ast.Attribute):
            names.add(item.attr.lower())
    return names


def _cache_condition_names(test):
    return {
        name
        for name in _condition_names(test)
        if any(token in name for token in HOST_CACHE_CONDITION_TOKENS)
    }


def _nodes_call_host_collective(nodes, transitive):
    for branch in nodes:
        for child in ast.walk(branch):
            if not isinstance(child, ast.Call):
                continue
            full = dotted_name(child.func)
            if not full:
                continue
            last = full.split(".")[-1]
            if not full.startswith(("tla.", "tla_dist.")) and (
                last in HOST_COLLECTIVE_API_NAMES or last in transitive
            ):
                return True
    return False


def check_host_collective_symmetry(parsed_sources, context="通信算子"):
    """Reject host collectives whose execution depends on rank-local cache/compile state."""
    functions = {}
    for path, parsed in parsed_sources.items():
        for name, node in (parsed.get("functions") or {}).items():
            functions.setdefault(name, []).append((path, node))
    direct = set()
    for name, entries in functions.items():
        if any(_function_contains_host_collective(node) for _, node in entries):
            direct.add(name)
    transitive = set(direct)
    changed = True
    while changed:
        changed = False
        for name, entries in functions.items():
            if name in transitive:
                continue
            for _, node in entries:
                if _function_call_last_names(node) & transitive:
                    transitive.add(name)
                    changed = True
                    break
    violations = []
    for name, entries in functions.items():
        if name not in transitive:
            continue
        for path, node in entries:
            conditions = set()
            for child in ast.walk(node):
                if not isinstance(child, ast.If):
                    continue
                matched = _cache_condition_names(child.test)
                if not matched:
                    continue
                if _nodes_call_host_collective(
                    list(child.body) + list(child.orelse), transitive
                ):
                    conditions.update(matched)
            if conditions:
                violations.append(
                    "{}（{}）: {}".format(name, path, sorted(conditions))
                )
    if violations:
        fail(
            "{} Host 跨 rank 集合调用受本地缓存/就绪状态条件控制: {}；"
            "集合调用必须在所有 rank 上执行相同序列，不能由本地 cache/compile 命中决定。"
            "必须先做 rank 对称的状态/错误交换，再决定 launch 或统一退出".format(
                context, "; ".join(violations)
            )
        )


def meaningful_function(node):
    body = list(node.body)
    if body and isinstance(body[0], ast.Expr) and isinstance(
        getattr(body[0], "value", None), ast.Constant
    ) and isinstance(body[0].value.value, str):
        body = body[1:]
    meaningful = [item for item in body if not isinstance(item, ast.Pass)]
    if not meaningful:
        return False
    if len(meaningful) == 1 and isinstance(meaningful[0], ast.Return):
        value = meaningful[0].value
        if value is None or isinstance(value, (ast.Constant, ast.Name)):
            return False
    return True


def solution_source_bundle(ws, solution):
    sources = solution.get("sources")
    if not isinstance(sources, list) or not sources:
        fail("solution.json.sources 必须是非空列表")
    bundle = {}
    normalized = {}
    for index, source in enumerate(sources):
        context = "solution.json.sources[{}]".format(index)
        if not isinstance(source, dict):
            fail("{} 必须是对象".format(context))
        relative = source.get("path")
        content = source.get("content")
        if not isinstance(content, str) or not content.strip():
            fail("{}.content 必须是非空源码".format(context))
        path = safe_workspace_path(ws, relative, context + ".path")
        if not path.is_file():
            fail("{} 指向的文件不存在: {}".format(context, relative))
        actual = path.read_text(encoding="utf-8")
        if sha256_bytes(content.replace("\r\n", "\n").encode("utf-8")) != sha256_bytes(
            actual.replace("\r\n", "\n").encode("utf-8")
        ):
            fail("{} 的 content 与磁盘文件不一致: {}".format(context, relative))
        normalized_path = Path(relative.strip()).as_posix()
        if normalized_path in bundle:
            fail("solution.json.sources 包含重复路径: {}".format(normalized_path))
        bundle[normalized_path] = actual
        normalized[normalized_path] = parse_python_contract(
            actual.replace("\r\n", "\n"), normalized_path
        )
    entry = (solution.get("spec") or {}).get("entry_point") or ""
    if not isinstance(entry, str) or entry.count("::") != 1:
        fail("solution.json spec.entry_point 必须写成 <source-path>::<top-level-function>")
    entry_path, entry_symbol = (part.strip() for part in entry.split("::", 1))
    if entry_path not in bundle:
        fail("solution.json.sources 未包含 entry_point 文件: {}".format(entry_path))
    if not entry_symbol or entry_symbol not in normalized[entry_path]["functions"]:
        fail(
            "solution.json spec.entry_point 未解析到顶层函数: {}".format(entry)
        )
    return bundle, normalized


def solution_bundle_digest(bundle):
    digest = hashlib.sha256()
    for relative in sorted(bundle):
        content = bundle[relative].replace("\r\n", "\n").encode("utf-8")
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(sha256_bytes(content).encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def resolve_stage_symbol(symbol, parsed_sources):
    if not isinstance(symbol, str) or not symbol.strip():
        fail("MegaMoE stage symbol 必须是非空字符串")
    symbol = symbol.strip()
    if "::" in symbol:
        relative, function = symbol.split("::", 1)
        relative = relative.strip()
        function = function.strip()
        parsed = parsed_sources.get(relative)
        if parsed is None:
            fail("MegaMoE stage symbol 引用了未在 solution.sources 登记的文件: {}".format(relative))
        node = parsed["functions"].get(function)
        if node is None:
            fail("MegaMoE stage symbol 未解析到顶层函数: {}".format(symbol))
        return node, symbol
    candidates = [
        (path, parsed["functions"][symbol])
        for path, parsed in parsed_sources.items()
        if symbol in parsed["functions"]
    ]
    if len(candidates) != 1:
        fail(
            "MegaMoE stage symbol {} 必须唯一解析到顶层函数，当前匹配 {} 个".format(
                symbol, len(candidates)
            )
        )
    return candidates[0][1], candidates[0][0] + "::" + symbol


def _mega_moe_reachable(parsed_sources, starts, *, include_refs=False):
    by_name = {}
    symbols = {}
    for path, parsed in parsed_sources.items():
        for function_name in parsed["functions"]:
            symbol = "{}::{}".format(path, function_name)
            symbols[symbol] = (path, function_name)
            by_name.setdefault(function_name, set()).add(symbol)
    graph = {}
    for symbol, (path, function_name) in symbols.items():
        parsed = parsed_sources[path]
        names = set((parsed.get("function_calls") or {}).get(function_name, set()))
        if include_refs:
            names |= set((parsed.get("function_refs") or {}).get(function_name, set()))
        targets = set()
        for name in names:
            targets |= by_name.get(name.split(".")[-1], set())
        graph[symbol] = targets
    seen = set()
    stack = list(starts)
    while stack:
        current = stack.pop()
        if current in seen or current not in graph:
            continue
        seen.add(current)
        stack.extend(graph[current] - seen)
    return seen


def check_mega_moe_reference(ws):
    path = ws / "reference.py"
    if not path.is_file():
        fail("MegaMoE 缺少独立 reference.py")
    contract = parse_python_contract(
        path.read_text(encoding="utf-8").replace("\r\n", "\n"), "reference.py"
    )
    if "run" not in contract["functions"]:
        fail("MegaMoE reference.py 缺少顶层 run 函数")
    if not meaningful_function(contract["functions"]["run"]):
        fail(
            "MegaMoE reference.py 的 run 必须包含实际计算，不能只原样返回输入或常量"
        )
    forbidden_imports = []
    for item in contract["imports"]:
        root = item.split(".")[0]
        if root in ("solution", "catlass", "catccos", "tla", "tla_dist"):
            forbidden_imports.append(item)
    if forbidden_imports:
        fail(
            "MegaMoE reference.py 必须独立使用 Torch 语义，不得引用 candidate/DSL: {}".format(
                sorted(forbidden_imports)
            )
        )
    if contract["kernels"]:
        fail("MegaMoE reference.py 不得定义 @tla.kernel")
    return contract


def check_mega_moe_design(profile, operator_type, definition, design_text):
    if profile is None:
        return None
    if operator_type != "fused_compute_comm":
        fail("MegaMoE 的算子类型必须是 fused_compute_comm")
    comm = definition.get("communication")
    if not isinstance(comm, dict) or str(comm.get("kind") or "").lower() != "fused_compute_comm":
        fail("MegaMoE definition.json.communication.kind 必须是 fused_compute_comm")
    frozen_protocol = comm.get("reuse_protocol")
    frozen_keys = comm.get("state_keys_preserved") or []
    if frozen_protocol != "preserved" or not {"route_counts", "rank_sync"} <= set(
        frozen_keys
    ):
        fail(
            "MegaMoE definition.communication 必须冻结 "
            "reuse_protocol=preserved 且 state_keys_preserved 包含 "
            "route_counts/rank_sync"
        )
    if profile["kernel_mode"] == "single_mix" and MERGE_REQUIRED.search(design_text):
        fail(
            "MegaMoE kernel_mode=single_mix 时不得声明 merge_required: true；"
            "原生单 MIX 算子不能被强制拆成多 kernel 再 merge"
        )
    plan = profile.get("resource_plan")
    derivation = plan.get("derivation") if isinstance(plan, dict) else None
    if not isinstance(derivation, dict):
        fail(
            "MegaMoE resource_plan 缺少 derivation；必须从真实 Shape/Tile/槽位推导最低资源需求"
        )
    for field in ("shape", "tile"):
        mapping = derivation.get(field)
        if not isinstance(mapping, dict) or not mapping:
            fail(
                "MegaMoE resource_plan.derivation.{} 必须是非空对象".format(field)
            )
        for key, value in mapping.items():
            positive_int(
                value,
                "MegaMoE resource_plan.derivation.{}.{}".format(field, key),
            )
    formula = derivation.get("formula")
    if not isinstance(formula, str) or not formula.strip():
        fail("MegaMoE resource_plan.derivation.formula 必须是非空推导公式")
    derivation_levels = derivation.get("levels")
    if not isinstance(derivation_levels, dict):
        fail("MegaMoE resource_plan.derivation.levels 必须是对象")
    for level in MEGA_MOE_RESOURCE_LEVELS:
        entry = derivation_levels.get(level)
        if not isinstance(entry, dict):
            fail(
                "MegaMoE resource_plan.derivation.levels 缺少 {}".format(level)
            )
        min_bytes = positive_int(
            entry.get("min_bytes"),
            "MegaMoE resource_plan.derivation.levels.{}.min_bytes".format(level),
        )
        if min_bytes < 1024:
            fail(
                "MegaMoE resource_plan.derivation.levels.{}.min_bytes={} 小于 1 KiB，"
                "不能把资源规划退化为 1 字节占位".format(level, min_bytes)
            )
        rationale = entry.get("rationale")
        if not isinstance(rationale, str) or not rationale.strip():
            fail(
                "MegaMoE resource_plan.derivation.levels.{}.rationale 必须说明推导依据"
                .format(level)
            )
        capacity = plan["levels"][level]["capacity_bytes"]
        if capacity < min_bytes:
            fail(
                "MegaMoE resource_plan.levels.{}.capacity_bytes={} 小于推导最低需求 {}"
                .format(level, capacity, min_bytes)
            )
        peak = profile["resource_summary"][level]["peak_bytes"]
        if peak < min_bytes:
            fail(
                "MegaMoE resource_plan 在 {} 级仅申报 {} B，低于推导最低需求 {} B"
                .format(level, peak, min_bytes)
            )
    return profile


def check_mega_moe_solution(ws, profile):
    if profile is None:
        return
    solution = load_json(ws / "solution.json")
    spec = solution.get("spec") if isinstance(solution, dict) else None
    mega = spec.get("mega_moe") if isinstance(spec, dict) else None
    if not isinstance(mega, dict) or not isinstance(mega.get("stages"), dict):
        fail(
            "MegaMoE solution.json 缺少 spec.mega_moe.stages；"
            "必须把每个必需阶段绑定到实际源码符号"
        )
    raw_stages = mega["stages"]
    stages = {}
    for raw_name, symbols in raw_stages.items():
        name = normalize_identifier(raw_name)
        if name in stages:
            fail("solution.spec.mega_moe.stages 包含重复阶段: {}".format(raw_name))
        if (
            not isinstance(symbols, list)
            or not symbols
            or any(not isinstance(item, str) or not item.strip() for item in symbols)
        ):
            fail(
                "solution.spec.mega_moe.stages.{} 必须是非空符号列表".format(raw_name)
            )
        stages[name] = symbols
    required = mega_moe_required_stages(profile)
    missing = [stage for stage, _ in required if stage not in stages]
    if missing:
        fail("MegaMoE solution.spec.mega_moe.stages 缺少必需阶段: {}".format(missing))
    bundle, parsed_sources = solution_source_bundle(ws, solution)
    check_host_collective_symmetry(parsed_sources, "MegaMoE")
    check_mega_moe_reference(ws)
    resolved_by_stage = {}
    required_names = {stage for stage, _ in required}
    for stage, symbols in stages.items():
        resolved = []
        for symbol in symbols:
            node, canonical = resolve_stage_symbol(symbol, parsed_sources)
            function_name = canonical.split("::")[-1]
            if stage in required_names and function_name in ("run", "main"):
                fail("MegaMoE 阶段 {} 不得仅以通用入口 {} 充当实现".format(stage, canonical))
            if not meaningful_function(node):
                fail(
                    "MegaMoE 阶段 {} 的符号 {} 没有可执行阶段逻辑".format(
                        stage, canonical
                    )
                )
            resolved.append(canonical)
        resolved_by_stage[stage] = resolved
    symbol_owners = {}
    for stage, symbols in resolved_by_stage.items():
        for symbol in symbols:
            symbol_owners.setdefault(symbol, set()).add(stage)
    for stage in required_names:
        unique = [
            symbol
            for symbol in resolved_by_stage[stage]
            if symbol_owners[symbol] == {stage}
        ]
        if not unique:
            if stage in ("gmm1", "gmm2") and all(
                symbol_owners[symbol] <= {"gmm1", "gmm2"}
                for symbol in resolved_by_stage[stage]
            ):
                continue
            fail(
                "MegaMoE 阶段 {} 必须至少绑定一个只属于该阶段的实现符号".format(stage)
            )
    kernels = sum(len(parsed["kernels"]) for parsed in parsed_sources.values())
    design_text = (
        (ws / "DESIGN.md").read_text(encoding="utf-8")
        if (ws / "DESIGN.md").is_file()
        else ""
    )
    if profile["kernel_mode"] == "single_mix":
        if kernels != 1:
            fail(
                "MegaMoE kernel_mode=single_mix 必须恰好定义 1 个 @tla.kernel，当前 {}".format(
                    kernels
                )
            )
    elif kernels < 2:
        if not (kernels == 1 and MERGE_REQUIRED.search(design_text)):
            fail(
                "MegaMoE kernel_mode=multi_kernel 至少需要 2 个 @tla.kernel；"
                "仅当 DESIGN 声明 merge_required: true 并已合并为单 kernel 时允许 1 个，"
                "当前 {}".format(kernels)
            )
    kernel_symbols = set()
    for path, parsed in parsed_sources.items():
        for kernel_name in parsed["kernels"]:
            kernel_symbols.add("{}::{}".format(path, kernel_name))
    entry = (spec or {}).get("entry_point") or ""
    if not isinstance(entry, str) or entry.count("::") != 1:
        fail("MegaMoE solution.json 缺少合法的 spec.entry_point")
    entry_path, entry_function = (part.strip() for part in entry.split("::", 1))
    entry_symbol = "{}::{}".format(entry_path, entry_function)
    entry_reachable = _mega_moe_reachable(
        parsed_sources, {entry_symbol}, include_refs=True
    )
    if not (entry_reachable & kernel_symbols):
        fail(
            "MegaMoE 入口 {} 必须实际调用至少一个 @tla.kernel；当前调用图未到达任何 kernel"
            .format(entry_symbol)
        )
    kernel_reachable = _mega_moe_reachable(
        parsed_sources, kernel_symbols, include_refs=False
    )
    unreachable = []
    for stage in required_names:
        if not any(
            symbol in kernel_reachable
            for symbol in resolved_by_stage.get(stage, [])
        ):
            unreachable.append(stage)
    if unreachable:
        fail(
            "MegaMoE 实际 Kernel 调用图未到达以下阶段的任何绑定符号: {}；"
            "阶段函数定义存在但 kernel 没有调用，不能作为交付证据".format(
                sorted(unreachable)
            )
        )
    reachable_calls = set()
    for symbol in kernel_reachable:
        path, function_name = symbol.split("::", 1)
        parsed = parsed_sources.get(path)
        if isinstance(parsed, dict):
            reachable_calls |= set(
                (parsed.get("function_calls") or {}).get(function_name, set())
            )
    if not any(
        name.startswith("tla_dist.")
        and name.split(".")[-1] in MEGA_MOE_COMM_API_NAMES
        for name in reachable_calls
    ):
        fail(
            "MegaMoE 可达 Kernel 调用图中未发现 tla_dist 通信原语（put/get/signal/barrier 等）"
        )
    if not any(
        any(token in name.lower() for token in ("mmad", "gemm", "matmul"))
        for name in reachable_calls
    ):
        fail("MegaMoE 可达 Kernel 调用图中未发现 MMAD/GMM/MatMul 计算调用")
    imports = set().union(*(parsed["imports"] for parsed in parsed_sources.values()))
    calls = set().union(*(parsed["calls"] for parsed in parsed_sources.values()))
    if not any("tla_dist" in item for item in imports):
        fail("MegaMoE 实现必须实际引用 catccos.tla_dist，不能是占位计算")
    communication_calls = {
        name.split(".")[-1]
        for name in calls
        if name.split(".")[-1] in MEGA_MOE_COMM_API_NAMES
    }
    if not communication_calls:
        fail(
            "MegaMoE 源码未发现 tla_dist 通信原语调用（put/get/signal/barrier 等）"
        )
    compute_calls = {
        name.split(".")[-1]
        for name in calls
        if any(token in name.lower() for token in ("mmad", "gemm", "matmul"))
    }
    if not compute_calls:
        fail("MegaMoE 源码未发现 MMAD/GMM/MatMul 计算调用")
    return {
        "kernels": kernels,
        "stages": len(required),
        "communication_calls": sorted(communication_calls),
        "compute_calls": sorted(compute_calls),
    }


def section_rows(sections, name):
    name = name.lower()
    for title, lines in sections:
        if name in title.lower():
            return table_rows(lines)
    return []


def milestone_rows(sections):
    rows = section_rows(sections, "milestones")
    for _, cells in rows:
        if len(cells) < 6:
            fail("ITERATIONS.md 里程碑行列数不足 6 列: {}".format(" | ".join(cells)))
    return rows


def normalize_stage(value):
    return re.sub(r"[\s_\-]+", "", value.lower())


def status_of(cells):
    """里程碑表 Result 列的状态裸词，允许列内附带括号说明。

    只取开头的 ASCII 状态词，`deferred（等待远端）` 与 `deferred` 等价，
    说明文字放表格内还是表格外不影响门禁判定。
    """
    text = strip_ticks(cells[4]).strip().lower()
    match = re.match(r"[a-z_\-]+", text)
    return match.group(0) if match else ""


def require_evidence(ws, value, context):
    value = strip_ticks(value)
    if not value:
        fail("{} 缺少证据路径".format(context))
    if "*" in value or value in ("-", "n/a"):
        return
    if not (ws / value).exists():
        fail("{} 的证据路径不存在: {}".format(context, value))


def digest_candidates(path):
    raw = path.read_bytes()
    normalized = path.read_text(encoding="utf-8").replace("\r\n", "\n")
    return {sha256_bytes(raw), sha256_bytes(normalized.encode("utf-8"))}


def design_digest_present(path, design_text):
    return any(digest in design_text.lower() for digest in digest_candidates(path))


def kernel_info(ws):
    path = ws / "solution.json"
    if not path.is_file():
        fail("缺少 solution.json")
    solution = load_json(path)
    if not isinstance(solution, dict):
        fail("solution.json 顶层必须是对象")
    entry = (solution.get("spec") or {}).get("entry_point")
    if not entry:
        fail("solution.json 缺少 spec.entry_point")
    if _communication_workflow(ws):
        if not isinstance(entry, str) or entry.count("::") != 1:
            fail("solution.json spec.entry_point 必须写成 <source-path>::<top-level-function>")
        relative, entry_symbol = (part.strip() for part in entry.split("::", 1))
        if not relative or not entry_symbol:
            fail("solution.json spec.entry_point 的路径和函数名不得为空")
        kernel = ws / relative
        if not kernel.is_file():
            fail("solution.json 指向的实现文件不存在: {}".format(relative))

        bundle, parsed_sources = solution_source_bundle(ws, solution)
        if relative not in bundle or entry_symbol not in parsed_sources[relative]["functions"]:
            fail("solution.json spec.entry_point 未解析到顶层实现函数: {}".format(entry))

        digest = sha256_file(kernel)
        recorded = solution.get("kernel_sha256") or solution.get("source_sha256")
        if recorded:
            if not sha_match(recorded, digest):
                fail("solution.json 记录的源码摘要与实现文件不一致")
            return kernel, digest
        return kernel, digest

    # 普通 compute 保持原有 entry_point 与 sources 契约，避免通信专项增强
    # 意外收紧既有工作区。
    relative = entry.split("::")[0].strip()
    kernel = ws / relative
    if not kernel.is_file():
        fail("solution.json 指向的实现文件不存在: {}".format(relative))

    digest = sha256_file(kernel)
    recorded = solution.get("kernel_sha256") or solution.get("source_sha256")
    if recorded:
        if not sha_match(recorded, digest):
            fail("solution.json 记录的源码摘要与实现文件不一致")
        return kernel, digest

    sources = solution.get("sources") or []
    if not sources:
        fail("solution.json 缺少 sources")
    content = sources[0].get("content")
    if not isinstance(content, str) or not content.strip():
        fail("solution.json sources[0].content 为空")
    actual = kernel.read_text(encoding="utf-8").replace("\r\n", "\n")
    if sha256_bytes(content.replace("\r\n", "\n").encode("utf-8")) != sha256_bytes(
        actual.encode("utf-8")
    ):
        fail("solution.json sources[0].content 与实现文件内容不一致")
    return kernel, digest


def read_mode(ws):
    design = ws / "DESIGN.md"
    if not design.is_file():
        return None
    match = MODE_PATTERN.search(design.read_text(encoding="utf-8"))
    if not match:
        fail(
            "DESIGN.md 缺少执行模式声明，需写明 "
            "`执行模式：remote-detached | remote-connected | local`"
        )
    mode = match.group(1).lower()
    if mode not in MODES:
        fail("执行模式非法: {}（只允许 {}）".format(mode, " / ".join(MODES)))
    return mode


def read_perf_demand(ws):
    design = ws / "DESIGN.md"
    if not design.is_file():
        return PERF_NONE
    match = PERF_PATTERN.search(design.read_text(encoding="utf-8"))
    if not match:
        fail("DESIGN.md 缺少性能要求声明，需写明 `性能要求：requested | none`")
    value = match.group(1).lower()
    if value not in (PERF_REQUESTED, PERF_NONE):
        fail("性能要求非法: {}（只允许 requested / none）".format(value))
    return value


def read_operator_type(ws, design_text=None):
    if design_text is None:
        path = ws / "DESIGN.md"
        design_text = path.read_text(encoding="utf-8") if path.is_file() else ""
    matches = OPERATOR_TYPE_PATTERN.findall(design_text)
    definition_path = ws / "definition.json"
    has_communication = False
    if definition_path.is_file():
        definition = load_json(definition_path)
        has_communication = (
            isinstance(definition, dict)
            and "communication" in definition
        )
    normalized = [str(item).lower() for item in matches]
    if len(matches) > 1 and (
        has_communication
        or any(item in COMM_TYPES for item in normalized)
    ):
        fail(
            "DESIGN.md 包含多条算子类型声明，必须唯一: {}".format(
                " / ".join(matches)
            )
        )
    if len(matches) > 1:
        # 旧 compute 设计可能用“算子类型”描述算子类别；没有通信声明时保持 compute。
        return "compute"
    if not matches:
        if has_communication:
            fail(
                "definition.json 已声明 communication，但 DESIGN.md 缺少 `算子类型`；"
                "不得删除类型声明绕过通信门禁"
            )
        return "compute"
    value = normalized[0]
    if value not in ("compute",) + COMM_TYPES:
        if not has_communication:
            # 新扩展只对显式通信定义生效，不能因旧 compute 文案收紧既有工程。
            return "compute"
        fail(
            "算子类型非法: {}（只允许 compute / communication / fused_compute_comm）".format(
                value
            )
        )
    if value == "compute" and has_communication:
        fail(
            "definition.json 已声明 communication，不能把 `算子类型` 改为 compute；"
            "必须改为 communication 或 fused_compute_comm"
        )
    if value in COMM_TYPES and definition_path.is_file() and not has_communication:
        fail(
            "DESIGN.md 声明 `算子类型：{}`，但 definition.json 缺少 communication 对象".format(
                value
            )
        )
    return value


def _communication_workflow(ws):
    """通信专项增强门禁只作用于 communication / fused_compute_comm。"""
    return read_operator_type(ws) in COMM_TYPES


def _string_list(value, name):
    if isinstance(value, str) and value.strip():
        return [value.strip().lower()]
    if not isinstance(value, list) or not value:
        fail("{} 必须是非空字符串或字符串列表".format(name))
    result = []
    for item in value:
        if not isinstance(item, str) or not item.strip():
            fail("{} 包含空值或非字符串".format(name))
        result.append(item.strip().lower())
    return result


def _int_list(value, name):
    if isinstance(value, int) and not isinstance(value, bool):
        value = [value]
    if not isinstance(value, list) or not value:
        fail("{} 必须是非空整数或整数列表".format(name))
    result = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, int) or item <= 0:
            fail("{} 必须包含正整数".format(name))
        result.append(item)
    return result


def check_communication_design(
    ws, design_text, definition, workload, dev, operator_type
):
    if not TOPOLOGY_PATTERN.search(design_text):
        fail("通信算子 DESIGN.md 缺少独立行 `通信拓扑：...`")
    if not TRANSPORT_PATTERN.search(design_text):
        fail("通信算子 DESIGN.md 缺少独立行 `传输后端：...`")
    if not SAMPLES_COMMIT_PATTERN.search(design_text):
        fail("通信算子 DESIGN.md 缺少独立行 `样例仓提交：<40 位 commit>`")
    lowered = design_text.lower()
    for label, keywords in (
        ("通信语义", ("通信语义",)),
        ("同步协议", ("同步协议", "同步")),
        ("多 rank 验证", ("多 rank", "multi-rank", "多rank")),
        ("对称内存", ("对称", "symmetric")),
    ):
        if not any(keyword in lowered for keyword in keywords):
            fail("通信算子 DESIGN.md 缺少{}契约".format(label))
    if operator_type == "fused_compute_comm":
        require_design_table(
            design_text,
            ("资源", "生产者", "消费者", "就绪", "释放", "防死锁"),
            "融合通信同步与资源生命周期表（资源/生产者/消费者/就绪条件/释放条件/防死锁措施）",
        )
        require_design_table(
            design_text,
            ("层级", "缓冲", "数量", "单份", "总量", "容量", "公式"),
            "融合通信 UB/L1/L0 容量账（层级/缓冲/数量/单份/总量/容量/公式）",
        )
    _check_actual_workload_coverage_table(
        design_text,
        workload,
        operator_type,
    )
    _design_mechanisms(design_text)
    _check_communication_contract_tables(design_text, definition)

    comm = definition.get("communication")
    if not isinstance(comm, dict):
        fail("通信算子 definition.json 缺少 communication 对象")
    kind = str(comm.get("kind") or "").lower()
    if kind not in COMM_KINDS:
        fail(
            "definition.json communication.kind 非法: {}（允许 {}）".format(
                kind, " / ".join(COMM_KINDS)
            )
        )
    world_sizes = _int_list(comm.get("world_sizes"), "communication.world_sizes")
    topologies = _string_list(comm.get("topologies"), "communication.topologies")
    transports = _string_list(comm.get("transports"), "communication.transports")
    invalid_transports = [item for item in transports if item not in COMM_TRANSPORTS]
    if invalid_transports:
        fail(
            "communication.transports 包含不支持的值: {}（允许 {}）".format(
                "、".join(invalid_transports), " / ".join(COMM_TRANSPORTS)
            )
        )

    seen_world_sizes = set()
    seen_topologies = set()
    seen_transports = set()
    has_reuse_case = False
    for row in workload:
        uuid = row.get("uuid")
        world_size = row.get("world_size")
        if isinstance(world_size, bool) or not isinstance(world_size, int) or world_size <= 0:
            fail("通信用例 {} 缺少正整数 world_size".format(uuid))
        if world_size not in world_sizes:
            fail(
                "通信用例 {} 的 world_size={} 未在 communication.world_sizes 登记".format(
                    uuid, world_size
                )
            )
        topology = row.get("topology")
        if not isinstance(topology, str) or topology.strip().lower() not in topologies:
            fail(
                "通信用例 {} 的 topology 必须登记为字符串，并出现在 communication.topologies 中".format(
                    uuid
                )
            )
        row_transports = _string_list(row.get("transport"), "用例 {} 的 transport".format(uuid))
        unknown = [item for item in row_transports if item not in transports]
        if unknown:
            fail(
                "通信用例 {} 使用未声明的 transport: {}".format(uuid, "、".join(unknown))
            )
        if not isinstance(row.get("tolerance"), dict):
            fail("通信用例 {} 缺少 tolerance 对象（精确比较也必须显式写零容差）".format(uuid))
        repeat = row.get("repeat", 1)
        if isinstance(repeat, bool) or not isinstance(repeat, int) or repeat <= 0:
            fail("通信用例 {} 的 repeat 必须为正整数".format(uuid))
        if repeat >= 2 or row.get("reuse") is True:
            has_reuse_case = True
        seen_world_sizes.add(world_size)
        seen_topologies.add(topology.strip().lower())
        seen_transports.update(row_transports)

    missing_world_sizes = sorted(set(world_sizes) - seen_world_sizes)
    if missing_world_sizes:
        fail("communication.world_sizes 未被 workload 覆盖: {}".format(missing_world_sizes))
    missing_topologies = sorted(set(topologies) - seen_topologies)
    if missing_topologies:
        fail("communication.topologies 未被 workload 覆盖: {}".format(missing_topologies))
    missing_transports = sorted(set(transports) - seen_transports)
    if missing_transports:
        fail("communication.transports 未被 workload 覆盖: {}".format(missing_transports))
    if not has_reuse_case:
        fail(
            "通信 workload 至少需要一个连续复用用例：repeat >= 2 或 reuse: true，"
            "用于验证 epoch、计数和 buffer 重置"
        )
    for row in dev:
        uuid = row.get("uuid")
        world_size = row.get("world_size")
        if (
            isinstance(world_size, bool)
            or not isinstance(world_size, int)
            or world_size not in world_sizes
        ):
            fail("通信 workload_dev 用例 {} 缺少已登记的 world_size".format(uuid))
        topology = row.get("topology")
        if not isinstance(topology, str) or topology.strip().lower() not in topologies:
            fail("通信 workload_dev 用例 {} 缺少已登记的 topology".format(uuid))
        row_transports = _string_list(
            row.get("transport"), "workload_dev 用例 {} 的 transport".format(uuid)
        )
        if any(item not in transports for item in row_transports):
            fail("通信 workload_dev 用例 {} 使用了未声明的 transport".format(uuid))
        if not isinstance(row.get("tolerance"), dict):
            fail("通信 workload_dev 用例 {} 缺少 tolerance 对象".format(uuid))


def _check_actual_workload_coverage_table(design_text, workload, operator_type):
    required = (
        ("uuid", "uuid"),
        ("shape", "shape"),
        ("有效 GEMM 块", "gemm"),
        ("活跃 AIC", "活跃aic"),
        ("活跃 AIV", "活跃aiv"),
        ("通信任务", "通信任务"),
        ("每 AIV 任务/槽位", "每aiv"),
        ("消息档位/尾块", "消息"),
        ("覆盖结论", "覆盖"),
    )
    matched = None
    for header, rows in markdown_tables(design_text):
        normalized = [re.sub(r"\s+", "", cell).lower() for cell in header]
        indexes = {}
        for label, token in required:
            hits = [index for index, cell in enumerate(normalized) if token in cell]
            if not hits:
                break
            indexes[label] = hits[0]
        else:
            hit_slot = [
                index
                for index, cell in enumerate(normalized)
                if "每aiv" in cell and ("槽" in cell or "slot" in cell)
            ]
            if not hit_slot:
                continue
            indexes["槽位"] = hit_slot[0]
            matched = (indexes, rows)
            break
    if matched is None:
        fail(
            "通信算子 DESIGN.md 缺少实际 workload 并行度与通信覆盖表"
            "（uuid/Shape/有效 GEMM 块/活跃 AIC/活跃 AIV/通信任务/"
            "每 AIV 任务/槽位/消息档位与尾块/覆盖结论）"
        )
    indexes, rows = matched
    valid_rows = []
    for row in rows:
        if len(row) <= max(indexes.values()):
            continue
        if any(
            not cell.strip()
            or re.fullmatch(r"<[^>]+>", cell.strip())
            or cell.strip().upper() in ("TODO", "TBD")
            for cell in row
        ):
            continue
        valid_rows.append(row)
    if not valid_rows:
        fail("DESIGN.md 的实际 workload 并行度与通信覆盖表只有占位行")

    required_uuids = [str(row.get("uuid") or "") for row in workload]
    uuid_column = indexes["uuid"]
    for uuid in required_uuids:
        matching = [
            row
            for row in valid_rows
            if uuid
            and uuid
            in {
                token.strip().strip("`")
                for token in re.split(
                    r"[,\s，、;；/]+", row[uuid_column]
                )
                if token.strip()
            }
        ]
        if not matching:
            fail(
                "DESIGN.md 的实际 workload 表未覆盖冻结用例 uuid={}".format(uuid)
            )
        for row in matching:
            gemm_text = row[indexes["有效 GEMM 块"]]
            if operator_type == "fused_compute_comm" and not re.search(
                r"\d+", gemm_text
            ):
                fail(
                    "DESIGN.md 融合算子的有效 GEMM 块必须填写核算数量: {}".format(
                        gemm_text
                    )
                )
            if not re.search(r"\d+", row[indexes["活跃 AIV"]]):
                fail("DESIGN.md 的活跃 AIV 必须填写核算数量")
            if not re.search(r"\d+", row[indexes["通信任务"]]):
                fail("DESIGN.md 的通信任务必须填写核算数量")
            if not row[indexes["槽位"]].strip():
                fail("DESIGN.md 的每 AIV 任务/槽位列不得为空")

    message_text = " ".join(
        row[indexes["消息档位/尾块"]] for row in valid_rows
    )
    if not (
        ("不适用" in message_text)
        or (
            any(token in message_text for token in ("4 KiB", "4KiB", "4 KB"))
            and any(token in message_text for token in ("1 MiB", "1MiB", "1 MB"))
            and any(
                token in message_text
                for token in ("4–8 MiB", "4-8 MiB", "4~8 MiB")
            )
        )
    ):
        fail(
            "DESIGN.md 的消息档位列必须覆盖 4 KiB/1 MiB/4–8 MiB，"
            "或明确写不适用及原因"
        )


def check_communication_solution(ws):
    contract = communication_contract(ws)
    solution = load_json(ws / "solution.json")
    spec = solution.get("spec") if isinstance(solution, dict) else None
    if not isinstance(spec, dict):
        fail("solution.json 缺少 spec")
    launch = spec.get("launch")
    if not isinstance(launch, dict):
        fail("通信算子 solution.json 缺少 spec.launch")
    extra_topology_fields = sorted(
        key
        for key in launch
        if "topolog" in str(key).lower() and key != "topologies"
    )
    if extra_topology_fields:
        fail(
            "solution.spec.launch 不得包含额外拓扑声明字段: {}；"
            "多拓扑只能用标准 topologies 列表".format(extra_topology_fields)
        )
    launch_world_sizes = set(
        _int_list(launch.get("world_sizes"), "spec.launch.world_sizes")
    )
    launch_transports = set(
        _string_list(launch.get("transports"), "spec.launch.transports")
    )
    if "topologies" in launch:
        launch_topologies = set(
            _string_list(launch.get("topologies"), "spec.launch.topologies")
        )
        missing_topologies = sorted(contract["topologies"] - launch_topologies)
        if missing_topologies:
            fail(
                "solution.spec.launch.topologies 未覆盖 workload 要求: {}".format(
                    missing_topologies
                )
            )
    invalid = [item for item in launch_transports if item not in COMM_TRANSPORTS]
    if invalid:
        fail("spec.launch.transports 包含不支持的值: {}".format("、".join(invalid)))
    windows = launch.get("symmetric_windows")
    if not isinstance(windows, list) or not windows or any(
        not isinstance(item, str) or not item.strip() for item in windows
    ):
        fail("通信算子 spec.launch.symmetric_windows 必须是非空字符串列表")
    normalized_windows = [item.strip() for item in windows]
    if len(normalized_windows) != len(set(normalized_windows)):
        fail("通信算子 spec.launch.symmetric_windows 不得包含重复窗口")
    missing_world_sizes = sorted(contract["world_sizes"] - launch_world_sizes)
    if missing_world_sizes:
        fail(
            "solution.spec.launch.world_sizes 未覆盖 workload 要求: {}".format(
                missing_world_sizes
            )
        )
    missing_transports = sorted(contract["transports"] - launch_transports)
    if missing_transports:
        fail(
            "solution.spec.launch.transports 未覆盖 workload 要求: {}".format(
                missing_transports
            )
        )
    check_mega_moe_solution(ws, read_mega_moe_profile(ws))
    if read_mega_moe_profile(ws) is None:
        _, parsed_sources = solution_source_bundle(ws, solution)
        check_host_collective_symmetry(parsed_sources, "通信算子")


def _communication_tolerance(row, source_name, uuid):
    tolerance = row.get("tolerance")
    if not isinstance(tolerance, dict):
        fail(
            "{} 用例 {} 缺少 tolerance 对象（精确比较也必须显式写零容差）".format(
                source_name, uuid
            )
        )
    result = {}
    for field in ("max_atol", "max_rtol"):
        value = finite_number(
            tolerance.get(field),
            "{}.{}".format("用例 {} 的 tolerance".format(uuid), field),
        )
        if value < 0:
            fail("{} 用例 {} 的 tolerance.{} 必须为非负数".format(
                source_name, uuid, field
            ))
        result[field] = value
    ratio = finite_number(
        tolerance.get("required_matched_ratio"),
        "{} 用例 {} 的 tolerance.required_matched_ratio".format(source_name, uuid),
    )
    if not 0 <= ratio <= 1:
        fail(
            "{} 用例 {} 的 tolerance.required_matched_ratio 必须在 0..1 内".format(
                source_name, uuid
            )
        )
    result["required_matched_ratio"] = ratio
    cap = tolerance.get("max_error_cap")
    if cap is not None:
        cap = finite_number(
            cap,
            "{} 用例 {} 的 tolerance.max_error_cap".format(source_name, uuid),
        )
        if cap < 0:
            fail(
                "{} 用例 {} 的 tolerance.max_error_cap 必须为非负数或 null".format(
                    source_name, uuid
                )
            )
    result["max_error_cap"] = cap
    allow_negative_inf = tolerance.get("allow_negative_inf")
    if not isinstance(allow_negative_inf, bool):
        fail(
            "{} 用例 {} 的 tolerance.allow_negative_inf 必须为布尔值".format(
                source_name, uuid
            )
        )
    result["allow_negative_inf"] = allow_negative_inf
    return result


def communication_contract(ws, workload_name="workload.jsonl"):
    definition = load_json(ws / "definition.json")
    comm = definition.get("communication") if isinstance(definition, dict) else None
    if not isinstance(comm, dict):
        fail("definition.json 缺少 communication 对象")
    frozen_reuse_protocol = comm.get("reuse_protocol")
    frozen_state_keys = comm.get("state_keys_preserved")
    if frozen_reuse_protocol is not None:
        if frozen_reuse_protocol not in REUSE_PROTOCOLS:
            fail(
                "definition.communication.reuse_protocol 必须为 {}".format(
                    " / ".join(REUSE_PROTOCOLS)
                )
            )
        if frozen_reuse_protocol == "preserved":
            if (
                not isinstance(frozen_state_keys, list)
                or not frozen_state_keys
                or any(
                    not isinstance(item, str) or not item.strip()
                    for item in frozen_state_keys
                )
            ):
                fail(
                    "definition.communication.reuse_protocol=preserved 时"
                    "必须声明非空 state_keys_preserved"
                )
            normalized_keys = [item.strip() for item in frozen_state_keys]
            if len(normalized_keys) != len(set(normalized_keys)):
                fail("definition.communication.state_keys_preserved 不得重复")
            frozen_state_keys = normalized_keys
        elif frozen_state_keys not in (None, []):
            fail(
                "definition.communication 只有 preserved 协议可以填写 "
                "state_keys_preserved"
            )
    elif frozen_state_keys not in (None, []):
        fail(
            "definition.communication.state_keys_preserved 必须与 reuse_protocol="
            "preserved 同时声明"
        )
    world_sizes = set(_int_list(comm.get("world_sizes"), "communication.world_sizes"))
    topologies = set(_string_list(comm.get("topologies"), "communication.topologies"))
    transports = set(_string_list(comm.get("transports"), "communication.transports"))
    required_cases = set()
    required_uuids = set()
    reuse_required = {}
    case_specs = {}
    workload_rows = load_jsonl(ws / workload_name)
    for row in workload_rows:
        uuid = str(row.get("uuid") or "")
        world_size = row.get("world_size")
        topology = row.get("topology")
        if (
            not uuid
            or isinstance(world_size, bool)
            or not isinstance(world_size, int)
            or not isinstance(topology, str)
            or not topology.strip()
        ):
            fail("{} 存在不完整的通信用例配置".format(workload_name))
        required_uuids.add(uuid)
        repeat = row.get("repeat", 1)
        if isinstance(repeat, bool) or not isinstance(repeat, int) or repeat <= 0:
            fail("{} 用例 {} 的 repeat 非法".format(workload_name, uuid))
        tolerance = _communication_tolerance(row, workload_name, uuid)
        reuse_case = repeat > 1 or row.get("reuse") is True
        effective_repeat = max(2, repeat) if reuse_case else max(1, repeat)
        if reuse_case:
            reuse_required[uuid] = effective_repeat
        topology = topology.strip().lower()
        for transport in _string_list(
            row.get("transport"), "用例 {} 的 transport".format(uuid)
        ):
            key = (uuid, world_size, topology, transport)
            required_cases.add(key)
            case_specs[key] = {
                "world_size": world_size,
                "repeat": effective_repeat,
                "reuse_required": reuse_case,
                "tolerance": tolerance,
            }
    if not required_cases:
        fail("{} 没有通信配置".format(workload_name))
    required_configs = {
        (world_size, topology, transport)
        for _, world_size, topology, transport in required_cases
    }
    return {
        "world_sizes": world_sizes,
        "topologies": topologies,
        "transports": transports,
        "cases": required_cases,
        "configs": required_configs,
        "uuids": required_uuids,
        "reuse": reuse_required,
        "case_specs": case_specs,
        "workload_name": workload_name,
        "reuse_protocol": frozen_reuse_protocol,
        "state_keys_preserved": (
            tuple(sorted(item.strip() for item in frozen_state_keys))
            if isinstance(frozen_state_keys, list)
            else ()
        ),
    }


def _metric_number(metrics, key, context, *, positive=False):
    value = metrics.get(key)
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
    ):
        fail("{} 的 metrics.{} 必须是有限数值".format(context, key))
    value = float(value)
    if positive and value <= 0:
        fail("{} 的 metrics.{} 必须为正数".format(context, key))
    if not positive and value < 0:
        fail("{} 的 metrics.{} 必须为非负数".format(context, key))
    return value


def _check_status_fields(obj, context, *, require_status=False):
    if not isinstance(obj, dict):
        fail("{} 必须是对象".format(context))
    if require_status or "status" in obj:
        if str(obj.get("status") or "").lower() != "passed":
            fail("{} 的 status 未 passed，必须为 passed".format(context))
    for field in ("correctness", "performance"):
        if field not in obj:
            continue
        value = obj[field]
        if value is None:
            continue
        if isinstance(value, dict):
            if "status" in value and str(value.get("status") or "").lower() != "passed":
                fail(
                    "{} 的 {}.status 与整体 passed 状态冲突".format(context, field)
                )
        elif isinstance(value, str):
            if value.lower() != "passed":
                fail(
                    "{} 的 {}={} 与整体 passed 状态冲突".format(
                        context, field, value
                    )
                )
        else:
            fail("{} 的 {} 必须是对象或状态字符串".format(context, field))
    if "exit_code" in obj:
        exit_code = obj.get("exit_code")
        if (
            isinstance(exit_code, bool)
            or not isinstance(exit_code, int)
            or exit_code != 0
        ):
            fail("{} 的 exit_code 必须为整数 0".format(context))


def _close(left, right, context, *, rel_tol=1e-6, abs_tol=1e-9):
    if not math.isclose(float(left), float(right), rel_tol=rel_tol, abs_tol=abs_tol):
        fail(
            "{}={} 与复算值 {} 不一致".format(context, left, right)
        )


def _finite_metric(value, context, *, positive=False, nonnegative=False):
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
    ):
        fail("{} 必须是有限数值".format(context))
    value = float(value)
    if positive and value <= 0:
        fail("{} 必须为正数".format(context))
    if nonnegative and value < 0:
        fail("{} 必须为非负数".format(context))
    return value


def _check_passed_tree(value, context):
    """递归检查 passed 证据树，防止嵌套对象里的 failed 状态被汇总层掩盖。"""

    def walk(node, path):
        if isinstance(node, dict):
            if "status" in node:
                status = node.get("status")
                if not isinstance(status, str) or status.strip().lower() != "passed":
                    fail("{} 的 status 未 passed，必须为 passed".format(path))
            for field in (
                "all_ranks_passed",
                "sentinel_passed",
                "finite",
                "max_error_cap_passed",
            ):
                if field in node and node.get(field) is not True:
                    fail("{} 的 {} 必须为 true".format(path, field))
            if "passed" in node:
                passed = node.get("passed")
                if isinstance(passed, bool):
                    if not passed:
                        fail("{} 的 passed 必须为 true".format(path))
                elif isinstance(passed, int):
                    if passed < 0:
                        fail("{} 的 passed 计数值不得为负".format(path))
                else:
                    fail("{} 的 passed 必须是布尔值或非负整数".format(path))
            if "stale_data_detected" in node and node.get("stale_data_detected") is not False:
                fail("{} 的 stale_data_detected 必须为 false".format(path))
            if "failed_iterations" in node:
                failed_iterations = node.get("failed_iterations")
                if not isinstance(failed_iterations, list) or failed_iterations:
                    fail("{} 的 failed_iterations 必须为空列表".format(path))
            if "failure_reasons" in node:
                reasons = node.get("failure_reasons")
                if not isinstance(reasons, list) or reasons:
                    fail("{} 的 failure_reasons 必须为空列表".format(path))
            if "exit_code" in node:
                exit_code = node.get("exit_code")
                if (
                    isinstance(exit_code, bool)
                    or not isinstance(exit_code, int)
                    or exit_code != 0
                ):
                    fail("{} 的 exit_code 必须为整数 0".format(path))
            if "error" in node:
                error = node.get("error")
                if error not in (None, ""):
                    fail("{} 的 error 非空，与 passed 状态冲突".format(path))
            for key, child in node.items():
                walk(child, "{}.{}".format(path, key))
        elif isinstance(node, list):
            for index, child in enumerate(node):
                walk(child, "{}[{}]".format(path, index))

    walk(value, context)


def _linear_percentile(values, fraction):
    ordered = sorted(float(value) for value in values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * fraction
    low = int(math.floor(position))
    high = int(math.ceil(position))
    if low == high:
        return ordered[low]
    weight = position - low
    return ordered[low] * (1.0 - weight) + ordered[high] * weight


def _check_correctness(correctness, context, *, allow_skipped=False):
    if not isinstance(correctness, dict):
        fail("{} 必须是对象".format(context))
    if str(correctness.get("status") or "").lower() != "passed":
        fail("{} 的 status 未 passed，必须为 passed".format(context))
    _check_passed_tree(correctness, context)

    skipped = correctness.get("skipped")
    if skipped is not None and not isinstance(skipped, bool):
        fail("{}.skipped 必须为布尔值".format(context))
    if skipped is True:
        if not allow_skipped:
            fail("{} 不得跳过逐例正确性校验".format(context))
        iterations = correctness.get("iterations")
        if iterations not in (None, []):
            fail("{} 标记 skipped=true 时 iterations 必须为空".format(context))
        return {}

    passed_count = correctness.get("passed")
    total_count = correctness.get("total")
    if passed_count is not None or total_count is not None:
        if (
            isinstance(passed_count, bool)
            or not isinstance(passed_count, int)
            or passed_count < 0
            or isinstance(total_count, bool)
            or not isinstance(total_count, int)
            or total_count < 0
        ):
            fail("{} 的 passed/total 必须是非负整数".format(context))
        if passed_count != total_count:
            fail(
                "{} 的 passed={} 小于 total={}，不能汇总为 passed".format(
                    context, passed_count, total_count
                )
            )

    summary_min = correctness.get("min_matched_ratio")
    summary_max_error = correctness.get("max_abs_error")
    if summary_min is not None:
        summary_min = _finite_metric(
            summary_min, context + ".min_matched_ratio", nonnegative=True
        )
        if summary_min > 1.0:
            fail("{} 的 min_matched_ratio 必须在 0..1 内".format(context))
    if summary_max_error is not None:
        summary_max_error = _finite_metric(
            summary_max_error, context + ".max_abs_error", nonnegative=True
        )

    iterations = correctness.get("iterations")
    if iterations is None:
        return {}
    if not isinstance(iterations, list) or not iterations:
        fail("{} 的 iterations 必须是非空列表".format(context))
    if summary_min is None or summary_max_error is None:
        fail(
            "{} 提供 iterations 时必须同时给出 min_matched_ratio 与 max_abs_error 汇总".format(
                context
            )
        )

    matched_ratios = []
    abs_errors = []
    by_rank = {}
    for index, iteration in enumerate(iterations):
        iteration_context = "{}.iterations[{}]".format(context, index)
        if not isinstance(iteration, dict):
            fail("{} 必须是对象".format(iteration_context))
        iteration_id = iteration.get("iteration")
        if (
            isinstance(iteration_id, bool)
            or not isinstance(iteration_id, int)
            or iteration_id < 0
        ):
            fail("{}.iteration 必须是非负整数".format(iteration_context))
        rank = iteration.get("rank")
        if rank is not None:
            if isinstance(rank, bool) or not isinstance(rank, int) or rank < 0:
                fail("{}.rank 必须是非负整数".format(iteration_context))
        if iteration.get("passed") is not True:
            fail("{}.passed 必须为 true".format(iteration_context))
        if iteration.get("finite") is not True:
            fail("{}.finite 必须为 true".format(iteration_context))
        if "max_error_cap_passed" in iteration and iteration.get(
            "max_error_cap_passed"
        ) is not True:
            fail("{}.max_error_cap_passed 必须为 true".format(iteration_context))
        matched = _finite_metric(
            iteration.get("matched_ratio"),
            iteration_context + ".matched_ratio",
            nonnegative=True,
        )
        required = _finite_metric(
            iteration.get("required_matched_ratio"),
            iteration_context + ".required_matched_ratio",
            nonnegative=True,
        )
        if matched > 1.0 or required > 1.0:
            fail("{} 的 matched_ratio/required_matched_ratio 必须在 0..1 内".format(
                iteration_context
            ))
        if matched < required:
            fail(
                "{} 的 matched_ratio={} 小于 required_matched_ratio={}".format(
                    iteration_context, matched, required
                )
            )
        max_error = _finite_metric(
            iteration.get("max_abs_error"),
            iteration_context + ".max_abs_error",
            nonnegative=True,
        )
        matched_ratios.append(matched)
        abs_errors.append(max_error)
        if rank is not None:
            by_rank.setdefault(rank, []).append((matched, max_error))

    if summary_min is not None:
        _close(
            summary_min,
            min(matched_ratios),
            context + ".min_matched_ratio",
        )
    if summary_max_error is not None:
        _close(
            summary_max_error,
            max(abs_errors),
            context + ".max_abs_error",
        )
    return by_rank


def _check_correctness_consistency(left, right, context):
    if not isinstance(left, dict) or not isinstance(right, dict):
        return
    for field in ("status",):
        if str(left.get(field) or "").lower() != str(right.get(field) or "").lower():
            fail("{} 的 correctness.{} 不一致".format(context, field))
    for field in ("min_matched_ratio", "max_abs_error"):
        left_value = left.get(field)
        right_value = right.get(field)
        if left_value is None and right_value is None:
            continue
        if left_value is None or right_value is None:
            fail("{} 的 correctness.{} 缺失一侧".format(context, field))
        _close(left_value, right_value, "{} 的 correctness.{}".format(context, field))
    left_iterations = left.get("iterations")
    right_iterations = right.get("iterations")
    if left_iterations is not None or right_iterations is not None:
        if left_iterations != right_iterations:
            fail("{} 的 correctness.iterations 不一致".format(context))


def _check_iteration_rank_summaries(correctness, ranks, context):
    by_rank = _check_correctness(correctness, context)
    if not by_rank:
        return
    for rank_row in ranks:
        if not isinstance(rank_row, dict):
            continue
        rank = rank_row.get("rank")
        rank_correctness = rank_row.get("correctness")
        if not isinstance(rank_correctness, dict) or rank not in by_rank:
            continue
        stats = by_rank[rank]
        rank_context = "{} 的 rank {}".format(context, rank)
        if rank_correctness.get("min_matched_ratio") is not None:
            _close(
                rank_correctness["min_matched_ratio"],
                min(item[0] for item in stats),
                rank_context + ".correctness.min_matched_ratio",
            )
        if rank_correctness.get("max_abs_error") is not None:
            _close(
                rank_correctness["max_abs_error"],
                max(item[1] for item in stats),
                rank_context + ".correctness.max_abs_error",
            )


def _check_communication_correctness(
    correctness,
    context,
    *,
    world_size,
    repeat,
    tolerance,
    allow_skipped=False,
    require=True,
):
    if correctness is None:
        if require:
            fail("{} 缺少详细正确性迭代证据".format(context))
        return
    if not isinstance(correctness, dict):
        fail("{} 必须是对象".format(context))
    _check_correctness(correctness, context, allow_skipped=allow_skipped)
    if correctness.get("skipped") is True:
        return
    iterations = correctness.get("iterations")
    if not isinstance(iterations, list) or not iterations:
        fail("{} 必须包含逐 rank、逐迭代的正确性明细".format(context))

    expected_ratio = (
        float(tolerance["required_matched_ratio"]) if tolerance is not None else None
    )
    max_error_cap = tolerance["max_error_cap"] if tolerance is not None else None
    observed = {rank: [] for rank in range(world_size)}
    for index, iteration in enumerate(iterations):
        iteration_context = "{}.iterations[{}]".format(context, index)
        rank = iteration.get("rank")
        if (
            isinstance(rank, bool)
            or not isinstance(rank, int)
            or not 0 <= rank < world_size
        ):
            fail(
                "{}.rank 必须显式填写且位于 0..{}，当前 {}".format(
                    iteration_context, world_size - 1, rank
                )
            )
        iteration_id = iteration.get("iteration")
        observed[rank].append(iteration_id)
        required = _finite_metric(
            iteration.get("required_matched_ratio"),
            iteration_context + ".required_matched_ratio",
            nonnegative=True,
        )
        if expected_ratio is not None:
            _close(
                required,
                expected_ratio,
                iteration_context + ".required_matched_ratio",
            )
        max_error = _finite_metric(
            iteration.get("max_abs_error"),
            iteration_context + ".max_abs_error",
            nonnegative=True,
        )
        if max_error_cap is not None and max_error > float(max_error_cap) * (
            1.0 + 1e-9
        ) + 1e-12:
            fail(
                "{} 的 max_abs_error={} 超过 workload 冻结上限 max_error_cap={}".format(
                    iteration_context, max_error, max_error_cap
                )
            )

    expected_count = max(1, int(repeat))
    expected_ids = set(range(expected_count))
    if len(iterations) != world_size * expected_count:
        fail(
            "{} 的迭代总数 {} 与 world_size×repeat={}×{} 不一致".format(
                context, len(iterations), world_size, expected_count
            )
        )
    for rank in range(world_size):
        ids = observed[rank]
        if len(ids) != len(set(ids)):
            fail("{} 的 rank {} 存在重复迭代编号: {}".format(context, rank, ids))
        if set(ids) != expected_ids:
            fail(
                "{} 的 rank {} 迭代编号应完整覆盖 {}，当前 {}".format(
                    context, rank, sorted(expected_ids), sorted(ids)
                )
            )


def _check_rank_results(ranks, world_size, context):
    if not isinstance(ranks, list) or len(ranks) != world_size:
        fail(
            "{} 的 communication.ranks 必须列出全部 {} 个 rank".format(
                context, world_size
            )
        )
    seen = set()
    for index, rank_row in enumerate(ranks):
        if not isinstance(rank_row, dict):
            fail("{} 的 ranks[{}] 必须是含 rank/status 的对象".format(context, index))
        rank = rank_row.get("rank")
        if (
            isinstance(rank, bool)
            or not isinstance(rank, int)
            or not 0 <= rank < world_size
        ):
            fail(
                "{} 的 ranks[{}].rank 非法: {}（应为 0..{}）".format(
                    context, index, rank, world_size - 1
                )
            )
        if rank in seen:
            fail("{} 的 ranks 存在重复 rank: {}".format(context, rank))
        seen.add(rank)
        _check_status_fields(
            rank_row,
            "{} 的 rank {}".format(context, rank),
            require_status=True,
        )
        if "correctness" in rank_row:
            _check_correctness(
                rank_row.get("correctness"),
                "{} 的 rank {} 的 correctness".format(context, rank),
            )
    expected = set(range(world_size))
    if seen != expected:
        fail(
            "{} 的 ranks 未完整覆盖 0..{}，缺少: {}".format(
                context, world_size - 1, sorted(expected - seen)
            )
        )


def _result_config(comm, context):
    extra_topology_fields = [
        key
        for key in comm
        if key != "topology" and "topology" in str(key).lower()
    ]
    if extra_topology_fields:
        fail(
            "{} 不得包含额外拓扑声明字段（只允许 topology）: {}".format(
                context, "、".join(extra_topology_fields)
            )
        )
    topology = comm.get("topology")
    if not isinstance(topology, str) or not topology.strip():
        fail("{} 缺少 communication.topology".format(context))
    transports = _string_list(
        comm.get("transport"), "{} 的 communication.transport".format(context)
    )
    if any(item not in COMM_TRANSPORTS for item in transports):
        fail("{} 的 communication.transport 包含不支持的值".format(context))
    world_size = comm.get("world_size")
    if isinstance(world_size, bool) or not isinstance(world_size, int) or world_size <= 0:
        fail("{} 的 communication.world_size 非法".format(context))
    return world_size, topology.strip().lower(), tuple(transports)


def _check_bytes_model(metrics, context, *, world_size=None):
    model = metrics.get("bytes_model")
    if not isinstance(model, dict):
        fail("{} 缺少 metrics.bytes_model；通信字节量必须声明推导模型".format(context))
    kind = model.get("kind")
    logical = metrics.get("logical_payload_bytes")
    remote = metrics.get("remote_bytes_per_rank")
    metric_world_size = metrics.get("world_size")
    if (
        isinstance(metric_world_size, bool)
        or not isinstance(metric_world_size, int)
        or metric_world_size <= 0
    ):
        metric_world_size = world_size
    if kind == "all_gather":
        if metric_world_size is None:
            fail("{} 的 bytes_model=all_gather 需要 world_size".format(context))
        expected = logical * (metric_world_size - 1)
    elif kind == "reduce_scatter":
        if metric_world_size is None:
            fail("{} 的 bytes_model=reduce_scatter 需要 world_size".format(context))
        expected = logical * (metric_world_size - 1) / metric_world_size
    elif kind == "custom":
        formula = model.get("formula")
        basis = model.get("basis")
        if not isinstance(formula, str) or not formula.strip():
            fail("{} 的 bytes_model.kind=custom 必须写 formula".format(context))
        if not isinstance(basis, str) or not basis.strip():
            fail("{} 的 bytes_model.kind=custom 必须写 basis".format(context))
        return
    else:
        fail(
            "{}.bytes_model.kind 必须为 all_gather / reduce_scatter / custom".format(
                context
            )
        )
    if not math.isclose(remote, expected, rel_tol=1e-6, abs_tol=1e-6):
        fail(
            "{} 的 metrics.remote_bytes_per_rank={} 与 bytes_model={} 推导值 {} 不一致".format(
                context, remote, kind, expected
            )
        )


def _check_result_metrics(
    metrics,
    context,
    *,
    transport=None,
    require_peak_source=False,
    world_size=None,
):
    if not isinstance(metrics, dict):
        fail("{} 缺少 communication.metrics".format(context))
    rank_max = metrics.get("rank_max_ms")
    if not isinstance(rank_max, dict):
        fail("{} 的 metrics.rank_max_ms 必须是含 mean_ms/p50_ms/p95_ms 的对象".format(context))
    mean_ms = _metric_number(rank_max, "mean_ms", context + ".rank_max_ms", positive=True)
    p50_ms = _metric_number(rank_max, "p50_ms", context + ".rank_max_ms", positive=True)
    p95_ms = _metric_number(rank_max, "p95_ms", context + ".rank_max_ms", positive=True)
    if p95_ms < p50_ms:
        fail(
            "{} 的 metrics.rank_max_ms.p95_ms({}) 不能小于 p50_ms({})".format(
                context, p95_ms, p50_ms
            )
        )
    _metric_number(metrics, "logical_payload_bytes", context, positive=True)
    remote_bytes = _metric_number(metrics, "remote_bytes_per_rank", context)
    effective = _metric_number(metrics, "effective_GBps", context)
    peak = _metric_number(metrics, "peak_GBps", context, positive=True)
    utilization = _metric_number(metrics, "utilization", context)
    expected_effective = remote_bytes / (mean_ms * 1e6)
    if not math.isclose(effective, expected_effective, rel_tol=0.01, abs_tol=1e-6):
        fail(
            "{} 的 metrics.effective_GBps={} 与 remote_bytes_per_rank/(rank_max_ms.mean_ms×1e6)"
            "={} 不一致".format(context, effective, expected_effective)
        )
    expected_utilization = effective / peak
    if not math.isclose(
        utilization, expected_utilization, rel_tol=0.01, abs_tol=1e-6
    ):
        fail(
            "{} 的 metrics.utilization={} 与 effective_GBps/peak_GBps={} 不一致".format(
                context, utilization, expected_utilization
            )
        )
    if utilization > 1.0:
        fail(
            "{} 的 metrics.utilization={} 超过 1.0，带宽利用率必须按 0..1 的比例记录".format(
                context, utilization
            )
        )
    peak_source = metrics.get("peak_source")
    if peak_source is None:
        if require_peak_source:
            fail(
                "{} 缺少 metrics.peak_source；通信利用率必须绑定具体 transport/link 的有效带宽分母".format(
                    context
                )
            )
    else:
        if not isinstance(peak_source, str) or not peak_source.strip():
            fail("{} 的 metrics.peak_source 必须是非空字符串".format(context))
        peak_lower = peak_source.lower()
        if "hbm" in peak_lower:
            fail(
                "{} 的 metrics.peak_source 不得使用 HBM 峰值作为通信利用率分母；"
                "必须按声明 transport 的实测链路/MTE 带宽给出".format(context)
            )
        metric_transport = str(
            metrics.get("transport") or transport or ""
        ).strip().lower()
        if metric_transport in ("mte", "udma", "rdma") and metric_transport not in peak_lower:
            fail(
                "{} 的 metrics.peak_source 必须明确包含 transport={} 的实测带宽口径".format(
                    context, metric_transport
                )
            )

    _check_bytes_model(metrics, context, world_size=world_size)


def _check_single_case_metrics_consistency(top_metrics, case_metrics, context):
    paths = (
        ("rank_max_ms", "mean_ms"),
        ("rank_max_ms", "p50_ms"),
        ("rank_max_ms", "p95_ms"),
    )
    for parent, key in paths:
        left = top_metrics[parent][key]
        right = case_metrics[parent][key]
        if not math.isclose(left, right, rel_tol=0.01, abs_tol=1e-6):
            fail(
                "{} 的顶层 metrics.{}.{} 与单 case metrics 不一致".format(
                    context, parent, key
                )
            )
    for key in (
        "logical_payload_bytes",
        "remote_bytes_per_rank",
        "effective_GBps",
        "peak_GBps",
        "utilization",
    ):
        if not math.isclose(
            top_metrics[key], case_metrics[key], rel_tol=0.01, abs_tol=1e-6
        ):
            fail(
                "{} 的顶层 metrics.{} 与单 case metrics 不一致".format(
                    context, key
                )
            )


def _check_metrics_consistency(left_metrics, right_metrics, context):
    for parent, key in (
        ("rank_max_ms", "mean_ms"),
        ("rank_max_ms", "p50_ms"),
        ("rank_max_ms", "p95_ms"),
    ):
        _close(
            left_metrics[parent][key],
            right_metrics[parent][key],
            "{}.metrics.{}.{}".format(context, parent, key),
            rel_tol=0.01,
            abs_tol=1e-6,
        )
    for key in (
        "logical_payload_bytes",
        "remote_bytes_per_rank",
        "effective_GBps",
        "peak_GBps",
        "utilization",
    ):
        _close(
            left_metrics[key],
            right_metrics[key],
            "{}.metrics.{}".format(context, key),
            rel_tol=0.01,
            abs_tol=1e-6,
        )


def _check_perf_series(
    series,
    context,
    *,
    world_size=None,
    require_samples=False,
    require_rank_times=False,
):
    if not isinstance(series, dict):
        fail("{} 必须是对象".format(context))
    _check_passed_tree(series, context)
    mean_ms = _finite_metric(
        series.get("mean_ms"), context + ".mean_ms", positive=True
    )
    samples = None
    all_ms = series.get("all_ms")
    if all_ms is None:
        if require_samples:
            fail("{} 缺少 all_ms，无法复算 mean/median/p50/p95/std 统计".format(context))
    else:
        if not isinstance(all_ms, list) or not all_ms:
            fail("{} 的 all_ms 必须是非空正数列表".format(context))
        samples = [
            _finite_metric(
                value,
                "{}.all_ms[{}]".format(context, index),
                positive=True,
            )
            for index, value in enumerate(all_ms)
        ]
        measured_mean = sum(samples) / len(samples)
        _close(mean_ms, measured_mean, context + ".mean_ms")
        measured = {
            "median_ms": _linear_percentile(samples, 0.5),
            "p50_ms": _linear_percentile(samples, 0.5),
            "p95_ms": _linear_percentile(samples, 0.95),
            "std_ms": math.sqrt(
                sum((value - measured_mean) ** 2 for value in samples) / len(samples)
            ),
            "min_ms": min(samples),
            "max_ms": max(samples),
        }
        for field, expected in measured.items():
            if field not in series:
                if require_samples:
                    fail("{} 缺少 {}，无法从 all_ms 复核".format(context, field))
                continue
            actual = _finite_metric(
                series.get(field),
                "{}.{}".format(context, field),
                positive=field != "std_ms",
                nonnegative=field == "std_ms",
            )
            _close(actual, expected, "{}.{}".format(context, field))
        if "median_ms" in series and "p50_ms" in series:
            _close(
                series["median_ms"],
                series["p50_ms"],
                context + ".median_ms/p50_ms",
            )
        if "p95_ms" in series and "p50_ms" in series:
            if series["p95_ms"] < series["p50_ms"]:
                fail(
                    "{} 的 p95_ms({}) 不能小于 p50_ms({})".format(
                        context, series["p95_ms"], series["p50_ms"]
                    )
                )

    rank_times = series.get("rank_times_ms")
    if rank_times is None:
        if require_rank_times:
            fail("{} 缺少 rank_times_ms，无法复核最慢 rank 与每轮耗时".format(context))
    else:
        if not isinstance(rank_times, list) or not rank_times:
            fail("{} 的 rank_times_ms 必须是非空列表".format(context))
        if samples is not None and len(rank_times) != len(samples):
            fail(
                "{} 的 rank_times_ms 轮数 {} 与 all_ms 轮数 {} 不一致".format(
                    context, len(rank_times), len(samples)
                )
            )
        for trial_index, trial in enumerate(rank_times):
            trial_context = "{}.rank_times_ms[{}]".format(context, trial_index)
            if not isinstance(trial, list) or not trial:
                fail("{} 必须是非空 rank 耗时列表".format(trial_context))
            if world_size is not None and len(trial) != world_size:
                fail(
                    "{} 的 rank 数 {} 与 world_size={} 不一致".format(
                        trial_context, len(trial), world_size
                    )
                )
            for rank_index, value in enumerate(trial):
                _finite_metric(
                    value,
                    "{}[{}]".format(trial_context, rank_index),
                    positive=True,
                )
        if samples is not None:
            trial_maxima = sorted(max(trial) for trial in rank_times)
            if len(trial_maxima) == len(samples) and not all(
                math.isclose(left, right, rel_tol=1e-6, abs_tol=1e-9)
                for left, right in zip(sorted(samples), trial_maxima)
            ):
                fail(
                    "{} 的 all_ms 与 rank_times_ms 每轮最慢 rank 不一致".format(
                        context
                    )
                )
    return mean_ms


def _check_perf_metrics_consistency(metrics, candidate, context):
    if not isinstance(metrics, dict) or not isinstance(candidate, dict):
        return
    rank_max = metrics.get("rank_max_ms")
    if not isinstance(rank_max, dict):
        return
    for metric_key, perf_key in (
        ("mean_ms", "mean_ms"),
        ("p50_ms", "p50_ms"),
        ("p95_ms", "p95_ms"),
    ):
        left = rank_max.get(metric_key)
        right = candidate.get(perf_key)
        if left is None or right is None:
            continue
        _close(
            left,
            right,
            "{}.rank_max_ms.{}".format(context, metric_key),
        )


def _check_workload_performance(workload, context, *, require=False):
    performance = workload.get("performance")
    if performance is None:
        if require:
            fail("{} 缺少 performance 结果".format(context))
        return None
    if not isinstance(performance, dict):
        fail("{} 的 performance 必须是对象".format(context))
    _check_passed_tree(performance, context)
    if str(performance.get("status") or "").lower() != "passed":
        fail("{} 的 performance.status 未 passed".format(context))
    world_size = workload.get("world_size")
    candidate = performance.get("candidate")
    reference = performance.get("reference")
    candidate_mean = _check_perf_series(
        candidate,
        context + ".performance.candidate",
        world_size=world_size,
        require_samples=True,
        require_rank_times=True,
    )
    reference_mean = _check_perf_series(
        reference,
        context + ".performance.reference",
        world_size=world_size,
        require_samples=True,
        require_rank_times=True,
    )
    candidate_samples = candidate.get("all_ms") if isinstance(candidate, dict) else None
    reference_samples = reference.get("all_ms") if isinstance(reference, dict) else None
    if isinstance(candidate_samples, list) and isinstance(reference_samples, list):
        if len(candidate_samples) != len(reference_samples):
            fail(
                "{} 的 candidate/reference 采样次数不一致: {} vs {}".format(
                    context, len(candidate_samples), len(reference_samples)
                )
            )
    speedup = _finite_metric(
        performance.get("speedup"),
        context + ".performance.speedup",
        positive=True,
    )
    _close(
        speedup,
        reference_mean / candidate_mean,
        context + ".performance.speedup",
    )
    order = performance.get("order")
    if order is not None and order not in ("candidate_first", "reference_first"):
        fail(
            "{} 的 performance.order 必须为 candidate_first 或 reference_first".format(
                context
            )
        )
    _check_perf_metrics_consistency(
        workload.get("metrics"),
        candidate,
        context,
    )
    if "device_ms" in candidate:
        device_ms = _finite_metric(
            candidate.get("device_ms"),
            context + ".performance.candidate.device_ms",
            positive=True,
        )
        if "host_gap_ms" in candidate:
            host_gap = _finite_metric(
                candidate.get("host_gap_ms"),
                context + ".performance.candidate.host_gap_ms",
            )
            _close(
                host_gap,
                candidate_mean - device_ms,
                context + ".performance.candidate.host_gap_ms",
            )
        if candidate_mean < device_ms * 0.5:
            fail(
                "{} 的 candidate.mean_ms={} 远小于 profiling device_ms={}，"
                "请核对计时与性能证据".format(context, candidate_mean, device_ms)
            )
    elif "host_gap_ms" in candidate:
        fail(
            "{} 缺少 performance.candidate.device_ms，不能只写 host_gap_ms".format(
                context
            )
        )
    return performance


def _check_environment(data, workloads, context, *, require=False):
    environment = data.get("environment")
    if environment is None:
        if require:
            fail("{} 缺少 environment（warmup/trials 等采样配置）".format(context))
        return
    if not isinstance(environment, dict):
        fail("{} 的 environment 必须是对象".format(context))
    trials = environment.get("trials")
    warmup = environment.get("warmup")
    if trials is None and not require:
        return
    trials = positive_int(trials, context + ".environment.trials")
    warmup = nonnegative_int(warmup, context + ".environment.warmup")
    if require and warmup < 5:
        fail(
            "{} 的 communication benchmark warmup={} 少于 5".format(
                context, warmup
            )
        )
    for index, workload in enumerate(workloads or []):
        if not isinstance(workload, dict):
            continue
        performance = workload.get("performance")
        if not isinstance(performance, dict):
            continue
        for side in ("candidate", "reference"):
            series = performance.get(side)
            if not isinstance(series, dict):
                continue
            all_ms = series.get("all_ms")
            rank_times = series.get("rank_times_ms")
            if not isinstance(all_ms, list) or len(all_ms) != trials:
                fail(
                    "{}.workloads[{}].performance.{}.all_ms 长度必须等于 "
                    "environment.trials={}".format(context, index, side, trials)
                )
            if not isinstance(rank_times, list) or len(rank_times) != trials:
                fail(
                    "{}.workloads[{}].performance.{}.rank_times_ms 长度必须等于 "
                    "environment.trials={}".format(context, index, side, trials)
                )


def _check_performance_summary(
    data,
    workloads,
    context,
    *,
    require=False,
    require_paired=False,
):
    performance = data.get("performance")
    if performance is None:
        if require:
            fail("{} 缺少顶层 performance 汇总".format(context))
        return None
    if not isinstance(performance, dict):
        fail("{} 的 performance 必须是对象".format(context))
    _check_passed_tree(performance, context)
    if str(performance.get("status") or "").lower() != "passed":
        fail("{} 的 performance.status 未 passed".format(context))
    candidate = performance.get("candidate")
    reference = performance.get("reference")
    candidate_mean = _check_perf_series(
        candidate,
        context + ".performance.candidate",
        require_samples=False,
        require_rank_times=False,
    )
    reference_mean = _check_perf_series(
        reference,
        context + ".performance.reference",
        require_samples=False,
        require_rank_times=False,
    )
    speedup = performance.get("speedup")
    if speedup is not None or require:
        speedup = _finite_metric(
            speedup,
            context + ".performance.speedup",
            positive=True,
        )
        _close(
            speedup,
            reference_mean / candidate_mean,
            context + ".performance.speedup",
        )
    if require:
        if not isinstance(workloads, list) or not workloads:
            fail("{} 缺少逐 workload 性能结果，不能只写顶层汇总".format(context))
        candidate_means = []
        reference_means = []
        for index, workload in enumerate(workloads):
            workload_context = "{}.workloads[{}]".format(context, index)
            perf = _check_workload_performance(
                workload, workload_context, require=True
            )
            candidate_means.append(float(perf["candidate"]["mean_ms"]))
            reference_means.append(float(perf["reference"]["mean_ms"]))
        _close(
            candidate_mean,
            sum(candidate_means) / len(candidate_means),
            context + ".performance.candidate.mean_ms",
        )
        _close(
            reference_mean,
            sum(reference_means) / len(reference_means),
            context + ".performance.reference.mean_ms",
        )
        _close(
            speedup,
            (
                sum(reference_means) / len(reference_means)
            )
            / (sum(candidate_means) / len(candidate_means)),
            context + ".performance.speedup",
        )
    if require_paired:
        selection = data.get("selection")
        if not isinstance(selection, dict) or selection.get("paired") is not True:
            fail("{} 的 selection.paired 必须为 true（通信性能必须逐 rank 配对计时）".format(
                context
            ))
    return performance


def _solution_kernel_names(ws):
    solution = load_json(ws / "solution.json")
    bundle, parsed = solution_source_bundle(ws, solution)
    names = set()
    for source in parsed.values():
        names.update(source.get("kernels") or [])
    if isinstance(solution.get("name"), str) and solution["name"].strip():
        names.add(solution["name"].strip())
    entry_path = str((solution.get("spec") or {}).get("entry_point") or "").split("::")[0]
    if entry_path:
        names.add(Path(entry_path).stem)
    return {name.lower() for name in names if name}


def _normalized_csv_header(name):
    return re.sub(r"[^0-9a-z]", "", str(name).lower())


def _parse_profiling_csv(path, context):
    if path.suffix.lower() != ".csv":
        fail("{} 必须是 .csv 文件: {}".format(context, path.name))
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if not reader.fieldnames:
                fail("{} 缺少 CSV 表头".format(context))
            rows = [row for row in reader if any(str(v or "").strip() for v in row.values())]
    except (OSError, UnicodeDecodeError, csv.Error) as exc:
        fail("{} 不是可解析的 CSV: {}".format(context, exc))
    if not rows:
        fail("{} 没有数据行".format(context))
    headers = {
        _normalized_csv_header(field): field
        for field in reader.fieldnames
        if field is not None
    }
    return headers, rows


def _find_csv_column(headers, *candidates):
    normalized = {_normalized_csv_header(candidate) for candidate in candidates}
    for key, original in headers.items():
        if key in normalized:
            return original
    return None


def _validate_profiling_csv(
    rank_row,
    world_size,
    context,
    ws,
    target_names,
):
    kernel_relative = rank_row.get("kernel_details_csv")
    kernel_path = safe_workspace_path(
        ws, kernel_relative, context + ".kernel_details_csv"
    )
    if not kernel_path.is_file():
        fail(
            "{}.kernel_details_csv 指向的 profiling 文件不存在: {}".format(
                context, kernel_relative
            )
        )
    headers, rows = _parse_profiling_csv(
        kernel_path, context + ".kernel_details_csv"
    )
    name_col = _find_csv_column(headers, "Name", "Kernel Name")
    duration_col = _find_csv_column(headers, "Duration(us)", "Duration (us)")
    step_col = _find_csv_column(headers, "Step Id", "Step", "StepId")
    if name_col is None or duration_col is None:
        fail(
            "{}.kernel_details_csv 缺少 Name/Kernel Name 或 Duration(us) 列".format(
                context
            )
        )
    columns_meta = rank_row.get("columns")
    if isinstance(columns_meta, dict):
        expected_columns = {
            "name": name_col,
            "duration": duration_col,
            "step": step_col,
        }
        for key, expected in expected_columns.items():
            if columns_meta.get(key) is not None and expected is not None:
                if str(columns_meta[key]).strip() != str(expected).strip():
                    fail(
                        "{}.columns.{}={} 与 CSV 实际列 {} 不一致".format(
                            context, key, columns_meta[key], expected
                        )
                    )

    groups = {}
    ordered_rows = []
    for index, row in enumerate(rows):
        name = str(row.get(name_col) or "").strip()
        duration_text = str(row.get(duration_col) or "").strip()
        if not name:
            fail(
                "{}.kernel_details_csv 第 {} 行缺少 kernel 名称".format(
                    context, index + 1
                )
            )
        try:
            duration_us = float(duration_text)
        except ValueError:
            fail(
                "{}.kernel_details_csv 第 {} 行 Duration(us) 非数值: {}".format(
                    context, index + 1, duration_text
                )
            )
        if not math.isfinite(duration_us) or duration_us <= 0:
            fail(
                "{}.kernel_details_csv 第 {} 行 Duration(us) 必须为正数".format(
                    context, index + 1
                )
            )
        step = str(row.get(step_col) or "").strip() if step_col else "0"
        parsed = {
            "name": name,
            "duration_us": duration_us,
            "step": step,
        }
        ordered_rows.append(parsed)
        groups.setdefault(step, []).append(parsed)

    target_names = {name.lower() for name in target_names}
    candidate_groups = []
    for step, group in groups.items():
        target_rows = [
            row
            for row in group
            if any(target in row["name"].lower() for target in target_names)
        ]
        if target_rows:
            candidate_groups.append((len(target_rows), len(group), step, group, target_rows))
    if not candidate_groups:
        fail(
            "{}.kernel_details_csv 未找到目标 kernel {}，实际名称 {}".format(
                context,
                sorted(target_names),
                sorted({row["name"] for row in ordered_rows})[:10],
            )
        )
    target_count, group_count, selected_step, group, target_rows = max(
        candidate_groups,
        key=lambda item: (item[0], item[1]),
    )
    profiled_rows = positive_int(
        rank_row.get("profiled_rows"), context + ".profiled_rows"
    )
    declared_target_rows = positive_int(
        rank_row.get("target_rows"), context + ".target_rows"
    )
    if group_count != profiled_rows:
        fail(
            "{}.profiled_rows={} 与 CSV 选中轮 {} 的实际任务数 {} 不一致".format(
                context, profiled_rows, selected_step, group_count
            )
        )
    if target_count != declared_target_rows:
        fail(
            "{}.target_rows={} 与 CSV 目标 kernel 行数 {} 不一致".format(
                context, declared_target_rows, target_count
            )
        )
    device_ms = sum(row["duration_us"] for row in group) / 1000.0
    target_ms = sum(row["duration_us"] for row in target_rows) / 1000.0
    recorded_device = _finite_metric(
        rank_row.get("device_ms"), context + ".device_ms", positive=True
    )
    recorded_target = _finite_metric(
        rank_row.get("target_kernel_ms"),
        context + ".target_kernel_ms",
        positive=True,
    )
    _close(
        recorded_device,
        device_ms,
        context + ".device_ms",
        rel_tol=0.01,
        abs_tol=1e-6,
    )
    _close(
        recorded_target,
        target_ms,
        context + ".target_kernel_ms",
        rel_tol=0.01,
        abs_tol=1e-6,
    )
    profile_names = rank_row.get("profile_names")
    if profile_names is not None:
        if not isinstance(profile_names, list) or any(
            not isinstance(item, str) or not item.strip() for item in profile_names
        ):
            fail("{}.profile_names 必须是非空字符串列表".format(context))
        if set(profile_names) != {row["name"] for row in group}:
            fail(
                "{}.profile_names 与 CSV 选中轮实际 kernel 名不一致".format(
                    context
                )
            )

    step_relative = rank_row.get("step_trace_time_csv")
    step_path = safe_workspace_path(
        ws, step_relative, context + ".step_trace_time_csv"
    )
    if not step_path.is_file():
        fail(
            "{}.step_trace_time_csv 指向的 profiling 文件不存在: {}".format(
                context, step_relative
            )
        )
    step_headers, step_rows = _parse_profiling_csv(
        step_path, context + ".step_trace_time_csv"
    )
    trace_step_col = _find_csv_column(step_headers, "Step", "Step Id", "StepId")
    if trace_step_col is None:
        fail("{}.step_trace_time_csv 缺少 Step 列".format(context))
    if step_col is not None and selected_step:
        trace_steps = {
            str(row.get(trace_step_col) or "").strip()
            for row in step_rows
        }
        if selected_step not in trace_steps:
            fail(
                "{}.step_trace_time_csv 缺少选中 Step Id={}".format(
                    context, selected_step
                )
            )


def _check_profiling_rank(rank_row, world_size, context, ws, target_names):
    if not isinstance(rank_row, dict):
        fail("{} 必须是对象".format(context))
    _check_status_fields(rank_row, context, require_status=True)
    device_ms = _finite_metric(
        rank_row.get("device_ms"), context + ".device_ms", positive=True
    )
    target_ms = _finite_metric(
        rank_row.get("target_kernel_ms"),
        context + ".target_kernel_ms",
        positive=True,
    )
    span_ms = _finite_metric(
        rank_row.get("span_ms"), context + ".span_ms", positive=True
    )
    if target_ms > device_ms * (1.0 + 1e-6) + 1e-12:
        fail(
            "{} 的 target_kernel_ms={} 大于 device_ms={}".format(
                context, target_ms, device_ms
            )
        )
    if device_ms > span_ms * (1.0 + 1e-6) + 1e-12:
        fail(
            "{} 的 device_ms={} 大于 span_ms={}".format(context, device_ms, span_ms)
        )
    _validate_profiling_csv(
        rank_row,
        world_size,
        context,
        ws,
        target_names,
    )
    return {
        "rank": rank_row.get("rank"),
        "device_ms": device_ms,
        "target_kernel_ms": target_ms,
        "span_ms": span_ms,
    }


def _check_profiling_case(case, world_size, context, ws, target_names):
    if not isinstance(case, dict):
        fail("{} 必须是对象".format(context))
    _check_status_fields(case, context, require_status=True)
    uuid = case.get("uuid")
    if not isinstance(uuid, str) or not uuid.strip():
        fail("{} 缺少 uuid".format(context))
    device_ms = _finite_metric(
        case.get("device_ms"), context + ".device_ms", positive=True
    )
    target_ms = _finite_metric(
        case.get("target_kernel_ms"),
        context + ".target_kernel_ms",
        positive=True,
    )
    span_ms = _finite_metric(
        case.get("span_ms"), context + ".span_ms", positive=True
    )
    if device_ms > span_ms * (1.0 + 1e-6) + 1e-12:
        fail(
            "{} 的 device_ms={} 大于 span_ms={}".format(context, device_ms, span_ms)
        )
    ranks = case.get("ranks")
    _check_rank_results(ranks, world_size, context)
    rank_values = [
        _check_profiling_rank(
            rank_row,
            world_size,
            "{} 的 rank {}".format(context, rank_row.get("rank")),
            ws,
            target_names,
        )
        for rank_row in ranks
    ]
    _close(
        device_ms,
        max(item["device_ms"] for item in rank_values),
        context + ".device_ms",
    )
    _close(
        target_ms,
        max(item["target_kernel_ms"] for item in rank_values),
        context + ".target_kernel_ms",
    )
    host_gap = case.get("host_gap_ms")
    if host_gap is not None:
        _finite_metric(host_gap, context + ".host_gap_ms")
    return {
        "uuid": uuid.strip(),
        "device_ms": device_ms,
        "target_kernel_ms": target_ms,
        "span_ms": span_ms,
        "host_gap_ms": host_gap,
        "status": case.get("status"),
    }


def _compare_profiling_summaries(reference, candidate, context):
    if not isinstance(candidate, dict):
        return
    if candidate.get("status") is not None and candidate.get("status") != "passed":
        fail("{} 的 profiling.status 未 passed".format(context))
    for field in (
        "device_ms",
        "target_kernel_ms",
        "span_ms",
        "host_gap_ms",
    ):
        if field not in candidate or candidate.get(field) is None:
            continue
        if reference.get(field) is None:
            continue
        _close(
            candidate.get(field),
            reference.get(field),
            "{}.{}".format(context, field),
        )
    if (
        candidate.get("uuid") is not None
        and str(candidate.get("uuid")).strip() != reference.get("uuid")
    ):
        fail("{} 的 uuid 与顶层 profiling case 不一致".format(context))


def _check_profiling(
    data,
    workloads,
    communication_cases,
    context,
    *,
    ws=None,
    require=False,
):
    profiling = data.get("profiling")
    if profiling is None:
        if require:
            if ws is None:
                fail("{} 缺少 profiling 结果".format(context))
            unavailable = data.get("profiling_unavailable")
            if not isinstance(unavailable, dict):
                fail(
                    "{} 缺少 profiling 结果；无法采到时必须提供 profiling_unavailable，"
                    "记录至少两次重采失败、原因和降级方案".format(context)
                )
            attempts = unavailable.get("attempts")
            if not isinstance(attempts, list) or len(attempts) < 2:
                fail(
                    "{} 的 profiling_unavailable.attempts 必须至少保留两次重采记录"
                    .format(context)
                )
            seen_attempts = set()
            for index, attempt in enumerate(attempts):
                attempt_context = "{}.profiling_unavailable.attempts[{}]".format(
                    context, index
                )
                if not isinstance(attempt, dict):
                    fail("{} 必须是对象".format(attempt_context))
                attempt_id = positive_int(
                    attempt.get("attempt"), attempt_context + ".attempt"
                )
                if attempt_id in seen_attempts:
                    fail(
                        "{} 的 attempt 编号重复: {}".format(context, attempt_id)
                    )
                seen_attempts.add(attempt_id)
                failure_exit_code = attempt.get("failure_exit_code")
                if (
                    isinstance(failure_exit_code, bool)
                    or not isinstance(failure_exit_code, int)
                    or failure_exit_code == 0
                ):
                    fail(
                        "{}.failure_exit_code 必须为非零整数（记录重采失败）".format(
                            attempt_context
                        )
                    )
                failure_reason = attempt.get("failure_reason")
                if not isinstance(failure_reason, str) or not failure_reason.strip():
                    fail(
                        "{}.failure_reason 必须写明失败原因".format(
                            attempt_context
                        )
                    )
                check_file_binding(
                    ws,
                    attempt.get("artifact"),
                    attempt_context + ".artifact",
                )
            for field in ("reason", "fallback"):
                value = unavailable.get(field)
                if not isinstance(value, str) or not value.strip():
                    fail(
                        "{} 的 profiling_unavailable.{} 必须是非空字符串".format(
                            context, field
                        )
                    )
            iterations_text = (
                (ws / "ITERATIONS.md").read_text(encoding="utf-8")
                if (ws / "ITERATIONS.md").is_file()
                else ""
            )
            if "profiling 不可用" not in iterations_text:
                fail(
                    "{} 缺少 profiling 结果；按流程重采仍不可用时，"
                    "必须在 ITERATIONS.md 明确写明 profiling 不可用及原因".format(context)
                )
        return None
    if not isinstance(profiling, dict):
        fail("{} 的 profiling 必须是对象".format(context))
    _check_status_fields(profiling, context, require_status=True)
    _check_passed_tree(profiling, context)
    cases = profiling.get("cases")
    if cases is None and not require:
        return profiling
    if not isinstance(cases, list) or not cases:
        fail("{} 的 profiling.cases 必须是非空列表".format(context))

    workload_groups = {}
    for index, workload in enumerate(workloads or []):
        if not isinstance(workload, dict):
            continue
        uuid = workload.get("uuid")
        if isinstance(uuid, str) and uuid.strip():
            workload_groups.setdefault(uuid.strip(), []).append((index, workload))
    profile_groups = {}
    target_names = _solution_kernel_names(ws) if ws is not None else set()
    for index, case in enumerate(cases):
        if not isinstance(case, dict):
            fail("{}.profiling.cases[{}] 必须是对象".format(context, index))
        uuid = case.get("uuid")
        if not isinstance(uuid, str) or not uuid.strip():
            fail("{}.profiling.cases[{}] 缺少 uuid".format(context, index))
        world_size = None
        matches = workload_groups.get(uuid.strip(), [])
        if matches:
            world_size = matches[0][1].get("world_size")
        if world_size is None:
            for comm_case in communication_cases or []:
                if (
                    isinstance(comm_case, dict)
                    and str(comm_case.get("uuid") or "").strip() == uuid.strip()
                ):
                    world_size = comm_case.get("world_size")
                    break
        if world_size is None:
            fail(
                "{}.profiling.cases[{}] 的 uuid={} 未对应任何 workload".format(
                    context, index, uuid
                )
            )
        summary = _check_profiling_case(
            case,
            world_size,
            "{}.profiling.cases[{}]".format(context, index),
            ws,
            target_names,
        )
        profile_groups.setdefault(uuid.strip(), []).append(summary)

    if workloads:
        if set(profile_groups) != set(workload_groups):
            missing = sorted(set(workload_groups) - set(profile_groups))
            extra = sorted(set(profile_groups) - set(workload_groups))
            fail(
                "{} 的 profiling.cases 未精确覆盖 workload（缺少 {}，多余 {}）".format(
                    context, missing, extra
                )
            )
        for uuid, workload_rows in workload_groups.items():
            profile_rows = profile_groups.get(uuid, [])
            if len(profile_rows) != len(workload_rows):
                fail(
                    "{} 中 uuid={} 的 profiling case 数 {} 与 workload 数 {} 不一致".format(
                        context, uuid, len(profile_rows), len(workload_rows)
                    )
                )
            for (_, workload), summary in zip(workload_rows, profile_rows):
                perf = (
                    workload.get("performance")
                    if isinstance(workload.get("performance"), dict)
                    else {}
                )
                candidate = perf.get("candidate")
                if isinstance(candidate, dict):
                    if candidate.get("device_ms") is not None:
                        _close(
                            candidate["device_ms"],
                            summary["device_ms"],
                            "{} 的 workload candidate.device_ms".format(context),
                        )
                    if (
                        candidate.get("host_gap_ms") is not None
                        and summary.get("host_gap_ms") is not None
                    ):
                        _close(
                            candidate["host_gap_ms"],
                            summary["host_gap_ms"],
                            "{} 的 workload candidate.host_gap_ms".format(context),
                        )
                if isinstance(workload.get("profiling"), dict):
                    _check_profiling_case(
                        workload["profiling"],
                        workload.get("world_size"),
                        "{} 的 workload profiling".format(context),
                        ws,
                        target_names,
                    )
                _compare_profiling_summaries(
                    summary,
                    workload.get("profiling"),
                    "{} 的 workload profiling".format(context),
                )
    for comm_case in communication_cases or []:
        if not isinstance(comm_case, dict):
            continue
        uuid = str(comm_case.get("uuid") or "").strip()
        if uuid not in profile_groups or not profile_groups[uuid]:
            continue
        summary = profile_groups[uuid][0]
        if isinstance(comm_case.get("profiling"), dict):
            _check_profiling_case(
                comm_case["profiling"],
                comm_case.get("world_size"),
                "{} 的 communication case profiling".format(context),
                ws,
                target_names,
            )
        _compare_profiling_summaries(
            summary,
            comm_case.get("profiling"),
            "{} 的 communication case profiling".format(context),
        )
    return profiling


def _container_end2end_ms(container):
    performance = container.get("performance") if isinstance(container, dict) else None
    candidate = performance.get("candidate") if isinstance(performance, dict) else None
    if isinstance(candidate, dict) and candidate.get("mean_ms") is not None:
        return _finite_metric(
            candidate.get("mean_ms"),
            "performance.candidate.mean_ms",
            positive=True,
        )
    return None


def _check_host_attribution(
    data,
    workloads,
    context,
    *,
    require_when_triggered=False,
):
    phase_groups = (
        ("SHMEM/窗口", ("shmem", "window", "窗口", "symm", "symmetric")),
        ("分配/初始化", ("alloc", "output", "scratch", "fill", "分配", "初始化")),
        ("TLA/DLPack", ("tla", "dlpack", "wrap", "包装")),
        ("synchronize", ("synchron", "同步")),
        ("barrier", ("barrier", "栅栏")),
        ("launch/enqueue", ("launch", "enqueue", "下发")),
        ("返回等待", ("wait", "return", "completion", "等待", "返回", "完成")),
    )
    top_attribution = data.get("host_attribution")
    top_end2end = _container_end2end_ms(data)
    top_measured = (
        isinstance(top_attribution, dict)
        and top_attribution.get("mode") == "measured"
    )

    def validate_attribution(attribution, end2end_ms, item_context):
        if not isinstance(attribution, dict):
            fail("{} 的 host_attribution 必须是对象".format(item_context))
        components = attribution.get("components")
        if not isinstance(components, list) or not components:
            fail("{} 的 host_attribution.components 必须是非空列表".format(item_context))
        has_measurements = any(
            isinstance(component, dict) and "measured_ms" in component
            for component in components
        )
        if has_measurements and attribution.get("mode") != "measured":
            fail(
                "{} 的 components 含 measured_ms 时 host_attribution.mode 必须为 measured".format(
                    item_context
                )
            )
        mode = attribution.get("mode")
        if mode not in (None, "static", "measured"):
            fail("{} 的 host_attribution.mode 必须为 static 或 measured".format(item_context))
        if mode != "measured":
            return
        if end2end_ms is None or end2end_ms <= 0:
            fail("{} 缺少可用于核验占比的 end2end_ms".format(item_context))
        recorded_end2end = attribution.get("end2end_ms")
        if recorded_end2end is not None:
            recorded_end2end = _finite_metric(
                recorded_end2end,
                item_context + ".host_attribution.end2end_ms",
                positive=True,
            )
            _close(
                recorded_end2end,
                end2end_ms,
                item_context + ".host_attribution.end2end_ms",
            )
        names = []
        method_families = set()
        for index, component in enumerate(components):
            component_context = "{}.host_attribution.components[{}]".format(
                item_context, index
            )
            if not isinstance(component, dict):
                fail("{} 必须是对象".format(component_context))
            name = component.get("name")
            if not isinstance(name, str) or not name.strip():
                fail("{}.name 必须是非空字符串".format(component_context))
            names.append(name.lower())
            classification = component.get("classification")
            if not isinstance(classification, str) or not classification.strip():
                fail(
                    "{}.classification 必须为非空字符串".format(component_context)
                )
            measured_ms = _finite_metric(
                component.get("measured_ms"),
                component_context + ".measured_ms",
                nonnegative=True,
            )
            method = component.get("method")
            if not isinstance(method, str) or not method.strip():
                fail(
                    "{}.method 必须写明 perf_counter_ns / ablation 等测量方法".format(
                        component_context
                    )
                )
            method_text = method.lower()
            if any(
                token in method_text
                for token in ("perf_counter", "counter_ns", "分段", "segment")
            ):
                method_families.add("timing")
            if any(
                token in method_text for token in ("ablation", "消融", "toggle")
            ):
                method_families.add("ablation")
            share = _finite_metric(
                component.get("share_of_end2end"),
                component_context + ".share_of_end2end",
                nonnegative=True,
            )
            if share > 1.0:
                fail(
                    "{}.share_of_end2end 必须在 0..1 内".format(component_context)
                )
            expected_share = measured_ms / end2end_ms
            _close(
                share,
                expected_share,
                component_context + ".share_of_end2end",
                rel_tol=0.02,
                abs_tol=0.002,
            )
        missing_phases = [
            label
            for label, tokens in phase_groups
            if not any(any(token in name for token in tokens) for name in names)
        ]
        if missing_phases:
            fail(
                "{} 的 host_attribution 未覆盖关键路径: {}".format(
                    item_context, "、".join(missing_phases)
                )
            )
        if {"timing", "ablation"} <= method_families:
            method_note = attribution.get("method_note")
            if not isinstance(method_note, str) or not method_note.strip():
                fail(
                    "{} 的 components 混用分段计时与消融，必须在 "
                    "host_attribution.method_note 注明哪些组件使用哪种方法、混用原因，"
                    "以及两种口径不可直接相加/互作总和".format(item_context)
                )

    if top_attribution is not None:
        validate_attribution(top_attribution, top_end2end, context)

    for index, workload in enumerate(workloads or []):
        if not isinstance(workload, dict):
            continue
        workload_context = "{}.workloads[{}]".format(context, index)
        workload_end2end = _container_end2end_ms(workload)
        performance = (
            workload.get("performance")
            if isinstance(workload.get("performance"), dict)
            else {}
        )
        candidate = (
            performance.get("candidate")
            if isinstance(performance.get("candidate"), dict)
            else {}
        )
        device_ms = candidate.get("device_ms")
        trigger = False
        if workload_end2end is not None and device_ms is not None:
            device_value = _finite_metric(
                device_ms,
                workload_context + ".performance.candidate.device_ms",
                positive=True,
            )
            host_gap = workload_end2end - device_value
            trigger = (
                device_value / workload_end2end < 0.5
                or host_gap / workload_end2end > 0.05
            )
        attribution = workload.get("host_attribution")
        if attribution is not None:
            validate_attribution(
                attribution,
                workload_end2end,
                workload_context,
            )
        if require_when_triggered and trigger and attribution is None:
            if not (top_measured and top_end2end is not None):
                fail(
                    "{} 触发 Host 关键路径阈值，但缺少 host_attribution.mode=measured 实测拆分".format(
                        workload_context
                    )
                )
        if (
            require_when_triggered
            and trigger
            and attribution is not None
            and attribution.get("mode") != "measured"
        ):
            fail(
                "{} 触发 Host 关键路径阈值，host_attribution 必须为 mode=measured".format(
                    workload_context
                )
            )


def _check_stress_entry(stress, world_size, context, ws, *, require=False):
    if stress is None:
        if require:
            fail("{} 缺少 100 次连续稳定性压力证据".format(context))
        return
    if not isinstance(stress, dict):
        fail("{} 必须是对象".format(context))
    _check_status_fields(stress, context, require_status=True)
    expected_true = (
        "random_rank_delay",
        "shape_switch",
        "symmetric_window_switch",
        "sentinel_passed",
        "overwrite_check_passed",
        "oob_check_passed",
    )
    calls = positive_int(stress.get("calls"), context + ".calls")
    if calls < 100:
        fail(
            "{} 的 calls={} 少于 100；通信连续稳定性至少执行 100 次".format(
                context, calls
            )
        )
    if stress.get("inter_call_barrier") is not False:
        fail(
            "{} 的 inter_call_barrier 必须为 false（runner 不得额外插入轮间 barrier）".format(
                context
            )
        )
    for field in expected_true:
        if stress.get(field) is not True:
            fail("{}.{} 必须为 true".format(context, field))

    records = stress.get("records")
    if records is None:
        execution = stress.get("execution")
        if not isinstance(execution, dict):
            fail(
                "{} 缺少 execution 文件绑定或内联 records，不能只写计数与布尔标志".format(
                    context
                )
            )
        _, execution_file, _ = check_file_binding(
            ws, execution, context + ".execution"
        )
        execution_data = load_json(execution_file)
        if not isinstance(execution_data, dict):
            fail("{}.execution 顶层必须是对象".format(context))
        _check_status_fields(
            execution_data,
            context + ".execution",
            require_status=True,
        )
        if positive_int(
            execution_data.get("calls"),
            context + ".execution.calls",
        ) != calls:
            fail(
                "{}.execution.calls 必须与 stress.calls={} 一致".format(
                    context, calls
                )
            )
        records = execution_data.get("records")
    if not isinstance(records, list) or len(records) != calls:
        fail(
            "{} 的逐次执行记录数 {} 必须等于 calls={}".format(
                context, len(records) if isinstance(records, list) else "非列表", calls
            )
        )

    mechanisms = stress.get("mechanisms")
    if not isinstance(mechanisms, list) or not mechanisms:
        fail(
            "{} 缺少 mechanisms 列表；必须声明并实际覆盖标准/快速路径、槽位与回绕等路径".format(
                context
            )
        )
    normalized_mechanisms = []
    for item in mechanisms:
        if not isinstance(item, str) or not item.strip():
            fail("{} 的 mechanisms 只能包含非空机制名".format(context))
        token = normalize_identifier(item)
        if token not in COMM_COVERAGE_MECHANISMS:
            fail(
                "{} 的 mechanisms 包含未知项 {}（允许 {}）".format(
                    context, token, " / ".join(COMM_COVERAGE_MECHANISMS)
                )
            )
        if token not in normalized_mechanisms:
            normalized_mechanisms.append(token)
    design_mechanisms = None
    if ws is not None and (ws / "DESIGN.md").is_file():
        design_mechanisms = _design_mechanisms(
            (ws / "DESIGN.md").read_text(encoding="utf-8")
        )
    if design_mechanisms is not None:
        missing = sorted(set(design_mechanisms) - set(normalized_mechanisms))
        if missing:
            fail(
                "{} 的 mechanisms 未覆盖 DESIGN 声明的通信覆盖机制: {}".format(
                    context, missing
                )
            )

    optional_flags = (
        ("fast_path", "fast_path"),
        ("second_slot", "second_slot"),
        ("window_rebuild", "window_rebuild"),
        ("exception_recovery", "exception_recovery"),
    )
    for mechanism, field in optional_flags:
        if not isinstance(stress.get(field), bool):
            fail("{}.{} 必须为布尔值".format(context, field))
        if design_mechanisms is not None:
            if mechanism in design_mechanisms and stress.get(field) is not True:
                fail(
                    "{}.{} 必须为 true（DESIGN 已声明 {}）".format(
                        context, field, mechanism
                    )
                )
            if mechanism not in design_mechanisms and stress.get(field) is True:
                fail(
                    "{} 声明了 {}，但 DESIGN 通信覆盖机制未登记；必须先补设计再证明".format(
                        context, mechanism
                    )
                )

    seen_calls = set()
    seen_shapes = set()
    seen_windows = set()
    seen_paths = set()
    seen_delays = set()
    flags = {
        "second_slot": False,
        "wrap": False,
        "window_rebuild": False,
        "exception_recovery": False,
    }
    for index, record in enumerate(records):
        record_context = "{}.records[{}]".format(context, index)
        if not isinstance(record, dict):
            fail("{} 必须是对象".format(record_context))
        _check_status_fields(record, record_context, require_status=True)
        call_id = nonnegative_int(record.get("call"), record_context + ".call")
        if call_id in seen_calls:
            fail("{} 存在重复 call 编号: {}".format(context, call_id))
        seen_calls.add(call_id)
        _check_rank_results(
            record.get("ranks"),
            world_size,
            record_context,
        )
        for rank_index, rank_row in enumerate(record.get("ranks") or []):
            rank_context = "{}.ranks[{}]".format(record_context, rank_index)
            if not isinstance(rank_row, dict):
                fail("{} 必须是对象".format(rank_context))
            for field in (
                "meta_ok",
                "meta_bounds_ok",
                "sentinel_ok",
                "overwrite_ok",
                "route_counts_ok",
                "count_ok",
            ):
                if rank_row.get(field) is not True:
                    fail("{}.{} 必须为 true".format(rank_context, field))
            rank_bad = nonnegative_int(
                rank_row.get("bad_elements"), rank_context + ".bad_elements"
            )
            if rank_bad != 0:
                fail("{}.bad_elements 必须为 0".format(rank_context))
            matched = _finite_metric(
                rank_row.get("matched_ratio"),
                rank_context + ".matched_ratio",
                nonnegative=True,
            )
            if matched > 1.0:
                fail("{}.matched_ratio 必须在 0..1 内".format(rank_context))
            rank_sync = nonnegative_int(
                rank_row.get("rank_sync_count"),
                rank_context + ".rank_sync_count",
            )
            expected_count = nonnegative_int(
                rank_row.get("expected_count"),
                rank_context + ".expected_count",
            )
            if rank_sync != expected_count:
                fail(
                    "{}.rank_sync_count={} 与 expected_count={} 不一致".format(
                        rank_context, rank_sync, expected_count
                    )
                )
        path = record.get("path")
        if not isinstance(path, str) or path.strip().lower() not in (
            "standard",
            "fast",
        ):
            fail(
                "{}.path 必须为 standard 或 fast（逐次记录实际命中的路径）".format(
                    record_context
                )
            )
        seen_paths.add(path.strip().lower())
        shape = record.get("shape")
        if not isinstance(shape, str) or not shape.strip():
            fail("{}.shape 必须记录本次调用实际使用的 shape".format(record_context))
        seen_shapes.add(shape.strip().lower())
        window = record.get("window")
        if not isinstance(window, str) or not window.strip():
            fail("{}.window 必须记录本次调用实际使用的窗口/槽位".format(record_context))
        seen_windows.add(window.strip().lower())
        delay_rank = nonnegative_int(
            record.get("delay_rank"), record_context + ".delay_rank"
        )
        seen_delays.add(delay_rank)
        for field in STRESS_REQUIRED_RECORD_BOOLEANS:
            if record.get(field) is not True:
                fail("{}.{} 必须为 true".format(record_context, field))
        if record.get("inter_call_barrier") is not False:
            fail(
                "{}.inter_call_barrier 必须为 false（逐次记录不得插入额外轮间 barrier）".format(
                    record_context
                )
            )
        for field in flags:
            value = record.get(field)
            if not isinstance(value, bool):
                fail("{}.{} 必须为布尔值".format(record_context, field))
            if value:
                flags[field] = True
    if seen_calls != set(range(calls)):
        fail(
            "{} 的 call 编号应完整覆盖 0..{}".format(context, calls - 1)
        )

    declared = set(normalized_mechanisms)
    if "standard_path" in declared and "standard" not in seen_paths:
        fail("{} 声明了 standard_path，但逐次记录未出现 standard 路径".format(context))
    if "fast_path" in declared and "fast" not in seen_paths:
        fail("{} 声明了 fast_path，但逐次记录未出现 fast 路径".format(context))
    if "shape_switch" in declared and len(seen_shapes) < 2:
        fail(
            "{} 声明了 shape_switch，但 {} 条记录只出现 {} 种 shape".format(
                context, calls, len(seen_shapes)
            )
        )
    if "window_switch" in declared and len(seen_windows) < 2:
        fail(
            "{} 声明了 window_switch，但 {} 条记录只出现 {} 种窗口".format(
                context, calls, len(seen_windows)
            )
        )
    if "second_slot" in declared and not flags["second_slot"]:
        fail("{} 声明了 second_slot，但逐次记录没有任何一轮命中第二槽".format(context))
    if "wrap" in declared and not flags["wrap"]:
        fail("{} 声明了 wrap，但逐次记录没有任何一轮发生回绕".format(context))
    if "slow_rank" in declared and not any(value > 0 for value in seen_delays):
        fail("{} 声明了 slow_rank，但逐次记录没有出现延迟 Rank".format(context))
    if "window_rebuild" in declared and not flags["window_rebuild"]:
        fail("{} 声明了 window_rebuild，但逐次记录没有窗口重建".format(context))
    if "exception_recovery" in declared and not flags["exception_recovery"]:
        fail("{} 声明了 exception_recovery，但逐次记录没有异常恢复".format(context))


def _check_stress_evidence(
    data,
    comm,
    cases,
    context,
    *,
    ws=None,
    require=False,
):
    top_stress = data.get("stress")
    if top_stress is None:
        top_stress = comm.get("stress")
    if top_stress is not None:
        if ws is None:
            fail("{} 缺少工作区上下文，无法校验 stress execution".format(context))
        _check_stress_entry(
            top_stress,
            comm.get("world_size"),
            context + ".stress",
            ws,
            require=require and cases is None,
        )
    if cases is not None:
        for index, case in enumerate(cases):
            if not isinstance(case, dict):
                continue
            case_stress = case.get("stress")
            _check_stress_entry(
                case_stress,
                case.get("world_size"),
                "{}.cases[{}].stress".format(context, index),
                ws,
                require=require,
            )
    elif require and top_stress is None:
        fail("{} 缺少通信连续稳定性 stress 证据".format(context))


DTYPE_ALIASES = {
    "bf16": "bf16",
    "bfloat16": "bf16",
    "fp16": "fp16",
    "float16": "fp16",
    "half": "fp16",
    "fp32": "fp32",
    "float32": "fp32",
    "float": "fp32",
    "fp64": "fp64",
    "float64": "fp64",
    "double": "fp64",
    "int8": "int8",
    "int16": "int16",
    "int32": "int32",
    "int64": "int64",
    "bool": "bool",
}


def _normalize_dtype_tokens(value):
    text = str(value or "").lower()
    tokens = re.findall(r"[a-z][a-z0-9]*", text)
    normalized = set()
    for token in tokens:
        if token in DTYPE_ALIASES:
            normalized.add(DTYPE_ALIASES[token])
    return normalized


def _device_digits(value):
    return tuple(sorted({int(item) for item in re.findall(r"\d+", str(value or ""))}))


PRECISION_KEYS = ("partial_dtype", "communication_dtype", "reduction_dtype")


def _normalized_precision_value(value, context):
    if not isinstance(value, str) or not value.strip():
        fail("{} 必须是非空字符串".format(context))
    normalized = _normalize_dtype_tokens(value)
    if len(normalized) == 1:
        return next(iter(normalized))
    text = value.strip().lower()
    if text in ("none", "n/a", "not_applicable"):
        return text
    fail("{}={} 无法识别为精度路径".format(context, value))


def _precision_values(container, context, *, require=False):
    precision = container.get("precision_path") if isinstance(container, dict) else None
    if precision is not None and not isinstance(precision, dict):
        fail("{} 的 precision_path 必须是对象".format(context))
    values = {}
    for key in PRECISION_KEYS:
        raw = None
        if isinstance(precision, dict) and key in precision:
            raw = precision[key]
        if isinstance(container, dict) and container.get(key) is not None:
            flat = container[key]
            if raw is not None:
                left = _normalized_precision_value(
                    raw, "{}.precision_path.{}".format(context, key)
                )
                right = _normalized_precision_value(
                    flat, "{}.{}".format(context, key)
                )
                if left != right:
                    fail(
                        "{} 的 precision_path.{} 与平铺字段 {} 冲突".format(
                            context, key, key
                        )
                    )
            raw = flat
        if raw is None:
            if require:
                fail(
                    "{} 缺少 {}；direct 基线必须声明中间精度契约".format(
                        context, key
                    )
                )
            continue
        values[key] = _normalized_precision_value(
            raw, "{}.{}".format(context, key)
        )
    return values


def _baseline_config_values(baseline, item_context):
    world_size = baseline.get("world_size")
    if isinstance(world_size, bool) or not isinstance(world_size, int) or world_size <= 0:
        fail("{}.world_size 必须是正整数，direct 基线必须写明公平对标配置".format(item_context))
    topology = baseline.get("topology")
    transport = baseline.get("transport")
    if not isinstance(topology, str) or not topology.strip():
        fail("{}.topology 必须写明公平对标配置".format(item_context))
    if not isinstance(transport, str) or not transport.strip():
        fail("{}.transport 必须写明公平对标配置".format(item_context))
    return (
        world_size,
        topology.strip().lower(),
        transport.strip().lower(),
    )


def _has_full_performance(performance):
    candidate = performance.get("candidate")
    reference = performance.get("reference")
    return (
        isinstance(candidate, dict)
        and isinstance(reference, dict)
        and isinstance(candidate.get("all_ms"), list)
        and bool(candidate.get("all_ms"))
        and isinstance(reference.get("all_ms"), list)
        and bool(reference.get("all_ms"))
        and isinstance(candidate.get("rank_times_ms"), list)
        and bool(candidate.get("rank_times_ms"))
        and isinstance(reference.get("rank_times_ms"), list)
        and bool(reference.get("rank_times_ms"))
    )


def _check_baseline_result_data(
    result_data,
    baseline,
    item_context,
    *,
    require_performance,
    world_size,
    trials,
):
    if not isinstance(result_data, dict) or not result_data:
        fail("{}.result_path 结果 JSON 必须是非空对象".format(item_context))
    if str(result_data.get("status") or "").strip().lower() != "passed":
        fail("{}.result_path 的 status 必须显式为 passed".format(item_context))
    _check_passed_tree(result_data, item_context + ".result_path")
    source_sha = str(baseline.get("source_sha256") or "").lower()
    if re.fullmatch(r"[0-9a-f]{64}", source_sha):
        solution = result_data.get("solution")
        if isinstance(solution, dict):
            result_sha = str(solution.get("source_sha256") or "").lower()
            if result_sha and result_sha != source_sha:
                fail(
                    "{}.result_path.solution.source_sha256={} 与 baseline.source_sha256 不一致".format(
                        item_context, result_sha
                    )
                )
    if not require_performance:
        return

    performance_objects = []
    top_performance = result_data.get("performance")
    if isinstance(top_performance, dict) and _has_full_performance(top_performance):
        performance_objects.append(("performance", top_performance))
    workloads = result_data.get("workloads")
    if isinstance(workloads, list):
        for index, workload in enumerate(workloads):
            if not isinstance(workload, dict):
                continue
            performance = workload.get("performance")
            if isinstance(performance, dict) and _has_full_performance(performance):
                performance_objects.append(
                    ("workloads[{}].performance".format(index), performance)
                )
    if not performance_objects:
        fail(
            "{}.result_path 缺少可复算的 performance.candidate/reference 采样"
            "（需 mean_ms、all_ms 与 rank_times_ms）".format(item_context)
        )

    for label, performance in performance_objects:
        performance_context = "{}.result_path.{}".format(item_context, label)
        candidate = performance.get("candidate")
        reference = performance.get("reference")
        if not isinstance(candidate, dict) or not isinstance(reference, dict):
            fail("{} 必须包含 candidate/reference 性能对象".format(performance_context))
        candidate_mean = _check_perf_series(
            candidate,
            performance_context + ".candidate",
            world_size=world_size,
            require_samples=True,
            require_rank_times=True,
        )
        reference_mean = _check_perf_series(
            reference,
            performance_context + ".reference",
            world_size=world_size,
            require_samples=True,
            require_rank_times=True,
        )
        candidate_samples = candidate.get("all_ms")
        reference_samples = reference.get("all_ms")
        if (
            isinstance(candidate_samples, list)
            and isinstance(reference_samples, list)
            and len(candidate_samples) != len(reference_samples)
        ):
            fail(
                "{} 的 candidate/reference 采样次数不一致: {} vs {}".format(
                    performance_context,
                    len(candidate_samples),
                    len(reference_samples),
                )
            )
        if trials is not None:
            for label_name, series in (
                ("candidate", candidate),
                ("reference", reference),
            ):
                samples = series.get("all_ms")
                if not isinstance(samples, list) or len(samples) != trials:
                    fail(
                        "{} 的 {}.all_ms 样本数必须等于 trials={}".format(
                            performance_context, label_name, trials
                        )
                    )
        if "speedup" in performance:
            reported_speedup = _finite_metric(
                performance.get("speedup"),
                performance_context + ".speedup",
                positive=True,
            )
            _close(
                reported_speedup,
                reference_mean / candidate_mean,
                performance_context + ".speedup",
            )


def _check_baseline_fairness(data, baseline, item_context, ws, *, configs=None):
    definition = load_json(ws / "definition.json")
    inputs = definition.get("inputs") or {}
    outputs = definition.get("outputs") or {}
    input_dtype_sets = [
        normalized
        for normalized in (
            _normalize_dtype_tokens(item.get("dtype"))
            for item in inputs.values()
            if isinstance(item, dict)
        )
        if normalized and not normalized <= {"int32", "int64", "bool"}
    ]
    if not input_dtype_sets:
        input_dtype_sets = [
            normalized
            for normalized in (
                _normalize_dtype_tokens(item.get("dtype"))
                for item in inputs.values()
                if isinstance(item, dict)
            )
            if normalized
        ]
    input_dtypes = (
        set().union(*input_dtype_sets) if input_dtype_sets else set()
    )
    output_dtypes = set().union(
        *(
            _normalize_dtype_tokens(item.get("dtype"))
            for item in outputs.values()
            if isinstance(item, dict)
        )
    ) if outputs else set()

    baseline_inputs = _normalize_dtype_tokens(baseline.get("input_dtype"))
    if input_dtypes and baseline_inputs != input_dtypes:
        fail(
            "{}.input_dtype={} 与实际 definition 输入 dtype {} 不一致；"
            "不得标记 comparison_kind=direct".format(
                item_context, baseline.get("input_dtype"), sorted(input_dtypes)
            )
        )
    baseline_outputs = _normalize_dtype_tokens(baseline.get("output_dtype"))
    if output_dtypes and baseline_outputs != output_dtypes:
        fail(
            "{}.output_dtype={} 与实际 definition 输出 dtype {} 不一致；"
            "不得标记 comparison_kind=direct".format(
                item_context, baseline.get("output_dtype"), sorted(output_dtypes)
            )
        )
    baseline_accum = _normalize_dtype_tokens(baseline.get("accumulation_dtype"))
    reference_text = str(definition.get("reference") or "")
    reference_lower = reference_text.lower()
    if (
        ("matmul" in reference_lower or "@" in reference_lower)
        and ("torch.float32" in reference_lower or ".float()" in reference_lower)
        and baseline_accum
        and baseline_accum != {"fp32"}
    ):
        fail(
            "{}.accumulation_dtype={} 与实际 reference 的 fp32 累加口径不一致；"
            "不得标记 comparison_kind=direct".format(
                item_context, baseline.get("accumulation_dtype")
            )
        )

    timing_scope = str(baseline.get("timing_scope") or "").lower()
    if (
        not any(token in timing_scope for token in ("run", "full", "end2end"))
        or any(token in timing_scope for token in ("prealloc", "launch-only", "launch only"))
    ):
        fail(
            "{}.timing_scope={} 与工作流完整 run() 计时范围不同；"
            "必须标记 comparison_kind=cross_config_reference".format(
                item_context, baseline.get("timing_scope")
            )
        )

    environment = data.get("environment") or {}
    actual_device = (
        environment.get("visible_devices")
        if isinstance(environment, dict) and environment.get("visible_devices") is not None
        else environment.get("device") if isinstance(environment, dict) else None
    )
    if actual_device is not None and baseline.get("device") is not None:
        actual_digits = _device_digits(actual_device)
        baseline_digits = _device_digits(baseline.get("device"))
        if (actual_digits or baseline_digits) and actual_digits != baseline_digits:
            fail(
                "{}.device={} 与实际评测设备 {} 不一致；"
                "不得标记 comparison_kind=direct".format(
                    item_context, baseline.get("device"), actual_device
                )
            )

    design_text = (
        (ws / "DESIGN.md").read_text(encoding="utf-8")
        if (ws / "DESIGN.md").is_file()
        else ""
    )
    design_lower = design_text.lower()
    algorithm = str(baseline.get("algorithm") or "").lower()
    actual_shallow = any(
        token in design_lower
        for token in (
            "全同步浅融合",
            "粗粒度浅融合",
            "不做计算与通信重叠",
            "整段 matmul 完成后",
        )
    ) and not any(
        token in design_lower
        for token in ("采用流水重叠", "计算通信流水重叠", "计算与通信流水重叠")
    )
    baseline_overlap = any(
        token in algorithm for token in ("overlap", "pipeline", "流水")
    )
    baseline_shallow = any(
        token in algorithm
        for token in ("shallow", "full_sync", "full-sync", "全同步", "浅融合")
    )
    if actual_shallow and baseline_overlap and not baseline_shallow:
        fail(
            "{}.algorithm={} 与 DESIGN 的全同步浅融合算法不一致；"
            "不得标记 comparison_kind=direct".format(
                item_context, baseline.get("algorithm")
            )
        )
    if isinstance(environment, dict):
        for field in ("warmup", "trials"):
            if baseline.get(field) is not None and environment.get(field) is not None:
                if baseline.get(field) != environment.get(field):
                    fail(
                        "{}.{}={} 与 benchmark environment.{}={} 不一致；"
                        "不得标记 comparison_kind=direct".format(
                            item_context,
                            field,
                            baseline.get(field),
                            field,
                            environment.get(field),
                        )
                    )

    for field in ("warmup", "trials"):
        if baseline.get(field) is None:
            fail("{}.{} 必须写明公平对标配置".format(item_context, field))

    baseline_config = _baseline_config_values(baseline, item_context)
    if configs is not None and baseline_config not in configs:
        fail(
            "{}.world_size/topology/transport={} 与当前 benchmark 候选配置不一致；"
            "不得标记 comparison_kind=direct".format(
                item_context, baseline_config
            )
        )

    candidate_precision = _precision_values(definition, "definition")
    communication = data.get("communication")
    if isinstance(communication, dict):
        communication_precision = _precision_values(
            communication, "benchmark.communication"
        )
        for key, value in communication_precision.items():
            if key in candidate_precision and candidate_precision[key] != value:
                fail(
                    "definition.precision_path.{}={} 与 benchmark.communication.{}={} 不一致".format(
                        key, candidate_precision[key], key, value
                    )
                )
            candidate_precision[key] = value

    baseline_precision = _precision_values(
        baseline, item_context, require=True
    )
    for key in PRECISION_KEYS:
        if key not in candidate_precision:
            fail(
                "benchmark 未声明 {}，无法验证 direct 基线的中间精度契约".format(
                    key
                )
            )
        if baseline_precision[key] != candidate_precision[key]:
            fail(
                "{}.{}={} 与当前候选路径 {}={} 不一致；"
                "不得标记 comparison_kind=direct".format(
                    item_context,
                    key,
                    baseline_precision[key],
                    key,
                    candidate_precision[key],
                )
            )


def _check_baseline_matrix(data, context, ws, *, require=False, configs=None):
    baselines = data.get("baselines")
    if baselines is None:
        if require:
            fail(
                "{} 缺少 baselines；性能 benchmark 必须保存至少一条正确性基线和一条性能基线"
                .format(context)
            )
        return
    if not isinstance(baselines, list) or not baselines:
        fail("{} 的 baselines 必须是非空列表".format(context))
    kinds = set()
    seen = set()
    for index, baseline in enumerate(baselines):
        item_context = "{}.baselines[{}]".format(context, index)
        if not isinstance(baseline, dict):
            fail("{} 必须是对象".format(item_context))
        baseline_id = baseline.get("id")
        if not isinstance(baseline_id, str) or not baseline_id.strip():
            fail("{}.id 必须是非空字符串".format(item_context))
        if baseline_id in seen:
            fail("{} 的 baselines.id 重复: {}".format(context, baseline_id))
        seen.add(baseline_id)
        source_sha = str(baseline.get("source_sha256") or "").lower()
        source_commit = baseline.get("source_commit")
        if not re.fullmatch(r"[0-9a-f]{64}", source_sha) and (
            not isinstance(source_commit, str) or not source_commit.strip()
        ):
            fail(
                "{} 必须绑定 source_sha256 或 source_commit".format(item_context)
            )
        if ws is None:
            fail(
                "{} 缺少工作区上下文，无法校验 result_path".format(item_context)
            )
        result_path = safe_workspace_path(
            ws,
            baseline.get("result_path"),
            item_context + ".result_path",
        )
        if result_path.is_dir():
            result_path = result_path / "result.json"
        if not result_path.is_file():
            fail(
                "{}.result_path 指向的证据不存在: {}".format(
                    item_context, baseline.get("result_path")
                )
            )
        comparison_kind = baseline.get("comparison_kind")
        if comparison_kind not in (
            "direct",
            "cross_config_reference",
            "correctness_only",
        ):
            fail(
                "{}.comparison_kind 必须为 direct / cross_config_reference / correctness_only".format(
                    item_context
                )
            )
        kinds.add(comparison_kind)
        if comparison_kind == "direct":
            for field in (
                "device",
                "input_dtype",
                "accumulation_dtype",
                "output_dtype",
                "algorithm",
                "timing_scope",
            ):
                if not isinstance(baseline.get(field), str) or not baseline[
                    field
                ].strip():
                    fail(
                        "{}.{} 必须写明公平对标配置".format(item_context, field)
                    )
            _check_baseline_fairness(
                data, baseline, item_context, ws, configs=configs
            )

        world_size = None
        trials = None
        if comparison_kind in ("direct", "cross_config_reference"):
            world_size = positive_int(
                baseline.get("world_size"), item_context + ".world_size"
            )
            nonnegative_int(
                baseline.get("warmup"), item_context + ".warmup"
            )
            trials = positive_int(
                baseline.get("trials"), item_context + ".trials"
            )
        if result_path.suffix.lower() != ".json":
            fail(
                "{}.result_path 必须指向 JSON 基线结果".format(item_context)
            )
        result_data = load_json(result_path)
        _check_baseline_result_data(
            result_data,
            baseline,
            item_context,
            require_performance=comparison_kind
            in ("direct", "cross_config_reference"),
            world_size=world_size,
            trials=trials,
        )
    if require:
        if "correctness_only" not in kinds:
            fail(
                "{} 的 baselines 缺少 correctness_only 独立 Golden 基线".format(context)
            )
        if not ({"direct", "cross_config_reference"} & kinds):
            fail(
                "{} 的 baselines 缺少 direct 或 cross_config_reference 性能基线".format(
                    context
                )
            )


def _check_reuse_evidence(obj, required_repeat, context):
    fields = (
        "repeat_requested",
        "repeat_completed",
        "failed_iterations",
        "sentinel_passed",
        "reuse_protocol",
        "epoch_reset_applicable",
        "reuse_validation",
    )
    present = [
        field
        for field in fields + ("epoch_reset_passed", "state_keys_preserved")
        if field in obj
    ]
    if required_repeat is None and not present:
        return
    missing = [field for field in fields if field not in obj]
    if missing:
        fail(
            "{} 缺少复用验证证据字段: {}".format(context, "、".join(missing))
        )
    requested = obj.get("repeat_requested")
    completed = obj.get("repeat_completed")
    for label, value in (("repeat_requested", requested), ("repeat_completed", completed)):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            fail("{} 的 {} 必须是正整数".format(context, label))
    if required_repeat is not None and requested != required_repeat:
        fail(
            "{} 的 repeat_requested={} 与 workload 要求 {} 不一致".format(
                context, requested, required_repeat
            )
        )
    if completed != requested:
        fail(
            "{} 的 repeat_completed={} 与 repeat_requested={} 不一致".format(
                context, completed, requested
            )
        )
    failed_iterations = obj.get("failed_iterations")
    if not isinstance(failed_iterations, list) or failed_iterations:
        fail("{} 的 failed_iterations 必须为空列表".format(context))
    if obj.get("sentinel_passed") is not True:
        fail("{} 必须写 sentinel_passed=true".format(context))
    protocol = obj.get("reuse_protocol")
    if protocol not in REUSE_PROTOCOLS:
        fail(
            "{} 的 reuse_protocol 必须为 stateless / epoch / counter / preserved".format(
                context
            )
        )
    applicable = obj.get("epoch_reset_applicable")
    if not isinstance(applicable, bool):
        fail("{} 的 epoch_reset_applicable 必须为布尔值".format(context))
    if protocol in ("stateless", "preserved") and applicable:
        fail(
            "{} 的 {} 协议不能声明 epoch_reset_applicable=true".format(
                context, protocol
            )
        )
    if protocol in ("epoch", "counter") and not applicable:
        fail(
            "{} 的 {} 协议必须声明 epoch_reset_applicable=true".format(
                context, protocol
            )
        )
    if applicable:
        if obj.get("epoch_reset_passed") is not True:
            fail("{} 的 epoch/counter 协议必须写 epoch_reset_passed=true".format(context))
    elif obj.get("epoch_reset_passed") is not None:
        fail(
            "{} 在 epoch_reset_applicable=false 时不得把 epoch_reset_passed "
            "伪填为布尔值；应省略或写 null".format(context)
        )
    preserved_keys = obj.get("state_keys_preserved")
    if protocol == "preserved":
        if (
            not isinstance(preserved_keys, list)
            or not preserved_keys
            or any(
                not isinstance(key, str) or not key.strip()
                for key in preserved_keys
            )
        ):
            fail(
                "{} 的 preserved 协议必须写非空 state_keys_preserved 字符串列表".format(
                    context
                )
            )
        normalized_keys = [key.strip() for key in preserved_keys]
        if len(normalized_keys) != len(set(normalized_keys)):
            fail("{} 的 state_keys_preserved 不得包含重复项".format(context))
    elif preserved_keys not in (None, []):
        fail(
            "{} 只有 preserved 协议可以填写 state_keys_preserved".format(context)
        )
    validation = obj.get("reuse_validation")
    if not isinstance(validation, dict):
        fail("{} 缺少 reuse_validation 对象".format(context))
    for field in ("input_changed", "stale_data_detected", "sentinel_passed"):
        if not isinstance(validation.get(field), bool):
            fail(
                "{} 的 reuse_validation.{} 必须为布尔值".format(context, field)
            )
    if validation["input_changed"] is not True:
        fail("{} 的 reuse_validation.input_changed 必须为 true".format(context))
    if validation["stale_data_detected"] is not False:
        fail(
            "{} 的 reuse_validation.stale_data_detected 必须为 false".format(context)
        )
    if validation["sentinel_passed"] is not True:
        fail(
            "{} 的 reuse_validation.sentinel_passed 必须为 true".format(context)
        )
    if protocol == "preserved":
        for field in ("state_retained", "state_progressed", "layout_reinitialized"):
            if validation.get(field) is not True:
                fail(
                    "{} 的 preserved 协议必须证明 reuse_validation.{} 为 true".format(
                        context, field
                    )
                )


def communication_reuse_signature(data, context):
    comm = data.get("communication") if isinstance(data, dict) else None
    if not isinstance(comm, dict):
        return None
    containers = [comm]
    containers.extend(
        case for case in (comm.get("cases") or []) if isinstance(case, dict)
    )
    signatures = set()
    for item in containers:
        if "reuse_protocol" not in item:
            continue
        protocol = item.get("reuse_protocol")
        keys = item.get("state_keys_preserved") or []
        if isinstance(keys, list):
            normalized_keys = tuple(
                sorted(
                    key.strip()
                    for key in keys
                    if isinstance(key, str) and key.strip()
                )
            )
        else:
            normalized_keys = ()
        signatures.add((protocol, normalized_keys))
    if len(signatures) > 1:
        fail(
            "{} 内顶层与 cases 的 reuse_protocol/state_keys_preserved 不一致: {}".format(
                context, sorted(signatures, key=str)
            )
        )
    return next(iter(signatures)) if signatures else None


def evidence_json(ws, value, context):
    relative = strip_ticks(value)
    if not relative or "*" in relative or relative.lower() in ("-", "n/a"):
        fail("{} 缺少可解析的 JSON 证据路径: {}".format(context, relative or "空"))
    path = ws / relative
    if path.is_dir():
        path = path / "result.json"
    if not path.is_file():
        fail("{} 的 JSON 证据不存在: {}".format(context, relative))
    data = load_json(path)
    if not isinstance(data, dict):
        fail("{} 的 JSON 证据顶层必须是对象".format(context))
    return data


def check_file_binding(ws, binding, context):
    if not isinstance(binding, dict):
        fail("{} 必须是包含 path/sha256 的对象".format(context))
    relative = binding.get("path")
    path = safe_workspace_path(ws, relative, context + ".path")
    if not path.is_file():
        fail("{} 指向的文件不存在: {}".format(context, relative))
    expected = str(binding.get("sha256") or "").lower()
    if not re.fullmatch(r"[0-9a-f]{64}", expected):
        fail("{}.sha256 必须是 64 位小写十六进制摘要".format(context))
    actual = sha256_file(path)
    if expected != actual:
        fail("{} 的 sha256 与文件内容不一致: {}".format(context, relative))
    return Path(relative.strip()).as_posix(), path, actual


def _check_evidence_binding(data, context, ws, workload_name):
    binding = data.get("evidence_binding")
    if not isinstance(binding, dict):
        fail(
            "{} 缺少 evidence_binding；必须绑定 definition/reference/workload/solution/runner/environment"
            .format(context)
        )
    for field in ("definition", "reference", "workload", "solution", "runner", "environment"):
        if field not in binding:
            fail("{}.evidence_binding 缺少 {}".format(context, field))
        check_file_binding(ws, binding[field], "{}.evidence_binding.{}".format(context, field))
    for field, expected in (
        ("definition", "definition.json"),
        ("reference", "reference.py"),
        ("solution", "solution.json"),
        ("workload", Path(workload_name).as_posix()),
    ):
        actual = Path(str(binding[field].get("path") or "")).as_posix()
        if actual != expected:
            fail(
                "{}.evidence_binding.{} 必须指向 {}，当前 {}".format(
                    context, field, expected, actual
                )
            )
    runner = Path(str(binding["runner"].get("path") or ""))
    if runner.suffix.lower() != ".py":
        fail("{}.evidence_binding.runner 必须是可审计的 .py 文件".format(context))
    environment = Path(str(binding["environment"].get("path") or ""))
    if environment.suffix.lower() != ".json":
        fail("{}.evidence_binding.environment 必须是 .json 环境记录".format(context))
    solution = load_json(ws / "solution.json")
    bundle, _ = solution_source_bundle(ws, solution)
    expected_bundle = solution_bundle_digest(bundle)
    recorded_bundle = str(binding["solution"].get("bundle_sha256") or "").lower()
    if not sha_exact(recorded_bundle, expected_bundle):
        fail(
            "{}.evidence_binding.solution.bundle_sha256 必须绑定 solution.sources 全集"
            .format(context)
        )
    positive_int(binding.get("seed"), context + ".evidence_binding.seed")


def _check_named_scenarios(scenarios, required_names, context, extra_true=()):
    if not isinstance(scenarios, list) or not scenarios:
        fail("{}.scenarios 必须是非空列表".format(context))
    by_name = {}
    for index, item in enumerate(scenarios):
        if not isinstance(item, dict):
            fail("{}.scenarios[{}] 必须是对象".format(context, index))
        name = item.get("name")
        if not isinstance(name, str) or not name.strip():
            fail("{}.scenarios[{}].name 必须是非空字符串".format(context, index))
        name = name.strip().lower()
        if name in by_name:
            fail("{}.scenarios 存在重复 name: {}".format(context, name))
        if item.get("passed") is not True:
            fail("{}.scenarios[{}] 的 passed 必须为 true".format(context, index))
        for field in extra_true:
            if item.get(field) is not True:
                fail("{}.scenarios[{}].{} 必须为 true".format(context, index, field))
        by_name[name] = item
    missing = [name for name in required_names if name.lower() not in by_name]
    if missing:
        fail("{}.scenarios 缺少必需场景: {}".format(context, missing))
    return by_name


def _check_verification_evidence(
    verification, context, *, world_sizes, quantized, mega_moe=False
):
    if not isinstance(verification, dict):
        fail(
            "{} 缺少 verification；通信算子必须保存 Host/布局/多 Rank/量化专项验证结果"
            .format(context)
        )
    missing = [key for key in VERIFICATION_REQUIRED_KEYS if key not in verification]
    if missing:
        fail("{} 缺少必需验证域: {}".format(context, missing))

    host = verification["host_cache"]
    if not isinstance(host, dict):
        fail("{}.host_cache 必须是对象".format(context))
    _check_named_scenarios(
        host.get("scenarios"),
        (
            "same_shape",
            "shape_switch",
            "close_reinit",
            "alloc_failure_recovery",
            "process_group_invalid",
        ),
        context + ".host_cache",
    )
    cache_fields = host.get("cache_key_fields")
    if not isinstance(cache_fields, list) or not cache_fields:
        fail("{}.host_cache.cache_key_fields 必须是非空列表".format(context))
    joined_fields = " ".join(str(item).lower() for item in cache_fields)
    for token in (
        "device",
        "rank",
        "world_size",
        "process_group",
        "workspace",
        "kernel",
        "runtime",
        "abi",
    ):
        if token not in joined_fields:
            fail(
                "{}.host_cache.cache_key_fields 缺少缓存键字段: {}".format(
                    context, token
                )
            )

    ownership = verification["output_ownership"]
    if not isinstance(ownership, dict):
        fail("{}.output_ownership 必须是对象".format(context))
    if ownership.get("documented") is not True:
        fail("{}.output_ownership.documented 必须为 true".format(context))
    default_return = str(ownership.get("default_return") or "").strip().lower()
    if default_return not in ("independent", "explicit_alias"):
        fail(
            "{}.output_ownership.default_return 必须为 independent 或 explicit_alias"
            .format(context)
        )
    cases = ownership.get("cases")
    if not isinstance(cases, list) or not cases:
        fail("{}.output_ownership.cases 必须是非空列表".format(context))
    case_by_mode = {}
    for index, case in enumerate(cases):
        if not isinstance(case, dict):
            fail("{}.output_ownership.cases[{}] 必须是对象".format(context, index))
        mode = str(case.get("mode") or "").strip().lower()
        if not mode:
            fail("{}.output_ownership.cases[{}].mode 必须非空".format(context, index))
        if not isinstance(case.get("retained"), bool):
            fail("{}.output_ownership.cases[{}].retained 必须为布尔值".format(context, index))
        case_by_mode[mode] = case
    for mode in ("tensor", "clone", "detach", "detach_slice"):
        if mode not in case_by_mode:
            fail("{}.output_ownership.cases 缺少 {} 场景".format(context, mode))
    if default_return == "independent":
        for mode in ("tensor", "clone", "detach", "detach_slice"):
            if case_by_mode[mode]["retained"] is not True:
                fail(
                    "{}.output_ownership 默认返回独立输出时 {} 的历史结果不得被覆盖"
                    .format(context, mode)
                )
    else:
        contract = ownership.get("alias_contract")
        if not isinstance(contract, str) or not contract.strip():
            fail(
                "{}.output_ownership 选择 explicit_alias 时必须写明 alias_contract"
                .format(context)
            )

    abi = verification["abi"]
    if not isinstance(abi, dict):
        fail("{}.abi 必须是对象".format(context))
    for field in (
        "length_check",
        "field_order",
        "descriptor_offsets",
        "shape_stride",
        "dtype",
        "scalar_types",
        "runtime_version",
        "kernel_signature",
    ):
        if abi.get(field) is not True:
            fail("{}.abi.{} 必须为 true".format(context, field))

    cleanup = verification["cleanup"]
    if not isinstance(cleanup, dict):
        fail("{}.cleanup 必须是对象".format(context))
    _check_named_scenarios(
        cleanup.get("scenarios"),
        (
            "shmem_created_tla_wrapper_failed",
            "window_switch_failed",
            "compile_failed",
            "close",
        ),
        context + ".cleanup",
    )

    layout = verification["layout"]
    if not isinstance(layout, dict):
        fail("{}.layout 必须是对象".format(context))
    layout_cases = layout.get("cases")
    if not isinstance(layout_cases, list) or not layout_cases:
        fail("{}.layout.cases 必须是非空列表".format(context))
    layout_by_name = {}
    for index, case in enumerate(layout_cases):
        if not isinstance(case, dict):
            fail("{}.layout.cases[{}] 必须是对象".format(context, index))
        name = str(case.get("name") or "").strip().lower()
        if not name:
            fail("{}.layout.cases[{}].name 必须非空".format(context, index))
        if name in layout_by_name:
            fail("{}.layout.cases 存在重复 name: {}".format(context, name))
        standard_errors = nonnegative_int(
            case.get("standard_errors"),
            "{}.layout.cases[{}].standard_errors".format(context, index),
        )
        fast_errors = nonnegative_int(
            case.get("fast_errors"),
            "{}.layout.cases[{}].fast_errors".format(context, index),
        )
        if standard_errors != 0 or fast_errors != 0:
            fail(
                "{}.layout.cases[{}] 必须 standard_errors=0 且 fast_errors=0，当前 {} / {}"
                .format(context, index, standard_errors, fast_errors)
            )
        layout_by_name[name] = case
    for name in (
        "contiguous",
        "slice",
        "transpose",
        "storage_offset",
        "padding",
        "different_ld",
    ):
        if name not in layout_by_name:
            fail("{}.layout.cases 缺少 {} 场景".format(context, name))

    rank_groups = verification["rank_consistency"]
    if not isinstance(rank_groups, list) or not rank_groups:
        fail("{}.rank_consistency 必须是非空列表".format(context))
    groups_by_world = {}
    for index, group in enumerate(rank_groups):
        if not isinstance(group, dict):
            fail("{}.rank_consistency[{}] 必须是对象".format(context, index))
        world = positive_int(
            group.get("world_size"),
            "{}.rank_consistency[{}].world_size".format(context, index),
        )
        if world in groups_by_world:
            fail("{}.rank_consistency 存在重复 world_size: {}".format(context, world))
        ranks = group.get("ranks")
        if not isinstance(ranks, list) or len(ranks) != world:
            fail(
                "{}.rank_consistency[{}].ranks 必须恰好列出 {} 个 rank".format(
                    context, index, world
                )
            )
        by_rank = {}
        for rank_index, rank_row in enumerate(ranks):
            if not isinstance(rank_row, dict):
                fail(
                    "{}.rank_consistency[{}].ranks[{}] 必须是对象".format(
                        context, index, rank_index
                    )
                )
            rank = rank_row.get("rank")
            if (
                isinstance(rank, bool)
                or not isinstance(rank, int)
                or not 0 <= rank < world
            ):
                fail(
                    "{}.rank_consistency[{}].ranks[{}].rank 非法".format(
                        context, index, rank_index
                    )
                )
            if rank in by_rank:
                fail(
                    "{}.rank_consistency[{}] 存在重复 rank: {}".format(
                        context, index, rank
                    )
                )
            collective = nonnegative_int(
                rank_row.get("collective_calls"),
                "{}.rank_consistency[{}].ranks[{}].collective_calls".format(
                    context, index, rank_index
                ),
            )
            barrier = nonnegative_int(
                rank_row.get("barrier_calls"),
                "{}.rank_consistency[{}].ranks[{}].barrier_calls".format(
                    context, index, rank_index
                ),
            )
            block = nonnegative_int(
                rank_row.get("block_count"),
                "{}.rank_consistency[{}].ranks[{}].block_count".format(
                    context, index, rank_index
                ),
            )
            generation = rank_row.get("cache_generation")
            if not isinstance(generation, str) or not generation.strip():
                fail(
                    "{}.rank_consistency[{}].ranks[{}].cache_generation 必须非空"
                    .format(context, index, rank_index)
                )
            by_rank[rank] = (collective, barrier, block, generation.strip().lower())
        if set(by_rank) != set(range(world)):
            fail(
                "{}.rank_consistency[{}].ranks 未完整覆盖 0..{}".format(
                    context, index, world - 1
                )
            )
        values = set(by_rank.values())
        if len(values) != 1:
            fail(
                "{}.rank_consistency[{}] 各 rank 的集合/Barrier 调用、block 数与缓存代次必须一致: {}"
                .format(context, index, sorted(values))
            )
        groups_by_world[world] = group
    for world in sorted(world_sizes):
        if world not in groups_by_world:
            fail(
                "{}.rank_consistency 缺少 world_size={} 的一致性记录".format(
                    context, world
                )
            )

    failure = verification["failure_propagation"]
    if not isinstance(failure, dict):
        fail("{}.failure_propagation 必须是对象".format(context))
    failure_scenarios = _check_named_scenarios(
        failure.get("scenarios"),
        (
            "compile_failure",
            "alloc_failure",
            "invalid_input",
            "launch_failure",
            "early_exit",
        )
        + SINGLE_RANK_FAILURE_SCENARIOS,
        context + ".failure_propagation",
        extra_true=("all_ranks_notified",),
    )
    for name, scenario in failure_scenarios.items():
        positive_int(
            scenario.get("timeout_s"),
            "{}.failure_propagation.scenarios[{}].timeout_s".format(context, name),
        )
        expected_exit = scenario.get("expected_exit_code")
        if isinstance(expected_exit, bool) or not isinstance(expected_exit, int):
            fail(
                "{}.failure_propagation.scenarios[{}].expected_exit_code 必须为整数"
                .format(context, name)
            )
        if name in SINGLE_RANK_FAILURE_SCENARIOS:
            if expected_exit < 0:
                fail(
                    "{}.failure_propagation.scenarios[{}].expected_exit_code 不能为负"
                    .format(context, name)
                )
            single_world = positive_int(
                scenario.get("world_size"),
                "{}.failure_propagation.scenarios[{}].world_size".format(
                    context, name
                ),
            )
            if single_world not in world_sizes:
                fail(
                    "{}.failure_propagation.scenarios[{}].world_size={} 不在实际测试的 "
                    "world_size 集合 {}".format(
                        context, name, single_world, sorted(world_sizes)
                    )
                )
            fault_rank = nonnegative_int(
                scenario.get("fault_rank"),
                "{}.failure_propagation.scenarios[{}].fault_rank".format(
                    context, name
                ),
            )
            if fault_rank >= single_world:
                fail(
                    "{}.failure_propagation.scenarios[{}].fault_rank 越界".format(
                        context, name
                    )
                )
            ranks = scenario.get("ranks")
            if not isinstance(ranks, list) or len(ranks) != single_world:
                fail(
                    "{}.failure_propagation.scenarios[{}].ranks 必须恰好列出 {} 个 rank"
                    .format(context, name, single_world)
                )
            seen_ranks = set()
            rows = []
            for rank_index, row in enumerate(ranks):
                row_context = "{}.failure_propagation.scenarios[{}].ranks[{}]".format(
                    context, name, rank_index
                )
                if not isinstance(row, dict):
                    fail("{} 必须是对象".format(row_context))
                rank = nonnegative_int(row.get("rank"), row_context + ".rank")
                if rank in seen_ranks or rank >= single_world:
                    fail("{} 的 rank 非法或重复".format(row_context))
                seen_ranks.add(rank)
                if row.get("status") != "passed":
                    fail("{} 的测试状态必须为 passed".format(row_context))
                decision = str(row.get("decision") or "").strip().lower()
                if decision not in ("launch", "error"):
                    fail("{} 的 decision 必须为 launch 或 error".format(row_context))
                if row.get("terminated") is not True:
                    fail("{} 必须正常终止（无挂死）".format(row_context))
                values = (
                    decision,
                    nonnegative_int(
                        row.get("collective_calls"),
                        row_context + ".collective_calls",
                    ),
                    nonnegative_int(
                        row.get("barrier_calls"), row_context + ".barrier_calls"
                    ),
                    nonnegative_int(
                        row.get("launch_calls"), row_context + ".launch_calls"
                    ),
                )
                rows.append(values)
            if seen_ranks != set(range(single_world)):
                fail(
                    "{}.failure_propagation.scenarios[{}].ranks 未完整覆盖 0..{}".format(
                        context, name, single_world - 1
                    )
                )
            if len(set(rows)) != 1:
                fail(
                    "{}.failure_propagation.scenarios[{}] 各 rank 的 decision/集合调用/"
                    "launch 次数不一致: {}".format(context, name, sorted(set(rows)))
                )
            decision = rows[0][0]
            if name != "single_rank_compile_cache_miss" and decision != "error":
                fail(
                    "{}.failure_propagation.scenarios[{}] 单 rank 故障必须使全部 rank 进入"
                    "错误退出，当前 decision={}".format(context, name, decision)
                )
            if decision == "error" and expected_exit == 0:
                fail(
                    "{}.failure_propagation.scenarios[{}].expected_exit_code 在该场景下"
                    "必须为非零".format(context, name)
                )
            if decision == "launch" and expected_exit != 0:
                fail(
                    "{}.failure_propagation.scenarios[{}].expected_exit_code 在该场景下"
                    "必须为 0".format(context, name)
                )
        elif expected_exit == 0 or expected_exit < 0:
            fail(
                "{}.failure_propagation.scenarios[{}].expected_exit_code 必须为非零整数"
                .format(context, name)
            )

    dynamic = verification["dynamic_shape"]
    if not isinstance(dynamic, dict):
        fail("{}.dynamic_shape 必须是对象".format(context))
    derivation = dynamic.get("derivation")
    if not isinstance(derivation, str) or not derivation.strip():
        fail("{}.dynamic_shape.derivation 必须说明由真实 tile/chunk/block/槽位数推导".format(context))
    boundaries = dynamic.get("boundaries")
    if not isinstance(boundaries, list) or not boundaries:
        fail("{}.dynamic_shape.boundaries 必须是非空列表".format(context))
    for index, item in enumerate(boundaries):
        if not isinstance(item, dict):
            fail("{}.dynamic_shape.boundaries[{}] 必须是对象".format(context, index))
        values = item.get("values")
        if (
            not isinstance(values, list)
            or len(values) != 3
            or any(isinstance(value, bool) or not isinstance(value, int) or value < 0 for value in values)
        ):
            fail(
                "{}.dynamic_shape.boundaries[{}].values 必须是三个非负整数 N-1/N/N+1"
                .format(context, index)
            )
        if values[0] + 1 != values[1] or values[1] + 1 != values[2]:
            fail(
                "{}.dynamic_shape.boundaries[{}].values 必须是连续 N-1/N/N+1: {}"
                .format(context, index, values)
            )
        if item.get("passed") is not True:
            fail("{}.dynamic_shape.boundaries[{}].passed 必须为 true".format(context, index))

    capacity = verification["capacity"]
    if not isinstance(capacity, list) or not capacity:
        fail("{}.capacity 必须是非空列表".format(context))
    capacity_by_world = {}
    for index, item in enumerate(capacity):
        if not isinstance(item, dict):
            fail("{}.capacity[{}] 必须是对象".format(context, index))
        world = positive_int(
            item.get("world_size"), "{}.capacity[{}].world_size".format(context, index)
        )
        required_bytes = positive_int(
            item.get("required_bytes"),
            "{}.capacity[{}].required_bytes".format(context, index),
        )
        available_bytes = positive_int(
            item.get("available_bytes"),
            "{}.capacity[{}].available_bytes".format(context, index),
        )
        if item.get("passed") is not True:
            fail("{}.capacity[{}].passed 必须为 true".format(context, index))
        if required_bytes > available_bytes:
            fail(
                "{}.capacity[{}] required_bytes={} 超过 available_bytes={}".format(
                    context, index, required_bytes, available_bytes
                )
            )
        capacity_by_world[world] = item
    for world in sorted(world_sizes):
        if world not in capacity_by_world:
            fail(
                "{}.capacity 缺少 world_size={} 的容量核算".format(context, world)
            )

    if quantized:
        quant = verification.get("quant")
        if not isinstance(quant, dict):
            fail("{}.quant 缺少量化通信专项验收".format(context))
        stages = quant.get("stages")
        if not isinstance(stages, list) or not stages:
            fail("{}.quant.stages 必须是非空列表".format(context))
        saw_quant = False
        saw_data_transport = False
        saw_scale_transport = False
        saw_index_transport = False
        for index, stage in enumerate(stages):
            if not isinstance(stage, dict):
                fail("{}.quant.stages[{}] 必须是对象".format(context, index))
            name = str(stage.get("name") or "").strip().lower()
            if not name:
                fail("{}.quant.stages[{}].name 必须非空".format(context, index))
            if stage.get("independent_golden") is not True:
                fail(
                    "{}.quant.stages[{}].independent_golden 必须为 true".format(
                        context, index
                    )
                )
            if not isinstance(stage.get("bitwise_transport"), bool):
                fail(
                    "{}.quant.stages[{}].bitwise_transport 必须为布尔值".format(
                        context, index
                    )
                )
            error = finite_number(
                stage.get("max_abs_error"),
                "{}.quant.stages[{}].max_abs_error".format(context, index),
            )
            if stage.get("passed") is not True:
                fail("{}.quant.stages[{}].passed 必须为 true".format(context, index))
            if any(token in name for token in ("quant", "encode", "dequant")):
                saw_quant = True
            if stage.get("bitwise_transport") is True:
                if error != 0:
                    fail(
                        "{}.quant.stages[{}] 传输逐字节一致时 max_abs_error 必须为 0"
                        .format(context, index)
                    )
                if "data" in name or "码字" in name:
                    saw_data_transport = True
                if "scale" in name:
                    saw_scale_transport = True
                if "index" in name:
                    saw_index_transport = True
        if not saw_quant:
            fail("{}.quant.stages 缺少量化/编码阶段".format(context))
        if not saw_data_transport:
            fail("{}.quant.stages 缺少 Data 逐字节传输阶段".format(context))
        if not saw_scale_transport:
            fail("{}.quant.stages 缺少 Scale 逐字节传输阶段".format(context))
        if mega_moe and not saw_index_transport:
            fail("{}.quant.stages 缺少 Index 逐字节传输阶段".format(context))


def resolve_oracle_symbol(ws, oracle, cache, context):
    if not isinstance(oracle, str) or oracle.count("::") != 1:
        fail("{} 的 oracle 必须写成 <python-path>::<top-level-function>".format(context))
    relative, symbol = (item.strip() for item in oracle.split("::", 1))
    path = safe_workspace_path(ws, relative, context + ".oracle")
    if not path.is_file() or path.suffix != ".py":
        fail("{} 的 oracle 文件不存在或不是 .py: {}".format(context, relative))
    key = Path(relative).as_posix()
    solution = load_json(ws / "solution.json")
    candidate_paths = {
        Path(str(item.get("path") or "")).as_posix()
        for item in ((solution or {}).get("sources") or [])
        if isinstance(item, dict) and item.get("path")
    }
    if key in candidate_paths:
        fail(
            "{} 的 oracle 不得引用候选实现文件: {}".format(context, key)
        )
    parsed = cache.get(key)
    if parsed is None:
        parsed = parse_python_contract(
            path.read_text(encoding="utf-8").replace("\r\n", "\n"), relative
        )
        cache[key] = parsed
    candidate_modules = {
        item[:-3].replace("/", ".")
        for item in candidate_paths
        if item.endswith(".py")
    }
    candidate_modules.update(
        module.rsplit(".", 1)[-1] for module in tuple(candidate_modules)
    )
    for imported in parsed.get("imports") or []:
        if any(
            imported == module or imported.startswith(module + ".")
            for module in candidate_modules
        ):
            fail(
                "{} 的 oracle 不得 import 候选实现模块: {}".format(context, imported)
            )
    if symbol not in parsed["functions"]:
        fail("{} 的 oracle 未解析到顶层函数: {}".format(context, oracle))
    if not meaningful_function(parsed["functions"][symbol]):
        fail(
            "{} 的 oracle 函数 {} 没有可执行比较逻辑（不能只返回常量或原样返回输入）"
            .format(context, oracle)
        )


def check_mega_component(entry, context, expected_mode=None, tolerance_limit=None):
    if not isinstance(entry, dict):
        fail("{} 必须是对象（不能只写 passed/failed 字符串）".format(context))
    if entry.get("status") != "passed":
        fail("{}.status 必须为 passed".format(context))
    mode = str(entry.get("mode") or "").lower()
    if mode not in ("exact", "numeric"):
        fail("{}.mode 必须为 exact 或 numeric".format(context))
    if expected_mode is not None and mode != expected_mode:
        fail("{} 必须使用 {} 模式，当前 {}".format(context, expected_mode, mode))
    cases = positive_int(entry.get("cases"), context + ".cases")
    compared = positive_int(entry.get("compared"), context + ".compared")
    if compared < cases:
        fail(
            "{} 的 compared={} 少于 cases={}，不能声称覆盖全部阶段用例".format(
                context, compared, cases
            )
        )
    mismatches = nonnegative_int(
        entry.get("mismatches"), context + ".mismatches"
    )
    if mismatches != 0:
        fail(
            "{} 的 mismatches={} 必须为 0；passed 阶段不得保留错误元素".format(
                context, mismatches
            )
        )
    max_abs_error = finite_number(
        entry.get("max_abs_error"), context + ".max_abs_error"
    )
    if max_abs_error < 0:
        fail("{} 的 max_abs_error 不得为负".format(context))
    if mode == "exact" and max_abs_error != 0:
        fail("{} 为 exact 模式时 max_abs_error 必须为 0".format(context))
    for field in ("input_sha256", "output_sha256", "reference_sha256"):
        if not re.fullmatch(r"[0-9a-f]{64}", str(entry.get(field) or "").lower()):
            fail("{} 必须绑定 64 位 {}".format(context, field))
    if not isinstance(entry.get("oracle"), str) or entry["oracle"].count("::") != 1:
        fail("{} 缺少 <python-path>::<function> oracle".format(context))
    if mode == "numeric":
        atol = finite_number(entry.get("atol"), context + ".atol")
        rtol = finite_number(entry.get("rtol"), context + ".rtol")
        if atol < 0 or rtol < 0:
            fail("{} 的 atol/rtol 不得为负".format(context))
        if tolerance_limit is not None:
            if atol > tolerance_limit["atol"] or rtol > tolerance_limit["rtol"]:
                fail(
                    "{} 的数值容差 atol={} rtol={} 超过固定上限 atol={} rtol={}".format(
                        context,
                        atol,
                        rtol,
                        tolerance_limit["atol"],
                        tolerance_limit["rtol"],
                    )
                )
    else:
        for field in ("atol", "rtol"):
            if field in entry and finite_number(entry[field], context + "." + field) != 0:
                fail("{} 为 exact 模式时 {} 必须为 0".format(context, field))


def check_mega_device_run(ws, path, digest, reference_digest, workload_digest, definition_digest, checker_digest):
    data = load_json(path)
    context = "MegaMoE device_run"
    if not isinstance(data, dict) or data.get("status") != "passed":
        fail("{} 顶层 status 必须为 passed".format(context))
    for field, expected in (
        ("solution_sha256", digest),
        ("reference_sha256", reference_digest),
        ("workload_sha256", workload_digest),
        ("definition_sha256", definition_digest),
        ("checker_sha256", checker_digest),
    ):
        if not sha_exact(str(data.get(field) or ""), expected):
            fail("{} 的 {} 必须绑定当前源码/参考/检查器摘要".format(context, field))
    runs = data.get("runs")
    if not isinstance(runs, list) or not runs:
        fail("{} 缺少非空 runs 列表".format(context))
    contract = communication_contract(ws)
    reported = set()
    for index, run in enumerate(runs):
        run_context = "{}[{}]".format(context + ".runs", index)
        if not isinstance(run, dict) or run.get("status") != "passed":
            fail("{} 必须是 status=passed 的对象".format(run_context))
        uuid = run.get("uuid")
        world_size = run.get("world_size")
        topology = run.get("topology")
        transport = run.get("transport")
        if (
            not isinstance(uuid, str)
            or not uuid.strip()
            or isinstance(world_size, bool)
            or not isinstance(world_size, int)
            or not isinstance(topology, str)
            or not topology.strip()
            or not isinstance(transport, str)
            or not transport.strip()
        ):
            fail("{} 缺少完整 uuid/world_size/topology/transport".format(run_context))
        uuid = uuid.strip()
        topology = topology.strip().lower()
        transport = transport.strip().lower()
        _check_rank_results(run.get("ranks"), world_size, run_context)
        if run.get("all_ranks_passed") is not True:
            fail("{} 必须写 all_ranks_passed=true".format(run_context))
        iterations = positive_int(run.get("iterations"), run_context + ".iterations")
        required_iterations = contract["reuse"].get(uuid, 1) or 1
        if iterations < required_iterations:
            fail(
                "{} 的 iterations={} 小于 workload 要求 {}".format(
                    run_context, iterations, required_iterations
                )
            )
        cases = positive_int(run.get("cases"), run_context + ".cases")
        if cases > iterations * len(contract["cases"]):
            fail(
                "{} 的 cases={} 超过 iterations×workload 配置数 {}×{}，"
                "阶段覆盖数量必须从真实设备运行推导".format(
                    run_context,
                    cases,
                    iterations,
                    len(contract["cases"]),
                )
            )
        key = (uuid, world_size, topology, transport)
        if key in reported:
            fail("{} 包含重复运行配置: {}".format(context, key))
        reported.add(key)
    if reported != contract["cases"]:
        missing = sorted(contract["cases"] - reported)
        extra = sorted(reported - contract["cases"])
        if missing:
            fail("{} 未覆盖全部 workload 运行配置: {}".format(context, missing[:5]))
        fail("{} 包含未登记的运行配置: {}".format(context, extra[:5]))
    return data


def _check_mega_epoch_validation(epoch, context):
    if not isinstance(epoch, dict):
        fail("{} 必须是对象".format(context))
    _check_status_fields(epoch, context, require_status=True)
    tested = epoch.get("initial_epochs_tested")
    if not isinstance(tested, list) or not tested:
        fail("{}.initial_epochs_tested 必须是非空整数列表".format(context))
    normalized_tested = set()
    for value in tested:
        if isinstance(value, bool) or not isinstance(value, int):
            fail("{}.initial_epochs_tested 只能包含整数".format(context))
        if not 128 <= value <= 255:
            fail("{}.initial_epochs_tested 的 epoch 必须在 0x80..0xFF".format(context))
        normalized_tested.add(value)
    for required in (128, 129, 255):
        if required not in normalized_tested:
            fail(
                "{} 必须覆盖初始 epoch 0x80/0x81/0xFF，当前 {}".format(
                    context, sorted(normalized_tested)
                )
            )
    initial = positive_int(
        epoch.get("initial_epoch"), context + ".initial_epoch"
    )
    if not 128 <= initial <= 255:
        fail("{}.initial_epoch 必须在 0x80..0xFF".format(context))
    if initial not in normalized_tested:
        fail("{}.initial_epoch 必须出现在 initial_epochs_tested".format(context))
    launch_count = positive_int(
        epoch.get("launch_count"), context + ".launch_count"
    )
    if launch_count < 129:
        fail(
            "{}.launch_count={} 少于 129；必须覆盖两次 epoch 周期重复".format(
                context, launch_count
            )
        )
    handshakes_per_launch = positive_int(
        epoch.get("handshakes_per_launch"),
        context + ".handshakes_per_launch",
    )
    if handshakes_per_launch != 2:
        fail(
            "{}.handshakes_per_launch 必须为 2（MegaMoE 每次 launch 两次跨 rank 握手）"
            .format(context)
        )
    if epoch.get("same_layout") is not True:
        fail("{}.same_layout 必须为 true".format(context))
    layout_generation = epoch.get("layout_generation")
    if not isinstance(layout_generation, str) or not layout_generation.strip():
        fail("{}.layout_generation 必须是非空字符串".format(context))
    for field in (
        "wrap_slow_rank",
        "wrap_empty_expert",
        "layout_change_reinitialized",
    ):
        if epoch.get(field) is not True:
            fail("{}.{} 必须为 true".format(context, field))
    additional_epochs = epoch.get("additional_initial_epochs")
    if not isinstance(additional_epochs, dict):
        fail(
            "{}.additional_initial_epochs 必须提供 0x80/0xFF 的完整初始 epoch 验证记录"
            .format(context)
        )
    for value in (128, 255):
        additional = additional_epochs.get(str(value))
        if not isinstance(additional, dict):
            fail(
                "{}.additional_initial_epochs 缺少初始 epoch {}".format(
                    context, value
                )
            )
        _check_status_fields(
            additional,
            "{}.additional_initial_epochs[{}]".format(context, value),
            require_status=True,
        )
        additional_launch_count = positive_int(
            additional.get("launch_count"),
            "{}.additional_initial_epochs[{}].launch_count".format(context, value),
        )
        if additional_launch_count < 129:
            fail(
                "{}.additional_initial_epochs[{}].launch_count 少于 129".format(
                    context, value
                )
            )
    records = epoch.get("records")
    if not isinstance(records, list) or len(records) != launch_count:
        fail(
            "{}.records 必须恰好包含 {} 条 launch 记录".format(
                context, launch_count
            )
        )
    initial_count = ((initial & 127) - 1) & 127
    seen_launches = set()
    seen_shapes = set()
    seen_windows = set()
    previous_bank = None
    seen_banks = set()
    for index, record in enumerate(records):
        record_context = "{}.records[{}]".format(context, index)
        if not isinstance(record, dict):
            fail("{} 必须是对象".format(record_context))
        _check_status_fields(record, record_context, require_status=True)
        launch = nonnegative_int(
            record.get("launch"), record_context + ".launch"
        )
        if launch < 0 or launch >= launch_count:
            fail("{}.launch 必须在 0..{}".format(record_context, launch_count - 1))
        if launch in seen_launches:
            fail("{} 存在重复 launch 编号: {}".format(context, launch))
        seen_launches.add(launch)
        expected_epoch = 128 | (
            (initial - 128 + handshakes_per_launch * launch) & 127
        )
        recorded_epoch = nonnegative_int(
            record.get("epoch"), record_context + ".epoch"
        )
        if recorded_epoch != expected_epoch:
            fail(
                "{}.epoch={} 与官方握手公式复算值 {} 不一致".format(
                    record_context, recorded_epoch, expected_epoch
                )
            )
        shape = record.get("shape")
        if not isinstance(shape, str) or not shape.strip():
            fail("{}.shape 必须非空".format(record_context))
        seen_shapes.add(shape.strip().lower())
        window = record.get("window")
        if not isinstance(window, str) or not window.strip():
            fail("{}.window 必须非空".format(record_context))
        seen_windows.add(window.strip().lower())
        if record.get("layout_generation") != layout_generation:
            fail(
                "{}.layout_generation 必须与顶层一致（same_layout=true）".format(
                    record_context
                )
            )
        expected_persistent = (
            initial_count + handshakes_per_launch * (launch + 1)
        )
        expected_persistent_recorded = nonnegative_int(
            record.get("expected_persistent_count"),
            record_context + ".expected_persistent_count",
        )
        observed_persistent = nonnegative_int(
            record.get("observed_persistent_count"),
            record_context + ".observed_persistent_count",
        )
        if expected_persistent_recorded != expected_persistent:
            fail(
                "{}.expected_persistent_count={} 与 initial_epoch/launch 复算值 {} 不一致"
                .format(
                    record_context,
                    expected_persistent_recorded,
                    expected_persistent,
                )
            )
        if observed_persistent != expected_persistent:
            fail(
                "{}.observed_persistent_count={} 与期望持久计数 {} 不一致".format(
                    record_context, observed_persistent, expected_persistent
                )
            )
        for field in ("route_counts_epoch_ok", "meta_ok"):
            if record.get(field) is not True:
                fail("{}.{} 必须为 true".format(record_context, field))
        record_bad_ratio = _finite_metric(
            record.get("bad_ratio"),
            record_context + ".bad_ratio",
            nonnegative=True,
        )
        if record_bad_ratio > 0.05:
            fail("{}.bad_ratio 超过 0.05".format(record_context))
        record_max_mixed = _finite_metric(
            record.get("max_mixed_error"),
            record_context + ".max_mixed_error",
            nonnegative=True,
        )
        if record_max_mixed > 0.1:
            fail("{}.max_mixed_error 超过 0.1".format(record_context))
        route_sha = str(record.get("route_counts_sha256") or "").lower()
        if not re.fullmatch(r"[0-9a-f]{64}", route_sha):
            fail("{}.route_counts_sha256 必须是 64 位 SHA-256".format(record_context))
        rank_observations = record.get("rank_observations")
        if not isinstance(rank_observations, list) or len(rank_observations) < 2:
            fail(
                "{}.rank_observations 必须逐 rank 记录至少 2 个 rank 的持久计数/错误".format(
                    record_context
                )
            )
        observed_ranks = set()
        for rank_index, rank_observation in enumerate(rank_observations):
            rank_context = "{}.rank_observations[{}]".format(
                record_context, rank_index
            )
            if not isinstance(rank_observation, dict):
                fail("{} 必须是对象".format(rank_context))
            rank = nonnegative_int(
                rank_observation.get("rank"), rank_context + ".rank"
            )
            if rank in observed_ranks:
                fail("{} 的 rank 重复".format(rank_context))
            observed_ranks.add(rank)
            if rank_observation.get("status") != "passed":
                fail("{} 的 status 必须为 passed".format(rank_context))
            rank_persistent = nonnegative_int(
                rank_observation.get("observed_persistent_count"),
                rank_context + ".observed_persistent_count",
            )
            if rank_persistent != expected_persistent:
                fail(
                    "{} 的 observed_persistent_count={} 与期望 {} 不一致".format(
                        rank_context, rank_persistent, expected_persistent
                    )
                )
            _finite_metric(
                rank_observation.get("max_mixed_error"),
                rank_context + ".max_mixed_error",
                nonnegative=True,
            )
        if observed_ranks != set(range(len(observed_ranks))):
            fail("{} 的 rank_observations 必须完整覆盖 0..{}".format(
                record_context, len(observed_ranks) - 1
            ))
        handshakes = record.get("handshakes")
        if not isinstance(handshakes, list) or len(handshakes) != handshakes_per_launch:
            fail(
                "{}.handshakes 必须恰好包含 {} 次握手".format(
                    record_context, handshakes_per_launch
                )
            )
        for handshake_index, handshake in enumerate(handshakes):
            handshake_context = "{}.handshakes[{}]".format(
                record_context, handshake_index
            )
            if not isinstance(handshake, dict):
                fail("{} 必须是对象".format(handshake_context))
            expected_count = launch * handshakes_per_launch + handshake_index
            count = nonnegative_int(
                handshake.get("count"), handshake_context + ".count"
            )
            if count != expected_count:
                fail(
                    "{}.count={} 必须连续递增，期望 {}".format(
                        handshake_context, count, expected_count
                    )
                )
            expected_handshake_persistent = (
                initial_count
                + handshakes_per_launch * launch
                + handshake_index
                + 1
            )
            persistent_count = nonnegative_int(
                handshake.get("persistent_count"),
                handshake_context + ".persistent_count",
            )
            if persistent_count != expected_handshake_persistent:
                fail(
                    "{}.persistent_count={} 与期望持久计数 {} 不一致".format(
                        handshake_context,
                        persistent_count,
                        expected_handshake_persistent,
                    )
                )
            expected_handshake_epoch = 128 | (
                (recorded_epoch - 128 + handshake_index) & 127
            )
            handshake_epoch = nonnegative_int(
                handshake.get("epoch"), handshake_context + ".epoch"
            )
            if handshake_epoch != expected_handshake_epoch:
                fail(
                    "{}.epoch={} 与握手公式复算值 {} 不一致".format(
                        handshake_context, handshake_epoch, expected_handshake_epoch
                    )
                )
            bank = nonnegative_int(
                handshake.get("bank"), handshake_context + ".bank"
            )
            if previous_bank is not None and bank == previous_bank:
                fail(
                    "{} 的 bank={} 在连续握手间没有交替".format(
                        handshake_context, bank
                    )
                )
            previous_bank = bank
            seen_banks.add(bank)
    if seen_launches != set(range(launch_count)):
        fail("{}.records 的 launch 编号必须完整覆盖 0..{}".format(context, launch_count - 1))
    if len(seen_shapes) != 1 or len(seen_windows) != 1:
        fail(
            "{} 的 same_layout 记录必须保持相同 shape/window，当前 shape={} window={}"
            .format(context, sorted(seen_shapes), sorted(seen_windows))
        )
    if len(seen_banks) < 2:
        fail("{} 的逐次握手 bank 至少必须出现两个不同值".format(context))


def _check_mega_checker_selftest(selftest, required_names, context):
    if not isinstance(selftest, dict):
        fail("{} 必须提供 checker 自检证据".format(context))
    _check_status_fields(selftest, context, require_status=True)
    if selftest.get("status") != "passed":
        fail("{}.status 必须为 passed".format(context))
    expected = {name.lower() for name in required_names}
    for list_name, expected_detected in (
        ("fault_injections", True),
        ("clean_controls", False),
    ):
        items = selftest.get(list_name)
        if not isinstance(items, list) or not items:
            fail("{}.{} 必须是非空列表".format(context, list_name))
        covered = set()
        for index, item in enumerate(items):
            item_context = "{}.{}[{}]".format(context, list_name, index)
            if not isinstance(item, dict):
                fail("{} 必须是对象".format(item_context))
            stage = normalize_identifier(item.get("stage") or "")
            if stage not in expected:
                fail(
                    "{} 的 stage={} 不属于必需阶段/精确检查".format(
                        item_context, item.get("stage")
                    )
                )
            detected = item.get("detected")
            if detected is not expected_detected:
                fail(
                    "{} 的 detected 必须为 {}".format(
                        item_context, str(expected_detected).lower()
                    )
                )
            checker_code = item.get("checker_exit_code")
            if isinstance(checker_code, bool) or not isinstance(checker_code, int):
                fail("{}.checker_exit_code 必须为整数".format(item_context))
            if expected_detected and checker_code == 0:
                fail("{}.checker_exit_code 检测到错误时必须非零".format(item_context))
            if not expected_detected and checker_code != 0:
                fail("{}.checker_exit_code 干净对照时必须为 0".format(item_context))
            if expected_detected:
                fault = item.get("fault")
                if not isinstance(fault, str) or not fault.strip():
                    fail("{}.fault 必须写明注入的故障".format(item_context))
            covered.add(stage)
        missing = sorted(expected - covered)
        if missing:
            fail(
                "{}.{} 未覆盖以下必需阶段/检查: {}".format(
                    context, list_name, missing
                )
            )


def _check_mega_moe_boundaries(boundaries, context):
    if not isinstance(boundaries, dict):
        fail("{} 缺少 MegaMoE 专属动态边界证据".format(context))
    if boundaries.get("passed") is not True:
        fail("{}.passed 必须为 true".format(context))
    required_triplets = {
        "decode_prefill": {255, 256, 257},
        "gmm2_lag": {511, 512, 513},
        "m256_group": {255, 256, 257},
        "gmm_k_plan": {127, 128, 129},
        "hidden_align": {63, 64, 65},
        "intermediate_align": {127, 128, 129},
        "capacity": {255, 256, 257},
        "epoch": {63, 64, 65},
    }
    for key, expected in required_triplets.items():
        values = boundaries.get(key)
        if (
            not isinstance(values, list)
            or any(
                isinstance(value, bool) or not isinstance(value, int)
                for value in values
            )
            or not expected <= set(values)
        ):
            fail(
                "{}.{} 必须覆盖边界 {}，当前 {}".format(
                    context, key, sorted(expected), values
                )
            )
    topk = boundaries.get("topk")
    if (
        not isinstance(topk, list)
        or len(topk) < 4
        or any(isinstance(value, bool) or not isinstance(value, int) for value in topk)
        or 1 not in topk
    ):
        fail(
            "{}.topk 必须覆盖 1、典型值、专家总数和越界值（至少 4 项）".format(
                context
            )
        )
    shared = boundaries.get("shared_experts")
    if (
        not isinstance(shared, list)
        or any(isinstance(value, bool) or not isinstance(value, int) for value in shared)
        or not {0, 1, 8, 9} <= set(shared)
    ):
        fail(
            "{}.shared_experts 必须覆盖 0/1/8/9".format(context)
        )
    max_output = boundaries.get("max_output")
    if (
        not isinstance(max_output, list)
        or len(max_output) != 3
        or any(
            isinstance(value, bool) or not isinstance(value, int) or value < 0
            for value in max_output
        )
    ):
        fail(
            "{}.max_output 必须包含裁剪前/裁剪点/裁剪后三项".format(context)
        )
    distribution = boundaries.get("expert_distribution")
    if not isinstance(distribution, list) or not {
        "balanced",
        "random",
        "skewed",
        "empty",
    } <= {str(item).strip().lower() for item in distribution}:
        fail(
            "{}.expert_distribution 必须覆盖 balanced/random/skewed/empty".format(
                context
            )
        )


def _check_mega_case_evidence(
    ws,
    mega,
    context,
    digest,
    device_data,
    stage_oracle,
    exact_checks,
    total_elements,
    bad_elements,
    max_error,
):
    entries = mega.get("case_evidence")
    if not isinstance(entries, list) or not entries:
        fail(
            "{}.mega_moe.case_evidence 必须逐 case 绑定原始运行 JSON；"
            "只给汇总 stage_oracle/final_output 不能证明单 case 的 rank、metadata、finite 和源码 SHA"
            .format(context)
        )
    device_runs = device_data.get("runs") or []
    device_cases = sum(int(run.get("cases") or 0) for run in device_runs)
    if len(entries) != device_cases:
        fail(
            "{}.mega_moe.case_evidence 数量 {} 必须等于 device_run 总 cases={}".format(
                context, len(entries), device_cases
            )
        )
    device_configs = {
        (
            run.get("world_size"),
            str(run.get("topology") or ""),
            str(run.get("transport") or ""),
        )
        for run in device_runs
    }
    expected_stats = set(stage_oracle) | set(exact_checks)
    exact_names = set(exact_checks)
    seen_uuids = set()
    raw_total = 0
    raw_bad = 0
    raw_max = 0.0
    raw_repeat_sum = 0
    compared_sum = {name: 0 for name in expected_stats}
    mismatch_sum = {name: 0 for name in expected_stats}
    max_abs_sum = {name: 0.0 for name in expected_stats}
    for index, binding in enumerate(entries):
        entry_context = "{}.mega_moe.case_evidence[{}]".format(context, index)
        if not isinstance(binding, dict):
            fail("{} 必须是对象".format(entry_context))
        uuid = binding.get("uuid")
        if not isinstance(uuid, str) or not uuid.strip():
            fail("{}.uuid 必须非空".format(entry_context))
        if uuid in seen_uuids:
            fail("{} 存在重复 case uuid: {}".format(entry_context, uuid))
        seen_uuids.add(uuid)
        _, raw_path, _ = check_file_binding(ws, binding, entry_context)
        try:
            raw = load_json(raw_path)
        except Exception as exc:  # noqa: BLE001
            fail("{} 无法读取原始 case JSON: {}".format(entry_context, exc))
        if not isinstance(raw, dict):
            fail("{} 原始 case 必须是对象".format(entry_context))
        _check_status_fields(raw, entry_context, require_status=True)
        _check_passed_tree(raw, entry_context)
        if raw.get("uuid") != uuid:
            fail("{}.uuid 与原始 case 不一致".format(entry_context))
        if not sha_exact(str(raw.get("solution_sha256") or ""), digest):
            fail("{}.solution_sha256 必须等于当前 kernel SHA".format(entry_context))
        world = positive_int(raw.get("world_size"), entry_context + ".world_size")
        topology = str(raw.get("topology") or "").strip()
        transport = str(raw.get("transport") or "").strip()
        if not topology or not transport:
            fail("{} 必须写 topology/transport".format(entry_context))
        if (world, topology, transport) not in device_configs:
            fail(
                "{} 的 (world_size, topology, transport)=({}, {}, {}) 不在 device_run 配置中"
                .format(entry_context, world, topology, transport)
            )
        repeat = positive_int(raw.get("repeat"), entry_context + ".repeat")
        raw_repeat_sum += repeat
        _check_rank_results(raw.get("ranks"), world, entry_context)
        if raw.get("all_stage_passed") is not True:
            fail("{}.all_stage_passed 必须为 true".format(entry_context))
        rows = raw.get("iteration_rank_rows")
        if not isinstance(rows, list) or not rows:
            fail("{}.iteration_rank_rows 必须是非空列表".format(entry_context))
        expected_pairs = {
            (rank, iteration)
            for rank in range(world)
            for iteration in range(repeat)
        }
        seen_pairs = set()
        row_total = 0
        row_bad = 0
        row_max = 0.0
        for row_index, row in enumerate(rows):
            row_context = "{}.iteration_rank_rows[{}]".format(entry_context, row_index)
            if not isinstance(row, dict):
                fail("{} 必须是对象".format(row_context))
            _check_status_fields(row, row_context, require_status=True)
            rank = nonnegative_int(row.get("rank"), row_context + ".rank")
            iteration = nonnegative_int(
                row.get("iteration"), row_context + ".iteration"
            )
            pair = (rank, iteration)
            if pair not in expected_pairs or pair in seen_pairs:
                fail("{} 的 (rank, iteration) 非法或重复: {}".format(row_context, pair))
            seen_pairs.add(pair)
            if row.get("finite") is not True:
                fail("{}.finite 必须为 true".format(row_context))
            if row.get("meta_ok") is not True:
                fail("{}.meta_ok 必须为 true".format(row_context))
            if row.get("stage_passed") is not True:
                fail("{}.stage_passed 必须为 true".format(row_context))
            if row.get("status") != "passed":
                fail("{}.status 必须为 passed".format(row_context))
            matched = _finite_metric(
                row.get("matched_ratio"),
                row_context + ".matched_ratio",
                nonnegative=True,
            )
            if matched > 1.0:
                fail("{}.matched_ratio 必须在 0..1 内".format(row_context))
            _finite_metric(
                row.get("max_abs_error"),
                row_context + ".max_abs_error",
                nonnegative=True,
            )
            row_mixed = _finite_metric(
                row.get("max_mixed_error"),
                row_context + ".max_mixed_error",
                nonnegative=True,
            )
            row_bad_elements = nonnegative_int(
                row.get("bad_elements"), row_context + ".bad_elements"
            )
            row_total_elements = positive_int(
                row.get("total_elements"), row_context + ".total_elements"
            )
            if row_bad_elements > row_total_elements:
                fail(
                    "{}.bad_elements 超过 total_elements".format(row_context)
                )
            row_total += row_total_elements
            row_bad += row_bad_elements
            row_max = max(row_max, row_mixed)
        if seen_pairs != expected_pairs:
            fail(
                "{}.iteration_rank_rows 未完整覆盖每个 rank/iteration".format(
                    entry_context
                )
            )
        final = raw.get("final_output")
        if not isinstance(final, dict):
            fail("{}.final_output 必须是对象".format(entry_context))
        if final.get("finite") is not True:
            fail("{}.final_output.finite 必须为 true".format(entry_context))
        threshold = finite_number(
            final.get("threshold"), entry_context + ".final_output.threshold"
        )
        if not math.isclose(threshold, 0.01, rel_tol=0.0, abs_tol=1e-12):
            fail("{}.final_output.threshold 必须固定为 0.01".format(entry_context))
        raw_total_elements = positive_int(
            final.get("total_elements"),
            entry_context + ".final_output.total_elements",
        )
        raw_bad_elements = nonnegative_int(
            final.get("bad_elements"),
            entry_context + ".final_output.bad_elements",
        )
        if raw_bad_elements > raw_total_elements:
            fail("{}.final_output.bad_elements 超过 total_elements".format(entry_context))
        raw_bad_ratio = finite_number(
            final.get("bad_ratio"),
            entry_context + ".final_output.bad_ratio",
        )
        raw_bad_limit = finite_number(
            final.get("max_bad_ratio"),
            entry_context + ".final_output.max_bad_ratio",
        )
        raw_max_error = finite_number(
            final.get("max_mixed_error"),
            entry_context + ".final_output.max_mixed_error",
        )
        raw_error_limit = finite_number(
            final.get("max_mixed_error_limit"),
            entry_context + ".final_output.max_mixed_error_limit",
        )
        if not 0 <= raw_bad_ratio <= raw_bad_limit <= 0.05:
            fail(
                "{}.final_output.bad_ratio={} 超过 max_bad_ratio={}（上限 0.05）".format(
                    entry_context, raw_bad_ratio, raw_bad_limit
                )
            )
        if not 0 <= raw_max_error <= raw_error_limit <= 0.1:
            fail(
                "{}.final_output.max_mixed_error={} 超过上限 {}".format(
                    entry_context, raw_max_error, raw_error_limit
                )
            )
        _close(
            raw_bad_ratio,
            raw_bad_elements / raw_total_elements,
            entry_context + ".final_output.bad_ratio",
            rel_tol=1e-6,
            abs_tol=1e-9,
        )
        if raw_total_elements != row_total:
            fail(
                "{}.final_output.total_elements={} 与逐 rank/iteration 求和 {} 不一致"
                .format(entry_context, raw_total_elements, row_total)
            )
        if raw_bad_elements != row_bad:
            fail(
                "{}.final_output.bad_elements={} 与逐 rank/iteration 求和 {} 不一致"
                .format(entry_context, raw_bad_elements, row_bad)
            )
        _close(
            raw_max_error,
            row_max,
            entry_context + ".final_output.max_mixed_error",
            rel_tol=1e-6,
            abs_tol=1e-9,
        )
        if raw_max_error > threshold + 1e-12 and raw_bad_elements == 0:
            fail(
                "{}.final_output.max_mixed_error={} 超过 threshold={}，但 bad_elements=0"
                .format(entry_context, raw_max_error, threshold)
            )
        if raw_max_error <= threshold + 1e-12 and raw_bad_elements > 0:
            fail(
                "{}.final_output.max_mixed_error={} 未超过 threshold={}，但 bad_elements={} 非零"
                .format(entry_context, raw_max_error, threshold, raw_bad_elements)
            )
        stats = raw.get("stage_stats")
        if not isinstance(stats, dict):
            fail("{}.stage_stats 必须是对象".format(entry_context))
        hashes = raw.get("stage_hashes")
        if not isinstance(hashes, dict):
            fail("{}.stage_hashes 必须是对象".format(entry_context))
        missing_stats = sorted(expected_stats - set(stats))
        if missing_stats:
            fail(
                "{}.stage_stats 缺少阶段/精确检查: {}".format(
                    entry_context, missing_stats
                )
            )
        missing_hashes = sorted(expected_stats - set(hashes))
        if missing_hashes:
            fail(
                "{}.stage_hashes 缺少阶段/精确检查: {}".format(
                    entry_context, missing_hashes
                )
            )
        for name in expected_stats:
            stat = stats.get(name)
            if not isinstance(stat, dict):
                fail("{}.stage_stats.{} 必须是对象".format(entry_context, name))
            compared = nonnegative_int(
                stat.get("compared"),
                "{}.stage_stats.{}.compared".format(entry_context, name),
            )
            mismatches = nonnegative_int(
                stat.get("mismatches"),
                "{}.stage_stats.{}.mismatches".format(entry_context, name),
            )
            if mismatches != 0:
                fail(
                    "{}.stage_stats.{} mismatches={}，任何单 case 阶段失败都不得汇总为通过"
                    .format(entry_context, name, mismatches)
                )
            stat_error = _finite_metric(
                stat.get("max_abs_error"),
                "{}.stage_stats.{}.max_abs_error".format(entry_context, name),
                nonnegative=True,
            )
            if name in exact_names and stat_error != 0:
                fail(
                    "{}.stage_stats.{} 为精确比较，max_abs_error 必须为 0".format(
                        entry_context, name
                    )
                )
            compared_sum[name] += compared
            mismatch_sum[name] += mismatches
            max_abs_sum[name] = max(max_abs_sum[name], stat_error)
            digest_entry = hashes.get(name)
            if not isinstance(digest_entry, dict):
                fail("{}.stage_hashes.{} 必须是对象".format(entry_context, name))
            for key in ("input_sha256", "output_sha256", "reference_sha256"):
                value = str(digest_entry.get(key) or "").lower()
                if not re.fullmatch(r"[0-9a-f]{64}", value):
                    fail(
                        "{}.stage_hashes.{}.{} 必须是 64 位 SHA-256".format(
                            entry_context, name, key
                        )
                    )
        _check_correctness(
            raw.get("correctness"), entry_context + ".correctness"
        )
        raw_total += raw_total_elements
        raw_bad += raw_bad_elements
        raw_max = max(raw_max, raw_max_error)
    if raw_repeat_sum != sum(int(run.get("iterations") or 0) for run in device_runs):
        fail(
            "{}.mega_moe.case_evidence 的 repeat 总和 {} 与 device_run.iterations 总和不一致"
            .format(context, raw_repeat_sum)
        )
    if raw_total != total_elements:
        fail(
            "{}.mega_moe.final_output.total_elements={} 与逐 case 求和 {} 不一致".format(
                context, total_elements, raw_total
            )
        )
    if raw_bad != bad_elements:
        fail(
            "{}.mega_moe.final_output.bad_elements={} 与逐 case 求和 {} 不一致".format(
                context, bad_elements, raw_bad
            )
        )
    _close(
        max_error,
        raw_max,
        context + ".mega_moe.final_output.max_mixed_error（逐 case 最大值）",
        rel_tol=1e-6,
        abs_tol=1e-9,
    )
    for name in expected_stats:
        aggregate = stage_oracle.get(name) or exact_checks.get(name)
        if not isinstance(aggregate, dict):
            fail("{} 的聚合阶段 {} 缺少统计".format(context, name))
        if aggregate.get("cases") != len(entries):
            fail(
                "{}.mega_moe.{} 的 cases={} 必须等于逐 case 证据数 {}".format(
                    context, name, aggregate.get("cases"), len(entries)
                )
            )
        if aggregate.get("compared") != compared_sum[name]:
            fail(
                "{}.mega_moe.{} 的 compared={} 与逐 case 求和 {} 不一致".format(
                    context, name, aggregate.get("compared"), compared_sum[name]
                )
            )
        if aggregate.get("mismatches") != mismatch_sum[name]:
            fail(
                "{}.mega_moe.{} 的 mismatches={} 与逐 case 求和 {} 不一致".format(
                    context, name, aggregate.get("mismatches"), mismatch_sum[name]
                )
            )
        _close(
            aggregate.get("max_abs_error"),
            max_abs_sum[name],
            "{}.mega_moe.{}.max_abs_error".format(context, name),
            rel_tol=1e-6,
            abs_tol=1e-9,
        )


def check_mega_moe_result(data, comm, context, ws, digest, profile):
    if profile is None:
        return
    misplaced_fields = (
        "stage_oracle",
        "exact_checks",
        "final_output",
        "bad_ratio",
        "max_mixed_error",
    )
    for container_name, container in (("result", data), ("communication", comm)):
        misplaced = [field for field in misplaced_fields if field in container]
        if misplaced:
            fail(
                "{} 的 MegaMoE 专项证据字段必须放入顶层 mega_moe 对象，"
                "不得散落在 {}: {}".format(context, container_name, misplaced)
            )
    mega = data.get("mega_moe")
    if not isinstance(mega, dict):
        fail("{} 缺少顶层 mega_moe 专项正确性证据".format(context))
    if mega.get("status") != "passed":
        fail("{}.mega_moe.status 必须为 passed".format(context))
    reuse_objects = [comm]
    reuse_objects.extend(
        case
        for case in (comm.get("cases") or [])
        if isinstance(case, dict)
    )
    preserved_objects = [
        item
        for item in reuse_objects
        if "reuse_protocol" in item
    ]
    if not preserved_objects:
        fail("MegaMoE 结果缺少 preserved 跨 launch 复用协议证据")
    for item in preserved_objects:
        if item.get("reuse_protocol") != "preserved":
            fail("MegaMoE 必须使用 reuse_protocol=preserved 记录 route_counts/rank_sync")
        keys = item.get("state_keys_preserved")
        if not isinstance(keys, list) or not {"route_counts", "rank_sync"} <= set(keys):
            fail(
                "MegaMoE state_keys_preserved 必须同时包含 route_counts 与 rank_sync"
            )
    definition_digest = sha256_file(ws / "definition.json")
    reference_digest = sha256_file(ws / "reference.py")
    workload_digest = sha256_file(ws / "workload.jsonl")
    expected_hashes = {
        "solution_sha256": digest,
        "definition_sha256": definition_digest,
        "reference_sha256": reference_digest,
        "workload_sha256": workload_digest,
    }
    for field, expected in expected_hashes.items():
        if not sha_exact(str(mega.get(field) or ""), expected):
            fail(
                "{}.mega_moe.{} 必须绑定当前产物的 SHA-256".format(context, field)
            )
    checker_path, _, checker_digest = check_file_binding(
        ws, mega.get("checker"), context + ".mega_moe.checker"
    )
    if checker_path in ("solution.py", "reference.py", "workload.jsonl"):
        fail("MegaMoE checker 必须是独立检查器，不能复用实现/参考/workload")
    if not checker_path.endswith(".py"):
        fail("MegaMoE checker 必须是可审计的 .py 文件")
    device_path, device_file, _ = check_file_binding(
        ws, mega.get("device_run"), context + ".mega_moe.device_run"
    )
    if device_path in ("solution.py", "reference.py", "workload.jsonl"):
        fail("MegaMoE device_run 必须是独立设备运行记录")
    device_data = check_mega_device_run(
        ws,
        device_file,
        digest,
        reference_digest,
        workload_digest,
        definition_digest,
        checker_digest,
    )
    device_cases = sum(
        run["cases"] for run in device_data.get("runs", [])
    )
    oracle_cache = {}
    raw_stage_oracle = mega.get("stage_oracle")
    if not isinstance(raw_stage_oracle, dict):
        fail("{}.mega_moe.stage_oracle 必须是对象".format(context))
    stage_oracle = {}
    for raw_name, entry in raw_stage_oracle.items():
        name = normalize_identifier(raw_name)
        if name in stage_oracle:
            fail("MegaMoE stage_oracle 包含重复阶段: {}".format(raw_name))
        stage_oracle[name] = entry
    required_stages = mega_moe_required_stages(profile)
    missing_stages = [stage for stage, _ in required_stages if stage not in stage_oracle]
    if missing_stages:
        fail("MegaMoE stage_oracle 缺少必需阶段: {}".format(missing_stages))
    for stage, entry in stage_oracle.items():
        limit = MEGA_MOE_NUMERIC_LIMITS.get(stage)
        expected_mode = next(
            (mode for required, mode in required_stages if required == stage), None
        )
        check_mega_component(
            entry,
            "{}.mega_moe.stage_oracle.{}".format(context, stage),
            expected_mode=expected_mode,
            tolerance_limit=limit,
        )
        resolve_oracle_symbol(
            ws,
            entry["oracle"],
            oracle_cache,
            "{}.mega_moe.stage_oracle.{}".format(context, stage),
        )
        if entry["cases"] > device_cases:
            fail(
                "{}.mega_moe.stage_oracle.{} 的 cases={} 超过 device_run 实际覆盖 {} 个用例"
                .format(context, stage, entry["cases"], device_cases)
            )
    raw_exact = mega.get("exact_checks")
    if not isinstance(raw_exact, dict):
        fail("{}.mega_moe.exact_checks 必须是对象".format(context))
    exact_checks = {}
    for raw_name, entry in raw_exact.items():
        name = normalize_identifier(raw_name)
        if name in exact_checks:
            fail("MegaMoE exact_checks 包含重复项: {}".format(raw_name))
        exact_checks[name] = entry
    required_exact = set(MEGA_MOE_COMMON_EXACT_CHECKS)
    if profile["features"]["mx_quant"]:
        required_exact.update(MEGA_MOE_MX_EXACT_CHECKS)
    missing_exact = sorted(required_exact - set(exact_checks))
    if missing_exact:
        fail("MegaMoE exact_checks 缺少必需项: {}".format(missing_exact))
    for name, entry in exact_checks.items():
        check_mega_component(
            entry,
            "{}.mega_moe.exact_checks.{}".format(context, name),
            expected_mode="exact",
        )
        resolve_oracle_symbol(
            ws,
            entry["oracle"],
            oracle_cache,
            "{}.mega_moe.exact_checks.{}".format(context, name),
        )
        if entry["cases"] > device_cases:
            fail(
                "{}.mega_moe.exact_checks.{} 的 cases={} 超过 device_run 实际覆盖 {} 个用例"
                .format(context, name, entry["cases"], device_cases)
            )
    final = mega.get("final_output")
    if not isinstance(final, dict) or final.get("status") != "passed":
        fail("MegaMoE final_output 必须是 status=passed 的对象")
    if final.get("finite") is not True:
        fail("MegaMoE final_output.finite 必须为 true")
    threshold = finite_number(final.get("threshold"), "MegaMoE final_output.threshold")
    bad_ratio = finite_number(
        final.get("bad_ratio"), "MegaMoE final_output.bad_ratio"
    )
    bad_limit = finite_number(
        final.get("max_bad_ratio"), "MegaMoE final_output.max_bad_ratio"
    )
    max_error = finite_number(
        final.get("max_mixed_error"), "MegaMoE final_output.max_mixed_error"
    )
    error_limit = finite_number(
        final.get("max_mixed_error_limit"),
        "MegaMoE final_output.max_mixed_error_limit",
    )
    if not math.isclose(threshold, 0.01, rel_tol=0.0, abs_tol=1e-12):
        fail("MegaMoE final_output.threshold 必须固定为 0.01")
    if not 0 <= bad_limit <= 0.05:
        fail("MegaMoE final_output.max_bad_ratio 不得放宽到超过 0.05")
    if not 0 <= error_limit <= 0.1:
        fail("MegaMoE final_output.max_mixed_error_limit 不得放宽到超过 0.1")
    if not 0 <= bad_ratio <= bad_limit:
        fail(
            "MegaMoE final_output.bad_ratio={} 超过契约上限 {}".format(
                bad_ratio, bad_limit
            )
        )
    if not 0 <= max_error <= error_limit:
        fail(
            "MegaMoE final_output.max_mixed_error={} 超过契约上限 {}".format(
                max_error, error_limit
            )
        )
    total_elements = positive_int(
        final.get("total_elements"), "MegaMoE final_output.total_elements"
    )
    bad_elements = nonnegative_int(
        final.get("bad_elements"), "MegaMoE final_output.bad_elements"
    )
    if bad_elements > total_elements:
        fail(
            "MegaMoE final_output.bad_elements={} 超过 total_elements={}".format(
                bad_elements, total_elements
            )
        )
    _close(
        bad_ratio,
        bad_elements / total_elements,
        "MegaMoE final_output.bad_ratio（bad_elements/total_elements）",
        rel_tol=1e-6,
        abs_tol=1e-9,
    )
    if max_error > threshold + 1e-12 and bad_elements == 0:
        fail(
            "MegaMoE final_output.max_mixed_error={} 超过 threshold={}，"
            "但 bad_elements=0，指标互相矛盾".format(max_error, threshold)
        )
    if max_error <= threshold + 1e-12 and bad_elements > 0:
        fail(
            "MegaMoE final_output.max_mixed_error={} 未超过 threshold={}，"
            "但 bad_elements={} 非零，指标互相矛盾".format(
                max_error, threshold, bad_elements
            )
        )
    _check_mega_checker_selftest(
        mega.get("checker_selftest"),
        set(stage_oracle) | required_exact,
        context + ".mega_moe.checker_selftest",
    )
    _check_mega_epoch_validation(
        mega.get("epoch_validation"),
        context + ".mega_moe.epoch_validation",
    )
    verification = data.get("verification")
    if not isinstance(verification, dict):
        fail("{} 缺少 verification，无法校验 MegaMoE 动态边界".format(context))
    _check_mega_moe_boundaries(
        verification.get("mega_moe_boundaries"),
        context + ".verification.mega_moe_boundaries",
    )
    production = mega.get("production_equivalence")
    if not isinstance(production, dict):
        fail(
            "{} 缺少 production_equivalence；必须证明调试路径与生产路径的语义/布局等价"
            .format(context)
        )
    _check_status_fields(
        production,
        context + ".mega_moe.production_equivalence",
        require_status=True,
    )
    if production.get("debug_intermediates") is not False:
        fail(
            "{}.mega_moe.production_equivalence.debug_intermediates 必须为 false（生产路径关闭调试中间量）"
            .format(context)
        )
    for field in ("stage_chain_equivalent", "layout_equivalent"):
        if production.get(field) is not True:
            fail(
                "{}.mega_moe.production_equivalence.{} 必须为 true".format(
                    context, field
                )
            )
    positive_int(
        production.get("comparison_cases"),
        context + ".mega_moe.production_equivalence.comparison_cases",
    )
    comparison_ids = production.get("comparison_case_ids")
    if not isinstance(comparison_ids, list) or not comparison_ids or any(
        not isinstance(item, str) or not item.strip() for item in comparison_ids
    ):
        fail(
            "{}.mega_moe.production_equivalence.comparison_case_ids 必须是非空 case 列表；"
            "空列表或只写 comparison_cases 计数不能证明正式/调试路径逐 case 对比"
            .format(context)
        )
    if len(comparison_ids) != production.get("comparison_cases"):
        fail(
            "{}.mega_moe.production_equivalence.comparison_case_ids 数量必须等于 comparison_cases"
            .format(context)
        )
    _check_mega_case_evidence(
        ws,
        mega,
        context,
        digest,
        device_data,
        stage_oracle,
        exact_checks,
        total_elements,
        bad_elements,
        max_error,
    )
    case_uuids = {
        item.get("uuid")
        for item in (mega.get("case_evidence") or [])
        if isinstance(item, dict)
    }
    if len(set(comparison_ids)) != len(comparison_ids):
        fail(
            "{}.mega_moe.production_equivalence.comparison_case_ids 不得重复".format(
                context
            )
        )
    missing_comparison = sorted(set(comparison_ids) - case_uuids)
    if missing_comparison:
        fail(
            "{}.mega_moe.production_equivalence.comparison_case_ids 必须指向真实 "
            "case_evidence case，缺少: {}".format(context, missing_comparison)
        )


def check_communication_result(
    data,
    context,
    *,
    ws=None,
    digest=None,
    require_metrics=False,
    require_performance=False,
    workload_name="workload.jsonl",
    require_stress=False,
    require_host_attribution=False,
    require_environment=False,
):
    _check_status_fields(data, context, require_status=True)
    comm = data.get("communication")
    if not isinstance(comm, dict):
        fail("{} 缺少 communication 结果对象".format(context))
    _check_status_fields(comm, context + ".communication", require_status=False)
    _check_reuse_evidence(comm, None, context + ".communication")
    world_size, topology, transports = _result_config(comm, context)
    _check_rank_results(comm.get("ranks"), world_size, context)
    if comm.get("all_ranks_passed") is not True:
        fail("{} 必须写 communication.all_ranks_passed=true".format(context))
    top_level_configs = {
        (world_size, topology, transport)
        for transport in transports
    }
    configs = set(top_level_configs)
    contract = (
        communication_contract(ws, workload_name=workload_name)
        if ws is not None
        else None
    )
    if contract is not None and contract.get("reuse"):
        required_top_repeat = max(contract["reuse"].values())
        _check_reuse_evidence(
            comm,
            required_top_repeat,
            context + ".communication",
        )

    if digest is not None:
        solution_result = data.get("solution")
        if not isinstance(solution_result, dict) or not sha_exact(
            solution_result.get("source_sha256", ""), digest
        ):
            fail("{} 的 solution.source_sha256 必须等于当前 kernel SHA".format(context))
    else:
        solution_result = data.get("solution")
        if solution_result is not None:
            if not isinstance(solution_result, dict) or not re.fullmatch(
                r"[0-9a-f]{64}",
                str(solution_result.get("source_sha256") or "").lower(),
            ):
                fail("{} 的 solution.source_sha256 必须是 64 位 SHA-256".format(context))
    if ws is not None:
        solution_meta = load_json(ws / "solution.json")
        sources = (
            solution_meta.get("sources")
            if isinstance(solution_meta, dict)
            else None
        )
        if isinstance(sources, list) and len(sources) > 1:
            bundle, _ = solution_source_bundle(ws, solution_meta)
            expected_bundle = solution_bundle_digest(bundle)
            recorded_bundle = (
                (solution_result or {}).get("bundle_sha256")
                if isinstance(solution_result, dict)
                else None
            )
            if not sha_exact(str(recorded_bundle or ""), expected_bundle):
                fail(
                    "{} 的 solution.bundle_sha256 必须绑定全部 solution.sources "
                    "（含辅助源码）".format(context)
                )

    cases = comm.get("cases")
    case_metrics = []
    correctness_missing = False
    if cases is not None:
        if not isinstance(cases, list) or not cases:
            fail("{} 的 communication.cases 必须是非空列表".format(context))
        reported_cases = []
        for index, case in enumerate(cases):
            case_context = "{}.cases[{}]".format(context, index)
            if not isinstance(case, dict):
                fail("{} 必须是对象".format(case_context))
            _check_status_fields(case, case_context, require_status=False)
            uuid = case.get("uuid")
            if not isinstance(uuid, str) or not uuid.strip():
                fail("{} 缺少 uuid".format(case_context))
            uuid = uuid.strip()
            if contract is not None and uuid not in contract["uuids"]:
                fail(
                    "{} 使用了未登记的 uuid: {}".format(case_context, uuid)
                )
            c_world, c_topology, c_transports = _result_config(case, case_context)
            _check_rank_results(case.get("ranks"), c_world, case_context)
            case_spec = None
            if contract is not None:
                case_spec = contract["case_specs"].get(
                    (uuid, c_world, c_topology, c_transports[0])
                )
            case_correctness = case.get("correctness")
            if "correctness" in case:
                _check_communication_correctness(
                    case_correctness,
                    case_context + ".correctness",
                    world_size=c_world,
                    repeat=(
                        case_spec["repeat"]
                        if case_spec is not None
                        else case.get("repeat_requested", 1)
                    ),
                    tolerance=case_spec["tolerance"] if case_spec else None,
                    allow_skipped=require_performance,
                    require=True,
                )
                if case_correctness.get("skipped") is True:
                    correctness_missing = True
                else:
                    _check_iteration_rank_summaries(
                        case_correctness,
                        case.get("ranks"),
                        case_context,
                    )
            elif not require_performance:
                fail(
                    "{} 缺少详细 correctness 迭代证据".format(case_context)
                )
            else:
                correctness_missing = True
            if case.get("all_ranks_passed") is not True:
                fail("{} 必须写 all_ranks_passed=true".format(case_context))
            if digest is not None:
                if not sha_exact(case.get("kernel_sha256", ""), digest):
                    fail("{} 的 kernel_sha256 必须等于当前 kernel SHA".format(case_context))
            required_repeat = (
                contract["reuse"].get(uuid) if contract is not None else None
            )
            _check_reuse_evidence(case, required_repeat, case_context)
            if "metrics" in case:
                _check_result_metrics(
                    case.get("metrics"),
                    case_context,
                    transport=c_transports[0],
                    require_peak_source=require_metrics,
                    world_size=c_world,
                )
                case_metrics.append((case_context, case.get("metrics")))
            elif require_metrics:
                fail(
                    "{} benchmark case 缺少 metrics；多 case/逐 case 性能必须各自可复算".format(
                        case_context
                    )
                )
            for transport in c_transports:
                config = (c_world, c_topology, transport)
                configs.add(config)
                reported_cases.append(
                    (uuid, c_world, c_topology, transport)
                )
        if contract is not None:
            reported_set = set(reported_cases)
            if len(reported_set) != len(reported_cases):
                duplicates = sorted(
                    item
                    for item in reported_set
                    if reported_cases.count(item) > 1
                )
                fail(
                    "{} 的 communication.cases 包含重复结果（重复 launch 应写在同一 case 的 "
                    "repeat 证据中）: {}".format(context, duplicates[:5])
                )

    workloads = data.get("workloads")
    workload_entries = []
    workload_keys = []
    if workloads is not None:
        if not isinstance(workloads, list) or not workloads:
            fail("{} 的 workloads 必须是非空列表".format(context))
        for index, workload in enumerate(workloads):
            workload_context = "{}.workloads[{}]".format(context, index)
            if not isinstance(workload, dict):
                fail("{} 必须是对象".format(workload_context))
            _check_status_fields(workload, workload_context, require_status=False)
            uuid = workload.get("uuid")
            if not isinstance(uuid, str) or not uuid.strip():
                fail("{} 缺少 uuid".format(workload_context))
            uuid = uuid.strip()
            if contract is not None and uuid not in contract["uuids"]:
                fail("{} 使用了未登记的 uuid: {}".format(workload_context, uuid))
            w_world, w_topology, w_transports = _result_config(
                workload, workload_context
            )
            if "ranks" in workload:
                _check_rank_results(
                    workload.get("ranks"), w_world, workload_context
                )
            elif require_performance:
                fail("{} benchmark workload 缺少逐 rank 结果".format(workload_context))
            if "all_ranks_passed" in workload and workload.get(
                "all_ranks_passed"
            ) is not True:
                fail("{} 必须写 all_ranks_passed=true".format(workload_context))
            workload_spec = None
            if contract is not None:
                workload_spec = contract["case_specs"].get(
                    (uuid, w_world, w_topology, w_transports[0])
                )
            workload_correctness = workload.get("correctness")
            if "correctness" in workload:
                _check_communication_correctness(
                    workload_correctness,
                    workload_context + ".correctness",
                    world_size=w_world,
                    repeat=(
                        workload_spec["repeat"]
                        if workload_spec is not None
                        else workload.get("repeat_requested", 1)
                    ),
                    tolerance=workload_spec["tolerance"] if workload_spec else None,
                    allow_skipped=require_performance,
                    require=True,
                )
                if workload_correctness.get("skipped") is True:
                    correctness_missing = True
                else:
                    _check_iteration_rank_summaries(
                        workload_correctness,
                        workload.get("ranks") or [],
                        workload_context,
                    )
            elif not require_performance:
                fail(
                    "{} 缺少详细 correctness 迭代证据".format(workload_context)
                )
            else:
                correctness_missing = True
            if "metrics" in workload:
                _check_result_metrics(
                    workload.get("metrics"),
                    workload_context,
                    transport=w_transports[0],
                    require_peak_source=require_metrics,
                    world_size=w_world,
                )
            elif require_metrics:
                fail(
                    "{} benchmark workload 缺少 metrics；逐例性能必须可复算".format(
                        workload_context
                    )
                )
            for transport in w_transports:
                key = (uuid, w_world, w_topology, transport)
                workload_keys.append(key)
                configs.add((w_world, w_topology, transport))
                workload_entries.append((workload_context, workload, key))
        if len(workload_keys) != len(set(workload_keys)):
            fail("{} 的 workloads 包含重复 uuid/配置".format(context))
        if contract is not None and (require_performance or cases is not None):
            workload_set = set(workload_keys)
            if workload_set != contract["cases"]:
                missing = sorted(contract["cases"] - workload_set)
                extra = sorted(workload_set - contract["cases"])
                if missing:
                    fail(
                        "{} 的 workloads 未覆盖全部 required workload 配置: {}".format(
                            context, missing[:5]
                        )
                    )
                fail(
                    "{} 的 workloads 包含未登记的 uuid/配置: {}".format(
                        context, extra[:5]
                    )
                )

    if cases is None and workloads is None and not require_performance:
        required_key = (
            next(iter(contract["cases"]))
            if contract is not None and len(contract["cases"]) == 1
            else None
        )
        case_spec = (
            contract["case_specs"].get(required_key)
            if contract is not None and required_key is not None
            else None
        )
        _check_communication_correctness(
            comm.get("correctness"),
            context + ".communication.correctness",
            world_size=world_size,
            repeat=case_spec["repeat"] if case_spec else 1,
            tolerance=case_spec["tolerance"] if case_spec else None,
            allow_skipped=False,
            require=True,
        )

    if cases is not None and workloads is not None:
        case_by_key = {}
        for case in cases:
            if not isinstance(case, dict):
                continue
            uuid = str(case.get("uuid") or "").strip()
            c_world, c_topology, c_transports = _result_config(
                case, "{}.cases".format(context)
            )
            for transport in c_transports:
                case_by_key[(uuid, c_world, c_topology, transport)] = case
        for workload_context, workload, key in workload_entries:
            case = case_by_key.get(key)
            if case is None:
                continue
            if (
                "all_ranks_passed" in case
                and "all_ranks_passed" in workload
                and case.get("all_ranks_passed") != workload.get("all_ranks_passed")
            ):
                fail(
                    "{} 与 communication.case 的 all_ranks_passed 不一致".format(
                        workload_context
                    )
                )
            if "correctness" in case and "correctness" in workload:
                _check_correctness_consistency(
                    workload.get("correctness"),
                    case.get("correctness"),
                    workload_context,
                )
            if "metrics" in case and "metrics" in workload:
                _check_metrics_consistency(
                    workload.get("metrics"),
                    case.get("metrics"),
                    workload_context,
                )

    top_correctness = data.get("correctness")
    if top_correctness is not None:
        _check_correctness(
            top_correctness,
            context + ".correctness",
            allow_skipped=require_performance,
        )
        expected_count = None
        if workloads is not None:
            expected_count = len(workloads)
        elif cases is not None:
            expected_count = len(cases)
        if (
            expected_count is not None
            and top_correctness.get("total") is not None
            and top_correctness.get("total") != expected_count
        ):
            fail(
                "{} 的 correctness.total={} 与结果 case 数 {} 不一致".format(
                    context, top_correctness.get("total"), expected_count
                )
            )
        detailed = []
        if workloads is not None:
            detailed = [
                workload.get("correctness")
                for workload in workloads
                if isinstance(workload, dict)
                and isinstance(workload.get("correctness"), dict)
                and workload["correctness"].get("iterations")
            ]
        if not detailed and cases is not None:
            detailed = [
                case.get("correctness")
                for case in cases
                if isinstance(case, dict)
                and isinstance(case.get("correctness"), dict)
                and case["correctness"].get("iterations")
            ]
        if detailed:
            iterations = [
                iteration
                for correctness in detailed
                for iteration in correctness["iterations"]
            ]
            if top_correctness.get("min_matched_ratio") is not None:
                _close(
                    top_correctness["min_matched_ratio"],
                    min(item["matched_ratio"] for item in iterations),
                    context + ".correctness.min_matched_ratio",
                )
            if top_correctness.get("max_abs_error") is not None:
                _close(
                    top_correctness["max_abs_error"],
                    max(item["max_abs_error"] for item in iterations),
                    context + ".correctness.max_abs_error",
                )

    if cases is not None and contract is not None:
        reported_set = set(reported_cases)
        if reported_set != contract["cases"]:
            missing = sorted(contract["cases"] - reported_set)
            extra = sorted(reported_set - contract["cases"])
            if missing:
                fail(
                    "{} 的 communication.cases 未覆盖全部 required workload 配置: {}".format(
                        context, missing[:5]
                    )
                )
            fail(
                "{} 的 communication.cases 包含未登记的 uuid/配置: {}".format(
                    context, extra[:5]
                )
            )
        case_configs = {
            (world_size, topology, transport)
            for _, world_size, topology, transport in reported_set
        }
        if not top_level_configs.intersection(case_configs):
            fail(
                "{} 的顶层 world_size/topology/transport 与 communication.cases 不一致".format(
                    context
                )
            )

    if contract is not None:
        if cases is None:
            if len(contract["cases"]) != 1:
                fail(
                    "{} 对应多个 required workload 配置，必须提供 communication.cases "
                    "逐配置覆盖".format(context)
                )
            required_key = next(iter(contract["cases"]))
            required_config = (
                required_key[1],
                required_key[2],
                required_key[3],
            )
            if top_level_configs != {required_config}:
                fail(
                    "{} 的通信配置未完整匹配唯一 required workload 配置: {}".format(
                        context, required_config
                    )
                )
            _check_reuse_evidence(
                comm,
                contract["reuse"].get(required_key[0]),
                context + ".communication",
            )
        invalid_configs = sorted(configs - contract["configs"])
        if invalid_configs:
            fail(
                "{} 的通信配置未在 workload/definition 中声明: {}".format(
                    context, invalid_configs
                )
            )
        solution = load_json(ws / "solution.json")
        launch = (solution.get("spec") or {}).get("launch") or {}
        launch_world_sizes = set(
            _int_list(launch.get("world_sizes"), "spec.launch.world_sizes")
        )
        launch_transports = set(
            _string_list(launch.get("transports"), "spec.launch.transports")
        )
        for c_world, _, c_transport in configs:
            if c_world not in launch_world_sizes or c_transport not in launch_transports:
                fail(
                    "{} 的通信配置 ({}, {}) 不在 solution.spec.launch 支持范围内".format(
                        context, c_world, c_transport
                    )
                )

    reuse_signature = communication_reuse_signature(data, context)
    if contract is not None and contract.get("reuse_protocol") is not None:
        expected_signature = (
            contract["reuse_protocol"],
            contract["state_keys_preserved"],
        )
        if reuse_signature != expected_signature:
            fail(
                "{} 的复用协议证据 {} 与 definition.communication 冻结契约 {} 不一致".format(
                    context, reuse_signature, expected_signature
                )
            )

    top_metrics = comm.get("metrics")
    if require_metrics or top_metrics is not None:
        if top_metrics is None:
            fail("{} 缺少 communication.metrics".format(context))
        _check_result_metrics(
            top_metrics,
            context,
            transport=transports[0],
            require_peak_source=require_metrics,
            world_size=world_size,
        )
    if require_metrics:
        if cases is not None and len(cases) == 1:
            if len(case_metrics) != 1:
                fail(
                    "{} 的单 case benchmark 必须提供 case.metrics".format(context)
                )
            _check_single_case_metrics_consistency(
                top_metrics, case_metrics[0][1], case_metrics[0][0]
            )
    if require_performance or data.get("performance") is not None:
        _check_performance_summary(
            data,
            workloads,
            context,
            require=require_performance,
            require_paired=require_performance,
        )
    if require_performance:
        for index, workload in enumerate(workloads or []):
            if not isinstance(workload, dict):
                continue
            performance = workload.get("performance")
            if not isinstance(performance, dict):
                continue
            candidate = performance.get("candidate")
            if not isinstance(candidate, dict) or candidate.get("device_ms") is None:
                fail(
                    "{}.workloads[{}].performance.candidate.device_ms 必填；"
                    "缺失 device_ms 会绕过 Host 关键路径与 profiling 交叉校验".format(
                        context, index
                    )
                )
        missing_correctness = [
            index
            for index, workload in enumerate(workloads or [])
            if not isinstance(workload, dict)
            or not isinstance(workload.get("correctness"), dict)
            or workload["correctness"].get("skipped") is True
        ]
        if missing_correctness or correctness_missing:
            binding = data.get("correctness_evidence")
            if ws is None or not isinstance(binding, dict):
                fail(
                    "{} 的 workload 跳过了逐例正确性校验，必须提供可校验的 "
                    "correctness_evidence（path/sha256/cases）".format(context)
                )
            check_file_binding(
                ws, binding, context + ".correctness_evidence"
            )
            bound_cases = positive_int(
                binding.get("cases"),
                context + ".correctness_evidence.cases",
            )
            if contract is not None and bound_cases < len(contract["cases"]):
                fail(
                    "{} 的 correctness_evidence.cases={} 少于冻结 workload 配置数 {}".format(
                        context, bound_cases, len(contract["cases"])
                    )
                )
    if require_performance or data.get("profiling") is not None:
        _check_profiling(
            data,
            workloads,
            cases,
            context,
            ws=ws,
            require=require_performance,
        )
    if require_environment or data.get("environment") is not None:
        _check_environment(
            data,
            workloads,
            context,
            require=require_environment,
        )
    _check_host_attribution(
        data,
        workloads,
        context,
        require_when_triggered=require_host_attribution,
    )
    _check_stress_evidence(
        data,
        comm,
        cases,
        context,
        ws=ws,
        require=require_stress,
    )
    _check_baseline_matrix(
        data, context, ws, require=require_performance, configs=configs
    )
    mega_profile = None
    if ws is not None:
        _check_evidence_binding(data, context, ws, workload_name)
        definition = load_json(ws / "definition.json")
        world_sizes = {item[0] for item in configs}
        mega_profile = read_mega_moe_profile(ws)
        _check_verification_evidence(
            data.get("verification"),
            context + ".verification",
            world_sizes=world_sizes,
            quantized=_definition_is_quantized(definition),
            mega_moe=mega_profile is not None,
        )
    if ws is not None and digest is not None:
        check_mega_moe_result(
            data,
            comm,
            context,
            ws,
            digest,
            mega_profile,
        )
    _check_passed_tree(data, context)
    return configs


def check_develop_structure(ws):
    """Finish 等下游门禁复用 develop 的关键结构约束，避免绕过。"""
    if read_operator_type(ws) in COMM_TYPES:
        check_communication_solution(ws)
    check_matmul_spec_coverage(ws)


def deferred_row(rows, prefixes, context, exclude=()):
    for _, cells in rows:
        stage = normalize_stage(cells[1])
        if stage in exclude:
            continue
        if not any(stage.startswith(prefix) for prefix in prefixes):
            continue
        if status_of(cells) != "deferred":
            continue
        command = strip_ticks(cells[3])
        if not command or command in ("-", "n/a"):
            fail("{} 标记 deferred 但缺少精确重跑命令".format(context))
        return cells
    return None


def _norm_name(value):
    return re.sub(r"[^0-9a-z]", "", str(value).lower())


def design_has_mmad(ws):
    path = ws / "DESIGN.md"
    if not path.is_file():
        return False
    text = path.read_text(encoding="utf-8")
    match = re.search(r"含\s*MMAD[：:]\s*`?\s*(是|否)", text, re.IGNORECASE)
    return bool(match and match.group(1) == "是")


MATMUL_LIST_PATTERNS = (
    # 「包含的 matmul 阶段」是概览，「全部 matmul 阶段清单」是逐行明细；
    # 两处都读，任一处漏写阶段都能被发现，避免清单缩水把达到率分母做小。
    r"包含的\s*matmul\s*阶段[^\n]*[:：]\s*(.+)",
    r"全部\s*matmul\s*阶段清单[^\n]*[:：]\s*(.+)",
)

STAGE_NAME = re.compile(r"^([A-Za-z][A-Za-z0-9_\-]*)\s*[`*。.,，；;:：]*$")


def _stage_names_from_line(line):
    """从清单行里取阶段名。

    两种写法都要支持：
    - 明细行：每项是 `名称 / 所在 kernel / 占比 / shape / 来源`，取第一个 `/` 前；
    - 概览行：可能整行就是 `QK / PV / dK / dV` 或 `a、b、c`，直接按名字切。
    模板把整行包在一个反引号里、内部用 `；` 分隔多项，所以先整行切分再剥反引号；
    行尾说明文字不算阶段名。
    """
    parts = re.split(r"[、；;]", line)
    detailed = len(parts) > 1 or any(ch in line for ch in "%(=≈")
    names = []
    if detailed:
        for part in parts:
            part = part.strip().strip("`").strip()
            if not part or part.startswith("<"):
                continue
            head = part.split("/")[0].strip().strip("`").strip()
            match = STAGE_NAME.match(head)
            if match:
                names.append(match.group(1))
        return names
    for token in re.split(r"/", line):
        token = token.strip().strip("`").strip()
        match = STAGE_NAME.match(token) if token and not token.startswith("<") else None
        if match:
            names.append(match.group(1))
    return names


def design_matmul_names(ws):
    """取 DESIGN 登记的 matmul 阶段名（概览行与逐行清单合并去重）。"""
    path = ws / "DESIGN.md"
    if not path.is_file():
        return []
    text = path.read_text(encoding="utf-8")
    names = []
    seen = set()
    for pattern in MATMUL_LIST_PATTERNS:
        for match in re.finditer(pattern, text, re.IGNORECASE):
            for name in _stage_names_from_line(match.group(1)):
                key = _norm_name(name)
                if key and key not in seen:
                    seen.add(key)
                    names.append(name)
    return names


def check_matmul_spec_coverage(ws):
    """DESIGN 的 matmul 清单必须与骨架 spec 一一对应，避免分母被漏登记的阶段缩小。"""
    if not design_has_mmad(ws):
        return
    spec_path = ws / "tools" / "skeleton_spec.json"
    if not spec_path.is_file():
        fail(
            "DESIGN 声明含 MMAD，但缺少 tools/skeleton_spec.json（每份 GEMM 骨架的清单）"
        )
    data = load_json(spec_path)
    stages = [item for item in (data or {}).get("stages", []) if isinstance(item, dict)]
    names = [item.get("name") for item in stages if item.get("name")]
    if not names:
        fail("tools/skeleton_spec.json 没有有效的 stage name")
    design_text = (ws / "DESIGN.md").read_text(encoding="utf-8")
    design_lower = design_text.lower()
    missing = [name for name in names if name.lower() not in design_lower]
    if missing:
        fail(
            "骨架 spec 的 stage 未在 DESIGN 登记：{}；DESIGN 的「全部 matmul 阶段清单」"
            "要逐行列出每个 matmul，名称与 spec 一致".format("、".join(missing))
        )
    spec_norms = [_norm_name(name) for name in names]
    extra = [
        name
        for name in design_matmul_names(ws)
        if _norm_name(name)
        and not any(
            _norm_name(name) in item or item in _norm_name(name) for item in spec_norms
        )
    ]
    if extra:
        fail(
            "DESIGN 登记的 matmul 阶段没有对应的骨架 spec：{}；每个 matmul 都要各自跑一次"
            "骨架评测，否则达成率的分母会被漏测阶段缩小".format("、".join(extra))
        )


def check_design(ws):
    missing = [name for name in DESIGN_FILES if not (ws / name).is_file()]
    if missing:
        fail("设计交付物缺失: {}".format(", ".join(missing)))
    for name in DESIGN_FILES:
        if not (ws / name).read_text(encoding="utf-8").strip():
            fail("设计交付物为空: {}".format(name))

    definition = load_json(ws / "definition.json")
    if not isinstance(definition, dict):
        fail("definition.json 顶层必须是对象")
    if definition.get("axes") not in ({}, None):
        fail("definition.json 的 axes 必须为空对象")
    if not definition.get("outputs"):
        fail("definition.json 缺少 outputs")
    reference = definition.get("reference")
    if not isinstance(reference, str) or not reference.strip():
        fail("definition.json 缺少 reference 源码")

    workload = load_jsonl(ws / "workload.jsonl")
    if not workload:
        fail("workload.jsonl 没有用例")
    uuids = []
    user_uuids = []
    for row in workload:
        if not isinstance(row, dict) or not row.get("uuid"):
            fail("workload.jsonl 存在缺少 uuid 的行")
        if "inputs" not in row:
            fail("用例 {} 缺少 inputs".format(row["uuid"]))
        origin = row.get("origin")
        if origin not in (None, "user", "agent_supplemented"):
            fail("用例 {} 的 origin 非法: {}".format(row["uuid"], origin))
        uuid = str(row["uuid"])
        uuids.append(uuid)
        if origin == "user":
            user_uuids.append(uuid)
    if len(set(uuids)) != len(uuids):
        fail("workload.jsonl 存在重复 uuid")

    dev = load_jsonl(ws / "workload_dev.jsonl")
    dev_uuids = []
    for row in dev:
        if not isinstance(row, dict) or not row.get("uuid"):
            fail("workload_dev.jsonl 存在缺少 uuid 的行")
        uuid = str(row["uuid"])
        if uuid in dev_uuids:
            fail("workload_dev.jsonl 存在重复 uuid: {}".format(uuid))
        origin = row.get("origin")
        if origin not in (None, "user", "agent_supplemented"):
            fail("用例 {} 的 origin 非法: {}".format(uuid, origin))
        if origin == "user":
            if uuid not in uuids:
                fail("用户用例 {} 不在 workload.jsonl 中".format(uuid))
            if row.get("source") != uuid:
                fail("用户用例 {} 的 source 必须等于 uuid".format(uuid))
        if origin == "agent_supplemented" and row.get("source"):
            fail("补充用例 {} 不得声明 source".format(uuid))
        dev_uuids.append(uuid)

    user_case_count = len(user_uuids)
    missing_user = sorted(set(user_uuids) - set(dev_uuids))
    if user_case_count < DEV_MIN:
        if missing_user:
            fail(
                "用户用例只有 {} 条（少于 {}），子集必须全部选入，缺少: {}".format(
                    user_case_count, DEV_MIN, ", ".join(missing_user[:5])
                )
            )
        if len(dev) > DEV_MAX:
            fail(
                "workload_dev.jsonl 最多 {} 条用例，当前 {} 条".format(
                    DEV_MAX, len(dev)
                )
            )
    else:
        if not DEV_MIN <= len(dev) <= DEV_MAX:
            fail(
                "workload_dev.jsonl 需要 {}~{} 条用例，当前 {} 条".format(
                    DEV_MIN, DEV_MAX, len(dev)
                )
            )
        if user_case_count <= DEV_MAX:
            if missing_user:
                fail(
                    "用户用例不超过 {} 条时子集必须全覆盖，缺少: {}".format(
                        DEV_MAX, ", ".join(missing_user[:5])
                    )
                )
        else:
            selected = sum(1 for row in dev if str(row.get("origin")) == "user")
            if selected < DEV_MIN:
                fail(
                    "用户用例超过 {} 条时子集至少包含 {} 条用户用例，当前 {} 条".format(
                        DEV_MAX, DEV_MIN, selected
                    )
                )

    design_text = (ws / "DESIGN.md").read_text(encoding="utf-8")
    lowered = design_text.lower()
    for keyword in ("dsl 版本", "benchmark", "性能要求"):
        if keyword not in lowered:
            fail("DESIGN.md 缺少必备内容: {}".format(keyword))
    if not MERGE_DECLARED.search(design_text):
        fail(
            "DESIGN.md 未登记 merge_required（true / false）；该字段与用户是否要求单 kernel "
            "正交，必须以独立一行写出（自然划分即单 kernel 或用户未要求单 kernel 时写 false），"
            "不要只写在说明句里"
        )
    digest_files = [
        "reference.py",
        "definition.json",
        "workload.jsonl",
    ]
    if _communication_workflow(ws):
        digest_files.append("workload_dev.jsonl")
    for name in digest_files:
        if not design_digest_present(ws / name, design_text):
            fail("DESIGN.md 未记录 {} 的 SHA-256".format(name))
    mode = read_mode(ws)
    perf = read_perf_demand(ws)
    operator_type = read_operator_type(ws, design_text)
    mega_profile = read_mega_moe_profile(ws, design_text, operator_type)
    if operator_type in COMM_TYPES:
        check_communication_design(
            ws, design_text, definition, workload, dev, operator_type
        )
        communication_contract(ws)
        check_catccos_source_provenance(design_text, ws)
        check_mega_moe_design(mega_profile, operator_type, definition, design_text)
    elif mega_profile is not None:
        fail("MegaMoE 的算子类型必须是 fused_compute_comm")
    return "设计交付物齐备（类型 {}，dev 子集 {} 条，执行模式 {}，性能要求 {}）".format(
        operator_type, len(dev), mode, perf
    )


def check_develop(ws):
    note = check_design(ws)
    _, digest = kernel_info(ws)
    if read_operator_type(ws) in COMM_TYPES:
        check_communication_solution(ws)
    _, sections = read_iterations(ws)
    rows = milestone_rows(sections)

    stages = []
    for index, cells in rows:
        stages.append(
            (
                index,
                normalize_stage(cells[1]),
                strip_ticks(cells[2]),
                status_of(cells),
                cells,
            )
        )
    if not any(stage == "skeleton" for _, stage, _, _, _ in stages):
        fail("ITERATIONS.md 缺少 skeleton 里程碑")

    check_matmul_spec_coverage(ws)

    focused = [
        (index, cells)
        for index, stage, recorded, result, cells in stages
        if stage.startswith("focusedtest")
        and result == "passed"
        and sha_match(recorded, digest)
    ]
    if focused and read_mode(ws) == REMOTE_DETACHED:
        skeleton_cells = []
        for _, stage, _, _, cells in stages:
            if stage == "skeleton":
                skeleton_cells.append(cells)
        waived = any(
            "不适用" in strip_ticks(cells[4]) or "n/a" in strip_ticks(cells[4]).lower()
            for cells in skeleton_cells
        )
        if not waived and not any(
            status_of(cells) == "passed" for cells in skeleton_cells
        ):
            fail(
                "remote-detached 下 skeleton 未 passed（当前 {}），却已有当前源码的 focused test "
                "passed 记录；远端首跑必须先执行 tools/skeleton_gemm.py，把判定与 Skeleton "
                "Performance 表回填后再验主实现".format(
                    " / ".join(status_of(cells) or "空" for cells in skeleton_cells)
                )
            )
    if not focused:
        if fulltest_rows(rows, digest, SECOND_FULLTEST):
            return "{}；当前源码已有 full test #2 记录".format(note)
        mode = read_mode(ws)
        if mode == REMOTE_DETACHED and deferred_row(
            rows, ("focusedtest",), "focused test"
        ):
            return "{}；focused test 已推迟（代码生成完成，等待远端连接）".format(note)
        fail(
            "缺少当前源码（{}）的 focused test passed 记录；只有 remote-detached 模式可在代码生成"
            "完成后把 focused test 记为 deferred（Command 列附精确重跑命令）。Result 列须以状态"
            "裸词开头（passed / failed / blocked / not_run / deferred）".format(
                digest[:8]
            )
        )
    require_evidence(ws, focused[-1][1][5], "focused test")
    return "{}；focused test 通过".format(note)


def fulltest_rows(rows, digest, stages):
    matched = []
    for index, cells in rows:
        stage = normalize_stage(cells[1])
        result = status_of(cells)
        if stage in stages and result == "passed" and sha_match(cells[2], digest):
            matched.append((index, cells))
    return matched


FIRST_FULLTEST = ("fulltest", "fulltest1", "fulltest#1")
SECOND_FULLTEST = ("fulltest2", "fulltest#2")
THIRD_FULLTEST = ("fulltest3", "fulltest#3")
ALL_FULLTEST = FIRST_FULLTEST + SECOND_FULLTEST + THIRD_FULLTEST


def any_fulltest_rows(rows, stages):
    """不按 SHA 过滤的全量测试记录，用于校验融合前的多 kernel 基线。"""
    return [
        (index, cells)
        for index, cells in rows
        if normalize_stage(cells[1]) in stages and status_of(cells) == "passed"
    ]


BASELINE_SHA = re.compile(
    r"baseline(?:_sha)?\s*[:=]\s*`?([0-9a-fA-F]{8,64})`?", re.IGNORECASE
)


def check_fulltest(ws):
    note = check_design(ws)
    _, digest = kernel_info(ws)
    if _communication_workflow(ws):
        check_develop_structure(ws)
    _, sections = read_iterations(ws)
    rows = milestone_rows(sections)
    matched = fulltest_rows(rows, digest, ALL_FULLTEST)
    if not matched:
        fail(
            "缺少当前源码（{}）的全量测试 passed 记录（full test #1 / #2 / #3）；remote-detached "
            "模式最多只推进到代码生成完成，必须先连接远端并真实执行全量测试".format(
                digest[:8]
            )
        )
    require_evidence(ws, matched[-1][1][5], "full test")
    if read_operator_type(ws) in COMM_TYPES:
        data = evidence_json(ws, matched[-1][1][5], "full test")
        check_communication_result(
            data,
            "full test 证据",
            ws=ws,
            digest=digest,
            require_metrics=False,
            require_stress=True,
        )
    return "{}；当前 kernel 已有全量测试通过".format(note)


MERGE_REQUIRED = re.compile(
    r"^\s*[-*]?\s*`?merge_required`?\s*[:：]\s*`?(?:true|yes)`?\s*$",
    re.IGNORECASE | re.MULTILINE,
)
MERGE_DECLARED = re.compile(
    r"^\s*[-*]?\s*`?merge_required`?\s*[:：]\s*`?(?:true|false|yes|no)`?\s*$",
    re.IGNORECASE | re.MULTILINE,
)


def merge_is_fused(cells):
    """Result passed 且未在 Command/Result 里标注 not_applicable 才算真正做过融合。"""
    return (
        status_of(cells) == "passed"
        and "not_applicable" not in (cells[3] + " " + cells[4]).lower()
    )


def non_required_merge_records(ws):
    _, sections = read_iterations(ws)
    rows = milestone_rows(sections)
    return [
        cells
        for _, cells in rows
        if normalize_stage(cells[1]).startswith("merge")
        and status_of(cells) in ("passed", "not_applicable")
    ]


def check_merge(ws):
    """merge 阶段验收门禁：应在融合版 focused 与 full test #2 之后执行。"""
    note = check_design(ws)
    _, digest = kernel_info(ws)
    _, sections = read_iterations(ws)
    rows = milestone_rows(sections)
    design_text = (ws / "DESIGN.md").read_text(encoding="utf-8")

    merges = [
        (index, cells)
        for index, cells in rows
        if normalize_stage(cells[1]).startswith("merge")
        and merge_is_fused(cells)
        and sha_match(cells[2], digest)
    ]
    if not MERGE_REQUIRED.search(design_text):
        if _communication_workflow(ws):
            if non_required_merge_records(ws):
                return "{}；DESIGN 未声明 merge_required: true，融合阶段记 not_applicable".format(
                    check_fulltest(ws)
                )
            fail(
                "DESIGN 未声明 merge_required: true，但 ITERATIONS.md 缺少 merge 里程碑；"
                "需追加一行 Stage=merge，Result 写 passed 并在 Command/Result 列注明 "
                "not_applicable（自然划分即单 kernel 或用户未要求单 kernel）"
            )

        # 普通 compute 保持原 merge 兼容逻辑。
        skipped = [
            (index, cells)
            for index, cells in rows
            if normalize_stage(cells[1]).startswith("merge")
            and status_of(cells) in ("passed", "not_applicable")
            and sha_match(cells[2], digest)
        ]
        if skipped:
            return "{}；DESIGN 未声明 merge_required: true，融合阶段记 not_applicable".format(
                check_fulltest(ws)
            )
        stale = [
            (index, cells)
            for index, cells in rows
            if normalize_stage(cells[1]).startswith("merge")
            and status_of(cells) == "passed"
        ]
        if stale:
            fail(
                "ITERATIONS.md 已有 merge 记录，但 Kernel SHA（{}）与当前源码（{}）不一致；"
                "当前源码相对融合版发生实质变化时必须补跑 full test #3 后再交付".format(
                    strip_ticks(stale[-1][1][2])[:8], digest[:8]
                )
            )
        fail(
            "DESIGN 未声明 merge_required: true，但 ITERATIONS.md 缺少 merge 里程碑；"
            "需追加一行 Stage=merge，Result 写 passed 并在 Command/Result 列注明 "
            "not_applicable（自然划分即单 kernel 或用户未要求单 kernel）"
        )

    if merges:
        cells = merges[-1][1]
        require_evidence(ws, cells[5], "merge")
        focused = [
            (index, cells)
            for index, cells in rows
            if normalize_stage(cells[1]).startswith("focusedtest")
            and status_of(cells) == "passed"
            and sha_match(cells[2], digest)
        ]
        if not focused:
            fail(
                "merge 阶段缺少融合版（{}）的 focused test passed 记录；融合后必须先跑 focused，"
                "再进入 full test #2".format(digest[:8])
            )
        require_evidence(ws, focused[-1][1][5], "merge 阶段的 focused test")
        if not fulltest_rows(rows, digest, SECOND_FULLTEST):
            fail(
                "缺少融合版（{}）的 full test #2 passed 记录；merge 门禁在 FT#2 之后执行，"
                "融合版必须先跑 focused 与 full test #2".format(digest[:8])
            )
        baseline = BASELINE_SHA.search(" ".join(cells[3:5]))
        if baseline:
            baseline_sha = baseline.group(1)
            if baseline_sha.lower() == digest.lower():
                fail(
                    "merge 记录声明的 baseline（{}）与当前源码相同；融合前后 kernel SHA 必须不同，"
                    "请把 baseline 指向 full test #1 通过的多 kernel 版本".format(
                        baseline_sha[:8]
                    )
                )
            if not fulltest_rows(rows, baseline_sha, FIRST_FULLTEST):
                fail(
                    "merge 记录声明 baseline={}，但该 SHA 上没有 full test #1 passed 记录；"
                    "融合前必须先让自然划分的多 kernel 版通过 full test #1".format(
                        baseline_sha[:8]
                    )
                )
        else:
            distinct = [
                (index, row_cells)
                for index, row_cells in any_fulltest_rows(rows, FIRST_FULLTEST)
                if not sha_match(row_cells[2], digest)
            ]
            if not distinct:
                fail(
                    "缺少融合前多 kernel 基线的 full test #1 passed 记录；融合前必须先让自然划分的"
                    "多 kernel 版通过 full test #1，并在 merge 行的 Command 列用 baseline=<sha> "
                    "注明基线 SHA，否则无法证明融合版与已验证基线一致"
                )
        return (
            "{}；融合版 merge、focused、full test #2 与基线 full test #1 齐备".format(
                note
            )
        )

    history = [
        (index, cells)
        for index, cells in rows
        if normalize_stage(cells[1]).startswith("merge") and merge_is_fused(cells)
    ]
    if history:
        merge_sha = strip_ticks(history[-1][1][2])
        require_evidence(ws, history[-1][1][5], "merge")
        if not fulltest_rows(rows, merge_sha, SECOND_FULLTEST):
            fail(
                "merge 记录（{}）缺少对应的 full test #2 passed 记录；融合版必须先跑 full test #2".format(
                    merge_sha[:8]
                )
            )
        if fulltest_rows(rows, digest, THIRD_FULLTEST):
            return "{}；merge 在 {} 完成，当前源码 {} 已补 full test #3，按 optimize 复验继承".format(
                note, merge_sha[:8], digest[:8]
            )
        fail(
            "缺少当前源码（{}）的 merge passed 记录；融合已在 {} 完成，当前源码相对融合版发生变化，"
            "必须补跑 full test #3 后再交付".format(digest[:8], merge_sha[:8])
        )

    fail(
        "缺少当前源码（{}）的 merge passed 记录；DESIGN 声明 merge_required: true 时，"
        "必须先以 full test #1 通过的多 kernel 版本为基线完成融合，再进入 full test #2".format(
            digest[:8]
        )
    )


def check_merge_history(ws):
    """finish 侧校验融合确实发生过：只按历史记录，不要求与交付 kernel 同一 SHA。"""
    design_text = (ws / "DESIGN.md").read_text(encoding="utf-8")
    if not MERGE_REQUIRED.search(design_text):
        if _communication_workflow(ws) and not non_required_merge_records(ws):
            fail(
                "DESIGN 未声明 merge_required: true，但 ITERATIONS.md 缺少 merge 里程碑；"
                "finish 与 status/merge 门禁一致要求显式记录 not_applicable"
            )
        if not _communication_workflow(ws):
            return "merge 非必需"
        return "merge 非必需（已记录 not_applicable）"
    _, sections = read_iterations(ws)
    rows = milestone_rows(sections)
    completed = [
        (index, cells)
        for index, cells in rows
        if normalize_stage(cells[1]).startswith("merge") and merge_is_fused(cells)
    ]
    if not completed:
        fail(
            "DESIGN 声明 merge_required: true，但没有 merge passed 记录；必须先完成"
            "多 kernel 到单 kernel 的融合再交付"
        )
    index, cells = completed[-1]
    require_evidence(ws, cells[5], "merge")
    merge_sha = strip_ticks(cells[2])
    if not fulltest_rows(rows, merge_sha, SECOND_FULLTEST):
        fail(
            "merge 记录（{}）缺少对应的 full test #2 passed 记录；融合版必须先跑 full test #2".format(
                merge_sha[:8]
            )
        )
    return "merge 已完成（融合版 full test #2 通过）"


def optimization_mode(text):
    match = re.search(r"^[-*]\s*mode\s*:\s*(.+)$", text, re.MULTILINE | re.IGNORECASE)
    if not match:
        fail("ITERATIONS.md 缺少 Optimization Policy 的 mode 行（target / explore）")
    value = match.group(1).lower()
    has_target = "target" in value
    has_explore = "explore" in value
    if has_target == has_explore:
        fail(
            "Optimization Policy 的 mode 必须明确写成 target 或 explore，当前为: {}".format(
                match.group(1).strip()
            )
        )
    return "target" if has_target else "explore"


def optimization_round_records(sections):
    records = []
    seen_rounds = set()
    for index, cells in section_rows(sections, "performance rounds"):
        if len(cells) < 7:
            fail("Performance Rounds 行列数不足 7 列: {}".format(" | ".join(cells)))
        decision = cells[5].strip().lower()
        if decision not in ("baseline", "adopted", "rejected"):
            fail(
                "Performance Rounds 的 Decision 必须为 baseline / adopted / rejected，"
                "当前为: {}".format(cells[5].strip() or "空")
            )
        raw_round = strip_ticks(cells[0])
        if not re.fullmatch(r"\d+", raw_round):
            fail("Performance Rounds 的 Round 必须是非负整数: {}".format(raw_round))
        round_number = int(raw_round)
        if round_number in seen_rounds:
            fail("Performance Rounds 存在重复轮次编号: {}".format(round_number))
        seen_rounds.add(round_number)
        if (
            not strip_ticks(cells[1])
            or not strip_ticks(cells[2])
            or not strip_ticks(cells[6])
        ):
            fail("优化轮次记录不完整: {}".format(" | ".join(cells)))
        records.append((index, cells, decision, round_number))
    return records


def optimization_rounds(sections):
    rounds = []
    for index, cells, decision, _ in optimization_round_records(sections):
        if decision in ("adopted", "rejected"):
            rounds.append((index, cells, decision))
    return rounds


def _optimization_metric_cell(value, context, *, allow_null=False):
    text = strip_ticks(value).strip()
    if allow_null and text.lower() in ("", "-", "n/a", "null", "none"):
        return None
    try:
        number = float(text)
    except (TypeError, ValueError):
        fail("{} 必须是毫秒数值{}".format(
            context, "或 null" if allow_null else ""
        ))
    if not math.isfinite(number) or number <= 0:
        fail("{} 必须是有限正数".format(context))
    return number


def _round_evidence(ws, value, context):
    relative = strip_ticks(value)
    if not relative or "*" in relative or relative.lower() in ("-", "n/a"):
        fail("{} 缺少可解析的 JSON 证据路径".format(context))
    path = safe_workspace_path(ws, relative, context)
    if path.is_dir():
        path = path / "result.json"
    if not path.is_file():
        fail("{} 的结果 JSON 不存在: {}".format(context, relative))
    data = load_json(path)
    if not isinstance(data, dict):
        fail("{} 的结果 JSON 顶层必须是对象".format(context))
    return data, path


def _round_kernel_before_path(evidence_path, context):
    candidates = [
        evidence_path.parent / "kernel-before.py",
        evidence_path.parent / (evidence_path.stem + "-kernel-before.py"),
        evidence_path.with_name(evidence_path.stem + ".kernel-before.py"),
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    fail("{} 缺少 kernel-before.py 源码快照，无法绑定本轮输入 SHA".format(context))


def _check_optimization_result_common(
    ws,
    data,
    context,
    operator_type,
    *,
    include_profiling,
    always_performance,
):
    _check_passed_tree(data, context)
    if operator_type in COMM_TYPES:
        check_communication_result(
            data,
            context,
            ws=ws,
            digest=None,
            require_metrics=True,
            require_performance=True,
            workload_name="workload_dev.jsonl",
            require_host_attribution=True,
            require_environment=False,
        )
        return
    _check_environment(
        data,
        data.get("workloads"),
        context,
        require=False,
    )
    if always_performance or data.get("performance") is not None:
        _check_performance_summary(
            data,
            data.get("workloads"),
            context,
            require=False,
            require_paired=False,
        )
    _check_host_attribution(
        data,
        data.get("workloads"),
        context,
        require_when_triggered=True,
    )
    if include_profiling and data.get("profiling") is not None:
        comm = data.get("communication")
        cases = comm.get("cases") if isinstance(comm, dict) else None
        _check_profiling(
            data,
            data.get("workloads"),
            cases,
            context,
            ws=ws,
            require=False,
        )


def _check_optimization_round_result(
    ws,
    data,
    decision,
    after_ms,
    context,
    operator_type,
):
    status = str(data.get("status") or "").lower()
    if status not in ("passed", "failed"):
        fail("{} 的 status 必须为 passed 或 failed".format(context))
    solution = data.get("solution")
    if not isinstance(solution, dict) or not re.fullmatch(
        r"[0-9a-f]{64}",
        str(solution.get("source_sha256") or "").lower(),
    ):
        fail("{} 的 solution.source_sha256 必须是 64 位 SHA-256".format(context))
    result_sha = str(solution.get("source_sha256")).lower()
    if decision == "adopted" and status != "passed":
        fail(
            "{} 已标记 adopted，但结果 status={}；采纳轮次必须有 passed 证据".format(
                context, status
            )
        )
    if status == "failed" and after_ms is not None:
        fail("{} 结果 failed 时 After 必须写 null".format(context))
    if status == "passed" and after_ms is None:
        fail("{} 结果 passed 时必须填写实测 After (ms)".format(context))
    if status == "failed":
        return result_sha

    _check_optimization_result_common(
        ws,
        data,
        context,
        operator_type,
        include_profiling=True,
        always_performance=False,
    )
    performance = data.get("performance")
    if isinstance(performance, dict):
        candidate = performance.get("candidate")
        if isinstance(candidate, dict) and candidate.get("mean_ms") is not None:
            _close(
                after_ms,
                candidate["mean_ms"],
                context + " 的 After (ms)",
            )
    return result_sha


def _check_optimization_baseline_result(
    ws,
    data,
    after_ms,
    baseline_sha,
    context,
    operator_type,
):
    if str(data.get("status") or "").lower() != "passed":
        fail("{} 必须为 status=passed".format(context))
    solution = data.get("solution")
    if not isinstance(solution, dict) or not sha_exact(
        str(solution.get("source_sha256") or ""), baseline_sha
    ):
        fail(
            "{} 的 solution.source_sha256 必须等于初始 full test 基线 SHA {}".format(
                context, baseline_sha[:8]
            )
        )
    _check_optimization_result_common(
        ws,
        data,
        context,
        operator_type,
        include_profiling=False,
        always_performance=True,
    )
    performance = data.get("performance")
    candidate = (
        performance.get("candidate")
        if isinstance(performance, dict)
        and isinstance(performance.get("candidate"), dict)
        else None
    )
    if candidate is None or candidate.get("mean_ms") is None:
        fail("{} 缺少 performance.candidate.mean_ms".format(context))
    _close(
        after_ms,
        candidate["mean_ms"],
        context + " 的 baseline After (ms)",
    )
    return str(solution.get("source_sha256")).lower()


def _check_skeleton_early_stop(ws, text, threshold):
    match = re.search(
        r"^[-*]\s*skeleton_ratio\s*:\s*(.+)$",
        text,
        re.MULTILINE | re.IGNORECASE,
    )
    if not match:
        fail(
            "early_stop 已声明，但 Optimization Policy 缺少可复算的 `- skeleton_ratio: <数值>`"
        )
    value_text = strip_ticks(match.group(1)).strip()
    ratio_match = re.match(r"([0-9]+(?:\.[0-9]+)?)", value_text)
    if not ratio_match:
        fail(
            "early_stop 需要实测 skeleton_ratio 数值（当前为 {}），not_run/估算值不得触发 early_stop".format(
                value_text
            )
        )
    ratio = finite_number(float(ratio_match.group(1)), "skeleton_ratio")
    if ratio < 0 or ratio > 1:
        fail("skeleton_ratio 必须在 0..1 内，当前 {}".format(ratio))
    if ratio < threshold:
        fail(
            "skeleton_ratio={} 未达到 early_stop 门槛 {}".format(
                ratio, threshold
            )
        )
    evidence_match = re.search(
        r"^[-*]\s*skeleton_ratio_evidence\s*:\s*(.+)$",
        text,
        re.MULTILINE | re.IGNORECASE,
    )
    if not evidence_match:
        fail(
            "early_stop 必须提供 `- skeleton_ratio_evidence: <json>` 证据"
        )
    evidence = _round_evidence(
        ws,
        evidence_match.group(1),
        "skeleton_ratio_evidence",
    )[0]
    if str(evidence.get("status") or "").lower() != "passed":
        fail("skeleton_ratio_evidence 必须为 status=passed")
    recorded = finite_number(
        evidence.get("skeleton_ratio"),
        "skeleton_ratio_evidence.skeleton_ratio",
    )
    _close(recorded, ratio, "skeleton_ratio_evidence.skeleton_ratio")
    return ratio


def _check_optimize_compute(ws, note):
    """普通 compute 的既有 optimize 契约，独立于通信增强证据链。"""
    text, sections = read_iterations(ws)
    rows = milestone_rows(sections)
    baseline = [
        (index, cells)
        for index, cells in rows
        if normalize_stage(cells[1]) in FIRST_FULLTEST + SECOND_FULLTEST
        and status_of(cells) == "passed"
    ]
    if not baseline:
        fail(
            "缺少 full test #1 / #2 passed 记录；optimize 必须在多 kernel 版（#1）或"
            "融合版（#2）全量测试通过后开始"
        )
    require_evidence(ws, baseline[-1][1][5], "full test")
    opt_mode = optimization_mode(text)

    rounds = []
    for index, cells in section_rows(sections, "performance rounds"):
        if len(cells) < 7:
            fail("Performance Rounds 行列数不足 7 列: {}".format(" | ".join(cells)))
        decision = cells[5].strip().lower()
        if decision not in ("adopted", "rejected"):
            continue
        if (
            not strip_ticks(cells[1])
            or not strip_ticks(cells[2])
            or not strip_ticks(cells[6])
        ):
            fail("优化轮次记录不完整: {}".format(" | ".join(cells)))
        rounds.append((index, cells, decision))

    required = 1 if opt_mode == "target" else 2
    early_stop = re.search(
        r"^[-*]\s*early_stop\s*:\s*(.+)$", text, re.MULTILINE | re.IGNORECASE
    )
    if early_stop:
        if "skeleton_ratio" not in early_stop.group(1).lower():
            fail(
                "early_stop 只支持 skeleton_ratio 口径，当前为: {}".format(
                    early_stop.group(1).strip()
                )
            )
        threshold = re.search(
            r"skeleton_ratio\s*>=\s*([0-9.]+)", early_stop.group(1), re.IGNORECASE
        )
        if not threshold:
            fail(
                "early_stop 必须写成 `skeleton_ratio >= 0.80` 的形式，当前为: {}".format(
                    early_stop.group(1).strip()
                )
            )
        if float(threshold.group(1)) < 0.80:
            fail(
                "early_stop 门槛不能低于 0.80（当前 {}）；门槛由 skill 固定，"
                "不得按实验情况自行降低".format(threshold.group(1))
            )
        required = 0
    if len(rounds) < required:
        fail(
            "模式 {} 需要至少 {} 轮已记录优化，当前 {} 轮；optimize 必须在远端/本机真实执行，"
            "remote-detached 模式不得推迟（命中 early_stop: skeleton_ratio 时该下限为 0）".format(
                opt_mode, required, len(rounds)
            )
        )
    for _, cells, _ in rounds:
        require_evidence(ws, cells[6], "优化轮次 {}".format(strip_ticks(cells[0])))
    return "{}；模式 {} 已记录 {} 轮".format(note, opt_mode, len(rounds))


def check_optimize(ws):
    note = check_design(ws)
    if not _communication_workflow(ws):
        return _check_optimize_compute(ws, note)
    check_develop_structure(ws)
    if read_perf_demand(ws) != PERF_REQUESTED:
        return "{}；性能要求为 none，跳过 optimize 与 Performance Rounds".format(note)
    text, sections = read_iterations(ws)
    rows = milestone_rows(sections)
    baseline_fulltests = [
        (index, cells)
        for index, cells in rows
        if normalize_stage(cells[1]) in FIRST_FULLTEST + SECOND_FULLTEST
        and status_of(cells) == "passed"
    ]
    if not baseline_fulltests:
        fail(
            "缺少 full test #1 / #2 passed 记录；optimize 必须在多 kernel 版（#1）或"
            "融合版（#2）全量测试通过后开始"
        )
    opt_mode = optimization_mode(text)
    operator_type = read_operator_type(ws)
    current_kernel = kernel_info(ws)[0]
    current_kernel_sha = sha256_file(current_kernel)

    records = optimization_round_records(sections)
    baseline_records = [
        record
        for record in records
        if record[2] == "baseline"
    ]
    rounds = [
        record
        for record in records
        if record[2] in ("adopted", "rejected")
    ]
    if len(baseline_records) != 1:
        fail(
            "Performance Rounds 必须恰好有一条 `Decision=baseline` 的第 0 行基线记录，"
            "当前 {} 条".format(len(baseline_records))
        )
    if rounds and baseline_records[0][0] > rounds[0][0]:
        fail("Performance Rounds 的 baseline 行必须位于全部优化轮次之前")
    round_numbers = [round_number for _, _, _, round_number in rounds]
    if round_numbers != sorted(round_numbers):
        fail("Performance Rounds 必须按轮次编号递增记录")

    _, baseline_cells, _, _ = baseline_records[0]
    baseline_context = "优化基线 baseline"
    baseline_before = _optimization_metric_cell(
        baseline_cells[3], baseline_context + ".Before"
    )
    baseline_after = _optimization_metric_cell(
        baseline_cells[4], baseline_context + ".After"
    )
    _close(
        baseline_before,
        baseline_after,
        baseline_context + " Before/After",
    )
    require_evidence(ws, baseline_cells[6], baseline_context)
    baseline_result, _ = _round_evidence(
        ws, baseline_cells[6], baseline_context
    )
    baseline_solution = baseline_result.get("solution")
    if not isinstance(baseline_solution, dict) or not re.fullmatch(
        r"[0-9a-f]{64}",
        str(baseline_solution.get("source_sha256") or "").lower(),
    ):
        fail(
            "{} 的 solution.source_sha256 必须是 64 位 SHA-256".format(
                baseline_context
            )
        )
    baseline_sha = str(baseline_solution.get("source_sha256")).lower()
    matching_fulltests = [
        (index, cells)
        for index, cells in baseline_fulltests
        if sha_match(strip_ticks(cells[2]), baseline_sha)
    ]
    if not matching_fulltests:
        fail(
            "性能基线结果 SHA {} 没有对应的 full test #1/#2 passed 里程碑".format(
                baseline_sha[:8]
            )
        )
    baseline_fulltest_cells = matching_fulltests[-1][1]
    if operator_type in COMM_TYPES:
        baseline_fulltest_data = evidence_json(
            ws, baseline_fulltest_cells[5], "optimize 基线 full test 证据"
        )
        check_communication_result(
            baseline_fulltest_data,
            "optimize 基线 full test 证据",
            ws=ws,
            digest=baseline_sha,
            require_metrics=False,
            require_stress=True,
        )
    best_sha = _check_optimization_baseline_result(
        ws,
        baseline_result,
        baseline_after,
        baseline_sha,
        baseline_context + " 性能结果",
        operator_type,
    )
    best_ms = baseline_after

    required = 1 if opt_mode == "target" else 2
    early_stop = re.search(
        r"^[-*]\s*early_stop\s*:\s*(.+)$", text, re.MULTILINE | re.IGNORECASE
    )
    if early_stop:
        if operator_type == "communication" or (
            operator_type == "fused_compute_comm" and not design_has_mmad(ws)
        ):
            fail(
                "纯通信或不含 MMAD 的融合算子不适用 skeleton_ratio early_stop；"
                "请按现有模式 A/B 完成优化轮次"
            )
        if "skeleton_ratio" not in early_stop.group(1).lower():
            fail(
                "early_stop 只支持 skeleton_ratio 口径，当前为: {}".format(
                    early_stop.group(1).strip()
                )
            )
        threshold = re.search(
            r"skeleton_ratio\s*>=\s*([0-9.]+)", early_stop.group(1), re.IGNORECASE
        )
        if not threshold:
            fail(
                "early_stop 必须写成 `skeleton_ratio >= 0.80` 的形式，当前为: {}".format(
                    early_stop.group(1).strip()
                )
            )
        if float(threshold.group(1)) < 0.80:
            fail(
                "early_stop 门槛不能低于 0.80（当前 {}）；门槛由 skill 固定，"
                "不得按实验情况自行降低".format(threshold.group(1))
            )
        _check_skeleton_early_stop(ws, text, float(threshold.group(1)))
        required = 0
        if rounds:
            fail(
                "命中 early_stop: skeleton_ratio 时不得再记录探索优化轮次，"
                "当前 {} 轮".format(len(rounds))
            )
    if len(rounds) < required:
        fail(
            "模式 {} 需要至少 {} 轮已记录优化，当前 {} 轮；optimize 必须在远端/本机真实执行，"
            "remote-detached 模式不得推迟（命中 early_stop: skeleton_ratio 时该下限为 0）".format(
                opt_mode, required, len(rounds)
            )
        )
    adopted_round_records = []
    for _, cells, decision, _ in rounds:
        round_context = "优化轮次 {}".format(strip_ticks(cells[0]))
        before_ms = _optimization_metric_cell(
            cells[3], round_context + ".Before"
        )
        after_ms = _optimization_metric_cell(
            cells[4], round_context + ".After", allow_null=True
        )
        _close(
            before_ms,
            best_ms,
            round_context + ".Before（应与当前 best 一致）",
        )
        if decision == "adopted" and after_ms is None:
            fail("{} 已 adopted，After 不得为 null".format(round_context))
        require_evidence(ws, cells[6], round_context)
        result, evidence_path = _round_evidence(ws, cells[6], round_context)
        before_snapshot = _round_kernel_before_path(evidence_path, round_context)
        before_sha = sha256_file(before_snapshot)
        if not sha_exact(before_sha, best_sha):
            fail(
                "{} 的 kernel-before.py SHA {} 与当前 best 源码 SHA {} 不一致".format(
                    round_context, before_sha[:8], best_sha[:8]
                )
            )
        result_sha = _check_optimization_round_result(
            ws,
            result,
            decision,
            after_ms,
            round_context,
            operator_type,
        )
        if decision == "adopted":
            best_ms = after_ms
            best_sha = result_sha
            adopted_round_records.append(
                (round_context, evidence_path, result_sha)
            )

    attested = (
        sha_exact(best_sha, current_kernel_sha)
        or any(
            sha_match(strip_ticks(cells[2]), best_sha)
            for _, cells in baseline_fulltests
        )
    )
    if not attested:
        for _, evidence_path, _ in adopted_round_records:
            after_candidates = [
                evidence_path.parent / "kernel-after.py",
                evidence_path.parent / (evidence_path.stem + "-kernel-after.py"),
                evidence_path.with_name(evidence_path.stem + ".kernel-after.py"),
            ]
            if any(
                candidate.is_file()
                and sha_exact(sha256_file(candidate), best_sha)
                for candidate in after_candidates
            ):
                attested = True
                break
    if not attested:
        fail(
            "最终 best 源码 SHA {} 无法由当前 kernel、后续 full test 或 "
            "kernel-after.py 快照证实".format(best_sha[:8])
        )
    return "{}；模式 {} 已记录 {} 轮".format(note, opt_mode, len(rounds))


def check_qualityreview(ws):
    """独立可选检查：仅在用户显式调用 `gate.py qualityreview` 时校验质量审查落账。

    quality-review passed 记录存在且其 Evidence 路径存在；工作流不再自动
    经过本阶段（质量审查由用户显式发起）。
    """
    _, sections = read_iterations(ws)
    rows = milestone_rows(sections)

    qr_rows = [
        (index, cells)
        for index, cells in rows
        if normalize_stage(cells[1]).startswith(
            ("qualityreview", "quality-review", "quality review")
        )
        and status_of(cells) == "passed"
    ]
    if not qr_rows:
        fail(
            "缺少 quality-review passed 记录；如需代码质量审查，请由用户显式发起"
            "（catlass-python-code-review skill），完成子 Agent 审查、裁决修复与"
            "delta 复审后落账"
        )
    require_evidence(ws, qr_rows[-1][1][5], "quality-review")
    return "代码质量审查已执行"


def _check_benchmark_compute(ws):
    """普通 compute 保持原行为：none 也先完成既有 optimize，再跳过 benchmark。"""
    note = check_optimize(ws)
    _, digest = kernel_info(ws)
    _, sections = read_iterations(ws)
    rows = milestone_rows(sections)
    if not fulltest_rows(rows, digest, ALL_FULLTEST):
        fail(
            "缺少当前源码（{}）的全量测试 passed 记录（full test #1 / #2 / #3）；优化未采纳、"
            "kernel 未变化时可复用最近一次记录，采纳优化或质量修复改动了 kernel 的必须补跑 full test #3"
            "（无融合阶段时记全量测试 full test #2）".format(digest[:8])
        )

    if read_perf_demand(ws) != PERF_REQUESTED:
        return "{}；当前 kernel 全量测试通过，用户未要求性能，跳过 benchmark 与 profiling".format(
            note
        )

    benchmarks = [
        (index, cells)
        for index, cells in rows
        if normalize_stage(cells[1]).startswith("benchmark")
        and status_of(cells) == "passed"
        and sha_match(cells[2], digest)
    ]
    if not benchmarks:
        fail(
            "缺少当前源码（{}）的 benchmark passed 记录；benchmark 必须在真实设备执行".format(
                digest[:8]
            )
        )
    require_evidence(ws, benchmarks[-1][1][5], "benchmark")
    return "{}；全量测试与 benchmark 齐备".format(note)


def check_benchmark(ws):
    if not _communication_workflow(ws):
        return _check_benchmark_compute(ws)
    perf_requested = read_perf_demand(ws) == PERF_REQUESTED
    note = (
        check_optimize(ws)
        if perf_requested
        else "性能要求为 none，跳过 optimize 与 benchmark"
    )
    _, digest = kernel_info(ws)
    check_develop_structure(ws)
    _, sections = read_iterations(ws)
    rows = milestone_rows(sections)
    current_fulltests = fulltest_rows(rows, digest, ALL_FULLTEST)
    if not current_fulltests:
        fail(
            "缺少当前源码（{}）的全量测试 passed 记录（full test #1 / #2 / #3）；优化未采纳、"
            "kernel 未变化时可复用最近一次记录，采纳优化或质量修复改动了 kernel 的必须补跑 full test #3"
            "（无融合阶段时记全量测试 full test #2）".format(digest[:8])
        )
    fulltest_configs = None
    fulltest_reuse = None
    if read_operator_type(ws) in COMM_TYPES:
        data = evidence_json(ws, current_fulltests[-1][1][5], "full test")
        fulltest_configs = check_communication_result(
            data,
            "full test 证据",
            ws=ws,
            digest=digest,
            require_metrics=False,
            require_stress=True,
        )
        fulltest_reuse = communication_reuse_signature(data, "full test 证据")

    if read_perf_demand(ws) != PERF_REQUESTED:
        return "{}；当前 kernel 全量测试通过，用户未要求性能，跳过 benchmark 与 profiling".format(
            note
        )

    benchmarks = [
        (index, cells)
        for index, cells in rows
        if normalize_stage(cells[1]).startswith("benchmark")
        and status_of(cells) == "passed"
        and sha_match(cells[2], digest)
    ]
    if not benchmarks:
        fail(
            "缺少当前源码（{}）的 benchmark passed 记录；benchmark 必须在真实设备执行".format(
                digest[:8]
            )
        )
    require_evidence(ws, benchmarks[-1][1][5], "benchmark")
    if read_operator_type(ws) in COMM_TYPES:
        data = evidence_json(ws, benchmarks[-1][1][5], "benchmark")
        benchmark_configs = check_communication_result(
            data,
            "benchmark 证据",
            ws=ws,
            digest=digest,
            require_metrics=True,
            require_performance=True,
            require_stress=True,
            require_host_attribution=True,
            require_environment=True,
        )
        correctness_evidence = data.get("correctness_evidence")
        if correctness_evidence is not None:
            _, evidence_path, _ = check_file_binding(
                ws,
                correctness_evidence,
                "benchmark 证据.correctness_evidence",
            )
            expected_path = safe_workspace_path(
                ws,
                current_fulltests[-1][1][5],
                "当前 full test 证据路径",
            )
            if expected_path.is_dir():
                expected_path = expected_path / "result.json"
            if evidence_path.resolve() != expected_path.resolve():
                fail(
                    "benchmark 证据.correctness_evidence 必须指向当前 kernel 的 "
                    "full test 合并结果"
                )
            workload_count = len(data.get("workloads") or [])
            if (
                workload_count
                and correctness_evidence.get("cases") != workload_count
            ):
                fail(
                    "benchmark 证据.correctness_evidence.cases={} 与 workload 数 {} 不一致".format(
                        correctness_evidence.get("cases"), workload_count
                    )
                )
        benchmark_reuse = communication_reuse_signature(data, "benchmark 证据")
        if benchmark_reuse != fulltest_reuse:
            fail(
                "benchmark 复用协议证据 {} 与 full test {} 不一致；"
                "FT/Benchmark 必须使用同一通信状态契约".format(
                    benchmark_reuse, fulltest_reuse
                )
            )
        missing_configs = sorted(benchmark_configs - fulltest_configs)
        if missing_configs:
            fail(
                "benchmark 通信配置未在当前 full test 证据中验证: {}".format(
                    missing_configs
                )
            )
    return "{}；全量测试与 benchmark 齐备".format(note)


def _check_finish_compute(ws):
    """普通 compute 保持既有 finish 契约与提示。"""
    note = check_benchmark(ws)
    merge_note = check_merge_history(ws)
    text, sections = read_iterations(ws)
    _, digest = kernel_info(ws)
    rows = milestone_rows(sections)

    deferred = [
        "{}（{}）".format(strip_ticks(cells[1]), strip_ticks(cells[3]))
        for _, cells in rows
        if status_of(cells) == "deferred"
    ]
    if deferred:
        fail(
            "ITERATIONS.md 仍有 {} 条 deferred 里程碑: {}；finish 不允许推迟，必须在真实环境补跑并改为 "
            "passed".format(len(deferred), "、".join(deferred))
        )
    reviews = [
        (index, cells)
        for index, cells in rows
        if normalize_stage(cells[1]).startswith("finalreview")
        and status_of(cells) == "passed"
        and sha_match(cells[2], digest)
    ]
    if not reviews:
        fail("缺少当前源码（{}）的 final review passed 记录".format(digest[:8]))
    if "final verdict" not in text.lower():
        fail("ITERATIONS.md 缺少 Final Verdict 结论")
    return "{}；{}；可以交付".format(note, merge_note)


def check_finish(ws):
    if not _communication_workflow(ws):
        return _check_finish_compute(ws)
    check_develop_structure(ws)
    note = check_benchmark(ws)
    merge_note = check_merge_history(ws)
    text, sections = read_iterations(ws)
    _, digest = kernel_info(ws)
    rows = milestone_rows(sections)

    deferred = [
        "{}（{}）".format(strip_ticks(cells[1]), strip_ticks(cells[3]))
        for _, cells in rows
        if status_of(cells) == "deferred"
    ]
    if deferred:
        fail(
            "ITERATIONS.md 仍有 {} 条 deferred 里程碑: {}；finish 不允许推迟，必须在真实环境补跑并改为 "
            "passed".format(len(deferred), "、".join(deferred))
        )
    reviews = [
        (index, cells)
        for index, cells in rows
        if normalize_stage(cells[1]).startswith("finalreview")
        and status_of(cells) == "passed"
        and sha_match(cells[2], digest)
    ]
    if not reviews:
        fail("缺少当前源码（{}）的 final review passed 记录".format(digest[:8]))
    review_cells = reviews[-1][1]
    require_evidence(ws, review_cells[5], "final review")
    review_relative = strip_ticks(review_cells[5])
    if review_relative.lower() in ("", "-", "n/a"):
        fail("final review 必须提供真实报告路径")
    review_path = safe_workspace_path(
        ws, review_relative, "final review 证据"
    )
    if review_path.is_file() and not review_path.read_text(
        encoding="utf-8"
    ).strip():
        fail("final review 证据文件为空: {}".format(strip_ticks(review_cells[5])))
    verdict_lines = []
    for title, lines in sections:
        if title.strip().lower() == "final verdict":
            verdict_lines = [line for _, line in lines if line.strip()]
    if not verdict_lines:
        fail("ITERATIONS.md 缺少非空的 Final Verdict 结论")
    verdict_text = "\n".join(verdict_lines)
    verdict_lower = verdict_text.lower()
    failed_status = re.search(
        r"(?im)^\s*(?:[-*]\s*)?(?:(?:status|result|conclusion|verdict|状态|结论|交付状态)"
        r"\s*[:：]\s*)?(?:failed|fail)\s*[.!]?\s*$",
        verdict_text,
    )
    if failed_status or "未通过" in verdict_lower or "not passed" in verdict_lower:
        fail("Final Verdict 包含 failed/未通过 状态，不能交付")
    verdict_hashes = re.findall(r"[0-9a-fA-F]{8,64}", verdict_text)
    if not any(sha_match(token, digest) for token in verdict_hashes):
        fail(
            "Final Verdict 必须记录当前交付 kernel SHA-256（{}）".format(
                digest[:8]
            )
        )
    return "{}；{}；可以交付".format(note, merge_note)


CHECKS = {
    "design": check_design,
    "develop": check_develop,
    "fulltest": check_fulltest,
    "merge": check_merge,
    "optimize": check_optimize,
    "qualityreview": check_qualityreview,
    "benchmark": check_benchmark,
    "finish": check_finish,
}


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="catlass-python 工作流门禁检查（只读）"
    )
    parser.add_argument(
        "stage",
        choices=ORDER + ("qualityreview", "status"),
    )  # qualityreview：用户显式发起质量审查后的可选自检，不在主流程
    parser.add_argument("--workspace", default=".")
    args = parser.parse_args(argv)

    workspace = Path(args.workspace).resolve()
    if not workspace.is_dir():
        print("[gate] 工作区不存在: {}".format(workspace))
        return 1

    if args.stage == "status":
        failed = 0
        for name in ORDER:
            try:
                note = CHECKS[name](workspace)
                print("[gate] {:<9} PASS  {}".format(name, note))
            except GateError as exc:
                failed += 1
                print("[gate] {:<9} FAIL  {}".format(name, exc))
        return 1 if failed else 0

    try:
        note = CHECKS[args.stage](workspace)
    except GateError as exc:
        print("[gate] {} FAIL".format(args.stage))
        print("  - {}".format(exc))
        return 1
    print("[gate] {} PASS  {}".format(args.stage, note))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
