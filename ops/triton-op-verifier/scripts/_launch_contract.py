#!/usr/bin/env python3
# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Licensed under CANN Open Software License Agreement Version 2.0.
# ----------------------------------------------------------------------------------------------------------
"""Pin the launch requirement once per task, independently of mutable config."""

import hashlib
import json
import os
import secrets
from pathlib import Path


LOCK = ".launch_contract.json"
DIGEST = "launch_contract_sha256"


def host_digest(explicit):
    """The owner sets this per task, never recover it from the working tree."""
    supplied = os.environ.get("CANNBOT_LAUNCH_SHA256")
    if supplied is not None and explicit is not None and supplied != explicit:
        raise ValueError("conflicting original launch contract digests")
    return supplied if supplied is not None else explicit


def _read(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"expected an object in {path.name}")
    return data


def _mode(data):
    single = data.get("single_launch_required")
    if type(single) is not bool or "max_kernel_launches" not in data:
        raise ValueError("missing or invalid single_launch_required / max_kernel_launches")
    limit = data["max_kernel_launches"]
    if (single and (type(limit) is not int or limit != 1)) or (not single and limit is not None):
        raise ValueError("invalid max_kernel_launches for launch requirement")
    return single


def pin(op: Path, single: bool, *, golden_device: str, legacy=False) -> str:
    """Freeze the original request in this task without changing project defaults."""
    if type(single) is not bool:
        raise ValueError("lock requires --single-launch-required true or false")
    if golden_device not in ("cpu", "npu"):
        raise ValueError("invalid golden_device")
    record = dict(task=op.name, nonce=secrets.token_hex(16), single_launch_required=single,
                  max_kernel_launches=1 if single else None, golden_device=golden_device,
                  managed=not legacy, legacy=legacy)
    raw = (json.dumps(record, sort_keys=True) + "\n").encode()
    with (op / LOCK).open("xb") as stream:
        stream.write(raw)
    return hashlib.sha256(raw).hexdigest()


def check_pin(op: Path, *, expected=None, device=None, digest=None, phase=None, host_digest=None):
    path = op / LOCK
    if not path.exists() and not path.is_symlink() and digest is None:
        return None
    if path.is_symlink() or not path.is_file():
        raise ValueError("missing or invalid frozen launch contract")
    raw = path.read_bytes()
    actual = hashlib.sha256(raw).hexdigest()
    if digest is not None and digest != actual:
        raise ValueError("frozen launch contract digest mismatch")
    record = json.loads(raw.decode("utf-8"))
    if (not isinstance(record, dict) or record.get("task") != op.name
            or type(record.get("managed")) is not bool or type(record.get("legacy")) is not bool):
        raise ValueError("invalid frozen launch contract")
    if not isinstance(record.get("nonce"), str) or not record["nonce"]:
        raise ValueError("missing launch contract nonce")
    if not record["legacy"]:
        if not record["managed"] or digest is None:
            raise ValueError("missing Phase 0 launch contract digest")
        if phase in ("precheck", "final") and host_digest != actual:
            raise ValueError("restore CANNBOT_LAUNCH_SHA256 or pass the original --launch-contract-sha256 from Phase 0")
    single = _mode(record)
    if expected is not None and expected is not single:
        raise ValueError("single_launch_required differs from the frozen task")
    # Locks from earlier versions have no reference device.
    if device is not None and record.get("golden_device", device) != device:
        raise ValueError("golden_device differs from the frozen task")
    return actual


def checked_task(op, digest):
    """Return the task identity and reference device for the two report producers."""
    if digest is None and not (op / LOCK).exists() and not (op / LOCK).is_symlink():
        return {}
    pre = _read(op / "precheck.json")
    contract = pre.get("delivery_contract", pre)
    if not isinstance(contract, dict) or contract.get("golden_device") not in ("npu", "cpu"):
        raise ValueError("invalid golden_device in delivery contract")
    for key in ("single_launch_required", "max_kernel_launches", "golden_device"):
        if key in pre and (type(pre[key]) is not type(contract.get(key)) or pre[key] != contract.get(key)):
            raise ValueError(f"conflicting delivery contract field: {key}")
    device = contract["golden_device"]
    actual = check_pin(op, digest=digest, expected=_mode(contract), device=device)
    if _read(op / "output" / "launch_path.json").get(DIGEST) != actual:
        raise ValueError("missing matching Phase 2 precheck")
    return {DIGEST: actual, "golden_device": device}


def check_stage(op: Path, single: bool, device: str, phase: str, host_digest, *, previous_digest=None):
    output = op / "output"
    anchor_path = output / ".baseline_anchor.json"
    anchor = _read(anchor_path) if anchor_path.is_file() else {}
    if DIGEST in anchor and not isinstance(anchor[DIGEST], str):
        raise ValueError("invalid launch contract digest in baseline anchor")
    frozen = anchor.get(DIGEST)
    if host_digest is not None and frozen != host_digest:
        raise ValueError("baseline anchor does not match the original launch contract")
    if previous_digest is not None and frozen is None and (op / LOCK).is_file():
        if _read(op / LOCK).get("legacy") is not True:
            raise ValueError("missing launch contract digest in baseline anchor")
    if previous_digest is not None and frozen is not None and previous_digest != frozen:
        raise ValueError("prior launch contract differs from baseline anchor")
    digest = check_pin(op, expected=single, device=device, digest=frozen if frozen is not None else previous_digest,
                       phase=phase, host_digest=host_digest)
    if digest is None and phase == "precheck":
        # Standalone callers without Phase 0 pin the first valid G1 only.
        digest = pin(op, single, golden_device=device, legacy=True)
    return digest
