# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""C6 完整物理评价的工件复用；身份、内存缓存及证据检查沿用现有实现。

框架的持久 policy 缓存要求 ResearchSession/policy 记录，不能接收 C6 结果。
本模块只保存已完成评价的证据目录，不实现搜索、进度恢复或新的评分算法。
"""

from copy import deepcopy
import errno
import importlib.util
import json
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace
from uuid import uuid4

import simpy
import yaml

from accel_model.model.identity import stable_identity, file_identity
from accel_model.model.physical import PhysicalPlan
from accel_model.model.split.evaluation.protocol import EvaluationCache
from accel_model.model.split.operator.lowering import serialize_assignment
from accel_model.model.validation.provenance import provenance


_spec = importlib.util.spec_from_file_location(
    "_theory_reuse_checker", Path(__file__).with_name("check_evidence.py")
)
checker = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(checker)


class CacheError(RuntimeError):
    """缓存证据损坏或绑定不一致；不能静默当作有效结果或覆盖。"""


def safe_path(value):
    path = Path(value).absolute()
    if path.is_relative_to("/tmp") or path.resolve().is_relative_to("/tmp"):
        raise ValueError("禁止系统临时目录")
    return path.resolve()


def _plain(value):
    return json.loads(
        json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)
    )


def _save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False))


def _load(path):
    return checker.load_json(path.read_bytes())


def evaluation_identity(evaluator, assignment, case, source):
    """框架来源身份覆盖定义、硬件、执行数值契约、handler 与实际框架代码。"""
    model = evaluator.plan.materialize()
    return _plain(
        dict(
            protocol=1,
            case=case,
            source=source,
            provenance=provenance(evaluator.root, model),
            plan_signature=evaluator.plan.signature,
            assignment=serialize_assignment(assignment),
            available_groups=evaluator.available_groups,
            backend="physical_shared_simpy",
            scope="all_physical_engines",
            adapter={
                name: file_identity(Path(__file__).with_name(name))
                for name in (
                    "auto_partition.py",
                    "result_reuse.py",
                    "balance_search.py",
                    "check_evidence.py",
                )
            },
            runtime=dict(
                python=list(sys.version_info[:3]),
                simpy=simpy.__version__,
                yaml=yaml.__version__,
            ),
        )
    )


class ReuseStore:
    """每次使用都核对原始工件，再通过框架 EvaluationCache 复用评价对象。"""

    def __init__(self, directory, *, model_root, output, case, source, seal):
        self.root = safe_path(directory)
        for other in (safe_path(model_root), safe_path(output)):
            if (
                self.root == other
                or self.root.is_relative_to(other)
                or other.is_relative_to(self.root)
            ):
                raise ValueError("缓存目录须独立于模型和本次输出目录")
        self.root.mkdir(parents=True, exist_ok=True)
        self.case, self.source, self.seal = case, source, seal
        self.memory = EvaluationCache()
        self.hits = self.misses = self.stores = 0

    def identity(self, evaluator, assignment):
        return evaluation_identity(evaluator, assignment, self.case, self.source)

    def _read(self, directory, identity):
        """不执行模型，不信任保存的 audit 通过标记，也不改写原签名。"""
        try:
            if directory.is_symlink() or safe_path(directory).parent != self.root:
                raise ValueError("缓存条目不属于当前目录")
            if (directory / "entry.json").is_symlink() or safe_path(
                directory / "entry.json"
            ).parent != directory:
                raise ValueError("缓存入口路径不合法")
            manifest = _load(directory / "entry.json")
            key = stable_identity(identity)
            if (
                set(manifest)
                != {
                    "schema_version",
                    "key",
                    "identity",
                    "record_sha256",
                    "audit_sha256",
                }
                or type(manifest["schema_version"]) is not int
                or manifest["schema_version"] != 1
                or manifest["key"] != key
                or manifest["identity"] != identity
            ):
                raise ValueError("缓存身份或格式不匹配")
            # 固定工件名；所有文件在读取前检查链接和真实归属。
            names = (
                "record",
                "audit",
                "identity",
                "plan",
                "result",
                "trace",
                "projection",
                "summary",
                "observations",
            )
            for name in names:
                path = directory / (name + ".json")
                if (
                    path.is_symlink()
                    or safe_path(path).parent != directory
                    or not path.is_file()
                ):
                    raise ValueError("缓存工件缺失或路径不合法: " + name)
            if (
                file_identity(directory / "record.json") != manifest["record_sha256"]
                or file_identity(directory / "audit.json") != manifest["audit_sha256"]
            ):
                raise ValueError("缓存记录摘要不匹配")
            record = _load(directory / "record.json")
            expected = {name for name in names if name not in ("record", "audit")}
            if set(record["artifacts"]) != expected or any(
                record["artifacts"][name]["path"] != name + ".json" for name in expected
            ):
                raise ValueError("缓存工件清单不完整")
            audit = checker.check_document(record, directory)
            if audit["record_status"] != "consistent" or audit != _load(
                directory / "audit.json"
            ):
                raise ValueError("缓存证据检查失败")
            saved = _load(directory / "plan.json")
            plan = PhysicalPlan.from_mapping(json.loads(saved["document"]))
            result, trace = (
                _load(directory / "result.json"),
                _load(directory / "trace.json"),
            )
            if (
                plan.signature != saved["signature"]
                or plan.signature != identity["plan_signature"]
                or result["plan_signature"] != plan.signature
                or trace["plan_signature"] != plan.signature
                or _load(directory / "identity.json") != identity
                or result["assignment"] != identity["assignment"]
                or result["status"] != "evaluated"
                or result.get("cache_hit")
                or result["backend_attempted"] is not True
                or not result["result"]["feasible"]
                or result["cycles"] != result["result"]["total"]
                or result["checks"]["runtime"]["passed"] is not True
                or not all(
                    result["result"]["validation"][k]
                    for k in (
                        "assignment_coverage",
                        "instructions_complete",
                        "resources_released",
                    )
                )
            ):
                raise ValueError("缓存执行结果或物理计划绑定不一致")
            context = record["context"]
            if (
                context["case"] != identity["case"]
                or context["cost"] != identity["source"]
                or context["implementation"] != plan.signature
                or context["scope"] != "all_cores_shared"
            ):
                raise ValueError("缓存评价上下文不匹配")
            return result, trace, manifest
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise CacheError(f"拒绝缓存条目 {directory.name}: {error}") from error

    def lookup(self, evaluator, assignment):
        identity = self.identity(evaluator, assignment)
        evaluator.reuse_identity = identity
        key = stable_identity(identity)
        directory = self.root / key
        if not directory.exists() and not directory.is_symlink():
            self.misses += 1
            return None
        evidence, trace, manifest = self._read(directory, identity)
        self.hits += 1
        evaluator.evidence = deepcopy(evidence)
        evaluator.evidence.update(
            backend_attempted=False,
            cache_hit=True,
            reuse=dict(key=key, record_sha256=manifest["record_sha256"]),
        )
        evaluator.trace = trace
        evaluator.observations.append(evaluator.evidence)
        # 工件校验不能被内存命中绕过；EvaluationResult 的复用交给框架。
        reader = SimpleNamespace(
            cache_namespace=key,
            evaluate=lambda _: evaluator._result(assignment, evidence["result"]),
        )
        return self.memory.evaluate(key, reader, assignment)

    def publish(self, evaluator, assignment, evaluation):
        if not evaluation.feasible:
            return
        identity = self.identity(evaluator, assignment)
        if identity != evaluator.reuse_identity:
            raise CacheError("执行期间来源身份变化，拒绝保存评价")
        key = stable_identity(identity)
        destination = self.root / key
        if destination.exists():
            self._read(destination, identity)
            return
        staging = self.root / (".pending-" + uuid4().hex)
        staging.mkdir()
        try:
            _save(
                staging / "plan.json",
                dict(
                    document=evaluator.plan.document, signature=evaluator.plan.signature
                ),
            )
            _save(staging / "result.json", evaluator.evidence)
            _save(
                staging / "trace.json",
                dict(evaluator.trace, plan_signature=evaluator.plan.signature),
            )
            _save(staging / "identity.json", identity)
            # 固定候选的评价快照，不是一次新搜索，也不保存可恢复的任务预算。
            summary = dict(
                kind="fixed_evaluation_artifact",
                mode="evaluate",
                source_identity=self.source,
                case_identity=self.case,
                search_executed=False,
                parameter_names=[],
                actual_changes=[],
                budget=dict(records=[]),
                stop_reason="fixed_candidate_snapshot",
                limitations=["沿用原验证资格和冻结成本"],
            )
            _save(staging / "summary.json", summary)
            _save(staging / "observations.json", [evaluator.evidence])
            self.seal(staging, evaluator.evidence, summary, evaluator.plan)
            record = _load(staging / "record.json")
            record["artifacts"]["identity"] = dict(
                path="identity.json", sha256=file_identity(staging / "identity.json")
            )
            _save(staging / "record.json", record)
            audit = checker.check_document(record, staging)
            if audit["record_status"] != "consistent":
                raise CacheError("缓存封存证据未通过检查")
            _save(staging / "audit.json", audit)
            _save(
                staging / "entry.json",
                dict(
                    schema_version=1,
                    key=key,
                    identity=identity,
                    record_sha256=file_identity(staging / "record.json"),
                    audit_sha256=file_identity(staging / "audit.json"),
                ),
            )
            try:
                staging.rename(destination)
            except OSError as error:
                if error.errno not in (errno.EEXIST, errno.ENOTEMPTY):
                    raise
                self._read(destination, identity)
            else:
                self.stores += 1
            reader = SimpleNamespace(cache_namespace=key, evaluate=lambda _: evaluation)
            self.memory.evaluate(key, reader, assignment)
        finally:
            if staging.exists():
                shutil.rmtree(staging)

    def export_origin(self, output, evaluator):
        """在本次交付中保存命中来源；这是评价证据，不是 D3 的模型依赖包。"""
        identity = evaluator.reuse_identity
        source = self.root / stable_identity(identity)
        _, _, manifest = self._read(source, identity)
        target = output / "reuse_origin"
        target.mkdir()
        for path in source.iterdir():
            if path.name not in {
                name + ".json"
                for name in (
                    "entry",
                    "record",
                    "audit",
                    "identity",
                    "plan",
                    "result",
                    "trace",
                    "projection",
                    "summary",
                    "observations",
                )
            }:
                continue
            if path.is_symlink() or safe_path(path).parent != source:
                raise CacheError("复用来源路径不合法")
            (target / path.name).write_bytes(path.read_bytes())
        record = _load(target / "record.json")
        if (
            file_identity(target / "record.json") != manifest["record_sha256"]
            or checker.check_document(record, target)["record_status"] != "consistent"
        ):
            raise CacheError("导出复用来源时证据变化")

    def snapshot(self):
        return dict(
            enabled=True,
            hits=self.hits,
            misses=self.misses,
            stores=self.stores,
            memory_hits=self.memory.hits,
            memory_misses=self.memory.misses,
            scope="完成的物理评价；不恢复搜索进度或预算",
        )
