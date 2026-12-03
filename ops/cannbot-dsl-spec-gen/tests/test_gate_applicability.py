# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""门禁适用性：applies_when 域事实推导、not_applicable 分级、--stage 真选择、per_output 容差。"""

import json
import subprocess
import sys
from pathlib import Path

import yaml

import validate_spec

ROOT = Path(__file__).resolve().parent.parent
VALIDATOR = ROOT / "scripts" / "validate_spec.py"


def _minimal_spec(paradigms, symbols=None, error_codes=None, inputs=None):
    spec = {
        "op": {"paradigms": paradigms},
        "shape_constraints": {"symbols": symbols or {}},
        "boundary_conditions": [],
        "extreme_inputs": [],
    }
    if error_codes:
        spec["op"]["error_codes"] = error_codes
    if inputs is not None:
        spec["inputs"] = inputs
    return spec


class TestAppliesWhen:
    def setup_method(self):
        self.registries = validate_spec.load_registries()

    def test_kda_like_domain_marks_k_zero_not_applicable(self):
        # kda 类：K 维下界>=1、无报错语义——k_zero/k_mismatch 不适用
        spec = _minimal_spec(
            ["Contraction"], symbols={"K": {"kind": "dim", "range": [64, 8192]}}
        )
        res = validate_spec.stage_5(spec, self.registries)
        assert res.status == "PASS"
        na = [f for f in res.findings if f.severity == "not_applicable"]
        assert {f.rule_id for f in na} == {
            "boundary_min_set.requirement_not_applicable"
        }
        assert any("k_zero" in f.message for f in na)
        assert any("k_mismatch" in f.message for f in na)
        assert not any(f.severity == "info" for f in res.findings)

    def test_zero_lower_bound_keeps_candidate_prompt(self):
        # K 下界为 0：k_zero 适用→未写时仍给 info 提示；报错类仍 N/A
        spec = _minimal_spec(
            ["Contraction"], symbols={"K": {"kind": "dim", "range": [0, 8192]}}
        )
        res = validate_spec.stage_5(spec, self.registries)
        infos = [f for f in res.findings if f.severity == "info"]
        assert any("k_zero" in f.message for f in infos)
        assert any(
            "k_mismatch" in f.message and f.severity == "not_applicable"
            for f in res.findings
        )

    def test_declared_error_semantics_keeps_raises_candidate(self):
        spec = _minimal_spec(
            ["Contraction"],
            symbols={"K": {"kind": "dim", "range": [0, 8]}},
            error_codes=["shape_mismatch"],
        )
        res = validate_spec.stage_5(spec, self.registries)
        assert any(
            "k_mismatch" in f.message and f.severity == "info" for f in res.findings
        )

    def test_rank_zero_scalar_applicability(self):
        # rank_range 下界>0 → rank_zero_scalar 不适用
        spec = _minimal_spec(
            ["Reduction"],
            symbols={"N": {"kind": "dim", "range": [1, 128]}},
            inputs=[{"name": "x", "rank_range": [1, 8], "shape": {"symbolic": ["N"]}}],
        )
        res = validate_spec.stage_5(spec, self.registries)
        assert any(
            "rank_zero_scalar" in f.message and f.severity == "not_applicable"
            for f in res.findings
        )
        # rank_range 含 0 → 适用并提示
        spec["inputs"][0]["rank_range"] = [0, 8]
        res = validate_spec.stage_5(spec, self.registries)
        assert any(
            "rank_zero_scalar" in f.message and f.severity == "info"
            for f in res.findings
        )

    def test_not_applicable_never_fails_strict(self, tmp_path):
        spec = _minimal_spec(
            ["Contraction"], symbols={"K": {"kind": "dim", "range": [64, 8192]}}
        )
        p = tmp_path / "spec.yaml"
        p.write_text(yaml.safe_dump(spec), encoding="utf-8")
        r = subprocess.run(
            [
                sys.executable,
                str(VALIDATOR),
                str(p),
                "--stage",
                "5",
                "--strict",
                "--json",
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=30,
        )
        assert r.returncode == 0, r.stderr


class TestStageSelection:
    def test_unselected_eval_stage_not_executed(self, tmp_path):
        # 选一个非 evaluator stage：evaluator 子包根本不被调用
        spec = _minimal_spec(
            ["Reduction"], symbols={"N": {"kind": "dim", "range": [1, 8]}}
        )
        p = tmp_path / "spec.yaml"
        p.write_text(yaml.safe_dump(spec), encoding="utf-8")
        r = subprocess.run(
            [sys.executable, str(VALIDATOR), str(p), "--stage", "5", "--json"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=30,
        )
        out = json.loads(r.stdout)
        assert [s["stage_id"] for s in out["stages"]] == [5]

    def test_selected_subset_only_runs_those(self):
        r = subprocess.run(
            [
                sys.executable,
                str(VALIDATOR),
                str(ROOT / "examples/add/spec.yaml"),
                "--json",
                "--stage",
                "1",
                "--stage",
                "2",
                "--stage",
                "5",
                "--stage",
                "6",
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=60,
        )
        out = json.loads(r.stdout)
        assert [s["stage_id"] for s in out["stages"]] == [1, 2, 5, 6]


class TestPerOutput:
    def _spec(self, per_output=None, per_dtype=None):
        return {
            "dtype_policy": {
                "supported_combinations": [
                    {"outputs": {"y": "float32", "final_state": "float32"}}
                ]
            },
            "numerical_tolerance": {
                "per_dtype": per_dtype
                if per_dtype is not None
                else {"float32": {"rtol": 1e-4, "atol": 1e-5, "metric": "rel_err"}},
                **({"per_output": per_output} if per_output else {}),
            },
        }

    def test_per_output_covers_same_dtype_different_threshold(self):
        # final_state 专属阈值 —— lstm 场景的表达力
        spec = self._spec(
            per_output={
                "final_state": {"rtol": 2e-4, "atol": 2e-5, "metric": "rel_err"}
            }
        )
        res = validate_spec.stage_6(spec)
        assert res.status == "PASS"
        assert any(
            f.rule_id == "tolerance_coverage.per_output_in_use" for f in res.findings
        )

    def test_per_output_unknown_name_is_error(self):
        spec = self._spec(
            per_output={"typo_out": {"rtol": 1e-4, "atol": 1e-5, "metric": "rel_err"}}
        )
        res = validate_spec.stage_6(spec)
        assert res.status == "FAIL"
        assert any(
            f.rule_id == "tolerance_coverage.per_output_unknown_output"
            for f in res.findings
        )

    def test_uncovered_output_reports_name(self):
        spec = self._spec(
            per_dtype={"float16": {"rtol": 1e-3, "atol": 1e-3, "metric": "rel_err"}}
        )
        res = validate_spec.stage_6(spec)
        assert res.status == "FAIL"
        assert any("'y'" in f.message for f in res.findings)


class TestStage1PrecisionPolicies:
    """PR #1917 static schema and stage_1 checks for max_absolute and cosine_similarity."""

    @staticmethod
    def _add_example() -> dict:
        import yaml

        example = Path(__file__).resolve().parents[1] / "examples/add/spec.yaml"
        return yaml.safe_load(example.read_text(encoding="utf-8"))

    def test_max_absolute_and_cosine_similarity_pass_stage_1(self):
        spec = self._add_example()
        spec["numerical_tolerance"]["per_dtype"]["float32"] = {
            "metric": "max_absolute",
            "atol": 1,
        }
        spec["numerical_tolerance"]["per_dtype"]["float16"] = {
            "metric": "cosine_similarity",
            "min_similarity": 0.99,
        }
        res = validate_spec.stage_1(spec)
        assert res.status == "PASS", res.findings

    def test_max_absolute_rejects_nonfinite_atol_in_per_dtype_and_override(self):
        for atol in (float("nan"), float("inf")):
            spec = self._add_example()
            spec["numerical_tolerance"]["per_dtype"]["float32"] = {
                "metric": "max_absolute",
                "atol": atol,
            }
            res = validate_spec.stage_1(spec)
            assert res.status == "FAIL"
            assert any(
                f.field_path == "numerical_tolerance/per_dtype/float32/atol"
                for f in res.findings
            )

            spec2 = self._add_example()
            spec2["math_semantics"]["invariants"] = [
                {
                    "name": "fixed",
                    "kind": "elementwise_eq",
                    "value": 1,
                    "tolerance_override": {"metric": "max_absolute", "atol": atol},
                }
            ]
            res2 = validate_spec.stage_1(spec2)
            assert res2.status == "FAIL"
            assert any(
                f.field_path == "math_semantics/invariants/0/tolerance_override/atol"
                for f in res2.findings
            )

    def test_invariant_override_rejects_cosine_similarity(self):
        spec = self._add_example()
        spec["math_semantics"]["invariants"] = [
            {
                "name": "fixed",
                "kind": "elementwise_eq",
                "value": 1,
                "tolerance_override": {"metric": "cosine_similarity"},
            }
        ]
        res = validate_spec.stage_1(spec)
        assert res.status == "FAIL"
