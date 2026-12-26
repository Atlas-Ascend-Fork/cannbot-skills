# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
import atexit
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]


def catlass_rglob(pattern):
    return sorted(
        p
        for p in ROOT.rglob(pattern)
        if p.relative_to(ROOT).parts[0].startswith("catlass-python-")
    )


SKILLS = (
    "catlass-python-workflow",
    "catlass-python-design",
    "catlass-python-develop",
    "catlass-python-bench",
    "catlass-python-optimize",
    "catlass-python-knowledge",
    "catlass-python-knowledge-upgrade",
)
REMOVED_SCRIPTS = (
    "develop_state.py",
    "optimize_state.py",
    "bench.py",
    "verification.py",
    "validate_reference.py",
    "record_knowledge.py",
    "upgrade_state.py",
    "gen_api_matrix.py",
    "diff_api_matrix.py",
    "check_knowledge.py",
    "drift_report.py",
    "resolve_examples.py",
)


def skill_text(name):
    text = (ROOT / name / "SKILL.md").read_text(encoding="utf-8")
    if name == "catlass-python-develop":
        references = ROOT / name / "references"
        if references.is_dir():
            for path in sorted(references.glob("*.md")):
                text += "\n" + path.read_text(encoding="utf-8")
    return text


def test_seven_skills_and_entry_docs_exist():
    for name in SKILLS:
        path = ROOT / name / "SKILL.md"
        assert path.is_file(), name
        assert path.read_text(encoding="utf-8").strip(), name


def test_only_gate_script_remains_under_skills():
    scripts = sorted(
        path.relative_to(ROOT).as_posix() for path in catlass_rglob("scripts")
    )
    assert scripts == ["catlass-python-workflow/scripts"]
    python_files = sorted(
        path.relative_to(ROOT).as_posix() for path in catlass_rglob("*.py")
    )
    # 只有门禁脚本会自动执行；templates 下的骨架脚本是待复制模板，不参与自动执行。
    assert python_files == [
        "catlass-python-develop/templates/skeleton_gemm.py",
        "catlass-python-develop/templates/skeleton_profile.py",
        "catlass-python-workflow/scripts/gate.py",
        "catlass-python-workflow/tests/test_catlass_python_skills.py",
    ]


def test_catccos_workflow_contracts_stay_in_knowledge_repo():
    copied = sorted(
        path.relative_to(ROOT).as_posix()
        for path in ROOT.rglob("catccos-*")
        if path.is_file() and path.relative_to(ROOT).parts[0].startswith("catlass-python-")
    )
    assert copied == []


@pytest.mark.parametrize("name", SKILLS)
def test_skill_keeps_auto_execution_and_timeout_guidance(name):
    text = skill_text(name)
    assert "自动执行" in text
    assert "超时纪律" in text


def test_docs_do_not_reference_removed_script_paths_or_state_file():
    paths = sorted(catlass_rglob("*.md"))
    for path in paths:
        relative = path.relative_to(ROOT).as_posix()
        text = path.read_text(encoding="utf-8")
        for script in REMOVED_SCRIPTS:
            assert "scripts/{}".format(script) not in text, (relative, script)
        assert "state.json" not in text, relative


def test_entry_and_workflow_drop_machine_gates():
    for relative in ("catlass-python-workflow/SKILL.md",):
        text = (ROOT / relative).read_text(encoding="utf-8")
        assert "G0" not in text, relative
        assert "G2 状态机" not in text, relative
        assert "next_action" not in text, relative


def test_workflow_requires_real_execution_evidence():
    text = skill_text("catlass-python-workflow")
    assert "真实执行记录" in text
    assert "blocked" in text
    assert "ITERATIONS.md" in text


def test_bench_skill_requires_self_written_measurement_script():
    text = skill_text("catlass-python-bench")
    assert "本版本不提供 `bench.py`" in text
    assert "performance.candidate.mean_ms" in text
    assert "torch.npu.Event" in text


def test_optimize_skill_uses_text_ledger():
    text = skill_text("catlass-python-optimize")
    assert "Performance Rounds" in text
    assert "2~3 轮" in text
    assert "上限 3 轮" in text
    assert "至少三轮" not in text
    assert "early_stop: skeleton_ratio >= 0.80" in text
    assert "MFU ≥ 90%" not in text
    assert "required_improvement" in text
    assert "Stall 与停止条件" in text
    assert "知识沉淀" in text
    assert "Gotchas" in text


def test_workflow_shares_early_stop_exception():
    text = (ROOT / "catlass-python-workflow" / "SKILL.md").read_text(encoding="utf-8")
    assert "skeleton_ratio" in text


def test_optimize_skill_requires_structural_delta():
    text = skill_text("catlass-python-optimize")
    assert "结构差异对照" in text
    assert "原始 golden" in text
    assert "单变量消融" in text
    assert "not measured" in text
    assert "骨架 GEMM 的比值" in text

    template = (ROOT / "catlass-python-optimize/templates/ITERATIONS.md").read_text(
        encoding="utf-8"
    )
    assert "## Structural Delta" in template
    assert "Golden / 主参考样例" in template
    assert "不得作为优化轴依据" in template


def test_design_and_develop_cover_single_kernel_merge():
    design = skill_text("catlass-python-design")
    assert "structural_verdict" in design
    assert "merge_required" in design
    develop = skill_text("catlass-python-develop")
    assert "merge_required" in develop
    assert "multi_kernel_to_single_kernel" in develop

    text = kb_card("optimizations/multi_kernel_to_single_kernel.md")
    assert "cross_flag" in text
    assert "空核必须到达每个栅栏" in text
    assert "SyncAll<false>()" in text


def test_develop_skill_prescreens_tiles_before_measuring():
    text = skill_text("catlass-python-develop")
    assert "解析预筛" in text
    assert "实跑不超过 3 组" in text
    assert "至少测 3 组" not in text
    assert "--dry-run" in text
    assert "有效 MTE2 带宽" in text

    template = (ROOT / "catlass-python-develop/templates/gemm_pipelined.md").read_text(
        encoding="utf-8"
    )
    assert "预测比值" in template
    assert "至少扫 3 组" not in template


def test_skeleton_template_uses_explicit_mutex():
    template = (ROOT / "catlass-python-develop/templates/gemm_pipelined.md").read_text(
        encoding="utf-8"
    )
    assert "tla.mutex" in template
    assert 'auto_sync="v0"' not in template
    assert "matmul_exp_scale_ub" in template

    text = skill_text("catlass-python-develop")
    assert "只允许用 `tla.mutex`" in text
    assert "自检第 8 项" in text
    assert "核内同步沿用骨架的 `tla.mutex`" in text
    assert "cross_flag" in text
    assert "块映射是否按整除规则算出" in text
    assert "时把 `sn = nn` 一并纳入候选" in text
    assert "唯一豁免：主参考样例本身不使用 mutex" in text

    optimize = skill_text("catlass-python-optimize")
    assert "不得更换同步原语" in optimize


def test_workflow_skills_require_actual_shape_slot_and_stress_coverage():
    design = communication_stage_text("catlass-python-design")
    for phrase in (
        "实际 workload 并行度与通信覆盖",
        "W×S-1 / W×S / W×S+1",
        "4 KiB",
        "4–8 MiB",
        "origin=agent_supplemented",
    ):
        assert phrase in design, phrase

    develop = communication_stage_text("catlass-python-develop")
    for phrase in (
        "实际 workload 并行度与通信覆盖",
        "128×128",
        "128×256",
        "swizzle",
        "perf_counter_ns",
        "partial_c.fill",
        "不得在轮间额外插入",
        "100 次连续调用",
        "随机 rank 延迟",
        "对称窗口切换",
        "越界写保护",
    ):
        assert phrase in develop, phrase

    optimize = communication_stage_text("catlass-python-optimize")
    for phrase in (
            "优化第一轮开始前必须重新核对真实 workload",
        "放大 shape",
        "第二槽",
        "measured_ms",
        "100 次连续调用",
        "post-call",
        "skeleton_ratio_evidence",
        "kernel-before.py",
        "kernel-after.py",
    ):
        assert phrase in optimize, phrase


def test_bench_skill_requires_four_baselines_and_measured_host_breakdown():
    bench = communication_stage_text("catlass-python-bench")
    for phrase in (
        "Host 关键路径",
        "性能对标基线",
        "独立 Golden",
        "原始生成版本",
        "官方同精度 Python DSL",
        "官方 C++ 高性能实现",
        "cross_config_reference",
        "host_attribution",
        "perf_counter_ns",
        "无额外轮间屏障",
        "inter_call_barrier",
        "calls",
        "records",
        "environment.warmup/trials",
        "peak_source",
        "HBM",
        "Profiling",
        "CSV",
    ):
        assert phrase in bench, phrase

    canonical = "\n".join(
        (
            kb_card("guides/multi_rank_validation_and_profiling.md"),
            (
                _kb_references_root()
                / "catccos-verification-and-profiling.md"
            ).read_text(encoding="utf-8"),
        )
    )
    for phrase in (
        "partial_c.fill",
        "DLPack",
        "dist.barrier()",
        "perf_counter_ns",
        "ablation",
    ):
        assert phrase in canonical, phrase

    catalog = (
        _kb_references_root() / "catccos-sample-catalog.md"
    ).read_text(encoding="utf-8")
    for phrase in (
        "matmul_reduce_scatter.py",
        "dtype-a bf16",
        "dtype-b bf16",
        "dtype-c f32",
    ):
        assert phrase in catalog, phrase

    workflow = communication_stage_text("catlass-python-workflow")
    for phrase in (
            "递归不得含 failed",
        "复算",
        "rank_times_ms",
        "官方同精度 Python DSL",
        "host_attribution.mode=measured",
        "100 次连续调用",
        "第二槽",
        "bundle_sha256",
        "required_matched_ratio",
        "kernel-before.py",
            "L0A/L0B 物理容量各 64 KiB",
    ):
        assert phrase in workflow, phrase


def test_templates_record_workload_coverage_host_breakdown_and_baselines():
    design = (_kb_references_root() / "catccos-design-template.md").read_text(
        encoding="utf-8"
    )
    assert "实际 Workload 并行度与通信覆盖" in design
    assert "每 AIV 任务/槽位" in design
    assert "W×S-1 / W×S / W×S+1" in design

    matrix = (
        _kb_references_root() / "catccos-reference-matrix.md"
    ).read_text(encoding="utf-8")
    for phrase in (
        "独立 Golden",
        "原始生成版本",
        "官方同精度 Python DSL",
        "官方 C++ 高性能实现",
        "cross_config_reference",
        "inter_call_barrier",
    ):
        assert phrase in matrix, phrase
    assert "## 2. Host 关键路径" in matrix
    assert "measured_ms" in matrix
    assert "## 3. 无额外轮间屏障的连续压力" in matrix
    canonical = communication_knowledge_text()
    assert "GEMM-only" in canonical
    assert "子实验" in canonical


def test_catccos_commit_pin_and_host_method_rule_are_documented():
    commit = "d6d5197547b518ebb43083ef16a979e89341448e"
    patch = (
        _kb_references_root() / "catccos-workflow-patch.md"
    ).read_text(encoding="utf-8")
    bench = patch
    matrix = (
        _kb_references_root() / "catccos-reference-matrix.md"
    ).read_text(encoding="utf-8")
    for text in (bench, matrix):
        assert "references/catccos-verification-and-profiling.md" in text
    canonical = communication_knowledge_text()
    for text in (canonical,):
        assert "method_note" in text
        assert "perf_counter_ns" in text
        assert "ablation" in text
    assert "混用" in canonical and "不可直接相加" in canonical
    manifest = json.loads(
        (
            _kb_references_root() / "catccos-source-manifest.json"
        ).read_text(encoding="utf-8")
    )
    assert manifest["source_commit"] == commit

    workflow = patch
    assert "catccos/archive/refs/heads/dsl.zip" in workflow
    assert "catccos-workflow-patch.md" in skill_text("catlass-python-workflow")
    assert "catccos/archive/refs/heads/master.zip" not in workflow
    assert "catccos-source-manifest.json" in workflow
    assert "source_commit" in workflow
    assert "SHA-256" in workflow
    assert "gate.py design" in workflow

    knowledge = skill_text("catlass-python-knowledge")
    index = (
        _kb_references_root() / "catccos-index.md"
    ).read_text(encoding="utf-8")
    assert "docs/zh/dsl/" in index
    assert "可恢复的知识缺口" in index


def test_communication_learned_query_and_shape_adaptive_contracts():
    knowledge = skill_text("catlass-python-knowledge")
    assert "references/catccos-index.md" in knowledge
    assert "references/catccos-query-vocabulary.yaml" in knowledge
    assert "references/catccos-learned-entry.md" in knowledge

    learned = (
        _kb_references_root() / "catccos-learned-entry.md"
    ).read_text(encoding="utf-8")
    for field in (
        "world_size",
        "topology",
        "transport",
        "qp",
        "message_bytes",
        "ascend_catccos_version",
        "shmem_version",
    ):
        assert "`{}`".format(field) in learned, field
    assert "全部 rank" in learned
    assert "最慢 rank" in learned

    standards = (
        ROOT
        / "catlass-python-knowledge"
        / "references"
        / "learned-entry-standards.md"
    ).read_text(encoding="utf-8")
    template = (
        ROOT
        / "catlass-python-knowledge"
        / "templates"
        / "learned-entry.md"
    ).read_text(encoding="utf-8")
    assert "通信算子追加" not in standards
    assert "world_size:" not in template

    optimize = skill_text("catlass-python-optimize")
    assert "shape_adaptive_evidence" not in optimize
    assert "Shape 自适应" not in optimize
    contract = (
        _kb_references_root() / "catccos-verification-and-profiling.md"
    ).read_text(encoding="utf-8")
    assert "Shape 自适应" in contract
    assert "shape_adaptive_evidence" in contract
    assert "留出 shape" in contract


def test_templates_for_text_workflow_exist():
    expected = (
        "catlass-python-design/templates/DESIGN.md",
        "catlass-python-develop/templates/ITERATIONS.md",
        "catlass-python-develop/templates/skeleton_gemm.py",
        "catlass-python-develop/templates/skeleton_profile.py",
        "catlass-python-develop/templates/skeleton_spec.json",
        "catlass-python-optimize/templates/ITERATIONS.md",
        "catlass-python-bench/templates/workload.jsonl",
        "catlass-python-bench/templates/definition.json",
        "catlass-python-bench/templates/solution.json",
        "catlass-python-knowledge/templates/learned-entry.md",
        "catlass-python-knowledge-upgrade/templates/UPGRADE_REPORT.md",
        "catlass-python-knowledge-upgrade/templates/PR_CHECKLIST.md",
    )
    for relative in expected:
        assert (ROOT / relative).is_file(), relative


def test_skeleton_runner_is_shipped_as_template():
    runner = (ROOT / "catlass-python-develop/templates/skeleton_profile.py").read_text(
        encoding="utf-8"
    )
    assert "--dry-run" in runner
    assert "--ledger-row" in runner
    assert "skeleton_spec.json" in runner
    assert "skeleton_calibration.json" in runner
    assert "def _pick_round" in runner
    assert "Step Id" in runner
    assert "fallback" in runner
    assert "--dummy" in runner
    # 驱动器必须自带 profile 匹配、四段时间模型、流水强度淘汰与 DoD 判定。
    assert "--kernel-hint" in runner
    assert "hint_hit" in runner
    assert "pred_mte1_ms" in runner
    assert "流水强度不足" in runner
    assert "bandwidth-bound" in runner
    assert "failed (serial pipeline)" in runner
    # A/B 转置视图由 spec 的 layout_a / layout_b 驱动，kernel 不加分支。
    assert "layout_b" in runner
    assert "ColumnMajor" in runner

    kernel = (ROOT / "catlass-python-develop/templates/skeleton_gemm.py").read_text(
        encoding="utf-8"
    )
    assert "tla.mutex" in kernel
    assert "auto_sync=" not in kernel
    assert "cross_flag(" not in kernel
    assert "pipe_barrier(" not in kernel

    text = skill_text("catlass-python-develop")
    assert "脚本骨架随模板发布" in text
    assert "skeleton_profile.py" in text
    assert "skeleton_spec.json" in text


def test_no_gate_only_templates_remain():
    removed = (
        "catlass-python-develop/templates/state.json",
        "catlass-python-develop/templates/test-report.json",
        "catlass-python-develop/templates/focused-test-result.json",
        "catlass-python-develop/references/verification-reuse.md",
        "catlass-python-optimize/templates/proposal.json",
        "catlass-python-optimize/templates/round-result.json",
        "catlass-python-optimize/templates/final-result.json",
    )
    for relative in removed:
        assert not (ROOT / relative).exists(), relative


def test_extension_preserves_legacy_compute_none_performance_guidance():
    bench = skill_text("catlass-python-bench")
    assert "声明 `none`\n> 时不执行 benchmark 与 profiling" in bench
    assert "普通 compute\n> 在 `none` 时仍完成既有 optimize" not in bench

    design = skill_text("catlass-python-design")
    assert "optimize 后验收全量测试" in design
    assert "普通 compute 仍完成既有 optimize" not in design

    develop = skill_text("catlass-python-develop")
    assert "`none` 时当前 kernel\n  全量测试通过后直接 finish" in develop

    optimize = skill_text("catlass-python-optimize")
    assert "声明 `none` 时当前 kernel 全量测试通过后直接 finish" in optimize

    workflow = skill_text("catlass-python-workflow")
    assert "`none` 时跳过并直接\nfinish" in workflow


def test_stage_sequence_is_consistent_between_workflow_and_develop():
    sequence = "skeleton → implement（自然多 kernel）→ focused test → full test #1"
    assert sequence in skill_text("catlass-python-workflow")
    assert sequence in skill_text("catlass-python-develop")


def test_tolerance_standard_has_single_source_of_truth():
    bench = skill_text("catlass-python-bench")
    assert "abs(candidate-reference) <= max_atol + max_rtol * abs(reference)" in bench
    assert "required_matched_ratio" in bench
    assert "tolerance 的字段语义" in skill_text("catlass-python-design")
    assert "tolerance 规则" in skill_text("catlass-python-develop")


def test_full_test_is_mandatory_sharded():
    for name in ("catlass-python-workflow", "catlass-python-develop"):
        assert "必须分 2~5 片" in skill_text(name)


def test_bench_restores_device_retry_rule():
    assert "换卡重试一次" in skill_text("catlass-python-bench")


def _kb_root():
    env = os.environ.get("CANNBOT_KNOWLEDGE_ROOT")
    candidates = []
    if env:
        candidates.append(Path(env))
    candidates.append(ROOT.parents[2] / "cannbot-knowledge" / "knowledge")
    candidates.append(Path.home() / ".cannbot" / "cannbot-knowledge" / "knowledge")
    for candidate in candidates:
        base = candidate if candidate.name == "knowledge" else candidate / "knowledge"
        if any(
            (base / "ops" / name / "index.md").is_file()
            for name in ("catlass-dsl", "catlass-python")
        ):
            return base
    return None


def kb_card(relative):
    root = _kb_root()
    if root is None:
        pytest.skip("cannbot-knowledge not found; set CANNBOT_KNOWLEDGE_ROOT")
    if not relative.startswith("ops/"):
        relative = "ops/catlass-dsl/" + relative
    path = root / relative
    assert path.is_file(), path
    return path.read_text(encoding="utf-8")


def _kb_references_root():
    root = _kb_root()
    if root is None:
        pytest.skip("cannbot-knowledge not found; set CANNBOT_KNOWLEDGE_ROOT")
    references = root.parent / "references"
    assert references.is_dir(), references
    return references


def communication_knowledge_text():
    refs = _kb_references_root()
    return "\n".join(
        (
            kb_card("guides/multi_rank_communication_patterns.md"),
            kb_card("guides/multi_rank_validation_and_profiling.md"),
            kb_card("guides/mega_moe_capability_matrix.md"),
            kb_card("guides/operator_playbooks/moe/mega_moe.md"),
            kb_card("optimizations/megamoe_scheduling_and_resource_tuning.md"),
            (refs / "catccos-verification-and-profiling.md").read_text(
                encoding="utf-8"
            ),
            (refs / "catccos-reference-matrix.md").read_text(encoding="utf-8"),
            (refs / "catccos-maintenance.md").read_text(encoding="utf-8"),
            (refs / "catccos-design-template.md").read_text(encoding="utf-8"),
            (refs / "catccos-workflow-patch.md").read_text(encoding="utf-8"),
        )
    )


def communication_stage_text(name):
    texts = [skill_text(name), communication_knowledge_text()]
    templates = {
        "catlass-python-develop": (
            "catlass-python-develop/templates/ITERATIONS.md",
        ),
        "catlass-python-optimize": (
            "catlass-python-optimize/templates/ITERATIONS.md",
        ),
    }
    for relative in templates.get(name, ()):
        texts.append((ROOT / relative).read_text(encoding="utf-8"))
    return "\n".join(texts)


def test_knowledge_paths_referenced_by_skills_exist():
    pattern = re.compile(r"`(knowledge/ops/catlass-dsl/[A-Za-z0-9_./-]+)`")
    seen = 0
    for name in SKILLS:
        text = skill_text(name)
        for target in pattern.findall(text):
            root = _kb_root()
            if root is None:
                pytest.skip("cannbot-knowledge not found; set CANNBOT_KNOWLEDGE_ROOT")
            prefix_len = len("knowledge/")
            path = root / target[prefix_len:]
            assert path.exists() or path.with_suffix(".md").exists(), (name, target)
            seen += 1
    assert seen > 0


GATE = ROOT / "catlass-python-workflow" / "scripts" / "gate.py"
SOLUTION_SOURCE = "def run(x):\n    return x\n"
SYNTHETIC_CATCCOS_COMMIT = "d6d5197547b518ebb43083ef16a979e89341448e"
SYNTHETIC_CATCCOS_README = b"synthetic catccos snapshot\n"
_GATE_SYNTHETIC_KNOWLEDGE = None


def build_gate_knowledge_fixture(root, files=None):
    files = files or {"README.md": SYNTHETIC_CATCCOS_README}
    references = root / "references"
    references.mkdir(parents=True, exist_ok=True)
    entries = [
        {
            "path": relative,
            "sha256": hashlib.sha256(content).hexdigest(),
            "topics": ["test"],
        }
        for relative, content in sorted(files.items())
    ]
    manifest = {
        "schema_version": 1,
        "source_repo": "https://gitcode.com/cann/catccos",
        "source_commit": SYNTHETIC_CATCCOS_COMMIT,
        "files": entries,
    }
    index = {
        "source_commit": SYNTHETIC_CATCCOS_COMMIT,
        "python_dsl": {"samples": []},
        "communication_samples": [],
    }
    references.joinpath("catccos-source-manifest.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )
    references.joinpath("catccos-sample-index.json").write_text(
        json.dumps(index), encoding="utf-8"
    )
    return root


def _gate_env():
    global _GATE_SYNTHETIC_KNOWLEDGE
    env = os.environ.copy()
    env.setdefault("PYTHONUTF8", "1")
    knowledge_root = _kb_root()
    if knowledge_root is not None:
        env.setdefault("CANNBOT_KNOWLEDGE_ROOT", str(knowledge_root.parent))
        return env
    if _GATE_SYNTHETIC_KNOWLEDGE is None:
        root = Path(tempfile.mkdtemp(prefix="cannbot-skills-gate-kb-"))
        build_gate_knowledge_fixture(root)
        atexit.register(shutil.rmtree, str(root), True)
        _GATE_SYNTHETIC_KNOWLEDGE = root
    env["CANNBOT_KNOWLEDGE_ROOT"] = str(_GATE_SYNTHETIC_KNOWLEDGE)
    return env


def run_gate(stage, workspace, env=None):
    process_env = _gate_env()
    if env:
        process_env.update(env)
    return subprocess.run(
        [sys.executable, str(GATE), stage, "--workspace", str(workspace)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=process_env,
    )


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_design(
    workspace,
    dev_count=30,
    mode="remote-connected",
    perf="requested",
    workload_count=1,
    workload_origin="user",
):
    reference = "import torch\n\n\ndef run(x):\n    return x + 1\n"
    write(workspace / "reference.py", reference)
    definition = {
        "name": "op",
        "axes": {},
        "inputs": {"x": {"shape": [4], "dtype": "float32"}},
        "outputs": {"out": {"shape": [4], "dtype": "float32"}},
        "reference": reference,
    }
    write(workspace / "definition.json", json.dumps(definition))
    workload = [
        {
            "uuid": "case-{:04d}".format(index),
            "inputs": {"x": [1, 2, 3, 4]},
            "origin": workload_origin,
        }
        for index in range(workload_count)
    ]
    write(
        workspace / "workload.jsonl",
        "\n".join(json.dumps(row) for row in workload) + "\n",
    )
    dev = []
    for index in range(dev_count):
        if index < workload_count:
            uuid = "case-{:04d}".format(index)
            row = {
                "uuid": uuid,
                "inputs": {"x": [1, 2, 3, 4]},
                "origin": workload_origin,
            }
            if workload_origin == "user":
                row["source"] = uuid
            dev.append(row)
        else:
            dev.append(
                {
                    "uuid": "extra-{:04d}".format(index - workload_count),
                    "inputs": {"x": [1, 2, 3, 4]},
                    "origin": "agent_supplemented",
                }
            )
    write(
        workspace / "workload_dev.jsonl",
        "\n".join(json.dumps(row) for row in dev) + "\n",
    )
    design = "# Design\n\nDSL 版本：2.3.0\n\n"
    if mode:
        design += "执行模式：{}\n\n".format(mode)
    if perf:
        design += "性能要求：{}\n\n".format(perf)
    design += "merge_required: false\n\n"
    design += "benchmark: python tools/bench_local.py\n\n"
    for name in (
        "reference.py",
        "definition.json",
        "workload.jsonl",
        "workload_dev.jsonl",
    ):
        design += "{}: {}\n".format(name, digest(workspace / name))
    write(workspace / "DESIGN.md", design)


def build_workspace(workspace, mode="remote-connected", perf="requested"):
    build_design(workspace, mode=mode, perf=perf)
    write(workspace / "solution.py", SOLUTION_SOURCE)
    solution = {
        "name": "op",
        "definition": "op",
        "author": "tester",
        "description": "gate fixture",
        "spec": {
            "languages": ["python"],
            "target_hardware": ["LOCAL"],
            "entry_point": "solution.py::run",
            "destination_passing_style": False,
        },
        "sources": [{"path": "solution.py", "content": SOLUTION_SOURCE}],
    }
    write(workspace / "solution.json", json.dumps(solution))
    kernel = digest(workspace / "solution.py")
    for name in (
        "skeleton.log",
        "focused.log",
        "fulltest1.json",
        "fulltest2.json",
        "bench.json",
        "review.md",
    ):
        write(workspace / "evidence" / name, "ok\n")
    for name in ("round-1.json", "round-2.json", "round-3.json"):
        write(
            workspace / "evidence" / name,
            json.dumps(
                {
                    "status": "passed",
                    "solution": {"source_sha256": kernel},
                }
            ),
        )
    rows = [
        "| 1 | skeleton | {0} | compile | passed | evidence/skeleton.log |".format(
            kernel
        ),
        "| 2 | focused test | {0} | run | passed | evidence/focused.log |".format(
            kernel
        ),
        "| 3 | full test #1 | {0} | run | passed | evidence/fulltest1.json |".format(
            kernel
        ),
    ]
    write(
        workspace / "ITERATIONS.md",
        "# Iteration Log\n\n## Milestones\n\n"
        "| Iter | Stage | Kernel SHA256 | Command | Result | Evidence |\n"
        "|---|---|---|---|---|---|\n" + "\n".join(rows) + "\n",
    )
    return kernel


def write_stress_fixture(workspace, uuid="comm-001", *, world_size=2, calls=100):
    relative = (
        Path("evidence/stress") / "{}.json".format(uuid)
    ).as_posix()
    shapes = ("2x64x32", "2x128x64")
    windows = ("slot0", "slot1")
    records = []
    for index in range(calls):
        records.append(
            {
                "call": index,
                "status": "passed",
                "shape": shapes[index % len(shapes)],
                "window": windows[index % len(windows)],
                "path": "fast" if index % 2 else "standard",
                "delay_rank": 1 if index % 3 == 0 else 0,
                "second_slot": index % 2 == 1,
                "wrap": index % 5 == 4,
                "window_rebuild": index == calls // 2,
                "exception_recovery": index == calls - 1,
                "sentinel_passed": True,
                "overwrite_check_passed": True,
                "oob_check_passed": True,
                "inter_call_barrier": False,
                "ranks": [
                    {
                        "rank": rank,
                        "status": "passed",
                        "meta_ok": True,
                        "meta_bounds_ok": True,
                        "sentinel_ok": True,
                        "overwrite_ok": True,
                        "route_counts_ok": True,
                        "count_ok": True,
                        "bad_elements": 0,
                        "matched_ratio": 1.0,
                        "rank_sync_count": 2,
                        "expected_count": 2,
                    }
                    for rank in range(world_size)
                ],
            }
        )
    path = workspace / relative
    write(
        path,
        json.dumps(
            {
                "status": "passed",
                "calls": calls,
                "records": records,
            }
        ),
    )
    return {
        "status": "passed",
        "calls": calls,
        "inter_call_barrier": False,
        "random_rank_delay": True,
        "shape_switch": True,
        "symmetric_window_switch": True,
        "fast_path": True,
        "second_slot": True,
        "window_rebuild": True,
        "exception_recovery": True,
        "sentinel_passed": True,
        "overwrite_check_passed": True,
        "oob_check_passed": True,
        "mechanisms": [
            "standard_path",
            "fast_path",
            "second_slot",
            "wrap",
            "shape_switch",
            "window_switch",
            "slow_rank",
            "window_rebuild",
            "exception_recovery",
        ],
        "execution": {"path": relative, "sha256": digest(path)},
    }


def fixture_target_name(workspace):
    solution_path = workspace / "solution.json"
    if solution_path.is_file():
        solution = json.loads(solution_path.read_text(encoding="utf-8"))
        entry = ((solution.get("spec") or {}).get("entry_point") or "").split("::")[0]
        if entry and (workspace / entry).is_file():
            source = (workspace / entry).read_text(encoding="utf-8")
            match = re.search(
                r"@tla\.kernel[^\n]*\n\s*def\s+([A-Za-z_][A-Za-z0-9_]*)",
                source,
            )
            if match:
                return match.group(1)
        if isinstance(solution.get("name"), str) and solution["name"].strip():
            return solution["name"].strip()
    return "comm_op"


def measured_host_attribution(end2end_ms=0.12):
    components = [
        ("shmem window create/cache/close", 0.008, "removable"),
        ("output allocation", 0.002, "amortizable"),
        ("output initialization fill", 0.002, "semantic"),
        ("TLA/DLPack wrapping", 0.002, "removable"),
        ("torch.npu.synchronize", 0.001, "semantic"),
        ("dist.barrier", 0.001, "semantic"),
        ("kernel launch/enqueue", 0.003, "semantic"),
        ("return completion wait", 0.001, "semantic"),
    ]
    return {
        "mode": "measured",
        "end2end_ms": end2end_ms,
        "components": [
            {
                "name": name,
                "measured_ms": measured,
                "method": "perf_counter_ns",
                "share_of_end2end": measured / end2end_ms,
                "classification": classification,
            }
            for name, measured, classification in components
        ],
    }


def write_profile_fixture(workspace, uuid="comm-001"):
    root = Path("evidence/fixture-profile") / uuid
    files = []
    target_name = fixture_target_name(workspace)
    for rank in range(2):
        kernel_details = (
            root / "rank_{}".format(rank) / "kernel_details.csv"
        ).as_posix()
        step_trace = (
            root / "rank_{}".format(rank) / "step_trace_time.csv"
        ).as_posix()
        target_duration = 90 if rank == 0 else 80
        write(
            workspace / kernel_details,
            "Step Id,Name,Start Time(us),Duration(us)\n"
            "0,aclnnInplaceFillScalar_FillAiCore_Fill,0,10\n"
            "0,{},10,{}\n".format(target_name, target_duration),
        )
        write(
            workspace / step_trace,
            "Step,Computing\n0,{}\n".format(10 + target_duration),
        )
        files.append(
            (
                kernel_details,
                step_trace,
                target_name,
                target_duration / 1000.0,
                (10 + target_duration) / 1000.0,
            )
        )
    return files


def _fixture_workload_specs(workspace):
    specs = {}
    for name in ("workload.jsonl", "workload_dev.jsonl"):
        path = workspace / name
        if not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            specs[str(row.get("uuid"))] = row
    return specs


def _fixture_definition_is_quantized(workspace):
    definition = json.loads(
        (workspace / "definition.json").read_text(encoding="utf-8")
    )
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


def _fixture_definition_is_mega_moe(workspace):
    definition = json.loads(
        (workspace / "definition.json").read_text(encoding="utf-8")
    )
    profile = definition.get("operator_profile")
    return (
        isinstance(profile, dict)
        and str(profile.get("family") or "").strip().lower() == "mega_moe"
    )


def verification_fixture(world_sizes, *, quantized, mega_moe=False):
    worlds = sorted({int(item) for item in world_sizes} or {2})
    verification = {
        "host_cache": {
            "scenarios": [
                {"name": name, "passed": True}
                for name in (
                    "same_shape",
                    "shape_switch",
                    "close_reinit",
                    "alloc_failure_recovery",
                    "process_group_invalid",
                )
            ],
            "cache_key_fields": [
                "device_id",
                "rank",
                "world_size",
                "process_group_generation",
                "workspace_generation",
                "kernel_sha256",
                "runtime_version",
                "abi_version",
            ],
        },
        "output_ownership": {
            "default_return": "independent",
            "documented": True,
            "cases": [
                {"mode": mode, "retained": True}
                for mode in ("tensor", "clone", "detach", "detach_slice")
            ],
        },
        "abi": {
            "length_check": True,
            "field_order": True,
            "descriptor_offsets": True,
            "shape_stride": True,
            "dtype": True,
            "scalar_types": True,
            "runtime_version": True,
            "kernel_signature": True,
        },
        "cleanup": {
            "scenarios": [
                {"name": name, "passed": True}
                for name in (
                    "shmem_created_tla_wrapper_failed",
                    "window_switch_failed",
                    "compile_failed",
                    "close",
                )
            ]
        },
        "layout": {
            "cases": [
                {
                    "name": name,
                    "standard_errors": 0,
                    "fast_errors": 0,
                }
                for name in (
                    "contiguous",
                    "slice",
                    "transpose",
                    "storage_offset",
                    "padding",
                    "different_ld",
                )
            ]
        },
        "rank_consistency": [
            {
                "world_size": world,
                "ranks": [
                    {
                        "rank": rank,
                        "collective_calls": 2,
                        "barrier_calls": 1,
                        "block_count": 4,
                        "cache_generation": "g0",
                    }
                    for rank in range(world)
                ],
            }
            for world in worlds
        ],
        "failure_propagation": {
            "scenarios": [
                {
                    "name": name,
                    "passed": True,
                    "all_ranks_notified": True,
                    "timeout_s": 60,
                    "expected_exit_code": 1,
                }
                for name in (
                    "compile_failure",
                    "alloc_failure",
                    "invalid_input",
                    "launch_failure",
                    "early_exit",
                )
            ]
            + [
                {
                    "name": name,
                    "passed": True,
                    "all_ranks_notified": True,
                    "timeout_s": 60,
                    "expected_exit_code": (
                        0 if name == "single_rank_compile_cache_miss" else 1
                    ),
                    "world_size": min(worlds),
                    "fault_rank": min(worlds) - 1,
                    "ranks": [
                        {
                            "rank": rank,
                            "status": "passed",
                            "decision": (
                                "launch"
                                if name == "single_rank_compile_cache_miss"
                                else "error"
                            ),
                            "terminated": True,
                            "collective_calls": 1,
                            "barrier_calls": 1,
                            "launch_calls": (
                                1 if name == "single_rank_compile_cache_miss" else 0
                            ),
                        }
                        for rank in range(min(worlds))
                    ],
                }
                for name in (
                    "single_rank_config_change",
                    "single_rank_epoch_change",
                    "single_rank_duplicate_id",
                    "cold_start_single_rank_invalid_id",
                    "single_rank_compile_cache_miss",
                )
            ]
        },
        "dynamic_shape": {
            "derivation": "由实际 tile / chunk / block / 缓冲槽数量推导 N-1/N/N+1",
            "boundaries": [
                {"kind": "vector", "values": [63, 64, 65], "passed": True},
                {"kind": "copy", "values": [31, 32, 33], "passed": True},
                {"kind": "tile", "values": [2047, 2048, 2049], "passed": True},
                {"kind": "chunk", "values": [32767, 32768, 32769], "passed": True},
                {"kind": "buffer", "values": [383, 384, 385], "passed": True},
                {"kind": "wrap", "values": [767, 768, 769], "passed": True},
                {"kind": "schedule", "values": [262143, 262144, 262145], "passed": True},
                {"kind": "large_schedule", "values": [2097151, 2097152, 2097153], "passed": True},
            ],
        },
        "capacity": [
            {
                "world_size": world,
                "max_shape": "36864000",
                "required_bytes": 140 * 1024 * 1024,
                "available_bytes": 256 * 1024 * 1024,
                "passed": True,
            }
            for world in worlds
        ],
    }
    if quantized:
        verification["quant"] = {
            "stages": [
                {
                    "name": "quantize_hifloat8",
                    "format": "hifloat8",
                    "independent_golden": True,
                    "bitwise_transport": False,
                    "max_abs_error": 0.0,
                    "passed": True,
                },
                {
                    "name": "transport_data",
                    "format": "hifloat8",
                    "independent_golden": True,
                    "bitwise_transport": True,
                    "max_abs_error": 0.0,
                    "passed": True,
                },
                {
                    "name": "transport_scale",
                    "format": "mxfp8_scale",
                    "independent_golden": True,
                    "bitwise_transport": True,
                    "max_abs_error": 0.0,
                    "passed": True,
                },
                {
                    "name": "transport_index",
                    "format": "int32",
                    "independent_golden": True,
                    "bitwise_transport": True,
                    "max_abs_error": 0.0,
                    "passed": True,
                },
            ]
        }
    if mega_moe:
        verification["mega_moe_boundaries"] = {
            "passed": True,
            "decode_prefill": [255, 256, 257],
            "gmm2_lag": [511, 512, 513],
            "m256_group": [255, 256, 257],
            "gmm_k_plan": [127, 128, 129],
            "hidden_align": [63, 64, 65],
            "intermediate_align": [127, 128, 129],
            "topk": [1, 6, 48, 49],
            "shared_experts": [0, 1, 8, 9],
            "capacity": [255, 256, 257],
            "epoch": [63, 64, 65],
            "max_output": [255, 256, 257],
            "expert_distribution": ["balanced", "random", "skewed", "empty"],
        }
    return verification


def benchmark_result(
    workspace,
    kernel,
    *,
    uuids=None,
    workload_file="workload.jsonl",
    runner_path="tools/bench_local.py",
):
    specs = _fixture_workload_specs(workspace)
    if uuids is None:
        uuids = list(specs)
    if not uuids:
        uuids = ["comm-001"]
        specs["comm-001"] = {}

    candidate = {
        "mean_ms": 0.12,
        "median_ms": 0.12,
        "p50_ms": 0.12,
        "p95_ms": 0.129,
        "std_ms": 0.0070710678118654755,
        "min_ms": 0.11,
        "max_ms": 0.13,
        "all_ms": [0.11, 0.115, 0.12, 0.125, 0.13],
        "rank_times_ms": [
            [0.11, 0.10],
            [0.115, 0.11],
            [0.12, 0.11],
            [0.125, 0.12],
            [0.13, 0.12],
        ],
        "device_ms": 0.10,
        "host_gap_ms": 0.02,
    }
    reference = {
        "mean_ms": 0.20,
        "median_ms": 0.20,
        "p50_ms": 0.20,
        "p95_ms": 0.209,
        "std_ms": 0.0070710678118654755,
        "min_ms": 0.19,
        "max_ms": 0.21,
        "all_ms": [0.19, 0.195, 0.20, 0.205, 0.21],
        "rank_times_ms": [
            [0.19, 0.18],
            [0.195, 0.185],
            [0.20, 0.19],
            [0.205, 0.195],
            [0.21, 0.20],
        ],
    }
    metrics = {
        "rank_max_ms": {
            "mean_ms": 0.12,
            "p50_ms": 0.12,
            "p95_ms": 0.129,
        },
        "logical_payload_bytes": 1048576,
        "remote_bytes_per_rank": 1048576,
        "effective_GBps": 1048576 / (0.12 * 1e6),
        "peak_GBps": 196.0,
        "utilization": (1048576 / (0.12 * 1e6)) / 196.0,
        "transport": "mte",
        "world_size": 2,
        "bytes_model": {"kind": "all_gather"},
        "peak_source": "Ascend950DT measured MTE bandwidth 196 GB/s",
    }

    workloads = []
    cases = []
    profiling_cases = []
    for uuid in uuids:
        spec = specs.get(uuid) or {}
        world_size = int(spec.get("world_size") or 2)
        topology = str(spec.get("topology") or "single-node")
        transport_value = spec.get("transport") or "mte"
        transport = (
            transport_value[0]
            if isinstance(transport_value, list)
            else str(transport_value)
        )
        repeat = max(1, int(spec.get("repeat") or 1))
        needs_reuse = repeat > 1 or spec.get("reuse") is True
        repeat = max(2, repeat) if needs_reuse else repeat
        tolerance = spec.get("tolerance") or {
            "required_matched_ratio": 0.999,
            "max_error_cap": 0.02,
        }
        required_ratio = float(tolerance.get("required_matched_ratio", 0.999))
        iteration_values = [
            {
                "iteration": iteration,
                "seed": 2026 + iteration * 7919,
                "passed": True,
                "finite": True,
                "matched_ratio": 1.0,
                "required_matched_ratio": required_ratio,
                "max_abs_error": (
                    7.62939453125e-06 if rank == 0 else 9.5367431640625e-06
                ),
                "max_error_cap_passed": True,
                "rank": rank,
            }
            for rank in range(world_size)
            for iteration in range(repeat)
        ]
        correctness = {
            "status": "passed",
            "min_matched_ratio": 1.0,
            "max_abs_error": 9.5367431640625e-06,
            "iterations": iteration_values,
        }
        rank_correctness = {
            rank: {
                "status": "passed",
                "min_matched_ratio": 1.0,
                "max_abs_error": (
                    7.62939453125e-06 if rank == 0 else 9.5367431640625e-06
                ),
            }
            for rank in range(world_size)
        }
        ranks = [
            {
                "rank": rank,
                "status": "passed",
                "exit_code": 0,
                "correctness": rank_correctness[rank],
            }
            for rank in range(world_size)
        ]
        performance = {
            "status": "passed",
            "candidate": json.loads(json.dumps(candidate)),
            "reference": json.loads(json.dumps(reference)),
            "order": "candidate_first",
            "speedup": 0.20 / 0.12,
        }
        performance["candidate"]["trace_dir"] = (
            Path("evidence/fixture-profile") / uuid
        ).as_posix()
        profile_files = write_profile_fixture(workspace, uuid)
        profiling_ranks = []
        for rank in range(world_size):
            (
                kernel_details,
                step_trace,
                target_name,
                target_duration,
                device_duration,
            ) = profile_files[rank]
            profiling_ranks.append(
                {
                    "rank": rank,
                    "status": "passed",
                    "device": "npu:{}".format(rank),
                    "device_ms": device_duration,
                    "target_kernel_ms": target_duration,
                    "span_ms": 0.30,
                    "kernel_details_csv": kernel_details,
                    "step_trace_time_csv": step_trace,
                    "profiled_rows": 2,
                    "target_rows": 1,
                    "profile_names": [
                        "aclnnInplaceFillScalar_FillAiCore_Fill",
                        target_name,
                    ],
                    "columns": {
                        "name": "Name",
                        "duration": "Duration(us)",
                        "step": "Step Id",
                    },
                }
            )
        profiling_case = {
            "uuid": uuid,
            "status": "passed",
            "error": None,
            "device_ms": max(item["device_ms"] for item in profiling_ranks),
            "target_kernel_ms": max(
                item["target_kernel_ms"] for item in profiling_ranks
            ),
            "span_ms": 0.30,
            "host_gap_ms": 0.12 - max(
                item["device_ms"] for item in profiling_ranks
            ),
            "trace_dir": Path("evidence/fixture-profile", uuid).as_posix(),
            "ranks": profiling_ranks,
        }
        reuse = {
            "repeat_requested": repeat,
            "repeat_completed": repeat,
            "failed_iterations": [],
            "sentinel_passed": True,
            "reuse_protocol": "stateless",
            "epoch_reset_applicable": False,
            "reuse_validation": {
                "input_changed": True,
                "stale_data_detected": False,
                "sentinel_passed": True,
            },
        }
        stress = write_stress_fixture(
            workspace, uuid, world_size=world_size
        )
        case = {
            "uuid": uuid,
            "status": "passed",
            "world_size": world_size,
            "topology": topology,
            "transport": transport,
            "kernel_sha256": kernel,
            "all_ranks_passed": True,
            "ranks": ranks,
            "correctness": correctness,
            "metrics": json.loads(json.dumps(metrics)),
            "profiling": profiling_case,
            "stress": stress,
        }
        workload = {
            "uuid": uuid,
            "status": "passed",
            "world_size": world_size,
            "topology": topology,
            "transport": transport,
            "kernel_sha256": kernel,
            "all_ranks_passed": True,
            "ranks": ranks,
            "correctness": correctness,
            "metrics": json.loads(json.dumps(metrics)),
            "performance": performance,
            "profiling": profiling_case,
            "stress": stress,
        }
        if needs_reuse:
            case.update(json.loads(json.dumps(reuse)))
            workload.update(json.loads(json.dumps(reuse)))
        workloads.append(workload)
        cases.append(case)
        profiling_cases.append(profiling_case)

    max_repeat = max(
        (item.get("repeat_requested", 1) for item in cases), default=1
    )
    top_reuse = {
        "repeat_requested": max_repeat,
        "repeat_completed": max_repeat,
        "failed_iterations": [],
        "sentinel_passed": True,
        "reuse_protocol": "stateless",
        "epoch_reset_applicable": False,
        "reuse_validation": {
            "input_changed": True,
            "stale_data_detected": False,
            "sentinel_passed": True,
        },
    }
    first_case = cases[0]
    world_sizes = {item["world_size"] for item in cases}
    quantized = _fixture_definition_is_quantized(workspace)
    verification = verification_fixture(
        world_sizes,
        quantized=quantized,
        mega_moe=_fixture_definition_is_mega_moe(workspace),
    )
    solution_data = json.loads(
        (workspace / "solution.json").read_text(encoding="utf-8")
    )
    bundle_sha = _test_bundle_digest(workspace, solution_data["sources"])
    write(
        workspace / "evidence" / "baselines" / "golden.json",
        json.dumps({"status": "passed"}),
    )
    write(
        workspace / "evidence" / "baselines" / "generated-v0.json",
        json.dumps(
            {
                "status": "passed",
                "solution": {"source_sha256": kernel},
                "performance": workloads[0]["performance"],
            }
        ),
    )
    baselines = [
        {
            "id": "golden",
            "source_sha256": digest(workspace / "reference.py"),
            "result_path": "evidence/baselines/golden.json",
            "comparison_kind": "correctness_only",
        },
        {
            "id": "generated-v0",
            "source_sha256": kernel,
            "device": "npu:0,npu:1",
            "input_dtype": "float32",
            "accumulation_dtype": "fp32",
            "output_dtype": "float32",
            "partial_dtype": "fp32",
            "communication_dtype": "fp32",
            "reduction_dtype": "fp32",
            "world_size": 2,
            "topology": "single-node",
            "transport": "mte",
            "algorithm": "overlapped",
            "timing_scope": "run() to final sync",
            "warmup": 5,
            "trials": 5,
            "result_path": "evidence/baselines/generated-v0.json",
            "comparison_kind": "direct",
        },
    ]
    evidence_binding = {
        "definition": {
            "path": "definition.json",
            "sha256": digest(workspace / "definition.json"),
        },
        "reference": {
            "path": "reference.py",
            "sha256": digest(workspace / "reference.py"),
        },
        "workload": {
            "path": Path(workload_file).as_posix(),
            "sha256": digest(workspace / workload_file),
        },
        "solution": {
            "path": "solution.json",
            "sha256": digest(workspace / "solution.json"),
            "bundle_sha256": bundle_sha,
        },
        "runner": {
            "path": Path(runner_path).as_posix(),
            "sha256": digest(workspace / runner_path),
        },
        "environment": {
            "path": "evidence/environment.json",
            "sha256": digest(workspace / "evidence" / "environment.json"),
        },
        "seed": 2026,
    }
    return {
        "status": "passed",
        "solution": {"source_sha256": kernel, "bundle_sha256": bundle_sha},
        "evidence_binding": evidence_binding,
        "verification": verification,
        "baselines": baselines,
        "host_attribution": measured_host_attribution(),
        "environment": {
            "device": "npu:0",
            "visible_devices": "0,1",
            "warmup": 5,
            "trials": 5,
        },
        "selection": {
            "cases": list(uuids),
            "mode": "benchmark",
            "paired": True,
            "shard": None,
        },
        "correctness": {
            "status": "passed",
            "passed": len(uuids),
            "total": len(uuids),
            "min_matched_ratio": 1.0,
            "max_abs_error": 9.5367431640625e-06,
        },
        "workloads": workloads,
        "performance": {
            "status": "passed",
            "candidate": {"mean_ms": 0.12},
            "reference": {"mean_ms": 0.20},
            "speedup": 0.20 / 0.12,
        },
        "profiling": {
            "status": "passed",
            "artifact": "evidence/fixture-profile",
            "config": {
                "profiler_level": "Level1",
                "aic_metrics": "PipeUtilization",
            },
            "cases": profiling_cases,
        },
        "communication": {
            "world_size": first_case["world_size"],
            "topology": first_case["topology"],
            "transport": first_case["transport"],
            "partial_dtype": "fp32",
            "communication_dtype": "fp32",
            "reduction_dtype": "fp32",
            "all_ranks_passed": True,
            "ranks": first_case["ranks"],
            "metrics": json.loads(json.dumps(metrics)),
            "cases": cases,
            **top_reuse,
        },
    }


def detailed_fulltest_result(workspace, kernel, *, uuids=None):
    result = benchmark_result(
        workspace,
        kernel,
        uuids=uuids,
        runner_path="tools/run_fulltest.py",
    )
    result.pop("performance", None)
    result.pop("profiling", None)
    result.pop("selection", None)
    result.pop("host_attribution", None)
    result.pop("baselines", None)
    result["communication"].pop("metrics", None)
    for workload in result["workloads"]:
        workload.pop("performance", None)
        workload.pop("profiling", None)
        workload.pop("metrics", None)
    for case in result["communication"]["cases"]:
        case.pop("profiling", None)
        case.pop("metrics", None)
    return result


def write_detailed_fulltest(workspace, kernel, *, uuids=None):
    write(
        workspace / "evidence" / "fulltest1.json",
        json.dumps(detailed_fulltest_result(workspace, kernel, uuids=uuids)),
    )


def append_final_verdict(workspace, kernel, status="converged"):
    path = workspace / "ITERATIONS.md"
    write(
        path,
        path.read_text(encoding="utf-8")
        + "\n## Final Verdict\n\n- 交付状态：{}\n- 交付 kernel SHA-256：`{}`\n".format(
            status, kernel
        ),
    )


def build_communication_design(workspace, perf="requested", quant=False):
    reference = "import torch\n\n\ndef run(x):\n    return x + 1\n"
    write(workspace / "reference.py", reference)
    definition = {
        "name": "comm_op",
        "axes": {},
        "inputs": {"x": {"shape": [4], "dtype": "float32"}},
        "outputs": {"out": {"shape": [4], "dtype": "float32"}},
        "reference": reference,
        "precision_path": {
            "gemm_accumulation_dtype": "fp32",
            "partial_dtype": "fp32",
            "communication_dtype": "fp32",
            "reduction_dtype": "fp32",
        },
        "communication": {
            "kind": "collective",
            "world_sizes": [2],
            "topologies": ["single-node"],
            "transports": ["mte"],
        },
    }
    write(workspace / "definition.json", json.dumps(definition))
    write(workspace / "tools" / "run_fulltest.py", "# fixture fulltest runner\n")
    write(workspace / "tools" / "bench_local.py", "# fixture benchmark runner\n")
    write(
        workspace / "evidence" / "environment.json",
        json.dumps(
            {
                "device": "Ascend950",
                "cann": "9.3.0",
                "torch": "2.6.0",
                "driver": "fixture",
            }
        ),
    )
    case = {
        "uuid": "comm-001",
        "origin": "user",
        "source": "comm-001",
        "world_size": 2,
        "topology": "single-node",
        "transport": "mte",
        "repeat": 2,
        "inputs": {"x": [1, 2, 3, 4]},
        "tolerance": {
            "max_atol": 0.01,
            "max_rtol": 0.001,
            "required_matched_ratio": 0.999,
            "max_error_cap": 0.02,
            "allow_negative_inf": False,
        },
    }
    write(workspace / "workload.jsonl", json.dumps(case) + "\n")
    write(workspace / "workload_dev.jsonl", json.dumps(case) + "\n")
    digest_lines = "\n".join(
        "{}: {}\n".format(name, digest(workspace / name))
        for name in (
            "reference.py",
            "definition.json",
            "workload.jsonl",
            "workload_dev.jsonl",
        )
    )
    quant_section = ""
    if quant:
        quant_section = (
            "## 量化通信验收\n\n"
            "| 阶段 | 格式 | 独立 Golden | 传输逐字节 | 容差 / 验收 |\n"
            "|---|---|---|---|---|\n"
            "| 量化编码 | HiFloat8 | 量化标准独立参考 | 否 | 按量化误差界 |\n"
            "| Data 跨卡传输 | HiFloat8 | 独立 Golden | 是 | 0 误码 |\n"
            "| Scale 传输 | MX Scale | 独立 Golden | 是 | 0 误码 |\n\n"
        )
    design = (
        "# Design\n\n"
        "DSL 版本：ascend-catlass 2.3.0 / ascend-catccos 0.1.0\n\n"
        "- **算子类型：** `communication`\n\n"
        "- **通信拓扑：** `world_size=2, single-node`\n\n"
        "- **传输后端：** `MTE`\n\n"
        "- **样例仓提交：** `d6d5197547b518ebb43083ef16a979e89341448e`\n\n"
        "执行模式：remote-connected\n\n"
        "性能要求：{}\n\n"
        "merge_required: false\n\n"
        "通信语义：每个 rank 输出完整归约结果。\n"
        "同步协议：quiet 后发布 ready，再使用 barrier。\n"
        "多 rank 验证：覆盖 rank 0 和 rank 1，repeat=2。\n"
        "对称内存：两个 rank 同序分配相同 shape/dtype。\n"
        "同步与资源生命周期：\n\n"
        "| 资源 / 缓冲 | 生产者 | 消费者 | 就绪条件 | 释放条件 | 防死锁措施 |\n"
        "|---|---|---|---|---|---|\n"
        "| output | rank local compute | 配对校验 | 本地写回完成 | 校验完成 | "
        "每类队列使用独立事件并主动让出 |\n\n"
        "UB/L1/L0 容量账：\n\n"
        "| 存储层级 | 缓冲 / 用途 | 数量 | 单份大小 | 总量 | 容量 | 公式 / 结论 |\n"
        "|---|---|---:|---:|---:|---:|---|\n"
        "| UB | 输出 scratch | 2 | 16 B | 32 B | 256 KiB | 双缓冲小于容量 |\n\n"
        "实际 Workload 并行度与通信覆盖：\n\n"
        "| uuid | Shape | 有效 GEMM 块 | 活跃 AIC | 活跃 AIV | 通信任务 | "
        "每 AIV 任务/槽位 | 消息档位/尾块 | 覆盖结论 |\n"
        "|---|---|---|---|---|---|---|---|---|\n"
        "| comm-001 | 2×64×32 | N/A | 2/32 | 2/64 | 2 | "
        "1/AIV，slot0→slot1→回绕 | 4 KiB / 1 MiB / 4–8 MiB；tail+1 | 覆盖 |\n\n"
        "通信覆盖机制：standard_path, fast_path, second_slot, wrap, shape_switch, "
        "window_switch, slow_rank, window_rebuild, exception_recovery\n\n"
        "## 跨 Launch 通信安全\n\n"
        "| 依赖 | 生产者 | 远端消费者 | 完成条件 | 覆盖前安全条件 | 验证用例 |\n"
        "|---|---|---|---|---|---|\n"
        "| 第一轮 PUT 到第二轮覆盖 | rank 0/1 数据生产者 | 对端计算消费者 | "
        "消费完成事件 + 反向释放 | 等待全部消费者完成后才允许下一轮写 | "
        "100 次快慢 rank 交替 + 哨兵 |\n"
        "| 分片级 Ready/Free | rank 0/1 分片生产者 | 对端分片消费者 | "
        "分片 ready 与消费完成反向 free | 整轮 barrier 不替代分片释放 | "
        "整轮 barrier 与分片协议差异用例 |\n\n"
        "## 缓冲区生命周期\n\n"
        "| 资源 | 所有者 | 写者 | 读者 | 就绪条件 | 消费完成 | 可复用条件 | 释放条件 | 异常回收 |\n"
        "|---|---|---|---|---|---|---|---|---|\n"
        "| 远端槽 | 发送 rank | 发送 rank | 接收 rank | data quiet + ready | "
        "接收 rank 消费完成 | 反向 free 或双 bank 回绕 | 进程组关闭 | 逆序释放 |\n\n"
        "## Host 启动与所有权\n\n"
        "| 项目 | 键 / ABI | 所有权 / 失效 | 验证场景 |\n"
        "|---|---|---|---|\n"
        "| 快速启动缓存 | device_id/rank/world_size/process_group_generation/"
        "workspace_generation/kernel_sha256/runtime_version/abi_version | "
        "close、换窗失败、进程组失效、kernel 变更时全部失效 | "
        "同 Shape、Shape 切换、Close 重启、分配失败恢复、进程组失效 |\n"
        "| 输出 Tensor | 默认返回独立 Storage；显式复用需 alias_contract | "
        "禁止依赖 Python 引用计数判断所有权 | 连续调用历史结果保留、clone、detach、detach+slice |\n"
        "| ABI | 字段顺序、Descriptor 偏移、Shape/Stride、dtype、标量类型、"
        "Runtime/编译器版本、Kernel 签名 | 版本或布局不匹配时拒绝快速启动 | "
        "payload 长度相同但布局不同、Runtime 版本变化 |\n"
        "| 异常清理 | SHMEM 创建后 TLA 包装失败、换窗失败、编译失败、Close | "
        "分配成功后立即登记，失败逆序回滚 | 异常注入、资源回收、旧状态保持 |\n\n"
        "## 输入布局与动态泛化\n\n"
        "| 场景 | 构造 | 标准路径 | 快速路径 | 边界 | 验证 |\n"
        "|---|---|---|---|---|---|\n"
        "| 连续 Tensor | contiguous | 通过 | 通过 | N/A | 标准/快速路径数值一致 |\n"
        "| 间隔切片 | slice with stride | contiguous 后通过 | 必须拒绝或走标准路径 | N-1/N/N+1 | 0 错 |\n"
        "| Transpose | transpose(0,1) | contiguous 后通过 | 必须拒绝或走标准路径 | N/A | 0 错 |\n"
        "| Storage Offset | storage offset slice | 通过 | 必须拒绝或走标准路径 | N/A | 0 错 |\n"
        "| Padding | padded leading dim | 通过 | 必须拒绝或走标准路径 | N-1/N/N+1 | 0 错 |\n"
        "| 动态 Shape | shape sweep | 通过 | 通过 | N-1/N/N+1 | 63/64/65 等 |\n"
        "| 最大 World Size | world_size sweep | 通过 | 通过 | 2/4/8 | 容量核算 |\n\n"
        "## 多 Rank 一致性与异常传播\n\n"
        "| 决策点 | 集合调用 | 顺序 | 各 Rank 一致性 | 异常传播 | 验证 |\n"
        "|---|---|---|---|---|---|\n"
        "| Block 配置缓存 | 需要时进入集合通信 | 先 barrier 后分配/编译 | "
        "所有 rank 由同一配置版本推导 | 单 rank 失败统一 broadcast 错误并退出 | "
        "仅 rank 0 改配置、仅 rank 1 改 shape |\n"
        "| SHMEM 窗口缓存 | 换窗时进入集合通信 | 同一顺序创建/销毁 | 缓存代次一致 | "
        "分配失败通知全部 rank | 缓存命中/失效组合 |\n"
        "| 异常退出 | 统一失败通知 | 编译/启动/非法输入后进入错误屏障或退出 | "
        "所有 rank 有相同退出码或超时 | 单 rank 提前退出必须触发全 rank 失败 | 异常注入 |\n\n"
        "{}"
        "benchmark: python tools/bench_local.py\n\n"
        "{}"
    ).format(perf, quant_section, digest_lines)
    write(workspace / "DESIGN.md", design)


def build_communication_workspace(workspace, perf="requested"):
    build_communication_design(workspace, perf=perf)
    write(workspace / "solution.py", SOLUTION_SOURCE)
    solution = {
        "name": "comm_op",
        "definition": "comm_op",
        "author": "tester",
        "spec": {
            "languages": ["python"],
            "target_hardware": ["Ascend950"],
            "entry_point": "solution.py::run",
            "destination_passing_style": False,
            "launch": {
                "world_sizes": [2],
                "transports": ["mte"],
                "symmetric_windows": ["output"],
            },
        },
        "sources": [{"path": "solution.py", "content": SOLUTION_SOURCE}],
    }
    write(workspace / "solution.json", json.dumps(solution))
    for name in ("skeleton.log", "focused.log", "review.md"):
        write(workspace / "evidence" / name, "ok\n")
    kernel = digest(workspace / "solution.py")
    write(
        workspace / "evidence/fulltest1.json",
        json.dumps(detailed_fulltest_result(workspace, kernel)),
    )
    benchmark = benchmark_result(workspace, kernel)
    write(workspace / "evidence/bench.json", json.dumps(benchmark))
    for name in ("round-1.json", "round-2.json", "round-3.json"):
        write(workspace / "evidence" / name, json.dumps(benchmark))
    rows = [
        "| 1 | skeleton | {0} | compile | passed | evidence/skeleton.log |".format(kernel),
        "| 2 | focused test | {0} | run | passed | evidence/focused.log |".format(kernel),
        "| 3 | full test #1 | {0} | run | passed | evidence/fulltest1.json |".format(kernel),
    ]
    write(
        workspace / "ITERATIONS.md",
        "# Iteration Log\n\n## Milestones\n\n"
        "| Iter | Stage | Kernel SHA256 | Command | Result | Evidence |\n"
        "|---|---|---|---|---|---|\n" + "\n".join(rows) + "\n",
    )
    return kernel


def make_communication_finish_workspace(workspace):
    kernel = build_communication_workspace(workspace)
    add_rounds(workspace, rounds=2, mode="explore")
    add_milestone(
        workspace,
        "| 4 | merge | {} | not_applicable | passed | - |".format(kernel),
    )
    add_milestone(
        workspace,
        "| 5 | benchmark | {} | run | passed | evidence/bench.json |".format(kernel),
    )
    add_milestone(
        workspace,
        "| 6 | final review | {} | review | passed | evidence/review.md |".format(
            kernel
        ),
    )
    append_final_verdict(workspace, kernel)
    return kernel


MEGA_MOE_COMMON_STAGES = (
    "pack",
    "route",
    "count_prefix",
    "dispatch",
    "gmm1",
    "activation",
    "gmm2",
    "combine",
    "unpermute",
)


def mega_moe_stage_names(variant="a8w4", shared=False):
    stages = list(MEGA_MOE_COMMON_STAGES)
    if variant == "a8w4":
        stages.insert(stages.index("dispatch"), "weight_dequant")
        stages.insert(stages.index("activation") + 1, "quant")
    if shared:
        stages.append("shared_expert")
    return tuple(stages)


def mega_moe_resource_plan(variant="a8w4", shared=False):
    stages = list(mega_moe_stage_names(variant, shared))
    limits = {
        "UB": 256 * 1024,
        "L1": 512 * 1024,
        "L0A": 64 * 1024,
        "L0B": 64 * 1024,
        "L0C": 256 * 1024,
    }
    return {
        "phases": stages,
        "levels": {
            level: {
                "capacity_bytes": capacity,
                "reserved_bytes": 0,
                "buffers": [
                    {
                        "name": "{}_workspace".format(level.lower()),
                        "count": 1,
                        "unit_bytes": 1024,
                        "alignment_bytes": 256,
                        "phases": stages,
                    }
                ],
            }
            for level, capacity in limits.items()
        },
        "derivation": {
            "shape": {"B": 256, "H": 7168, "I": 3072, "E": 48, "topk": 6},
            "tile": {"m": 256, "n": 128, "k": 128},
            "formula": "fixture: 按真实 tile/槽位推导最低需求，当前夹具每级保留 1 KiB 槽位",
            "levels": {
                level: {
                    "min_bytes": 1024,
                    "rationale": "fixture 最小槽位；生成实现必须按自身 tile/槽位回填",
                }
                for level in limits
            },
        },
    }


def build_mega_moe_design(workspace, *, variant="a8w4", shared=False):
    build_communication_design(workspace, quant=(variant == "a8w4"))
    definition_path = workspace / "definition.json"
    definition = json.loads(definition_path.read_text(encoding="utf-8"))
    definition["name"] = "mega_moe_{}".format(variant)
    definition["communication"]["kind"] = "fused_compute_comm"
    definition["communication"]["reuse_protocol"] = "preserved"
    definition["communication"]["state_keys_preserved"] = [
        "route_counts",
        "rank_sync",
    ]
    definition["operator_profile"] = {
        "family": "mega_moe",
        "variant": variant,
        "kernel_mode": "single_mix",
        "features": {
            "mx_quant": variant == "a8w4",
            "shared_expert": shared,
            "epoch": True,
            "double_bank": True,
        },
        "resource_plan": mega_moe_resource_plan(variant, shared),
    }
    write(definition_path, json.dumps(definition))
    design_path = workspace / "DESIGN.md"
    text = design_path.read_text(encoding="utf-8").replace(
        "- **算子类型：** `communication`",
        "- **算子类型：** `fused_compute_comm`",
    ).replace(
        "| comm-001 | 2×64×32 | N/A |",
        "| comm-001 | 2×64×32 | 1 |",
    )
    text += (
        "\nMegaMoE {} 单 MIX 设计，保留 route_counts/rank_sync。\n\n"
        "structural_verdict: single\n\n"
        "含 MMAD：是\n\n"
        "包含的 matmul 阶段：gmm1、gmm2\n\n"
        "全部 matmul 阶段清单：gmm1、gmm2\n".format(variant.upper())
    )
    write(design_path, text)
    refresh_design_digest(workspace, "definition.json")


def mega_moe_solution_source(variant="a8w4", shared=False, call_stages=True):
    lines = [
        "import tla",
        "from catccos import tla_dist",
        "",
    ]
    for stage in mega_moe_stage_names(variant, shared):
        if stage in ("gmm1", "gmm2", "shared_expert"):
            body = "    return tla.mmad(0, 1)"
        else:
            body = "    return tla_dist.put(0, 1, 2)"
        lines.extend(
            [
                "def stage_{}():".format(stage),
                body,
                "",
            ]
        )
    lines.extend(
        [
            "@tla.kernel",
            "def mega_moe_kernel():",
        ]
    )
    if call_stages:
        for stage in mega_moe_stage_names(variant, shared):
            lines.append("    stage_{}()".format(stage))
    lines.extend(
        [
            "    return 0",
            "",
            "def run():",
            "    return mega_moe_kernel()",
            "",
        ]
    )
    return "\n".join(lines)


def mega_moe_stage_map(variant="a8w4", shared=False):
    return {
        stage: ["solution.py::stage_{}".format(stage)]
        for stage in mega_moe_stage_names(variant, shared)
    }


def make_mega_moe_device_run(workspace, kernel, checker_source=None):
    checker = workspace / "tools" / "check_mega_moe.py"
    write(
        checker,
        checker_source
        if checker_source is not None
        else (
            "def check_stage_exact(*args):\n"
            "    return args[0] == args[1]\n\n"
            "def check_stage_numeric(*args):\n"
            "    return args[0] == args[1]\n\n"
            "def check_exact(*args):\n"
            "    return args[0] == args[1]\n"
        ),
    )
    device_run = {
        "status": "passed",
        "solution_sha256": kernel,
        "reference_sha256": digest(workspace / "reference.py"),
        "workload_sha256": digest(workspace / "workload.jsonl"),
        "definition_sha256": digest(workspace / "definition.json"),
        "checker_sha256": digest(checker),
        "runs": [
            {
                "uuid": "comm-001",
                "world_size": 2,
                "topology": "single-node",
                "transport": "mte",
                "status": "passed",
                "all_ranks_passed": True,
                "ranks": [
                    {"rank": 0, "status": "passed"},
                    {"rank": 1, "status": "passed"},
                ],
                "iterations": 2,
                "cases": 2,
            }
        ],
    }
    device_path = workspace / "evidence" / "device-run.json"
    write(device_path, json.dumps(device_run))
    return checker, device_path


def mega_moe_correctness_evidence(workspace, kernel, variant="a8w4", shared=False, checker_source=None):
    checker, device_path = make_mega_moe_device_run(workspace, kernel, checker_source)

    def component_fields(stage, *, max_abs_error=0.0):
        return {
            "compared": 2,
            "mismatches": 0,
            "max_abs_error": max_abs_error,
            "input_sha256": hashlib.sha256(
                ("input:" + stage).encode("utf-8")
            ).hexdigest(),
            "output_sha256": hashlib.sha256(
                ("output:" + stage).encode("utf-8")
            ).hexdigest(),
            "reference_sha256": hashlib.sha256(
                ("reference:" + stage).encode("utf-8")
            ).hexdigest(),
        }

    stage_oracle = {}
    for stage in mega_moe_stage_names(variant, shared):
        if stage in ("gmm1", "gmm2"):
            entry = {
                "status": "passed",
                "mode": "numeric",
                "oracle": "tools/check_mega_moe.py::check_stage_numeric",
                "cases": 2,
                "atol": 0.5,
                "rtol": 0.016,
            }
        elif stage == "activation":
            entry = {
                "status": "passed",
                "mode": "numeric",
                "oracle": "tools/check_mega_moe.py::check_stage_numeric",
                "cases": 2,
                "atol": 0.0078125,
                "rtol": 0.008,
            }
        elif stage == "shared_expert":
            entry = {
                "status": "passed",
                "mode": "numeric",
                "oracle": "tools/check_mega_moe.py::check_stage_numeric",
                "cases": 2,
                "atol": 0.5,
                "rtol": 0.016,
            }
        else:
            entry = {
                "status": "passed",
                "mode": "exact",
                "oracle": "tools/check_mega_moe.py::check_stage_exact",
                "cases": 2,
            }
        entry.update(component_fields(stage))
        stage_oracle[stage] = entry
    exact_names = [
        "signed_zero",
        "sentinel",
        "combine_transfer",
        "unpermute_output",
    ]
    if variant == "a8w4":
        exact_names.extend(["mx_data", "mx_scale", "weight_layout"])
    exact_checks = {}
    for name in exact_names:
        entry = {
            "status": "passed",
            "mode": "exact",
            "oracle": "tools/check_mega_moe.py::check_exact",
            "cases": 2,
        }
        entry.update(component_fields(name))
        exact_checks[name] = entry
    required_names = list(stage_oracle) + list(exact_checks)
    initial_count = ((129 & 127) - 1) & 127
    epoch_records = []
    for launch in range(129):
        record_epoch = 128 | ((129 - 128 + 2 * launch) & 127)
        expected_persistent = initial_count + 2 * (launch + 1)
        handshakes = [
            {
                "count": launch * 2 + handshake_index,
                "bank": (launch * 2 + handshake_index) % 2,
                "persistent_count": (
                    initial_count + 2 * launch + handshake_index + 1
                ),
                "epoch": 128
                | ((record_epoch - 128 + handshake_index) & 127),
            }
            for handshake_index in range(2)
        ]
        epoch_records.append(
            {
                "launch": launch,
                "status": "passed",
                "epoch": record_epoch,
                "shape": "2x64x32",
                "window": "slot0",
                "layout_generation": "g0",
                "observed_persistent_count": expected_persistent,
                "expected_persistent_count": expected_persistent,
                "route_counts_epoch_ok": True,
                "meta_ok": True,
                "bad_ratio": 0.0,
                "max_mixed_error": 0.0,
                "route_counts_sha256": hashlib.sha256(
                    ("route:" + str(launch)).encode("utf-8")
                ).hexdigest(),
                "rank_observations": [
                    {
                        "rank": rank,
                        "status": "passed",
                        "observed_persistent_count": expected_persistent,
                        "max_mixed_error": 0.0,
                    }
                    for rank in range(2)
                ],
                "handshakes": handshakes,
            }
        )
    case_ids = ["comm-001-case1", "comm-001-case2"]
    case_dir = workspace / "evidence" / "mega_moe_cases"
    case_dir.mkdir(parents=True, exist_ok=True)
    case_evidence = []
    for case_id in case_ids:
        raw_case = {
            "status": "passed",
            "uuid": case_id,
            "world_size": 2,
            "topology": "single-node",
            "transport": "mte",
            "repeat": 1,
            "shape": "fixture",
            "ranks": [
                {"rank": 0, "status": "passed"},
                {"rank": 1, "status": "passed"},
            ],
            "all_stage_passed": True,
            "stage_stats": {
                name: {
                    "compared": 1,
                    "mismatches": 0,
                    "max_abs_error": 0.0,
                }
                for name in list(stage_oracle) + list(exact_checks)
            },
            "stage_hashes": {
                name: {
                    "input_sha256": hashlib.sha256(
                        ("input:" + name + ":" + case_id).encode("utf-8")
                    ).hexdigest(),
                    "output_sha256": hashlib.sha256(
                        ("output:" + name + ":" + case_id).encode("utf-8")
                    ).hexdigest(),
                    "reference_sha256": hashlib.sha256(
                        ("reference:" + name + ":" + case_id).encode("utf-8")
                    ).hexdigest(),
                }
                for name in list(stage_oracle) + list(exact_checks)
            },
            "correctness": {
                "status": "passed",
                "passed": 2,
                "total": 2,
                "min_matched_ratio": 1.0,
                "max_abs_error": 0.0,
                "iterations": [
                    {
                        "iteration": 0,
                        "rank": rank,
                        "passed": True,
                        "finite": True,
                        "matched_ratio": 1.0,
                        "required_matched_ratio": 0.999,
                        "max_abs_error": 0.0,
                        "max_error_cap_passed": True,
                    }
                    for rank in range(2)
                ],
            },
            "iteration_rank_rows": [
                {
                    "rank": rank,
                    "iteration": 0,
                    "status": "passed",
                    "finite": True,
                    "matched_ratio": 1.0,
                    "max_abs_error": 0.0,
                    "max_mixed_error": 0.008,
                    "bad_elements": 0,
                    "total_elements": 512,
                    "meta_ok": True,
                    "stage_passed": True,
                }
                for rank in range(2)
            ],
            "final_output": {
                "finite": True,
                "threshold": 0.01,
                "total_elements": 1024,
                "bad_elements": 0,
                "bad_ratio": 0.0,
                "max_bad_ratio": 0.05,
                "max_mixed_error": 0.008,
                "max_mixed_error_limit": 0.1,
            },
            "solution_sha256": kernel,
        }
        case_path = case_dir / (case_id + ".json")
        write(case_path, json.dumps(raw_case))
        case_evidence.append(
            {
                "uuid": case_id,
                "path": case_path.relative_to(workspace).as_posix(),
                "sha256": digest(case_path),
            }
        )
    return {
        "status": "passed",
        "solution_sha256": kernel,
        "definition_sha256": digest(workspace / "definition.json"),
        "reference_sha256": digest(workspace / "reference.py"),
        "workload_sha256": digest(workspace / "workload.jsonl"),
        "checker": {
            "path": "tools/check_mega_moe.py",
            "sha256": digest(checker),
        },
        "device_run": {
            "path": "evidence/device-run.json",
            "sha256": digest(device_path),
        },
        "stage_oracle": stage_oracle,
        "exact_checks": exact_checks,
        "case_evidence": case_evidence,
        "checker_selftest": {
            "status": "passed",
            "fault_injections": [
                {
                    "stage": name,
                    "fault": "flip_one_byte",
                    "detected": True,
                    "checker_exit_code": 1,
                }
                for name in required_names
            ],
            "clean_controls": [
                {
                    "stage": name,
                    "detected": False,
                    "checker_exit_code": 0,
                }
                for name in required_names
            ],
        },
        "production_equivalence": {
            "status": "passed",
            "debug_intermediates": False,
            "stage_chain_equivalent": True,
            "layout_equivalent": True,
            "comparison_cases": 2,
            "comparison_case_ids": case_ids,
        },
        "epoch_validation": {
            "status": "passed",
            "initial_epochs_tested": [128, 129, 255],
            "initial_epoch": 129,
            "launch_count": 129,
            "handshakes_per_launch": 2,
            "same_layout": True,
            "layout_generation": "g0",
            "wrap_slow_rank": True,
            "wrap_empty_expert": True,
            "layout_change_reinitialized": True,
            "additional_initial_epochs": {
                "128": {"status": "passed", "launch_count": 129},
                "255": {"status": "passed", "launch_count": 129},
            },
            "records": epoch_records,
        },
        "final_output": {
            "status": "passed",
            "finite": True,
            "threshold": 0.01,
            "total_elements": 2048,
            "bad_elements": 0,
            "bad_ratio": 0.0,
            "max_bad_ratio": 0.05,
            "max_mixed_error": 0.008,
            "max_mixed_error_limit": 0.1,
        },
    }


def set_mega_moe_reuse(comm):
    containers = [comm]
    containers.extend(
        case for case in (comm.get("cases") or []) if isinstance(case, dict)
    )
    for item in containers:
        item["reuse_protocol"] = "preserved"
        item["epoch_reset_applicable"] = False
        item.pop("epoch_reset_passed", None)
        item["state_keys_preserved"] = ["route_counts", "rank_sync"]
        item["reuse_validation"].update(
            {
                "state_retained": True,
                "state_progressed": True,
                "layout_reinitialized": True,
            }
        )


def attach_mega_moe_evidence(workspace, data, kernel, variant="a8w4", shared=False, checker_source=None):
    set_mega_moe_reuse(data["communication"])
    data["mega_moe"] = mega_moe_correctness_evidence(
        workspace, kernel, variant, shared, checker_source
    )
    return data


def build_mega_moe_workspace(
    workspace,
    *,
    variant="a8w4",
    shared=False,
    perf="requested",
    call_stages=True,
    checker_source=None,
):
    build_mega_moe_design(workspace, variant=variant, shared=shared)
    if perf != "requested":
        design_path = workspace / "DESIGN.md"
        write(
            design_path,
            design_path.read_text(encoding="utf-8").replace(
                "性能要求：requested", "性能要求：{}".format(perf)
            ),
        )
    source = mega_moe_solution_source(variant, shared, call_stages)
    write(workspace / "solution.py", source)
    solution = {
        "name": "mega_moe_{}".format(variant),
        "definition": "mega_moe_{}".format(variant),
        "author": "tester",
        "spec": {
            "languages": ["python"],
            "target_hardware": ["Ascend950"],
            "entry_point": "solution.py::run",
            "destination_passing_style": False,
            "launch": {
                "world_sizes": [2],
                "transports": ["mte"],
                "symmetric_windows": [
                    "packed",
                    "routes",
                    "route_counts",
                    "expanded",
                    "rank_sync",
                ],
            },
            "mega_moe": {
                "stages": mega_moe_stage_map(variant, shared),
            },
        },
        "sources": [{"path": "solution.py", "content": source}],
    }
    write(workspace / "solution.json", json.dumps(solution))
    write(
        workspace / "tools" / "skeleton_spec.json",
        json.dumps(
            {
                "dtype": "bf16",
                "stages": [
                    {
                        "name": name,
                        "m": 256,
                        "n": 128,
                        "k": 128,
                        "layout_a": "row",
                    }
                    for name in ("gmm1", "gmm2")
                ],
            }
        ),
    )
    for name in ("skeleton.log", "focused.log", "review.md"):
        write(workspace / "evidence" / name, "ok\n")
    kernel = digest(workspace / "solution.py")
    round_result = benchmark_result(workspace, kernel)
    set_mega_moe_reuse(round_result["communication"])
    for name in ("round-1.json", "round-2.json", "round-3.json"):
        write(workspace / "evidence" / name, json.dumps(round_result))
    fulltest = attach_mega_moe_evidence(
        workspace,
        detailed_fulltest_result(workspace, kernel),
        kernel,
        variant,
        shared,
        checker_source,
    )
    benchmark = attach_mega_moe_evidence(
        workspace,
        benchmark_result(workspace, kernel),
        kernel,
        variant,
        shared,
        checker_source,
    )
    write(workspace / "evidence" / "fulltest1.json", json.dumps(fulltest))
    write(workspace / "evidence" / "bench.json", json.dumps(benchmark))
    rows = [
        "| 1 | skeleton | {0} | compile | passed | evidence/skeleton.log |".format(kernel),
        "| 2 | focused test | {0} | run | passed | evidence/focused.log |".format(kernel),
        "| 3 | full test #1 | {0} | run | passed | evidence/fulltest1.json |".format(kernel),
    ]
    write(
        workspace / "ITERATIONS.md",
        "# Iteration Log\n\n## Milestones\n\n"
        "| Iter | Stage | Kernel SHA256 | Command | Result | Evidence |\n"
        "|---|---|---|---|---|---|\n" + "\n".join(rows) + "\n",
    )
    return kernel


def make_mega_moe_finish_workspace(workspace, *, variant="a8w4", shared=False):
    kernel = build_mega_moe_workspace(workspace, variant=variant, shared=shared)
    add_rounds(workspace, rounds=2, mode="explore")
    add_milestone(
        workspace,
        "| 4 | merge | {} | not_applicable | passed | - |".format(kernel),
    )
    add_milestone(
        workspace,
        "| 5 | benchmark | {} | run | passed | evidence/bench.json |".format(kernel),
    )
    add_milestone(
        workspace,
        "| 6 | final review | {} | review | passed | evidence/review.md |".format(
            kernel
        ),
    )
    append_final_verdict(workspace, kernel)
    return kernel


def edit_json(path, editor):
    data = json.loads(path.read_text(encoding="utf-8"))
    editor(data)
    write(path, json.dumps(data))


def refresh_design_digest(workspace, name):
    design = workspace / "DESIGN.md"
    text = design.read_text(encoding="utf-8")
    text = re.sub(
        r"{}(?:\.json)?: [0-9a-f]{{64}}".format(name.removesuffix(".json")),
        "{}: {}".format(name, digest(workspace / name)),
        text,
    )
    write(design, text)


def refresh_evidence_binding(workspace):
    """Re-hash changed workspace inputs in all existing evidence JSONs.

    Used by tests that intentionally edit workload/solution and then simulate a
    fresh run; the gate must still reject stale results when hashes are not
    refreshed.
    """
    solution = json.loads(
        (workspace / "solution.json").read_text(encoding="utf-8")
    )
    bundle = _test_bundle_digest(workspace, solution["sources"])
    for path in (workspace / "evidence").rglob("*.json"):
        if path.name in ("golden.json", "generated-v0.json"):
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            continue
        changed = False
        if isinstance(data.get("solution"), dict):
            data["solution"]["bundle_sha256"] = bundle
            changed = True
        binding = data.get("evidence_binding")
        if isinstance(binding, dict):
            for field in (
                "definition",
                "reference",
                "workload",
                "solution",
                "runner",
                "environment",
            ):
                item = binding.get(field)
                if (
                    isinstance(item, dict)
                    and isinstance(item.get("path"), str)
                    and (workspace / item["path"]).is_file()
                ):
                    item["sha256"] = digest(workspace / item["path"])
            if isinstance(binding.get("solution"), dict):
                binding["solution"]["bundle_sha256"] = bundle
            binding["seed"] = 2026
            changed = True
        if changed:
            write(path, json.dumps(data))


def add_design_coverage_rows(workspace, uuids):
    design_path = workspace / "DESIGN.md"
    text = design_path.read_text(encoding="utf-8")
    anchor = (
        "| comm-001 | 2×64×32 | N/A | 2/32 | 2/64 | 2 | "
        "1/AIV，slot0→slot1→回绕 | 4 KiB / 1 MiB / 4–8 MiB；tail+1 | 覆盖 |"
    )
    if anchor not in text:
        return
    rows = []
    for uuid in uuids:
        if uuid == "comm-001" or ("| {} |".format(uuid)) in text:
            continue
        rows.append(
            "| {} | 2×64×32 | N/A | 2/32 | 2/64 | 2 | "
            "1/AIV，slot0→slot1→回绕 | 4 KiB / 1 MiB / 4–8 MiB；tail+1 | 覆盖 |".format(
                uuid
            )
        )
    if rows:
        write(design_path, text.replace(anchor, "\n".join([anchor] + rows)))


def assert_finish_and_status_reject(tmp_path, expected):
    finish = run_gate("finish", tmp_path)
    assert finish.returncode == 1, finish.stdout
    assert expected in finish.stdout
    status = run_gate("status", tmp_path)
    assert status.returncode == 1, status.stdout
    assert "finish" in status.stdout


def add_milestone(workspace, row):
    path = workspace / "ITERATIONS.md"
    lines = path.read_text(encoding="utf-8").splitlines()
    start = next(
        index
        for index, line in enumerate(lines)
        if line.strip().lower().startswith("## milestones")
    )
    end = next(
        (
            index
            for index in range(start + 1, len(lines))
            if lines[index].startswith("## ")
        ),
        len(lines),
    )
    insert_at = end
    while insert_at > start + 1 and not lines[insert_at - 1].strip():
        insert_at -= 1
    lines.insert(insert_at, row)
    write(path, "\n".join(lines) + "\n")


def add_not_applicable_merge(workspace, kernel):
    add_milestone(
        workspace,
        "| 4 | merge | {} | not_applicable | passed | - |".format(kernel),
    )


def compute_performance_result(kernel):
    return {
        "status": "passed",
        "solution": {"source_sha256": kernel},
        "performance": {
            "status": "passed",
            "candidate": {"mean_ms": 0.12},
            "reference": {"mean_ms": 0.20},
            "speedup": 0.20 / 0.12,
        },
    }


def optimization_result_for_workspace(workspace, kernel):
    definition = json.loads(
        (workspace / "definition.json").read_text(encoding="utf-8")
    )
    if "communication" in definition:
        dev_uuids = [
            json.loads(line)["uuid"]
            for line in (workspace / "workload_dev.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if line.strip()
        ]
        result = benchmark_result(
            workspace,
            kernel,
            uuids=dev_uuids,
            workload_file="workload_dev.jsonl",
        )
        if definition["communication"].get("reuse_protocol") == "preserved":
            set_mega_moe_reuse(result["communication"])
        return result
    return compute_performance_result(kernel)


def add_rounds(workspace, rounds=3, mode="explore", decision="adopted"):
    kernel = digest(workspace / "solution.py")
    source = (workspace / "solution.py").read_text(encoding="utf-8")
    result = optimization_result_for_workspace(workspace, kernel)
    baseline_path = "evidence/optimize/baseline.json"
    write(workspace / baseline_path, json.dumps(result))
    text = "## Optimization Policy\n- mode: {}\n\n".format(mode)
    text += (
        "## Performance Rounds\n\n"
        "| Round | Axis | Bottleneck | Before (ms) | After (ms) | Decision | Evidence |\n"
        "|---|---|---|---|---|---|---|\n"
    )
    text += (
        "| 0 | baseline | initial | 0.12 | 0.12 | baseline | {} |\n".format(
            baseline_path
        )
    )
    for index in range(1, rounds + 1):
        evidence = "evidence/round-{}.json".format(index)
        write(workspace / evidence, json.dumps(result))
        write(
            workspace / "evidence" / "round-{}-kernel-before.py".format(index),
            source,
        )
        text += "| {0} | axis | mte2 | 0.12 | 0.12 | {1} | {2} |\n".format(
            index, decision, evidence
        )
    path = workspace / "ITERATIONS.md"
    write(path, path.read_text(encoding="utf-8") + "\n" + text)


def configure_early_stop(
    workspace,
    *,
    threshold="0.80",
    ratio=0.85,
    non_skeleton=False,
):
    add_rounds(workspace, rounds=0, mode="explore")
    path = workspace / "ITERATIONS.md"
    lines = [
        "",
        "- early_stop: {}".format(
            "mfu >= 0.90" if non_skeleton else "skeleton_ratio >= {}".format(threshold)
        ),
    ]
    if not non_skeleton:
        evidence_path = workspace / "evidence" / "skeleton-ratio.json"
        write(
            evidence_path,
            json.dumps(
                {
                    "status": "passed",
                    "skeleton_ratio": ratio,
                }
            ),
        )
        lines.extend(
            [
                "- skeleton_ratio: {}".format(ratio),
                "- skeleton_ratio_evidence: evidence/skeleton-ratio.json",
            ]
        )
    write(path, path.read_text(encoding="utf-8") + "\n" + "\n".join(lines) + "\n")


def add_quality_review(workspace, sha=None, report=True, p0_safe=0):
    kernel = sha or digest(workspace / "solution.py")
    add_milestone(
        workspace,
        "| 9 | quality-review | {} | subagent review | passed | "
        "evidence/code-quality/review-report.md | 2026-01-01 00:00 |".format(kernel),
    )
    if report:
        write(
            workspace / "evidence" / "code-quality" / "review-report.md",
            "# 代码质量审查报告\n\n"
            "<!-- quality-review: p0_safe={} p1=0 p2=0 abstain=0 -->\n".format(p0_safe),
        )


def test_gate_design_requires_deliverables(tmp_path):
    result = run_gate("design", tmp_path)
    assert result.returncode == 1
    assert "设计交付物缺失" in result.stdout

    build_design(tmp_path)
    result = run_gate("design", tmp_path)
    assert result.returncode == 0, result.stdout


def test_gate_design_rejects_dev_subset_out_of_range(tmp_path):
    build_design(tmp_path, dev_count=29, workload_count=30)
    result = run_gate("design", tmp_path)
    assert result.returncode == 1
    assert "30~40" in result.stdout

    build_design(tmp_path, dev_count=41, workload_count=30)
    result = run_gate("design", tmp_path)
    assert result.returncode == 1
    assert "30~40" in result.stdout


def test_gate_design_allows_small_user_set_without_padding(tmp_path):
    build_design(tmp_path, dev_count=20, workload_count=20)
    result = run_gate("design", tmp_path)
    assert result.returncode == 0, result.stdout

    build_design(tmp_path, dev_count=23, workload_count=20)
    result = run_gate("design", tmp_path)
    assert result.returncode == 0, result.stdout


def test_gate_design_requires_all_user_cases_when_small(tmp_path):
    build_design(tmp_path, dev_count=19, workload_count=20)
    result = run_gate("design", tmp_path)
    assert result.returncode == 1
    assert "全部选入" in result.stdout


def test_gate_design_requires_full_coverage_up_to_40(tmp_path):
    build_design(tmp_path, dev_count=35, workload_count=35)
    result = run_gate("design", tmp_path)
    assert result.returncode == 0, result.stdout

    rows = (tmp_path / "workload_dev.jsonl").read_text(encoding="utf-8").splitlines()
    rows[-1] = json.dumps(
        {
            "uuid": "extra-0000",
            "inputs": {"x": [1, 2, 3, 4]},
            "origin": "agent_supplemented",
        }
    )
    write(tmp_path / "workload_dev.jsonl", "\n".join(rows) + "\n")
    result = run_gate("design", tmp_path)
    assert result.returncode == 1
    assert "全覆盖" in result.stdout


def test_gate_design_requires_30_user_cases_above_40(tmp_path):
    build_design(tmp_path, dev_count=30, workload_count=50)
    result = run_gate("design", tmp_path)
    assert result.returncode == 0, result.stdout

    rows = (tmp_path / "workload_dev.jsonl").read_text(encoding="utf-8").splitlines()
    rows[-1] = json.dumps(
        {
            "uuid": "extra-0000",
            "inputs": {"x": [1, 2, 3, 4]},
            "origin": "agent_supplemented",
        }
    )
    write(tmp_path / "workload_dev.jsonl", "\n".join(rows) + "\n")
    result = run_gate("design", tmp_path)
    assert result.returncode == 1
    assert "至少包含 30 条用户用例" in result.stdout


def test_gate_design_allows_small_agent_generated_dev_subset(tmp_path):
    build_design(
        tmp_path,
        dev_count=6,
        workload_count=12,
        workload_origin="agent_supplemented",
    )
    result = run_gate("design", tmp_path)
    assert result.returncode == 0, result.stdout


def test_gate_develop_requires_focused_test_record(tmp_path):
    build_workspace(tmp_path)
    path = tmp_path / "ITERATIONS.md"
    kept = [
        line
        for line in path.read_text(encoding="utf-8").splitlines()
        if "focused test" not in line
    ]
    write(path, "\n".join(kept) + "\n")

    result = run_gate("develop", tmp_path)
    assert result.returncode == 1
    assert "focused test" in result.stdout


def test_gate_optimize_requires_two_rounds_in_explore_mode(tmp_path):
    build_workspace(tmp_path)
    add_rounds(tmp_path, rounds=1)

    result = run_gate("optimize", tmp_path)
    assert result.returncode == 1
    assert "至少 2 轮" in result.stdout


def test_gate_optimize_allows_zero_rounds_with_skeleton_early_stop(tmp_path):
    build_workspace(tmp_path)
    configure_early_stop(tmp_path)

    result = run_gate("optimize", tmp_path)
    assert result.returncode == 0, result.stdout


def build_mmad_design(workspace, stages, listed):
    design = (workspace / "DESIGN.md").read_text(encoding="utf-8")
    design += "\n是否含 MMAD：是\n\n- 全部 matmul 阶段清单（逐行）：{}\n".format(listed)
    write(workspace / "DESIGN.md", design)
    (workspace / "tools").mkdir(exist_ok=True)
    write(
        workspace / "tools" / "skeleton_spec.json",
        json.dumps(
            {
                "dtype": "bf16",
                "stages": [
                    {"name": name, "m": 1024, "n": 1024, "k": 1024, "layout_a": "row"}
                    for name in stages
                ],
            }
        ),
    )


def test_gate_develop_rejects_matmul_without_skeleton_spec(tmp_path):
    build_workspace(tmp_path)
    build_mmad_design(
        tmp_path,
        stages=["logits"],
        listed=(
            "logits / k1 / 60% / 1024,1024,1024,bf16 / case-0000；"
            "dh / k2 / 40% / 1024,1024,1024,bf16 / case-0000"
        ),
    )

    result = run_gate("develop", tmp_path)
    assert result.returncode == 1
    assert "没有对应的骨架 spec" in result.stdout


def test_gate_develop_rejects_spec_stage_missing_from_design(tmp_path):
    build_workspace(tmp_path)
    build_mmad_design(
        tmp_path,
        stages=["logits", "dw"],
        listed="logits / k1 / 100% / 1024,1024,1024,bf16 / case-0000",
    )

    result = run_gate("develop", tmp_path)
    assert result.returncode == 1
    assert "未在 DESIGN 登记" in result.stdout


def test_gate_develop_accepts_matching_matmul_lists(tmp_path):
    build_workspace(tmp_path)
    build_mmad_design(
        tmp_path,
        stages=["logits", "dh"],
        # 模板的真实写法：整行包在一个反引号里，多项用 `；` 分隔
        listed=(
            "`logits / k1 / 60% / 1024,1024,1024,bf16 / case-0000；"
            "dh / k2 / 40% / 1024,1024,1024,bf16 / case-0000`"
        ),
    )

    result = run_gate("develop", tmp_path)
    assert result.returncode == 0, result.stdout


def test_gate_develop_rejects_partially_registered_matmul_spec(tmp_path):
    """整行反引号的清单必须逐项解析，否则 spec 少登记阶段会被漏掉。"""
    build_workspace(tmp_path)
    build_mmad_design(
        tmp_path,
        stages=["logits"],
        listed=(
            "`logits / k1 / 60% / 1024,1024,1024,bf16 / case-0000；"
            "dh / k2 / 20% / 1024,1024,1024,bf16 / case-0000；"
            "dw / k3 / 20% / 1024,1024,1024,bf16 / case-0000`"
        ),
    )

    result = run_gate("develop", tmp_path)
    assert result.returncode == 1
    assert "没有对应的骨架 spec" in result.stdout


def test_gate_develop_accepts_overview_when_detail_list_shrinks(tmp_path):
    """概览行与明细清单合并解析：明细缩水但概览齐全时不误判。"""
    build_workspace(tmp_path)
    build_mmad_design(
        tmp_path,
        stages=["logits", "dh", "dw"],
        listed="`logits / k1 / 100% / 1024,1024,1024,bf16 / case-0000`",
    )
    design = (tmp_path / "DESIGN.md").read_text(encoding="utf-8")
    design += (
        "\n- 包含的 matmul 阶段：`logits`、`dh`、`dw`；纯 vector 算子不适用。\n"
        "\n其他阶段 dh 与 dw 的流水与 logits 同构。\n"
    )
    write(tmp_path / "DESIGN.md", design)

    result = run_gate("develop", tmp_path)
    assert result.returncode == 0, result.stdout


def test_gate_optimize_rejects_non_skeleton_early_stop(tmp_path):
    build_workspace(tmp_path)
    configure_early_stop(tmp_path, non_skeleton=True)

    result = run_gate("optimize", tmp_path)
    assert result.returncode == 1
    assert "skeleton_ratio" in result.stdout


def early_stop_workspace(tmp_path, threshold="0.80"):
    build_workspace(tmp_path)
    configure_early_stop(tmp_path, threshold=threshold)


def test_gate_optimize_rejects_lowered_early_stop_threshold(tmp_path):
    """门槛不得自行降低，否则 0.5 也能收口。"""
    early_stop_workspace(tmp_path, threshold="0.50")

    result = run_gate("optimize", tmp_path)
    assert result.returncode == 1
    assert "不能低于 0.80" in result.stdout


def rewrite_kernel(workspace, source="def run(x):\n    return x + 1\n"):
    write(workspace / "solution.py", source)
    solution = json.loads((workspace / "solution.json").read_text(encoding="utf-8"))
    solution["sources"] = [{"path": "solution.py", "content": source}]
    solution.pop("kernel_sha256", None)
    write(workspace / "solution.json", json.dumps(solution))
    return digest(workspace / "solution.py")


def test_gate_optimize_allows_adopted_round_kernel_change(tmp_path):
    build_workspace(tmp_path)
    add_rounds(tmp_path, rounds=3)
    rewrite_kernel(tmp_path)

    result = run_gate("optimize", tmp_path)
    assert result.returncode == 0, result.stdout


def test_gate_fulltest_accepts_second_run_after_kernel_change(tmp_path):
    build_workspace(tmp_path)
    kernel = rewrite_kernel(tmp_path)
    add_milestone(
        tmp_path,
        "| 4 | full test #2 | {} | run | passed | evidence/fulltest2.json |".format(
            kernel
        ),
    )

    result = run_gate("fulltest", tmp_path)
    assert result.returncode == 0, result.stdout

    result = run_gate("develop", tmp_path)
    assert result.returncode == 0, result.stdout


def test_gate_fulltest_accepts_third_run_after_kernel_change(tmp_path):
    build_workspace(tmp_path)
    kernel = rewrite_kernel(tmp_path)
    write(tmp_path / "evidence" / "fulltest3.json", "ok\n")
    add_milestone(
        tmp_path,
        "| 4 | full test #3 | {} | run | passed | evidence/fulltest3.json |".format(
            kernel
        ),
    )

    result = run_gate("fulltest", tmp_path)
    assert result.returncode == 0, result.stdout


def test_gate_merge_requires_fusion_record_when_declared(tmp_path):
    base = build_workspace(tmp_path)
    design = tmp_path / "DESIGN.md"
    write(design, design.read_text(encoding="utf-8") + "\nmerge_required: true\n")

    result = run_gate("merge", tmp_path)
    assert result.returncode == 1
    assert "merge passed" in result.stdout

    fused = rewrite_kernel(tmp_path)
    write(tmp_path / "evidence" / "merge.json", "ok\n")
    write(tmp_path / "evidence" / "focused-fused.log", "ok\n")
    add_milestone(
        tmp_path,
        "| 4 | merge | {} | run baseline={} | passed | evidence/merge.json |".format(
            fused, base
        ),
    )
    add_milestone(
        tmp_path,
        "| 5 | focused test | {} | run | passed | evidence/focused-fused.log |".format(
            fused
        ),
    )
    add_milestone(
        tmp_path,
        "| 6 | full test #2 | {} | run | passed | evidence/fulltest2.json |".format(
            fused
        ),
    )

    result = run_gate("merge", tmp_path)
    assert result.returncode == 0, result.stdout


def test_gate_merge_requires_baseline_fulltest1(tmp_path):
    base = build_workspace(tmp_path)
    design = tmp_path / "DESIGN.md"
    write(design, design.read_text(encoding="utf-8") + "\nmerge_required: true\n")
    fused = rewrite_kernel(tmp_path)
    path = tmp_path / "ITERATIONS.md"
    lines = [
        line
        for line in path.read_text(encoding="utf-8").splitlines()
        if "full test #1" not in line
    ]
    write(path, "\n".join(lines) + "\n")
    write(tmp_path / "evidence" / "merge.json", "ok\n")
    write(tmp_path / "evidence" / "focused-fused.log", "ok\n")
    add_milestone(
        tmp_path,
        "| 4 | merge | {} | run baseline={} | passed | evidence/merge.json |".format(
            fused, base
        ),
    )
    add_milestone(
        tmp_path,
        "| 5 | focused test | {} | run | passed | evidence/focused-fused.log |".format(
            fused
        ),
    )
    add_milestone(
        tmp_path,
        "| 6 | full test #2 | {} | run | passed | evidence/fulltest2.json |".format(
            fused
        ),
    )

    result = run_gate("merge", tmp_path)
    assert result.returncode == 1
    assert "full test #1" in result.stdout


def test_gate_merge_rejects_fulltest1_only_on_fused_kernel(tmp_path):
    build_workspace(tmp_path)
    design = tmp_path / "DESIGN.md"
    write(design, design.read_text(encoding="utf-8") + "\nmerge_required: true\n")
    fused = rewrite_kernel(tmp_path)
    path = tmp_path / "ITERATIONS.md"
    lines = [
        line
        for line in path.read_text(encoding="utf-8").splitlines()
        if "full test #1" not in line
    ]
    write(path, "\n".join(lines) + "\n")
    add_milestone(
        tmp_path,
        "| 7 | full test #1 | {} | run | passed | evidence/fulltest1.json |".format(
            fused
        ),
    )
    write(tmp_path / "evidence" / "merge.json", "ok\n")
    write(tmp_path / "evidence" / "focused-fused.log", "ok\n")
    add_milestone(
        tmp_path,
        "| 4 | merge | {} | run | passed | evidence/merge.json |".format(fused),
    )
    add_milestone(
        tmp_path,
        "| 5 | focused test | {} | run | passed | evidence/focused-fused.log |".format(
            fused
        ),
    )
    add_milestone(
        tmp_path,
        "| 6 | full test #2 | {} | run | passed | evidence/fulltest2.json |".format(
            fused
        ),
    )

    result = run_gate("merge", tmp_path)
    assert result.returncode == 1
    assert "融合前" in result.stdout


def test_gate_merge_accepts_fulltest3_after_kernel_change(tmp_path):
    base = build_workspace(tmp_path)
    design = tmp_path / "DESIGN.md"
    write(design, design.read_text(encoding="utf-8") + "\nmerge_required: true\n")
    fused = rewrite_kernel(tmp_path)
    write(tmp_path / "evidence" / "merge.json", "ok\n")
    write(tmp_path / "evidence" / "focused-fused.log", "ok\n")
    add_milestone(
        tmp_path,
        "| 4 | merge | {} | run baseline={} | passed | evidence/merge.json |".format(
            fused, base
        ),
    )
    add_milestone(
        tmp_path,
        "| 5 | focused test | {} | run | passed | evidence/focused-fused.log |".format(
            fused
        ),
    )
    add_milestone(
        tmp_path,
        "| 6 | full test #2 | {} | run | passed | evidence/fulltest2.json |".format(
            fused
        ),
    )

    tuned = rewrite_kernel(tmp_path, source="def run(x):\n    return x + 2\n")
    write(tmp_path / "evidence" / "fulltest3.json", "ok\n")
    add_milestone(
        tmp_path,
        "| 7 | full test #3 | {} | run | passed | evidence/fulltest3.json |".format(
            tuned
        ),
    )

    result = run_gate("merge", tmp_path)
    assert result.returncode == 0, result.stdout
    assert "full test #3" in result.stdout


def test_gate_merge_accepts_not_applicable_when_not_declared(tmp_path):
    kernel = build_workspace(tmp_path)

    result = run_gate("merge", tmp_path)
    assert result.returncode == 1
    assert "not_applicable" in result.stdout

    add_milestone(
        tmp_path,
        "| 4 | merge | {} | not required | passed | - |".format(kernel),
    )
    result = run_gate("merge", tmp_path)
    assert result.returncode == 0, result.stdout


def test_gate_benchmark_exempts_fulltest_when_kernel_unchanged(tmp_path):
    kernel = build_workspace(tmp_path)
    add_rounds(tmp_path, rounds=3, decision="rejected")
    add_quality_review(tmp_path, sha=kernel)
    add_milestone(
        tmp_path,
        "| 4 | benchmark | {} | run | passed | evidence/bench.json |".format(kernel),
    )

    result = run_gate("benchmark", tmp_path)
    assert result.returncode == 0, result.stdout


def test_gate_benchmark_requires_fulltest_after_kernel_change(tmp_path):
    build_workspace(tmp_path)
    add_rounds(tmp_path, rounds=3)
    kernel = rewrite_kernel(tmp_path)
    add_quality_review(tmp_path, sha=kernel)

    result = run_gate("benchmark", tmp_path)
    assert result.returncode == 1
    assert "full test #2" in result.stdout

    add_milestone(
        tmp_path,
        "| 4 | full test #2 | {} | run | passed | evidence/fulltest2.json |".format(
            kernel
        ),
    )
    add_milestone(
        tmp_path,
        "| 5 | benchmark | {} | run | passed | evidence/bench.json |".format(kernel),
    )
    result = run_gate("benchmark", tmp_path)
    assert result.returncode == 0, result.stdout


def test_gate_finish_requires_merge_when_declared(tmp_path):
    kernel = build_workspace(tmp_path, perf="none")
    design = tmp_path / "DESIGN.md"
    write(
        design,
        design.read_text(encoding="utf-8").replace(
            "merge_required: false", "merge_required: true"
        ),
    )
    add_rounds(tmp_path, rounds=3, decision="rejected")
    add_milestone(
        tmp_path,
        "| 4 | full test #2 | {} | run | passed | evidence/fulltest2.json |".format(
            kernel
        ),
    )
    add_quality_review(tmp_path, sha=kernel)
    add_milestone(
        tmp_path,
        "| 5 | final review | {} | review | passed | evidence/review.md |".format(
            kernel
        ),
    )
    append_final_verdict(tmp_path, kernel)

    result = run_gate("finish", tmp_path)
    assert result.returncode == 1
    assert "merge passed" in result.stdout

    write(tmp_path / "evidence" / "merge.json", "ok\n")
    add_milestone(
        tmp_path,
        "| 6 | merge | {} | run | passed | evidence/merge.json |".format(kernel),
    )
    result = run_gate("finish", tmp_path)
    assert result.returncode == 0, result.stdout


def test_gate_finish_reuses_fulltest1_when_kernel_unchanged(tmp_path):
    kernel = build_workspace(tmp_path, perf="none")
    add_not_applicable_merge(tmp_path, kernel)
    add_rounds(tmp_path, rounds=3, decision="rejected")
    add_quality_review(tmp_path, sha=kernel)
    add_milestone(
        tmp_path,
        "| 4 | final review | {} | review | passed | evidence/review.md |".format(
            kernel
        ),
    )
    append_final_verdict(tmp_path, kernel)

    result = run_gate("finish", tmp_path)
    assert result.returncode == 0, result.stdout


def set_milestones(workspace, rows):
    write(
        workspace / "ITERATIONS.md",
        "# Iteration Log\n\n## Milestones\n\n"
        "| Iter | Stage | Kernel SHA256 | Command | Result | Evidence |\n"
        "|---|---|---|---|---|---|\n" + "\n".join(rows) + "\n",
    )


def test_gate_design_requires_execution_mode(tmp_path):
    build_design(tmp_path, mode=None)
    result = run_gate("design", tmp_path)
    assert result.returncode == 1
    assert "执行模式" in result.stdout

    build_design(tmp_path, mode="unknown")
    result = run_gate("design", tmp_path)
    assert result.returncode == 1
    assert "执行模式非法" in result.stdout


def test_gate_remote_detached_stops_after_code_generation(tmp_path):
    kernel = build_workspace(tmp_path, mode="remote-detached")
    set_milestones(
        tmp_path,
        [
            "| 1 | skeleton | {0} | compile | passed | evidence/skeleton.log |".format(
                kernel
            ),
            "| 2 | focused test | {0} | run | deferred | run_focused.sh |".format(
                kernel
            ),
        ],
    )

    result = run_gate("develop", tmp_path)
    assert result.returncode == 0, result.stdout
    assert "代码生成完成" in result.stdout

    for stage in ("fulltest", "optimize", "benchmark", "finish"):
        result = run_gate(stage, tmp_path)
        assert result.returncode == 1, (stage, result.stdout)


def test_gate_remote_detached_requires_skeleton_before_focused(tmp_path):
    kernel = build_workspace(tmp_path, mode="remote-detached")
    set_milestones(
        tmp_path,
        [
            "| 1 | skeleton | {0} | python3 tools/skeleton_gemm.py | blocked | - |".format(
                kernel
            ),
            "| 2 | focused test | {0} | run | passed | evidence/focused.log |".format(
                kernel
            ),
        ],
    )

    result = run_gate("develop", tmp_path)
    assert result.returncode == 1
    assert "skeleton 未 passed" in result.stdout

    set_milestones(
        tmp_path,
        [
            "| 1 | skeleton | {0} | python3 tools/skeleton_gemm.py | passed | evidence/skeleton.log |".format(
                kernel
            ),
            "| 2 | focused test | {0} | run | passed | evidence/focused.log |".format(
                kernel
            ),
        ],
    )

    result = run_gate("develop", tmp_path)
    assert result.returncode == 0, result.stdout


def test_design_registers_reference_sample_runnability():
    design = skill_text("catlass-python-design")
    assert "参考样例可运行性" in design
    assert "not_run" in design
    template = (ROOT / "catlass-python-design/templates/DESIGN.md").read_text(
        encoding="utf-8"
    )
    assert "参考样例可运行性" in template
    develop = skill_text("catlass-python-develop")
    assert "参考样例可运行性" in develop


def test_precision_upgrade_allows_implementation_order_changes():
    for name in ("catlass-python-design", "catlass-python-develop"):
        text = skill_text(name)
        assert "精度不降即可自由实现" in text, name
        assert "不再要求逐项复现标杆" in text, name
    knowledge = kb_card("runbooks/runtime/multi_kernel_precision_localization.md")
    assert "精度不降即可自由实现" in knowledge
    assert "online / 两遍式" in knowledge
    assert "误差界不劣于标杆" in knowledge


def test_gate_remote_detached_rejects_deferred_full_test(tmp_path):
    kernel = build_workspace(tmp_path, mode="remote-detached")
    set_milestones(
        tmp_path,
        [
            "| 1 | skeleton | {0} | compile | passed | evidence/skeleton.log |".format(
                kernel
            ),
            "| 2 | focused test | {0} | run | deferred | run_focused.sh |".format(
                kernel
            ),
            "| 3 | full test #1 | {0} | run | deferred | run_full_test_1.sh |".format(
                kernel
            ),
            "| 4 | optimize | {0} | run | deferred | run_optimize.sh |".format(kernel),
            "| 5 | full test #2 | {0} | run | deferred | run_full_test_2.sh |".format(
                kernel
            ),
            "| 6 | benchmark | {0} | run | deferred | run_bench.sh |".format(kernel),
        ],
    )

    for stage in ("fulltest", "optimize", "benchmark", "finish"):
        result = run_gate(stage, tmp_path)
        assert result.returncode == 1, (stage, result.stdout)
    assert "必须先连接远端" in run_gate("fulltest", tmp_path).stdout


def test_gate_design_requires_perf_demand(tmp_path):
    build_design(tmp_path, perf=None)
    result = run_gate("design", tmp_path)
    assert result.returncode == 1
    assert "性能要求" in result.stdout

    build_design(tmp_path, perf="unknown")
    result = run_gate("design", tmp_path)
    assert result.returncode == 1
    assert "性能要求非法" in result.stdout


def test_gate_accepts_bold_declarations_from_template(tmp_path):
    build_design(tmp_path, mode="remote-detached", perf="none")
    design = (tmp_path / "DESIGN.md").read_text(encoding="utf-8")
    design = design.replace(
        "执行模式：remote-detached", "- **执行模式：** `remote-detached`"
    )
    design = design.replace("性能要求：none", "- **性能要求：** `none`")
    write(tmp_path / "DESIGN.md", design)

    result = run_gate("design", tmp_path)
    assert result.returncode == 0, result.stdout
    assert "remote-detached" in result.stdout
    assert "性能要求 none" in result.stdout


def test_gate_design_requires_merge_required_declaration(tmp_path):
    build_design(tmp_path)
    path = tmp_path / "DESIGN.md"
    write(
        path,
        path.read_text(encoding="utf-8").replace("merge_required: false\n\n", ""),
    )

    result = run_gate("design", tmp_path)
    assert result.returncode == 1
    assert "merge_required" in result.stdout


def test_gate_benchmark_skipped_when_perf_not_requested(tmp_path):
    kernel = build_workspace(tmp_path, perf="none")
    add_not_applicable_merge(tmp_path, kernel)
    add_rounds(tmp_path, rounds=3)
    add_quality_review(tmp_path, sha=kernel)
    add_milestone(
        tmp_path,
        "| 4 | full test #2 | {} | run | passed | evidence/fulltest2.json |".format(
            kernel
        ),
    )

    result = run_gate("benchmark", tmp_path)
    assert result.returncode == 0, result.stdout
    assert "跳过 benchmark" in result.stdout

    result = run_gate("finish", tmp_path)
    assert result.returncode == 1
    assert "final review" in result.stdout

    add_milestone(
        tmp_path,
        "| 5 | final review | {} | review | passed | evidence/review.md |".format(
            kernel
        ),
    )
    append_final_verdict(tmp_path, kernel)
    result = run_gate("finish", tmp_path)
    assert result.returncode == 0, result.stdout


def test_gate_benchmark_required_when_perf_requested(tmp_path):
    kernel = build_workspace(tmp_path, perf="requested")
    add_rounds(tmp_path, rounds=3)
    add_quality_review(tmp_path, sha=kernel)
    add_milestone(
        tmp_path,
        "| 4 | full test #2 | {} | run | passed | evidence/fulltest2.json |".format(
            kernel
        ),
    )

    result = run_gate("benchmark", tmp_path)
    assert result.returncode == 1
    assert "benchmark passed" in result.stdout


def test_gate_deferred_requires_rerun_command(tmp_path):
    kernel = build_workspace(tmp_path, mode="remote-detached")
    set_milestones(
        tmp_path,
        [
            "| 1 | skeleton | {0} | compile | passed | evidence/skeleton.log |".format(
                kernel
            ),
            "| 2 | focused test | {0} | - | deferred | - |".format(kernel),
        ],
    )

    result = run_gate("develop", tmp_path)
    assert result.returncode == 1
    assert "精确重跑命令" in result.stdout


@pytest.mark.parametrize("mode", ("remote-connected", "local"))
def test_gate_non_deferred_modes_reject_deferred(tmp_path, mode):
    kernel = build_workspace(tmp_path, mode=mode)
    set_milestones(
        tmp_path,
        [
            "| 1 | skeleton | {0} | compile | passed | evidence/skeleton.log |".format(
                kernel
            ),
            "| 2 | focused test | {0} | run_focused.sh | deferred | - |".format(kernel),
        ],
    )

    result = run_gate("develop", tmp_path)
    assert result.returncode == 1
    assert "remote-detached" in result.stdout


def test_gate_finish_requires_final_review_and_verdict(tmp_path):
    kernel = build_workspace(tmp_path)
    add_not_applicable_merge(tmp_path, kernel)
    add_rounds(tmp_path, rounds=3)
    add_quality_review(tmp_path, sha=kernel)
    add_milestone(
        tmp_path,
        "| 4 | full test #2 | {} | run | passed | evidence/fulltest2.json |".format(
            kernel
        ),
    )
    add_milestone(
        tmp_path,
        "| 5 | benchmark | {} | run | passed | evidence/bench.json |".format(kernel),
    )

    result = run_gate("finish", tmp_path)
    assert result.returncode == 1
    assert "final review" in result.stdout

    add_milestone(
        tmp_path,
        "| 6 | final review | {} | review | passed | evidence/review.md |".format(
            kernel
        ),
    )
    append_final_verdict(tmp_path, kernel)
    result = run_gate("finish", tmp_path)
    assert result.returncode == 0, result.stdout


def test_gate_qualityreview_requires_passed_record_when_explicit(tmp_path):
    kernel = build_workspace(tmp_path)
    add_rounds(tmp_path, rounds=2)

    # 显式运行 qualityreview 且无记录时 FAIL（可选自检的语义）
    result = run_gate("qualityreview", tmp_path)
    assert result.returncode == 1
    assert "quality-review" in result.stdout

    add_quality_review(tmp_path, sha=kernel)
    result = run_gate("qualityreview", tmp_path)
    assert result.returncode == 0, result.stdout


def test_gate_qualityreview_accepts_record_without_sha_binding(tmp_path):
    build_workspace(tmp_path)
    add_rounds(tmp_path, rounds=2)
    add_quality_review(tmp_path, sha="0" * 64)

    result = run_gate("qualityreview", tmp_path)
    assert result.returncode == 0, result.stdout


def test_gate_qualityreview_requires_report_file(tmp_path):
    kernel = build_workspace(tmp_path)
    add_rounds(tmp_path, rounds=2)
    add_quality_review(tmp_path, sha=kernel, report=False)

    result = run_gate("qualityreview", tmp_path)
    assert result.returncode == 1
    assert "证据路径不存在" in result.stdout


def test_gate_qualityreview_ignores_p0_counts(tmp_path):
    kernel = build_workspace(tmp_path)
    add_rounds(tmp_path, rounds=2)
    add_quality_review(tmp_path, sha=kernel, p0_safe=2)

    result = run_gate("qualityreview", tmp_path)
    assert result.returncode == 0, result.stdout


def test_gate_qualityreview_optional_under_early_stop(tmp_path):
    kernel = build_workspace(tmp_path)
    add_rounds(tmp_path, rounds=0, mode="explore")
    path = tmp_path / "ITERATIONS.md"
    write(
        path,
        path.read_text(encoding="utf-8") + "\n- early_stop: skeleton_ratio >= 0.80\n",
    )

    # early_stop 收尾不要求质量审查：显式跑 qualityreview 才 FAIL
    result = run_gate("qualityreview", tmp_path)
    assert result.returncode == 1
    assert "quality-review" in result.stdout

    add_quality_review(tmp_path, sha=kernel)
    result = run_gate("qualityreview", tmp_path)
    assert result.returncode == 0, result.stdout


def test_gate_finish_allows_missing_quality_review(tmp_path):
    kernel = build_workspace(tmp_path, perf="none")
    add_rounds(tmp_path, rounds=3, decision="rejected")
    add_not_applicable_merge(tmp_path, kernel)
    add_milestone(
        tmp_path,
        "| 4 | final review | {} | review | passed | evidence/review.md |".format(
            kernel
        ),
    )
    append_final_verdict(tmp_path, kernel)

    # 质量审查改为用户显式发起：缺记录不再阻断 finish
    result = run_gate("finish", tmp_path)
    assert result.returncode == 0, result.stdout


def test_catccos_knowledge_reuses_existing_skill_and_indexes_mega_moe():
    refs = _kb_references_root()
    required = (
        "catccos-index.md",
        "catccos-sample-catalog.md",
        "catccos-sample-index.json",
        "catccos-verification-and-profiling.md",
        "catccos-source-manifest.json",
        "catccos-query-vocabulary.yaml",
        "catccos-reference-matrix.md",
        "catccos-maintenance.md",
        "catccos-design-template.md",
        "catccos-learned-entry.md",
    )
    for name in required:
        path = refs / name
        assert path.is_file(), path
        assert path.read_text(encoding="utf-8").strip(), path

    skill_refs = ROOT / "catlass-python-knowledge" / "references"
    for name in (
        "common-entry-standards.md",
        "debug-entry-standards.md",
        "dsl-entry-standards.md",
        "learned-entry-standards.md",
        "operator-entry-standards.md",
        "optimization-entry-standards.md",
        "profiler-entry-standards.md",
        "query-vocabulary.yaml",
    ):
        assert (skill_refs / name).is_file(), name
    assert (
        ROOT / "catlass-python-knowledge" / "templates" / "learned-entry.md"
    ).is_file()

    index = json.loads((refs / "catccos-sample-index.json").read_text(encoding="utf-8"))
    manifest = json.loads(
        (refs / "catccos-source-manifest.json").read_text(encoding="utf-8")
    )
    commit = "d6d5197547b518ebb43083ef16a979e89341448e"
    assert index["source_commit"] == commit
    assert manifest["source_commit"] == commit

    python_samples = {item["id"]: item for item in index["python_dsl"]["samples"]}
    assert set(python_samples) == {
        "python_matmul_reduce_scatter",
        "quant_matmul_alltoall",
        "mega_moe",
    }
    mega_moe = python_samples["mega_moe"]
    assert "python/tla_dist_dsl/examples/mega_moe/mega_moe.py" == mega_moe["path"]
    support = set(mega_moe["support"])
    for module in (
        "prepare.py",
        "dispatch.py",
        "communication.py",
        "compute.py",
        "gmm.py",
        "weight_prologue.py",
        "activation.py",
        "combine.py",
        "unpermute.py",
        "shared_experts.py",
        "schedule.py",
        "protocol.py",
        "events.py",
        "constants.py",
        "layouts.py",
        "policy.py",
        "validation/checks.py",
        "validation/reference.py",
    ):
        assert "python/tla_dist_dsl/examples/mega_moe/{}".format(module) in support
    assert set(mega_moe["tests"]) == {
        "python/tla_dist_dsl/tests/test_mega_moe.py",
        "python/tla_dist_dsl/tests/test_mega_moe_communication.py",
        "python/tla_dist_dsl/tests/test_mega_moe_reference.py",
        "python/tla_dist_dsl/tests/test_mega_moe_layouts.py",
        "python/tla_dist_dsl/tests/test_mega_moe_host.py",
        "python/tla_dist_dsl/tests/test_mega_moe_benchmark.py",
        "python/tla_dist_dsl/tests/test_mega_moe_epilogue.py",
        "python/tla_dist_dsl/tests/test_mega_moe_unpermute_alignment.py",
    }
    for feature in (
        "cross-launch state",
        "dynamic resource planning",
        "staged validation",
        "mixed-error check",
    ):
        assert feature in mega_moe["features"]
    assert len(index["communication_samples"]) >= 50

    ids = [
        item["id"]
        for item in (
            index["python_dsl"]["samples"] + index["communication_samples"]
        )
    ]
    assert len(ids) == len(set(ids))
    manifest_paths = {item["path"] for item in manifest["files"]}
    assert "python/tla_dist_dsl/examples/mega_moe/mega_moe.py" in manifest_paths
    assert "python/tla_dist_dsl/examples/mega_moe/protocol.py" in manifest_paths
    assert "python/tla_dist_dsl/examples/mega_moe/unpermute.py" in manifest_paths
    assert set(mega_moe["tests"]) <= manifest_paths
    for path in set(mega_moe["support"]) | {mega_moe["path"]}:
        if not path.endswith("/"):
            assert path in manifest_paths


def test_catccos_knowledge_query_vocabulary_and_playbook_are_connected():
    base_vocabulary = (
        ROOT / "catlass-python-knowledge" / "references" / "query-vocabulary.yaml"
    ).read_text(encoding="utf-8")
    communication_vocabulary = (
        _kb_references_root() / "catccos-query-vocabulary.yaml"
    ).read_text(encoding="utf-8")
    assert "  flash-attention:\n" in base_vocabulary
    for family in (
        "all-reduce",
        "all-gather",
        "reduce-scatter",
        "all-to-all",
        "all-to-all-v",
        "moe-dispatch-combine",
        "mega-moe",
    ):
        assert "  {}:\n".format(family) in communication_vocabulary

    local_bridge = "\n".join(
        (
            skill_text("catlass-python-knowledge"),
            (_kb_references_root() / "catccos-index.md").read_text(encoding="utf-8"),
            (
                _kb_references_root()
                / "catccos-verification-and-profiling.md"
            ).read_text(encoding="utf-8"),
        )
    )
    knowledge_paths = (
        "apis/tla_dist.md",
        "concepts/multi_rank_communication_synchronization.md",
        "guides/multi_rank_communication_patterns.md",
        "guides/operator_playbooks/moe/mega_moe.md",
        "guides/multi_rank_validation_and_profiling.md",
        "optimizations/megamoe_scheduling_and_resource_tuning.md",
        "runbooks/runtime/multi_rank_communication_hang_and_residue.md",
    )
    for relative in knowledge_paths:
        assert "knowledge/ops/catlass-dsl/{}".format(relative) in local_bridge

    kb_root = _kb_root()
    if kb_root is None:
        pytest.skip("cannbot-knowledge not found; set CANNBOT_KNOWLEDGE_ROOT")
    technical = local_bridge + "\n" + "\n".join(
        (
            kb_root / "ops" / "catlass-dsl" / relative
        ).read_text(encoding="utf-8")
        for relative in knowledge_paths
    )
    for token in (
        "packed",
        "route_counts",
        "rank_sync",
        "dispatch_ready",
        "gmm2_ready",
        "shared_experts",
        "weight_prologue",
        "unpermute",
        "epoch",
        "0x80..0xff",
        "((initial_epoch & 127) - 1) & 127",
        "((count + 1) & 127) | 128",
        "l1 scale b",
        "512 kib",
        "plan_input_layout",
        "plan_input_config",
        "estimate_ready_flag_elements",
        "plan_unpermute_rows_layout",
        "plan_unpermute_cols_layout",
        "_unpermute_ub_partition",
        "ceil_div(n + topk - 1, topk)",
        "slot_bytes=8224",
        "state_keys_preserved",
        "layout_reinitialized",
    ):
        assert token in technical.lower()

    matrix = kb_card("guides/mega_moe_capability_matrix.md")
    for item in ("M01", "M05", "M10", "M13", "M15", "M20", "M21", "M26"):
        assert item in matrix


def test_communication_extension_reuses_existing_workflow_and_stages():
    patch = (
        _kb_references_root() / "catccos-workflow-patch.md"
    ).read_text(encoding="utf-8")
    assert "通信算子复用本工作流的全部阶段、产物、`gate.py`" in patch
    assert ".catlass-python/references/catccos" in patch
    assert "catccos-index.md" in patch
    assert "all_ranks_passed" in communication_stage_text(
        "catlass-python-workflow"
    )
    assert "算子类型：compute | communication | fused_compute_comm" in patch
    assert "通信算子扩展" in patch
    assert "catccos" in patch.lower()

    for name in (
        "catlass-python-design",
        "catlass-python-develop",
        "catlass-python-bench",
        "catlass-python-optimize",
    ):
        text = skill_text(name)
        assert "## 通信算子扩展" not in text, name
    assert not (ROOT.parent / "catccos-python-workflow").exists()


def test_communication_skills_enforce_megamoe_lifecycle_state_and_precision():
    design = communication_stage_text("catlass-python-design")
    template = (_kb_references_root() / "catccos-design-template.md").read_text(
        encoding="utf-8"
    )
    develop = communication_stage_text("catlass-python-develop")
    bench = communication_stage_text("catlass-python-bench")
    optimize = communication_stage_text("catlass-python-optimize")

    for token in (
        "同步与资源生命周期",
        "单份大小",
        "防死锁措施",
        "operator_profile",
        "resource_plan",
        "ceil_div(n + topk - 1, topk)",
    ):
        assert token in design
        assert token in template
    assert "structural_verdict: single" in design
    for token in (
        "reuse_protocol",
        "preserved",
        "state_keys_preserved",
        "state_progressed",
        "逐阶段 oracle",
        "view(torch.int16)",
        "spec.mega_moe.stages",
        "device_run",
        "ceil_div(n + topk - 1, topk)",
    ):
        assert token in develop
    assert "state_keys_preserved" in bench
    assert "bad_ratio" in bench
    assert "max_mixed_error" in bench
    assert "mega_moe" in bench
    assert "GMM2 滞后" in optimize
    assert "test_mega_moe*.py" in communication_knowledge_text()
    verification = (
        _kb_references_root() / "catccos-verification-and-profiling.md"
    ).read_text(encoding="utf-8")
    assert "## 2. MegaMoE 专项证据" in verification
    assert "device_run" in verification


@pytest.mark.parametrize(
    ("variant", "shared"),
    [
        ("a8w4", True),
        ("bf16", False),
    ],
)
def test_gate_accepts_megamoe_variants_with_derived_stage_evidence(
    tmp_path, variant, shared
):
    make_mega_moe_finish_workspace(
        tmp_path, variant=variant, shared=shared
    )
    result = run_gate("finish", tmp_path)
    assert result.returncode == 0, result.stdout
    assert "可以交付" in result.stdout


def test_gate_requires_megamoe_profile_when_design_identifies_family(tmp_path):
    build_mega_moe_design(tmp_path)
    definition_path = tmp_path / "definition.json"
    definition = json.loads(definition_path.read_text(encoding="utf-8"))
    definition.pop("operator_profile")
    write(definition_path, json.dumps(definition))
    refresh_design_digest(tmp_path, "definition.json")
    result = run_gate("design", tmp_path)
    assert result.returncode == 1
    assert "operator_profile" in result.stdout


def test_gate_requires_frozen_megamoe_reuse_contract(tmp_path):
    build_mega_moe_design(tmp_path)
    definition_path = tmp_path / "definition.json"
    definition = json.loads(definition_path.read_text(encoding="utf-8"))
    definition["communication"].pop("reuse_protocol")
    definition["communication"].pop("state_keys_preserved")
    write(definition_path, json.dumps(definition))
    refresh_design_digest(tmp_path, "definition.json")
    result = run_gate("design", tmp_path)
    assert result.returncode == 1
    assert "definition.communication 必须冻结" in result.stdout


def test_gate_locks_catccos_commit_to_workflow_manifest(tmp_path):
    build_mega_moe_design(tmp_path)
    design_path = tmp_path / "DESIGN.md"
    commit = "d6d5197547b518ebb43083ef16a979e89341448e"
    write(
        design_path,
        design_path.read_text(encoding="utf-8").replace(commit, "0" * 40),
    )
    result = run_gate("design", tmp_path)
    assert result.returncode == 1
    assert "与工作流固定 CATCCOS manifest" in result.stdout


@pytest.mark.parametrize(
    ("kind", "expected"),
    [
        ("valid", None),
        ("missing", "缺少 manifest 文件"),
        ("mismatch", "SHA-256 不一致"),
    ],
)
def test_gate_validates_local_catccos_snapshot_against_manifest(
    tmp_path, kind, expected
):
    workspace = tmp_path / "workspace"
    build_mega_moe_design(workspace)
    knowledge_root = build_gate_knowledge_fixture(tmp_path / "knowledge")
    snapshot_root = workspace / ".catlass-python" / "references" / "catccos"
    snapshot_root.mkdir(parents=True)
    if kind == "valid":
        (snapshot_root / "README.md").write_bytes(SYNTHETIC_CATCCOS_README)
    elif kind == "mismatch":
        (snapshot_root / "README.md").write_bytes(b"tampered snapshot\n")
    result = run_gate(
        "design",
        workspace,
        env={"CANNBOT_KNOWLEDGE_ROOT": str(knowledge_root)},
    )
    if expected is None:
        assert result.returncode == 0, result.stdout
    else:
        assert result.returncode == 1, result.stdout
        assert expected in result.stdout
        assert "README.md" in result.stdout


@pytest.mark.parametrize(
    ("kind", "expected"),
    [
        ("over_peak", "超过容量"),
        ("capacity_above_hardware", "超过 CATCCOS 950"),
        ("missing_phase", "未覆盖必需生命周期阶段"),
        ("no_active_buffer", "未给以下必需阶段登记任何活跃缓冲"),
    ],
)
def test_gate_megamoe_recomputes_resource_peak_and_capacity(
    tmp_path, kind, expected
):
    build_mega_moe_design(tmp_path)
    definition_path = tmp_path / "definition.json"
    definition = json.loads(definition_path.read_text(encoding="utf-8"))
    plan = definition["operator_profile"]["resource_plan"]
    if kind == "over_peak":
        buffer = plan["levels"]["UB"]["buffers"][0]
        buffer.update(count=2, unit_bytes=200 * 1024, alignment_bytes=1)
    elif kind == "capacity_above_hardware":
        plan["levels"]["UB"]["capacity_bytes"] = 1024 * 1024
    elif kind == "missing_phase":
        plan["phases"].remove("quant")
        for level in plan["levels"].values():
            level["buffers"][0]["phases"].remove("quant")
    elif kind == "no_active_buffer":
        for level in plan["levels"].values():
            level["buffers"][0]["phases"].remove("quant")
    write(definition_path, json.dumps(definition))
    refresh_design_digest(tmp_path, "definition.json")
    result = run_gate("design", tmp_path)
    assert result.returncode == 1
    assert expected in result.stdout


def test_gate_rejects_placeholder_megamoe_solution(tmp_path):
    build_mega_moe_workspace(tmp_path)
    placeholder = "def run(x):\n    return x\n"
    write(tmp_path / "solution.py", placeholder)
    solution_path = tmp_path / "solution.json"
    solution = json.loads(solution_path.read_text(encoding="utf-8"))
    solution["sources"][0]["content"] = placeholder
    write(solution_path, json.dumps(solution))
    result = run_gate("develop", tmp_path)
    assert result.returncode == 1
    assert "stage symbol" in result.stdout


@pytest.mark.parametrize(
    ("kind", "expected"),
    [
        ("stage_failed", "status 必须为 passed"),
        ("stage_missing", "stage_oracle 缺少必需阶段"),
        ("combine_failed", "status 必须为 passed"),
        ("combine_missing", "stage_oracle 缺少必需阶段"),
        ("misplaced", "必须放入顶层 mega_moe"),
        ("bad_ratio", "bad_ratio=0.06 超过契约"),
        ("max_error", "max_mixed_error=0.2 超过契约"),
        ("mx_data_missing", "exact_checks 缺少必需项"),
        ("mx_scale_missing", "exact_checks 缺少必需项"),
        ("protocol_regressed", "definition.communication 冻结契约"),
        ("wrong_state_keys", "definition.communication 冻结契约"),
    ],
)
def test_gate_rejects_invalid_megamoe_correctness_evidence(
    tmp_path, kind, expected
):
    build_mega_moe_workspace(tmp_path)
    evidence_path = tmp_path / "evidence" / "fulltest1.json"

    def mutate(data):
        mega = data["mega_moe"]
        if kind == "stage_failed":
            mega["stage_oracle"]["gmm1"]["status"] = "failed"
        elif kind == "stage_missing":
            mega["stage_oracle"].pop("gmm1")
        elif kind == "combine_failed":
            mega["stage_oracle"]["combine"]["status"] = "failed"
        elif kind == "combine_missing":
            mega["stage_oracle"].pop("combine")
        elif kind == "misplaced":
            data["stage_oracle"] = {"GMM1": "failed"}
        elif kind == "bad_ratio":
            mega["final_output"]["bad_ratio"] = 0.06
        elif kind == "max_error":
            mega["final_output"]["max_mixed_error"] = 0.2
        elif kind == "mx_data_missing":
            mega["exact_checks"].pop("mx_data")
        elif kind == "mx_scale_missing":
            mega["exact_checks"].pop("mx_scale")
        elif kind == "protocol_regressed":
            comm = data["communication"]
            containers = [comm]
            containers.extend(comm.get("cases") or [])
            for item in containers:
                item["reuse_protocol"] = "stateless"
                item.pop("state_keys_preserved", None)
                item["reuse_validation"].pop("state_retained", None)
                item["reuse_validation"].pop("state_progressed", None)
                item["reuse_validation"].pop("layout_reinitialized", None)
        elif kind == "wrong_state_keys":
            comm = data["communication"]
            for item in [comm] + list(comm.get("cases") or []):
                item["state_keys_preserved"] = ["bogus"]

    edit_json(evidence_path, mutate)
    result = run_gate("fulltest", tmp_path)
    assert result.returncode == 1
    assert expected in result.stdout


def test_gate_rejects_stale_megamoe_checker_binding(tmp_path):
    build_mega_moe_workspace(tmp_path)
    checker = tmp_path / "tools" / "check_mega_moe.py"
    write(checker, checker.read_text(encoding="utf-8") + "\n# changed\n")
    result = run_gate("fulltest", tmp_path)
    assert result.returncode == 1
    assert "sha256 与文件内容不一致" in result.stdout


def test_gate_rejects_nonindependent_megamoe_reference(tmp_path):
    build_mega_moe_workspace(tmp_path)
    reference = (
        "from solution import run as candidate_run\n\n"
        "def run(x):\n"
        "    return candidate_run(x)\n"
    )
    write(tmp_path / "reference.py", reference)
    refresh_design_digest(tmp_path, "reference.py")
    result = run_gate("develop", tmp_path)
    assert result.returncode == 1
    assert "reference.py 必须独立" in result.stdout


def test_gate_rejects_multiple_kernels_for_native_single_mix(tmp_path):
    build_mega_moe_workspace(tmp_path)
    source = (tmp_path / "solution.py").read_text(encoding="utf-8")
    source += "\n@tla.kernel\ndef second_kernel():\n    return 1\n"
    write(tmp_path / "solution.py", source)
    solution_path = tmp_path / "solution.json"
    solution = json.loads(solution_path.read_text(encoding="utf-8"))
    solution["sources"][0]["content"] = source
    write(solution_path, json.dumps(solution))
    result = run_gate("develop", tmp_path)
    assert result.returncode == 1
    assert "必须恰好定义 1 个 @tla.kernel" in result.stdout


def test_gate_resource_peak_allows_disjoint_lifecycles(tmp_path):
    build_mega_moe_design(tmp_path)
    definition_path = tmp_path / "definition.json"
    definition = json.loads(definition_path.read_text(encoding="utf-8"))
    plan = definition["operator_profile"]["resource_plan"]
    phases = list(plan["phases"])
    midpoint = max(1, len(phases) // 2)
    plan["levels"]["UB"]["buffers"] = [
        {
            "name": "ub_first_half",
            "count": 1,
            "unit_bytes": 100 * 1024,
            "alignment_bytes": 256,
            "phases": phases[:midpoint],
        },
        {
            "name": "ub_second_half",
            "count": 1,
            "unit_bytes": 100 * 1024,
            "alignment_bytes": 256,
            "phases": phases[midpoint:],
        },
    ]
    write(definition_path, json.dumps(definition))
    refresh_design_digest(tmp_path, "definition.json")
    result = run_gate("design", tmp_path)
    assert result.returncode == 0, result.stdout


def test_gate_rejects_fulltest_benchmark_reuse_protocol_mismatch(tmp_path):
    make_communication_finish_workspace(tmp_path)
    edit_json(
        tmp_path / "evidence" / "fulltest1.json",
        lambda data: _make_preserved_reuse(data),
    )
    result = run_gate("finish", tmp_path)
    assert result.returncode == 1
    assert "benchmark 复用协议证据" in result.stdout


def test_gate_rejects_launch_extra_topology_field(tmp_path):
    build_communication_workspace(tmp_path)
    solution_path = tmp_path / "solution.json"
    solution = json.loads(solution_path.read_text(encoding="utf-8"))
    solution["spec"]["launch"]["extra_topology"] = "multi-node"
    write(solution_path, json.dumps(solution))
    result = run_gate("develop", tmp_path)
    assert result.returncode == 1
    assert "额外拓扑声明字段" in result.stdout


def test_gate_design_accepts_communication_extension(tmp_path):
    build_communication_design(tmp_path)
    result = run_gate("design", tmp_path)
    assert result.returncode == 0, result.stdout
    assert "类型 communication" in result.stdout


def test_gate_design_enforces_actual_workload_coverage_table(tmp_path):
    build_communication_design(tmp_path)
    design = tmp_path / "DESIGN.md"
    original = design.read_text(encoding="utf-8")
    write(
        design,
        re.sub(
            r"(?ms)^\| uuid \| Shape \|.*?(?=\n\n)",
            "",
            original,
        ),
    )
    result = run_gate("design", tmp_path)
    assert result.returncode == 1
    assert "实际 workload 并行度与通信覆盖表" in result.stdout

    write(design, original.replace("| comm-001 |", "| comm-999 |"))
    result = run_gate("design", tmp_path)
    assert result.returncode == 1
    assert "未覆盖冻结用例 uuid=comm-001" in result.stdout

    write(
        design,
        original.replace(
            "| comm-001 | 2×64×32 | N/A | 2/32 | 2/64 | 2 | "
            "1/AIV，slot0→slot1→回绕 | 4 KiB / 1 MiB / 4–8 MiB；tail+1 | 覆盖 |",
            "| <uuid> | <shape> | <N/A> | <n> | <n> | <n> | <slot> | <msg> | <TODO> |",
        ),
    )
    result = run_gate("design", tmp_path)
    assert result.returncode == 1
    assert "只有占位行" in result.stdout


def test_gate_design_communication_requires_transport_coverage(tmp_path):
    build_communication_design(tmp_path)
    definition_path = tmp_path / "definition.json"
    definition = json.loads(definition_path.read_text(encoding="utf-8"))
    definition["communication"]["transports"].append("rdma")
    write(definition_path, json.dumps(definition))
    design_path = tmp_path / "DESIGN.md"
    write(
        design_path,
        re.sub(
            r"definition\.json: [0-9a-f]{64}",
            "definition.json: " + digest(definition_path),
            design_path.read_text(encoding="utf-8"),
        ),
    )
    result = run_gate("design", tmp_path)
    assert result.returncode == 1
    assert "transports 未被 workload 覆盖" in result.stdout


def test_gate_design_communication_requires_reuse_case(tmp_path):
    build_communication_design(tmp_path)
    path = tmp_path / "workload.jsonl"
    row = json.loads(path.read_text(encoding="utf-8"))
    row.pop("repeat")
    write(path, json.dumps(row) + "\n")
    dev_path = tmp_path / "workload_dev.jsonl"
    write(dev_path, json.dumps(row) + "\n")
    design_path = tmp_path / "DESIGN.md"
    text = design_path.read_text(encoding="utf-8")
    text = re.sub(
        r"workload\.jsonl: [0-9a-f]{64}",
        "workload.jsonl: " + digest(path),
        text,
    )
    write(design_path, text)
    result = run_gate("design", tmp_path)
    assert result.returncode == 1
    assert "连续复用用例" in result.stdout


def test_gate_develop_communication_requires_solution_launch(tmp_path):
    build_communication_workspace(tmp_path)
    solution_path = tmp_path / "solution.json"
    solution = json.loads(solution_path.read_text(encoding="utf-8"))
    solution["spec"].pop("launch")
    write(solution_path, json.dumps(solution))
    result = run_gate("develop", tmp_path)
    assert result.returncode == 1
    assert "spec.launch" in result.stdout


def test_gate_fulltest_communication_requires_all_rank_results(tmp_path):
    build_communication_workspace(tmp_path)
    result = run_gate("fulltest", tmp_path)
    assert result.returncode == 0, result.stdout

    evidence_path = tmp_path / "evidence" / "fulltest1.json"
    evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
    evidence["communication"]["ranks"] = evidence["communication"]["ranks"][:1]
    write(evidence_path, json.dumps(evidence))
    result = run_gate("fulltest", tmp_path)
    assert result.returncode == 1
    assert "必须列出全部 2 个 rank" in result.stdout


def test_gate_benchmark_communication_requires_metrics(tmp_path):
    kernel = build_communication_workspace(tmp_path)
    add_rounds(tmp_path, rounds=2, mode="explore")
    add_milestone(
        tmp_path,
        "| 4 | benchmark | {} | run | passed | evidence/bench.json |".format(kernel),
    )
    result = run_gate("benchmark", tmp_path)
    assert result.returncode == 0, result.stdout

    evidence_path = tmp_path / "evidence" / "bench.json"
    evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
    evidence["communication"].pop("metrics")
    write(evidence_path, json.dumps(evidence))
    result = run_gate("benchmark", tmp_path)
    assert result.returncode == 1
    assert "communication.metrics" in result.stdout


def test_gate_finish_communication_reuses_existing_flow(tmp_path):
    make_communication_finish_workspace(tmp_path)

    result = run_gate("finish", tmp_path)
    assert result.returncode == 0, result.stdout
    assert "可以交付" in result.stdout


def test_gate_optimize_rejects_skeleton_early_stop_for_pure_communication(tmp_path):
    build_communication_workspace(tmp_path)
    configure_early_stop(tmp_path)
    result = run_gate("optimize", tmp_path)
    assert result.returncode == 1
    assert "不适用 skeleton_ratio early_stop" in result.stdout


@pytest.mark.parametrize(
    ("world_size", "ranks", "expected"),
    [
        (
            2,
            [
                {"rank": 0, "status": "passed"},
                {"rank": 0, "status": "passed"},
            ],
            "重复 rank",
        ),
        (
            2,
            [
                {"rank": 0, "status": "passed"},
                {"rank": 2, "status": "passed"},
            ],
            "rank 非法",
        ),
        (
            2,
            [
                {"rank": 0, "status": "passed"},
                {"rank": -1, "status": "passed"},
            ],
            "rank 非法",
        ),
        (2, [{"rank": 0, "status": "passed"}], "必须列出全部 2 个 rank"),
        (
            2,
            [
                {"rank": 0, "status": "passed"},
                {"rank": 1, "status": "failed"},
            ],
            "未 passed",
        ),
    ],
)
def test_gate_rejects_duplicate_missing_or_invalid_ranks(
    tmp_path, world_size, ranks, expected
):
    make_communication_finish_workspace(tmp_path)

    def mutate(data):
        data["communication"]["world_size"] = world_size
        data["communication"]["ranks"] = ranks

    edit_json(tmp_path / "evidence" / "fulltest1.json", mutate)
    assert_finish_and_status_reject(tmp_path, expected)


def test_gate_rejects_all_ranks_passed_false(tmp_path):
    make_communication_finish_workspace(tmp_path)

    def mutate(data):
        data["communication"]["all_ranks_passed"] = False

    edit_json(tmp_path / "evidence" / "fulltest1.json", mutate)
    assert_finish_and_status_reject(tmp_path, "all_ranks_passed=true")


@pytest.mark.parametrize(
    ("kind", "expected"),
    [
        ("single_rank", "world_size/topology/transport"),
        ("topology", "world_size/topology/transport"),
        ("transport", "world_size/topology/transport"),
        ("missing_object", "缺少 communication 结果对象"),
        ("missing_topology", "communication.topology"),
        ("missing_transport", "communication.transport"),
    ],
)
def test_gate_rejects_result_config_not_matching_workload(
    tmp_path, kind, expected
):
    make_communication_finish_workspace(tmp_path)

    def mutate(data):
        comm = data["communication"]
        if kind == "single_rank":
            comm["world_size"] = 1
            comm["ranks"] = [{"rank": 0, "status": "passed"}]
        elif kind == "topology":
            comm["topology"] = "multi-node"
        elif kind == "transport":
            comm["transport"] = "udma"
        elif kind == "missing_object":
            data.pop("communication")
        elif kind == "missing_topology":
            comm.pop("topology")
        elif kind == "missing_transport":
            comm.pop("transport")

    edit_json(tmp_path / "evidence" / "fulltest1.json", mutate)
    assert_finish_and_status_reject(tmp_path, expected)


@pytest.mark.parametrize(
    ("kind", "expected"),
    [
        ("missing_launch", "spec.launch"),
        ("empty_windows", "symmetric_windows"),
        ("duplicate_windows", "不得包含重复窗口"),
        ("invalid_transport", "不支持的值"),
        ("missing_world_size", "world_sizes 未覆盖 workload"),
        ("missing_transport", "transports 未覆盖 workload"),
    ],
)
def test_gate_finish_rechecks_communication_solution_structure(
    tmp_path, kind, expected
):
    make_communication_finish_workspace(tmp_path)
    solution_path = tmp_path / "solution.json"
    solution = json.loads(solution_path.read_text(encoding="utf-8"))
    launch = solution["spec"].get("launch")
    if kind == "missing_launch":
        solution["spec"].pop("launch")
    elif kind == "empty_windows":
        launch["symmetric_windows"] = []
    elif kind == "duplicate_windows":
        launch["symmetric_windows"] = ["output", "output"]
    elif kind == "invalid_transport":
        launch["transports"] = ["invalid-backend"]
    elif kind == "missing_world_size":
        launch["world_sizes"] = [1]
    elif kind == "missing_transport":
        launch["transports"] = ["udma"]
    write(solution_path, json.dumps(solution))
    assert_finish_and_status_reject(tmp_path, expected)


def test_gate_finish_rechecks_mmad_skeleton_manifest(tmp_path):
    make_communication_finish_workspace(tmp_path)
    design = tmp_path / "DESIGN.md"
    write(
        design,
        design.read_text(encoding="utf-8").replace(
            "- **算子类型：** `communication`",
            "- **算子类型：** `fused_compute_comm`",
        ).replace(
            "| comm-001 | 2×64×32 | N/A |",
            "| comm-001 | 2×64×32 | 1 |",
        )
        + "\n含 MMAD：是\n\n"
        + "包含的 matmul 阶段：qk\n",
    )
    assert_finish_and_status_reject(tmp_path, "skeleton_spec.json")


def test_gate_result_requires_current_kernel_sha(tmp_path):
    kernel = make_communication_finish_workspace(tmp_path)
    evidence_path = tmp_path / "evidence" / "fulltest1.json"
    edit_json(evidence_path, lambda data: data.pop("solution"))
    assert_finish_and_status_reject(tmp_path, "solution.source_sha256")

    build_communication_workspace(tmp_path)
    make_communication_finish_workspace(tmp_path)
    edit_json(
        evidence_path,
        lambda data: data["solution"].__setitem__("source_sha256", "0" * 64),
    )
    assert kernel != "0" * 64
    assert_finish_and_status_reject(tmp_path, "solution.source_sha256")

    build_communication_workspace(tmp_path)
    make_communication_finish_workspace(tmp_path)
    edit_json(
        evidence_path,
        lambda data: data["solution"].__setitem__(
            "source_sha256", kernel[:8]
        ),
    )
    assert_finish_and_status_reject(tmp_path, "solution.source_sha256")


@pytest.mark.parametrize(
    ("kind", "expected"),
    [
        ("p95_lt_p50", "不能小于 p50"),
        ("p95_inf", "有限数值"),
        ("p95_nan", "有限数值"),
        ("mean_zero", "必须为正数"),
        ("effective_mismatch", "effective_GBps"),
        ("utilization_mismatch", "utilization"),
        ("peak_zero", "必须为正数"),
        ("negative_remote", "必须为非负数"),
        ("zero_logical", "必须为正数"),
        ("missing_metrics", "communication.metrics"),
    ],
)
def test_gate_rejects_inconsistent_or_invalid_benchmark_metrics(
    tmp_path, kind, expected
):
    make_communication_finish_workspace(tmp_path)

    def mutate(data):
        comm = data["communication"]
        if kind == "missing_metrics":
            comm.pop("metrics")
            return
        metrics = comm["metrics"]
        if kind == "p95_lt_p50":
            metrics["rank_max_ms"]["p95_ms"] = 0.10
        elif kind == "p95_inf":
            metrics["rank_max_ms"]["p95_ms"] = float("inf")
        elif kind == "p95_nan":
            metrics["rank_max_ms"]["p95_ms"] = float("nan")
        elif kind == "mean_zero":
            metrics["rank_max_ms"]["mean_ms"] = 0.0
        elif kind == "effective_mismatch":
            metrics["effective_GBps"] = 20.0
        elif kind == "utilization_mismatch":
            metrics["utilization"] = 0.5
        elif kind == "peak_zero":
            metrics["peak_GBps"] = 0.0
        elif kind == "negative_remote":
            metrics["remote_bytes_per_rank"] = -1
        elif kind == "zero_logical":
            metrics["logical_payload_bytes"] = 0

    edit_json(tmp_path / "evidence" / "bench.json", mutate)
    assert_finish_and_status_reject(tmp_path, expected)


def test_gate_rejects_single_rank_benchmark_for_two_rank_workload(tmp_path):
    make_communication_finish_workspace(tmp_path)

    def mutate(data):
        data["communication"]["world_size"] = 1
        data["communication"]["ranks"] = [{"rank": 0, "status": "passed"}]

    edit_json(tmp_path / "evidence" / "bench.json", mutate)
    assert_finish_and_status_reject(
        tmp_path, "world_size/topology/transport"
    )


def add_second_communication_case(workspace):
    path = workspace / "workload.jsonl"
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    second = dict(rows[0])
    second["uuid"] = "comm-002"
    second["origin"] = "agent_supplemented"
    second.pop("source", None)
    rows.append(second)
    write(path, "\n".join(json.dumps(row) for row in rows) + "\n")
    refresh_design_digest(workspace, "workload.jsonl")
    add_design_coverage_rows(workspace, ["comm-002"])


def add_case_coverage(workspace, kernel, *, omit_uuid=None):
    full_uuids = [
        json.loads(line)["uuid"]
        for line in (workspace / "workload.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    detailed = detailed_fulltest_result(
        workspace, kernel, uuids=full_uuids
    )
    if omit_uuid is not None:
        detailed["communication"]["cases"] = [
            case
            for case in detailed["communication"]["cases"]
            if case.get("uuid") != omit_uuid
        ]
    write(workspace / "evidence" / "fulltest1.json", json.dumps(detailed))
    write(
        workspace / "evidence" / "bench.json",
        json.dumps(benchmark_result(workspace, kernel, uuids=full_uuids)),
    )


def add_single_case_record(workspace, kernel):
    for name in ("fulltest1.json", "bench.json"):
        path = workspace / "evidence" / name
        data = json.loads(path.read_text(encoding="utf-8"))
        if not data.get("communication", {}).get("cases"):
            raise AssertionError("fixture 缺少 communication.cases: {}".format(name))


def test_gate_rejects_partial_multicase_coverage(tmp_path):
    kernel = make_communication_finish_workspace(tmp_path)
    add_second_communication_case(tmp_path)
    assert_finish_and_status_reject(tmp_path, "未覆盖全部 required workload 配置")

    add_case_coverage(tmp_path, kernel, omit_uuid="comm-002")
    assert_finish_and_status_reject(tmp_path, "未覆盖全部 required workload 配置")


def test_gate_accepts_complete_multicase_coverage(tmp_path):
    kernel = make_communication_finish_workspace(tmp_path)
    add_second_communication_case(tmp_path)
    add_case_coverage(tmp_path, kernel)
    result = run_gate("finish", tmp_path)
    assert result.returncode == 0, result.stdout


def test_gate_rejects_invalid_multicase_case_details(tmp_path):
    kernel = make_communication_finish_workspace(tmp_path)
    add_second_communication_case(tmp_path)
    add_case_coverage(tmp_path, kernel)

    def duplicate_rank(data):
        data["communication"]["cases"][0]["ranks"][1]["rank"] = 0

    edit_json(tmp_path / "evidence" / "fulltest1.json", duplicate_rank)
    assert_finish_and_status_reject(tmp_path, "重复 rank")

    build_communication_workspace(tmp_path)
    make_communication_finish_workspace(tmp_path)
    add_second_communication_case(tmp_path)
    add_case_coverage(tmp_path, kernel)
    edit_json(
        tmp_path / "evidence" / "fulltest1.json",
        lambda data: data["communication"]["cases"][0].__setitem__(
            "kernel_sha256", "0" * 64
        ),
    )
    assert_finish_and_status_reject(tmp_path, "kernel_sha256")


def test_gate_routes_compute_communication_and_fused_operator_types(tmp_path):
    compute_ws = tmp_path / "compute"
    build_design(compute_ws)
    result = run_gate("design", compute_ws)
    assert result.returncode == 0, result.stdout
    assert "类型 compute" in result.stdout

    communication_ws = tmp_path / "communication"
    build_communication_design(communication_ws)
    result = run_gate("design", communication_ws)
    assert result.returncode == 0, result.stdout
    assert "类型 communication" in result.stdout

    fused_ws = tmp_path / "fused"
    build_communication_design(fused_ws)
    design = fused_ws / "DESIGN.md"
    write(
        design,
        design.read_text(encoding="utf-8").replace(
            "- **算子类型：** `communication`",
            "- **算子类型：** `fused_compute_comm`",
        ).replace(
            "| comm-001 | 2×64×32 | N/A |",
            "| comm-001 | 2×64×32 | 1 |",
        ),
    )
    result = run_gate("design", fused_ws)
    assert result.returncode == 0, result.stdout
    assert "类型 fused_compute_comm" in result.stdout


def test_gate_finish_accepts_fused_operator_with_valid_mmad_skeleton(tmp_path):
    make_communication_finish_workspace(tmp_path)
    design = tmp_path / "DESIGN.md"
    write(
        design,
        design.read_text(encoding="utf-8")
        .replace(
            "- **算子类型：** `communication`",
            "- **算子类型：** `fused_compute_comm`",
        )
        .replace(
            "| comm-001 | 2×64×32 | N/A |",
            "| comm-001 | 2×64×32 | 1 |",
        )
        + "\n是否含 MMAD：是\n\n"
        + "- 全部 matmul 阶段清单（逐行）：matmul-main / main / 100% / "
        + "1024,1024,1024,bf16 / comm-001\n",
    )
    (tmp_path / "tools").mkdir(exist_ok=True)
    write(
        tmp_path / "tools" / "skeleton_spec.json",
        json.dumps(
            {
                "dtype": "bf16",
                "stages": [
                    {
                        "name": "matmul-main",
                        "m": 1024,
                        "n": 1024,
                        "k": 1024,
                        "layout_a": "row",
                    }
                ],
            }
        ),
    )
    result = run_gate("finish", tmp_path)
    assert result.returncode == 0, result.stdout


@pytest.mark.parametrize(
    "mode,rounds,early_stop",
    [
        ("target", 1, False),
        ("explore", 2, False),
        ("explore", 0, True),
    ],
)
def test_gate_qualityreview_covers_all_optimize_modes(
    tmp_path, mode, rounds, early_stop
):
    kernel = build_workspace(tmp_path)
    if early_stop:
        configure_early_stop(tmp_path)
    else:
        add_rounds(tmp_path, rounds=rounds, mode=mode)

    result = run_gate("optimize", tmp_path)
    assert result.returncode == 0, result.stdout

    # 质量审查不在工作流链上：三种收尾的 benchmark 均不因缺质量记录而 FAIL
    result = run_gate("qualityreview", tmp_path)
    assert result.returncode == 1
    assert "quality-review" in result.stdout

    result = run_gate("benchmark", tmp_path)
    # benchmark 无 quality 前置；perf=none 直接过，perf=requested 缺 bench 记录才 FAIL
    if result.returncode == 1:
        assert "quality-review" not in result.stdout

    add_quality_review(tmp_path, sha=kernel)
    result = run_gate("qualityreview", tmp_path)
    assert result.returncode == 0, result.stdout


@pytest.mark.parametrize(
    ("kind", "expected"),
    [
        (
            "lifecycle",
            "融合通信同步与资源生命周期表",
        ),
        (
            "budget",
            "融合通信 UB/L1/L0 容量账",
        ),
    ],
)
def test_gate_fused_operator_requires_lifecycle_and_capacity_tables(
    tmp_path, kind, expected
):
    make_communication_finish_workspace(tmp_path)
    design = tmp_path / "DESIGN.md"
    text = design.read_text(encoding="utf-8").replace(
        "- **算子类型：** `communication`",
        "- **算子类型：** `fused_compute_comm`",
    ).replace(
        "| comm-001 | 2×64×32 | N/A |",
        "| comm-001 | 2×64×32 | 1 |",
    )
    marker = "| 资源 / 缓冲 |" if kind == "lifecycle" else "| 存储层级 |"
    text = re.sub(
        r"(?ms)^" + re.escape(marker) + r".*?(?=\n\n)",
        "",
        text,
    )
    write(design, text)
    assert_finish_and_status_reject(tmp_path, expected)


def test_gate_status_is_read_only_and_repeatable(tmp_path):
    make_communication_finish_workspace(tmp_path)

    def snapshot():
        return {
            path.relative_to(tmp_path).as_posix(): digest(path)
            for path in sorted(tmp_path.rglob("*"))
            if path.is_file()
        }

    before = snapshot()
    first = run_gate("status", tmp_path)
    second = run_gate("status", tmp_path)
    after = snapshot()
    assert first.returncode == 0, first.stdout
    assert second.returncode == 0, second.stdout
    assert after == before


def test_gate_rejects_missing_downgraded_or_duplicate_operator_type(tmp_path):
    missing_ws = tmp_path / "missing"
    make_communication_finish_workspace(missing_ws)
    design = missing_ws / "DESIGN.md"
    write(
        design,
        re.sub(
            r"^- \*\*算子类型：\*\*.*\n",
            "",
            design.read_text(encoding="utf-8"),
            flags=re.MULTILINE,
        ),
    )
    assert_finish_and_status_reject(missing_ws, "缺少 `算子类型`")

    downgrade_ws = tmp_path / "downgrade"
    make_communication_finish_workspace(downgrade_ws)
    design = downgrade_ws / "DESIGN.md"
    write(
        design,
        design.read_text(encoding="utf-8").replace(
            "- **算子类型：** `communication`",
            "- **算子类型：** `compute`",
        ),
    )
    assert_finish_and_status_reject(downgrade_ws, "不能把 `算子类型` 改为 compute")

    duplicate_ws = tmp_path / "duplicate"
    make_communication_finish_workspace(duplicate_ws)
    design = duplicate_ws / "DESIGN.md"
    write(
        design,
        design.read_text(encoding="utf-8") + "\n算子类型：communication\n",
    )
    assert_finish_and_status_reject(duplicate_ws, "多条算子类型声明")


@pytest.mark.parametrize("target", ("fulltest1.json", "bench.json"))
@pytest.mark.parametrize(
    ("kind", "expected"),
    [
        ("top_status", "status 未 passed"),
        ("correctness", "correctness.status 与整体 passed 状态冲突"),
        ("performance", "performance.status 与整体 passed 状态冲突"),
    ],
)
def test_gate_rejects_contradictory_top_level_status(
    tmp_path, target, kind, expected
):
    make_communication_finish_workspace(tmp_path)

    def mutate(data):
        if kind == "top_status":
            data["status"] = "failed"
        elif kind == "correctness":
            data["correctness"] = {"status": "failed"}
        else:
            data["performance"] = {"status": "failed"}

    edit_json(tmp_path / "evidence" / target, mutate)
    assert_finish_and_status_reject(tmp_path, expected)


@pytest.mark.parametrize("target", ("fulltest1.json", "bench.json"))
@pytest.mark.parametrize("placement", ("top", "case"))
@pytest.mark.parametrize(
    ("kind", "expected"),
    [
        ("correctness", "correctness.status 与整体 passed 状态冲突"),
        ("exit_code", "exit_code 必须为整数 0"),
    ],
)
def test_gate_rejects_rank_status_and_exit_code_conflicts(
    tmp_path, target, placement, kind, expected
):
    kernel = make_communication_finish_workspace(tmp_path)
    if placement == "case":
        add_single_case_record(tmp_path, kernel)

    def mutate(data):
        if placement == "top":
            rank = data["communication"]["ranks"][1]
        else:
            rank = data["communication"]["cases"][0]["ranks"][1]
        if kind == "correctness":
            rank["correctness"] = {"status": "failed"}
        else:
            rank["exit_code"] = 1

    edit_json(tmp_path / "evidence" / target, mutate)
    assert_finish_and_status_reject(tmp_path, expected)


def test_gate_accepts_consistent_rank_evidence(tmp_path):
    kernel = make_communication_finish_workspace(tmp_path)
    add_single_case_record(tmp_path, kernel)
    for target in ("fulltest1.json", "bench.json"):
        edit_json(
            tmp_path / "evidence" / target,
            lambda data: [
                rank.update({"correctness": {"status": "passed"}, "exit_code": 0})
                for container in (
                    data["communication"],
                    *data["communication"].get("cases", []),
                )
                for rank in container["ranks"]
            ],
        )
    result = run_gate("finish", tmp_path)
    assert result.returncode == 0, result.stdout


def test_gate_enforces_strict_utilization_upper_bound(tmp_path):
    make_communication_finish_workspace(tmp_path)
    edit_json(
        tmp_path / "evidence" / "bench.json",
        lambda data: data["communication"].__setitem__(
            "metrics",
            {
                "rank_max_ms": {
                    "mean_ms": 0.12,
                    "p50_ms": 0.11,
                    "p95_ms": 0.14,
                },
                "logical_payload_bytes": 12060000,
                "remote_bytes_per_rank": 12060000,
                "effective_GBps": 100.5,
                "peak_GBps": 100.0,
                "utilization": 1.005,
            },
        ),
    )
    assert_finish_and_status_reject(tmp_path, "超过 1.0")


def test_gate_rejects_duplicate_or_unknown_multicase_entries(tmp_path):
    kernel = make_communication_finish_workspace(tmp_path)
    add_second_communication_case(tmp_path)
    add_case_coverage(tmp_path, kernel)

    def duplicate_case(data):
        data["communication"]["cases"].append(
            json.loads(json.dumps(data["communication"]["cases"][0]))
        )

    edit_json(tmp_path / "evidence" / "fulltest1.json", duplicate_case)
    assert_finish_and_status_reject(tmp_path, "重复结果")

    fresh = tmp_path.parent / (tmp_path.name + "-unknown")
    fresh.mkdir()
    kernel = make_communication_finish_workspace(fresh)
    add_second_communication_case(fresh)
    add_case_coverage(fresh, kernel)
    edit_json(
        fresh / "evidence" / "fulltest1.json",
        lambda data: data["communication"]["cases"][1].__setitem__(
            "uuid", "unknown-999"
        ),
    )
    assert_finish_and_status_reject(fresh, "未登记的 uuid")


def test_gate_requires_merge_record_when_not_required(tmp_path):
    make_communication_finish_workspace(tmp_path)
    path = tmp_path / "ITERATIONS.md"
    lines = [
        line
        for line in path.read_text(encoding="utf-8").splitlines()
        if "| merge |" not in line
    ]
    write(path, "\n".join(lines) + "\n")

    merge = run_gate("merge", tmp_path)
    assert merge.returncode == 1
    assert "缺少 merge 里程碑" in merge.stdout
    assert_finish_and_status_reject(tmp_path, "缺少 merge 里程碑")


@pytest.mark.parametrize(
    ("kind", "expected"),
    [
        ("missing_sentinel", "缺少复用验证证据字段"),
        ("sentinel_false", "sentinel_passed=true"),
        ("missing_protocol", "缺少复用验证证据字段"),
        ("invalid_protocol", "reuse_protocol 必须为"),
        ("stateless_applicable", "stateless 协议不能声明"),
        ("stateful_not_applicable", "必须声明 epoch_reset_applicable=true"),
        ("stateful_missing_passed", "必须写 epoch_reset_passed=true"),
        ("fake_epoch_true", "不得把 epoch_reset_passed 伪填为布尔值"),
        ("missing_validation", "缺少复用验证证据字段"),
        ("input_not_changed", "input_changed 必须为 true"),
        ("stale_detected", "stale_data_detected 必须为 false"),
        ("sentinel_validation_false", "reuse_validation.sentinel_passed 必须为 true"),
        ("completed_short", "repeat_completed=1 与 repeat_requested=2"),
        ("failed_iterations", "failed_iterations 必须为空列表"),
        ("requested_wrong", "与 workload 要求 2 不一致"),
    ],
)
def test_gate_rejects_incomplete_reuse_evidence(tmp_path, kind, expected):
    make_communication_finish_workspace(tmp_path)

    def mutate(data):
        comm = data["communication"]
        if kind == "missing_sentinel":
            comm.pop("sentinel_passed")
        elif kind == "sentinel_false":
            comm["sentinel_passed"] = False
        elif kind == "missing_protocol":
            comm.pop("reuse_protocol")
        elif kind == "invalid_protocol":
            comm["reuse_protocol"] = "unknown"
        elif kind == "stateless_applicable":
            comm["epoch_reset_applicable"] = True
        elif kind == "stateful_not_applicable":
            comm["reuse_protocol"] = "epoch"
            comm["epoch_reset_applicable"] = False
        elif kind == "stateful_missing_passed":
            comm["reuse_protocol"] = "epoch"
            comm["epoch_reset_applicable"] = True
        elif kind == "fake_epoch_true":
            comm["epoch_reset_passed"] = True
        elif kind == "missing_validation":
            comm.pop("reuse_validation")
        elif kind == "input_not_changed":
            comm["reuse_validation"]["input_changed"] = False
        elif kind == "stale_detected":
            comm["reuse_validation"]["stale_data_detected"] = True
        elif kind == "sentinel_validation_false":
            comm["reuse_validation"]["sentinel_passed"] = False
        elif kind == "completed_short":
            comm["repeat_completed"] = 1
        elif kind == "failed_iterations":
            comm["failed_iterations"] = [1]
        elif kind == "requested_wrong":
            comm["repeat_requested"] = 3
            comm["repeat_completed"] = 3

    edit_json(tmp_path / "evidence" / "fulltest1.json", mutate)
    assert_finish_and_status_reject(tmp_path, expected)


def _make_preserved_reuse(data):
    comm = data["communication"]
    containers = [comm]
    containers.extend(
        case for case in (comm.get("cases") or []) if isinstance(case, dict)
    )
    for item in containers:
        item["reuse_protocol"] = "preserved"
        item["epoch_reset_applicable"] = False
        item["state_keys_preserved"] = ["route_counts", "rank_sync"]
        item.pop("epoch_reset_passed", None)
        item["reuse_validation"].update(
            {
                "state_retained": True,
                "state_progressed": True,
                "layout_reinitialized": True,
            }
        )


def test_gate_accepts_preserved_reuse_evidence(tmp_path):
    make_communication_finish_workspace(tmp_path)
    for name in ("fulltest1.json", "bench.json"):
        edit_json(tmp_path / "evidence" / name, _make_preserved_reuse)
    result = run_gate("finish", tmp_path)
    assert result.returncode == 0, result.stdout


@pytest.mark.parametrize("protocol", ("epoch", "counter"))
def test_gate_keeps_epoch_and_counter_reuse_contracts(tmp_path, protocol):
    make_communication_finish_workspace(tmp_path)

    def mutate(data):
        comm = data["communication"]
        containers = [comm]
        containers.extend(
            case for case in (comm.get("cases") or []) if isinstance(case, dict)
        )
        for item in containers:
            item["reuse_protocol"] = protocol
            item["epoch_reset_applicable"] = True
            item["epoch_reset_passed"] = True
            item.pop("state_keys_preserved", None)

    for name in ("fulltest1.json", "bench.json"):
        edit_json(tmp_path / "evidence" / name, mutate)
    result = run_gate("finish", tmp_path)
    assert result.returncode == 0, result.stdout


@pytest.mark.parametrize(
    ("kind", "expected"),
    [
        ("reset_requested", "preserved 协议不能声明 epoch_reset_applicable=true"),
        ("missing_keys", "非空 state_keys_preserved"),
        ("empty_key", "非空 state_keys_preserved"),
        ("duplicate_keys", "state_keys_preserved 不得包含重复项"),
        ("not_retained", "reuse_validation.state_retained 为 true"),
        ("not_progressed", "reuse_validation.state_progressed 为 true"),
        ("layout_not_reinitialized", "reuse_validation.layout_reinitialized 为 true"),
    ],
)
def test_gate_rejects_inconsistent_preserved_reuse_evidence(
    tmp_path, kind, expected
):
    make_communication_finish_workspace(tmp_path)

    def mutate(data):
        _make_preserved_reuse(data)
        comm = data["communication"]
        if kind == "reset_requested":
            comm["epoch_reset_applicable"] = True
        elif kind == "missing_keys":
            comm.pop("state_keys_preserved")
        elif kind == "empty_key":
            comm["state_keys_preserved"] = ["route_counts", " "]
        elif kind == "duplicate_keys":
            comm["state_keys_preserved"] = ["rank_sync", "rank_sync"]
        elif kind == "not_retained":
            comm["reuse_validation"]["state_retained"] = False
        elif kind == "not_progressed":
            comm["reuse_validation"]["state_progressed"] = False
        elif kind == "layout_not_reinitialized":
            comm["reuse_validation"]["layout_reinitialized"] = False

    for name in ("fulltest1.json", "bench.json"):
        edit_json(tmp_path / "evidence" / name, mutate)
    assert_finish_and_status_reject(tmp_path, expected)


def test_gate_requires_case_level_reuse_evidence_when_cases_used(tmp_path):
    kernel = make_communication_finish_workspace(tmp_path)
    add_single_case_record(tmp_path, kernel)
    edit_json(
        tmp_path / "evidence" / "fulltest1.json",
        lambda data: data["communication"]["cases"][0].pop("reuse_validation"),
    )
    assert_finish_and_status_reject(tmp_path, "缺少复用验证证据字段")


def test_gate_reuse_true_requires_actual_repeat_evidence(tmp_path):
    kernel = make_communication_finish_workspace(tmp_path)
    for name in ("workload.jsonl", "workload_dev.jsonl"):
        path = tmp_path / name
        rows = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        for row in rows:
            row.pop("repeat", None)
            row["reuse"] = True
        write(path, "\n".join(json.dumps(row) for row in rows) + "\n")
    refresh_design_digest(tmp_path, "workload.jsonl")
    refresh_evidence_binding(tmp_path)
    result = run_gate("finish", tmp_path)
    assert result.returncode == 0, result.stdout

    edit_json(
        tmp_path / "evidence" / "fulltest1.json",
        lambda data: data["communication"].update(
            repeat_requested=1,
            repeat_completed=1,
        ),
    )
    assert_finish_and_status_reject(tmp_path, "与 workload 要求 2 不一致")


@pytest.mark.parametrize("placement", ("top", "case"))
def test_gate_rejects_extra_topology_fields(tmp_path, placement):
    kernel = make_communication_finish_workspace(tmp_path)
    if placement == "case":
        add_single_case_record(tmp_path, kernel)
    edit_json(
        tmp_path / "evidence" / "fulltest1.json",
        lambda data: (
            data["communication"]
            if placement == "top"
            else data["communication"]["cases"][0]
        ).__setitem__("extra_topology", "multi-node"),
    )
    assert_finish_and_status_reject(tmp_path, "不得包含额外拓扑声明字段")


def test_gate_validates_case_metrics_and_single_case_consistency(tmp_path):
    kernel = make_communication_finish_workspace(tmp_path)
    add_single_case_record(tmp_path, kernel)
    valid = run_gate("finish", tmp_path)
    assert valid.returncode == 0, valid.stdout

    missing_ws = tmp_path.parent / (tmp_path.name + "-missing-metrics")
    missing_ws.mkdir()
    kernel = make_communication_finish_workspace(missing_ws)
    add_single_case_record(missing_ws, kernel)
    edit_json(
        missing_ws / "evidence" / "bench.json",
        lambda data: data["communication"]["cases"][0].pop("metrics"),
    )
    assert_finish_and_status_reject(missing_ws, "benchmark case 缺少 metrics")

    mismatch_ws = tmp_path.parent / (tmp_path.name + "-mismatch-metrics")
    mismatch_ws.mkdir()
    kernel = make_communication_finish_workspace(mismatch_ws)
    add_single_case_record(mismatch_ws, kernel)

    def self_consistent_case_metrics(data):
        case_metrics = data["communication"]["cases"][0]["metrics"]
        case_metrics["rank_max_ms"]["mean_ms"] = 0.24
        case_metrics["effective_GBps"] = 4.37
        case_metrics["utilization"] = 0.0223

    edit_json(
        mismatch_ws / "evidence" / "bench.json",
        self_consistent_case_metrics,
    )
    assert_finish_and_status_reject(mismatch_ws, "metrics.rank_max_ms.mean_ms")

    invalid_ws = tmp_path.parent / (tmp_path.name + "-invalid-case-metrics")
    invalid_ws.mkdir()
    kernel = make_communication_finish_workspace(invalid_ws)
    add_single_case_record(invalid_ws, kernel)
    edit_json(
        invalid_ws / "evidence" / "bench.json",
        lambda data: data["communication"]["cases"][0]["metrics"].__setitem__(
            "effective_GBps", 99.0
        ),
    )
    assert_finish_and_status_reject(invalid_ws, "effective_GBps")


@pytest.mark.parametrize(
    ("kind", "expected"),
    [
        ("candidate_mean", "mean_ms"),
        ("speedup", "speedup"),
        ("profiling_status", "status 未 passed"),
        ("rank_time", "每轮最慢 rank"),
        ("profiling_device", "device_ms"),
        ("missing_profile_csv", "不存在"),
    ],
)
def test_gate_rejects_forged_benchmark_performance_and_profiling(
    tmp_path, kind, expected
):
    make_communication_finish_workspace(tmp_path)
    path = tmp_path / "evidence" / "bench.json"

    def mutate(data):
        if kind == "candidate_mean":
            data["performance"]["candidate"]["mean_ms"] = 0.000001
            data["performance"]["speedup"] = 200000.0
            data["workloads"][0]["performance"]["candidate"]["mean_ms"] = 0.000001
            data["workloads"][0]["performance"]["speedup"] = 200000.0
        elif kind == "speedup":
            data["performance"]["speedup"] = 999.0
        elif kind == "profiling_status":
            data["profiling"]["status"] = "failed"
        elif kind == "rank_time":
            data["workloads"][0]["performance"]["candidate"]["rank_times_ms"][0][
                1
            ] = 999.0
        elif kind == "profiling_device":
            data["profiling"]["cases"][0]["device_ms"] = 0.11

    if kind == "missing_profile_csv":
        (tmp_path / "evidence/fixture-profile/comm-001/rank_0/kernel_details.csv").unlink()
    else:
        edit_json(path, mutate)
    assert_finish_and_status_reject(tmp_path, expected)


def test_gate_rejects_missing_benchmark_performance_or_profiling(tmp_path):
    make_communication_finish_workspace(tmp_path)
    edit_json(
        tmp_path / "evidence" / "bench.json",
        lambda data: data.pop("performance"),
    )
    result = run_gate("benchmark", tmp_path)
    assert result.returncode == 1
    assert "performance" in result.stdout

    fallback_ws = tmp_path.parent / (tmp_path.name + "-profiling-fallback")
    fallback_ws.mkdir()
    make_communication_finish_workspace(fallback_ws)
    edit_json(
        fallback_ws / "evidence" / "bench.json",
        lambda data: data.pop("profiling"),
    )
    result = run_gate("benchmark", fallback_ws)
    assert result.returncode == 1
    assert "profiling" in result.stdout

    path = fallback_ws / "ITERATIONS.md"
    write(
        path,
        path.read_text(encoding="utf-8")
        + "\nprofiling 不可用：已按上限重采两次，保留配对计时结论。\n",
    )
    result = run_gate("benchmark", fallback_ws)
    assert result.returncode == 1
    assert "profiling_unavailable" in result.stdout
    for attempt in (1, 2):
        write(
            fallback_ws / "evidence" / "profiling-attempt-{}.log".format(attempt),
            "attempt {} failed\n".format(attempt),
        )
    edit_json(
        fallback_ws / "evidence" / "bench.json",
        lambda data: data.__setitem__(
            "profiling_unavailable",
            {
                "attempts": [
                    {
                        "attempt": attempt,
                        "failure_exit_code": 1,
                        "failure_reason": "profiler did not produce kernel_details.csv",
                        "artifact": {
                            "path": "evidence/profiling-attempt-{}.log".format(
                                attempt
                            ),
                            "sha256": digest(
                                fallback_ws
                                / "evidence"
                                / "profiling-attempt-{}.log".format(attempt)
                            ),
                        },
                    }
                    for attempt in (1, 2)
                ],
                "reason": "两次重采均失败",
                "fallback": "paired_timing_only",
            },
        ),
    )
    result = run_gate("benchmark", fallback_ws)
    assert result.returncode == 0, result.stdout


@pytest.mark.parametrize(
    ("kind", "expected"),
    [
        ("measured_host_missing_ms", "measured_ms"),
        ("stress_short", "少于 100"),
        ("stress_inter_barrier", "inter_call_barrier"),
        ("baseline_kind", "comparison_kind"),
        ("baseline_direct_missing", "timing_scope"),
    ],
)
def test_gate_validates_measured_host_stress_and_baseline_contracts(
    tmp_path, kind, expected
):
    make_communication_finish_workspace(tmp_path)

    def mutate(data):
        if kind == "measured_host_missing_ms":
            data["host_attribution"] = {
                "mode": "measured",
                "components": [
                    {
                        "name": "partial_c.fill",
                        "classification": "semantic",
                    }
                ],
            }
        elif kind in ("stress_short", "stress_inter_barrier"):
            data["communication"]["stress"] = {
                "status": "passed",
                "calls": 99 if kind == "stress_short" else 100,
                "inter_call_barrier": kind == "stress_inter_barrier",
                "random_rank_delay": True,
                "shape_switch": True,
                "symmetric_window_switch": True,
                "sentinel_passed": True,
                "overwrite_check_passed": True,
                "oob_check_passed": True,
            }
        elif kind == "baseline_kind":
            data["baselines"] = [
                {
                    "id": "official-cpp",
                    "source_commit": "abc123",
                    "result_path": "evidence/baseline-result.json",
                    "comparison_kind": "faster",
                }
            ]
        else:
            data["baselines"] = [
                {
                    "id": "official-python",
                    "source_commit": "abc123",
                    "result_path": "evidence/baseline-result.json",
                    "comparison_kind": "direct",
                    "device": "npu:0",
                    "input_dtype": "bf16",
                    "accumulation_dtype": "fp32",
                    "output_dtype": "fp32",
                    "algorithm": "full-sync",
                }
            ]

    write(tmp_path / "evidence" / "baseline-result.json", "{}\n")
    edit_json(tmp_path / "evidence" / "bench.json", mutate)
    result = run_gate("benchmark", tmp_path)
    assert result.returncode == 1
    assert expected in result.stdout


def test_gate_requires_method_note_when_host_measurement_methods_mix(tmp_path):
    make_communication_finish_workspace(tmp_path)
    bench_path = tmp_path / "evidence" / "bench.json"

    def mix_without_note(data):
        data["host_attribution"]["components"][0]["method"] = "ablation"

    edit_json(bench_path, mix_without_note)
    result = run_gate("benchmark", tmp_path)
    assert result.returncode == 1, result.stdout
    assert "method_note" in result.stdout
    assert "混用" in result.stdout

    def add_method_note(data):
        data["host_attribution"]["method_note"] = (
            "窗口创建使用开启/关闭单段消融，其余组件使用 perf_counter_ns 分段；"
            "预热后缓存命中不同，两类数值不可直接相加。"
        )

    edit_json(bench_path, add_method_note)
    result = run_gate("benchmark", tmp_path)
    assert result.returncode == 0, result.stdout


def test_gate_propagates_fulltest_iteration_case_and_summary_failures(tmp_path):
    kernel = make_communication_finish_workspace(tmp_path)
    write_detailed_fulltest(tmp_path, kernel)
    valid = run_gate("fulltest", tmp_path)
    assert valid.returncode == 0, valid.stdout

    iteration_ws = tmp_path.parent / (tmp_path.name + "-iteration")
    iteration_ws.mkdir()
    kernel = make_communication_finish_workspace(iteration_ws)
    write_detailed_fulltest(iteration_ws, kernel)
    edit_json(
        iteration_ws / "evidence" / "fulltest1.json",
        lambda data: data["workloads"][0]["correctness"]["iterations"][0].__setitem__(
            "passed", False
        ),
    )
    result = run_gate("fulltest", iteration_ws)
    assert result.returncode == 1
    assert "passed 必须为 true" in result.stdout

    case_ws = tmp_path.parent / (tmp_path.name + "-case")
    case_ws.mkdir()
    kernel = make_communication_finish_workspace(case_ws)
    write_detailed_fulltest(case_ws, kernel)
    edit_json(
        case_ws / "evidence" / "fulltest1.json",
        lambda data: data["communication"]["cases"][0].__setitem__(
            "status", "failed"
        ),
    )
    result = run_gate("fulltest", case_ws)
    assert result.returncode == 1
    assert "status 未 passed" in result.stdout

    nested_ws = tmp_path.parent / (tmp_path.name + "-nested")
    nested_ws.mkdir()
    kernel = make_communication_finish_workspace(nested_ws)
    write_detailed_fulltest(nested_ws, kernel)
    edit_json(
        nested_ws / "evidence" / "fulltest1.json",
        lambda data: data["communication"]["cases"][0]["correctness"][
            "iterations"
        ][2].__setitem__("passed", False),
    )
    result = run_gate("fulltest", nested_ws)
    assert result.returncode == 1
    assert "passed 必须为 true" in result.stdout

    summary_ws = tmp_path.parent / (tmp_path.name + "-summary")
    summary_ws.mkdir()
    kernel = make_communication_finish_workspace(summary_ws)
    write_detailed_fulltest(summary_ws, kernel)
    edit_json(
        summary_ws / "evidence" / "fulltest1.json",
        lambda data: data["workloads"][0]["correctness"].__setitem__(
            "max_abs_error", 0.5
        ),
    )
    result = run_gate("fulltest", summary_ws)
    assert result.returncode == 1
    assert "max_abs_error" in result.stdout


def test_gate_rejects_adopted_round_result_marked_failed(tmp_path):
    make_communication_finish_workspace(tmp_path)
    edit_json(
        tmp_path / "evidence" / "round-1.json",
        lambda data: data.__setitem__("status", "failed"),
    )
    result = run_gate("optimize", tmp_path)
    assert result.returncode == 1
    assert "已标记 adopted" in result.stdout


def test_gate_requires_round_after_ms_to_match_result(tmp_path):
    make_communication_finish_workspace(tmp_path)
    path = tmp_path / "ITERATIONS.md"
    write(
        path,
        path.read_text(encoding="utf-8").replace(
            "| 1 | axis | mte2 | 0.12 | 0.12 | adopted |",
            "| 1 | axis | mte2 | 0.12 | 0.13 | adopted |",
        ),
    )
    result = run_gate("optimize", tmp_path)
    assert result.returncode == 1
    assert "After (ms)" in result.stdout


def test_gate_allows_failed_rejected_round_without_after_ms(tmp_path):
    make_communication_finish_workspace(tmp_path)
    path = tmp_path / "ITERATIONS.md"
    write(
        path,
        path.read_text(encoding="utf-8").replace(
            "| 1 | axis | mte2 | 0.12 | 0.12 | adopted |",
            "| 1 | axis | mte2 | 0.12 | null | rejected |",
        ),
    )
    edit_json(
        tmp_path / "evidence" / "round-1.json",
        lambda data: data.__setitem__("status", "failed"),
    )
    result = run_gate("optimize", tmp_path)
    assert result.returncode == 0, result.stdout


@pytest.mark.parametrize(
    ("kind", "expected"),
    [
        ("rank_99", "rank 必须显式填写且位于 0..1"),
        ("missing_rank", "rank 必须显式填写且位于 0..1"),
        ("duplicate_iteration", "存在重复迭代编号"),
        ("delete_iteration", "迭代总数"),
        ("delete_reuse_iterations", "必须包含逐 rank、逐迭代"),
        ("max_error_cap", "超过 workload 冻结上限 max_error_cap"),
        ("lower_ratio", "required_matched_ratio"),
    ],
)
def test_gate_binds_correctness_iterations_to_workload(
    tmp_path, kind, expected
):
    kernel = make_communication_finish_workspace(tmp_path)
    write_detailed_fulltest(tmp_path, kernel)

    def mutate(data):
        workload = data["workloads"][0]
        correctness = workload["correctness"]
        iterations = correctness["iterations"]
        if kind == "rank_99":
            iterations[0]["rank"] = 99
        elif kind == "missing_rank":
            iterations[0].pop("rank")
        elif kind == "duplicate_iteration":
            iterations[1]["iteration"] = 0
        elif kind == "delete_iteration":
            iterations.pop()
        elif kind == "delete_reuse_iterations":
            correctness.pop("iterations")
        elif kind == "max_error_cap":
            for iteration in iterations:
                iteration["max_abs_error"] = 0.125
            correctness["max_abs_error"] = 0.125
            for rank in workload["ranks"]:
                rank["correctness"]["max_abs_error"] = 0.125
        elif kind == "lower_ratio":
            for iteration in iterations:
                iteration["matched_ratio"] = 0.1
                iteration["required_matched_ratio"] = 0.1
            correctness["min_matched_ratio"] = 0.1
            for rank in workload["ranks"]:
                rank["correctness"]["min_matched_ratio"] = 0.1

    edit_json(tmp_path / "evidence" / "fulltest1.json", mutate)
    result = run_gate("fulltest", tmp_path)
    assert result.returncode == 1
    assert expected in result.stdout


def test_gate_requires_stress_execution_details(tmp_path):
    kernel = make_communication_finish_workspace(tmp_path)
    write_detailed_fulltest(tmp_path, kernel)
    edit_json(
        tmp_path / "evidence" / "fulltest1.json",
        lambda data: data["communication"]["cases"][0].pop("stress"),
    )
    result = run_gate("fulltest", tmp_path)
    assert result.returncode == 1
    assert "缺少 100 次连续稳定性压力证据" in result.stdout

    no_detail_ws = tmp_path.parent / (tmp_path.name + "-no-detail")
    no_detail_ws.mkdir()
    kernel = make_communication_finish_workspace(no_detail_ws)
    write_detailed_fulltest(no_detail_ws, kernel)

    def remove_detail(data):
        stress = data["communication"]["cases"][0]["stress"]
        stress.pop("execution", None)
        stress.pop("records", None)

    edit_json(no_detail_ws / "evidence" / "fulltest1.json", remove_detail)
    result = run_gate("fulltest", no_detail_ws)
    assert result.returncode == 1
    assert "缺少 execution 文件绑定或内联 records" in result.stdout

    short_ws = tmp_path.parent / (tmp_path.name + "-short-records")
    short_ws.mkdir()
    kernel = make_communication_finish_workspace(short_ws)
    write_detailed_fulltest(short_ws, kernel)

    def shorten_records(data):
        stress = data["communication"]["cases"][0]["stress"]
        execution_path = short_ws / stress["execution"]["path"]
        execution = json.loads(execution_path.read_text(encoding="utf-8"))
        execution["records"].pop()
        write(execution_path, json.dumps(execution))
        stress["execution"]["sha256"] = digest(execution_path)

    edit_json(short_ws / "evidence" / "fulltest1.json", shorten_records)
    result = run_gate("fulltest", short_ws)
    assert result.returncode == 1
    assert "逐次执行记录数" in result.stdout


@pytest.mark.parametrize(
    ("kind", "expected"),
    [
        ("profile_path", "必须是 .csv 文件"),
        ("profile_unrelated", "未找到目标 kernel"),
        ("host_missing", "host_attribution.mode=measured"),
        ("host_share", "share_of_end2end"),
        ("trials", "environment.trials=99"),
        ("sample_count", "采样次数不一致"),
        ("hbm_peak", "不得使用 HBM 峰值"),
    ],
)
def test_gate_rejects_unverifiable_benchmark_evidence(tmp_path, kind, expected):
    make_communication_finish_workspace(tmp_path)
    bench_path = tmp_path / "evidence" / "bench.json"

    def mutate(data):
        workload = data["workloads"][0]
        rank = workload["profiling"]["ranks"][0]
        if kind == "profile_path":
            write(tmp_path / "README.md", "# not a profile\n")
            rank["kernel_details_csv"] = "README.md"
        elif kind == "profile_unrelated":
            write(
                tmp_path / rank["kernel_details_csv"],
                "Name,Duration(us),Step Id\nunrelated_kernel,90,0\n",
            )
        elif kind == "host_missing":
            data.pop("host_attribution")
        elif kind == "host_share":
            data["host_attribution"]["components"][0]["measured_ms"] = 999.0
        elif kind == "trials":
            data["environment"]["trials"] = 99
        elif kind == "sample_count":
            reference = workload["performance"]["reference"]
            reference.update(
                mean_ms=0.19,
                median_ms=0.19,
                p50_ms=0.19,
                p95_ms=0.19,
                std_ms=0.0,
                min_ms=0.19,
                max_ms=0.19,
                all_ms=[0.19],
                rank_times_ms=[[0.19, 0.18]],
            )
        elif kind == "hbm_peak":
            workload["metrics"]["peak_source"] = "Ascend950DT HBM peak 3100 GB/s"

    edit_json(bench_path, mutate)
    result = run_gate("benchmark", tmp_path)
    assert result.returncode == 1
    assert expected in result.stdout


@pytest.mark.parametrize(
    ("kind", "expected"),
    [
        ("dtype", "input_dtype"),
        ("timing_scope", "timing_scope"),
        ("algorithm", "algorithm"),
    ],
)
def test_gate_rejects_unfair_direct_baseline(tmp_path, kind, expected):
    make_communication_finish_workspace(tmp_path)
    if kind == "algorithm":
        design_path = tmp_path / "DESIGN.md"
        write(
            design_path,
            design_path.read_text(encoding="utf-8")
            + "\n全同步浅融合：整段 MatMul 完成后统一 ReduceScatter，不做计算与通信重叠。\n",
        )
    write(tmp_path / "evidence" / "baseline-cpp.json", '{"status":"passed"}')
    baseline = {
        "id": "official-cpp",
        "source_commit": "abc123",
        "result_path": "evidence/baseline-cpp.json",
        "comparison_kind": "direct",
        "device": "npu:0,npu:1",
        "input_dtype": "fp16" if kind == "dtype" else "float32",
        "accumulation_dtype": "fp16" if kind == "dtype" else "fp32",
        "output_dtype": "fp16" if kind == "dtype" else "float32",
        "algorithm": "overlapped" if kind == "algorithm" else (
            "overlapped" if kind == "dtype" else "shallow"
        ),
        "timing_scope": (
            "run() to final sync"
            if kind in ("dtype", "algorithm")
            else "preallocated launch + sync"
        ),
        "warmup": 5,
        "trials": 5,
    }
    edit_json(
        tmp_path / "evidence" / "bench.json",
        lambda data: data.__setitem__("baselines", [baseline]),
    )
    result = run_gate("benchmark", tmp_path)
    assert result.returncode == 1
    assert expected in result.stdout


def test_gate_binds_optimization_baseline_rounds_and_source_chain(tmp_path):
    make_communication_finish_workspace(tmp_path)
    baseline_path = tmp_path / "evidence" / "optimize" / "baseline.json"
    edit_json(
        baseline_path,
        lambda data: data.__setitem__("status", "failed"),
    )
    result = run_gate("optimize", tmp_path)
    assert result.returncode == 1
    assert "必须为 status=passed" in result.stdout

    before_ws = tmp_path.parent / (tmp_path.name + "-before")
    before_ws.mkdir()
    make_communication_finish_workspace(before_ws)
    path = before_ws / "ITERATIONS.md"
    write(
        path,
        path.read_text(encoding="utf-8").replace(
            "| 2 | axis | mte2 | 0.12 | 0.12 | adopted |",
            "| 2 | axis | mte2 | 99 | 0.12 | adopted |",
        ),
    )
    result = run_gate("optimize", before_ws)
    assert result.returncode == 1
    assert "Before" in result.stdout

    sha_ws = tmp_path.parent / (tmp_path.name + "-sha")
    sha_ws.mkdir()
    make_communication_finish_workspace(sha_ws)
    edit_json(
        sha_ws / "evidence" / "round-1.json",
        lambda data: data["solution"].__setitem__("source_sha256", "1" * 64),
    )
    result = run_gate("optimize", sha_ws)
    assert result.returncode == 1
    assert "kernel-before.py SHA" in result.stdout

    duplicate_ws = tmp_path.parent / (tmp_path.name + "-duplicate")
    duplicate_ws.mkdir()
    make_communication_finish_workspace(duplicate_ws)
    path = duplicate_ws / "ITERATIONS.md"
    write(
        path,
        path.read_text(encoding="utf-8").replace(
            "| 2 | axis | mte2 |",
            "| 1 | axis | mte2 |",
        ),
    )
    result = run_gate("optimize", duplicate_ws)
    assert result.returncode == 1
    assert "重复轮次编号" in result.stdout


def test_gate_requires_real_skeleton_ratio_and_final_verdict(tmp_path):
    build_mega_moe_workspace(tmp_path)
    configure_early_stop(tmp_path)
    path = tmp_path / "ITERATIONS.md"
    write(
        path,
        path.read_text(encoding="utf-8").replace(
            "- skeleton_ratio: 0.85",
            "- skeleton_ratio: not_run",
        ),
    )
    result = run_gate("optimize", tmp_path)
    assert result.returncode == 1
    assert "not_run/估算值不得触发 early_stop" in result.stdout

    finish_ws = tmp_path.parent / (tmp_path.name + "-finish")
    finish_ws.mkdir()
    kernel = make_communication_finish_workspace(finish_ws)
    (finish_ws / "evidence" / "review.md").unlink()
    result = run_gate("finish", finish_ws)
    assert result.returncode == 1
    assert "final review" in result.stdout

    verdict_ws = tmp_path.parent / (tmp_path.name + "-verdict")
    verdict_ws.mkdir()
    kernel = make_communication_finish_workspace(verdict_ws)
    path = verdict_ws / "ITERATIONS.md"
    write(
        path,
        path.read_text(encoding="utf-8").replace(
            "交付状态：converged",
            "交付状态：failed",
        ),
    )
    result = run_gate("finish", verdict_ws)
    assert result.returncode == 1
    assert "failed/未通过" in result.stdout


def test_gate_optimize_supports_legal_dev_subset(tmp_path):
    kernel = build_communication_workspace(tmp_path)
    rows = [
        json.loads(line)
        for line in (tmp_path / "workload.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    template = rows[0]
    full_rows = []
    for index in range(6):
        row = json.loads(json.dumps(template))
        row["uuid"] = "comm-{:03d}".format(index + 1)
        if index == 0:
            row["origin"] = "user"
            row["source"] = row["uuid"]
        else:
            row["origin"] = "agent_supplemented"
            row.pop("source", None)
        full_rows.append(row)
    write(
        tmp_path / "workload.jsonl",
        "\n".join(json.dumps(row) for row in full_rows) + "\n",
    )
    write(
        tmp_path / "workload_dev.jsonl",
        "\n".join(json.dumps(row) for row in full_rows[:5]) + "\n",
    )
    refresh_design_digest(tmp_path, "workload.jsonl")
    refresh_design_digest(tmp_path, "workload_dev.jsonl")
    add_design_coverage_rows(
        tmp_path, [row["uuid"] for row in full_rows]
    )
    write_detailed_fulltest(tmp_path, kernel, uuids=[row["uuid"] for row in full_rows])
    write(
        tmp_path / "evidence" / "bench.json",
        json.dumps(
            benchmark_result(
                tmp_path, kernel, uuids=[row["uuid"] for row in full_rows]
            )
        ),
    )
    add_rounds(tmp_path, rounds=2, mode="explore")
    result = run_gate("optimize", tmp_path)
    assert result.returncode == 0, result.stdout


def test_gate_benchmark_accepts_fulltest_correctness_binding(tmp_path):
    make_communication_finish_workspace(tmp_path)
    binding = {
        "path": "evidence/fulltest1.json",
        "sha256": digest(tmp_path / "evidence" / "fulltest1.json"),
        "cases": 1,
    }

    def skip_correctness(data):
        data["correctness_evidence"] = dict(binding)
        data["workloads"][0]["correctness"] = {
            "status": "passed",
            "min_matched_ratio": None,
            "max_abs_error": None,
            "iterations": [],
            "skipped": True,
            "reference": dict(binding),
        }
        data["communication"]["cases"][0]["correctness"] = {
            "status": "passed",
            "min_matched_ratio": None,
            "max_abs_error": None,
            "iterations": [],
            "skipped": True,
            "reference": dict(binding),
        }

    edit_json(tmp_path / "evidence" / "bench.json", skip_correctness)
    result = run_gate("benchmark", tmp_path)
    assert result.returncode == 0, result.stdout


def _test_bundle_digest(workspace, sources):
    hasher = hashlib.sha256()
    for source in sorted(sources, key=lambda item: item["path"]):
        content = source["content"].replace("\r\n", "\n").encode("utf-8")
        hasher.update(source["path"].encode("utf-8"))
        hasher.update(b"\0")
        hasher.update(hashlib.sha256(content).hexdigest().encode("ascii"))
        hasher.update(b"\n")
    return hasher.hexdigest()


def test_gate_binds_all_solution_sources_for_stale_auxiliary_code(tmp_path):
    make_communication_finish_workspace(tmp_path)
    helper = "VALUE = 1\n"
    write(tmp_path / "helper.py", helper)
    solution_path = tmp_path / "solution.json"
    solution = json.loads(solution_path.read_text(encoding="utf-8"))
    solution["sources"].append({"path": "helper.py", "content": helper})
    write(solution_path, json.dumps(solution))
    refresh_evidence_binding(tmp_path)
    valid = run_gate("finish", tmp_path)
    assert valid.returncode == 0, valid.stdout

    changed = "VALUE = 2\n"
    write(tmp_path / "helper.py", changed)
    solution["sources"][1]["content"] = changed
    write(solution_path, json.dumps(solution))
    result = run_gate("fulltest", tmp_path)
    assert result.returncode == 1
    assert "bundle_sha256" in result.stdout


def test_gate_megamoe_accepts_official_64k_l0_double_buffer(tmp_path):
    build_mega_moe_workspace(tmp_path)
    definition_path = tmp_path / "definition.json"
    definition = json.loads(definition_path.read_text(encoding="utf-8"))
    plan = definition["operator_profile"]["resource_plan"]
    for level in ("L0A", "L0B"):
        plan["levels"][level]["capacity_bytes"] = 64 * 1024
        plan["levels"][level]["buffers"] = [
            {
                "name": "{}_double".format(level.lower()),
                "count": 2,
                "unit_bytes": 32 * 1024,
                "alignment_bytes": 256,
                "phases": plan["phases"],
            }
        ]
    write(definition_path, json.dumps(definition))
    refresh_design_digest(tmp_path, "definition.json")
    result = run_gate("design", tmp_path)
    assert result.returncode == 0, result.stdout


def test_gate_rejects_missing_entry_and_candidate_oracle(tmp_path):
    build_mega_moe_workspace(tmp_path)
    solution_path = tmp_path / "solution.json"
    solution = json.loads(solution_path.read_text(encoding="utf-8"))
    solution["spec"]["entry_point"] = "solution.py::missing_run"
    write(solution_path, json.dumps(solution))
    result = run_gate("develop", tmp_path)
    assert result.returncode == 1
    assert "entry_point 未解析到顶层" in result.stdout

    oracle_ws = tmp_path.parent / (tmp_path.name + "-oracle")
    oracle_ws.mkdir()
    build_mega_moe_workspace(oracle_ws)
    edit_json(
        oracle_ws / "evidence" / "fulltest1.json",
        lambda data: data["mega_moe"]["stage_oracle"]["gmm1"].__setitem__(
            "oracle", "solution.py::stage_gmm1"
        ),
    )
    result = run_gate("fulltest", oracle_ws)
    assert result.returncode == 1
    assert "oracle 不得引用候选实现文件" in result.stdout


def test_gate_megamoe_allows_shared_gmm_and_merge_to_single_kernel(tmp_path):
    shared_ws = tmp_path / "shared"
    shared_ws.mkdir()
    old_kernel = build_mega_moe_workspace(shared_ws)
    source = (shared_ws / "solution.py").read_text(encoding="utf-8")
    source += (
        "\ndef shared_gmm():\n"
        "    return tla.mmad(0, 1)\n"
    )
    source = source.replace("    stage_gmm1()\n", "    shared_gmm()\n").replace(
        "    stage_gmm2()\n", "    shared_gmm()\n"
    )
    write(shared_ws / "solution.py", source)
    solution = json.loads(
        (shared_ws / "solution.json").read_text(encoding="utf-8")
    )
    solution["sources"][0]["content"] = source
    solution["spec"]["mega_moe"]["stages"]["gmm1"] = [
        "solution.py::shared_gmm"
    ]
    solution["spec"]["mega_moe"]["stages"]["gmm2"] = [
        "solution.py::shared_gmm"
    ]
    write(shared_ws / "solution.json", json.dumps(solution))
    new_kernel = digest(shared_ws / "solution.py")
    iterations = shared_ws / "ITERATIONS.md"
    write(
        iterations,
        iterations.read_text(encoding="utf-8").replace(old_kernel, new_kernel),
    )
    result = run_gate("develop", shared_ws)
    assert result.returncode == 0, result.stdout

    merge_ws = tmp_path / "merge"
    merge_ws.mkdir()
    build_mega_moe_workspace(merge_ws)
    definition_path = merge_ws / "definition.json"
    definition = json.loads(definition_path.read_text(encoding="utf-8"))
    definition["operator_profile"]["kernel_mode"] = "multi_kernel"
    write(definition_path, json.dumps(definition))
    design_path = merge_ws / "DESIGN.md"
    design = design_path.read_text(encoding="utf-8").replace(
        "merge_required: false", "merge_required: true"
    )
    write(design_path, design)
    refresh_design_digest(merge_ws, "definition.json")
    result = run_gate("develop", merge_ws)
    assert result.returncode == 0, result.stdout


def _inline_bench_stress(workspace, mutate):
    path = workspace / "evidence" / "bench.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    stress = data["communication"]["cases"][0]["stress"]
    execution = json.loads(
        (workspace / stress["execution"]["path"]).read_text(encoding="utf-8")
    )
    records = execution["records"]
    mutate(stress, records)
    stress["records"] = records
    stress.pop("execution", None)
    write(path, json.dumps(data))


def _replace_design(workspace, old, new):
    path = workspace / "DESIGN.md"
    text = path.read_text(encoding="utf-8")
    assert old in text, old
    write(path, text.replace(old, new))


@pytest.mark.parametrize(
    ("kind", "expected"),
    [
        ("shape", "只出现 1 种 shape"),
        ("window", "只出现 1 种窗口"),
        ("sentinel", "sentinel_passed 必须为 true"),
        ("overwrite", "overwrite_check_passed 必须为 true"),
        ("oob", "oob_check_passed 必须为 true"),
        ("barrier", "inter_call_barrier 必须为 false"),
        ("fast_path", "未出现 fast 路径"),
        ("second_slot", "没有任何一轮命中第二槽"),
        ("wrap", "没有任何一轮发生回绕"),
        ("slow_rank", "没有出现延迟 Rank"),
        ("window_rebuild", "没有窗口重建"),
        ("exception_recovery", "没有异常恢复"),
        ("mechanisms", "未覆盖 DESIGN 声明的通信覆盖机制"),
    ],
)
def test_gate_rejects_stress_record_level_violations(tmp_path, kind, expected):
    make_communication_finish_workspace(tmp_path)

    def mutate(stress, records):
        if kind == "shape":
            for record in records:
                record["shape"] = "2x64x32"
        elif kind == "window":
            for record in records:
                record["window"] = "slot0"
        elif kind == "sentinel":
            records[3]["sentinel_passed"] = False
        elif kind == "overwrite":
            records[3]["overwrite_check_passed"] = False
        elif kind == "oob":
            records[3]["oob_check_passed"] = False
        elif kind == "barrier":
            records[3]["inter_call_barrier"] = True
        elif kind == "fast_path":
            for record in records:
                record["path"] = "standard"
        elif kind == "second_slot":
            for record in records:
                record["second_slot"] = False
        elif kind == "wrap":
            for record in records:
                record["wrap"] = False
        elif kind == "slow_rank":
            for record in records:
                record["delay_rank"] = 0
        elif kind == "window_rebuild":
            for record in records:
                record["window_rebuild"] = False
        elif kind == "exception_recovery":
            for record in records:
                record["exception_recovery"] = False
        elif kind == "mechanisms":
            stress["mechanisms"] = [
                item
                for item in stress["mechanisms"]
                if item != "fast_path"
            ]

    _inline_bench_stress(tmp_path, mutate)
    result = run_gate("benchmark", tmp_path)
    assert result.returncode == 1, result.stdout
    assert expected in result.stdout


@pytest.mark.parametrize(
    ("kind", "expected"),
    [
        ("host", "host_cache.scenarios[0] 的 passed"),
        ("ownership", "detach 的历史结果不得被覆盖"),
        ("abi", "verification.abi.dtype"),
        ("cleanup", "cleanup.scenarios[0] 的 passed"),
        ("layout", "fast_errors=0"),
        ("rank", "各 rank 的集合/Barrier 调用"),
        ("failure", "failure_propagation.scenarios 缺少必需场景"),
        ("dynamic", "连续 N-1/N/N+1"),
        ("capacity", "超过 available_bytes"),
        ("capacity_zero", "必须是正整数"),
    ],
)
def test_gate_rejects_verification_domain_violations(tmp_path, kind, expected):
    make_communication_finish_workspace(tmp_path)

    def mutate(data):
        verification = data["verification"]
        if kind == "host":
            verification["host_cache"]["scenarios"][0]["passed"] = False
        elif kind == "ownership":
            verification["output_ownership"]["cases"][2]["retained"] = False
        elif kind == "abi":
            verification["abi"]["dtype"] = False
        elif kind == "cleanup":
            verification["cleanup"]["scenarios"][0]["passed"] = False
        elif kind == "layout":
            verification["layout"]["cases"][0]["fast_errors"] = 1
        elif kind == "rank":
            verification["rank_consistency"][0]["ranks"][0]["barrier_calls"] = 2
        elif kind == "failure":
            verification["failure_propagation"]["scenarios"].pop()
        elif kind == "dynamic":
            verification["dynamic_shape"]["boundaries"][0]["values"] = [
                63,
                64,
                66,
            ]
        elif kind == "capacity":
            verification["capacity"][0]["required_bytes"] = 10**12
        elif kind == "capacity_zero":
            verification["capacity"][0]["required_bytes"] = 0
            verification["capacity"][0]["available_bytes"] = 0

    edit_json(tmp_path / "evidence" / "bench.json", mutate)
    result = run_gate("benchmark", tmp_path)
    assert result.returncode == 1, result.stdout
    assert expected in result.stdout


@pytest.mark.parametrize(
    ("kind", "expected"),
    [
        ("missing", "缺少 baselines"),
        ("no_golden", "缺少 correctness_only"),
        ("no_perf", "缺少 direct 或 cross_config_reference"),
        ("nested", "status 未 passed"),
        ("device_missing", "device_ms 必填"),
    ],
)
def test_gate_rejects_baseline_and_host_evidence_violations(tmp_path, kind, expected):
    make_communication_finish_workspace(tmp_path)
    if kind == "nested":
        edit_json(
            tmp_path / "evidence" / "baselines" / "generated-v0.json",
            lambda data: data.__setitem__(
                "nested", {"status": "failed"}
            ),
        )
    else:
        def mutate(data):
            if kind == "missing":
                data.pop("baselines", None)
            elif kind == "no_golden":
                data["baselines"] = [
                    item
                    for item in data["baselines"]
                    if item["id"] != "golden"
                ]
            elif kind == "no_perf":
                data["baselines"] = [
                    item
                    for item in data["baselines"]
                    if item["id"] != "generated-v0"
                ]
            elif kind == "device_missing":
                candidate = data["workloads"][0]["performance"]["candidate"]
                candidate.pop("device_ms", None)
                candidate.pop("host_gap_ms", None)

        edit_json(tmp_path / "evidence" / "bench.json", mutate)
    result = run_gate("benchmark", tmp_path)
    assert result.returncode == 1, result.stdout
    assert expected in result.stdout


@pytest.mark.parametrize(
    ("old", "expected"),
    [
        (
            "| 依赖 | 生产者 | 远端消费者 | 完成条件 | 覆盖前安全条件 | 验证用例 |",
            "跨 Launch 通信安全分析表",
        ),
        (
            "| 资源 | 所有者 | 写者 | 读者 | 就绪条件 | 消费完成 | 可复用条件 | 释放条件 | 异常回收 |",
            "缓冲区生命周期表",
        ),
        (
            "| 项目 | 键 / ABI | 所有权 / 失效 | 验证场景 |",
            "Host 启动与所有权契约表",
        ),
        (
            "| 场景 | 构造 | 标准路径 | 快速路径 | 边界 | 验证 |",
            "输入布局与动态泛化表",
        ),
        (
            "| 决策点 | 集合调用 | 顺序 | 各 Rank 一致性 | 异常传播 | 验证 |",
            "多 Rank 一致性与异常传播表",
        ),
    ],
)
def test_gate_rejects_missing_communication_design_tables(tmp_path, old, expected):
    build_communication_workspace(tmp_path)
    _replace_design(tmp_path, old, "| x | y |")
    result = run_gate("design", tmp_path)
    assert result.returncode == 1, result.stdout
    assert expected in result.stdout


def test_gate_rejects_missing_mechanisms_and_workload_dev_digest(tmp_path):
    build_communication_workspace(tmp_path)
    design_path = tmp_path / "DESIGN.md"
    text = design_path.read_text(encoding="utf-8")
    write(
        design_path,
        "\n".join(
            line
            for line in text.splitlines()
            if not line.startswith("通信覆盖机制")
        ),
    )
    result = run_gate("design", tmp_path)
    assert result.returncode == 1
    assert "通信覆盖机制" in result.stdout

    ws = tmp_path.parent / (tmp_path.name + "-devdigest")
    ws.mkdir()
    build_communication_workspace(ws)
    dev_path = ws / "workload_dev.jsonl"
    row = json.loads(dev_path.read_text(encoding="utf-8").splitlines()[0])
    row["tolerance"]["max_error_cap"] = 0.03
    write(dev_path, json.dumps(row) + "\n")
    result = run_gate("design", ws)
    assert result.returncode == 1
    assert "workload_dev.jsonl" in result.stdout


def test_gate_rejects_stale_evidence_binding_and_missing_binding(tmp_path):
    make_communication_finish_workspace(tmp_path)
    workload = tmp_path / "workload.jsonl"
    row = json.loads(workload.read_text(encoding="utf-8").splitlines()[0])
    row["inputs"]["x"] = [9, 8, 7, 6]
    write(workload, json.dumps(row) + "\n")
    refresh_design_digest(tmp_path, "workload.jsonl")
    result = run_gate("fulltest", tmp_path)
    assert result.returncode == 1
    assert "evidence_binding.workload" in result.stdout

    missing_ws = tmp_path.parent / (tmp_path.name + "-missing-binding")
    missing_ws.mkdir()
    make_communication_finish_workspace(missing_ws)
    edit_json(
        missing_ws / "evidence" / "bench.json",
        lambda data: data.pop("evidence_binding", None),
    )
    result = run_gate("benchmark", missing_ws)
    assert result.returncode == 1
    assert "evidence_binding" in result.stdout

    solution_ws = tmp_path.parent / (tmp_path.name + "-solution-binding")
    solution_ws.mkdir()
    make_communication_finish_workspace(solution_ws)
    solution_path = solution_ws / "solution.json"
    solution = json.loads(solution_path.read_text(encoding="utf-8"))
    solution["description"] = "changed after evidence"
    write(solution_path, json.dumps(solution))
    result = run_gate("fulltest", solution_ws)
    assert result.returncode == 1
    assert "evidence_binding.solution" in result.stdout


def test_gate_rejects_stale_runner_and_environment_binding(tmp_path):
    make_communication_finish_workspace(tmp_path)
    write(tmp_path / "tools" / "bench_local.py", "# changed runner\n")
    result = run_gate("benchmark", tmp_path)
    assert result.returncode == 1
    assert "evidence_binding.runner" in result.stdout

    environment_ws = tmp_path.parent / (tmp_path.name + "-env-binding")
    environment_ws.mkdir()
    make_communication_finish_workspace(environment_ws)
    write(
        environment_ws / "evidence" / "environment.json",
        json.dumps({"device": "other"}),
    )
    result = run_gate("benchmark", environment_ws)
    assert result.returncode == 1
    assert "evidence_binding.environment" in result.stdout


def test_gate_rejects_missing_quant_verification_and_design_table(tmp_path):
    make_mega_moe_finish_workspace(tmp_path, variant="a8w4")
    edit_json(
        tmp_path / "evidence" / "bench.json",
        lambda data: data["verification"].pop("quant", None),
    )
    result = run_gate("benchmark", tmp_path)
    assert result.returncode == 1
    assert "缺少量化通信专项验收" in result.stdout

    quant_ws = tmp_path.parent / (tmp_path.name + "-quant-design")
    quant_ws.mkdir()
    build_mega_moe_workspace(quant_ws, variant="a8w4")
    _replace_design(
        quant_ws,
        "| 阶段 | 格式 | 独立 Golden | 传输逐字节 | 容差 / 验收 |",
        "| x | y |",
    )
    result = run_gate("design", quant_ws)
    assert result.returncode == 1
    assert "量化通信验收表" in result.stdout


def test_communication_skills_require_evidence_binding_and_safety_contracts():
    workflow = communication_stage_text("catlass-python-workflow")
    design = communication_stage_text("catlass-python-design")
    develop = communication_stage_text("catlass-python-develop")
    bench = communication_stage_text("catlass-python-bench")
    optimize = communication_stage_text("catlass-python-optimize")
    upgrade = communication_knowledge_text()

    for token in (
        "evidence_binding",
        "verification",
        "通信覆盖机制",
        "workload_dev.jsonl",
        "profiling_unavailable",
        "baselines",
    ):
        assert token in workflow, token
    for token in (
        "跨 Launch 通信安全",
        "缓冲区生命周期",
        "Host 启动与所有权",
        "输入布局与动态泛化",
        "多 Rank 一致性与异常传播",
        "量化通信验收",
        "workload_dev.jsonl",
    ):
        assert token in design, token
    for token in (
        "fast_path",
        "detach+slice",
        "缓存代次",
        "逐字节",
        "evidence_binding",
        "verification",
    ):
        assert token in develop, token
    for token in (
        "evidence_binding",
        "verification",
        "profiling_unavailable",
        "baselines",
        "candidate.device_ms",
        "机制覆盖",
    ):
        assert token in bench, token
    for token in ("专项回归", "evidence_binding", "verification", "kernel-before.py"):
        assert token in optimize, token
    for token in ("无法自动门禁", "review"):
        assert token in upgrade, token


def _edit_mega_moe(workspace, name, editor):
    path = workspace / "evidence" / name
    data = json.loads(path.read_text(encoding="utf-8"))
    editor(data["mega_moe"], data)
    write(path, json.dumps(data))


def test_gate_megamoe_rejects_unreachable_stage_functions(tmp_path):
    build_mega_moe_workspace(tmp_path, call_stages=False)
    result = run_gate("develop", tmp_path)
    assert result.returncode == 1, result.stdout
    assert "Kernel 调用图未到达" in result.stdout


def test_gate_megamoe_rejects_trivial_checker(tmp_path):
    build_mega_moe_workspace(
        tmp_path,
        checker_source=(
            "def check_stage_exact(*args):\n"
            "    return False\n\n"
            "def check_stage_numeric(*args):\n"
            "    return False\n\n"
            "def check_exact(*args):\n"
            "    return False\n"
        ),
    )
    result = run_gate("fulltest", tmp_path)
    assert result.returncode == 1, result.stdout
    assert "没有可执行比较逻辑" in result.stdout


@pytest.mark.parametrize(
    ("bad_elements", "bad_ratio", "max_error", "expected"),
    [
        (0, 0.0, 0.09, "bad_elements=0"),
        (41, 41 / 2048, 0.0, "bad_elements=41"),
        (0, 0.1, 0.0, "bad_ratio"),
    ],
)
def test_gate_megamoe_rejects_inconsistent_final_mixed_metrics(
    tmp_path, bad_elements, bad_ratio, max_error, expected
):
    build_mega_moe_workspace(tmp_path)

    def mutate(mega, data):
        final = mega["final_output"]
        final["bad_elements"] = bad_elements
        final["bad_ratio"] = bad_ratio
        final["max_mixed_error"] = max_error

    _edit_mega_moe(tmp_path, "fulltest1.json", mutate)
    result = run_gate("fulltest", tmp_path)
    assert result.returncode == 1, result.stdout
    assert expected in result.stdout


@pytest.mark.parametrize(
    ("kind", "expected"),
    [
        ("missing", "epoch_validation"),
        ("epoch", "与官方握手公式复算值"),
        ("bank", "连续握手间没有交替"),
        ("short", "少于 129"),
        ("epochs", "必须覆盖初始 epoch"),
    ],
)
def test_gate_megamoe_rejects_epoch_validation_violations(tmp_path, kind, expected):
    build_mega_moe_workspace(tmp_path)

    def mutate(mega, data):
        epoch = mega["epoch_validation"]
        if kind == "missing":
            mega.pop("epoch_validation", None)
        elif kind == "epoch":
            epoch["records"][1]["epoch"] = 130
        elif kind == "bank":
            for record in epoch["records"]:
                for handshake in record["handshakes"]:
                    handshake["bank"] = 0
        elif kind == "short":
            epoch["launch_count"] = 100
            epoch["records"] = epoch["records"][:100]
        elif kind == "epochs":
            epoch["initial_epochs_tested"] = [129]

    _edit_mega_moe(tmp_path, "fulltest1.json", mutate)
    result = run_gate("fulltest", tmp_path)
    assert result.returncode == 1, result.stdout
    assert expected in result.stdout


def test_gate_megamoe_rejects_fake_resource_plan(tmp_path):
    build_mega_moe_workspace(tmp_path)
    definition_path = tmp_path / "definition.json"
    definition = json.loads(definition_path.read_text(encoding="utf-8"))
    for level in definition["operator_profile"]["resource_plan"]["levels"].values():
        for buffer in level["buffers"]:
            buffer["unit_bytes"] = 1
            buffer["count"] = 1
    write(definition_path, json.dumps(definition))
    refresh_design_digest(tmp_path, "definition.json")
    result = run_gate("design", tmp_path)
    assert result.returncode == 1, result.stdout
    assert "低于推导最低需求" in result.stdout


def test_gate_megamoe_rejects_missing_derivation(tmp_path):
    build_mega_moe_workspace(tmp_path)
    definition_path = tmp_path / "definition.json"
    definition = json.loads(definition_path.read_text(encoding="utf-8"))
    definition["operator_profile"]["resource_plan"].pop("derivation", None)
    write(definition_path, json.dumps(definition))
    refresh_design_digest(tmp_path, "definition.json")
    result = run_gate("design", tmp_path)
    assert result.returncode == 1, result.stdout
    assert "derivation" in result.stdout


def test_gate_megamoe_rejects_unrelated_dynamic_boundaries(tmp_path):
    make_mega_moe_finish_workspace(tmp_path)
    edit_json(
        tmp_path / "evidence" / "bench.json",
        lambda data: data["verification"].__setitem__(
            "mega_moe_boundaries",
            {"passed": True, "decode_prefill": [6, 7, 8]},
        ),
    )
    result = run_gate("benchmark", tmp_path)
    assert result.returncode == 1, result.stdout
    assert "decode_prefill" in result.stdout


@pytest.mark.parametrize(
    ("kind", "expected"),
    [
        ("no_scale", "缺少 Scale 逐字节传输阶段"),
        ("bitwise_error", "max_abs_error 必须为 0"),
        ("stage_mismatch", "mismatches=17 必须为 0"),
    ],
)
def test_gate_megamoe_rejects_incomplete_quant_transport_evidence(
    tmp_path, kind, expected
):
    if kind in ("no_scale", "bitwise_error"):
        make_mega_moe_finish_workspace(tmp_path)
    else:
        build_mega_moe_workspace(tmp_path)
    if kind == "no_scale":
        def mutate(data):
            data["verification"]["quant"]["stages"] = [
                stage
                for stage in data["verification"]["quant"]["stages"]
                if "scale" not in stage["name"]
            ]
        edit_json(tmp_path / "evidence" / "bench.json", mutate)
        result = run_gate("benchmark", tmp_path)
    elif kind == "bitwise_error":
        def mutate(data):
            for stage in data["verification"]["quant"]["stages"]:
                if "data" in stage["name"]:
                    stage["max_abs_error"] = 0.1
        edit_json(tmp_path / "evidence" / "bench.json", mutate)
        result = run_gate("benchmark", tmp_path)
    else:
        def mutate(mega, data):
            mega["exact_checks"]["mx_scale"]["mismatches"] = 17
        _edit_mega_moe(tmp_path, "fulltest1.json", mutate)
        result = run_gate("fulltest", tmp_path)
    assert result.returncode == 1, result.stdout
    assert expected in result.stdout


def test_gate_megamoe_rejects_fake_stage_case_budget_and_duplicate_runs(tmp_path):
    build_mega_moe_workspace(tmp_path)

    def mutate(mega, data):
        mega["stage_oracle"]["dispatch"]["cases"] = 100000
        mega["stage_oracle"]["dispatch"]["compared"] = 100000

    _edit_mega_moe(tmp_path, "fulltest1.json", mutate)
    result = run_gate("fulltest", tmp_path)
    assert result.returncode == 1, result.stdout
    assert "超过 device_run 实际覆盖" in result.stdout

    dup_ws = tmp_path.parent / (tmp_path.name + "-duplicate-runs")
    dup_ws.mkdir()
    build_mega_moe_workspace(dup_ws)
    device_path = dup_ws / "evidence" / "device-run.json"
    device = json.loads(device_path.read_text(encoding="utf-8"))
    device["runs"].append(json.loads(json.dumps(device["runs"][0])))
    write(device_path, json.dumps(device))
    for name in ("fulltest1.json", "bench.json"):
        def refresh(data):
            data["mega_moe"]["device_run"]["sha256"] = digest(device_path)
        edit_json(dup_ws / "evidence" / name, refresh)
    result = run_gate("fulltest", dup_ws)
    assert result.returncode == 1, result.stdout
    assert "重复运行配置" in result.stdout


def test_megamoe_skills_require_call_graph_checker_epoch_and_resource_derivation():
    workflow = communication_stage_text("catlass-python-workflow")
    design = communication_stage_text("catlass-python-design")
    develop = communication_stage_text("catlass-python-develop")
    bench = communication_stage_text("catlass-python-bench")
    optimize = communication_stage_text("catlass-python-optimize")

    for token in (
        "调用图可达性",
        "resource_plan.derivation",
        "epoch_validation",
        "mega_moe_boundaries",
        "checker_selftest",
        "production_equivalence",
        "case_evidence",
        "comparison_case_ids",
        "单 rank",
            "跳过 optimize",
    ):
        assert token in workflow, token
    for token in (
        "resource_plan.derivation",
        "epoch_validation",
        "checker_selftest",
        "mega_moe_boundaries",
        "total_elements",
        "production_equivalence",
        "case_evidence",
        "comparison_case_ids",
        "单 rank",
        "不进入",
    ):
        assert token in design, token
    for token in (
        "调用图可达性",
        "checker_selftest",
        "epoch_validation",
        "mega_moe_boundaries",
        "bad_elements",
        "production_equivalence",
        "case_evidence",
        "comparison_case_ids",
        "单 rank",
        "不进入",
    ):
        assert token in develop, token
    for token in (
        "checker_selftest",
        "epoch_validation",
        "total_elements",
        "mega_moe_boundaries",
        "Data、Scale、Index",
        "production_equivalence",
        "case_evidence",
        "comparison_case_ids",
        "单 rank",
    ):
        assert token in bench, token
    for token in (
        "epoch_validation",
        "checker_selftest",
            "跳过 optimize",
        "不进入本 Skill",
    ):
        assert token in optimize, token


def test_gate_megamoe_rejects_identity_reference(tmp_path):
    build_mega_moe_workspace(tmp_path)
    write(
        tmp_path / "reference.py",
        "import torch\n\n\ndef run(x):\n    return x\n",
    )
    refresh_design_digest(tmp_path, "reference.py")
    result = run_gate("develop", tmp_path)
    assert result.returncode == 1, result.stdout
    assert "run 必须包含实际计算" in result.stdout


def test_megamoe_evidence_reference_matches_gate_contract():
    path = _kb_references_root() / "catccos-verification-and-profiling.md"
    text = path.read_text(encoding="utf-8")
    for token in (
        "checker_selftest",
        "epoch_validation",
        "total_elements",
        "bad_elements",
        "mega_moe_boundaries",
        "derivation",
        "handshakes_per_launch",
        "production_equivalence",
        "debug_intermediates",
        "case_evidence",
        "comparison_case_ids",
        "single_rank_config_change",
        "observed_persistent_count",
    ):
        assert token in text, token


def test_gate_megamoe_rejects_debug_path_in_production(tmp_path):
    build_mega_moe_workspace(tmp_path)

    def mutate(mega, data):
        mega["production_equivalence"]["debug_intermediates"] = True

    _edit_mega_moe(tmp_path, "fulltest1.json", mutate)
    result = run_gate("fulltest", tmp_path)
    assert result.returncode == 1, result.stdout
    assert "debug_intermediates 必须为 false" in result.stdout


def test_gate_megamoe_rejects_local_cache_dependent_host_collective(tmp_path):
    old_kernel = build_mega_moe_workspace(tmp_path)
    source = (tmp_path / "solution.py").read_text(encoding="utf-8")
    source += (
        "\ndef host_sync(dist, windows_ready):\n"
        "    if windows_ready:\n"
        "        dist.all_gather_object([], None)\n"
    )
    write(tmp_path / "solution.py", source)
    solution = json.loads(
        (tmp_path / "solution.json").read_text(encoding="utf-8")
    )
    solution["sources"][0]["content"] = source
    write(tmp_path / "solution.json", json.dumps(solution))
    new_kernel = digest(tmp_path / "solution.py")
    iterations = tmp_path / "ITERATIONS.md"
    write(
        iterations,
        iterations.read_text(encoding="utf-8").replace(old_kernel, new_kernel),
    )
    result = run_gate("develop", tmp_path)
    assert result.returncode == 1, result.stdout
    assert "跨 rank 集合调用受本地缓存" in result.stdout


def test_gate_megamoe_rejects_missing_single_rank_failure_scenarios(tmp_path):
    build_mega_moe_workspace(tmp_path)

    def mutate(data):
        scenarios = data["verification"]["failure_propagation"]["scenarios"]
        scenarios[:] = [
            scenario
            for scenario in scenarios
            if scenario.get("name") != "single_rank_config_change"
        ]

    edit_json(tmp_path / "evidence" / "fulltest1.json", mutate)
    result = run_gate("fulltest", tmp_path)
    assert result.returncode == 1, result.stdout
    assert "failure_propagation" in result.stdout


def test_gate_megamoe_rejects_single_rank_control_flow_divergence(tmp_path):
    build_mega_moe_workspace(tmp_path)

    def mutate(data):
        for scenario in data["verification"]["failure_propagation"]["scenarios"]:
            if scenario.get("name") == "single_rank_config_change":
                scenario["ranks"][1]["decision"] = "launch"
                scenario["ranks"][1]["collective_calls"] = 0
                scenario["ranks"][1]["launch_calls"] = 1

    edit_json(tmp_path / "evidence" / "fulltest1.json", mutate)
    result = run_gate("fulltest", tmp_path)
    assert result.returncode == 1, result.stdout
    assert "decision/集合调用" in result.stdout


def _edit_mega_raw_case(workspace, index, editor):
    result_path = workspace / "evidence" / "fulltest1.json"
    data = json.loads(result_path.read_text(encoding="utf-8"))
    binding = data["mega_moe"]["case_evidence"][index]
    raw_path = workspace / binding["path"]
    raw = json.loads(raw_path.read_text(encoding="utf-8"))
    editor(raw)
    write(raw_path, json.dumps(raw))
    binding["sha256"] = digest(raw_path)
    write(result_path, json.dumps(data))


def test_gate_megamoe_requires_raw_case_evidence(tmp_path):
    build_mega_moe_workspace(tmp_path)

    def mutate(data):
        data["mega_moe"].pop("case_evidence", None)

    edit_json(tmp_path / "evidence" / "fulltest1.json", mutate)
    result = run_gate("fulltest", tmp_path)
    assert result.returncode == 1, result.stdout
    assert "case_evidence" in result.stdout


@pytest.mark.parametrize(
    ("kind", "expected"),
    [
        ("rank", "status"),
        ("iteration_status", "status"),
        ("metadata", "meta_ok"),
        ("finite", "finite"),
        ("final_finite", "finite"),
        ("source_sha", "solution_sha256"),
        ("bad_elements", "bad_elements"),
        ("stage_nan", "有限"),
        ("stage_mismatch", "mismatches"),
        ("stage_compared", "compared"),
        ("bad_ratio", "bad_ratio"),
    ],
)
def test_gate_megamoe_rejects_masked_raw_case_faults(tmp_path, kind, expected):
    build_mega_moe_workspace(tmp_path)

    def mutate(raw):
        if kind == "rank":
            raw["ranks"][0]["status"] = "failed"
        elif kind == "iteration_status":
            raw["iteration_rank_rows"][0]["status"] = "failed"
        elif kind == "metadata":
            raw["iteration_rank_rows"][0]["meta_ok"] = False
        elif kind == "finite":
            raw["iteration_rank_rows"][0]["finite"] = False
        elif kind == "final_finite":
            raw["final_output"]["finite"] = False
        elif kind == "source_sha":
            raw["solution_sha256"] = "0" * 64
        elif kind == "bad_elements":
            raw["iteration_rank_rows"][0]["bad_elements"] = 512
        elif kind == "stage_nan":
            raw["stage_stats"]["gmm1"]["max_abs_error"] = float("nan")
        elif kind == "stage_mismatch":
            raw["stage_stats"]["gmm1"]["mismatches"] = 1
        elif kind == "stage_compared":
            raw["stage_stats"]["gmm1"]["compared"] = 999
        elif kind == "bad_ratio":
            raw["final_output"]["bad_ratio"] = 0.1

    _edit_mega_raw_case(tmp_path, 0, mutate)
    result = run_gate("fulltest", tmp_path)
    assert result.returncode == 1, result.stdout
    assert expected in result.stdout


def test_gate_megamoe_rejects_empty_production_comparison_list(tmp_path):
    build_mega_moe_workspace(tmp_path)

    def mutate(data):
        data["mega_moe"]["production_equivalence"]["comparison_case_ids"] = []

    edit_json(tmp_path / "evidence" / "fulltest1.json", mutate)
    result = run_gate("fulltest", tmp_path)
    assert result.returncode == 1, result.stdout
    assert "comparison_case_ids" in result.stdout


def test_gate_compute_keeps_legacy_none_performance_flow(tmp_path):
    build_workspace(tmp_path, perf="none")

    result = run_gate("benchmark", tmp_path)
    assert result.returncode == 1
    assert "Optimization Policy" in result.stdout

    add_rounds(tmp_path, rounds=2, mode="explore")
    result = run_gate("benchmark", tmp_path)
    assert result.returncode == 0, result.stdout
    assert "跳过 benchmark 与 profiling" in result.stdout


def test_gate_compute_ignores_legacy_operator_type_label(tmp_path):
    build_design(tmp_path)
    design = tmp_path / "DESIGN.md"
    write(design, design.read_text(encoding="utf-8") + "\n算子类型：elementwise\n")

    result = run_gate("design", tmp_path)
    assert result.returncode == 0, result.stdout
    assert "类型 compute" in result.stdout


def test_gate_compute_megamoe_name_does_not_enable_communication_checks(tmp_path):
    build_design(tmp_path)
    definition_path = tmp_path / "definition.json"
    definition = json.loads(definition_path.read_text(encoding="utf-8"))
    definition["name"] = "mega_moe_legacy_compute"
    write(definition_path, json.dumps(definition))
    refresh_design_digest(tmp_path, "definition.json")

    result = run_gate("design", tmp_path)
    assert result.returncode == 0, result.stdout
    assert "类型 compute" in result.stdout


def test_gate_compute_keeps_legacy_entry_and_digest_contract(tmp_path):
    build_workspace(tmp_path)
    solution_path = tmp_path / "solution.json"
    solution = json.loads(solution_path.read_text(encoding="utf-8"))
    solution["spec"]["entry_point"] = "solution.py"
    write(solution_path, json.dumps(solution))
    design_path = tmp_path / "DESIGN.md"
    design = re.sub(
        r"(?m)^workload_dev\.jsonl: [0-9a-f]{64}\n?",
        "",
        design_path.read_text(encoding="utf-8"),
    )
    write(design_path, design)

    result = run_gate("develop", tmp_path)
    assert result.returncode == 0, result.stdout


def test_gate_compute_keeps_legacy_optimize_and_finish_contract(tmp_path):
    kernel = build_workspace(tmp_path)
    path = tmp_path / "ITERATIONS.md"
    write(
        path,
        path.read_text(encoding="utf-8")
        + "\n## Optimization Policy\n- mode: explore\n\n"
        + "## Performance Rounds\n\n"
        + "| Round | Axis | Bottleneck | Before (ms) | After (ms) | Decision | Evidence |\n"
        + "|---|---|---|---|---|---|---|\n"
        + "| 1 | axis-a | mte2 | 0.12 | 0.10 | adopted | evidence/round-1.json |\n"
        + "| 2 | axis-b | cube | 0.10 | 0.09 | adopted | evidence/round-2.json |\n",
    )
    result = run_gate("optimize", tmp_path)
    assert result.returncode == 0, result.stdout

    add_milestone(
        tmp_path,
        "| 4 | benchmark | {} | run | passed | evidence/bench.json |".format(kernel),
    )
    add_milestone(
        tmp_path,
        "| 5 | final review | {} | review | passed | evidence/review.md |".format(kernel),
    )
    write(path, path.read_text(encoding="utf-8") + "\n## Final Verdict\n")
    result = run_gate("finish", tmp_path)
    assert result.returncode == 0, result.stdout


def test_gate_megamoe_performance_none_skips_optimize_and_benchmark(tmp_path):
    build_mega_moe_workspace(tmp_path, perf="none")
    optimize = run_gate("optimize", tmp_path)
    assert optimize.returncode == 0, optimize.stdout
    benchmark = run_gate("benchmark", tmp_path)
    assert benchmark.returncode == 0, benchmark.stdout


@pytest.mark.parametrize(
    ("kind", "expected"),
    [
        ("observed", "observed_persistent_count"),
        ("expected", "expected_persistent_count"),
        ("handshake_persistent", "persistent_count"),
        ("handshake_epoch", "epoch"),
        ("rank_observation", "observed_persistent_count"),
        ("meta", "meta_ok"),
        ("route_epoch", "route_counts_epoch_ok"),
        ("additional", "additional_initial_epochs"),
    ],
)
def test_gate_megamoe_rejects_epoch_persistent_count_errors(tmp_path, kind, expected):
    build_mega_moe_workspace(tmp_path)

    def mutate(data):
        epoch = data["mega_moe"]["epoch_validation"]
        record = epoch["records"][0]
        if kind == "observed":
            record["observed_persistent_count"] += 1
        elif kind == "expected":
            record["expected_persistent_count"] += 1
        elif kind == "handshake_persistent":
            record["handshakes"][0]["persistent_count"] += 1
        elif kind == "handshake_epoch":
            record["handshakes"][1]["epoch"] += 1
        elif kind == "rank_observation":
            record["rank_observations"][1]["observed_persistent_count"] += 1
        elif kind == "meta":
            record["meta_ok"] = False
        elif kind == "route_epoch":
            record["route_counts_epoch_ok"] = False
        elif kind == "additional":
            epoch["additional_initial_epochs"].pop("255", None)

    edit_json(tmp_path / "evidence" / "fulltest1.json", mutate)
    result = run_gate("fulltest", tmp_path)
    assert result.returncode == 1, result.stdout
    assert expected in result.stdout


def _first_mega_stress(data):
    candidates = [data.get("stress")]
    comm = data.get("communication")
    if isinstance(comm, dict):
        candidates.append(comm.get("stress"))
        candidates.extend(
            case.get("stress")
            for case in (comm.get("cases") or [])
            if isinstance(case, dict)
        )
    for stress in candidates:
        if isinstance(stress, dict) and isinstance(stress.get("execution"), dict):
            return stress
    raise AssertionError("stress execution binding not found")


@pytest.mark.parametrize(
    ("kind", "expected"),
    [
        ("overwrite", "overwrite_ok"),
        ("meta", "meta_ok"),
        ("sentinel", "sentinel_ok"),
        ("rank_sync", "rank_sync_count"),
    ],
)
def test_gate_megamoe_rejects_single_rank_stress_failure(tmp_path, kind, expected):
    make_mega_moe_finish_workspace(tmp_path)
    result_path = tmp_path / "evidence" / "fulltest1.json"
    data = json.loads(result_path.read_text(encoding="utf-8"))
    stress = _first_mega_stress(data)
    execution_path = tmp_path / stress["execution"]["path"]
    execution = json.loads(execution_path.read_text(encoding="utf-8"))
    rank_row = execution["records"][0]["ranks"][1]
    if kind == "overwrite":
        rank_row["overwrite_ok"] = False
    elif kind == "meta":
        rank_row["meta_ok"] = False
    elif kind == "sentinel":
        rank_row["sentinel_ok"] = False
    elif kind == "rank_sync":
        rank_row["rank_sync_count"] = 3
    write(execution_path, json.dumps(execution))
    stress["execution"]["sha256"] = digest(execution_path)
    write(result_path, json.dumps(data))
    result = run_gate("fulltest", tmp_path)
    assert result.returncode == 1, result.stdout
    assert expected in result.stdout


def test_gate_megamoe_performance_none_finishes_without_performance_stages(tmp_path):
    kernel = build_mega_moe_workspace(tmp_path, perf="none")
    add_milestone(
        tmp_path,
        "| 4 | merge | {} | not_applicable | passed | - |".format(kernel),
    )
    add_milestone(
        tmp_path,
        "| 5 | final review | {} | review | passed | evidence/review.md |".format(
            kernel
        ),
    )
    append_final_verdict(tmp_path, kernel)
    result = run_gate("finish", tmp_path)
    assert result.returncode == 0, result.stdout


def test_gate_comm_rejects_local_cache_dependent_host_collective(tmp_path):
    old_kernel = build_communication_workspace(tmp_path)
    source = SOLUTION_SOURCE + (
        "\ndef sync(dist, cache_hit):\n"
        "    if cache_hit:\n"
        "        dist.barrier()\n"
    )
    write(tmp_path / "solution.py", source)
    solution = json.loads(
        (tmp_path / "solution.json").read_text(encoding="utf-8")
    )
    solution["sources"][0]["content"] = source
    write(tmp_path / "solution.json", json.dumps(solution))
    new_kernel = digest(tmp_path / "solution.py")
    iterations = tmp_path / "ITERATIONS.md"
    write(
        iterations,
        iterations.read_text(encoding="utf-8").replace(old_kernel, new_kernel),
    )
    result = run_gate("develop", tmp_path)
    assert result.returncode == 1, result.stdout
    assert "跨 rank 集合调用受本地缓存" in result.stdout


def test_gate_megamoe_accepts_unconditional_host_collective(tmp_path):
    old_kernel = build_mega_moe_workspace(tmp_path)
    source = (tmp_path / "solution.py").read_text(encoding="utf-8")
    source += (
        "\ndef host_sync(dist):\n"
        "    dist.all_gather_object([], None)\n"
    )
    write(tmp_path / "solution.py", source)
    solution = json.loads(
        (tmp_path / "solution.json").read_text(encoding="utf-8")
    )
    solution["sources"][0]["content"] = source
    write(tmp_path / "solution.json", json.dumps(solution))
    new_kernel = digest(tmp_path / "solution.py")
    iterations = tmp_path / "ITERATIONS.md"
    write(
        iterations,
        iterations.read_text(encoding="utf-8").replace(old_kernel, new_kernel),
    )
    result = run_gate("develop", tmp_path)
    assert result.returncode == 0, result.stdout


@pytest.mark.parametrize(
    ("snippet", "rejected"),
    [
        (
            "\ndef host_sync(dist, compiled_cache):\n"
            "    if compiled_cache is None:\n"
            "        compiled_cache = {}\n"
            "    dist.barrier()\n",
            False,
        ),
        (
            "\ndef host_sync(dist, compiled_cache):\n"
            "    if compiled_cache is None:\n"
            "        compiled_cache = {}\n"
            "    dist.all_gather_object([], None)\n",
            False,
        ),
        (
            "\ndef host_sync(self, dist):\n"
            "    if self.cache_hit:\n"
            "        dist.barrier()\n",
            True,
        ),
        (
            "\ndef maybe_sync(dist):\n"
            "    dist.barrier()\n"
            "\ndef host_sync(dist, state):\n"
            "    if state.cache_ready:\n"
            "        maybe_sync(dist)\n",
            True,
        ),
    ],
)
def test_gate_host_collective_ast_only_rejects_calls_inside_cache_branch(
    tmp_path, snippet, rejected
):
    old_kernel = build_mega_moe_workspace(tmp_path)
    source = (tmp_path / "solution.py").read_text(encoding="utf-8") + snippet
    write(tmp_path / "solution.py", source)
    solution = json.loads(
        (tmp_path / "solution.json").read_text(encoding="utf-8")
    )
    solution["sources"][0]["content"] = source
    write(tmp_path / "solution.json", json.dumps(solution))
    new_kernel = digest(tmp_path / "solution.py")
    iterations = tmp_path / "ITERATIONS.md"
    write(
        iterations,
        iterations.read_text(encoding="utf-8").replace(old_kernel, new_kernel),
    )
    result = run_gate("develop", tmp_path)
    if rejected:
        assert result.returncode == 1, result.stdout
        assert "跨 rank 集合调用受本地缓存" in result.stdout
    else:
        assert result.returncode == 0, result.stdout


@pytest.mark.parametrize(
    ("kind", "expected"),
    [
        ("different_transport", "world_size/topology/transport"),
        ("different_world_size", "world_size/topology/transport"),
        ("different_topology", "world_size/topology/transport"),
        ("different_partial", "partial_dtype"),
        ("baseline_min_only", "缺少可复算"),
        ("baseline_empty", "必须是非空对象"),
        ("baseline_failed", "status 必须显式为 passed"),
    ],
)
def test_gate_rejects_udma_review_baseline_gaps(tmp_path, kind, expected):
    make_communication_finish_workspace(tmp_path)
    bench = tmp_path / "evidence" / "bench.json"
    data = json.loads(bench.read_text(encoding="utf-8"))
    baseline = data["baselines"][1]
    if kind == "different_transport":
        baseline["transport"] = "rdma"
    elif kind == "different_world_size":
        baseline["world_size"] = 8
    elif kind == "different_topology":
        baseline["topology"] = "multi-node"
    elif kind == "different_partial":
        data["communication"]["partial_dtype"] = "fp32"
        baseline["partial_dtype"] = "fp16"
    else:
        result_path = tmp_path / "evidence" / "baselines" / "probe.json"
        baseline["result_path"] = "evidence/baselines/probe.json"
        if kind == "baseline_min_only":
            result_path.write_text(
                json.dumps(
                    {"status": "passed", "statistic": "min", "min_us": 25.0},
                ),
                encoding="utf-8",
            )
        elif kind == "baseline_empty":
            result_path.write_text("{}", encoding="utf-8")
        elif kind == "baseline_failed":
            result_path.write_text(
                json.dumps({"status": "failed"}),
                encoding="utf-8",
            )
    bench.write_text(json.dumps(data), encoding="utf-8")
    result = run_gate("finish", tmp_path)
    assert result.returncode == 1, result.stdout
    assert expected in result.stdout


def test_gate_rejects_scaled_bytes_without_changing_model(tmp_path):
    make_communication_finish_workspace(tmp_path)

    def mutate(data):
        for parent in (
            data["communication"],
            data["communication"]["cases"][0],
            data["workloads"][0],
        ):
            metrics = parent["metrics"]
            metrics["remote_bytes_per_rank"] /= 2
            metrics["effective_GBps"] /= 2
            metrics["utilization"] /= 2

    edit_json(tmp_path / "evidence" / "bench.json", mutate)
    result = run_gate("finish", tmp_path)
    assert result.returncode == 1, result.stdout
    assert "bytes_model" in result.stdout
