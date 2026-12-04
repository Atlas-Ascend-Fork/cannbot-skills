---
name: ops-profile-pipeline
description: Inspect Ascend profiler metrics and instruction timelines, then use the component Roofline model to distinguish bound components, insufficient parallelism and inefficient execution. Use when analyzing Ascend kernel or operator performance from profiler output.
---

# Profiler inspection and component bottlenecks

## 1. Inspect profiler metrics and timelines

Use the task's original inputs, checker and timing policy. Bind evidence to the case, source/binary, hardware and selected execution scope; count every necessary helper in complete-call timing. Query installed knowledge for target-platform counter/API semantics.

- **Metrics:** read kernel time, component activity, executed computation/transfer counts and the corresponding peak rates. Start with `PipeUtilization`; add supported memory/instruction counters or derive work from actual operands and task counts. Check denominators and resource scope before interpreting ratios.
- **Timeline:** inspect one original core group (Cube + two Vectors): compute gaps, M–MTE1/M–FIX/M–Vector overlap, waits, buffer ownership and startup/drain. Read raw events; do not infer a cause from a screenshot or a busy pipe. Distinguish full execution, a captured window and application completion.

Use `scripts/capture.py` for capture, `scripts/read_msprof.py` for supported timing CSVs, and `scripts/analyze_trace.py` for timeline facts. Read [tool usage and scope](references/metrics.md) before capture. Device work uses an authorized healthy idle card; profiling does not authorize resetting hardware or changing shared environments.

## 2. Analyze the bottleneck using the paper

Follow the [equations and decision procedure](references/metrics.md): collect timing/activity, obtain or derive executed work, verify corresponding peak rates, and align scope to calculate `U`, `R` and `E`. Complete this accounting before classification; absence of a ready-made profiler `U` is not a limitation. Check component utilization `U` first; if all relevant components are underutilized, use activity `R` and efficiency `E` to distinguish insufficient parallelism from inefficient execution. Report a limitation only after verifying why the required input cannot be obtained, with the attempted acquisition and affected conclusion.

After classification, refer to [bottleneck actions and examples](references/bottleneck-actions.md) to choose a falsifiable intervention. For an expert comparison, a performance-alignment expert pass adds matched-work evidence checks. Source similarity or a successful parameter choice does not establish a mechanism.

Keep the analysis and feedback in the task's [draft](references/draft-bottleneck-analysis.md). Report each round's diagnosis, supporting evidence, proposed change and original correctness/complete-call result, including unresolved causes. Reuse applicable parent evidence; recapture when the work, scope or observed behavior changes.
