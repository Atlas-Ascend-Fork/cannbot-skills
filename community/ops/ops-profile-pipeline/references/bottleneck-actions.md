# From component diagnosis to an optimization experiment

Read this after the component classification in [metrics](metrics.md#组件-roofline).
It supplies engineering actions, not additional Roofline equations or platform API contracts.
A label such as "memory-bound" is not yet an implementation decision.

Keep three levels distinct: **profiler observations** (counters, instructions, intervals),
**component diagnosis** (the model-based classification), and **candidate causes**
(supported by semantics, task mapping, source or a probe). Repeated/unnecessary work is
a possible cause or work-accounting conclusion, not a profiler phenomenon or a fourth
Roofline class.

## Select the intervention from the component diagnosis

| Supported component diagnosis | Locate before editing | Candidate interventions | Predicted evidence and reasons to reject |
|---|---|---|---|
| Inefficient MTE service | DMA operands, transfer size/stride, instruction count per useful byte, parameter preparation, actual generated helper calls | Coalesce small transfers; pair compatible rows; reuse gathered blocks; remove redundant conversions; batch parameter preparation where supported | Fewer issues/transactions or lower service time per equal work. Unchanged logical bytes can still be a valid win. No service improvement weakens this explanation; busy/resident MTE alone does not justify it. |
| Inefficient Cube service | Executed M/N/K, dtype, padding, L0/L1 reuse and reload count | Change tile granularity or operand reuse; retain reusable probability panels; choose a supported layout/load mechanism | Equal useful work with lower component demand. Reject if padding, live-buffer pressure or lost overlap increases complete-call time. Fewer MMAs alone is not proof. |
| Inefficient Vector service | Actual reductions, broadcasts, casts, mask construction and repeated tensor passes, separated from waits | Reuse or combine passes; batch scalar work; change reduction/processing granularity while preserving numerical behavior | Lower Vector/Scalar service demand at equal work. Reject a local improvement that increases transfer, synchronization or total latency. |
| Insufficient supply or overlap | First binding gap: producer, consumer, data generation, last reader, buffer owner and reuse credit; independent next operation | Move issue earlier; prefetch into a separate owned bank; pipeline tasks; adjust roles/stages and readiness/reuse events | The identified operation advances and its critical-path gap shrinks. More stages or buffers in source are not evidence. Reject races, incomplete drain, moved waits or gains that disappear once all helpers are counted. |
| Insufficient task parallelism | Actual tasks per active core/group, duration imbalance and resource constraints | Repartition independent tasks, balance work, or adjust persistence/grouping without duplicating expensive reuse | Reduced idle/tail time with equivalent output coverage. Reject duplicated gathering/work that costs more than the added concurrency saves. |
| Efficient component near a credible bound | Necessary vs executed work and calibrated efficiency on the current platform | Reduce binding demand through reuse, fusion or an authorized algorithm/routing change | Lower binding resource demand or changed critical path. A different API with the same efficient service is not an expected breakthrough. |
| Mixed or unknown | Competing causes and unavailable counters/mapping | A cheap scoped probe, matched trace or controlled add/remove comparison | Evidence distinguishes the causes. Keep the diagnosis provisional rather than selecting an arbitrary implementation lever. |

These are candidate families. Read current-platform API contracts and generated instructions
before selecting an API; a method name such as gather2 does not establish its benefit.
Shape, dtype, index sharing, causal coverage, layout and semantic relationships between
inputs are part of the trigger, not incidental details.

## Check work accounting alongside the diagnosis

Use mathematical semantics, valid index/causal coverage and task-to-output mapping to
establish which work is required and which operands can legally be shared. Source and
actual instruction operands can then establish repeated loads, padded computation or
layout round trips. A large traffic count alone does not show that traffic is unnecessary;
even repeated addresses may be required across independent owners or buffer lifetimes.

When avoidable demand is established, consider sharing operands across tasks/heads,
skipping provably invisible blocks or selecting a different dense/gather/block-sparse
route. Predict reduced executed work or requested bytes/transactions, then include the
extra control, storage and helper costs. This can reduce the demand of a saturated
component or relieve insufficient supply; it does not replace the component diagnosis.

## Add a specialized route when regimes differ

Adding a computation branch is an implementation lever across the classifications above,
not another profiler phenomenon or Roofline category. When matched evidence shows that
different geometries or semantic modes need conflicting reuse, task partitioning, tile,
fusion or pipeline choices, consider a specialized path instead of forcing one schedule
onto every input. A new branch may use a different kernel/dataflow, not just another tile
constant. Select it by supported shape, dtype, layout or semantic/structural metadata;
do not route by benchmark case number, tensor identity or cached output.

For example, shared-head sparse gathering, dense computation with membership masking,
and causal block pruning may deserve different paths. Causal pruning must still preserve
any additional sparse membership. Establish the crossover from work/cost estimates and
same-device measurements; the SFA example's head counts and thresholds are not defaults.

Before integrating a branch, record its eligibility predicate, semantic assumptions,
resource budget and destination when the predicate fails. Keep the existing correct path
for the remaining supported domain. Input relationships such as V being a prefix of K
must follow from the supported contract or verified structural facts, not an assumed
property of test data. Do not silently apply that shortcut to independent K/V.

Price dispatch, metadata inspection, layout preparation, helpers, compilation/cache state
and scratch separately as appropriate to the task's timing policy. Avoid introducing an
unaccounted host synchronization just to select a fast route. Compare complete calls in
the intended regime, test the predicate boundary/tails and transitions between routes,
and check unaffected paths under the existing regression policy. Retain the branch when
its benefit and coverage justify its extra implementation and maintenance cost; merge or
remove redundant variants rather than accumulating case-specific clones.

## Price the change on the complete call

Identify which binding demand or critical-path interval the intervention could reduce.
Include new scratch/L1/L0/UB occupancy, helpers, conversion, synchronization, duplicated
work and startup/drain. Do not predict a gain by subtracting overlapping pipe durations.
Use the task's requested gain target; this guide introduces no fixed percentage threshold.
If the expected benefit depends on unknown service time or dependence edges, state that
uncertainty and measure it rather than presenting an optimistic speedup as a result.

For scheduling changes, name the earliest independent operation and the buffer generation
that makes it legal. Check issue, ready, consume, last-read, reuse and drain across loop
iterations. "Add prelaunch" or "remove a barrier" without this ownership model is not an
actionable hypothesis. For mixed changes, keep the coupling explicit; safe ablations can
help attribution but are not mandatory when they would break correctness.

## Close the prediction loop in the existing draft

Before editing, describe in ordinary prose: the observed location and scope; the proposed
mechanism; the precise work/dependency change; its cost; the metric or interval expected
to move; and what would falsify it. No new report template, controller or approval step.

After paired feedback with the task's canonical inputs, reference/checker and timing policy,
record three independent outcomes:

* **Correctness:** accepted or rejected, retaining the first divergent stage when isolated.
* **Complete-call performance:** all necessary helpers, matched conditions, samples/noise
  and feedback time. A local stage improvement can still be a rejected candidate.
* **Mechanism:** predicted change observed, contradicted or not measured. A valid speedup
  can be accepted while its causal explanation remains unresolved.

When the prediction fails, revisit the classification or cost model. Do not keep repeating
the same parameter sweep, silently discard regressions or claim a hardware limit from a
search plateau. Reuse still-applicable parent evidence; recapture when the path changes or
the result contradicts it, rather than repeating the complete profiler workflow blindly.

## Feed findings back at the right level

Keep full inputs, traces, artifacts and run history in the task workspace. A reusable note
should retain the **trigger and semantic preconditions, mechanism, resource cost, observed
effect, counterexample, source/tool/platform identity, and an evidence link**. Distinguish
measured effects from still-unresolved root causes. This is content guidance, not a schema.

* General diagnosis/action rules belong here or in the expert-alignment skill.
* Operator-specific reuse and scheduling recipes belong with the corresponding example.
* An API/compiler claim needs current contract/source or an isolating reproducer; one
  failing kernel does not establish a general DSL, SDK or golden bug. Governed knowledge
  contributions use their own contribution process; querying never authorizes writes.

The SFA example analysis and accepted experiment report
illustrate this distinction: shared-head gathering reduced repeated work; matched PV traces
supported overlap changes; a later local-softmax candidate regressed in complete-call time.
The accepted PV repair does not prove a unique compiler dependency bug. Check the
semantic boundary before reuse:
some paths exploit V being a prefix of K, and the tested branch parameters are not universal
routing thresholds. These are local A2/B3 examples, not new platform API contracts.
