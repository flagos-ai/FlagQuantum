# Initial complete optimizer profiling

Local source: implementation head `6cee69497af3b8ebbe1bdf40739bcec79ebeb174`
(later local changes are documentation only). Environment: macOS ARM64,
Python 3.12.14, existing routing-check environment, torch four threads.
This is a development profile, not Linux CI acceptance or a full optimizer run.

The induced-coloring default 12-bit program takes 5.998 seconds to build and
6.591 seconds to execute/read its complete 4096-element distribution without
cProfile. The same source under cProfile takes 16.194/14.771 seconds and
176,286,788 function calls. Profiling overhead prevents treating those larger
numbers as ordinary elapsed execution. All original inputs remain unchanged.

Repeated execution-plan validation and IR conversion are significant:
33 CircuitIR.from_dict calls account for 12.804 cumulative profiled seconds,
23 plan_to_dict calls for 11.290, and nine plan_execution_program calls for
8.093. Synthesis construction, candidate selection, execution and named
probability validation all contribute. These cumulative times overlap and
must not be added.

The program boundary intentionally validates mutable circuit metadata,
selected target, layout, constraints, plan identity and result ownership.
Deleting validations, trusting object identity alone or memoizing a mutable
contract globally is not an acceptable optimization. Any implementation must
preserve tamper/refusal behavior, frozen serialization and independent
scientific outcomes. A measured replacement must distinguish immutable
decoding reuse from fresh validation of each externally observable boundary.

The full 94-evaluation induced-coloring run and 100-iteration minimum-coloring
run still require terminal CI evidence. This single evaluation profile neither
meets their 600-second target nor authorizes reducing their budgets.

After the scoped Runtime inspection change (5c0ae4fb4), the same complete
build/read cProfile workload records 161208156 calls in 27.464 seconds:
27 CircuitIR.from_dict calls (10.622 cumulative seconds) and 17 plan_to_dict
calls (8.468 seconds). These are overlapping instrumented measurements, not
whole-job acceptance. Repeated independent Program validation, plan identity
access and Compiler passes remain significant. Preserve fresh boundary checks
while investigating reuse limited to one validated operation.

## Full optimizer terminal results for #1366

The exact #1366 head `5c0ae4fb4a1530d49f7ed289f383f86207398617` completed
both original full optimizer cases successfully, with their unchanged iteration,
evaluation, input, seed and scientific assertion settings. The induced-coloring
job `141814807893` ran from 11:24:33 to 12:33:36 UTC (4,143 whole-job seconds).
Its pytest quota wall time was 4,002.20 seconds, with 3,890.59 seconds in the
real optimizer setup fixture and 108.21 seconds in the test call.

The 100-iteration minimum-coloring job `141814808699` ran from 11:25:52 to
12:51:23 UTC (5,131 whole-job seconds). Pytest quota wall time was 4,973.62
seconds; setup took 4,902.24 seconds and the test call 68.24 seconds. The setup
includes the actual complete optimizer execution and is not an import-only
measurement. Both successful results exceed the less-than-600-second whole-job
goal by a wide margin. Preserve those misses as timing failures; do not reduce
optimizer budgets or treat successful scientific assertions as timing acceptance.

## Scoped Program inspection reuse

Program validation now consumes the executable and resource estimate from one
fresh CheckedExecution inspection. Previously it decoded the plan independently
before asking for resources, whose inspection decoded it again. Each public
access still checks the current plan, controls, Compiler target and mutable
annotations; no value is cached between accesses.

An uninstrumented same-process comparison on the macOS environment above uses
the published `e782c09fb` Program validation and the scoped replacement for the
same minimum-coloring build and complete readout. Elapsed times were 6.389 and
5.946 seconds respectively. All 32,768 probabilities were exactly equal. This
single comparison is development evidence only, not a stable speedup estimate
or Linux whole-job acceptance. An instrumented replacement run recorded 13
CircuitIR.from_dict calls, versus 19 in the earlier identity-reuse profile;
instrumentation and earlier timings are not substituted for CI qualification.

Focused execution-contract, inspection, program-boundary, register, native and
user-workflow suites pass 144 cases locally. The regression accesses the same
Program repeatedly and checks refusal after state-allocation and instruction
layer mutation. Existing detached/shared circuit-mutation refusals also pass.
The reduction does not resolve the full optimizer timing obligation.

## Complete optimizer runner admission

The two full optimizer node IDs are absent from the measured duration-hint
mapping. Their explicit long-test declarations already reserve indivisible
shards and finite timeout budgets, but the runner selector previously ignored
those declarations and considered only the missing duration hints. Actual
run 46435280358 therefore placed induced coloring on MC and minimum coloring
on BW rather than the existing A800 CPU pool.

Use the same long-test declarations when selecting the A800 CPU pool for a
singleton. Preserve exact node lists, timeout budgets, optimizer settings,
inputs, seeds and scientific assertions. Mixed partitions retain existing
routing; no runner labels or quotas change. The planner regression exercises
the real absent-hint case and requires both original full-workload singletons
to select A800. Planner/resource tests pass 68 cases locally. The larger pool
does not itself establish the less-than-600-second outcome; full remote
execution and terminal whole-job timings remain required.

## Reuse the IR decoded by the current contract validation

Runtime's private inspection now returns the IR already decoded while checking
the plan payload. Program inspection and plan program reading consume that
fresh record instead of deserializing the same validated snapshot again. Each
call still validates the complete payload, compiler identity and fingerprints;
there is no cache between calls. Canonical JSON ordering is applied before
decoding so noncanonical input preserves the established metadata iteration
order. Native Ising validation and its separate CircuitIR refusal are retained.

On the existing macOS Python 3.12.14 environment, torch 2.15.0, four threads,
three alternating reads of the actual 34,185-instruction induced-coloring
plan took 0.327/0.344/0.346 seconds with repeated decoding and
0.233/0.281/0.282 seconds with the scoped inspection. Every read returned
content hash `7fef20971ad773d906d6b175396638ae36cdd6be468e07283766b4414b6ddc0c`.
This measures plan reading only and does not qualify whole-job performance.

The focused plan materialization, synthesis boundary, execution-contract and
native compatibility suites pass 98 tests. These include noncanonical JSON,
nested mutable tensor/metadata isolation, payload/fingerprint/decision/compiler
tampering and current live-plan control changes. The public API baseline passes.
The complete optimizer cases still require remote qualification below 600 seconds.
