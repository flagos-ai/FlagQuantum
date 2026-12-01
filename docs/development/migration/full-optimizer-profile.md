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
