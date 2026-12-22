# FlagQuantum Benchmarks

Install the optional benchmark distribution with `python -m pip install -e benchmarks` from a FlagQuantum checkout. It provides `flagquantum-benchmarks`. The product's `flagquantum-benchmark` command remains available and forwards to the same runner when the optional distribution is installed.

FlagQuantum provides one discoverable command for maintained benchmarks:

```bash
pip install -e .
flagquantum-benchmark list
```

Inspect a benchmark before running it:

```bash
flagquantum-benchmark info statevector_local
```

Every maintained runner accepts its existing benchmark arguments after
`run`. A CPU quick start that does not require accelerator setup is:

```bash
flagquantum-benchmark run environment_probe \
  --json-output artifacts/benchmarks/local/environment.json

flagquantum-benchmark run statevector_local \
  --device cpu --n-wires 12 --batch-size 4 --layers 2 \
  --warmup 1 --iterations 3 \
  --json-output artifacts/benchmarks/local/statevector_cpu.json

OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  flagquantum-benchmark run dynamic_unified_run \
  --batched-shots 4096 --trajectory-shots 64 --iterations 9 \
  --json-output artifacts/benchmarks/comparison/dynamic-unified-run.json

python benchmarks/dynamic_trajectory.py \
  --shots 100 1000 --mid-circuit-measurements 1 2 4 \
  --json-output artifacts/benchmarks/smoke/dynamic-trajectory.json
```

`dynamic_unified_run` measures the stable `fq.plan` / `fq.run` boundary, the
existing native dynamic oracle, both local trajectory strategies, and a static
sampling sentinel. Its payload is local single-process evidence only; it is not
a distributed, accelerator, QPU, or release-performance claim.

The flagship MPS training runner executes on the JAX kernel backend, so it
needs the `jax` extra and exits with `JAX backend unavailable` without it:

```bash
pip install -e '.[jax]'
python benchmarks/flagship_mps_training.py \
  --cases dimer:20 --steps 1 --iters 1 --warmup 0 \
  --json-output artifacts/benchmarks/local/mps_smoke.json
```

### Arithmetic synthesis baseline

The [AO-00 guide](synthesis/README.md) fixes ninety expression/domain cases,
independent mathematical and coherent-state oracles, and logical versus target
circuit cost accounting. Run the repository-local baseline with:

```bash
python -m benchmarks.synthesis.arithmetic_baseline --output /tmp/ao00.json
python -m benchmarks.synthesis.arithmetic_baseline \
  --compare benchmarks/synthesis/baselines/ao00.json /tmp/ao00.json
```

This reports local CPU static resources and bounded correctness evidence; it is
not a simulation speed, optimality, hardware or release benchmark.

### Interoperable simulator comparison

Compare equivalent exact-statevector execution from the same FlagQuantum IR:

For independent jobs sharing one Linux x86 socket, use the maintained
`socket_local_throughput` runner. The checked 22-qubit comparison, complete
worker/thread matrix, optimization boundaries, and reproduction command are in
[`SOCKET_LOCAL_MULTITASK_THROUGHPUT_LINUX_X86_20261003.md`](../artifacts/benchmarks/comparison/SOCKET_LOCAL_MULTITASK_THROUGHPUT_LINUX_X86_20261003.md).
It is a replicated multitask-throughput result, not single-circuit or
distributed-statevector scaling evidence.

On a dual-socket Linux x86-64 host, `numa_memory_traffic` compares the default
first-touch policy with forced bind and interleave while reading Intel uncore
IMC CAS counters. It also runs the same value-and-complete-gradient workload
through PennyLane Lightning, so the report contains absolute latency, DRAM
bytes per call, correctness, stability, and an external same-semantics ratio:

```bash
export CUDA_VISIBLE_DEVICES=""
export OMP_PROC_BIND=close OMP_PLACES=cores
flagquantum-benchmark run numa_memory_traffic \
  --workloads hardware_efficient_vqe qaoa_path_maxcut \
  --engines flagquantum_adjoint pennylane_lightning_adjoint \
  --policies default bind interleave --nodes 0,1 \
  --cpu-list 0-63 --socket-cpus 0,32 --n-wires 22 --threads 64 \
  --warmup 2 --calls 7 --source-revision "$(git rev-parse HEAD)" \
  --json-output artifacts/benchmarks/comparison/numa-memory-traffic.json \
  --markdown-output artifacts/benchmarks/comparison/NUMA_MEMORY_TRAFFIC.md
```

This requires permission to open system-wide perf events and Intel IMC PMUs
that expose `cas_count_read` and `cas_count_write`.

The executable implementations are
[`simulator_compare.py`](src/flagquantum_benchmarks/simulator_compare.py) for
FlagQuantum/Qiskit Aer and
[`external_simulator_compare.py`](src/flagquantum_benchmarks/external_simulator_compare.py)
for Cirq/PennyLane Lightning. They are installed through the
`flagquantum-benchmark` CLI; the commands below execute those source files and
write the complete raw samples, not a manually assembled summary.

```bash
pip install -e '.[qiskit]'
flagquantum-benchmark run simulator_compare \
  --n-wires 10 14 18 22 24 --layers 2 --threads 1 \
  --warmup 3 --iterations 9 --setup-iterations 3 --calls-per-sample 5 \
  --json-output artifacts/benchmarks/comparison/simulators.json

pip install -e '.[cirq,pennylane]'
# Exact versions used by the checked-in Apple arm64 result:
pip install 'cirq-core==1.7.0' 'pennylane==0.45.1' \
  'pennylane-lightning==0.45.0'
flagquantum-benchmark run simulator_compare_cirq \
  --n-wires 10 14 18 22 24 --layers 2 --threads 1 \
  --warmup 3 --iterations 9 --setup-iterations 3 --calls-per-sample 10 \
  --json-output artifacts/benchmarks/comparison/cirq.json
flagquantum-benchmark run simulator_compare_pennylane \
  --n-wires 10 14 18 22 24 --layers 2 --threads 1 \
  --warmup 3 --iterations 9 --setup-iterations 3 --calls-per-sample 10 \
  --json-output artifacts/benchmarks/comparison/pennylane.json
```

Generate a validated JSON and Markdown report from compatible raw artifacts
without rerunning any simulator:

```bash
flagquantum-benchmark run simulator_comparison_report \
  artifacts/benchmarks/comparison/flagquantum_qiskit_aer_cpu_arm64_20260923.json \
  artifacts/benchmarks/comparison/cirq_cpu_arm64_20260923.json \
  artifacts/benchmarks/comparison/pennylane_lightning_cpu_arm64_20260923.json \
  --json-output comparison.json --markdown-output comparison.md
```

The report generator rejects mismatched workload matrices, hosts, devices,
thread counts, sampling settings, tolerances, and reference semantics. Pass an
earlier generated report with `--baseline` to classify timing changes against
`--regression-threshold-percent`. Historical classifications are informational;
they do not become a CI performance gate.

The runner reports conversion, compilation, cold execution, and steady-state
execution separately. Steady-state samples alternate engine order inside one
process. Every case must pass exact-statevector parity before the payload passes;
unsupported conversion or a missing engine fails closed. The ratio is Qiskit Aer
time divided by FlagQuantum native time, so a value above one means FlagQuantum
is faster for that case.

The Cirq and PennyLane runners time only the selected external simulator. They
execute FlagQuantum once per case as an untimed correctness reference, allowing
a report to reuse a compatible measured FlagQuantum result rather than distort
it with a second run. Their payload records that measurement scope explicitly;
it must not be presented as a fresh FlagQuantum measurement.

These are local comparison results, not scalability or release evidence. A
result must retain `scalability_claim_allowed=false` and the comparison evidence
blocker documented in `artifacts/benchmarks/comparison/README.md`.
Steady-state stability uses relative median absolute deviation so a single host
interrupt remains visible in the raw samples without invalidating an otherwise
resolved median.

The standard width matrix intentionally spans three regimes: 10 and 14 qubits
expose fixed and interactive-latency overheads, 18 and 22 qubits expose the
transition toward statevector-kernel cost, and 24 qubits provides a practical
memory-pressure point for a 4 GiB-class host. Results from only the small-width
regime must not be extrapolated into whole-simulator performance claims. Widths
of 26 qubits and above are separate, non-gating capacity probes because the two
engines and their working buffers can exceed 4 GiB even though one complex128
statevector is smaller than that limit.

The focused in-place diagonal-graph result records exact timings, execution RSS,
the functional rollback, and PennyLane Lightning native-batch comparison for
18-qubit Truncated QFT and Dense nonlocal batches. See the
[decision scorecard](../artifacts/benchmarks/comparison/BATCHED_STATEVECTOR_INPLACE_DIAGONAL_GRAPHS_CPU_ARM64_20261002_SCORECARD.md),
[generated table](../artifacts/benchmarks/comparison/BATCHED_STATEVECTOR_INPLACE_DIAGONAL_GRAPHS_CPU_ARM64_20261002.md),
and [raw artifact](../artifacts/benchmarks/comparison/batched_statevector_inplace_diagonal_graphs_cpu_arm64_20261002.json).

The single hardware-efficient circuit above is useful for longitudinal
regression tracking, but it is not representative of every simulator workload.
Run the feature-labelled workload corpus to compare several circuit structures
through the same user-facing FlagQuantum execution paths:

```bash
pip install -e '.[qiskit,cirq,pennylane]'
flagquantum-benchmark run simulator_workload_corpus \
  --n-wires 10 14 18 22 --threads 1 --warmup 1 --iterations 5 \
  --calls-per-sample 1 \
  --json-output artifacts/benchmarks/comparison/workload-corpus.json
```

The corpus records deterministic IR hashes and backend-neutral features beside
the raw timing samples. Its six families cover hardware-efficient, truncated
QFT, random Clifford, nearest-neighbor brickwork, dense nonlocal, and
low-entanglement SWAP-routing circuits.
See [the workload corpus guide](../docs/guides/SIMULATOR_WORKLOAD_CORPUS.md) and
the [checked-in Apple arm64 measurement](../artifacts/benchmarks/comparison/SIMULATOR_WORKLOAD_CORPUS_CPU_ARM64_20260924.md).
The focused 22-qubit SWAP-routing run is available as a
[raw comparison artifact](../artifacts/benchmarks/comparison/simulator_swap_routing_cpu_arm64_20260924.json).
The dense nonlocal CZ-graph optimization has a
[reproducible comparison report](../artifacts/benchmarks/comparison/SIMULATOR_DENSE_NONLOCAL_CPU_ARM64_20260924.md)
and a [raw comparison artifact](../artifacts/benchmarks/comparison/simulator_dense_nonlocal_cpu_arm64_20260924.json).
The static Random Clifford product-state routing change likewise has a
[reproducible comparison report](../artifacts/benchmarks/comparison/SIMULATOR_RANDOM_CLIFFORD_CPU_ARM64_20260924.md)
and a [raw comparison artifact](../artifacts/benchmarks/comparison/simulator_random_clifford_cpu_arm64_20260924.json).
The Truncated QFT controlled-phase graph optimization has a
[reproducible comparison report](../artifacts/benchmarks/comparison/SIMULATOR_TRUNCATED_QFT_CPU_ARM64_20260924.md);
its refreshed FlagQuantum measurements and unchanged external measurements are
stored in the workload-corpus artifact linked above.
These end-to-end timings include external conversion and backend preparation;
they answer the user-facing workload comparison question, not isolated kernel
throughput.

The focused native-adjoint follow-up in
[`NATIVE_CPU_ADJOINT_SAVED_PARAMETER_VALIDATION_CPU_ARM64_20261002.md`](../artifacts/benchmarks/comparison/NATIVE_CPU_ADJOINT_SAVED_PARAMETER_VALIDATION_CPU_ARM64_20261002.md)
removes redundant validation of tensors already checked and saved by the
forward custom-autograd context. It includes the exact rollback, 10–22-qubit
timings, correctness and stability evidence, a prominent method-matched
PennyLane Lightning comparison, the public API example, and reproduction
command. Framework-observed backward callbacks are deliberately not ranked
across frameworks because Lightning may perform derivative work during value
evaluation; the report ranks complete value plus gradient instead.

### Batched exact-statevector throughput

Measure one user task that evaluates the same circuit structure for independent
parameter bindings and returns one exact statevector per binding:

```bash
pip install -e '.[qiskit,cirq,pennylane]'
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
flagquantum-benchmark run batched_statevector_corpus \
  --workloads hardware_efficient_statevector truncated_qft_statevector \
    random_clifford_statevector local_brickwork_statevector \
    dense_nonlocal_statevector \
  --n-wires 10 14 18 --batch-sizes 1 8 32 \
  --threads 1 --warmup 1 --iterations 5 \
  --json-output artifacts/benchmarks/comparison/batched-statevectors.json \
  --markdown-output artifacts/benchmarks/comparison/batched-statevectors.md
```

To measure the same task's real process-memory high-water mark without one
framework contaminating another, use the isolated RSS runner. It keeps warm
timing/correctness in the normal corpus and launches one fresh process per
engine/workload for memory:

```bash
flagquantum-benchmark run batched_statevector_memory \
  --workloads hardware_efficient_statevector truncated_qft_statevector \
    random_clifford_statevector local_brickwork_statevector \
    dense_nonlocal_statevector \
  --n-wires 18 --batch-sizes 32 \
  --engines flagquantum_native_batch flagquantum_native_layout_retention \
    flagquantum_native_functional_windows flagquantum_native_monolithic_batch \
    flagquantum_native_serial qiskit_aer_bridge cirq_simulator_bridge \
    pennylane_lightning_bridge \
  --threads 1 --warmup 2 --iterations 11 --memory-probes 3 \
  --json-output artifacts/benchmarks/comparison/batched-memory.json \
  --markdown-output artifacts/benchmarks/comparison/BATCHED_MEMORY.md
```

The checked Apple-arm64 result and interpretation are in
[`BATCHED_STATEVECTOR_MEMORY_CPU_ARM64_20261001_SCORECARD.md`](../artifacts/benchmarks/comparison/BATCHED_STATEVECTOR_MEMORY_CPU_ARM64_20261001_SCORECARD.md).
The follow-up
[`BATCHED_STATEVECTOR_MEMORY_PREALLOCATION_CPU_ARM64_20261001_SCORECARD.md`](../artifacts/benchmarks/comparison/BATCHED_STATEVECTOR_MEMORY_PREALLOCATION_CPU_ARM64_20261001_SCORECARD.md)
measures bounded zero-state allocation and inference-only one-qubit output
preallocation against the exact legacy window path. Its RSS values are medians
of three fresh processes, with every raw observation retained in JSON.
The focused
[`BATCHED_STATEVECTOR_LAYOUT_LIFETIME_CPU_ARM64_20261001_SCORECARD.md`](../artifacts/benchmarks/comparison/BATCHED_STATEVECTOR_LAYOUT_LIFETIME_CPU_ARM64_20261001_SCORECARD.md)
then measures early input-layout release against exact legacy retention on the
Random Clifford and local-brickwork allocation hotspots.
The native static-Clifford layer follow-up is documented in
[`BATCHED_STATEVECTOR_NATIVE_CLIFFORD_CPU_ARM64_20261001_SCORECARD.md`](../artifacts/benchmarks/comparison/BATCHED_STATEVECTOR_NATIVE_CLIFFORD_CPU_ARM64_20261001_SCORECARD.md).
It compares the optimized path with its explicit rollback and PennyLane
Lightning in the same run, including exact timing, peak RSS, correctness,
applicability boundaries, and the full reproduction command.
The next
[`BATCHED_STATEVECTOR_NATIVE_PARAMETERIZED_CPU_ARM64_20261001_SCORECARD.md`](../artifacts/benchmarks/comparison/BATCHED_STATEVECTOR_NATIVE_PARAMETERIZED_CPU_ARM64_20261001_SCORECARD.md)
measures the native batch-specific RX/RY/RZ layer against its exact rollback and
PennyLane Lightning. It records a 1.132x Random Clifford and 1.146x local-
brickwork improvement, while preserving autograd fallback and the public API.
The disjoint mixed-entangler follow-up is documented in
[`BATCHED_STATEVECTOR_NATIVE_CLIFFORD_MATCHING_CPU_ARM64_20261001_SCORECARD.md`](../artifacts/benchmarks/comparison/BATCHED_STATEVECTOR_NATIVE_CLIFFORD_MATCHING_CPU_ARM64_20261001_SCORECARD.md).
It fuses each pairwise-disjoint CX/CZ matching into one native CPU traversal,
records 1.311x and 1.199x rollback speedups, and prominently retains the measured
PennyLane Lightning lead and the exact reproduction command.
The focused phase-loop follow-up is documented in
[`BATCHED_STATEVECTOR_CLIFFORD_PHASE_MAP_CPU_ARM64_20261001_SCORECARD.md`](../artifacts/benchmarks/comparison/BATCHED_STATEVECTOR_CLIFFORD_PHASE_MAP_CPU_ARM64_20261001_SCORECARD.md).
It encodes CZ signs in the cached CX gather map below 22 qubits and records a
1.112x Random Clifford improvement. Its CZ-free local-brickwork control is
explicitly classified as not applicable, while the compact wide-state fallback
and measured PennyLane Lightning comparison remain visible.
The static-layer arithmetic follow-up is documented in
[`BATCHED_STATEVECTOR_STATIC_CLIFFORD_LAYER_CPU_ARM64_20261001_SCORECARD.md`](../artifacts/benchmarks/comparison/BATCHED_STATEVECTOR_STATIC_CLIFFORD_LAYER_CPU_ARM64_20261001_SCORECARD.md).
It collapses exact H/S/Sdg/X/Y/Z layers into one native traversal and records a
1.974x focused rollback speedup on the 18-qubit, batch-32 Random Clifford task.
On this measured task, FlagQuantum is 1.468x faster than the same-run PennyLane
Lightning bridge; the inapplicable local-brickwork control remains explicit.
The adaptive dense-width follow-up is documented in
[`BATCHED_STATEVECTOR_DENSE_WIDTH_CPU_ARM64_20261002_SCORECARD.md`](../artifacts/benchmarks/comparison/BATCHED_STATEVECTOR_DENSE_WIDTH_CPU_ARM64_20261002_SCORECARD.md).
It selects six-qubit dense groups for complex128 batches at 18–19 qubits,
records a 1.379x focused rollback speedup on local brickwork, and measures
FlagQuantum 1.241x faster than the same-run PennyLane Lightning bridge while
retaining the explicit four-qubit rollback and applicability boundary.
The terminal fused-rotation follow-up is documented in
[`BATCHED_STATEVECTOR_TERMINAL_FUSED_ROTATION_CPU_ARM64_20261002_SCORECARD.md`](../artifacts/benchmarks/comparison/BATCHED_STATEVECTOR_TERMINAL_FUSED_ROTATION_CPU_ARM64_20261002_SCORECARD.md).
It records a 1.128x focused rollback speedup on the 18-qubit, batch-32 Dense
nonlocal task and measures FlagQuantum 2.161x faster than same-run PennyLane
Lightning native batch. The report also preserves the rejected broader policy,
exact timings, memory results, limitations, example, and reproduction command.
The bounded-assembly follow-up is documented in
[`BATCHED_STATEVECTOR_PREALLOCATED_ASSEMBLY_CPU_ARM64_20261002_SCORECARD.md`](../artifacts/benchmarks/comparison/BATCHED_STATEVECTOR_PREALLOCATED_ASSEMBLY_CPU_ARM64_20261002_SCORECARD.md).
It writes inference windows directly into the final tensor when the compiled
program has a measured-safe workspace shape, reducing execution RSS growth by
3.9%–22.8% on four applicable tasks while retaining functional autograd assembly
and the mixed local-brickwork rollback.

Gate a fresh run against that maintained batch profile without confusing a
different machine, runtime family, timing scope, or memory API for a pass or a
regression:

```bash
flagquantum-benchmark run cpu_performance_gate \
  artifacts/benchmarks/comparison/batched_statevector_layout_lifetime_cpu_arm64_20261001.json \
  candidate-batched-memory.json --max-slowdown 1.20 \
  --max-memory-growth 1.10 --minimum-samples 5 \
  --minimum-memory-probes 3 \
  --json-output candidate-batched-memory-gate.json
```

For this schema the gate requires the complete workload/width/batch/hash case
identity, exact-statevector correctness, stable native timing, at least the
requested timing samples, and fresh-process peak-RSS probes. A runtime-profile
or measurement-method mismatch returns `incomparable` rather than a false pass.
The checked Apple-arm64 replay, exact times, RSS ratios, unchanged PennyLane
Lightning context, and reproduction commands are in
[`BATCHED_STATEVECTOR_REGRESSION_GATE_CPU_ARM64_20261001.md`](../artifacts/benchmarks/comparison/BATCHED_STATEVECTOR_REGRESSION_GATE_CPU_ARM64_20261001.md).

The framework-floor follow-up can additionally require a maintained native
path to remain faster than a named comparison engine. Its checked Random
Clifford and Local brickwork profile requires FlagQuantum to retain at least a
1.111x lead over PennyLane Lightning while still enforcing the internal timing,
RSS, correctness, stability, and case-completeness checks. See the exact
results and command in
[`BATCHED_STATEVECTOR_FRAMEWORK_GATE_CPU_ARM64_20261002_SCORECARD.md`](../artifacts/benchmarks/comparison/BATCHED_STATEVECTOR_FRAMEWORK_GATE_CPU_ARM64_20261002_SCORECARD.md).

FlagQuantum executes all bindings through its native parameter-batch path. The
current Qiskit Aer, Cirq, and PennyLane bridges accept one statevector request at
a time, so this runner repeats the public bridge call for each binding. It
therefore measures the complete task as exposed through FlagQuantum today; it
does not claim to measure each external framework's best native batching API.
The payload records total time, time per returned statevector, statevectors per
second, raw samples, correctness, stability, execution strategy, and logical
statevector storage. It does not measure process peak RSS.

See the [Apple arm64 scorecard](../artifacts/benchmarks/comparison/BATCHED_STATEVECTOR_CPU_ARM64_20260930_SCORECARD.md)
for the checked-in result, its important 18-qubit batching limitation, exact
times, ratios, and the focused stability rerun.

The follow-up
[wide-batch windowing scorecard](../artifacts/benchmarks/comparison/BATCHED_STATEVECTOR_CHUNKING_CPU_ARM64_20261001_SCORECARD.md)
measures the automatic 64 MiB CPU statevector windows against the same native
batch with windowing disabled, FlagQuantum scalar execution, Qiskit Aer, Cirq,
and PennyLane Lightning. It records exact task times, `1.05x`-`1.27x`
monolithic-batch speedups, remaining limitations, and the complete reproduction
command.

The [CPU phase-1 scorecard](../artifacts/benchmarks/comparison/CPU_PHASE1_SCORECARD_CPU_ARM64_20260930.md)
summarizes the maintained Apple arm64 corpus: FlagQuantum wins all 20 recorded
workload/width cases against each of Qiskit Aer, Cirq Simulator, and PennyLane
Lightning, with concrete times, speedup ranges, provenance, limitations, and
reproduction commands shown before the regression-gate details.

### Profile-aware CPU regression gate

After producing a candidate artifact on the same measurement profile as a
checked-in baseline, enforce correctness, stability, sample count, case-matrix
coverage, and a bounded median-time regression:

```bash
flagquantum-benchmark run cpu_performance_gate \
  artifacts/benchmarks/comparison/simulator_workload_corpus_cpu_arm64_20260924.json \
  candidate-workload-corpus.json --max-slowdown 1.20 \
  --minimum-samples 5 --json-output cpu-forward-gate.json

flagquantum-benchmark run cpu_performance_gate \
  artifacts/benchmarks/comparison/adjoint_differentiable_simulator_corpus_cpu_arm64_20260928.json \
  candidate-differentiable-corpus.json --max-slowdown 1.20 \
  --minimum-samples 5 --json-output cpu-adjoint-gate.json
```

Exit status `0` means pass, `1` means a correctness, stability, coverage, or
performance failure, and `2` means the artifacts are not comparable. Platform,
Python and PyTorch version families, device, thread limits, measurement scope,
and calls per sample must match. This prevents timings from an arbitrary CI
runner from approving or rejecting a baseline recorded on different hardware.

Linux x86 baselines may additionally record the CPU model and process affinity.
When present, both become mandatory comparison-profile fields. The simulator
corpus gate can also name Qiskit Aer or PennyLane Lightning with
`--comparison-engine`; it then locks correctness, stability, sample count,
version identity, and the maximum native/external timing ratio. The maintained
fixed-host example is documented in
[`LINUX_X86_CPU_REGRESSION_GATE_20261004.md`](../artifacts/benchmarks/comparison/LINUX_X86_CPU_REGRESSION_GATE_20261004.md).

Measure whether the silent `fq.train` path avoids per-step CUDA scalar reads:

```bash
python benchmarks/internal/evidence/train_host_sync.py \
  --device cuda:0 --parameters 1024 --steps 2000 --repeats 9 \
  --output artifacts/benchmarks/local/train_host_sync.json
```

Use `--workload quantum_statevector --wires 12 --parameters 24` to validate the
same behavior through a real `fq.Module` statevector training path.

Use `--device cuda` for the local statevector benchmark on a GPU host.

### CPU path decomposition

`statevector_local` reports one aggregate number for a mixed circuit, which
detects a broad regression but cannot attribute it. The CPU fast paths differ
per gate family, so attribute a CPU change with the path-decomposed runner:

```bash
flagquantum-benchmark run statevector_cpu_paths \
  --n-wires 20 --layers 8 --warmup 2 --iterations 5 \
  --json-output artifacts/benchmarks/local/statevector_cpu_paths.json
```

It measures a rotation chain, a diagonal chain, a fused two-qubit diagonal chain,
a CX ladder, a mixed chain, and joint marginal probabilities separately, records
the engine's own runtime statistics per case, and exits non-zero when a case
stops matching its reference. Restrict a run with `--cases`, control the
intra-op thread count with `--threads`, and lower `--n-wires`/`--layers` for a
smoke run.

The two-qubit diagonal chain repeats one `cz` pair per layer rather than walking
a ladder, because two-qubit regions only fuse when consecutive gates share the
identical qubit tuple. It is the case that separates the diagonal kernel from the
dense one where the single-qubit kernel cannot reach: a two-qubit region is
outside that kernel's domain.

Ratios computed from that payload share one host, one input, and one warmup
policy. Each case reports its candidate time, its reference time, and the paired
`reference/candidate` ratio; stability is gated on whether that ratio's standard
error is small enough to separate it from host noise, and `all_cases_stable` is
`false` when it is not. Read the paired ratio rather than a quotient of two
separately recorded medians, and treat `passed: false` as "this host could not
resolve the ratio", not as a library verdict.

Every ratio in that payload is internal: the candidate is the shipped path and
the reference is another route in this repository or a reduction computed from
the same state. No cross-framework comparison is run, so none of these numbers
is a claim about another library.

The payload also records the CPU kernel switches in force (`execution_flags`),
because a switch decides which kernel a case takes. Two payloads are comparable
only when that block agrees, and a switch that is off by default reads as
`"source": "code_default"` rather than as an absent key:

```bash
# Default state: the pre-existing kernels.
flagquantum-benchmark run statevector_cpu_paths \
  --cases rotation_chain --json-output /tmp/off.json
# The same case with the opt-in elementwise single-qubit kernel.
FQ_CPU_SINGLE_WIRE_ELEMENTWISE=1 flagquantum-benchmark run statevector_cpu_paths \
  --cases rotation_chain --json-output /tmp/on.json
```

Run the two arms alternately inside one process rather than dividing two
separately recorded medians; the evidence limits in each payload say why.

Each case also carries `ir_gate_counts`, counted straight off the circuit IR. It
is there because `runtime_statistics` is written by the fusion code it reports
on, so it cannot on its own show that the fusion code counted correctly. The IR
is the input to that code, so the two numbers are independent, and the diagonal
count is taken with the same rule the compiler routes on - a named diagonal gate
carrying no matrix of its own.

Distributed measurements are launched with the usual `torchrun` environment;
the maintained report builders are also exposed by the same command:

```bash
flagquantum-benchmark run statevector_weak_scaling INPUT... \
  --json-output artifacts/benchmarks/smoke/weak-scaling.json
flagquantum-benchmark run statevector_strong_scaling INPUT... \
  --json-output artifacts/benchmarks/smoke/strong-scaling.json
flagquantum-benchmark run statevector_training_scaling INPUT... \
  --json-output artifacts/benchmarks/smoke/training-scaling.json
```

## Directory contract

| Directory | Stability | Purpose |
| --- | --- | --- |
| `benchmarks/src/flagquantum_benchmarks/` | Supported | Packaged CLI, registry, result contract, and maintained runners. |
| `benchmarks/runners/` | Maintained | Reproducible hardware and workload entry points. |
| `artifacts/benchmarks/` | Evidence | Structured local, comparison, smoke, and certified scalability results. |
| `benchmarks/internal/evidence/` | Internal | Development-evidence generators required by current contracts. |

Only `local/`, `comparison/`, `smoke/`, and `scalability/` are evidence
classes. Historical experiment families, plotting scripts, and ad-hoc analysis
belong in the external evidence archive. Migrate them out in reviewable batches according to the
[repository governance policy](../docs/development/REPOSITORY_GOVERNANCE.md).

Top-level Python files are implementation modules retained while their
maintained scenarios are adopted by the registry. Their filenames are not a
public interface; user automation should call `flagquantum-benchmark`.

## Result semantics

Use this result layout:

| Directory | Contents |
| --- | --- |
| `artifacts/benchmarks/local/` | Single-device fast-path results. |
| `artifacts/benchmarks/comparison/` | Cross-framework comparison payloads. |
| `artifacts/benchmarks/smoke/` | Development, replicated, or environment smoke checks. |
| `artifacts/benchmarks/scalability/` | Release-gate scalability payloads only. |

Audit result semantics with:

```bash
python -m benchmarks.audit_results --input artifacts/benchmarks
python -m benchmarks.audit_results \
  --input artifacts/benchmarks/scalability --require-scalability
```

Rank-local replicated kernels, data-parallel throughput checks, and smoke tests
must keep `scalability_claim_allowed=false` and must not use
`claim_evidence_type="production_training_benchmark"`. Release payloads also
require capacity and sharded optimizer-update evidence.

Production promotion is a two-step operation: the executor writes measurements
and a raw log, then `tools/release/seal_runtime_evidence.py` captures the commit,
workload hash, command, device UUIDs, topology, rank mapping, backend, warmup,
iterations, seeds, and log checksum. With no `FQ_EVIDENCE_SIGNING_KEY`, it emits
a v2 envelope with a canonical SHA-256 checksum. This checks content integrity,
not publisher identity; repository review and merge control publication. An
explicit nonempty key retains v1 HMAC signing. Existing v1 envelopes still need
their original key for verification. Candidates remain under
`artifacts/benchmarks/smoke/release_candidates/` until verification succeeds.

Before an eight-GPU release run, validate the environment without printing
secret material:

```bash
python tools/release/check_release_evidence_environment.py --world-size 8
```

### Promotion walkthrough

A campaign measures a leg, seals it, and promotes the set once the gate passes
it, then audits the promoted directory. Nothing in the sequence promotes on
trust, and the sealer is the only place a claim flag is set.

```bash
# 1. Measure. The producer writes measurements only; it cannot claim anything.
python -m torch.distributed.run --nnodes=2 --nproc-per-node=4 \
  --node-rank=0 --master-addr=<host> --master-port=29500 \
  benchmarks/statevector_release_evidence.py --role capacity-completion \
  --node-count 2 --local-world-size 4 \
  --workload-manifest benchmarks/manifests/statevector_capacity_workload_v2.json \
  --measurements /tmp/capacity_completion.json 2>&1 | tee /tmp/capacity_completion.log

# 2. Seal. `--release-payload` is what makes the envelope release-grade, and it
#    is refused for a single-device run. Cross-host legs need one
#    `--device-uuid <uuid>@<node>` per rank, or every rank is attributed to the
#    host the sealer runs on.
python tools/release/seal_runtime_evidence.py \
  --measurements /tmp/capacity_completion.json \
  --raw-log /tmp/capacity_completion.log \
  --workload benchmarks/manifests/statevector_capacity_workload_v2.json \
  --scope scheduled_4_8_gpu_scale --release-payload --world-size 8 \
  --collective-backend nccl --device-uuid <uuid0>@0 ... --device-uuid <uuid7>@1 \
  --output artifacts/benchmarks/smoke/release_candidates/<campaign>/<leg>.json

# 3. Evaluate the candidate set, then promote it. Both steps read the same
#    gate, so a set that fails evaluation cannot be promoted.
python benchmarks/internal/evidence/statevector_release_gate.py \
  --candidate artifacts/benchmarks/smoke/release_candidates/<campaign>
python tools/release/promote_release_candidates.py \
  --candidate artifacts/benchmarks/smoke/release_candidates/<campaign>

# 4. The promoted directory must now audit clean.
python benchmarks/audit_results.py \
  --input artifacts/benchmarks/scalability --require-scalability
```

The sealer records the commit from `git rev-parse HEAD`, so a campaign must run
from a checkout whose revision a reader can obtain. Keep the single-device
capacity baseline in its own declared directory outside
`artifacts/benchmarks/scalability/`: the strict audit requires every file in the
promoted directory to be release-grade sharded scalability evidence, and a
one-device run never can be.

Both entry points read that baseline from the manifest's declared path, so the
four commands above need no extra argument. `--baseline-directory` overrides it
for a set whose baseline was measured elsewhere, which is what the contract
tests use to hold a self-contained candidate set; the baseline is evaluated with
the candidates and never moved, because one device has no ranks to shard across.

### QEC compatibility matrix observations

`qec_compatibility_matrix.py` is a bounded one-off CPU study of Surface X/Z,
native memory and exported-Stim sampling, with execution-paired strict DEMs.
The existing maintained d=3 runner is unchanged. See the
[predeclared matrix, budget and user Python](../docs/development/QEC_COMPATIBILITY_PERFORMANCE_BASELINE.md).
No GPU, threshold, release or performance-gate claim follows from this study.

### Independent capped MPS forward checks

Run the paired pure-forward benchmark with a second accuracy gate outside
the timed region. Use a fresh file for each suite and environment.

```bash
python -m benchmarks.mps_forward_parity --suite stress --repeats 9 \
  --native-controlled --triton-controlled --structural-rank \
  --check-capped --output stress-capped.json
```

Repeat with `core` and `long`. The extra check uses a CPU balanced MPS
with the same cap, centered SWAP routing and zero cutoff. Both GESVD
and every ranked solver must agree with it to within 1e-4 in squared
norm and 1e-5 in normalized infidelity. All existing untruncated and
pairwise checks still apply. NumPy complex128 covers brickwork and
lossless cases. Small non-brickwork cases with a binding cap require
mpmath and run at 50 and 90 decimal digits. Divergence above 1e-8 in
squared norm or 1e-9 in infidelity invalidates the reference. Only
completed sites are converted to complex128 for overlap calculations.
The extra precision addresses numerical noise in near-null directions
that repeated balanced square roots can amplify. There is no new
singular-value cutoff.

For regression comparisons use matching `--check-capped` settings.
A gate digest binds each comparison to the same ordered input matrices
and wire indices. Failures remain in the results and prevent a complete
suite speedup. Older reports lack the independent capped overlaps and
cannot establish this additional accuracy claim.

#### Exact remote-gate routing

The supplemental `routing` suite contains 15 random circuits at depth
eight with 8 through 12 qubits and seeds 933, 934 and 935. Each circuit
has a fixed cap of 2 ** floor(n / 2) throughout the forward. The archive
`fixtures/mps_routing_v1.zlib` fixes the gate bytes, wire order and seeds.
These circuits require dense unit-fidelity checks in addition to the
independent capped reference and the cuTensorNet NetworkState MPS checks.
Use one fixed-cap NetworkState per driver. The cycle profile is excluded.

```sh
python -m benchmarks.mps_forward_parity --suite routing --repeats 7 \
    --spatial-one-site --native-controlled --triton-controlled \
    --structural-rank --frozen-inputs --check-capped --output routing.json
python -m benchmarks.mps_forward_audit --diagnose routing.json
```

Report this suite separately from the pooled 19-case score. The
`fq_validation` field records both executed `swaps` and `saved_swaps`.
For layout reuse, the sum must equal twice the number of intervening
sites over all original two-site gates. Executed swaps include the
final restoration and must have even parity. The tuned CLI clears
external MPS overrides before selecting the existing auto policy.

#### Fixed-cap dense sweeps

The standalone `sweep` suite tests non-diagonal adjacent two-site gates.
It uses 8, 10 and 12 wires with seeds 4101 and 4102, four alternating
passes and cap eight throughout. Each pass visits every bond once.
The gate at each step is a Householder reflection formed from a complex
integer vector. Traversal reverses after each pass while operand order
stays ascending. Use the checked-in `fixtures/mps_sweep_v1.zlib` archive
to avoid differences in random number generation across hosts.

```sh
python -m benchmarks.mps_forward_parity --suite sweep --repeats 7 \
    --frozen-inputs --check-capped --output sweep.json
python -m benchmarks.mps_forward_audit --diagnose sweep.json
```

This trial uses a single fixed-cap NetworkState for each cuTensorNet
driver and rejects the cycle comparison. It compares against both the
dense ideal result and the independently converged balanced trajectory.
A circuit can lose substantial fidelity to the ideal through truncation
even when the two capped trajectories agree. Keep this suite outside
the original core, stress and long score. The `grouped_adjacent` field
in `fq_validation` counts gates committed after grouped Jacobi checks.
A zero count is possible if the implementation falls back.

#### Diagonal cycle rank selection

Tuned `--check-capped` runs select the automatic policy. On A800,
`FQ_MPS_AUTO=1` enables the bound for local complex64 forwards with
the gesvd driver outside inference mode. An explicit `--cycle-rank`
selects the bound independently of hardware. Tuned runs without
`--check-capped` disable this optimization. The report records the
selected mode, and regression comparisons require identical flags.

The local balanced forward may bound the bond
width of one routed diagonal gate and its SWAPs by four. This requires
a product input, a single batch element, zero cutoff, no gradients,
a cap above four and a complete path of adjacent diagonal interactions
before the first remote interaction closes that path. Single-site gates
may precede the path. The route accepts native CZ, RZZ with explicit
angles, and exactly diagonal prebuilt matrices. Checking prebuilt CUDA
matrices may synchronize the host. The route is disabled during CUDA
graph capture and when whole-program controlled expansion applies.

The caller's cap stays in force on all subsequent gates. The
`cycle_rank` truncation records include any numerical tail discarded
at the structural bound. In the current fixed suites, only the capped
QAOA case should record these splits. The audit checks this independently
of the accuracy and timing checks. A better overlap with the independent
reference alone does not qualify a result against cuQuantum.

#### Optional cuTensorNet cycle comparison

The default comparator uses one NetworkState with a fixed cap. For a
separate study, add `--cuq-cycle` to tuned frozen capped trials. Before
running either engine, the benchmark checks the ordered input matrices
for the diagonal path proof. It skips cases with a cap at most four or a
guaranteed exact-state check. For proven closures, three additional
cuTensorNet MPS candidates apply the prefix through the closure with cap
four and supply that MPS to a second NetworkState at the requested cap.
The gate order, gate bytes and zero cutoff stay fixed. All three original
drivers remain candidates. The fastest eligible median wins.

On these rows only, `cycle_gesvd` supplies the strict overlap and ideal
fidelity comparison. This choice depends solely on the input proof. Its
failure prevents a score. Both the anchor and each ranked state must
pass the original independent capped checks. The timer adds the two
synchronized `compute_output_state` durations. Intermediate copies,
`set_initial_mps` and second-network setup are excluded. Report this
profile separately from fixed-cap measurements.

```sh
for suite in core stress long; do
    python -m benchmarks.mps_forward_parity --suite "$suite" --repeats 7 \
        --native-controlled --triton-controlled --structural-rank \
        --spatial-one-site --check-capped --frozen-inputs --cuq-cycle \
        --output "$suite.json"
done
python -m benchmarks.mps_forward_audit --cohort \
    --core core.json --stress stress.json --long long.json
```

The cohort audit requires identical device tokens, versions, flags and
repeat counts. It withholds the geometric mean if any comparison fails.
Use a separate historical baseline for regression testing. The cohort
command grants no historical regression or scaling credit.

#### Cross-host input replay

Use `--frozen-inputs --check-capped` for byte-identical inputs with
`python -m benchmarks.mps_forward_parity` on different hosts. Select the
same flags for each suite and baseline. This loads the exact CPU
complex64 matrices from `benchmarks/fixtures/mps_forward_v1.zlib`.
Seeds alone can yield different rounded trigonometric functions across
platforms. The ordered gate digest and archive digest are recorded and
verified by `benchmarks.mps_forward_audit`. An invalid archive or
unlisted case cannot fall back to regeneration.

The archive was built from `gates_for` with CPU PyTorch 2.14.1 on
macOS. It contains core, stress and long in suite order followed by
three additional QAOA controls (seeds 124 through 126). The controls do
not enter the 19-case geometric mean. The zlib stream starts with ASCII
`FQMPS1` and a zero byte. Each record stores a one-byte case name
length, a little-endian uint32 gate count, and the ASCII name. Each gate
stores two little-endian uint16 wire indices (65535 in the second slot
for one-site operators) and the row-major little-endian complex64 matrix.
The input path is a local benchmark option. It does not freeze other
runners or establish GPU speed or distributed scaling.

### Frozen sharded forward inputs

Use `--frozen-inputs` with fixed cases in `benchmarks.mps_sharded_forward`.
The two larger-cap 512-site precision controls share the operators of the
corresponding smaller-cap cases. The second polar trial seed (303) uses
`fixtures/mps_polar_303.zlib` in the same format as the v1 archive.
Set `POLAR_EXCHANGE_FROZEN=1` with `POLAR_EXCHANGE=1` for the TLE transport
comparison. All ranks agree on the input mode, case and ordered gate digest
before timed work. Frozen rows also record archive and gate digests on each
rank. Keep generated and frozen series separate. Weak scaling uses generated
cases only.

For CPU diagnostics, `--cpu-double-svd` sets `FQ_MPS_CPU_DOUBLE_SVD=1` to
solve complex64 CPU SVDs in complex128 under no-grad and convert the factors
back before validation. This applies to both shard and local solves. It
leaves GPU kernels and accuracy thresholds unchanged. Compare only runs
with the same precision policy.

### Deferred cuTensorNet checks for a sharded forward

For CPU workers on two hosts, use one process per host and the same
rendezvous settings. Select a fresh directory on rank zero. This is
one logical circuit distributed across ranks. The code gathers the final
MPS once for validation after timing, saves that state and its independent
capped reference and records a SHA-256 digest per case. A separate CUDA
process can then compare the saved outputs to NetworkState MPS. It does
not contribute a worker to the CPU process group.

```bash
cases=$(python -c 'from benchmarks.mps_forward_parity import SUITE, STRESS, LONG; print(" ".join(c.name for c in SUITE + STRESS + LONG))')
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
torchrun --nnodes=2 --nproc-per-node=1 --node-rank="$NODE_RANK" \
  --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" \
  -m benchmarks.mps_sharded_forward --device cpu --cases $cases \
  --frozen-inputs --cpu-double-svd --auto-overlap --planned-exchange \
  --reuse-forward-schedule --cycle-rank --weighted --inward --exact-controls \
  --balanced-reference --repeats 5 --validation-sites sites --output sites.json
```

On the validation host use the rank-zero files. Only the second command
requires a visible GPU and cuQuantum. Use an unused output path. The CPU
verification checks the input digest, tensor shapes, full report and
numerical agreement with the saved overlaps. It does not regenerate the
high-precision SVD trajectory. Use only trusted local snapshot files.

```bash
python -m benchmarks.mps_shard_snapshot sites.json sites --verify-only
python -m benchmarks.mps_shard_snapshot sites.json sites parity.json
python -m benchmarks.mps_strong_scaling --cycle-parity parity.json
```

The cycle audit requires all 19 cases in core, stress and long order.
It checks the Gloo or NCCL ranks, topology, per-peer counts, communication
bytes, original inputs, canonicalization and rank-four split counts.
For genuine GPU sharding, run the same cases with `--device cuda`,
`--check-cuquantum --cuq-cycle` and omit `--cpu-double-svd` and
`--validation-sites`. The reference runs on rank zero outside timing.
Only an input-proven diagonal closure selects two-stage GESVD. On
that case `fixed_gesvd` retains the original fixed-cap result even if it
misses the tolerance. All other cases use the original GESVD path.
This audit provides accuracy evidence only. Keep it separate from
fixed-cap direct parity and scaling series.

### Distributed capped parity and precision controls

The standalone `mps_forward_parity --suite precision --frozen-inputs
--check-capped` trial measures two independent 512-site inputs, each with
two caps. Use the same solver eligibility and median ranking as the main
benchmark. Audit a complete single-device trial with
`python -m benchmarks.mps_forward_audit --precision REPORT.json`. A failed
GESVD comparison blocks the speedup even when FlagQuantum independently
matches the capped reference. These cases overlap the long suite and never
enter its pooled geometric mean a second time.

For sharded execution, `--balanced-reference` validates the gathered state
against a high-precision CPU solve outside timing. The small truncated cases
require mpmath. With `--cycle-rank`, the eager no-gradient path can restrict
the first diagonal ring closure to rank four. It verifies the entire centered
SWAP sequence before applying the bound and restores the original cap after
the inverse permutation. Keep site ownership fixed and gate order unchanged.
Communication overlap is supported without spatial buckets.

Add `--planned-exchange` to compute both directions of each gate transfer
and the final QR shapes in advance. Both ranks must use the same input and
settings. The planner propagates the verified rank bound through local and
remote updates before forming the next message. With
`--reuse-forward-schedule`, prebuilt two-qubit matrices are eligible for
shape reuse. Their values stay outside the cache. Each forward rechecks
the ring permutation and diagonality before looking up the schedule. A
change in the proven range forces a new plan. A change in a numerical
parameter alone does not invalidate an otherwise identical topology.

When using `--frozen-inputs` for placement calibration, retain that
flag during replay. Placement plans use the frozen archive and gate
digests recorded by every rank. Compile a fresh plan from the original
frozen calibration report if an older plan used locally generated gate
fingerprints. Plans from generated inputs still use generated gates.

To isolate schedule and report reuse, collect two runs of the same
frozen three-circuit suite with planned exchange, fused reports and
balanced references. Enable `--reuse-forward-schedule`,
`--packed-forward-reports` and `--reuse-forward-reports` together in the
second run. Supply each series in ascending powers of two starting at one
rank. Both must end at the same size (2, 4, 8 or 16 ranks).

```bash
python -m benchmarks.mps_strong_scaling --reuse-diagnostic \
    base1.json base2.json base4.json reuse1.json reuse2.json reuse4.json
```

The audit matches placement, site ownership, frozen inputs and every
validated shard digest between runs. Speedup divides baseline time by
reuse time at the same rank count. Each series uses its own one-rank
time for efficiency. These comparisons are diagnostic only. Use
`--verified-strong` with the full series to check the scaling targets.

Use `python -m benchmarks.mps_strong_scaling --cpu-parity CORE_STRESS.json
LONG.json` to check two frozen CPU reports in the order of SUITE followed
by STRESS in the first file and LONG in the second. The second file is
optional. Use the same modes, topology, and repeat count in both. The
diagnostic checks partitioning, split counts, point-to-point messages,
and agreement at the specified cap. It also shows fidelity relative to
the untruncated reference. CPU parity produces no GPU scaling claims.


### Overlapping independent gates with planned receives

Use `--planned-exchange --overlap --wire-lookahead` on the sharded forward
benchmark. The optional executor flag is `FQ_MPS_WIRE_LOOKAHEAD=1` and
requires fixed ownership, planned exchange and boundary overlap. For each
outstanding boundary result the receiving rank scans at most 32 following
instructions. Any wire touched by a skipped operation is unavailable.
The receiver prepares the first independent local pair or falls back to
the first independent local single-site gate. It retains at most one output
and consumes it in program order. The split uses the future gate's rank
bound even when it lies across a ring-window boundary.

This experimental mode excludes spatial buckets and the benchmark
excludes projection refinement. Exact controlled expansions bypass the
gate exchange. The rank reports contain the original routed instruction
indices prepared by this mode. The audit reconstructs them from previous
wire uses. A nonzero count shows that work was issued while a receive was
pending. It does not establish how much communication latency was hidden.

### Calibrating communication overlap for repeated sharded forwards

Add `--auto-overlap --planned-exchange --frozen-inputs --balanced-reference
--reuse-forward-schedule --repeats 5` to an explicit `--cases` run of
`benchmarks.mps_sharded_forward`. CUDA also requires `--check-cuquantum`.
Use a fixed placement without manual overlap, bucket execution, projection
refinement or fused reports. Single ranks and expanded controls skip tuning.

Each case starts with six independent blocks in the order off, layer, wire,
wire, layer, off. Every block warms up once and records the slowest rank
per iteration. Each rank checks its tensors and truncation records against
the first forward. A challenger must preserve these outputs, lower median
latency by at least 5% in both orders and keep both P90 increases within 5%
of the incumbent. Layer competes with off first, then wire competes with
the winner. A separate off, winner, winner, off replay records the geometric
mean latency ratio in `overlap_selection.latency_ratio`. Values above one
indicate a slowdown. Replay cannot change the decision.

The final timing excludes calibration and paired replay. Each invocation
recalibrates. For repeated workloads divide `calibration_ms` by the measured
milliseconds saved per forward to estimate how many calls recover tuning
cost. Include replay and validation separately for end-to-end accounting.
Use parity checks to audit these reports. Strong scaling requires fixed
settings and rejects calibrated reports.

#### Reusing a calibrated overlap plan

Keep the original JSON from `--auto-overlap`. On the same ordered hosts and
devices, replace that flag with `--overlap-plan calibration.json` and write
to a new output file. Keep the same frozen cases in order, precision,
placement, transport and execution settings. The repetition count can change
and must be at least five. All ranks verify the source file digest before
timing. Replay reports cannot serve as calibration sources.

The original selection stays in `overlap_selection`. A separate deployment
check uses the original paired replay. Both median comparisons must favor
the candidate, their geometric mean latency ratio must be at most 0.95, and
each P90 must stay within 5% of its corresponding control. Otherwise the
run disables overlap. The effective mode is recorded by
`overlap_boundary_work` and `wire_lookahead`. This check uses old observations
and cannot guarantee a speedup on fresh runs.

To verify a saved replay against its original file, call
`benchmarks.mps_overlap_routing.audit_profile_replay(source_bytes, rows, cpu=True)`
with the raw calibration bytes and decoded replay rows. Use `cpu=False` for
CUDA. File parsing, validation and mode selection occur outside measured
forward iterations. Profiled runs remain ineligible for strong scaling claims.

### Inspecting unavailable cuQuantum MPS comparisons

For a frozen suite, pass `--spatial-one-site --frozen-inputs --check-capped`
to `benchmarks.mps_forward_parity` to opt into batched local site updates.
The report records how many one-site gates were packed, the number of
batches, and Triton one-site dispatches. This option changes the recorded
configuration, so retain separate same-device baselines for either setting.

Run `python -m benchmarks.mps_forward_audit --diagnose results.json` to
audit a single frozen report. The output separates agreement with the
independent capped reference from the joint comparison with GESVD.
It also lists solver errors and cases with no eligible timing. This command
returns a failing status if the suite misses its target, including when
any comparison is unavailable. It never substitutes independent correctness
for a paired timing or supplies a performance regression baseline.

### Two-host exact MPS layout trial

Use fresh output directories. From the repository root on both hosts, set
`MASTER_ADDR` to the address of rank zero and `NODE_RANK` to 0 or 1.
Set `GLOO_SOCKET_IFNAME` to the inter-host interface where needed.
Only rank zero writes snapshots.

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m torch.distributed.run --nnodes=2 --nproc-per-node=1 \
  --master-addr="$MASTER_ADDR" --master-port=29410 --node-rank="$NODE_RANK" \
  -m benchmarks.mps_layout_trial layout --repeats 7
```

On a CUDA host with cuQuantum installed, expose one free GPU and run
`python -m benchmarks.mps_layout_reference reference`. Copy the two output
directories to one machine and run
`python -m benchmarks.mps_layout_audit layout reference > audit.json`.
The audit accepts only the two-host CPU configuration. The separate
fixed-cap NetworkState MPS GESVD run supplies accuracy data only.

Each frozen random circuit starts at unit bonds with sufficient capacity for
any exact cut. Both routes use uniform contiguous shards. A restores the
logical order after each gate. B reuses the layout and restores it before
the final sweep. Each ABBA block starts with a fresh schedule and one
warmup. Take the median of the per-iteration maximum rank times, then the
geometric mean of both blocks for each route. Planning, agreement, warmup,
validation gather and snapshots are outside steady-state timing. Planning
reports the mean of the two B block rank maxima for route construction.
Traffic sums one forward per circuit per route, including canonicalization
and excluding descriptors and collectives. This experiment does not certify
GPU scaling, truncated circuits or a production routing default.

### Experimental FlagCX cross-host MPS bridge

Run only in fresh workers with FlagTree 0.7.0 (including its TLE and
FlagCX libraries), CUDA peer access and cuQuantum available on rank zero.
Use two hosts with the same number of visible GPUs per host (2, 4 or 8).
Set `NODE_RANK` to 0 or 1 and `MASTER_ADDR` to the rank-zero host. Use a
new result path. Bound the whole job externally because native FlagCX
calls are outside the NCCL process group watchdog.

```bash
export FLAGCX_USE_HETERO_COMM=1 FLAGCX_MEM_ENABLE=1 FLAGCX_VMM_ENABLE=0
export RECEIVE_STREAM=1 RECEIVE_STREAM_FROZEN=1 MPS_FLAGCX_BRIDGE=1
export RESULT_FILE="$PWD/bridge.json"
timeout -k 15 1200 python -m torch.distributed.run --nnodes=2 \
  --nproc-per-node=8 --node-rank="$NODE_RANK" --master-addr="$MASTER_ADDR" \
  --master-port=29412 -m benchmarks.mps_tle_exchange
```

Audit the rank-zero output on a machine with the project and PyTorch installed.

```bash
python - <<'PY'
import json
from pathlib import Path
from benchmarks.mps_tle_audit import check_flagcx_bridge
print(json.dumps(check_flagcx_bridge(json.loads(Path("bridge.json").read_text())), indent=2))
PY
```

Each frozen 1024-site brickwork input uses depth 10 and bond cap 16.
Seed 302 runs NCCL with overlap, TLE with cross-host NCCL, then TLE
with cross-host FlagCX, then local NCCL with cross-host FlagCX.
Seed 303 reverses that order. Each mode runs
one warmup and 27 timed forwards. The audit uses the slowest worker
per iteration and reports median, nearest-rank P90 and geometric means
of paired median ratios. Keep failures and partial runs out of speedups.

Only the two ranks adjacent to the host boundary join the extra FlagCX
communicator. They exercise 32 bidirectional probe steps before timing.
The trial replaces planned contiguous complex64 payloads up to 64 KiB.
Stream drains are timed. NCCL still handles collectives and validation.
The audit compares the per-rank FlagCX send count, sent bytes, receive
count and received bytes against the ownership data for all 28 passes.
The API counters establish calls at the wrapper boundary only. They do
not identify which underlying network plugin or hardware path FlagCX
used. These diagnostics cannot certify scaling or change the default.

#### Compare TLE writes with both inter-host transports

For the extended comparison set `MPS_FLAGCX_WRITES=1` on **both** hosts
before the launch above. Use a fresh result file and keep the other settings.
The second seed reverses all eight rows of the following schedule.

| Mode | Within each host | Between hosts |
| --- | --- | --- |
| overlap | NCCL | NCCL |
| hybrid | TLE read | NCCL |
| flagcx | TLE read | FlagCX |
| remote_only | NCCL | FlagCX |
| write | TLE write | NCCL |
| write_flagcx | TLE write | FlagCX |
| deferred_flagcx | TLE write with deferred acknowledgement wait | FlagCX |
| deferred | TLE write with deferred acknowledgement wait | NCCL |

Each peer has a separate inbox. A deferred sender waits for acknowledgement
of its previous publication before reusing that inbox. The receiver still
acknowledges every copy. Each forward ends with a timed device synchronization.
The final per-link acknowledgement inspection runs outside the timer after
the 96 probe transfers per local link and after every block. Rank-local
epoch deltas include the warmup. The audit checks them against both directions
of each local cut and keeps the two boundary ranks' FlagCX counters separate.
It rejects incomplete write runs, including a truncated four-mode subset.

In the eight-mode comparison every rank hashes its ordered site IDs, tensor
shapes, dtypes and values after the warmup and each of the 27 timed forwards.
The audit requires every digest to match that rank's portion of the final
gathered state used for the independent accuracy checks. This strict test
can reject numerically equivalent results in different MPS gauges. Digests
are computed outside the timer and add a device-to-host copy between
iterations. Compare modes within the same run. The six- and eight-block
legacy formats cover only final-state validation.

The bridge audit reports the geometric mean of per-seed total-time ratios
in `total` and the ratio of summed times in `pooled_total`. The `paired`
rows compare each seed with overlapped NCCL and isolate the effect of
inter-host FlagCX at a fixed local protocol. Each row lists latency metrics
more than 5% slower than its baseline. These are within-run diagnostics
and do not establish release performance against a certified build.

To run the eight-mode comparison at bond cap 32 set
`MPS_FLAGCX_EXACT=1` alongside `MPS_FLAGCX_WRITES=1` on both hosts.
Pass `exact=True` to `check_flagcx_bridge` for this separate result file.
The same archived depth-ten inputs have at most five CX gates per cut.
All 5115 CX gates can therefore expand without exchanging site tensors.
Each cut carries a single 8192-byte complex64 matrix toward site 512
during final canonicalization. The receiving endpoint may send nothing.
The exact trial checks each output against the ideal state, a capped CPU
reference and an untimed complex128 NetworkState GESVD solve using the
promoted complex64 gate values. This higher-precision reference is for
accuracy only. It is ineligible for the complex64 speed comparison.
Compare transport modes within one cap and reference precision.

Use the same audit command. A speedup above one favors the candidate.
`deferred_combined_speedup` compares the combined path to all NCCL.
`deferred_flagcx_incremental_speedup` holds local deferred writes fixed.
`deferred_vs_push_with_flagcx` holds cross-host FlagCX fixed.
`deferred_interaction_ratio` divides the incremental FlagCX speedup with
deferred writes by its speedup with local NCCL. The p90, worst and total sections use the
same ratios on each block's nearest-rank P90, maximum and sum of the 27
slowest-rank times, respectively. A ratio below one indicates a slowdown
for a direct comparison. Inspect the individual blocks for seed effects.
The sum excludes warmup and does not measure process launch time. These trials use the existing receive stream
and measure transport policies without changing the contraction kernels.

### Fixed-cap QAOA validation

Run the following on one visible GPU with cuQuantum, Triton and PyTorch.
The audit needs PyTorch, NumPy and mpmath on CPU.

```bash
python -m benchmarks.mps_ring_trial results
python -m benchmarks.mps_ring_audit results > audit.json
```

The original stress case is a separate control. The 12 new frozen
circuits pair bond caps 6 and 8 at depth 4, widths 8, 10 and 12, and
seeds 8121 and 8122. Each pair reuses identical complex64 gate bytes.
The CPU audit rebuilds each balanced trajectory at 50 and 90 decimal
digits and checks convergence. It also computes the dense untruncated
state to expose physical truncation error. All output snapshots come
from a validation call before one warmup and seven timed repetitions.
Timings rotate through every method, including ineligible methods.
Only eligible methods enter ratios. Report failures with the run.

Each protocol independently requires its own GESVD anchor, the existing
fidelity and squared norm gates, and the fastest qualifying median of
GESVD, GESVDJ and GESVDP. FlagQuantum always uses the original cap and
zero cutoff. The fixed NetworkState MPS baseline has no extra cutoff.
The absolute diagnostic uses one NetworkState at the same cap with
an absolute SVD cutoff of 1e-5 selected from the earlier control study.
The cycle diagnostic uses cap 4 through the first diagonal closure and
then the original cap, with no extra cutoff. The two diagnostics cannot
replace a failed fixed baseline. Incomplete protocols have no pooled
speedup. A complete geometric mean covers only the new cap pairs.

Time synchronized run_mps and compute_output_state calls. The cycle
diagnostic adds both compute times and excludes intermediate copying,
state handoff and second network setup. Input preparation, reference
evaluation, validation and snapshots are outside all timed calls.

For balanced no-grad complex64 A800 forwards with automatic Jacobi
dispatch, deferred validation of adjacent and routing splits now covers
bond caps 2 through 8. To disable the optimization for an ablation, set both
`FQ_MPS_GROUP_ADJACENT_REPORTS=0` and `FQ_MPS_GROUP_SWAP_REPORTS=0`
after the trial environment is configured. The trial resets inherited
MPS overrides. The optimization preserves split order and falls back
to the original sequence if validation rejects any split.

### Small bond cap regression and double precision

The 28-case grid reuses the frozen random, QAOA and TFIM stress
circuits plus the 10-site sweep with seed 4101. Each gate stream is
held constant at caps 2 through 8. These cases overlap earlier suites
and were used for tuning. Keep their results separate.

Use one visible A800 with PyTorch, Triton and cuQuantum installed.
Run the audits with CPU PyTorch, NumPy and mpmath. Add
`--require-pass` to either audit for a nonzero status on a failed gate.
Inspect the JSON even if this exits nonzero.

```bash
python -m benchmarks.mps_small_bonds results
python -m benchmarks.mps_small_bonds_audit results > audit.json
python -m benchmarks.mps_small_bonds matched --double
python -m benchmarks.mps_small_bonds_audit matched --double > matched.json
```

The complex64 experiment compares the prior grouping policy (caps 6 and
8 only) against automatic grouping in ABBA order. Each block has one
validation call, one warmup and seven samples. Compare geometric means
of the two block medians. Any per-case latency increase above 5% fails.
Caps 6 and 8 are unchanged controls. The audit requires equality of
validation sites and truncation records across all four blocks. The
three cuTensorNet drivers run between the two middle blocks.

The double experiment promotes the same gate values to complex128 on
both backends. It rotates all four methods after validation and warmup,
with seven timed calls each. For standalone local runs, set
`FQ_MPS_AUTO=1` and `FQ_TRITON_MPS_JACOBI_DOUBLE=auto` with no gradients,
complex128 storage and zero cutoff. This mode enables small balanced
Jacobi splits for chains and diagonal endpoint cycles. Other remote
patterns retain the library solver, which can cost more time. The
automatic decision is limited to the current forward call. The explicit
value `1` bypasses the topology check for diagnostics and has produced
an inaccurate result on the random circuit at cap 5. Leave the option
unset to keep the earlier double path. Sharded double dispatch is unchanged.

Each precision uses fixed-cap zero-cutoff NetworkState MPS. A comparison
requires the GESVD anchor and candidate to pass independent capped checks
and the existing parity gates. Select the fastest qualified median.
Missing comparisons preclude a full-suite speedup. Both reports are
diagnostic and carry no historical certification or scaling credit.


### Experimental matching-layer switch

Add `--layer` to the double benchmark to test a library prefix before
enabling Jacobi on static, prebuilt remote circuits. The standalone switch
is `FQ_MPS_DOUBLE_LAYER=1` alongside the double auto settings above.
The first contiguous pair layer must touch each wire exactly once.
The library solver handles that layer. Subsequent eligible splits may
use Triton. This heuristic does not guarantee numerical agreement.
Leave it off for normal usage. The audit accepts whole-run SWAP fallbacks.

Run the additional precision stress set separately. It uses 15 frozen
random inputs at widths 8 through 12 with seed/cap pairs 933/3, 934/5
and 935/7. Both policies are compared with the same capped reference.
Reference disagreement triggers higher decimal precision without changing
the accuracy tolerances. Failed and unresolved cases give a nonzero exit.

```bash
python -m benchmarks.mps_small_bonds layer-results --double --layer
python -m benchmarks.mps_small_bonds_audit layer-results --double
python -m benchmarks.mps_layer_parity extra
python -m benchmarks.mps_layer_parity extra --audit
```

### Double-precision roundoff diagnostic

Use `FQ_TRITON_MPS_JACOBI_DOUBLE=roundoff` only for local balanced
complex128 forward experiments. The policy enables small Jacobi splits
without a matching prefix. For eligible pairs it zeros singular values
at or below 1e-14 times the Frobenius norm before taking square roots.
This can remove small physical components. It preserves the allocated
bond width and counts the squared removed singular values in discarded
weight, including full-width splits. The same rule applies on eligible
single-pair library fallback. It is off by default.

```bash
python -m benchmarks.mps_roundoff roundoff-results
python -m benchmarks.mps_roundoff roundoff-results --audit > roundoff.json
```

The trial uses the independent capped trajectory without suppression
as the numerical target. The first 15 random inputs use escalating
precision, up to 900 and 1100 decimal digits when necessary. The next
28 cases reuse the small-bond grid. NetworkState MPS keeps its normal
zero-cutoff settings for all three drivers. Record absolute timings and
independent accuracy separately. The relative floor disqualifies these
rows from strict speedup and regression certification.

### Zero-cutoff product-site SWAP bounds

Run the same 43 cases separately with structural bounds and no numerical
floor. Both backends use the requested bond cap and zero cutoff.

```bash
python -m benchmarks.mps_roundoff strict --product
python -m benchmarks.mps_roundoff strict --product --audit > strict.json
```

For this experiment set `FQ_MPS_PRODUCT_SWAP_RANK=1` on local balanced
complex128 forwards from a product state with prebuilt one- and two-site
operators. The benchmark also sets `FQ_TRITON_MPS_JACOBI_DOUBLE=1`.
Both settings are experimental and off by default. The forced solver
can lose accuracy on long routing sequences. Inspect failed cases.
The product rule does not change the simple chain or diagonal cycle path.

A wire touched only by single-site gates still factors from its virtual
indices. Its label moves with routing SWAPs. If the left site is such a
product, the reshaped SWAP output has at most as many independent columns
as the right outer bond width. The reverse case bounds the rows by the
left outer width. When both sites factor, the previous middle width is
also an upper bound. The implementation records discarded weight and
commits label changes only on successful grouped splits. The audit replays
label movement independently using logical wire indices. It reports a speed
ratio only with a qualified GESVD anchor and a qualified FlagQuantum run.
A missing comparison prevents a full-suite speedup.

### Precision prefix retry

The optional `flagquantum.simulation.mps.precision_prefix.run_precision_prefix`
accepts a wire count, ordered pairs of wires and static complex matrices,
a cap from 2 to 8, and a target device. Run under `torch.no_grad()`
with mpmath installed. Inputs start in the all-zero state. Local balanced
splits retain the prescribed width with zero numerical cutoff.

The first two contiguous runs of pair gates and preceding single-site
operators use host multiprecision. The host solver diagonalizes the
smaller Gram matrix and measures projected column norms. The remainder
uses the normal complex128 pair path. When the two resulting states
disagree, the retry includes a third run if present, then increases
precision up to 1536 digits. Failure to converge raises an exception.
This check cannot detect shared suffix errors. Compare against the
independent full-trajectory complex SVD reference before drawing
accuracy conclusions.

```bash
python -m benchmarks.mps_precision_prefix random-results --device cpu
python -m benchmarks.mps_precision_prefix random-results --audit
python -m benchmarks.mps_precision_prefix controls --controls --device cpu
python -m benchmarks.mps_precision_prefix controls --controls --audit
```

Use `--device cuda:0` for a CUDA suffix. The sweep inputs contain only
one uninterrupted pair run, so their entire gate sequence runs on the
host. Each measurement includes all retries, conversion, transfer, and
state agreement checks. This is a one-shot precision diagnostic without
a speed certification or a change to the default solver.

### Guarded small-bond MPS forward

Run on a free A800 with cuQuantum, PyTorch, NumPy and mpmath. Choose a
fresh directory for capture. The audit can rebuild very high precision
references on CPU and exits nonzero for incomplete comparisons.

```bash
python -m benchmarks.mps_roundoff guarded --product --guarded
python -m benchmarks.mps_roundoff guarded --product --guarded --audit
```

This opt-in experiment covers one zero-input, static prebuilt complex128
circuit under no-grad with balanced splitting and a bond cap from 2 to 8.
A NumPy shadow evaluation perturbs singular values at a relative Frobenius
scale of 1e-14. Its tensors are discarded. Infidelity above 2.5e-6 or
squared-norm disagreement above 2.5e-5 triggers a high-precision host
prefix followed by a normal suffix. Both return paths have zero numerical
cutoff. The screen can miss errors shared by both trajectories and may
trigger expensive unnecessary retries. The thresholds were developed on
this grid. Keep independent accuracy checks and include all host work in
timings. The audit checks the route across validation, warmup and seven
timed samples. This experiment does not change the default backend.

Add `--framed` to both guarded commands to try a host complex128
recomputation on disagreement. A product pair is expressed in its local
Schmidt bases. For equal-amplitude product preparations followed by
X rotations and diagonal ZZ interactions, the X basis preserves parity
blocks. Exact support components are split separately and sorted together
before applying the cap. The result must pass a second perturbation check.
A disagreement in the parity basis retries the entire original sequence at
increasing precision to avoid errors shared by a double-precision suffix.
Other disagreements retain the existing precision prefix policy. All
retries and device copies are timed. NumPy/BLAS versions can influence
these decisions. This is a hybrid diagnostic, with no guarantee on unseen
circuits and no change to the default forward.

Within a guarded call, the CUDA gate matrices are staged together when
they share a device and complex128 dtype. A Schmidt retry reuses the
initial perturbed trajectory. A parity retry constructs its own trajectory
in the transformed basis. No gate or output is cached between forwards.

After a failed Schmidt retry, try stopping the precision prefix just after
the first gate spanning at least half the chain in the second run of
two-site gates, provided this shortens the run. Keep the original suffix.
The 48- and 96-digit runs must agree after that suffix (infidelity at most
1e-8 and squared-norm difference at most 1e-7). The 96-digit result must
also pass the original screen. Otherwise restart the regular prefix policy.
No intermediate check applies to parity retries. The audit accepts older
reports without checkpoints separately and rejects mixed report formats.

### First failing complex128 MPS prefixes

These diagnostics cover the eight frozen small-bond inputs without a
qualifying GESVD anchor. Rebuild every prefix separately. Replays can
take minutes. Use new capture directories, and run the GPU commands on
a free A800. The two CPU commands that evaluate references require
mpmath. All captures use the original gate order and caps.

```bash
python -m benchmarks.mps_prefix_diagnostics refs --references
python -m benchmarks.mps_prefix_diagnostics capture
python -m benchmarks.mps_prefix_diagnostics flag --flag
python -m benchmarks.mps_prefix_diagnostics capture --audit refs > cu.json
python -m benchmarks.mps_prefix_diagnostics flag --flag --audit refs > fq.json
python -m benchmarks.mps_prefix_restart capture refs > restart.json
```

The first failing index is one-based and requires complete earlier
coverage. Keep missing prefixes separate from numerical failures. The
FlagQuantum diagnostic compares unguarded product-rank dispatch and a
perturbed path that disables the structural product bound and enables
the relative numerical floor. The latter is ineligible for strict
benchmarks. Prefix-specific dispatch can differ from that of a longer
circuit. The CPU restart preserves the supplied tensors, including their
gauge, and replays one gate plus its routing at 50 and 90 decimal digits.
The reference input is rounded to complex128 at restart. This experiment
cannot isolate a unique cause or substitute for timed full forwards.

### Captured complex128 MPS screening

For repeated static wire sequences, construct a plan once on a CUDA
stream and call it on that same stream and thread. The input must be
a single zero-input complex128 circuit with static prebuilt CUDA gates,
at least one two-site gate, and cap 2 through 8. Disable gradients
without enabling inference mode.

```python
from flagquantum.simulation.mps.dual_graph import DualGraph

with torch.no_grad():
    plan = DualGraph(circuit, cap=4, skip_rejected=True)
    state, report = plan(circuit)
    other_state, other_report = plan(updated_circuit)
```

Gate values may change. The ordered wire tuples must stay fixed. A
diagonal cycle optimization is rechecked on reuse. The two captured
trajectories use centered SWAP routing with a zero-cutoff primary and
a discarded perturbed check. All Jacobi results require valid device
reports. Invalid reports or disagreement invoke the existing guarded
forward, which may require NumPy and mpmath. This screen is heuristic.
The graph owns device memory for its lifetime. Returned states have
independent storage. With skip_rejected, an exact gate equality check
after a rejection can bypass graph replay, still computing a fresh
guarded state. Default execution outside DualGraph is unchanged.

```bash
python -m benchmarks.mps_dual_graph trial
python -m benchmarks.mps_dual_graph trial --audit > audit.json
```

Use matching `--skip-rejected` flags for a separate bypass trial. The
audit requires an A800 capture and CPU references, and exits nonzero
for incomplete comparisons. Graph construction is measured separately.
Steady-state timings include input refresh, device checks, output copies
and any retries. The guard baseline uses host screening. cuQuantum uses
cuTensorNet NetworkState MPS with the same frozen inputs and caps.
The audit checks validation snapshots and the decision on every pass.
Build time divided by median savings gives a rough amortization count,
without modeling first-call variance. Do not infer cold-start speed
or general accuracy from repeated-input measurements.

### Resident MPS forwards with changing gate values

Run on an idle A800 with cuQuantum and a fresh output directory.
Use the project root on PYTHONPATH. Run the audit on a CPU host with
mpmath and the project installed.

```bash
python -m benchmarks.mps_mutable_forward mutable
python -m benchmarks.mps_mutable_audit mutable > mutable.json
```

Each of the 43 fixed cases alternates original and complex-conjugated
gates on the same ordered wires. This tests refresh and state ownership
with matched singular values. It does not cover arbitrary parameter
schedules. Inputs are resident on the GPU before timing. Each driver
keeps its own cuTensorNet NetworkState MPS, updates all registered
operators, then calls compute_output_state. Each DualGraph call includes
refresh, checks, any retries and independent output storage. Construction
and CPU snapshot copies are excluded. One warmup per input precedes
seven timed repetitions in rotating order. Every output is checked.

The second reference conjugates the independent capped trajectory,
preserving its singular subspace convention. The audit requires distinct
target states, rejects missing or reordered samples and withholds the
geometric mean if any strict comparison fails. It exits nonzero without
a complete 1.5x result. This is a diagnostic set with related inputs.

For separate tuning, DualGraph accepts retry_interval (default 1).
After two consecutive rejected probes, an interval of 11 sends the next
ten calls through the guarded engine before probing again. The next
successful probe clears the rejection count. A larger interval can delay
recovery when a parameter change restores the fast path. The resident
cuQuantum comparison above keeps the interval at 1.

For an explicit prefix check add `--early-check` to **both** mutable
commands. In code use `DualGraph(circuit, cap, early_check=True)`.
Routes with at least 128 two-site splits pause after the first whole
gate reaching 64 splits, provided at least 32 remain. A failed prefix
immediately invokes the same guarded forward. Otherwise the suffix
continues from the strict prefix and computes the complete perturbed
trajectory. The graph for this work is constructed on the first
successful prefix, which can occur after a parameter update. Rejected
prefixes count only invalid splits actually visited. The prefix adds
one device synchronization. The default remains a single graph.

Construction time in this mode covers the initial capture only.
For a short job add the measured build and all calls including warmups,
which can contain the first suffix capture. The audit validates the
checkpoint position and the transition out of the pending state.

### Precision handoff inside a remote gate

The opt-in `--routed` flag on both mutable commands tests an additional
retry in the framed guard. It can be combined with `--early-check`.
Use `run_guarded_mps(circuit, cap, framed=True, routed=True)` or
`DualGraph(circuit, cap, routed=True)` for a prebuilt zero-input
complex128 circuit under no_grad. The default stays disabled.

After a failed Schmidt-frame candidate, try a high-precision prefix
ending inside a remote gate spanning at least half the chain. For the
existing early crossing, hand off after routing the left endpoint.
For a terminal crossing at the second layer boundary, hand off just
after the central gate. Remaining SWAPs execute in complex128, with
the original wire order restored before the next gate. The two prefix
precisions (48 and 96 decimal digits) must agree on the final state.
The result must also pass the original shadow check. A failed check
continues through the existing retry sequence. This can add latency
when the extra attempt fails.

A successful guard report uses route_cut equal to left or center.
For these reports prefix and checkpoint identify the one-based
instruction containing the handoff. Other reports retain the previous
whole-instruction convention. The mutable audit checks the declared
policy, location and both acceptance conditions.

### Auditing periodic graph probes and total forward cost

Use the same positive retry interval on capture and audit. An interval
greater than one disables the separate unchanged-input bypass in the
benchmark, so a repeated parameter set cannot postpone a scheduled
probe. The default interval is one. The runtime API retains both options.

```bash
python -m benchmarks.mps_mutable_forward periodic --routed --early-check --retry-interval 11
python -m benchmarks.mps_mutable_audit periodic --routed --early-check --retry-interval 11 > periodic.json
```

The audit reconstructs consecutive failures and skipped probes across
both variants in actual invocation order. It checks exact agreement with
a fresh guard output on each skipped or rejected probe. Rows include
each decision and the steady-state median. Jobs include every timed
call, including warmups and delayed capture, with and without initial
setup. A job ratio requires one common eligible cuQuantum driver for
both variants. Each driver is charged only its own setup. The internal
guard ratios are diagnostics, separate from a certified historical
regression baseline. Outputs with incomplete strict coverage retain the
missing cases and do not report a full geometric mean.

### Alternate preparations for missing reference cases

```bash
python -m benchmarks.mps_frame_diagnostic frame
python -m benchmarks.mps_frame_audit frame > frame.json
```

This separate accuracy experiment covers the eight configurations with
missing GESVD anchors in the P126 resident trial. It assumes the zero
input. For random circuits the first disjoint pairs use local Schmidt
bases and the next rotation layer restores the frames. For QAOA the
parity basis adds a final Hadamard layer. The cycle drivers instead
use the original gates with a rank-four bound on the first diagonal
cycle and a second NetworkState for the remaining gates. The audit checks
the untruncated transformed state against the original dense state and
measures each capped result against the original capped reference.
These alternate preparations do not enter the fixed-input speed score.

### Accuracy of staged MPS prefixes

Run on one CUDA device with cuTensorNet, then audit on CPU with mpmath.
Use a fresh output directory. The high precision reference can take a long time.

```bash
python -m benchmarks.mps_product_stages trial
python -m benchmarks.mps_product_stages_audit trial > results.json
```

The 15 frozen random circuits and their conjugates use complex128 arithmetic
on the original stored gate values. The original and Schmidt preparations
use zero cutoff. Explicit SWAPs route early gates until a bond can reach
the requested cap. At each increase of the global bound, a new NetworkState
continues from the previous MPS. The floor control keeps native routing and
uses an absolute cutoff of 1e-14. Inspect driver errors alongside overlaps
and squared norms. These are alternative accuracy diagnostics only. They
do not contribute timings or replace the fixed protocol.

### High precision parity retry

The experimental framed guard can request a full high precision forward
when two double precision screens disagree. On a product input with equal
amplitudes on each site, X rotations and diagonal ZZ interactions preserve
parity in the local Hadamard basis. For that exact gate pattern the full
retry transforms the original gates inside each mpmath context. It splits
disconnected matrix blocks, ranks their singular values together and
returns the state in the original physical basis. There is no numerical
rank floor. Prefix-only retries and general gates keep the original path.

The fast retry requires agreement of independent 48 and 96 decimal digit
trajectories. A nonzero boundary tie within the square root of the context
epsilon relative to the retained singular value restarts in the original
basis, as does disagreement. If that path still fails to converge, report
the failure. Record how often a trial actually requests the full retry.
A speedup of the retry alone cannot establish a speedup of graph replay.

### CUDA graph sensitivity to common rounding errors

The second, discarded trajectory multiplies the packed gate buffer by
a unit complex phase on every replay. Exact contraction changes only by
an overall phase. The normalized absolute overlap is invariant to this
change, while floating point rounding can differ even when both solvers
retain every singular value. This diagnostic can still miss common errors.
Validate the returned states against independent capped references and
charge all rejected probes and retries to the forward time. The tests in
`test_mps_dual_graph.py` include sensitive QAOA cases with cap three.

### Symmetric small-bond graph replay

For bond caps 2 through 4, DualGraph checks whether the first gates
prepare each wire once with equal nonzero amplitudes and the remaining
gates are X-symmetric single-site gates or diagonals of the form
(a, b, b, a). Eligible plans run both trajectories in the Hadamard
basis and restore the physical basis on the returned sites. On every
replay the device checks the new operands for exact symmetry and checks
that transformed values are finite. If either check fails it uses the
original gates and identity restoration for that replay. Plans that
start outside this class remain in the original basis.

This change can reduce rounding-induced retries. It does not resolve
nonunique truncation at a tied singular value. Audit every saved
output against the independent same-cap reference, including replays
that pass the trajectory check. See test_mps_graph_parity.py for a
plan that leaves and reenters the symmetric class.

### Timed controls for the eight missing resident comparisons

Use a new directory on a single idle GPU. The controls run the eight
configurations listed in mps_frame_diagnostic.CASES, each with both
operand sets. Run the audit on a host with the reference dependencies.

```bash
python -m benchmarks.mps_mutable_forward controls --controls --early-check --routed --retry-interval 11
python -m benchmarks.mps_mutable_audit controls --controls --early-check --routed --retry-interval 11
```

For the four random circuits the three NetworkState drivers use an
absolute cutoff of 1e-14. For the four QAOA circuits both input variants
must prove a rank-four bound at the same diagonal cycle closure. The
resident prefix uses cap four. Each call refreshes that prefix and pays
for cloning its state, registering a fresh suffix at the requested cap,
computing and cloning the result, and releasing the suffix. The QAOA
cutoff remains zero. Input preparation, prefix eligibility and snapshot
transfers are outside the timer. The graph and guard follow the standard
resident protocol. These controls change the baseline execution policy.
The audit checks the per-case protocol against both input sequences,
reports control_speedup separately, leaves strict_speedup unset and
disallows release scoring. Keep the fixed protocol results visible.

### Optional native retry for small resident MPS plans

Build the CPU helper from the project root with C++17 and GMP development
headers. Use only a trusted local build. No library is loaded by default.

```bash
c++ -std=c++17 -O3 -fPIC -shared flagquantum/simulation/mps/native_prefix.cpp -lgmp -o prefix.so
FQ_TEST_NATIVE_PREFIX="$PWD/prefix.so" python -m pytest -q tests/unit/test_mps_native_prefix.py
python -m benchmarks.mps_mutable_forward trial --controls --native-library "$PWD/prefix.so" --early-check --routed --retry-interval 11
python -m benchmarks.mps_mutable_audit trial --controls --native --early-check --routed --retry-interval 11
```

For the original fixed-cap comparison omit --controls from both commands
and use a new folder. NativePrefixGraph takes the same arguments as
DualGraph plus library, and requires routed=True. It saves only the gate
index and route position of a successful ordinary precision retry. A
later rejection can try that cut on new operands. Ordered product
preparations and a disjoint first matching allow complex128 Schmidt
frames. Both high-precision trajectories share these frames and the
complex128 suffix, so agreement cannot prove accuracy. The CPU helper
uses GMP with 176 and 336 requested bits and one-sided complex Jacobi
rotations. The convergence tolerance controls rotations. No singular
value threshold is applied to the returned factors.

A missed hint, unsupported preparation, failure to converge, disagreement
between precisions or failed sensitivity check returns to the regular
guard. All attempts, host transfers and restoring the result to the GPU
are timed. The ordinary guard can also use CPU precision retries. The audit verifies
the previously established cut, compares the new result with the ordinary
guard within tolerance and checks each output against the independent
capped reference. Ordinary retries still require identical tensors.

### Checking small Jacobi tails with both graph trajectories

Add `--screen-tails` to both resident commands to opt in. This switch
is independent of `--controls` and `--native-library`. In Python pass
`screen_tails=True` to DualGraph or NativePrefixGraph. Existing callers
retain the original local rejection rule.

On the strict complex128 leg only, a split rejected solely by the local
gap check can report status 2. It must have a positive gap, and both
the square of the smallest kept singular value and total discarded
weight must be at most 1e-12 times the input squared Frobenius norm.
The Triton kernel still checks convergence and recovered energy. The
factors and discarded weights are unchanged. Status 2 permits continuing
the graph, including a lazy suffix. It is never sufficient to return
the state. Every shadow split must pass the ordinary check. The final
comparison requires normalized infidelity at most 2.5e-6 and absolute
squared norm difference at most 2.5e-5. Failure invokes the usual guard.

GraphReport.screened counts provisional splits for a completed dual
probe. An early abort or skipped probe reports zero. The audit checks
the protocol, count bounds and final decision, then checks saved states
against independent capped references. The two trajectories can share
errors. Keep validation and fallback costs in any performance comparison.

### Preview a provisional suffix before graph capture

For the optional NativePrefixGraph path add `--preview-suffix` to both
resident commands, together with `--screen-tails --early-check --routed`.
Keep `--native-library` on the capture command and `--native` on the
audit command. The Python option is `preview_suffix=True`. It defaults
to false and needs the trusted GMP build described above.

Only a provisional, otherwise valid prefix can trigger this check. It
requires a remote precision cut and a pending suffix, without parity
or cycle-specific rank plans. First compare the prefix against a perturbed
host simulation. If the absolute fidelity error is at most 1e-8 and the
squared norm difference is at most 1e-7, proceed directly to the graph.
Otherwise a CPU simulation continues the current
GPU prefix with complex128 balanced splits and compares its final state
against a perturbed host simulation from the original gates. Neither
simulation is returned. Disagreement may trigger a fresh two-precision
native retry at the same crossing chosen by the ordinary guard. Only
a converged retry passing the full sensitivity check can defer capture.
An unsupported or unsuccessful preview continues with the normal graph
path. Subsequent probes still refresh operands and can capture the suffix
when the input changes.

The graph report's disagreement values on this early exit describe the
preview. The separate native report describes the returned state. Audit
the preview decision, cut, retry sequence and final state independently.
Include host copies, simulation, both native trajectories and failed
attempts in timed calls. Measure total job time as well as steady latency.

### Four-driver resident comparison and regression checks

Add `--gesvdr` to both resident commands to include randomized SVD at
the installed cuQuantum defaults. The standard driver set remains
`gesvd`, `gesvdj`, `gesvdp`. Four-driver runs rotate six methods through
every execution position for each input, refreshing all operands on
each call. Audit rejects a missing build, a missing pass, or a different
driver schedule. Keep the protocol constant when comparing timings.

```bash
python -m benchmarks.mps_mutable_forward run4 --gesvdr --routed --early-check --retry-interval 11 --native-library "$PWD/prefix.so" --screen-tails --preview-suffix
python -m benchmarks.mps_mutable_audit run4 --gesvdr --routed --early-check --retry-interval 11 --native --screen-tails --preview-suffix > run4.json
python -m benchmarks.mps_mutable_regression baseline4 run4 > regression.json
```

The primary score still requires the fixed gesvd anchor. Four-driver
reports also contain a separate `direct` diagnostic. First select the
fastest driver meeting the independent capped fidelity and norm
thresholds on every call, including warmup. For a job, use a single
driver passing both inputs and include setup and all calls. Then check
the returned graph states against the same reference and directly
against that driver, including differences in fidelity to the dense
state. A missing eligible driver yields a null best driver. Disagreement
with the fastest eligible driver yields a null speedup. Neither case
can be filled by a slower driver. The diagnostic never replaces the
primary score.

The regression command takes two complete raw fixed capture directories
from the same device and software environment. It reads each graph policy
from its snapshots and independently replays the audit, sharing converged
references by case and gate digest. It rejects alternative controls, mixed
driver sets and reused snapshots. It reports per-input median latency and
per-job total latency ratios (candidate divided by baseline), including
unscored cases. Exit status is nonzero for any execution or accuracy
failure, missing strict comparison, ratio above 1.05 or candidate strict
geometric mean below 1.5. In four-driver mode direct alignment must
also hold throughout and its full steady mean must reach 1.5. A subset mean is descriptive only. This check
cannot certify the provenance or cache state of a baseline.

### Overlap the two captured trajectories

Set `overlap_probe=True` on DualGraph or NativePrefixGraph, or add
`--overlap-probe` to both resident capture and audit. It defaults to
false. The regression tool infers this option separately for each run.
After refreshing the active basis, the graph forks a side stream for
the perturbed check. It joins before contracting the two states and
reading status flags. Both trajectories still run, with the same split
checks, tolerances and fallback. The overlap contraction groups the
physical components into two matrix products per site per inner product.
Its summation order may change numerical decisions near a threshold.
Check the final states against independent references. Replay speed and
peak allocator use can vary with device scheduling and concurrent work.
This option only affects the GPU graph. The serial CPU retry still
dominates some unstable inputs.

### Parallel native retry

For a trusted build of native_prefix.cpp add `--parallel-retry` to
both resident commands with native retries enabled. The corresponding
NativePrefixGraph argument is `parallel_retry=True`. This CPU option is
independent of `overlap_probe` and defaults to false. On each native
attempt the two precision solves can run concurrently with the host
sensitivity trajectory. A precomputed sensitivity state needs only one
additional worker. The workers use CPU operands and per-call GMP
buffers. The caller waits for both results before checking agreement.
Neither precision path nor the final guard is skipped. Include worker
creation and joins in the measurement. Keep BLAS threads bounded and
account for up to two extra CPU workers per active plan, especially
on shared hosts.

The capture helper reuses a side stream on each host thread and CUDA
device. This limits stream-specific workspace growth across plans.
When reporting memory, separate the process and stream warmup cost,
active per-plan allocation and memory still allocated after plan
destruction. Report the process workspace configuration with the
results and hold it fixed in any cuQuantum comparison.

### Wide resident brickwork suite

Add `--wide` to both four-driver resident commands. Keep `--gesvdr`
and omit `--controls`. This separate cohort uses complete layer prefixes
of the frozen brickwork archive. The bond cap is 8 for widths 24, 32,
48 and 64 at depths 5 and 8, and for width 512 at depth 5. The width
512 run is still a single-device circuit. It does not measure scaling.

The audit recomputes a converged arbitrary-precision capped state using
the generic two-site implementation and an independent untruncated MPS
by explicit CX expansion. It contracts overlaps directly. It never
materializes a wide statevector. Depth 5 fits the cap and must also
pass unit norm and ideal fidelity checks. At depth 8 report fidelity
to the untruncated state separately from error against the same-cap
reference. Compare regressions only within the same cohort.

Use `--group-bonds` on both capture and audit to batch independent
splits within one circuit. This opt-in mode groups consecutive, disjoint
forward nearest-neighbor gates with matching site shapes. It respects
the prefix and closure boundaries and retains one report per split.
A group uses batched contractions and a single Triton Jacobi grid.
The flag does not enable parallelism across GPUs.

```bash
python -m benchmarks.mps_mutable_forward grouped --wide --gesvdr --group-bonds --overlap-probe --parallel-retry --routed --early-check --retry-interval 11 --native-library "$PWD/prefix.so" --screen-tails --preview-suffix
python -m benchmarks.mps_mutable_audit grouped --wide --gesvdr --group-bonds --overlap-probe --parallel-retry --routed --early-check --retry-interval 11 --native --screen-tails --preview-suffix > grouped.json
# Capture wide with the same flags except --group-bonds.
python -m benchmarks.mps_mutable_regression wide grouped > wide-regression.json
```

For the separate cap-16 resident cohort, replace `--wide` with `--cap16`
on both commands and use fresh capture directories. Keep all four
drivers. Rebuild the optional GMP library before running this cohort.
The 24- and 32-site circuits use depths 8 and 9. Depth 8 must pass the
untruncated check as well. Depth 9 tests truncation. Compare only
captures from the same cohort.

The complex128 graph accepts caps 2 through 8 and 16. Larger tiles up
to 32 by 32 are enabled only for routed splits with per-bond device
reports and a retained rank up to 16. The eager solver policy is unchanged.

Use `--shared-jacobi` on capture and audit to reuse the complex128
Jacobi binary across transpose orientations, ranks, and both trajectories
with the same tile and sweep count. Each split still has its own device
report. This option is independent of `--group-bonds`. The default
keeps the statically specialized kernels.

For compilation-sensitive comparisons use a fresh process and an empty
Triton cache for each mode. Include build time and the first calls, since
a deferred suffix may compile during replay. Check steady latency separately.
For example, with an already built native library on an idle A800:

```bash
flags=(--cap16 --gesvdr --group-bonds --overlap-probe --parallel-retry --routed --early-check --retry-interval 11 --native-library "$PWD/prefix.so" --screen-tails --preview-suffix)
mkdir static-cache shared-cache
TRITON_CACHE_DIR="$PWD/static-cache" python -m benchmarks.mps_mutable_forward static "${flags[@]}"
TRITON_CACHE_DIR="$PWD/shared-cache" python -m benchmarks.mps_mutable_forward shared "${flags[@]}" --shared-jacobi
python -m benchmarks.mps_mutable_regression static shared > shared-regression.json
```

For cold starts, add `--parallel-compile` together with
`--shared-jacobi` on both capture and audit. Before any CUDA graph
capture, the planner traces both sets of bond dimensions on the host.
It accounts for SWAP routing, product labels and cycle rank limits.
Disjoint gates can share a grid without changing the shape set. The
warmup compiles one kernel per distinct tile, with up to six threads
for the supported caps. The ordinary launch still checks its cache.

The option is off by default. A single tile needs no thread pool.
The plan may compile tiles from a suffix that the prefix check later
rejects. Reserve CPU capacity when using this on multiple ranks.
Include planning and compilation in the build timer. For an A/B test
use the flags above and `--shared-jacobi` in both arms. Enable
`--parallel-compile` only in the second arm, with a separate empty
Triton cache for each process.
