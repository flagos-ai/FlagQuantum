"""Lazy registry for reproducible benchmark runners."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from importlib import import_module

RunnerMain = Callable[[], int]


@dataclass(frozen=True)
class RunnerSpec:
    """Discoverable benchmark metadata without importing the implementation."""

    name: str
    module: str
    attribute: str
    category: str
    summary: str
    hardware: str
    example: str


_RUNNERS: dict[str, RunnerSpec] = {
    "ftqc_mixed_reference": RunnerSpec(
        name="ftqc_mixed_reference",
        module="flagquantum.benchmarking.ftqc_mixed_reference",
        attribute="main",
        category="simulation",
        summary="Observe one approved exact CPU Clifford+T study point.",
        hardware="CPU; core Torch only; n=4/8; external RSS watchdog for collection",
        example="flagquantum-benchmark run ftqc_mixed_reference --n 4 --t 2 --mode mps --json-output results/mixed.json",
    ),
    "ftqc_exact_reference": RunnerSpec(
        name="ftqc_exact_reference",
        module="flagquantum.benchmarking.ftqc_exact_reference",
        attribute="main",
        category="simulation",
        summary="Observe fixed H-T-H construction, planning and execution phases.",
        hardware="CPU; core Torch only; one unencoded qubit",
        example=(
            "flagquantum-benchmark run ftqc_exact_reference "
            "--json-output results/ftqc-exact-reference.json"
        ),
    ),
    "qec_memory_sampling": RunnerSpec(
        name="qec_memory_sampling",
        module="flagquantum.benchmarking.qec_memory_sampling",
        attribute="main",
        category="qec",
        summary="Observe compiled Surface memory sampling phases and local memory.",
        hardware="CPU; Stim/PyMatching extras required; process RSS available on Unix",
        example=(
            "flagquantum-benchmark run qec_memory_sampling --shots 128 "
            "--batch-size 32 --json-output results/qec-memory-sampling.json"
        ),
    ),
    "batched_statevector_memory": RunnerSpec(
        name="batched_statevector_memory",
        module="flagquantum.benchmarking.batched_statevector_memory",
        attribute="main",
        category="interop",
        summary="Compare CPU batch time and fresh-process peak RSS.",
        hardware="Unix CPU; Qiskit, Cirq, and PennyLane optional dependencies required",
        example=(
            "flagquantum-benchmark run batched_statevector_memory "
            "--n-wires 18 --batch-sizes 32 --threads 1 "
            "--json-output artifacts/benchmarks/comparison/batched-memory.json"
        ),
    ),
    "batched_statevector_corpus": RunnerSpec(
        name="batched_statevector_corpus",
        module="flagquantum.benchmarking.batched_statevector_corpus",
        attribute="main",
        category="interop",
        summary="Compare independent-parameter CPU statevector batch throughput.",
        hardware="CPU; Qiskit, Cirq, and PennyLane optional dependencies required",
        example=(
            "flagquantum-benchmark run batched_statevector_corpus "
            "--n-wires 10 14 18 --batch-sizes 1 8 32 --threads 1 "
            "--json-output artifacts/benchmarks/comparison/batched.json"
        ),
    ),
    "environment_probe": RunnerSpec(
        name="environment_probe",
        module="flagquantum.benchmarking.environment_probe",
        attribute="main",
        category="environment",
        summary="Record the runtime, package, CPU, and accelerator environment.",
        hardware="CPU; GPU optional",
        example=(
            "flagquantum-benchmark run environment_probe "
            "--json-output results/environment.json"
        ),
    ),
    "dynamic_unified_run": RunnerSpec(
        name="dynamic_unified_run",
        module="flagquantum.benchmarking.dynamic_unified_run",
        attribute="main",
        category="runtime",
        summary="Measure stable local DynamicCircuit planning and execution overhead.",
        hardware="CPU only",
        example=(
            "flagquantum-benchmark run dynamic_unified_run "
            "--batched-shots 4096 --trajectory-shots 64 --iterations 9 "
            "--json-output results/dynamic-unified-run.json"
        ),
    ),
    "dynamic_remote_preflight": RunnerSpec(
        name="dynamic_remote_preflight",
        module="flagquantum.benchmarking.dynamic_remote_preflight",
        attribute="main",
        category="runtime",
        summary="Measure remote DynamicCircuit preflight and static classification.",
        hardware="CPU only",
        example=(
            "flagquantum-benchmark run dynamic_remote_preflight "
            "--feedback-pairs 1 16 128 --iterations 101 "
            "--json-output results/dynamic-remote-preflight.json"
        ),
    ),
    "dynamic_terminal_measurement": RunnerSpec(
        name="dynamic_terminal_measurement",
        module="flagquantum.benchmarking.dynamic_terminal_measurement",
        attribute="main",
        category="runtime",
        summary="Measure terminal-measurement normalization and counts projection.",
        hardware="CPU only",
        example=(
            "flagquantum-benchmark run dynamic_terminal_measurement "
            "--widths 2 32 128 --count-entries 64 --iterations 101 "
            "--json-output results/dynamic-terminal-measurement.json"
        ),
    ),
    "statevector_local": RunnerSpec(
        name="statevector_local",
        module="flagquantum.benchmarking.statevector_local",
        attribute="main",
        category="statevector",
        summary="Measure local statevector execution on CPU or one GPU.",
        hardware="CPU or one GPU",
        example=(
            "flagquantum-benchmark run statevector_local --device cpu "
            "--n-wires 12 --batch-size 4 --layers 2 --warmup 3 "
            "--iterations 10 --json-output results/statevector.json"
        ),
    ),
    "statevector_cpu_paths": RunnerSpec(
        name="statevector_cpu_paths",
        module="flagquantum.benchmarking.statevector_cpu_paths",
        attribute="main",
        category="statevector",
        summary="Measure each CPU statevector fast path separately on one host.",
        hardware="CPU only",
        example=(
            "flagquantum-benchmark run statevector_cpu_paths "
            "--n-wires 20 --layers 8 --warmup 2 --iterations 5 "
            "--json-output results/cpu-paths.json"
        ),
    ),
    "simulator_compare": RunnerSpec(
        name="simulator_compare",
        module="flagquantum.benchmarking.simulator_compare",
        attribute="main",
        category="interop",
        summary="Compare exact statevector execution across simulator engines.",
        hardware="CPU; Qiskit optional dependency required",
        example=(
            "flagquantum-benchmark run simulator_compare --n-wires 10 14 18 22 24 "
            "--layers 2 --threads 1 --warmup 3 --iterations 9 "
            "--calls-per-sample 5 "
            "--json-output artifacts/benchmarks/comparison/simulators.json"
        ),
    ),
    "simulator_compare_cirq": RunnerSpec(
        name="simulator_compare_cirq",
        module="flagquantum.benchmarking.external_simulator_compare",
        attribute="cirq_main",
        category="interop",
        summary="Measure Cirq Simulator on the shared exact-statevector workload.",
        hardware="CPU; Cirq optional dependency required",
        example=(
            "flagquantum-benchmark run simulator_compare_cirq "
            "--n-wires 10 14 18 22 24 --layers 2 --threads 1 "
            "--json-output artifacts/benchmarks/comparison/cirq.json"
        ),
    ),
    "simulator_compare_pennylane": RunnerSpec(
        name="simulator_compare_pennylane",
        module="flagquantum.benchmarking.external_simulator_compare",
        attribute="pennylane_main",
        category="interop",
        summary="Measure PennyLane Lightning on the shared statevector workload.",
        hardware="CPU; PennyLane optional dependency required",
        example=(
            "flagquantum-benchmark run simulator_compare_pennylane "
            "--n-wires 10 14 18 22 24 --layers 2 --threads 1 "
            "--json-output artifacts/benchmarks/comparison/pennylane.json"
        ),
    ),
    "simulator_comparison_report": RunnerSpec(
        name="simulator_comparison_report",
        module="flagquantum.benchmarking.simulator_comparison_report",
        attribute="main",
        category="interop",
        summary="Generate validated JSON and Markdown simulator comparisons.",
        hardware="No simulator execution required",
        example=(
            "flagquantum-benchmark run simulator_comparison_report "
            "artifacts/benchmarks/comparison/*.json "
            "--json-output comparison.json --markdown-output comparison.md"
        ),
    ),
    "simulator_workload_corpus": RunnerSpec(
        name="simulator_workload_corpus",
        module="flagquantum.benchmarking.simulator_workload_corpus",
        attribute="main",
        category="interop",
        summary="Measure a feature-labelled workload corpus across simulators.",
        hardware="CPU; Qiskit, Cirq, and PennyLane optional dependencies required",
        example=(
            "flagquantum-benchmark run simulator_workload_corpus "
            "--n-wires 10 14 18 22 --threads 1 --warmup 1 --iterations 5 "
            "--json-output artifacts/benchmarks/comparison/workload-corpus.json"
        ),
    ),
    "socket_local_throughput": RunnerSpec(
        name="socket_local_throughput",
        module="flagquantum.benchmarking.socket_local_throughput",
        attribute="main",
        category="statevector",
        summary="Measure independent-simulation throughput on one pinned CPU socket.",
        hardware="Linux CPU with an explicitly supplied physical socket CPU list",
        example=(
            "flagquantum-benchmark run socket_local_throughput "
            "--workloads random_clifford_statevector local_brickwork_statevector "
            "--n-wires 22 --engines flagquantum_native qiskit_aer "
            "pennylane_lightning_qubit --cpu-list 0-31 "
            "--workers 1 2 4 8 --total-tasks 32 --warmup 1 "
            "--json-output results/socket-throughput.json"
        ),
    ),
    "differentiable_simulator_corpus": RunnerSpec(
        name="differentiable_simulator_corpus",
        module="flagquantum.benchmarking.differentiable_simulator_corpus",
        attribute="main",
        category="interop",
        summary="Compare matched backprop or adjoint gradients across simulators.",
        hardware="CPU; PennyLane optional dependency required",
        example=(
            "flagquantum-benchmark run differentiable_simulator_corpus "
            "--n-wires 10 14 18 22 --layers 1 --threads 1 --warmup 1 "
            "--iterations 5 --json-output "
            "artifacts/benchmarks/comparison/differentiable-corpus.json"
        ),
    ),
    "numa_memory_traffic": RunnerSpec(
        name="numa_memory_traffic",
        module="flagquantum.benchmarking.numa_memory_traffic",
        attribute="main",
        category="statevector",
        summary="Measure adjoint latency and Intel DRAM traffic across NUMA policies.",
        hardware="Linux x86-64 with Intel uncore IMC CAS performance counters",
        example=(
            "flagquantum-benchmark run numa_memory_traffic "
            "--n-wires 22 --threads 64 --cpu-list 0-63 "
            "--nodes 0,1 --socket-cpus 0,32 --calls 7 "
            "--json-output results/numa-memory-traffic.json"
        ),
    ),
    "cpu_performance_gate": RunnerSpec(
        name="cpu_performance_gate",
        module="flagquantum.benchmarking.cpu_performance_gate",
        attribute="main",
        category="statevector",
        summary="Gate CPU corpus regressions on a matching measurement profile.",
        hardware="No execution; compares two CPU corpus artifacts",
        example=(
            "flagquantum-benchmark run cpu_performance_gate BASELINE.json "
            "CURRENT.json --json-output gate.json"
        ),
    ),
    "statevector_weak_scaling": RunnerSpec(
        name="statevector_weak_scaling",
        module="flagquantum.benchmarking.statevector_weak_scaling",
        attribute="main",
        category="statevector",
        summary="Aggregate audited weak-scaling result payloads.",
        hardware="No accelerator required for report generation",
        example=(
            "flagquantum-benchmark run statevector_weak_scaling INPUT... "
            "--json-output results/weak.json"
        ),
    ),
    "statevector_strong_scaling": RunnerSpec(
        name="statevector_strong_scaling",
        module="flagquantum.benchmarking.statevector_strong_scaling",
        attribute="main",
        category="statevector",
        summary="Aggregate audited strong-scaling result payloads.",
        hardware="No accelerator required for report generation",
        example=(
            "flagquantum-benchmark run statevector_strong_scaling INPUT... "
            "--json-output results/strong.json"
        ),
    ),
    "statevector_training_scaling": RunnerSpec(
        name="statevector_training_scaling",
        module="flagquantum.benchmarking.statevector_training_scaling",
        attribute="main",
        category="statevector",
        summary="Aggregate distributed statevector training results.",
        hardware="No accelerator required for report generation",
        example=(
            "flagquantum-benchmark run statevector_training_scaling INPUT... "
            "--json-output results/training.json"
        ),
    ),
}


def register(
    name: str,
    module: str,
    attribute: str = "main",
    *,
    category: str = "extension",
    summary: str = "Third-party benchmark runner.",
    hardware: str = "Runner-defined",
    example: str = "",
) -> None:
    """Register a runner exactly once; duplicate names are rejected."""
    if not name or not module or not attribute:
        raise ValueError("runner registration requires name, module, and attribute")
    if re.fullmatch(r"[a-z][a-z0-9]*(?:_[a-z0-9]+)*", name) is None:
        raise ValueError("runner name must use lowercase snake_case")
    if name in _RUNNERS:
        raise ValueError(f"benchmark runner already registered: {name}")
    _RUNNERS[name] = RunnerSpec(
        name=name,
        module=module,
        attribute=attribute,
        category=category,
        summary=summary,
        hardware=hardware,
        example=example,
    )


def names() -> tuple[str, ...]:
    return tuple(sorted(_RUNNERS))


def specs() -> tuple[RunnerSpec, ...]:
    return tuple(_RUNNERS[name] for name in names())


def describe(name: str) -> RunnerSpec:
    try:
        return _RUNNERS[name]
    except KeyError as exc:
        raise KeyError(f"unknown benchmark runner: {name}") from exc


def resolve(name: str) -> RunnerMain:
    runner = describe(name)
    entrypoint = getattr(import_module(runner.module), runner.attribute)
    if not callable(entrypoint):
        raise TypeError(f"benchmark runner {name!r} entrypoint must be callable")

    def run() -> int:
        exit_code = entrypoint()
        if not isinstance(exit_code, int):
            raise TypeError(
                f"benchmark runner {name!r} must return an integer exit code"
            )
        return exit_code

    return run


__all__ = ["RunnerSpec", "describe", "names", "register", "resolve", "specs"]
