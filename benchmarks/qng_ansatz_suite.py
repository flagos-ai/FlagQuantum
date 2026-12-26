"""Matched Torch/Triton/JAX QNG metrics over a multi-ansatz suite."""

from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
import tempfile
import time
import traceback
from dataclasses import dataclass, replace
from functools import lru_cache
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np
import torch
from flagquantum_benchmarks.contract import runtime_metadata, write_json_atomic

import flagquantum as fq
import flagquantum.algorithms as fqa
from benchmarks.qng_hva_geometry import block_metric
from benchmarks.qng_hva_jax import _build_jax_hva
from benchmarks.training_comparison import ROOT, digest, source_identity

METHODS = (
    "torch_jacobian",
    "triton_jvp",
    "jax_jacfwd",
    "triton_batched",
    "triton_batched_nograph",
)
PROTOCOL = ROOT / "benchmarks/manifests/qng_ansatz_suite_cuda_v1.json"


@dataclass(frozen=True)
class AnsatzWorkload:
    name: str
    family: str
    qubits: int
    depth: int
    precision: str = "complex64"
    device: str = "cuda"
    variant: str = ""
    n_electrons: int | None = None

    @property
    def count(self) -> int:
        if self.family == "hva":
            return fqa.heisenberg_hva_parameter_count(
                self.qubits,
                self.depth,
                parameterization=self.variant or "bond_resolved_phase",
            )
        if self.family == "hea":
            return fqa.hardware_efficient_parameter_count(
                self.qubits, self.depth, ("ry", "rz")
            )
        if self.family == "qaoa":
            return 2 * self.depth
        if self.family == "uccsd":
            return fqa.uccsd_excitations(self.n_electrons, self.qubits).parameter_count
        if self.family == "random":
            return _random_recipe(self.qubits, self.depth)[1]
        raise ValueError(f"unknown ansatz family {self.family!r}")

    @property
    def block(self) -> int:
        return self.count

    def circuit(self, parameters: torch.Tensor) -> fq.Circuit:
        dtype = getattr(torch, self.precision)
        if self.family == "hva":
            from flagquantum.core.runtime_config import runtime_config

            with runtime_config(complex_dtype=self.precision):
                return fqa.heisenberg_hva(
                    self.qubits,
                    self.depth,
                    parameters,
                    parameterization=self.variant or "bond_resolved_phase",
                )
        if self.family == "hea":
            from flagquantum.core.runtime_config import runtime_config

            with runtime_config(complex_dtype=self.precision):
                return fqa.hardware_efficient_ansatz(
                    self.qubits,
                    self.depth,
                    parameters,
                    rotations=("ry", "rz"),
                    entanglement=self.variant or "linear",
                    device=parameters.device,
                )
        if self.family == "qaoa":
            from flagquantum.core.runtime_config import runtime_config

            with runtime_config(complex_dtype=self.precision):
                return fqa.qaoa_circuit(
                    self.qubits,
                    _qaoa_edges(self.qubits, self.variant),
                    parameters[: self.depth],
                    parameters[self.depth :],
                    device=parameters.device,
                )
        if self.family == "uccsd":
            return fqa.uccsd_ansatz(
                self.qubits,
                self.n_electrons,
                parameters,
                dtype=dtype,
                device=parameters.device,
            )
        if self.family == "random":
            recipe, _ = _random_recipe(self.qubits, self.depth)
            circuit = fq.Circuit(self.qubits, device=parameters.device, dtype=dtype)
            for gate_name, wires, index in recipe:
                if index is None:
                    circuit.gate(gate_name, wires)
                else:
                    circuit.gate(gate_name, wires, theta=parameters[index])
            return circuit
        raise ValueError(f"unknown ansatz family {self.family!r}")

    def state(self, parameters: torch.Tensor) -> torch.Tensor:
        from flagquantum.core.runtime_config import runtime_config

        with runtime_config(complex_dtype=self.precision):
            return self.circuit(parameters).state().reshape(-1)

    def initial(self, parameters: torch.Tensor) -> torch.Tensor:
        return self.state(torch.zeros_like(parameters)).detach()

    def hamiltonian(self) -> np.ndarray:
        return _hamiltonian_for(
            self.family, self.qubits, self.depth, self.variant, self.n_electrons
        )


def _qaoa_edges(qubits: int, variant: str) -> tuple[tuple[int, int], ...]:
    if variant in ("", "ring"):
        return tuple((q, (q + 1) % qubits) for q in range(qubits))
    if variant == "complete":
        return tuple((i, j) for i in range(qubits) for j in range(i + 1, qubits))
    raise ValueError(f"unknown QAOA edge variant {variant!r}")


@lru_cache(maxsize=None)
def _random_recipe(
    qubits: int, layers: int
) -> tuple[tuple[tuple[str, tuple[int, ...], int | None], ...], int]:
    rng = random.Random(20261226 + qubits * 101 + layers)
    recipe: list[tuple[str, tuple[int, ...], int | None]] = []
    cursor = 0
    for _ in range(layers):
        for qubit in range(qubits):
            recipe.append(("ry", (qubit,), cursor))
            cursor += 1
            recipe.append(("rz", (qubit,), cursor))
            cursor += 1
        shuffled = list(range(qubits))
        rng.shuffle(shuffled)
        for left in range(0, qubits - 1, 2):
            recipe.append(("cx", (shuffled[left], shuffled[left + 1]), None))
    return tuple(recipe), cursor


def _h2_hamiltonian() -> tuple[np.ndarray, int, int]:
    from flagquantum.algorithms.chemistry.molecular import create_molecular_hamiltonian

    molecule = create_molecular_hamiltonian(
        [("H", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, 0.7414))]
    )
    n_qubits = 2 * int(molecule.n_orbitals)
    matrix = np.zeros((2**n_qubits, 2**n_qubits), dtype=np.complex128)
    from benchmarks.training_workloads import pauli_matrix

    for term in molecule.hamiltonian.terms:
        local = {int(wire): str(axis).upper() for wire, axis in term.factors}
        word = "".join(local.get(qubit, "I") for qubit in range(n_qubits))
        matrix += term.coefficient * pauli_matrix(
            word, tuple(range(n_qubits)), n_qubits
        )
    return matrix, n_qubits, int(molecule.n_electrons)


@lru_cache(maxsize=None)
def _hamiltonian_for(
    family: str,
    qubits: int,
    depth: int,
    variant: str,
    n_electrons: int | None,
) -> np.ndarray:
    if family == "qaoa":
        matrix = fqa.maxcut_hamiltonian(qubits, _qaoa_edges(qubits, variant)).matrix(
            dtype=torch.complex128
        )
        return matrix.detach().cpu().numpy()
    if family == "uccsd":
        matrix, _n_qubits, _electrons = _h2_hamiltonian()
        return matrix
    from benchmarks.qng_hva_geometry import Workload

    return Workload(qubits, 1).hamiltonian()


def _jax_circuit(workload: AnsatzWorkload, values: Any) -> fq.Circuit:
    if workload.family == "hva":
        return _build_jax_hva(
            workload.qubits,
            workload.depth,
            values,
            parameterization=workload.variant or "bond_resolved_phase",
        )
    if workload.family == "hea":
        circuit = fq.Circuit(workload.qubits)
        for layer in range(workload.depth):
            for qubit in range(workload.qubits):
                for rotation in ("ry", "rz"):
                    circuit.gate(
                        rotation,
                        (qubit,),
                        theta=values[_hea_index(workload, layer, qubit, rotation)],
                    )
            for qubit in range(workload.qubits - 1):
                circuit.gate("cx", (qubit, qubit + 1))
            if (workload.variant or "linear") == "circular" and workload.qubits > 2:
                circuit.gate("cx", (workload.qubits - 1, 0))
        return circuit
    if workload.family == "qaoa":
        circuit = fq.Circuit(workload.qubits)
        for qubit in range(workload.qubits):
            circuit.gate("h", qubit)
        gammas = values[: workload.depth]
        betas = values[workload.depth :]
        for gamma, beta in zip(gammas, betas, strict=True):
            for src, dst in _qaoa_edges(workload.qubits, workload.variant):
                circuit.gate("rzz", (src, dst), theta=2.0 * gamma)
            for qubit in range(workload.qubits):
                circuit.gate("rx", qubit, theta=2.0 * beta)
        return circuit
    if workload.family == "uccsd":
        from flagquantum.algorithms.chemistry import _apply_factors, uccsd_excitations

        excitations = uccsd_excitations(workload.n_electrons, workload.qubits)
        circuit = fq.Circuit(workload.qubits)
        for orbital in excitations.reference_occupation:
            circuit.gate("x", (orbital,))
        _apply_factors(circuit, excitations.factors, values)
        return circuit
    if workload.family == "random":
        recipe, _count = _random_recipe(workload.qubits, workload.depth)
        circuit = fq.Circuit(workload.qubits)
        for gate_name, wires, index in recipe:
            if index is None:
                circuit.gate(gate_name, wires)
            else:
                circuit.gate(gate_name, wires, theta=values[index])
        return circuit
    raise ValueError(f"unknown ansatz family {workload.family!r}")


def _hea_index(workload: AnsatzWorkload, layer: int, qubit: int, rotation: str) -> int:
    return (layer * workload.qubits + qubit) * 2 + (0 if rotation == "ry" else 1)


def _make_jax_evaluator(workload: AnsatzWorkload):
    import jax
    import jax.numpy as jnp

    from flagquantum.runtime.executors.jax.kernel import _JAXParameterProxy
    from flagquantum.simulation.numerics.jax import (
        _jax_real_dtype,
        _set_active_jax_compute_dtype,
    )
    from flagquantum.simulation.statevector.jax.kernels import (
        jax_statevector_from_circuit,
    )

    jax.config.update("jax_enable_x64", True)

    def state(theta: Any) -> Any:
        previous = _set_active_jax_compute_dtype(workload.precision)
        try:
            params = jnp.asarray(theta, dtype=_jax_real_dtype())
            circuit = _jax_circuit(workload, _JAXParameterProxy(params))
            return jax_statevector_from_circuit(circuit, workload.qubits, params)
        finally:
            _set_active_jax_compute_dtype(previous)

    state_jit = jax.jit(state)
    jacobian_jit = jax.jit(jax.jacfwd(state))

    def evaluate(parameters: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        theta = jax.dlpack.from_dlpack(parameters.detach())
        value = state_jit(theta)
        jacobian = jacobian_jit(theta)
        jax.block_until_ready(jacobian)
        return (
            torch.utils.dlpack.from_dlpack(value),
            torch.utils.dlpack.from_dlpack(jacobian).T,
        )

    return evaluate


def _make_jax_metric(workload: AnsatzWorkload):
    """Return a jitted full-metric function: state, jacfwd and projection in JAX."""

    import jax
    import jax.numpy as jnp

    from flagquantum.runtime.executors.jax.kernel import _JAXParameterProxy
    from flagquantum.simulation.numerics.jax import (
        _jax_real_dtype,
        _set_active_jax_compute_dtype,
    )
    from flagquantum.simulation.statevector.jax.kernels import (
        jax_statevector_from_circuit,
    )

    jax.config.update("jax_enable_x64", True)

    def state(theta: Any) -> Any:
        previous = _set_active_jax_compute_dtype(workload.precision)
        try:
            params = jnp.asarray(theta, dtype=_jax_real_dtype())
            circuit = _jax_circuit(workload, _JAXParameterProxy(params))
            return jax_statevector_from_circuit(circuit, workload.qubits, params)
        finally:
            _set_active_jax_compute_dtype(previous)

    jacfwd_state = jax.jacfwd(state)

    @jax.jit
    def metric_function(theta: Any) -> Any:
        value = state(theta).astype(jnp.complex128)
        jacobian = jacfwd_state(theta)
        rows = jacobian.T.astype(jnp.complex128)
        connection = jnp.conj(value) @ rows.T
        metric = jnp.real(
            jnp.conj(rows) @ rows.T - jnp.outer(jnp.conj(connection), connection)
        )
        metric = 0.5 * (metric + metric.T)
        if workload.block < workload.count:
            groups = jnp.arange(workload.count) // workload.block
            metric = metric * (groups[:, None] == groups[None, :])
        return metric.astype(
            jnp.float64 if workload.precision == "complex128" else jnp.float32
        )

    def evaluate(parameters: torch.Tensor) -> torch.Tensor:
        theta = jax.dlpack.from_dlpack(parameters.detach())
        result = metric_function(theta)
        jax.block_until_ready(result)
        return torch.utils.dlpack.from_dlpack(result)

    return evaluate


class SuiteGeometry:
    """QNG geometry route for an arbitrary suite workload."""

    def __init__(self, method: str, workload: AnsatzWorkload):
        if method not in METHODS:
            raise ValueError(f"unknown geometry method {method!r}")
        self.method, self.workload = method, workload
        self.framework_metric = None
        backend = {"torch_jacobian": "pytorch", "triton_jvp": "triton"}.get(method)
        self.options = (
            fq.ExecutionOptions(
                backend=backend,
                method="statevector",
                precision=workload.precision,
                device=workload.device,
            )
            if backend is not None
            else None
        )
        self._jax_evaluator = (
            _make_jax_evaluator(workload) if method == "jax_jacfwd" else None
        )
        self._jax_metric = (
            _make_jax_metric(workload) if method == "jax_jacfwd" else None
        )
        self._triton_graph = None
        self._triton_graph_parameters = None
        self._triton_graph_outputs = None
        self._triton_graph_warmed = False

    def _state_from_run(self, parameters: torch.Tensor) -> torch.Tensor:
        circuit = self.workload.circuit(parameters)
        return fq.run(circuit, options=self.options).to_statevector().reshape(-1)

    def _batched_triton_tangent(
        self, parameters: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        from benchmarks.qng_batched_triton import batched_forward_tangent

        if self.method == "triton_batched_nograph":
            return batched_forward_tangent(self.workload, parameters)
        if self._triton_graph is None:
            value = batched_forward_tangent(self.workload, parameters)
            if not self._triton_graph_warmed:
                self._triton_graph_warmed = True
                self._triton_graph_parameters = parameters.detach().clone()
                return value
            assert self._triton_graph_parameters is not None
            self._triton_graph_parameters.copy_(parameters.detach())
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                self._triton_graph_outputs = batched_forward_tangent(
                    self.workload, self._triton_graph_parameters
                )
            self._triton_graph = graph
            graph.replay()
            return self._triton_graph_outputs
        assert self._triton_graph_parameters is not None
        self._triton_graph_parameters.copy_(parameters.detach())
        self._triton_graph.replay()
        return self._triton_graph_outputs

    def tangent(self, parameters: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.method == "torch_jacobian":
            state = self._state_from_run(parameters)
            real = torch.autograd.functional.jacobian(
                lambda value: self._state_from_run(value).real,
                parameters,
                vectorize=False,
            )
            imag = torch.autograd.functional.jacobian(
                lambda value: self._state_from_run(value).imag,
                parameters,
                vectorize=False,
            )
            return state.detach(), torch.complex(real, imag).T.detach()
        if self.method == "jax_jacfwd":
            assert self._jax_evaluator is not None
            return self._jax_evaluator(parameters)
        if self.method in ("triton_batched", "triton_batched_nograph"):
            return self._batched_triton_tangent(parameters)
        if self.method == "triton_jvp":
            flat = parameters.reshape(-1)
            rows: list[torch.Tensor] = []
            reference: torch.Tensor | None = None
            program = lambda value: torch.view_as_real(  # noqa: E731
                self._state_from_run(value.reshape(parameters.shape))
            )
            for index in range(flat.numel()):
                basis = torch.zeros_like(flat)
                basis[index] = 1.0
                value, product = fq.jvp(program, flat, basis)
                if reference is None:
                    reference = torch.view_as_complex(value.reshape(-1, 2).contiguous())
                promoted = product.to(device=value.device, dtype=value.dtype)
                rows.append(torch.view_as_complex(promoted.reshape(-1, 2).contiguous()))
            assert reference is not None
            jacobian = torch.stack(rows)
            return reference.to(device=jacobian.device, dtype=jacobian.dtype), jacobian
        raise ValueError(f"unknown geometry method {self.method!r}")

    def metric(self, parameters: torch.Tensor) -> torch.Tensor:
        if self.method == "jax_jacfwd" and self._jax_metric is not None:
            return self._jax_metric(parameters)
        state, tangents = self.tangent(parameters)
        return block_metric(state, tangents, self.workload.block)


def independent_reference(workload: AnsatzWorkload, parameters: np.ndarray):
    """Finite-difference state/metric/gradient reference for any suite workload."""

    reference_workload = replace(workload, precision="complex128")
    point = np.asarray(parameters, dtype=np.float64)

    def state_at(values: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            tensor = torch.tensor(values, dtype=torch.float64, device="cpu")
            return (
                reference_workload.state(tensor)
                .detach()
                .cpu()
                .to(torch.complex128)
                .numpy()
            )

    state = state_at(point)
    # HEA, QAOA and UCCSD builders cast their angles to float32 internally;
    # a 1e-5 central difference would be dominated by that rounding noise.
    epsilon = 1e-3 if workload.family in ("hea", "qaoa", "uccsd") else 1e-5
    derivatives = []
    for index in range(len(point)):
        delta = np.zeros_like(point)
        delta[index] = epsilon
        derivatives.append(
            (state_at(point + delta) - state_at(point - delta)) / (2 * epsilon)
        )
    tangents = np.stack(derivatives)
    connection = state.conj() @ tangents.T
    metric = (
        tangents.conj() @ tangents.T - np.outer(connection.conj(), connection)
    ).real
    groups = np.arange(len(point)) // workload.block
    metric *= groups[:, None] == groups[None, :]
    gradient = 2 * (tangents.conj() @ (workload.hamiltonian() @ state)).real
    return state, tangents, metric, gradient


def _source_identity(protocol_path: Path) -> dict[str, Any]:
    try:
        source = source_identity(protocol_path)
    except Exception:
        source = {
            "code_version": os.environ.get("FQ_BENCHMARK_REVISION", "unknown"),
            "dirty": os.environ.get("FQ_BENCHMARK_SOURCE_DIRTY", "1") == "1",
            "protocol_sha256": digest(protocol_path),
            "producer_sha256": {},
            "versions": {},
        }
    for name in (
        "benchmarks/qng_ansatz_suite.py",
        "benchmarks/qng_batched_triton.py",
        "benchmarks/qng_hva_jax.py",
        "benchmarks/qng_hva_geometry.py",
        "benchmarks/qng_hva_ablation.py",
    ):
        source.setdefault("producer_sha256", {})[name] = digest(ROOT / name)
    try:
        source.setdefault("versions", {})["triton"] = metadata.version("triton")
    except metadata.PackageNotFoundError:
        source.setdefault("versions", {})["triton"] = None
    return source


def _metadata(
    protocol_path: Path, protocol: dict[str, Any], smoke: bool
) -> dict[str, Any]:
    return runtime_metadata(
        runner="qng_ansatz_suite",
        schema="flagquantum.qng_ansatz_suite.v1",
        source=_source_identity(protocol_path),
        protocol=protocol,
        smoke=smoke,
        scalability_claim_allowed=False,
        execution_semantics="single_device_fast_path",
        benchmark_evidence_class="comparison_non_release",
    )


def _worker(args: argparse.Namespace) -> int:
    protocol_path = Path(args.protocol).resolve()
    protocol = json.loads(protocol_path.read_text())
    metadata = _metadata(protocol_path, protocol, args.smoke)
    case = dict(args.case)
    case_damping = case.pop("damping", None)
    workload = AnsatzWorkload(**case)
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    import benchmarks.qng_hva_ablation as hva

    hva.Geometry = SuiteGeometry
    hva.independent_reference = independent_reference
    try:
        run_protocol = protocol
        if case_damping is not None:
            run_protocol = {**protocol, "damping": float(case_damping)}
        result = hva.run_case(
            run_protocol, workload, args.method, args.seed, smoke=args.smoke
        )
    except Exception as exc:
        traceback.print_exc()
        result = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
    write_json_atomic(args.output, {**metadata, **result})
    return int(result["status"] == "failed")


def _campaign(args: argparse.Namespace) -> int:
    protocol_path = Path(args.protocol).resolve()
    protocol = json.loads(protocol_path.read_text())
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    metadata = _metadata(protocol_path, protocol, args.smoke)
    cases = protocol["cases"][:1] if args.smoke else protocol["cases"]
    seeds = protocol["seeds"][:1] if args.smoke else protocol["seeds"]
    methods = protocol["methods"]
    entries = []
    for case in cases:
        for method in methods:
            for seed in seeds:
                name = f"{case['name']}-{method}-{seed}"
                result_path = output / f"{name}.json"
                log_path = output / f"{name}.log"
                command = [
                    sys.executable,
                    "-m",
                    "benchmarks.qng_ansatz_suite",
                    "--worker",
                    "--protocol",
                    str(protocol_path),
                    "--method",
                    method,
                    "--seed",
                    str(seed),
                    "--case-json",
                    json.dumps(case),
                    "--output",
                    str(result_path),
                ]
                if args.smoke:
                    command.append("--smoke")
                env = dict(
                    os.environ,
                    OMP_NUM_THREADS="1",
                    OPENBLAS_NUM_THREADS="1",
                    MKL_NUM_THREADS="1",
                )
                started = time.perf_counter()
                print(f"Starting {name}", flush=True)
                status = "failed"
                with tempfile.TemporaryDirectory(prefix="fq-qng-triton-") as cache:
                    if protocol["device"] == "cuda":
                        env["TRITON_CACHE_DIR"] = cache
                    try:
                        with log_path.open("w") as log:
                            completed = subprocess.run(
                                command,
                                cwd=ROOT,
                                env=env,
                                stdout=log,
                                stderr=subprocess.STDOUT,
                                timeout=protocol["case_timeout_seconds"],
                                check=False,
                            )
                        if result_path.exists():
                            result = json.loads(result_path.read_text())
                            status = result["status"]
                            if completed.returncode and status == "completed":
                                status = "failed"
                    except subprocess.TimeoutExpired:
                        status = "timeout"
                    except Exception:
                        traceback.print_exc()
                        status = "failed"
                entries.append(
                    {
                        "case": name,
                        "status": status,
                        "result": result_path.name,
                        "process_wall_seconds": time.perf_counter() - started,
                        "qubits": case["qubits"],
                        "depth": case["depth"],
                        "family": case["family"],
                        "method": method,
                        "seed": seed,
                        "damping": case.get("damping", protocol["damping"]),
                    }
                )
                write_json_atomic(
                    output / "summary.json", {**metadata, "cases": entries}
                )
    write_json_atomic(output / "freeze.json", metadata)
    return int(any(entry["status"] in ("failed", "timeout") for entry in entries))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, default=PROTOCOL)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--method", default="torch_jacobian")
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--case-json", default="{}")
    args = parser.parse_args(argv)
    args.case = json.loads(args.case_json)
    return _worker(args) if args.worker else _campaign(args)


if __name__ == "__main__":
    raise SystemExit(main())
