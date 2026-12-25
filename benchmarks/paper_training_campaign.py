#!/usr/bin/env python3
"""End-to-end variational training campaign for the FlagQuantum paper.

Every engine trains the same hardware-efficient ansatz under the same
transverse-field Ising Hamiltonian, initial parameters, Adam hyperparameters,
and step budget.  The driver computes an independent float64 state-vector and
parameter-shift reference before timing, then launches each engine in a fresh
subprocess so framework state, JIT compilation, and failures cannot leak
between cases.

Engines
-------
``flagquantum_torch``
    PyTorch-first native state-vector path with autograd differentiation.
``cudaq``
    CUDA-Q 0.17 native kernel with ParameterShift gradients.

Optional engines
----------------
``flagquantum_jax`` and ``jax_native`` remain available through explicit
``--engines`` selection; the default campaign is PyTorch-first.

Repro commands
--------------
Quick smoke:

    python benchmarks/paper_training_campaign.py --smoke --output /tmp/fq-train-smoke

Full paper campaign on one A800:

    python benchmarks/paper_training_campaign.py \
        --precision-profile fp32 \
        --output artifacts/benchmarks/paper_training_campaign_a800_20261225

The paired double-precision campaign uses ``--precision-profile fp64``.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

SCHEMA = "flagquantum.paper.training_campaign.v2"
WORKER_SCHEMA = "flagquantum.paper.training_case.v2"
DEFAULT_ENGINES = ("flagquantum_torch", "cudaq")
PRECISION_PROFILES = ("fp32", "fp64")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


# ---------------------------------------------------------------------------
# Frozen workload definition
# ---------------------------------------------------------------------------


def precision_config(profile: str) -> dict[str, str]:
    """Return the matched arithmetic definition for one precision profile."""
    if profile == "fp32":
        return {
            "precision_profile": "fp32",
            "real_dtype": "float32",
            "complex_dtype": "complex64",
            "flagquantum_parameters": "float32",
            "flagquantum_simulator": "complex64",
            "jax_native_parameters": "float32",
            "jax_native_simulator": "complex64",
            "cudaq_parameters": "float64_python_abi",
            "cudaq_target": "nvidia",
            "cudaq_target_option": "fp32",
            "cudaq_simulator": "complex64",
        }
    if profile == "fp64":
        return {
            "precision_profile": "fp64",
            "real_dtype": "float64",
            "complex_dtype": "complex128",
            "flagquantum_parameters": "float64",
            "flagquantum_simulator": "complex128",
            "jax_native_parameters": "float64",
            "jax_native_simulator": "complex128",
            "cudaq_parameters": "float64_python_abi",
            "cudaq_target": "nvidia",
            "cudaq_target_option": "fp64",
            "cudaq_simulator": "complex128",
        }
    raise ValueError(f"unsupported precision profile: {profile!r}")


def ising_terms(n_wires: int) -> list[tuple[float, str, tuple[int, ...]]]:
    terms: list[tuple[float, str, tuple[int, ...]]] = []
    for wire in range(n_wires - 1):
        terms.append((0.7, "ZZ", (wire, wire + 1)))
    for wire in range(n_wires):
        terms.append((-0.2, "X", (wire,)))
        terms.append((0.05, "Z", (wire,)))
    return terms


def workload_spec(
    *,
    wires: tuple[int, ...],
    layers: int,
    steps: int,
    learning_rate: float,
    seeds: tuple[int, ...],
    target_gap_fraction: float,
    precision_profile: str = "fp32",
) -> dict[str, Any]:
    precision = precision_config(precision_profile)
    return {
        "name": "tfim_hea_statevector_training",
        "task": "variational_ground_state",
        "ansatz": {
            "family": "hardware_efficient_linear_entangler",
            "single_qubit_gates": ["rx", "ry", "rz"],
            "entangler": "cx_chain",
            "layers": int(layers),
            "parameter_count_per_wire_per_layer": 3,
        },
        "hamiltonian": {
            "family": "transverse_field_ising",
            "zz_coupling": 0.7,
            "x_field": -0.2,
            "z_bias": 0.05,
            "periodic": False,
        },
        "optimizer": {
            "name": "adam",
            "learning_rate": float(learning_rate),
            "betas": [0.9, 0.999],
            "epsilon": 1e-8,
        },
        "precision": precision,
        "initialization": {
            "base": "linspace(-0.37, 0.41)",
            "noise_std": 0.05,
            "rng": "numpy.default_rng(seed).normal",
        },
        "wires": [int(value) for value in wires],
        "steps": int(steps),
        "seeds": [int(value) for value in seeds],
        "target_gap_fraction": float(target_gap_fraction),
    }


def initial_parameters(n_wires: int, layers: int, seed: int) -> Any:
    import numpy as np

    total = layers * n_wires * 3
    base = np.linspace(-0.37, 0.41, num=total, dtype=np.float64)
    noise = np.random.default_rng(int(seed)).normal(0.0, 0.05, size=total)
    return (base + noise).reshape(layers, n_wires, 3)


# ---------------------------------------------------------------------------
# Independent float64 reference (dense numpy state vector + parameter shift)
# ---------------------------------------------------------------------------


def _single_qubit_gate(name: str, theta: float) -> Any:
    import numpy as np

    half = 0.5 * float(theta)
    c, s = math.cos(half), math.sin(half)
    if name == "rx":
        return np.array([[c, -1j * s], [-1j * s, c]], dtype=np.complex128)
    if name == "ry":
        return np.array([[c, -s], [s, c]], dtype=np.complex128)
    if name == "rz":
        return np.array([[np.exp(-1j * half), 0.0], [0.0, np.exp(1j * half)]])
    raise ValueError(name)


def _apply_ansatz(n_wires: int, layers: int, values: Any) -> Any:
    import numpy as np

    state = np.zeros(2**n_wires, dtype=np.complex128)
    state[0] = 1.0
    tensor = state.reshape([2] * n_wires)
    for layer in range(layers):
        for wire in range(n_wires):
            for index, name in enumerate(("rx", "ry", "rz")):
                gate = _single_qubit_gate(name, float(values[layer, wire, index]))
                tensor = np.tensordot(gate, tensor, axes=([1], [wire]))
                tensor = np.moveaxis(tensor, 0, wire)
        for wire in range(n_wires - 1):
            low = [slice(None)] * n_wires
            high = [slice(None)] * n_wires
            low[wire], low[wire + 1] = 1, 0
            high[wire], high[wire + 1] = 1, 1
            left = tensor[tuple(low)].copy()
            right = tensor[tuple(high)].copy()
            tensor[tuple(low)] = right
            tensor[tuple(high)] = left
    return tensor.reshape(-1)


def _pauli_expectation(n_wires: int, state: Any, terms: Any) -> float:
    import numpy as np

    size = 2**n_wires
    index = np.arange(size)
    probability = np.abs(state) ** 2
    total = 0.0
    for coefficient, pauli, wires in terms:
        if pauli == "Z":
            sign = 1.0 - 2.0 * ((index >> (n_wires - 1 - wires[0])) & 1)
            total += coefficient * float(np.dot(probability, sign))
        elif pauli == "ZZ":
            sign = (1.0 - 2.0 * ((index >> (n_wires - 1 - wires[0])) & 1)) * (
                1.0 - 2.0 * ((index >> (n_wires - 1 - wires[1])) & 1)
            )
            total += coefficient * float(np.dot(probability, sign))
        elif pauli == "X":
            flip = index ^ (1 << (n_wires - 1 - wires[0]))
            total += coefficient * float(np.real(np.vdot(state, state[flip])))
        else:
            raise ValueError(pauli)
    return total


def reference_value(n_wires: int, layers: int, values: Any) -> float:
    import numpy as np

    state = _apply_ansatz(n_wires, layers, np.asarray(values, dtype=np.float64))
    return _pauli_expectation(n_wires, state, ising_terms(n_wires))


def reference_value_and_grad(
    n_wires: int, layers: int, values: Any
) -> tuple[float, Any]:
    import numpy as np

    values = np.asarray(values, dtype=np.float64)
    shift = 0.5 * math.pi
    gradient = np.zeros_like(values)
    for layer in range(layers):
        for wire in range(n_wires):
            for index in range(3):
                plus = values.copy()
                minus = values.copy()
                plus[layer, wire, index] += shift
                minus[layer, wire, index] -= shift
                gradient[layer, wire, index] = 0.5 * (
                    reference_value(n_wires, layers, plus)
                    - reference_value(n_wires, layers, minus)
                )
    return reference_value(n_wires, layers, values), gradient


def exact_ground_energy(n_wires: int) -> float:
    import numpy as np
    from scipy.sparse import csr_matrix, eye, kron
    from scipy.sparse.linalg import eigsh

    identity = eye(2, format="csr", dtype=np.float64)
    x = csr_matrix(np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64))
    z = csr_matrix(np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.float64))

    def embed(operators: dict[int, Any]) -> Any:
        result = csr_matrix([[1.0]], dtype=np.float64)
        for wire in range(n_wires):
            result = kron(result, operators.get(wire, identity), format="csr")
        return result

    size = 2**n_wires
    hamiltonian = csr_matrix((size, size), dtype=np.float64)
    for coefficient, pauli, wires in ising_terms(n_wires):
        if pauli == "ZZ":
            hamiltonian = hamiltonian + coefficient * embed({wires[0]: z, wires[1]: z})
        elif pauli == "X":
            hamiltonian = hamiltonian + coefficient * embed({wires[0]: x})
        elif pauli == "Z":
            hamiltonian = hamiltonian + coefficient * embed({wires[0]: z})
    return float(eigsh(hamiltonian, k=1, which="SA", return_eigenvectors=False)[0])


# ---------------------------------------------------------------------------
# Engine workers
# ---------------------------------------------------------------------------


def _flagquantum_hamiltonian(n_wires: int) -> Any:
    from flagquantum.algorithms.primitives.hamiltonian import Hamiltonian, pauli_term

    return Hamiltonian(
        [
            pauli_term(coefficient, pauli, wires)
            for coefficient, pauli, wires in ising_terms(n_wires)
        ]
    )


def _flagquantum_circuit(
    values: Any, *, simulator_precision: str | None = None
) -> Any:
    import flagquantum as fq

    layers, n_wires, _ = values.shape
    dtype = None
    if simulator_precision is not None:
        import torch

        dtype = getattr(torch, simulator_precision)
    elif hasattr(values, "dtype"):
        dtype = values.dtype
    circuit = fq.Circuit(
        int(n_wires),
        device=str(values.device),
        dtype=dtype,
    )
    for layer in range(int(layers)):
        for wire in range(int(n_wires)):
            circuit.rx(wire, theta=values[layer, wire, 0])
            circuit.ry(wire, theta=values[layer, wire, 1])
            circuit.rz(wire, theta=values[layer, wire, 2])
        for wire in range(int(n_wires) - 1):
            circuit.cx(wire, wire + 1)
    return circuit


def _adam_scalar_terms(
    gradient: Any, state: dict[str, Any], *, learning_rate: float, step: int
) -> Any:
    """Standard Adam update applied in-place to a NumPy array."""
    import numpy as np

    if not state:
        state["m"] = np.zeros_like(gradient)
        state["v"] = np.zeros_like(gradient)
    beta1, beta2, epsilon = 0.9, 0.999, 1e-8
    state["m"] = beta1 * state["m"] + (1.0 - beta1) * gradient
    state["v"] = beta2 * state["v"] + (1.0 - beta2) * gradient**2
    corrected_m = state["m"] / (1.0 - beta1**step)
    corrected_v = state["v"] / (1.0 - beta2**step)
    return learning_rate * corrected_m / (np.sqrt(corrected_v) + epsilon)


def _train_torch_engine(
    *,
    engine: str,
    n_wires: int,
    layers: int,
    steps: int,
    learning_rate: float,
    seed: int,
    device_name: str,
    initial: Any,
    precision_profile: str,
) -> dict[str, Any]:
    import torch

    import flagquantum as fq

    precision = precision_config(precision_profile)
    real_dtype = getattr(torch, precision["real_dtype"])
    simulator_precision = precision["complex_dtype"]
    device = torch.device(device_name)
    parameters = torch.tensor(initial, dtype=real_dtype, device=device).requires_grad_(
        True
    )
    hamiltonian = _flagquantum_hamiltonian(n_wires)
    if engine == "flagquantum_torch":
        kernel = None
        compile_seconds = 0.0
    else:
        compiled = getattr(fq, "compile_quantum_kernel", None)
        if compiled is None:
            from flagquantum.runtime.executors.jax import (
                compile_quantum_kernel as compiled,
            )
        start = time.perf_counter()
        kernel = compiled(
            lambda values: _flagquantum_circuit(
                values, simulator_precision=simulator_precision
            ),
            parameters.detach(),
            backend="jax",
            interface="torch",
            mode="statevector",
            n_qubits=n_wires,
            hamiltonian=hamiltonian,
            jit=True,
            compute_dtype=simulator_precision,
        )
        compile_seconds = time.perf_counter() - start

    optimizer = torch.optim.Adam([parameters], lr=float(learning_rate))

    def loss_fn() -> Any:
        if kernel is not None:
            return kernel(parameters).sum()
        return hamiltonian.expectation(
            _flagquantum_circuit(
                parameters, simulator_precision=simulator_precision
            )
        ).sum()

    # One untimed dummy forward/backward triggers lazy compilation and
    # allocator setup without changing the measured parameter trajectory.
    dummy = parameters.detach().clone().requires_grad_(True)
    warmup_started = time.perf_counter()
    if kernel is not None:
        dummy_loss = kernel(dummy).sum()
    else:
        dummy_loss = hamiltonian.expectation(
            _flagquantum_circuit(
                dummy, simulator_precision=simulator_precision
            )
        ).sum()
    dummy_loss.backward()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    warmup_seconds = time.perf_counter() - warmup_started
    del dummy_loss, dummy

    losses: list[float] = []
    cumulative: list[float] = []
    step_seconds: list[float] = []
    gradient_norms: list[float] = []
    initial_value: float | None = None
    initial_gradient: list[float] | None = None
    cumulative_elapsed = 0.0
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for step in range(1, steps + 1):
        start = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        loss = loss_fn()
        loss.backward()
        gradient = parameters.grad
        assert gradient is not None
        if step == 1:
            initial_value = float(loss.detach())
            initial_gradient = gradient.detach().cpu().reshape(-1).tolist()
        gradient_norm = float(torch.linalg.vector_norm(gradient).detach())
        optimizer.step()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - start
        cumulative_elapsed += elapsed
        losses.append(float(loss.detach()))
        step_seconds.append(elapsed)
        cumulative.append(cumulative_elapsed)
        gradient_norms.append(gradient_norm)

    peak_memory = (
        int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else None
    )
    result = {
        "engine": engine,
        "initial_value": initial_value,
        "initial_gradient": initial_gradient,
        "losses": losses,
        "cumulative_wall_seconds": cumulative,
        "step_wall_seconds": step_seconds,
        "gradient_norms": gradient_norms,
        "total_wall_seconds": cumulative_elapsed,
        "setup_seconds_outside_steps": compile_seconds,
        "warmup_seconds_outside_steps": warmup_seconds,
        "initialization_seconds_outside_steps": compile_seconds + warmup_seconds,
        "peak_device_allocated_bytes": peak_memory,
        "memory_metric_scope": (
            "torch_cuda_allocator_only"
            if engine == "flagquantum_torch"
            else "torch_cuda_allocator_only_xla_pool_excluded"
        ),
        "parameter_dtype": precision["flagquantum_parameters"],
        "simulator_precision": simulator_precision,
        "precision_profile": precision_profile,
        "device": str(device),
    }
    return result


def _train_jax_native(
    *,
    n_wires: int,
    layers: int,
    steps: int,
    learning_rate: float,
    initial: Any,
    precision_profile: str,
) -> dict[str, Any]:
    import jax
    import jax.numpy as jnp
    import numpy as np

    precision = precision_config(precision_profile)
    use_float64 = precision["real_dtype"] == "float64"
    jax.config.update("jax_enable_x64", use_float64)
    jax.config.update("jax_default_matmul_precision", "highest")
    real_dtype = jnp.float64 if use_float64 else jnp.float32
    complex_dtype = jnp.complex128 if use_float64 else jnp.complex64
    numpy_real_dtype = np.float64 if use_float64 else np.float32

    size = 2**n_wires
    index = np.arange(size, dtype=np.int32)
    bits = [
        jnp.asarray(
            1.0
            - 2.0
            * ((index >> (n_wires - 1 - wire)) & 1).astype(numpy_real_dtype),
            dtype=real_dtype,
        )
        for wire in range(n_wires)
    ]
    flips = [
        jnp.asarray(index ^ (1 << (n_wires - 1 - wire)), dtype=jnp.int32)
        for wire in range(n_wires)
    ]
    terms = ising_terms(n_wires)

    def apply_single(state: Any, wire: int, gate: Any) -> Any:
        tensor = state.reshape((2,) * n_wires)
        tensor = jnp.tensordot(gate, tensor, axes=([1], [wire]))
        return jnp.moveaxis(tensor, 0, wire)

    def ansatz(values: Any) -> Any:
        state = jnp.zeros((2,) * n_wires, dtype=complex_dtype).at[
            (0,) * n_wires
        ].set(1.0)
        for layer in range(layers):
            for wire in range(n_wires):
                half_rx = 0.5 * values[layer, wire, 0]
                half_ry = 0.5 * values[layer, wire, 1]
                half_rz = 0.5 * values[layer, wire, 2]
                c_rx, s_rx = jnp.cos(half_rx), jnp.sin(half_rx)
                rx = jnp.array(
                    [[c_rx, -1j * s_rx], [-1j * s_rx, c_rx]],
                    dtype=complex_dtype,
                )
                state = apply_single(state, wire, rx)
                c_ry, s_ry = jnp.cos(half_ry), jnp.sin(half_ry)
                ry = jnp.array(
                    [[c_ry, -s_ry], [s_ry, c_ry]], dtype=complex_dtype
                )
                state = apply_single(state, wire, ry)
                rz = jnp.array(
                    [
                        [jnp.exp(-1j * half_rz), 0.0],
                        [0.0, jnp.exp(1j * half_rz)],
                    ],
                    dtype=complex_dtype,
                )
                state = apply_single(state, wire, rz)
            for wire in range(n_wires - 1):
                tensor = state
                low = [slice(None)] * n_wires
                high = [slice(None)] * n_wires
                low[wire], low[wire + 1] = 1, 0
                high[wire], high[wire + 1] = 1, 1
                left = tensor[tuple(low)]
                right = tensor[tuple(high)]
                tensor = tensor.at[tuple(low)].set(right)
                tensor = tensor.at[tuple(high)].set(left)
                state = tensor
        return state.reshape(-1)

    def loss_value(values: Any) -> Any:
        state = ansatz(values)
        probability = jnp.real(state * jnp.conj(state))
        total = jnp.zeros((), dtype=real_dtype)
        for coefficient, pauli, wires in terms:
            term_coefficient = jnp.asarray(coefficient, dtype=real_dtype)
            if pauli == "Z":
                total = total + term_coefficient * jnp.dot(
                    probability, bits[wires[0]]
                )
            elif pauli == "ZZ":
                sign = bits[wires[0]] * bits[wires[1]]
                total = total + term_coefficient * jnp.dot(probability, sign)
            elif pauli == "X":
                total = total + term_coefficient * jnp.real(
                    jnp.vdot(state, state[flips[wires[0]]])
                )
        return total

    adam_m = jnp.zeros_like(jnp.asarray(initial, dtype=real_dtype))
    adam_v = jnp.zeros_like(adam_m)
    beta1, beta2, epsilon = 0.9, 0.999, 1e-8

    @jax.jit
    def train_step(values: Any, m: Any, v: Any, step_index: Any) -> Any:
        loss, gradient = jax.value_and_grad(loss_value)(values)
        m = beta1 * m + (1.0 - beta1) * gradient
        v = beta2 * v + (1.0 - beta2) * gradient**2
        corrected_m = m / (1.0 - beta1**step_index)
        corrected_v = v / (1.0 - beta2**step_index)
        values = values - learning_rate * corrected_m / (
            jnp.sqrt(corrected_v) + epsilon
        )
        return values, m, v, loss, gradient

    values = jnp.asarray(initial, dtype=real_dtype)
    losses: list[float] = []
    cumulative: list[float] = []
    step_seconds: list[float] = []
    gradient_norms: list[float] = []
    initial_value: float | None = None
    initial_gradient: list[float] | None = None
    cumulative_elapsed = 0.0

    # One untimed call compiles the complete value, gradient, and Adam update.
    # Separate dummy state keeps the measured trajectory unchanged.
    warmup_started = time.perf_counter()
    warm_values, warm_m, warm_v, warm_loss, _ = train_step(
        values,
        adam_m,
        adam_v,
        jnp.asarray(1.0, dtype=real_dtype),
    )
    jax.block_until_ready(warm_loss)
    warmup_seconds = time.perf_counter() - warmup_started
    del warm_values, warm_m, warm_v

    for step in range(1, steps + 1):
        start = time.perf_counter()
        step_index = jnp.asarray(float(step), dtype=real_dtype)
        values, adam_m, adam_v, loss, gradient = train_step(
            values, adam_m, adam_v, step_index
        )
        jax.block_until_ready(loss)
        elapsed = time.perf_counter() - start
        if step == 1:
            initial_value = float(loss)
            initial_gradient = (
                np.asarray(gradient, dtype=numpy_real_dtype)
                .reshape(-1)
                .tolist()
            )
        cumulative_elapsed += elapsed
        losses.append(float(loss))
        step_seconds.append(elapsed)
        cumulative.append(cumulative_elapsed)
        gradient_norms.append(float(jnp.linalg.norm(gradient)))

    return {
        "engine": "jax_native",
        "initial_value": initial_value,
        "initial_gradient": initial_gradient,
        "losses": losses,
        "cumulative_wall_seconds": cumulative,
        "step_wall_seconds": step_seconds,
        "gradient_norms": gradient_norms,
        "total_wall_seconds": cumulative_elapsed,
        "setup_seconds_outside_steps": 0.0,
        "warmup_seconds_outside_steps": warmup_seconds,
        "initialization_seconds_outside_steps": warmup_seconds,
        "peak_device_allocated_bytes": None,
        "memory_metric_scope": "not_recorded_jax_allocator",
        "parameter_dtype": precision["jax_native_parameters"],
        "simulator_precision": precision["jax_native_simulator"],
        "precision_profile": precision_profile,
        "jax_enable_x64": use_float64,
        "device": str(jax.devices()[0]),
    }


def _train_cudaq_engine(
    *,
    n_wires: int,
    layers: int,
    steps: int,
    learning_rate: float,
    initial: Any,
    precision_profile: str,
) -> dict[str, Any]:
    import cudaq
    import numpy as np

    from benchmarks.cudaq_backend_compare import (
        _build_cudaq_kernel,
        _cudaq_gradient_compute,
        _cudaq_gradient_instance,
        _cudaq_observe_loss,
        _cudaq_set_target,
        _cudaq_spin_hamiltonian,
    )

    precision = precision_config(precision_profile)
    cudaq_target = precision["cudaq_target"]
    cudaq_target_option = precision["cudaq_target_option"]
    _cudaq_set_target(
        cudaq,
        cudaq_target,
        option=cudaq_target_option,
    )
    setup_start = time.perf_counter()
    kernel = _build_cudaq_kernel(cudaq, n_wires, layers)
    hamiltonian = _cudaq_spin_hamiltonian(cudaq, n_wires, "ising")
    gradient_engine = _cudaq_gradient_instance(cudaq, "parameter-shift")
    setup_seconds = time.perf_counter() - setup_start

    # One untimed dummy value-and-gradient call loads the backend kernels
    # without modifying the measured optimizer trajectory.
    warmup_started = time.perf_counter()
    dummy_values = [0.0 for _ in range(int(layers) * int(n_wires) * 3)]

    def dummy_loss_fn(vector: Any) -> Any:
        return _cudaq_observe_loss(cudaq, kernel, hamiltonian, list(vector))

    dummy_value = dummy_loss_fn(dummy_values)
    _cudaq_gradient_compute(gradient_engine, dummy_loss_fn, dummy_values, dummy_value)
    warmup_seconds = time.perf_counter() - warmup_started

    values = np.asarray(initial, dtype=np.float64).reshape(-1).tolist()
    adam_state: dict[str, Any] = {}
    losses: list[float] = []
    cumulative: list[float] = []
    step_seconds: list[float] = []
    gradient_norms: list[float] = []
    initial_value: float | None = None
    initial_gradient: list[float] | None = None
    cumulative_elapsed = 0.0
    for step in range(1, steps + 1):
        start = time.perf_counter()

        def loss_fn(vector: Any) -> Any:
            return _cudaq_observe_loss(cudaq, kernel, hamiltonian, list(vector))

        value = loss_fn(values)
        gradient = np.asarray(
            _cudaq_gradient_compute(gradient_engine, loss_fn, values, value),
            dtype=np.float64,
        )
        if step == 1:
            initial_value = float(value)
            initial_gradient = gradient.tolist()
        gradient_norm = float(np.linalg.norm(gradient))
        update = _adam_scalar_terms(
            gradient, adam_state, learning_rate=learning_rate, step=step
        )
        values = (np.asarray(values, dtype=np.float64) - update).tolist()
        elapsed = time.perf_counter() - start
        cumulative_elapsed += elapsed
        losses.append(float(value))
        step_seconds.append(elapsed)
        cumulative.append(cumulative_elapsed)
        gradient_norms.append(gradient_norm)

    return {
        "engine": "cudaq",
        "initial_value": initial_value,
        "initial_gradient": initial_gradient,
        "losses": losses,
        "cumulative_wall_seconds": cumulative,
        "step_wall_seconds": step_seconds,
        "gradient_norms": gradient_norms,
        "total_wall_seconds": cumulative_elapsed,
        "setup_seconds_outside_steps": setup_seconds,
        "warmup_seconds_outside_steps": warmup_seconds,
        "initialization_seconds_outside_steps": setup_seconds + warmup_seconds,
        "peak_device_allocated_bytes": None,
        "memory_metric_scope": "not_recorded_cudaq_allocator",
        "parameter_dtype": precision["cudaq_parameters"],
        "simulator_precision": precision["cudaq_simulator"],
        "precision_profile": precision_profile,
        "cudaq_target": cudaq_target,
        "cudaq_target_option": cudaq_target_option,
        "device": "cudaq:nvidia",
        "cudaq_version": importlib.metadata.version("cudaq"),
    }


def run_worker(args: argparse.Namespace) -> int:
    import numpy as np

    initial = initial_parameters(args.n_wires, args.layers, args.seed)
    started = time.perf_counter()
    if args.engine in ("flagquantum_torch", "flagquantum_jax"):
        payload = _train_torch_engine(
            engine=args.engine,
            n_wires=args.n_wires,
            layers=args.layers,
            steps=args.steps,
            learning_rate=args.learning_rate,
            seed=args.seed,
            device_name=args.device,
            initial=initial,
            precision_profile=args.precision_profile,
        )
    elif args.engine == "jax_native":
        payload = _train_jax_native(
            n_wires=args.n_wires,
            layers=args.layers,
            steps=args.steps,
            learning_rate=args.learning_rate,
            initial=initial,
            precision_profile=args.precision_profile,
        )
    elif args.engine == "cudaq":
        payload = _train_cudaq_engine(
            n_wires=args.n_wires,
            layers=args.layers,
            steps=args.steps,
            learning_rate=args.learning_rate,
            initial=initial,
            precision_profile=args.precision_profile,
        )
    else:
        raise ValueError(args.engine)
    payload.update(
        {
            "schema": WORKER_SCHEMA,
            "engine": args.engine,
            "n_wires": args.n_wires,
            "layers": args.layers,
            "steps": args.steps,
            "seed": args.seed,
            "learning_rate": args.learning_rate,
            "precision_profile": args.precision_profile,
            "initial_parameters": np.asarray(initial, dtype=np.float64)
            .reshape(-1)
            .tolist(),
            "worker_wall_seconds": time.perf_counter() - started,
        }
    )
    if args.engine in ("flagquantum_torch", "flagquantum_jax"):
        import flagquantum

        payload["flagquantum_module_path"] = str(
            Path(flagquantum.__file__).resolve()
        )
    destination = Path(args.result)
    destination.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return 0


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _runtime_metadata(device: str) -> dict[str, Any]:
    import torch

    import flagquantum

    gpu_name = None
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
    return {
        "hostname": platform.node(),
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "flagquantum": getattr(flagquantum, "__version__", None),
        "flagquantum_module_path": str(Path(flagquantum.__file__).resolve()),
        "repository_root": str(REPO_ROOT),
        "jax": _package_version("jax"),
        "cudaq": _package_version("cudaq"),
        "numpy": _package_version("numpy"),
        "scipy": _package_version("scipy"),
        "triton": _package_version("triton"),
        "gpu_name": gpu_name,
        "requested_device": device,
    }


def _source_metadata(attested_commit: str | None = None) -> dict[str, Any]:
    git_commit = None
    dirty = None
    try:
        git_commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        ).stdout
        dirty = bool(status.strip())
    except (OSError, subprocess.SubprocessError):
        pass
    if attested_commit is not None and git_commit not in (None, attested_commit):
        raise ValueError(
            f"attested commit {attested_commit} does not match git HEAD {git_commit}"
        )
    commit = attested_commit or git_commit
    return {
        "commit": commit,
        "source_dirty": dirty,
        "git_head": git_commit,
        "source_commit_attestation": "cli_argument"
        if attested_commit is not None
        else "git_rev_parse",
        "source_commit_verified_against_git": (
            bool(git_commit == attested_commit)
            if attested_commit is not None and git_commit is not None
            else None
        ),
    }


def _case_name(engine: str, n_wires: int, seed: int) -> str:
    return f"{engine}_q{n_wires:02d}_s{seed}"


def _evaluate_case(
    *,
    result: dict[str, Any],
    reference_value: float,
    reference_gradient: Any,
    ground_energy: float,
    target_gap_fraction: float,
    loss_atol: float,
    gradient_atol: float,
) -> dict[str, Any]:
    import numpy as np

    initial_value = float(result["initial_value"])
    initial_gradient = np.asarray(result["initial_gradient"], dtype=np.float64).reshape(
        -1
    )
    reference_gradient = np.asarray(reference_gradient, dtype=np.float64).reshape(-1)
    loss_error = abs(initial_value - reference_value)
    gradient_error = float(np.max(np.abs(initial_gradient - reference_gradient)))
    passed = loss_error <= loss_atol and gradient_error <= gradient_atol
    losses = np.asarray(result["losses"], dtype=np.float64)
    cumulative = np.asarray(result["cumulative_wall_seconds"], dtype=np.float64)
    initial_gap = max(initial_value - ground_energy, 1e-12)
    target = ground_energy + target_gap_fraction * initial_gap
    reached = np.nonzero(losses <= target)[0]
    steps_to_target = int(reached[0] + 1) if reached.size else None
    seconds_to_target = float(cumulative[reached[0]]) if reached.size else None
    initialization_seconds = float(
        result.get("initialization_seconds_outside_steps", 0.0)
    )
    cold_start_seconds_to_target = (
        initialization_seconds + seconds_to_target
        if seconds_to_target is not None
        else None
    )
    steady = (
        float(np.median(result["step_wall_seconds"][5:]))
        if len(result["step_wall_seconds"]) > 5
        else float(np.median(result["step_wall_seconds"]))
    )
    return {
        "correctness": {
            "passed": bool(passed),
            "loss_absolute_error_vs_float64_reference": loss_error,
            "gradient_max_absolute_error_vs_float64_reference": gradient_error,
            "loss_atol": loss_atol,
            "gradient_atol": gradient_atol,
        },
        "initial_value": initial_value,
        "initial_energy_gap": initial_gap,
        "ground_energy": ground_energy,
        "target_energy": float(target),
        "target_gap_fraction": target_gap_fraction,
        "steps_to_target": steps_to_target,
        "seconds_to_target": seconds_to_target,
        "initialization_seconds_outside_steps": initialization_seconds,
        "cold_start_seconds_to_target": cold_start_seconds_to_target,
        "final_loss": float(losses[-1]),
        "final_energy_error": float(losses[-1] - ground_energy),
        "total_wall_seconds": float(result["total_wall_seconds"]),
        "median_steady_step_seconds": steady,
        "initial_final_loss_drop": float(initial_value - losses[-1]),
    }


def _failure_ledgers(entries: list[dict[str, Any]]) -> dict[str, list[str]]:
    return {
        "failures_retained": [
            entry["case"] for entry in entries if entry["status"] != "completed"
        ],
        "correctness_failures": [
            entry["case"]
            for entry in entries
            if entry["status"] == "completed"
            and not entry.get("metrics", {}).get("correctness", {}).get("passed", False)
        ],
    }


def run_campaign(args: argparse.Namespace) -> int:
    import numpy as np

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    cases_dir = output / "cases"
    cases_dir.mkdir()
    references_dir = output / "references"
    references_dir.mkdir()
    wires = tuple(int(value) for value in args.wires.split(","))
    seeds = tuple(int(value) for value in args.seeds.split(","))
    steps = 3 if args.smoke else int(args.steps)
    workload = workload_spec(
        wires=wires,
        layers=args.layers,
        steps=steps,
        learning_rate=args.learning_rate,
        seeds=seeds,
        target_gap_fraction=args.target_gap_fraction,
        precision_profile=args.precision_profile,
    )
    runtime = _runtime_metadata(args.device)
    source = _source_metadata(args.source_commit)
    references: dict[tuple[int, int], dict[str, Any]] = {}
    ground_energies = {n: exact_ground_energy(n) for n in wires}

    started = time.perf_counter()
    for n_wires in wires:
        for seed in seeds:
            initial = initial_parameters(n_wires, args.layers, seed)
            value, gradient = reference_value_and_grad(n_wires, args.layers, initial)
            reference = {
                "n_wires": n_wires,
                "layers": args.layers,
                "seed": seed,
                "value": value,
                "gradient": np.asarray(gradient, dtype=np.float64).reshape(-1).tolist(),
                "ground_energy": ground_energies[n_wires],
                "initial_parameters": np.asarray(initial, dtype=np.float64)
                .reshape(-1)
                .tolist(),
            }
            references[(n_wires, seed)] = reference
            (references_dir / f"q{n_wires:02d}_s{seed}.json").write_text(
                json.dumps(reference, indent=2) + "\n", encoding="utf-8"
            )

    entries: list[dict[str, Any]] = []
    for engine in args.engines:
        for n_wires in wires:
            for seed in seeds:
                name = _case_name(engine, n_wires, seed)
                result_path = cases_dir / f"{name}.json"
                command = [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--worker",
                    "--engine",
                    engine,
                    "--n-wires",
                    str(n_wires),
                    "--layers",
                    str(args.layers),
                    "--steps",
                    str(steps),
                    "--learning-rate",
                    str(args.learning_rate),
                    "--seed",
                    str(seed),
                    "--device",
                    args.device,
                    "--precision-profile",
                    args.precision_profile,
                    "--result",
                    str(result_path),
                ]
                environment = dict(os.environ)
                environment.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
                case_started = time.perf_counter()
                timed_out = False
                try:
                    completed = subprocess.run(
                        command,
                        cwd=REPO_ROOT,
                        capture_output=True,
                        text=True,
                        timeout=float(args.case_timeout_seconds),
                        env=environment,
                    )
                    returncode = completed.returncode
                    stdout_tail = completed.stdout[-2000:]
                    stderr_tail = completed.stderr[-2000:]
                except subprocess.TimeoutExpired as exc:
                    timed_out = True
                    returncode = None
                    stdout_tail = (
                        (exc.stdout or b"").decode("utf-8", "replace")[-2000:]
                        if isinstance(exc.stdout, bytes)
                        else (exc.stdout or "")[-2000:]
                    )
                    stderr_tail = (
                        (exc.stderr or b"").decode("utf-8", "replace")[-2000:]
                        if isinstance(exc.stderr, bytes)
                        else (exc.stderr or "")[-2000:]
                    )
                case_wall = time.perf_counter() - case_started
                entry: dict[str, Any] = {
                    "case": name,
                    "engine": engine,
                    "n_wires": n_wires,
                    "seed": seed,
                    "status": (
                        "completed"
                        if (not timed_out and returncode == 0 and result_path.exists())
                        else ("timeout" if timed_out else "failed")
                    ),
                    "returncode": returncode,
                    "subprocess_wall_seconds": case_wall,
                    "result": (
                        str(result_path.relative_to(output))
                        if result_path.exists()
                        else None
                    ),
                }
                if entry["status"] != "completed":
                    entry["stdout_tail"] = stdout_tail
                    entry["stderr_tail"] = stderr_tail
                else:
                    payload = json.loads(result_path.read_text(encoding="utf-8"))
                    reference = references[(n_wires, seed)]
                    metrics = _evaluate_case(
                        result=payload,
                        reference_value=float(reference["value"]),
                        reference_gradient=np.asarray(
                            reference["gradient"], dtype=np.float64
                        ).reshape(args.layers, n_wires, 3),
                        ground_energy=ground_energies[n_wires],
                        target_gap_fraction=args.target_gap_fraction,
                        loss_atol=args.loss_atol,
                        gradient_atol=args.gradient_atol,
                    )
                    payload["metrics"] = metrics
                    result_path.write_text(
                        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
                    )
                    entry["metrics"] = metrics
                entries.append(entry)
                print(
                    f"[{name}] status={entry['status']} "
                    f"wall={case_wall:.2f}s "
                    f"correct={entry.get('metrics', {}).get('correctness', {}).get('passed')} "
                    f"t_target={entry.get('metrics', {}).get('seconds_to_target')}",
                    flush=True,
                )

    summary = {
        "schema": SCHEMA,
        "campaign": "paper_training_campaign_p0",
        "smoke": bool(args.smoke),
        "workload": workload,
        "workload_sha256": hashlib.sha256(
            json.dumps(workload, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest(),
        "runtime": runtime,
        "source": source,
        "engines": list(args.engines),
        "correctness_gate": {
            "reference": "independent float64 dense state vector with analytic parameter shift",
            "loss_atol": args.loss_atol,
            "gradient_atol": args.gradient_atol,
            "required_before_performance_interpretation": True,
        },
        "timing_protocol": {
            "warmup": "one untimed dummy forward/backward or fused training step per engine",
            "measured_training_seconds": "warm optimizer trajectory only",
            "initialization_seconds": "framework setup plus untimed dummy warmup",
            "cold_start_seconds_to_target": "initialization_seconds plus steady seconds_to_target",
        },
        "cases": entries,
        "campaign_wall_seconds": time.perf_counter() - started,
        **_failure_ledgers(entries),
    }
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                k: summary[k]
                for k in ("schema", "failures_retained", "correctness_failures")
            },
            indent=2,
        )
    )
    return 0 if not summary["failures_retained"] else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--result", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--engine", default="flagquantum_torch")
    parser.add_argument("--engines", nargs="+", default=list(DEFAULT_ENGINES))
    parser.add_argument("--wires", default="8,12")
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--steps", type=int, default=80)
    parser.add_argument("--seeds", default="11,29,47")
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--target-gap-fraction", type=float, default=0.10)
    parser.add_argument("--loss-atol", type=float, default=5e-4)
    parser.add_argument("--gradient-atol", type=float, default=1e-3)
    parser.add_argument("--case-timeout-seconds", type=float, default=1200.0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--precision-profile",
        choices=PRECISION_PROFILES,
        default="fp32",
    )
    parser.add_argument(
        "--source-commit",
        help="Exact commit SHA extracted for measurement; recorded in provenance",
    )
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--n-wires", type=int, default=8)
    parser.add_argument("--seed", type=int, default=11)
    args = parser.parse_args()
    if args.worker:
        if args.result is None:
            parser.error("--result is required in worker mode")
        return run_worker(args)
    if args.output is None:
        parser.error("--output is required")
    return run_campaign(args)


if __name__ == "__main__":
    raise SystemExit(main())
