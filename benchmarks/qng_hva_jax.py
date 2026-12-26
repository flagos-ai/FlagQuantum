"""JAX HVA state/Jacobian adapter for QNG benchmark comparisons."""

from __future__ import annotations

import torch


def _build_jax_hva(
    n_wires: int,
    depth: int,
    values: object,
    *,
    parameterization: str = "bond_resolved_phase",
) -> object:
    """Build the calibration HVA using a JAX parameter proxy."""

    import flagquantum as fq

    circuit = fq.Circuit(n_wires)
    for left in range(0, n_wires - 1, 2):
        circuit.gate("x", left + 1)
        circuit.gate("h", left)
        circuit.gate("cx", (left, left + 1))
        circuit.gate("z", left)
    if parameterization == "shared_parity":
        for layer in range(depth):
            offset = 6 * layer
            for axis, name in enumerate(("rxx", "ryy", "rzz")):
                for parity in (0, 1):
                    theta = values[offset + 2 * axis + parity]
                    for left in range(parity, n_wires - 1, 2):
                        circuit.gate(name, (left, left + 1), theta=theta)
        return circuit
    if parameterization != "bond_resolved_phase":
        raise ValueError(f"unknown HVA parameterization {parameterization!r}")
    per_layer = 3 * (n_wires - 1) + n_wires
    for layer in range(depth):
        offset = layer * per_layer
        for axis, name in enumerate(("rxx", "ryy", "rzz")):
            for left in range(n_wires - 1):
                circuit.gate(
                    name,
                    (left, left + 1),
                    theta=values[offset + axis * (n_wires - 1) + left],
                )
        phase_offset = offset + 3 * (n_wires - 1)
        for qubit in range(n_wires):
            circuit.gate("rz", qubit, theta=values[phase_offset + qubit])
    return circuit


def make_jax_hva_forward(
    n_wires: int,
    depth: int,
    *,
    precision: str = "complex64",
    parameterization: str = "bond_resolved_phase",
):
    """Return a callable mapping torch parameters to (state, row tangents).

    The returned tensors are torch tensors on the parameter device. State is
    shape ``(2**n_wires,)``; tangents is shape ``(n_parameters, 2**n_wires)``.
    ``jax.jacfwd`` is compiled once and reused; DLPack conversions avoid host
    round trips.
    """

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

    jax.config.update("jax_enable_x64", precision == "complex128")

    def state(theta):
        previous = _set_active_jax_compute_dtype(precision)
        try:
            params = jnp.asarray(theta, dtype=_jax_real_dtype())
            circuit = _build_jax_hva(
                n_wires,
                depth,
                _JAXParameterProxy(params),
                parameterization=parameterization,
            )
            return jax_statevector_from_circuit(circuit, n_wires, params)
        finally:
            _set_active_jax_compute_dtype(previous)

    state_jit = jax.jit(state)
    jacobian_jit = jax.jit(jax.jacfwd(state))

    def evaluate(parameters: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        theta = jax.dlpack.from_dlpack(parameters.detach())
        value = state_jit(theta)
        jacobian = jacobian_jit(theta)
        jax.block_until_ready(jacobian)
        state_tensor = torch.utils.dlpack.from_dlpack(value)
        jacobian_tensor = torch.utils.dlpack.from_dlpack(jacobian)
        return state_tensor, jacobian_tensor.T

    return evaluate


__all__ = ("make_jax_hva_forward",)
