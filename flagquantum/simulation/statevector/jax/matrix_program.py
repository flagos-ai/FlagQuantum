"""Dense JAX state evolution over already constructed gate matrices."""

from __future__ import annotations

from typing import Any

from flagquantum.simulation.numerics.jax import _jax_apply_matrix


def evolve_matrix_program(
    parts: tuple[Any, ...],
    *,
    qubits: tuple[tuple[int, ...], ...],
    n_qubits: int,
    dtype: Any,
) -> Any:
    """Return real/imaginary state components for a real-valued VJP contract."""
    import jax.numpy as jnp

    state = jnp.zeros(2**n_qubits, dtype=dtype).at[0].set(1)
    for matrix_parts, gate_wires in zip(parts, qubits, strict=True):
        matrix = matrix_parts[..., 0] + 1j * matrix_parts[..., 1]
        state = _jax_apply_matrix(state, matrix, gate_wires, n_qubits, "highest")
    return jnp.stack((state.real, state.imag), axis=-1)
