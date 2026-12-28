"""Second-order product formula on the vectorized density hierarchy."""

from __future__ import annotations

from collections.abc import Callable

import torch

from flagquantum.errors import ExecutionError
from flagquantum.simulation.mps.state import MPSState
from flagquantum.simulation.numerics.pauli_lcu import ProjectedBlock
from flagquantum.simulation.numerics.postselection import project_dense, project_mps

from .density import EncodedDensity
from .encoding import compile_interval, terms
from .evolution import Problem


def evolve_circuit(
    problem: Problem,
    representation: str,
    lower: (
        Callable[[tuple[ProjectedBlock, ...]], tuple[ProjectedBlock, ...]] | None
    ) = None,
) -> tuple[torch.Tensor, torch.Tensor, int, torch.Tensor | None]:
    """Carry the conditional state between intervals and restore the LCU scales."""
    rho = problem.initial
    d = rho.size(-1)
    batch = rho.numel() // (d * d)
    auxiliary_bits = (problem.auxiliary_count - 1).bit_length()
    initial = rho.reshape(batch, -1)
    norms = torch.linalg.vector_norm(initial, dim=1)
    initial = initial / norms[:, None]
    log_norm = norms.log()
    state: torch.Tensor | MPSState | EncodedDensity
    if representation == "mps":
        data = MPSState.from_statevector(initial, 2 * (d.bit_length() - 1))
        empty = MPSState.zero(
            auxiliary_bits, bsz=batch, device=rho.device, dtype=rho.dtype
        )
        state = MPSState([*empty.tensors, *data.tensors])
    else:
        state = torch.nn.functional.pad(
            initial, (0, ((1 << auxiliary_bits) - 1) * d * d)
        )
    if representation == "density_matrix":
        assert isinstance(state, torch.Tensor)
        state = EncodedDensity.prepare(state, lower is not None)
    words = terms(problem)
    trajectory = [rho]
    log_weights = []
    cache: dict[float, tuple[ProjectedBlock, ...]] = {}
    for duration in problem.times.diff().tolist():
        if duration not in cache:
            # Bound cached plans on irregular grids.
            if len(cache) == 8:
                cache.pop(next(iter(cache)))
            blocks = compile_interval(words, duration)
            cache[duration] = blocks if lower is None else lower(blocks)
        log_mass = torch.zeros_like(log_norm)
        for block in cache[duration]:
            if isinstance(state, EncodedDensity):
                p = state.project(block.circuit)
            elif isinstance(state, MPSState):
                state, p = project_mps(state, block.circuit)
            else:
                state, p = project_dense(
                    state, block.circuit, network=representation == "tensor_network"
                )
            logp = p.log()
            log_mass = log_mass + logp
            log_norm = log_norm + block.log_scale + logp / 2
        log_weights.append(log_mass.reshape(rho.shape[:-2]))
        if isinstance(state, EncodedDensity):
            trajectory.append(state.vacuum(d, log_norm).reshape_as(rho))
            continue
        vacuum = (
            state.amplitudes(list(range(d * d)))
            if isinstance(state, MPSState)
            else state[:, : d * d]
        )
        trajectory.append((vacuum * log_norm.exp()[:, None]).reshape_as(rho))
    physical = torch.stack(trajectory)
    if not torch.isfinite(physical).all():
        raise ExecutionError("nonfinite circuit evolution; refine the output grid")
    logs = (
        torch.stack(log_weights)
        if log_weights
        else rho.real.new_empty((0, *rho.shape[:-2]))
    )
    encoded = None
    if isinstance(state, EncodedDensity):
        encoded = state.matrix if rho.ndim == 3 else state.matrix[0]
    return physical, logs, len(words), encoded
