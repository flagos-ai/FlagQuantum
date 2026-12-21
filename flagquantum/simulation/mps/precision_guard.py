"""Experimental independent risk check for small balanced MPS forwards."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Any

import torch

from flagquantum.core.ir.circuit import ensure_circuit_ir

from .entrypoints import run_mps
from .precision_prefix import Gate, _prefix_end, run_precision_prefix
from .state import MPSState


@dataclass(frozen=True)
class GuardReport:
    infidelity: float
    norm_delta: float
    prefix: int = 0
    digits: int = 0
    basis: str = ""
    candidate_infidelity: float | None = None
    candidate_norm_delta: float | None = None


def _probe(gates: list[Gate], state: MPSState, cap: int) -> tuple[float, float]:
    """Use a perturbed NumPy trajectory only to decide whether to retry."""
    import numpy as np

    sites = [np.array([1, 0], dtype=np.complex128).reshape(2, 1, 1)] * state.n_qubits

    def step(i: int, op: Any = None) -> None:
        a, b = sites[i : i + 2]
        left_dim, r = a.shape[1], b.shape[2]
        pair = a[:, None] @ b[None, :]
        if op is None:
            pair = pair.swapaxes(0, 1)
        else:
            pair = (op @ pair.reshape(4, -1)).reshape(2, 2, left_dim, r)
        x = pair.transpose(0, 2, 1, 3).reshape(2 * left_dim, 2 * r)
        u, s, v = np.linalg.svd(x, full_matrices=False)
        rank = min(len(s), cap)
        # This deliberate perturbation never enters the returned tensors.
        scale = np.sqrt(np.where(s[:rank] <= 1e-14 * np.linalg.norm(s), 0, s[:rank]))
        sites[i] = (u[:, :rank] * scale).reshape(2, left_dim, rank)
        sites[i + 1] = (
            (v[:rank] * scale[:, None]).reshape(rank, 2, r).transpose(1, 0, 2)
        )

    for wires, matrix in gates:
        op = matrix.detach().cpu().resolve_conj().resolve_neg().numpy()
        if len(wires) == 1:
            i = wires[0]
            sites[i] = np.einsum("pq,qab->pab", op, sites[i])
            continue
        lo, hi = sorted(wires)
        mid = (lo + hi) // 2
        route = (*range(lo, mid), *range(hi - 1, mid, -1))
        for bond in route:
            step(bond)
        if wires[0] != lo:
            op = op.reshape(2, 2, 2, 2).transpose(1, 0, 3, 2).reshape(4, 4)
        step(mid, op)
        for bond in reversed(route):
            step(bond)

    actual = [
        t[0].transpose(0, 1).detach().cpu().resolve_conj().resolve_neg().numpy()
        for t in state.tensors
    ]

    def dot(xs: list[Any], ys: list[Any]) -> complex:
        env = np.ones((1, 1), dtype=np.complex128)
        for a, b in zip(xs, ys, strict=True):
            env = (a.conj().transpose(0, 2, 1) @ env @ b).sum(axis=0)
        return complex(env.item())

    x, y = dot(actual, actual).real, dot(sites, sites).real
    if not (0 < x < math.inf and 0 < y < math.inf):
        raise ArithmeticError("Invalid MPS norm during precision screen")
    overlap = abs(dot(actual, sites)) / math.sqrt(x) / math.sqrt(y)
    return abs(1 - overlap * overlap), abs(x - y)


def run_guarded_mps(
    circuit: Any, cap: int, *, framed: bool = False
) -> tuple[MPSState, GuardReport]:
    """Run a static, zero-input circuit and retry on numerical disagreement.

    The screen is a sensitivity heuristic and cannot certify accuracy.
    All returned trajectories use zero numerical cutoff.
    """
    if (
        type(cap) is not int
        or not 2 <= cap <= 8
        or torch.is_grad_enabled()
        or getattr(circuit, "_inputs", None) is not None
        or getattr(circuit, "bsz", 1) != 1
        or getattr(circuit, "dtype", None) != torch.complex128
        or os.getenv("FQ_TRITON_MPS_JACOBI_DOUBLE") == "roundoff"
        or os.getenv("FQ_MPS_BALANCED_SVD", "auto") not in ("auto", "1")
        or os.getenv("FQ_MPS_FIXED_RANK_QR", "0") not in ("0", "")
    ):
        raise ValueError(
            "Requires single zero-state complex128 balanced no-grad forward"
        )
    ir = ensure_circuit_ir(circuit)
    gates = []
    for g in ir.instructions:
        if (
            g.name != "prebuilt"
            or g.params
            or g.metadata
            or getattr(g, "parameter_slots", ())
        ):
            raise ValueError("Expected static prebuilt gates")
        gates.append((tuple(g.wires), g.matrix))
    _prefix_end(ir.n_wires, gates)
    state = run_mps(circuit, max_bond=cap, cutoff=0.0)
    diff, norm = _probe(gates, state, cap)
    if diff <= 2.5e-6 and norm <= 2.5e-5:
        return state, GuardReport(diff, norm)
    basis = ""
    second_diff = second_norm = None
    if framed:
        from .precision_frames import candidate, parity_gates

        host = [
            (
                w,
                m.detach()
                .to(device="cpu", dtype=torch.complex128)
                .resolve_conj()
                .resolve_neg(),
            )
            for w, m in gates
        ]
        parity = parity_gates(ir.n_wires, host)
        basis = "parity" if parity is not None else "schmidt"
        sequence = parity if parity is not None else host
        trial = candidate(ir.n_wires, sequence, cap, schmidt=parity is None)
        second_diff, second_norm = _probe(sequence, trial, cap)
        if second_diff <= 2.5e-6 and second_norm <= 2.5e-5:
            trial.tensors = [t.to(state.device) for t in trial.tensors]
            return trial, GuardReport(diff, norm, 0, 0, basis, second_diff, second_norm)
    recovered, end, digits = run_precision_prefix(
        ir.n_wires, gates, cap, device=state.device, full=basis == "parity"
    )
    return recovered, GuardReport(
        diff, norm, end, digits, basis, second_diff, second_norm
    )
