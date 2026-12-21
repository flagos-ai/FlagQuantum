"""Experimental independent risk check for small balanced MPS forwards."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Any

import torch

from flagquantum.core.ir.circuit import ensure_circuit_ir

from .entrypoints import run_mps
from .precision_prefix import Gate, _agree, _prefix_end, _run, run_precision_prefix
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

    checkpoint: int = 0
    checkpoint_agreed: bool = False
    checkpoint_infidelity: float | None = None
    checkpoint_norm_delta: float | None = None
    route_cut: str = ""


def _checkpoint(n: int, gates: list[Gate]) -> int:
    """Try the first half-chain crossing in the second two-site run."""
    start = _prefix_end(n, gates, 1)
    stop = _prefix_end(n, gates)
    for i in range(start, stop - 1):
        wires = gates[i][0]
        if len(wires) == 2 and 2 * abs(wires[0] - wires[1]) >= n:
            return i + 1
    return 0


def _host_gates(gates: list[Gate]) -> list[Gate]:
    """Stage uniform accelerator inputs with one synchronous host copy."""
    matrices = [m.detach() for _, m in gates]
    device = matrices[0].device
    if device.type == "cuda" and all(
        m.device == device and m.dtype == torch.complex128 for m in matrices
    ):
        sizes = [m.numel() for m in matrices]
        packed = torch.cat([m.reshape(-1) for m in matrices]).cpu()
        return [
            (w, x.view(m.shape))
            for (w, m), x in zip(gates, packed.split(sizes), strict=True)
        ]
    return [
        (
            w,
            m.detach()
            .to(device="cpu", dtype=torch.complex128)
            .resolve_conj()
            .resolve_neg(),
        )
        for w, m in gates
    ]


def _shadow(gates: list[Gate], n: int, cap: int) -> list[Any]:
    """Use a perturbed NumPy trajectory only to decide whether to retry."""
    import numpy as np

    sites = [np.array([1, 0], dtype=np.complex128).reshape(2, 1, 1)] * n
    return _simulate(gates, sites, cap, perturb=True)


def _simulate(
    gates: list[Gate],
    sites: list[Any],
    cap: int,
    *,
    perturb: bool,
    splits: list[tuple[int, int, int, bool, float]] | None = None,
) -> list[Any]:
    """Advance host diagnostics in physical-first layout, replacing site entries."""
    import numpy as np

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
        if splits is not None:
            tail = float(s[rank:] @ s[rank:])
            splits.append((i, len(s), rank, op is None, tail))
        # This deliberate perturbation never enters the returned tensors.
        kept = s[:rank]
        if perturb:
            kept = np.where(kept <= 1e-14 * np.linalg.norm(s), 0, kept)
        scale = np.sqrt(kept)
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

    return sites


def _probe(
    gates: list[Gate], state: MPSState, cap: int, sites: list[Any] | None = None
) -> tuple[float, float]:
    import numpy as np

    if sites is None:
        sites = _shadow(gates, state.n_qubits, cap)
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
    circuit: Any, cap: int, *, framed: bool = False, routed: bool = False
) -> tuple[MPSState, GuardReport]:
    """Run a static, zero-input circuit and retry on numerical disagreement.

    The screen is a sensitivity heuristic and cannot certify accuracy.
    All returned trajectories use zero numerical cutoff.
    """
    if (
        type(cap) is not int
        or not (2 <= cap <= 8 or cap == 16)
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
    if routed and not framed:
        raise ValueError("Routed precision requires framed screening")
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
    host = _host_gates(gates)
    shadow = _shadow(host, ir.n_wires, cap)
    diff, norm = _probe(host, state, cap, shadow)
    if diff <= 2.5e-6 and norm <= 2.5e-5:
        return state, GuardReport(diff, norm)
    basis = ""
    second_diff = second_norm = None
    checkpoint = 0
    agreed = False
    early_diff = early_norm = None
    if framed:
        from .precision_frames import candidate, parity_gates

        parity = parity_gates(ir.n_wires, host)
        basis = "parity" if parity is not None else "schmidt"
        sequence = parity if parity is not None else host
        trial = candidate(ir.n_wires, sequence, cap, schmidt=parity is None)
        second_diff, second_norm = _probe(
            sequence, trial, cap, shadow if parity is None else None
        )
        if second_diff <= 2.5e-6 and second_norm <= 2.5e-5:
            trial.tensors = [t.to(state.device) for t in trial.tensors]
            return trial, GuardReport(diff, norm, 0, 0, basis, second_diff, second_norm)
        if parity is None:
            checkpoint = _checkpoint(ir.n_wires, host)
            if routed:
                # For a crossing inside the layer try the first routing arm.
                # At the layer boundary keep the central gate in high precision.
                stop = checkpoint or _prefix_end(ir.n_wires, host)
                w = host[stop - 1][0]
                if (
                    len(w) == 2
                    and abs(w[0] - w[1]) >= 2
                    and 2 * abs(w[0] - w[1]) >= ir.n_wires
                ):
                    cut = "left" if checkpoint else "center"
                    mixed = host[:stop] + gates[stop:]
                    low, high = (
                        _run(
                            ir.n_wires, mixed, cap, stop, d, state.device, route_cut=cut
                        )
                        for d in (48, 96)
                    )
                    if _agree(low, high):
                        f, norm_delta = _probe(host, high, cap, shadow)
                        if f <= 2.5e-6 and norm_delta <= 2.5e-5:
                            return high, GuardReport(
                                diff,
                                norm,
                                stop,
                                96,
                                basis,
                                second_diff,
                                second_norm,
                                stop,
                                True,
                                f,
                                norm_delta,
                                cut,
                            )
            if checkpoint:
                # Keep the suffix on its original device. Both checks compare
                # final states, including the same low precision suffix.
                mixed = host[:checkpoint] + gates[checkpoint:]
                low, high = (
                    _run(ir.n_wires, mixed, cap, checkpoint, d, state.device)
                    for d in (48, 96)
                )
                agreed = _agree(low, high)
                early_diff, early_norm = _probe(host, high, cap, shadow)
                if agreed and early_diff <= 2.5e-6 and early_norm <= 2.5e-5:
                    return high, GuardReport(
                        diff,
                        norm,
                        checkpoint,
                        96,
                        basis,
                        second_diff,
                        second_norm,
                        checkpoint,
                        agreed,
                        early_diff,
                        early_norm,
                    )
    end_host = len(host) if basis == "parity" else _prefix_end(ir.n_wires, host, 3)
    mixed = host[:end_host] + gates[end_host:]
    recovered, end, digits = run_precision_prefix(
        ir.n_wires, mixed, cap, device=state.device, full=basis == "parity"
    )
    return recovered, GuardReport(
        diff,
        norm,
        end,
        digits,
        basis,
        second_diff,
        second_norm,
        checkpoint,
        agreed,
        early_diff,
        early_norm,
    )
