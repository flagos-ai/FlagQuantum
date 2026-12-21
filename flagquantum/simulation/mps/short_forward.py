"""Opt-in hybrid forward for short, low-bond jobs without graph capture."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch

from .dual_graph import GraphReport, _inputs
from .models import MPSConfig, MPSTruncationRecord
from .precision_frames import candidate, parity_gates
from .precision_guard import _host_gates, _probe, _shadow, _simulate, run_guarded_mps
from .precision_prefix import Gate
from .state import MPSState


def _host_forward(gates: list[Gate], n: int, cap: int) -> MPSState:
    sites = [np.array([1, 0], dtype=np.complex128).reshape(2, 1, 1)] * n
    splits = []
    _simulate(gates, sites, cap, perturb=False, splits=splits)
    state = MPSState(
        [torch.from_numpy(x.transpose(1, 0, 2)).unsqueeze(0) for x in sites],
        config=MPSConfig(max_bond=cap),
    )
    state.svd_gradient_method = "none"
    state.local_swap_count = sum(int(s[3]) for s in splits)
    state.eager_two_site_regions = len(splits)
    state.orthogonality_center = splits[-1][0] + 1
    for bond, full, rank, _, tail in splits:
        if rank < full:
            state.truncation_records.append(
                MPSTruncationRecord(bond, rank, full, tail, cap, 0.0, "two_site")
            )
            if tail > 0:
                state.truncation_errors.append(tail)
    return state


class ShortForward:
    """Refresh CUDA gates each call, run two CPU trajectories, return CUDA sites.

    Requires the same static prebuilt inputs as DualGraph. The sensitivity
    check is heuristic. Rejected calls use the regular guarded implementation.
    """

    def __init__(self, circuit: Any, cap: int):
        self._n, gates = _inputs(circuit, cap)
        self._cap = cap
        self._device = gates[0][1].device
        self._wires = tuple(w for w, _ in gates)

    def __call__(self, circuit: Any) -> tuple[MPSState, GraphReport]:
        n, gates = _inputs(circuit, self._cap)
        if (
            n != self._n
            or gates[0][1].device != self._device
            or tuple(w for w, _ in gates) != self._wires
        ):
            raise ValueError("Circuit topology or device changed")
        host = _host_gates(gates)
        try:
            # A phase perturbation in the original basis can reproduce the
            # same roundoff-induced mixing of parity sectors in both runs.
            # Preserve the disconnected support on the strict trajectory.
            parity = parity_gates(n, host)
            if parity is None:
                state = _host_forward(host, n, self._cap)
                sequence = host
            else:
                state = candidate(n, parity, self._cap, schmidt=False)
                sequence = parity
            shifted = [(w, m * (0.6 + 0.8j)) for w, m in sequence]
            shadow = _shadow(shifted, n, self._cap)
            diff, norm = _probe(sequence, state, self._cap, shadow)
            if not math.isfinite(diff) or not math.isfinite(norm):
                raise ArithmeticError("Invalid overlap")
        except (ArithmeticError, np.linalg.LinAlgError):
            report = GraphReport("invalid", 1, None, None)
        else:
            if diff <= 2.5e-6 and norm <= 2.5e-5:
                tensors = state.tensors
                packed = torch.cat([x.reshape(-1) for x in tensors]).to(self._device)
                parts = packed.split([x.numel() for x in tensors])
                state.tensors[:] = [
                    y.view(x.shape) for x, y in zip(tensors, parts, strict=True)
                ]
                return state, GraphReport("accepted", 0, diff, norm)
            report = GraphReport("disagreement", 0, diff, norm)
        recovered, _ = run_guarded_mps(circuit, self._cap, framed=True, routed=True)
        return recovered, report
