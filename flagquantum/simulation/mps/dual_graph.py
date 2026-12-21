"""Experimental captured double-precision MPS forward and sensitivity check."""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass
from typing import Any

import torch

from flagquantum.core.ir.circuit import ensure_circuit_ir

from .controlled import diagonal_cycle_closure, product_swap_rank
from .models import MPSConfig, MPSTruncationRecord
from .precision_guard import run_guarded_mps
from .precision_prefix import Gate, _prefix_end
from .state import MPSState
from .svd_dispatch import _jacobi_launcher
from .wide_projection import _capture_graph


@dataclass(frozen=True)
class GraphReport:
    reason: str
    invalid: int
    infidelity: float | None
    norm_delta: float | None


def _inputs(circuit: Any, cap: int) -> tuple[int, list[Gate]]:
    if (
        torch.is_grad_enabled()
        or torch.is_inference_mode_enabled()
        or type(cap) is not int
        or not 2 <= cap <= 8
        or getattr(circuit, "_inputs", None) is not None
        or getattr(circuit, "bsz", 1) != 1
        or getattr(circuit, "dtype", None) != torch.complex128
    ):
        raise ValueError("Expected one complex128 zero-input circuit under no_grad")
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
    device = gates[0][1].device
    if not device.type == "cuda" or any(
        m.dtype != torch.complex128 or m.device != device for _, m in gates
    ):
        raise ValueError("Expected complex128 gates on one CUDA device")
    return ir.n_wires, gates


def _trajectory(
    n: int,
    gates: list[Gate],
    cap: int,
    zero: torch.Tensor,
    solve: Any,
    product: bool,
    closure: int | None = None,
):
    sites = [zero] * n
    free = set(range(n)) if product else set()
    splits = []
    reports = []

    def step(i: int, op: torch.Tensor | None = None) -> None:
        a, b = sites[i : i + 2]
        rows, cols = 2 * a.shape[0], 2 * b.shape[2]
        full = min(rows, cols)
        rank = min(cap, full, 4 if cycle else cap)
        pair = (a.reshape(rows, -1) @ b.reshape(-1, cols)).reshape(
            rows // 2, 2, 2, cols // 2
        )
        if op is None:
            if free:
                rank = product_swap_rank(
                    free, i, rows // 2, a.shape[2], cols // 2, rank
                )
            pair = pair.transpose(1, 2)
        else:
            free.difference_update((i, i + 1))
            pair = torch.einsum(
                "ij,ljr->lir", op, pair.reshape(rows // 2, 4, cols // 2)
            )
        res = solve(pair.reshape(1, rows, cols), rank, device_report="routing")
        if res is None:
            raise RuntimeError("Unsupported captured Jacobi split")
        left, right, report = res
        sites[i] = left.reshape(rows // 2, 2, rank)
        sites[i + 1] = right.reshape(rank, 2, cols // 2)
        reports.append(report)
        splits.append((i, full, rank, op is None, cycle))

    for index, (w, m) in enumerate(gates):
        cycle = index == closure
        if len(w) == 1:
            sites[w[0]] = m @ sites[w[0]]
            continue
        lo, hi = sorted(w)
        mid = (lo + hi) // 2
        route = (*range(lo, mid), *range(hi - 1, mid, -1))
        for i in route:
            step(i)
        if w[0] != lo:
            m = m.reshape(2, 2, 2, 2).permute(1, 0, 3, 2).reshape(4, 4)
        step(mid, m)
        for i in reversed(route):
            step(i)
    return sites, torch.cat(reports), splits


def _metrics(
    x: list[torch.Tensor], y: list[torch.Tensor], one: torch.Tensor
) -> torch.Tensor:
    def dot(a, b):
        env = one
        for u, v in zip(a, b, strict=True):
            env = u[:, 0].mH @ env @ v[:, 0] + u[:, 1].mH @ env @ v[:, 1]
        return env.reshape(())

    return torch.stack([dot(x, x).real, dot(y, y).real, dot(x, y).abs()])


def _decision(values: list[float], invalid: int) -> GraphReport:
    a, b, c = values
    if not (0 < a < math.inf and 0 < b < math.inf and 0 <= c < math.inf):
        return GraphReport("invalid", invalid, None, None)
    overlap = c / math.sqrt(a) / math.sqrt(b)
    if not math.isfinite(overlap) or overlap > 1 + 1e-8:
        return GraphReport("invalid", invalid, None, None)
    diff = abs(1 - overlap * overlap)
    norm = abs(a - b)
    reason = (
        "invalid"
        if invalid
        else ("disagreement" if diff > 2.5e-6 or norm > 2.5e-5 else "accepted")
    )
    return GraphReport(reason, invalid, diff, norm)


class DualGraph:
    """One explicit CUDA graph per fixed wire sequence, reusable with new values.

    Construct and invoke on the same thread and CUDA stream, under no_grad.
    The perturbed trajectory is discarded. Every failed check invokes the
    existing guarded forward. This is a heuristic, not an accuracy bound.
    With skip_rejected, unchanged rejected gates go directly to a new
    guarded evaluation. With retry_interval > 1, two consecutive failed
    probes route the next retry_interval - 1 forwards to the guard, even
    when parameters change. The first successful probe resumes normal replay.
    No output state is reused.
    """

    def __init__(
        self,
        circuit: Any,
        cap: int,
        *,
        skip_rejected: bool = False,
        retry_interval: int = 1,
    ):
        if type(retry_interval) is not int or retry_interval < 1:
            raise ValueError("retry_interval must be a positive integer")
        self._retry_interval = retry_interval
        self._failures = 0
        self._remaining = 0
        self._skip_rejected = skip_rejected
        self._rejected = False
        self._n, gates = _inputs(circuit, cap)
        self._cap = cap
        self._wires = tuple(w for w, _ in gates)
        self._device = gates[0][1].device
        self._owner = threading.current_thread()
        self._stream = torch.cuda.current_stream(self._device)
        with torch.cuda.device(self._device):
            if torch.cuda.is_current_stream_capturing():
                raise ValueError("Nested CUDA capture")
            self._closure = (
                diagonal_cycle_closure(
                    tuple(ensure_circuit_ir(circuit).instructions), self._n
                )
                if cap > 4
                else None
            )
            self._packed = torch.cat([m.reshape(-1) for _, m in gates])
            self._zero = self._packed.new_tensor([1, 0]).reshape(1, 2, 1)
            self._one = self._packed.new_ones((1, 1))
            views = [
                (w, x.view(m.shape))
                for (w, m), x in zip(
                    gates,
                    self._packed.split([m.numel() for _, m in gates]),
                    strict=True,
                )
            ]
            strict = _jacobi_launcher("complex128")
            perturbed = _jacobi_launcher("complex128", roundoff=True)

            def compute():
                x, r, self._splits = _trajectory(
                    self._n, views, cap, self._zero, strict, True, self._closure
                )
                y, s, _ = _trajectory(
                    self._n, views, cap, self._zero, perturbed, False, self._closure
                )
                self._shapes = [t.shape for t in x]
                metrics = _metrics(x, y, self._one)
                reports = torch.cat([r, s])
                valid = (
                    (reports[:, 0] == 1)
                    & torch.isfinite(reports).all(dim=1)
                    & (reports[:, 2] >= 0)
                )
                info = torch.cat([metrics, (~valid).sum().reshape(1), r[:, 2]])
                return torch.cat([t.reshape(-1) for t in x]), info

            self._graph, self._out = _capture_graph(
                (self._packed, self._zero, self._one), compute
            )

    def __call__(self, circuit: Any) -> tuple[MPSState, GraphReport]:
        n, gates = _inputs(circuit, self._cap)
        if (
            n != self._n
            or tuple(w for w, _ in gates) != self._wires
            or gates[0][1].device != self._device
            or self._owner is not threading.current_thread()
            or self._stream != torch.cuda.current_stream(self._device)
        ):
            raise ValueError("Graph topology, thread, device or stream changed")
        with torch.cuda.device(self._device):
            if torch.cuda.is_current_stream_capturing():
                raise ValueError("Nested CUDA capture")
            if self._remaining:
                state, _ = run_guarded_mps(circuit, self._cap, framed=True)
                self._remaining -= 1
                return state, GraphReport("backoff", 0, None, None)
            if (
                self._closure is not None
                and diagonal_cycle_closure(
                    tuple(ensure_circuit_ir(circuit).instructions), n
                )
                != self._closure
            ):
                return run_guarded_mps(circuit, self._cap, framed=True)[0], GraphReport(
                    "structure", 0, None, None
                )
            buffers = [m.reshape(-1) for _, m in gates]
            if self._skip_rejected and self._rejected:
                fresh = torch.cat(buffers)
                if torch.equal(self._packed, fresh):
                    return run_guarded_mps(circuit, self._cap, framed=True)[
                        0
                    ], GraphReport("prior_rejection", 0, None, None)
                self._packed.copy_(fresh)
            else:
                torch.cat(buffers, out=self._packed)
            self._rejected = False
            self._graph.replay()
            packed, info = self._out
            values = info.tolist()
            decision = _decision(values[:3], int(values[3]))
            if decision.reason != "accepted":
                self._rejected = True
                self._failures = min(self._failures + 1, 2)
                if self._failures == 2:
                    self._remaining = self._retry_interval - 1
                return run_guarded_mps(circuit, self._cap, framed=True)[0], decision
            self._failures = 0
            # Copy once so later replays cannot overwrite a returned state.
            parts = packed.clone().split([s.numel() for s in self._shapes])
            state = MPSState(
                [t.view(1, *s) for t, s in zip(parts, self._shapes, strict=True)],
                config=MPSConfig(max_bond=self._cap),
            )
            state.svd_gradient_method = "none"
            state.local_swap_count = sum(int(x[3]) for x in self._splits)
            state.eager_two_site_regions = len(self._splits)
            state.orthogonality_center = self._splits[-1][0] + 1
            for (bond, full, rank, _, cycle), tail in zip(
                self._splits, values[4:], strict=True
            ):
                reduced = rank < min(full, self._cap)
                product = reduced and not cycle
                state.cycle_rank_count += int(reduced and cycle)
                state.product_rank_count += int(product)
                if rank < full:
                    state.truncation_records.append(
                        MPSTruncationRecord(
                            bond,
                            rank,
                            full,
                            tail,
                            self._cap,
                            0.0,
                            (
                                "product_rank"
                                if product
                                else "cycle_rank" if reduced else "two_site"
                            ),
                        )
                    )
                    if tail > 0:
                        state.truncation_errors.append(tail)
            return state, decision
