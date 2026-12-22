"""Experimental captured double-precision MPS forward and sensitivity check."""

from __future__ import annotations

import math
import threading
from contextlib import nullcontext
from dataclasses import dataclass, replace
from functools import partial
from typing import Any

import torch

from flagquantum.core.ir.circuit import ensure_circuit_ir

from .controlled import diagonal_cycle_closure, product_swap_rank
from .graph_parity import ParityFrame
from .models import MPSConfig, MPSTruncationRecord
from .precision_guard import run_guarded_mps
from .precision_prefix import Gate, _prefix_end
from .state import MPSState
from .svd_dispatch import _jacobi_launcher
from .wide_projection import _capture_graph, _capture_probe_stream


@dataclass(frozen=True)
class GraphReport:
    reason: str
    invalid: int
    infidelity: float | None
    norm_delta: float | None
    screened: int = 0


def _inputs(circuit: Any, cap: int) -> tuple[int, list[Gate]]:
    if (
        torch.is_grad_enabled()
        or torch.is_inference_mode_enabled()
        or type(cap) is not int
        or not (2 <= cap <= 8 or cap == 16)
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


def _checkpoint(wires: tuple[tuple[int, ...], ...]) -> int:
    """Stop at a gate boundary after about 64 splits on long routes."""
    count = stop = prefix = 0
    for index, w in enumerate(wires, 1):
        if len(w) == 2:
            count += 2 * abs(w[1] - w[0]) - 1
            if not stop and count >= 64:
                stop = index
                prefix = count
    return stop if count >= 128 and count - prefix >= 32 else 0


def _invalid(reports: torch.Tensor, *, screen: bool = False) -> torch.Tensor:
    eligible = reports[:, 0] == 1
    if screen:
        eligible = eligible | ((reports[:, 0] == 2) & (reports[:, 1] > 0))
    valid = eligible & torch.isfinite(reports).all(dim=1) & (reports[:, 2] >= 0)
    return (~valid).sum().reshape(1)


def _adjacent_end(sites, gates, begin, closure):
    """Maximal contiguous run of disjoint forward pairs with equal shapes."""
    used = set()
    shapes = None
    end = begin
    while end < min(len(gates), begin + 65535) and end != closure:
        w = gates[end][0]
        if len(w) != 2 or w[1] != w[0] + 1 or not used.isdisjoint(w):
            break
        current = (sites[w[0]].shape, sites[w[1]].shape)
        if shapes is not None and current != shapes:
            break
        shapes = current
        used.update(w)
        end += 1
    return end


def _split_shapes(
    n: int, wires: tuple[tuple[int, ...], ...], cap: int, closure: int | None
) -> set[tuple[int, int]]:
    """Predict matrix dimensions without running either numerical trajectory.

    Grouping disjoint gates preserves each bond's incoming dimensions.
    A product SWAP may shrink only the strict leg, so trace both legs.
    The result is only a compilation hint. Replay still uses actual shapes.
    """
    shapes = set()
    for product in (False, True):
        dims = [1] * (n + 1)
        free = set(range(n)) if product else set()
        for index, w in enumerate(wires):
            if len(w) == 1:
                continue
            lo, hi = sorted(w)
            mid = (lo + hi) // 2
            route = (*range(lo, mid), *range(hi - 1, mid, -1))
            limit = min(cap, 4) if index == closure else cap
            for i in (*route, mid, *reversed(route)):
                left, middle, right = dims[i : i + 3]
                shapes.add((2 * left, 2 * right))
                rank = min(2 * left, 2 * right, limit)
                if i == mid:
                    free.difference_update((i, i + 1))
                elif free:
                    rank = product_swap_rank(free, i, left, middle, right, rank)
                dims[i + 1] = rank
    return shapes


def _trajectory(
    n: int,
    gates: list[Gate],
    cap: int,
    zero: torch.Tensor,
    solve: Any,
    product: bool,
    closure: int | None = None,
    *,
    initial: list[torch.Tensor] | None = None,
    untouched: set[int] | None = None,
    start: int = 0,
    screen: bool = False,
    group_bonds: bool = False,
    fuse_layout: bool = False,
):
    sites = [zero] * n if initial is None else list(initial)
    free = (set(range(n)) if product else set()) if untouched is None else untouched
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
            if not fuse_layout:
                pair = pair.transpose(1, 2)
        else:
            free.difference_update((i, i + 1))
            pair = torch.einsum(
                "ij,ljr->lir", op, pair.reshape(rows // 2, 4, cols // 2)
            )
            if fuse_layout:
                pair = pair.transpose(0, 1)
        layout = "swap" if op is None else "physical"
        res = solve(
            pair.reshape(1, rows, cols),
            rank,
            device_report="screened" if screen else "routing",
            **({"pair_layout": layout} if fuse_layout else {}),
        )
        if res is None:
            raise RuntimeError("Unsupported captured Jacobi split")
        left, right, report = res
        sites[i] = left.reshape(rows // 2, 2, rank)
        sites[i + 1] = right.reshape(rank, 2, cols // 2)
        reports.append(report)
        splits.append((i, full, rank, op is None, cycle))

    def group(run):
        indices = [w[0] for w, _ in run]
        count = len(run)
        a = torch.stack([sites[i] for i in indices])
        b = torch.stack([sites[i + 1] for i in indices])
        ldim, rdim = a.shape[1], b.shape[3]
        rows, cols = 2 * ldim, 2 * rdim
        full = min(rows, cols)
        rank = min(full, cap)
        pair = torch.bmm(a.reshape(count, rows, -1), b.reshape(count, -1, cols))
        physical = pair.reshape(count, ldim, 4, rdim).transpose(1, 2)
        ops = torch.stack([op for _, op in run])
        updated = torch.bmm(ops, physical.reshape(count, 4, -1))
        if not fuse_layout:
            updated = updated.reshape(count, 4, ldim, rdim).transpose(1, 2)
        matrices = updated.reshape(count, rows, cols)
        result = solve(
            matrices,
            rank,
            device_report="screened" if screen else "routing",
            independent_bonds=True,
            **({"pair_layout": "physical"} if fuse_layout else {}),
        )
        if result is None:
            raise RuntimeError("Unsupported independent Jacobi splits")
        left, right, report = result
        reports.append(report)
        for i, x, y in zip(indices, left.unbind(), right.unbind(), strict=True):
            free.difference_update((i, i + 1))
            sites[i] = x.reshape(ldim, 2, rank)
            sites[i + 1] = y.reshape(rank, 2, rdim)
            splits.append((i, full, rank, False, False))

    offset = 0
    local_closure = None if closure is None else closure - start
    while offset < len(gates):
        w, m = gates[offset]
        if group_bonds and len(w) == 2:
            end = _adjacent_end(sites, gates, offset, local_closure)
            if end - offset >= 2:
                group(gates[offset:end])
                offset = end
                continue
        cycle = offset == local_closure
        offset += 1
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


def _phase_probe(packed: torch.Tensor, views: list[Gate]) -> list[Gate]:
    """Change rounding in the discarded trajectory, never in the returned one.

    Multiplying each gate by a unit complex scalar changes the exact state
    by a global phase. The absolute overlap ignores it. A non-axis-aligned
    phase also perturbs arithmetic when neither solver drops tiny values.
    """
    phased = packed * (0.6 + 0.8j)
    chunks = phased.split([m.numel() for _, m in views])
    return [(w, x.view_as(m)) for (w, m), x in zip(views, chunks, strict=True)]


def _metrics(
    x: list[torch.Tensor],
    y: list[torch.Tensor],
    one: torch.Tensor,
    *,
    fused_physical: bool = False,
) -> torch.Tensor:
    def dot(a, b):
        env = one
        for u, v in zip(a, b, strict=True):
            if fused_physical:
                # Sum the physical and left indices in a single product.
                # The two trajectories need not have equal bond dimensions.
                tmp = env @ v.flatten(1)
                env = u.flatten(0, 1).mH @ tmp.reshape(-1, v.size(2))
                continue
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
    With early_check, long routes check a strict prefix before lazily
    capturing the remaining work. A failed prefix reports only its own
    invalid splits. With overlap_probe the discarded trajectory runs
    on a side stream within the graph and overlap checks contract both
    physical components together. With sweep_peak the shared solver
    checks the maximum residual once per full sweep. With fuse_layout the
    solver reads pair storage directly. No output state is reused.
    """

    def __init__(
        self,
        circuit: Any,
        cap: int,
        *,
        skip_rejected: bool = False,
        retry_interval: int = 1,
        early_check: bool = False,
        routed: bool = False,
        screen_tails: bool = False,
        overlap_probe: bool = False,
        group_bonds: bool = False,
        shared_jacobi: bool = False,
        sweep_peak: bool = False,
        fuse_layout: bool = False,
        parallel_compile: bool = False,
    ):
        if type(retry_interval) is not int or retry_interval < 1:
            raise ValueError("retry_interval must be a positive integer")
        if sweep_peak and not shared_jacobi:
            raise ValueError("Sweep peak requires shared Jacobi")
        if fuse_layout and not shared_jacobi:
            raise ValueError("Fused layout requires shared Jacobi")
        self._fuse_layout = fuse_layout
        self._sweep_peak = sweep_peak
        if parallel_compile and not shared_jacobi:
            raise ValueError("Parallel compilation requires shared Jacobi")
        self._routed = routed
        self._screen = screen_tails
        self._overlap_probe = overlap_probe
        self._group_bonds = group_bonds
        self._shared_jacobi = shared_jacobi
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
            # Keep the original buffer for exact rejected-input matching.
            # Plans with cycle-specific rank bounds use the original basis.
            self._frame = (
                ParityFrame.prepare(self._n, gates, self._packed) if cap <= 4 else None
            )
            self._active = (
                self._frame.active if self._frame is not None else self._packed
            )
            self._zero = self._packed.new_tensor([1, 0]).reshape(1, 2, 1)
            self._one = self._packed.new_ones((1, 1))
            self._views = [
                (w, x.view(m.shape))
                for (w, m), x in zip(
                    gates,
                    self._active.split([m.numel() for _, m in gates]),
                    strict=True,
                )
            ]
            self._stop = _checkpoint(self._wires) if early_check else 0
            self._graph = None
            if parallel_compile:
                from ..kernels.triton.mps.jacobi import warm_shared_jacobi

                shapes = _split_shapes(self._n, self._wires, cap, self._closure)
                warm_shared_jacobi(
                    shapes, self._device, sweep_peak=sweep_peak, fuse_layout=fuse_layout
                )
            if self._stop:
                self._capture_prefix()
            else:
                self._capture_rest()

    def _solver(self, *, roundoff: bool = False):
        solve = _jacobi_launcher("complex128", roundoff=roundoff)
        if self._sweep_peak:
            return partial(solve, shared_jacobi=True, sweep_peak=True)
        return partial(solve, shared_jacobi=True) if self._shared_jacobi else solve

    def _capture_prefix(self):
        strict = self._solver()

        def compute():
            if self._frame is not None:
                self._frame.refresh(self._packed)
            # Warmup and capture each need a fresh product-label set.
            free = set(range(self._n))
            x, r, splits = _trajectory(
                self._n,
                self._views[: self._stop],
                self._cap,
                self._zero,
                strict,
                True,
                self._closure,
                untouched=free,
                group_bonds=self._group_bonds,
                fuse_layout=self._fuse_layout,
                screen=self._screen,
            )
            self._free = free
            self._prefix_splits = splits
            return x, r, _invalid(r, screen=self._screen)

        self._prefix_graph, self._prefix = _capture_graph(
            (self._packed, self._zero, *self._frame_buffers()), compute
        )

    def _frame_buffers(self):
        return self._frame.buffers() if self._frame is not None else ()

    def _capture_rest(self):
        strict = self._solver()
        perturbed = self._solver(roundoff=True)
        frozen = (self._packed, self._zero, self._one, *self._frame_buffers())
        if self._stop:
            frozen = (*frozen, *self._prefix[0], self._prefix[1])

        # Allocate during warmup on the actual capture stream. CUDA stream
        # pools can hand out the caller's stream again after wrapping.
        probe = None

        def compute():
            nonlocal probe
            main = torch.cuda.current_stream(self._device)
            if self._overlap_probe and probe is None:
                probe = _capture_probe_stream(main)
            if self._frame is not None and not self._stop:
                self._frame.refresh(self._packed)
            # Record the fork after any frame refresh, before the strict
            # suffix. Neither trajectory changes the shared gate storage.
            if probe is not None:
                probe.wait_stream(main)
            try:
                x, r, splits = _trajectory(
                    self._n,
                    self._views[self._stop :],
                    self._cap,
                    self._zero,
                    strict,
                    True,
                    self._closure,
                    initial=self._prefix[0] if self._stop else None,
                    untouched=self._free.copy() if self._stop else None,
                    start=self._stop,
                    group_bonds=self._group_bonds,
                    fuse_layout=self._fuse_layout,
                    screen=self._screen,
                )
                if self._stop:
                    r = torch.cat([self._prefix[1], r])
                    splits = self._prefix_splits + splits
                self._splits = splits
                with torch.cuda.stream(probe) if probe is not None else nullcontext():
                    y, s, _ = _trajectory(
                        self._n,
                        _phase_probe(self._active, self._views),
                        self._cap,
                        self._zero,
                        perturbed,
                        False,
                        self._closure,
                        group_bonds=self._group_bonds,
                        fuse_layout=self._fuse_layout,
                    )
            finally:
                if probe is not None:
                    main.wait_stream(probe)
            if probe is not None:
                # Protect side-stream allocations while the capture stream
                # reads them, including the uncaptured warmup.
                for tensor in (*y, s):
                    tensor.record_stream(main)
            self._shapes = [t.shape for t in x]
            metrics = _metrics(x, y, self._one, fused_physical=self._overlap_probe)
            if self._frame is not None:
                # Both trajectories share the frame, so their absolute overlap
                # is invariant. Only the returned sites need to be restored.
                x = [self._frame.restore @ site for site in x]
            if self._screen:
                bad = _invalid(r, screen=True) + _invalid(s)
                count = (r[:, 0] == 2).sum().reshape(1)
                info = torch.cat([metrics, bad, r[:, 2], count])
            else:
                info = torch.cat([metrics, _invalid(torch.cat([r, s])), r[:, 2]])
            return torch.cat([t.reshape(-1) for t in x]), info

        self._graph, self._out = _capture_graph(frozen, compute)

    def _guard(self, circuit: Any):
        return run_guarded_mps(circuit, self._cap, framed=True, routed=self._routed)

    def _backoff(self, circuit: Any):
        return self._guard(circuit)

    def _preview(self, gates: list[Gate]) -> tuple[MPSState, GraphReport] | None:
        """Optionally return a verified retry before the first suffix capture."""
        return None

    def _record_rejection(self) -> None:
        self._rejected = True
        self._failures = min(self._failures + 1, 2)
        if self._failures == 2:
            self._remaining = self._retry_interval - 1

    def _reject(
        self, circuit: Any, decision: GraphReport
    ) -> tuple[MPSState, GraphReport]:
        self._record_rejection()
        return self._guard(circuit)[0], decision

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
                state, _ = self._backoff(circuit)
                self._remaining -= 1
                return state, GraphReport("backoff", 0, None, None)
            if (
                self._closure is not None
                and diagonal_cycle_closure(
                    tuple(ensure_circuit_ir(circuit).instructions), n
                )
                != self._closure
            ):
                return self._guard(circuit)[0], GraphReport("structure", 0, None, None)
            buffers = [m.reshape(-1) for _, m in gates]
            if self._skip_rejected and self._rejected:
                fresh = torch.cat(buffers)
                if torch.equal(self._packed, fresh):
                    return self._guard(circuit)[0], GraphReport(
                        "prior_rejection", 0, None, None
                    )
                self._packed.copy_(fresh)
            else:
                torch.cat(buffers, out=self._packed)
            self._rejected = False
            if self._stop:
                self._prefix_graph.replay()
                bad = int(self._prefix[2].item())
                if bad:
                    return self._reject(
                        circuit, GraphReport("invalid", bad, None, None)
                    )
                if self._graph is None:
                    verified = self._preview(gates)
                    if verified is not None:
                        self._record_rejection()
                        return verified
                    self._capture_rest()
            self._graph.replay()
            packed, info = self._out
            values = info.tolist()
            decision = _decision(values[:3], int(values[3]))
            if self._screen:
                decision = replace(decision, screened=int(values.pop()))
            if decision.reason != "accepted":
                return self._reject(circuit, decision)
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
