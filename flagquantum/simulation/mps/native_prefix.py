"""Opt-in native precision retry for ordered disjoint first-layer preparations."""

import ctypes as ct
import math
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from flagquantum.simulation.mps.models import MPSConfig, MPSTruncationRecord
from flagquantum.simulation.mps.precision_prefix import _prefix_end
from flagquantum.simulation.mps.state import MPSState

from .dual_graph import DualGraph, GraphReport, _inputs
from .precision_guard import _checkpoint, _host_gates, _probe, _shadow, _simulate
from .precision_prefix import _agree


@lru_cache(maxsize=4)
def _load(path):
    lib = ct.CDLL(str(Path(path).resolve(strict=True)))
    ip = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
    cp = np.ctypeslib.ndpointer(np.complex128, flags="C_CONTIGUOUS")
    lib.fq_prefix_v1.argtypes = [ct.c_int] * 3 + [
        ip,
        cp,
        ct.c_int,
        cp,
        ip,
        np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS"),
        ct.c_int,
    ]
    lib.fq_prefix_v1.restype = ct.c_int

    return lib.fq_prefix_v1


def _run_native(solve, n, gates, cap, end, digits, *, route_cut):
    """Run the prefix in GMP, then resume the pending route in complex128."""
    if not (
        type(n) is int
        and 2 <= n <= 1024
        and type(cap) is int
        and (2 <= cap <= 8 or cap == 16)
        and type(end) is int
        and 0 < end <= min(len(gates), 65536)
        and digits in (48, 96)
        and route_cut in ("left", "center")
    ):
        raise ValueError("Invalid native precision plan")
    _prefix_end(n, gates)
    w = gates[end - 1][0]
    if len(w) != 2 or abs(w[0] - w[1]) < 2:
        raise ValueError("Expected remote cut")
    ops = np.zeros((end, 16), np.complex128)
    ws = np.full((end, 2), -1, np.int32)
    splits = []
    dims = [1] * (n + 1)
    pending = []

    def routes(w):
        lo, hi = sorted(w)
        mid = (lo + hi) // 2
        return list(range(lo, mid)), list(range(hi - 1, mid, -1)), mid

    for j, (w, x) in enumerate(gates[:end]):
        ws[j, : len(w)] = w
        ops[j, : x.numel()] = x.numpy().reshape(-1)
        if len(w) == 1:
            continue
        left, right, mid = routes(w)
        steps = (
            [(i, True) for i in left + right]
            + [(mid, False)]
            + [(i, True) for i in reversed(left + right)]
        )
        if j == end - 1:
            stop = len(left) if route_cut == "left" else len(left + right) + 1
            pending = steps[stop:]
            steps = steps[:stop]
        for i, swap in steps:
            r = 2 * min(dims[i], dims[i + 2])
            dims[i + 1] = min(cap, r)
            splits.append((i, swap, r))
    if not np.isfinite(ops).all():
        raise ValueError("Nonfinite prefix")
    dest = np.empty(n * 2 * cap * cap, np.complex128)
    widths = np.empty(n, np.int32)
    tails = np.empty(len(splits))
    count = solve(
        n,
        cap,
        end,
        ws,
        ops,
        {"left": 1, "center": 2}[route_cut],
        dest,
        widths,
        tails,
        digits,
    )
    if not np.isfinite(tails).all() or count != len(splits) or list(widths) != dims[1:]:
        raise ArithmeticError("Invalid native prefix")
    sites = []
    start = 0
    for left, r in zip(dims[:-1], dims[1:], strict=True):
        sites.append(
            dest[start : start + 2 * left * r].reshape(left, 2, r).transpose(1, 0, 2)
        )
        start += 2 * left * r
    if not np.isfinite(dest[:start]).all():
        raise ArithmeticError("Nonfinite prefix result")
    losses = list(tails)

    def step(i, op):
        a, b = sites[i : i + 2]
        left, r = a.shape[1], b.shape[2]
        pair = a[:, None] @ b[None, :]
        if op is None:
            pair = pair.swapaxes(0, 1)
        else:
            pair = (op @ pair.reshape(4, -1)).reshape(2, 2, left, r)
        x = pair.transpose(0, 2, 1, 3).reshape(2 * left, 2 * r)
        u, s, v = np.linalg.svd(x, full_matrices=False)
        scale = np.sqrt(s[:cap])
        sites[i] = (u[:, :cap] * scale).reshape(2, left, -1)
        sites[i + 1] = (v[:cap] * scale[:, None]).reshape(-1, 2, r).transpose(1, 0, 2)
        losses.append(float(s[cap:] @ s[cap:]))
        splits.append((i, op is None, len(s)))

    def orient(w, x):
        a = x.numpy()
        return (
            a
            if w[0] < w[1]
            else a.reshape(2, 2, 2, 2).transpose(1, 0, 3, 2).reshape(4, 4)
        )

    for i, swap in pending:
        step(i, None if swap else orient(*gates[end - 1]))
    for w, x in gates[end:]:
        if len(w) == 1:
            sites[w[0]] = np.einsum("pq,qab->pab", x.numpy(), sites[w[0]])
        else:
            left, r, i = routes(w)
            for k in left + r:
                step(k, None)
            step(i, orient(w, x))
            for k in reversed(left + r):
                step(k, None)
    tensors = [
        torch.from_numpy(np.ascontiguousarray(a.transpose(1, 0, 2))).unsqueeze(0)
        for a in sites
    ]
    state = MPSState(tensors, config=MPSConfig(max_bond=cap))
    state.local_swap_count = sum(s[1] for s in splits)
    state.eager_two_site_regions = len(splits)
    state.orthogonality_center = splits[-1][0] + 1
    state.truncation_records.extend(
        MPSTruncationRecord(i, cap, r, float(z), cap, 0.0)
        for (i, _, r), z in zip(splits, losses, strict=True)
        if r > cap
    )
    state.truncation_errors.extend(
        x.discarded_weight for x in state.truncation_records if x.discarded_weight > 0
    )
    state.svd_gradient_method = "none"
    return state


def schmidt(n, gates):
    """Change first-layer local frames on a zero-input disjoint matching."""
    if [w for w, _ in gates[:n]] != [(j,) for j in range(n)]:
        raise ValueError("Expected ordered preparation")
    result = list(gates)
    frames = {}
    stop = n
    for w, m in gates[n:]:
        if len(w) == 1:
            break
        a, b = w
        if a == b or a in frames or b in frames:
            raise ValueError("Expected disjoint pairs")
        # Those sites are still product states. The first column alone is
        # occupied. Use Schmidt weights in that column and complete a
        # scaled unitary on the unoccupied columns.
        state = m @ torch.kron(gates[a][1][:, 0], gates[b][1][:, 0])
        u, s, vh = torch.linalg.svd(state.reshape(2, 2))
        frames[a], frames[b] = u, vh.T
        for q in w:
            result[q] = ((q,), torch.eye(2, dtype=m.dtype))
        op = torch.eye(4, dtype=m.dtype) * torch.linalg.vector_norm(s)
        op[0, 0] = op[3, 3] = s[0]
        op[0, 3] = -s[1]
        op[3, 0] = s[1]
        result[stop] = (w, op)
        stop += 1
    for j in range(stop, len(gates)):
        if not frames:
            break
        w, m = gates[j]
        if len(w) != 1:
            raise ValueError("Missing local frame restoration")
        if w[0] in frames:
            result[j] = (w, m @ frames.pop(w[0]))
    if frames or stop == n:
        raise ValueError("Incomplete matching")
    return result


def route_hint(n, gates):
    """Select the same eligible half-chain crossing as the ordinary guard."""
    inside = _checkpoint(n, gates)
    stop = inside or _prefix_end(n, gates)
    w = gates[stop - 1][0]
    if len(w) != 2 or abs(w[0] - w[1]) < 2 or 2 * abs(w[0] - w[1]) < n:
        return None
    return stop, "left" if inside else "center"


def _preview_errors(prefix, host, stop, cap, shadow):
    """Estimate suffix sensitivity. These tensors cannot become returned sites."""
    initial = [x.detach().cpu().transpose(0, 1).numpy() for x in prefix]
    result = _simulate(host[stop:], initial, cap, perturb=False)
    trial = MPSState(
        [torch.from_numpy(x).transpose(0, 1).contiguous().unsqueeze(0) for x in result],
        config=MPSConfig(max_bond=cap),
    )
    return _probe(host, trial, cap, shadow)


class NativePrefixGraph(DualGraph):
    """Retry a previously successful routing cut using fresh operands.

    Pass an explicit path to a trusted build of native_prefix.cpp. The
    default initial call uses the usual guard. An optional host preview
    can propose a cut before suffix capture. Only a fully checked native
    result may bypass the ordinary guard. No output or factor is cached.
    With parallel_retry two CPU workers solve independent precisions
    while the caller computes any outstanding sensitivity reference.
    retry_invalid permits the same checked route on an invalid GPU
    split before a successful cut has been learned. refine_screened permits
    a checked second solve for accepted graphs with sensitive tail splits.
    The original graph decision and retry schedule remain unchanged.
    retain_backoff_hint allows a learned cut one more try on the next
    backoff call after a miss. Each attempt verifies the current operands.
    """

    _refinement_limits = (1e-8, 1e-7)

    def __init__(
        self,
        circuit,
        cap,
        *,
        library,
        preview_suffix=False,
        parallel_retry=False,
        retry_invalid=False,
        refine_screened=False,
        retain_backoff_hint=False,
        **kwargs,
    ):
        if type(refine_screened) is not bool:
            raise TypeError("Expected a boolean refinement policy")
        if refine_screened and not preview_suffix:
            raise ValueError("Screened refinement requires preview")
        if type(retain_backoff_hint) is not bool:
            raise TypeError("Expected a boolean backoff hint policy")
        self._refine_screened = refine_screened
        self._retain_backoff_hint = retain_backoff_hint
        if retry_invalid and not preview_suffix:
            raise ValueError("Invalid split retry requires preview")
        self._retry_invalid = retry_invalid
        self._parallel_retry = parallel_retry
        if preview_suffix and not (
            kwargs.get("early_check") and kwargs.get("screen_tails")
        ):
            raise ValueError("Preview requires early checks and tail screening")
        if not kwargs.get("routed"):
            raise ValueError("Native retry requires routed precision")
        self._solve = _load(library)
        self._hint = None
        self._retained = None
        self.native_report = None
        super().__init__(circuit, cap, **kwargs)
        self._proposal = None
        if (
            preview_suffix
            and self._stop
            and self._frame is None
            and self._closure is None
        ):
            self._proposal = route_hint(self._n, self._views)

    def __call__(self, circuit):
        self.native_report = None
        self.preview_report = None
        self.prefix_errors = None
        self.refinement_report = None
        state, decision = super().__call__(circuit)
        f, norm = self._refinement_limits
        if (
            self._refine_screened
            and self._proposal is not None
            and decision.reason == "accepted"
            and decision.screened > 0
            and (decision.infidelity > f or decision.norm_delta > norm)
        ):
            _, gates = _inputs(circuit, self._cap)
            state = self._refine(state, _host_gates(gates))
        return state, decision

    def _refine(self, state, host):
        # A failed optional refinement must never discard a verified graph
        # or teach the rejection path a new cut. Only publish the native
        # report after checking agreement with the original graph as well.
        self.refinement_report = False
        try:
            candidate = self._attempt(host, hint=self._proposal)
            if candidate is not None:
                sites = [x[0].transpose(0, 1).numpy() for x in candidate.tensors]
                f, norm = _probe(host, state, self._cap, sites)
                if f <= 2.5e-6 and norm <= 2.5e-5:
                    candidate.tensors = [x.to(self._device) for x in candidate.tensors]
                    self.refinement_report = True
                    return candidate
        except (
            ArithmeticError,
            ValueError,
            np.linalg.LinAlgError,
            torch.linalg.LinAlgError,
        ):
            pass
        self.native_report = None
        return state

    def _preview(self, gates):
        if self._proposal is None or not (self._prefix[1][:, 0] == 2).any().item():
            return None
        try:
            host = _host_gates(gates)
            # Compare the already computed physical prefix first. If it
            # meets the high-precision agreement tolerances, continue with
            # the regular GPU graph and its full final comparison.
            prefix = [x.detach().cpu() for x in self._prefix[0]]
            state = MPSState(
                [x.unsqueeze(0) for x in prefix], config=MPSConfig(max_bond=self._cap)
            )
            shadow = _shadow(host[: self._stop], self._n, self._cap)
            pf, pn = _probe(host[: self._stop], state, self._cap, shadow)
            if not (math.isfinite(pf) and math.isfinite(pn)):
                return None
            self.prefix_errors = (pf, pn)
            if pf <= 1e-8 and pn <= 1e-7:
                return None
            shadow = _simulate(host[self._stop :], shadow, self._cap, perturb=True)
            f, norm = _preview_errors(prefix, host, self._stop, self._cap, shadow)
            if not (math.isfinite(f) and math.isfinite(norm)):
                return None
            self.preview_report = (f, norm, False)
            if f <= 2.5e-6 and norm <= 2.5e-5:
                return None
            candidate = self._attempt(host, hint=self._proposal, shadow=shadow)
        except (
            ArithmeticError,
            ValueError,
            np.linalg.LinAlgError,
            torch.linalg.LinAlgError,
        ):
            return None
        if candidate is None:
            return None
        candidate.tensors = [x.to(self._device) for x in candidate.tensors]
        self._hint = self._proposal
        self.preview_report = (f, norm, True)
        return candidate, GraphReport("disagreement", 0, f, norm)

    def _attempt(self, host, *, hint=None, shadow=None):
        stop, cut = hint or self._hint
        prepared = schmidt(self._n, host)

        @torch.no_grad()
        def solve(digits):
            return _run_native(
                self._solve, self._n, prepared, self._cap, stop, digits, route_cut=cut
            )

        if self._parallel_retry:
            # The native solver uses per-call buffers and per-scalar GMP
            # precision. Workers read the same host gates and never use CUDA.
            # Join both on every path, including a failed sensitivity probe.
            with ThreadPoolExecutor(max_workers=2) as pool:
                high_task = pool.submit(solve, 96)
                if shadow is None:
                    low_task = pool.submit(solve, 48)
                    shadow = _shadow(host, self._n, self._cap)
                    low = low_task.result()
                else:
                    low = solve(48)
                high = high_task.result()
        else:
            low, high = solve(48), solve(96)
        if not _agree(low, high):
            return None
        if shadow is None:
            shadow = _shadow(host, self._n, self._cap)
        f, norm = _probe(host, high, self._cap, shadow)
        if f <= 2.5e-6 and norm <= 2.5e-5:
            self.native_report = (stop, cut, f, norm)
            return high
        return None

    def _reject(self, circuit, decision):
        if (
            self._retry_invalid
            and decision.reason == "invalid"
            and decision.invalid > 0
            and self._hint is None
            and self._proposal is not None
        ):
            candidate = self._retry(circuit, self._proposal)
            if candidate is not None:
                self._record_rejection()
                self._hint = self._proposal
                return candidate, decision
        return super()._reject(circuit, decision)

    def _retry(self, circuit, hint):
        _, gates = _inputs(circuit, self._cap)
        try:
            candidate = self._attempt(_host_gates(gates), hint=hint)
        except (
            ArithmeticError,
            ValueError,
            np.linalg.LinAlgError,
            torch.linalg.LinAlgError,
        ):
            return None
        if candidate is not None:
            candidate.tensors = [x.to(self._device) for x in candidate.tensors]
        return candidate

    def _backoff(self, circuit):
        if not self._retain_backoff_hint:
            return self._guard(circuit)
        # A failed solve may be specific to one parameter update. Give
        # only a previously learned cut one extra attempt. Never replay
        # factors or bypass the normal two-precision and shadow checks.
        learned, retained = self._hint, self._retained
        self._retained = None
        if retained is not None and learned is None:
            candidate = self._retry(circuit, retained)
            if candidate is not None:
                self._hint = retained
                return candidate, None
        state, report = self._guard(circuit)
        # The caller decrements remaining after this guard. A failed
        # second attempt has learned=None and cannot renew itself.
        if self._remaining > 1 and self._hint is None:
            self._retained = learned
        return state, report

    def _guard(self, circuit):
        if self._hint:
            candidate = self._retry(circuit, self._hint)
            if candidate is not None:
                return candidate, None
        state, report = super()._guard(circuit)
        self._hint = (report.prefix, report.route_cut) if report.route_cut else None
        return state, report
