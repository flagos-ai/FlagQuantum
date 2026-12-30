"""Sparse Heisenberg propagation of a Pauli observable on CPU or CUDA."""

from __future__ import annotations

import math
import re
import struct
import sys
from contextlib import nullcontext
from dataclasses import dataclass
from importlib import import_module
from numbers import Real
from types import ModuleType
from typing import Any

from flagquantum.core.ir import CircuitIR, ensure_circuit_ir
from flagquantum.errors import CapabilityError, ValidationError

from ._packed import _ALPHABET
from ._sparse_rules import Rule, rules


@dataclass(frozen=True)
class SparseReadout:
    """Zero-state expectation and accumulated absolute truncation error bound.

    The bound excludes floating-point roundoff. The optional expansion stores
    signed real coefficients in qubit-zero-first order.
    """

    expectation: float
    term_count: int
    discarded_l1: float
    terms: dict[str, float] | None


def _words(key: int, count: int) -> list[int]:
    """Little-endian 64-bit limbs, each containing 32 two-bit symbols."""

    return [(key >> (64 * i)) & ((1 << 64) - 1) for i in range(count)]


def _merge(
    xp: ModuleType,
    keys: Any,
    values: Any,
    extra: Any,
    change: Any,
    overlap: bool,
    cuda: bool,
) -> tuple[Any, Any]:
    """After a rotation, each key can have at most one matching partner."""

    if cuda:
        from flagquantum.simulation.kernels.pauli_radix import mask_rows
        from flagquantum.simulation.kernels.pauli_sparse import (
            gather_terms,
            merge_partners,
        )

        if overlap:
            merge_partners(keys, change, values, extra)
        weights = xp.concatenate((values, extra))
        return gather_terms(mask_rows(weights != 0), keys, change, weights)

    split = extra != 0
    keys = xp.concatenate((keys, keys[split] ^ change))
    values = xp.concatenate((values, extra[split]))
    if overlap:
        order = xp.lexsort(keys.T)
        keys, values = keys[order], values[order]
        pairs = (keys[:-1] == keys[1:]).all(axis=1)
        values[:-1] += xp.where(pairs, values[1:], 0.0)
        values[1:][pairs] = 0.0
    keep = values != 0
    return keys[keep], values[keep]


def _possible_overlap(steps: tuple[Rule, ...]) -> frozenset[int]:
    """Skip sorting when a rotation flips a bit common to every live term."""

    varying = 0
    overlap = set()
    for stop, rule in enumerate(steps, 1):
        if rule.generator:
            if rule.generator & ~varying == 0:
                overlap.add(stop)
            varying |= rule.generator
        else:
            support = (3 << rule.a) | (3 << rule.b)
            if varying & support:
                varying |= support
    return frozenset(overlap)


def _prune(
    xp: ModuleType,
    keys: Any,
    values: Any,
    cutoff: float,
    max_terms: int | None,
    allowance: float,
) -> tuple[Any, Any, float]:
    """Bound optional pruning by a per-rotation share of the remaining budget."""

    magnitude = xp.abs(values)
    if (
        xp.__name__ == "cupy"
        and 0 < len(keys) <= 2048
        and (allowance > 0 or (max_terms is not None and max_terms < len(keys)))
    ):
        from flagquantum.simulation.kernels.pauli_sparse import select_terms

        keep = select_terms(values, cutoff, max_terms, allowance)
    else:
        keep = magnitude >= cutoff
        if max_terms is not None and len(keys) > max_terms:
            order = xp.argsort(-magnitude, kind="stable")
            keep[order[max_terms:]] = False
        if allowance > 0:
            order = xp.argsort(magnitude, kind="stable")
            keep[order] = xp.cumsum(magnitude[order]) > allowance
    if xp.__name__ == "cupy":
        from flagquantum.simulation.kernels.pauli_radix import mask_rows

        # Reduce in place of a third boolean gather. Materialize survivor
        # indices just once for both the key and coefficient arrays.
        loss = float(xp.where(keep, 0.0, magnitude).sum())
        rows = mask_rows(keep)
        return keys[rows], values[rows], loss
    loss = float(magnitude[~keep].sum())
    return keys[keep], values[keep], loss


def _check_options(
    cutoff: float, max_terms: int | None, error_budget: float | None
) -> None:
    for name, value in (("cutoff", cutoff), ("error_budget", error_budget)):
        if name == "error_budget" and value is None:
            continue
        if (
            not isinstance(value, Real)
            or isinstance(value, bool)
            or not math.isfinite(value)
            or value < 0
        ):
            raise ValidationError(f"{name} must be finite and non-negative")
    if max_terms is not None and (type(max_terms) is not int or max_terms < 1):
        raise ValidationError("max_terms must be a positive integer")


class SparsePauliPlan:
    """Snapshot a bound Clifford and rotation circuit of up to 1024 qubits.

    Prepare once per circuit. Untruncated calls retain all nonzero float64
    coefficients. CUDA requires CuPy and uses the current device at preparation.
    """

    def __init__(self, program: CircuitIR, *, device: str = "cpu") -> None:
        ir = ensure_circuit_ir(program)
        self._initialize(ir.n_wires, tuple(reversed(tuple(rules(ir)))), device)

    @classmethod
    def _from_rules(
        cls, width: int, steps: tuple[Rule, ...], device: str
    ) -> SparsePauliPlan:
        """Bind a rank-local program after the sharding pass."""
        plan = cls.__new__(cls)
        plan._initialize(width, steps, device)
        return plan

    def _initialize(self, width: int, steps: tuple[Rule, ...], device: str) -> None:
        if width > 1024:
            raise CapabilityError(
                "Packed sparse Pauli propagation supports up to 1024 wires"
            )
        if device not in ("cpu", "cuda"):
            raise ValidationError("device must be 'cpu' or 'cuda'")
        try:
            import numpy as np
        except ImportError as exc:
            raise CapabilityError("Sparse Pauli propagation requires NumPy") from exc
        self._width = width
        self._words = (width + 31) // 32
        self._rules = steps
        self._overlap = _possible_overlap(self._rules)
        self._rotations = sum(bool(r.generator) for r in self._rules)
        self._xp = np
        self._kernel = None
        self._paths = None
        self._frontier = None
        self._blocks = 1
        self._device = None
        self._native = None
        self._program = b""
        if device == "cpu" and self._words:
            try:
                extension = import_module(
                    "flagquantum.simulation.kernels.native_cpu._C"
                )
            except (ImportError, OSError):
                pass
            else:
                self._native = getattr(extension, "sparse_readout", None)
            if self._native is not None:
                # Preserve numeric key order for stable cap ties. Idle letters
                # are constant across the entire expansion.
                shifts = sorted({s for r in self._rules for s in (r.a, r.b)})
                self._active = tuple(s // 2 for s in shifts)
                self._limbs = max(1, (len(shifts) + 31) // 32)
                local = {s: 2 * i for i, s in enumerate(shifts)}

                def mask(r: Rule) -> int:
                    return (((r.generator >> r.a) & 3) << local[r.a]) | (
                        ((r.generator >> r.b) & 3) << local[r.b]
                    )

                # Match fq_sparse::Gate, including explicit alignment padding.
                pack = struct.Struct("=HHBB2x16B32d32Q").pack
                self._program = b"".join(
                    pack(
                        local[r.a],
                        local[r.b],
                        bool(r.generator),
                        i in self._overlap,
                        *r.delta,
                        *r.factor,
                        *r.branch,
                        *_words(mask(r), 32),
                    )
                    for i, r in enumerate(self._rules, 1)
                )
        if device == "cuda":
            try:
                import cupy as cp
            except ImportError as exc:
                raise CapabilityError("CUDA sparse propagation requires CuPy") from exc
            from flagquantum.simulation.kernels.pauli_sparse import sparse_kernel

            self._xp = cp
            self._device = cp.cuda.runtime.getDevice()
            self._kernel = sparse_kernel()
            if self._rotations and len(self._rules) <= 512:
                from flagquantum.simulation.kernels.pauli_frontier import (
                    frontier_kernel,
                )

                self._frontier = frontier_kernel()
                self._modes = cp.asarray(
                    [
                        2 if i in self._overlap else int(bool(r.generator))
                        for i, r in enumerate(self._rules, 1)
                    ],
                    dtype=cp.uint8,
                )
            if (
                not self._overlap
                and 0 < self._rotations <= 16
                and len(self._rules) <= 256
            ):
                from flagquantum.simulation.kernels.pauli_sparse import path_kernel

                self._paths = path_kernel()
                self._flags = cp.asarray(
                    [bool(r.generator) for r in self._rules], dtype=cp.uint8
                )
        xp = self._xp
        self._shifts = xp.asarray([(r.a, r.b) for r in self._rules], dtype=xp.int32)
        self._delta = xp.asarray([r.delta for r in self._rules], dtype=xp.uint8)
        self._changes = xp.asarray(
            [_words(r.generator, self._words) for r in self._rules], dtype=xp.uint64
        )
        self._factor = xp.asarray([r.factor for r in self._rules], dtype=xp.float64)
        self._branch = xp.asarray([r.branch for r in self._rules], dtype=xp.float64)
        if self._device is not None:
            xp.cuda.get_current_stream().synchronize()

    def _apply(
        self, keys: Any, values: Any, start: int, stop: int, candidates: Any = None
    ) -> tuple[Any, Any, Any]:
        xp = self._xp
        if self._kernel is not None:
            if candidates is None:
                primary, secondary = xp.empty_like(values), xp.empty_like(values)
            else:
                primary, secondary = (
                    candidates[: len(values)],
                    candidates[len(values) :],
                )
            self._kernel(
                values,
                self._shifts,
                self._delta,
                self._factor,
                self._branch,
                xp.int32(start),
                xp.int32(stop),
                xp.int32(self._words),
                keys,
                primary,
                secondary,
            )
            return keys, primary, secondary
        extra = None
        for i in range(start, stop):
            rule = self._rules[i]
            ia, a = divmod(rule.a, 64)
            ib, b = divmod(rule.b, 64)
            idx = ((keys[:, ia] >> a) & 3) | (((keys[:, ib] >> b) & 3) << 2)
            if rule.generator:
                extra = values * self._branch[i, idx]
            values *= self._factor[i, idx]
            delta = self._delta[i, idx].astype(xp.uint64)
            keys[:, ia] ^= (delta & 3) << a
            keys[:, ib] ^= (delta >> 2) << b
        return keys, values, extra

    def readout(
        self,
        label: str,
        *,
        cutoff: float = 0.0,
        max_terms: int | None = None,
        error_budget: float | None = None,
        return_terms: bool = False,
    ) -> SparseReadout:
        """Propagate one Pauli and optionally return the expansion.

        Drop magnitudes strictly below cutoff, then retain at most max_terms
        after each rotation. Raise if the cumulative discarded L1 norm exceeds
        error_budget. With only a budget, distribute the remaining allowance
        over the remaining rotations and drop the smallest terms first.
        """
        _check_options(cutoff, max_terms, error_budget)
        if (
            not isinstance(label, str)
            or len(label) != self._width
            or re.fullmatch("[IXZY]*", label) is None
        ):
            raise ValidationError(f"Expected {self._width} uppercase Pauli letters")
        if self._native is not None and not return_terms:
            active = "".join(label[i] for i in self._active)
            key = sum(_ALPHABET.index(c) << (2 * i) for i, c in enumerate(active))
            expectation, count, loss = self._native(
                self._program,
                struct.pack(f"={self._limbs}Q", *_words(key, self._limbs)),
                float(cutoff),
                min(max_terms or 0, sys.maxsize),
                -1.0 if error_budget is None else float(error_budget),
            )
            if error_budget is not None and loss > error_budget:
                raise CapabilityError(
                    "Pauli truncation exceeds the requested error budget"
                )
            if label.count("X") + label.count("Y") != active.count("X") + active.count(
                "Y"
            ):
                expectation = 0.0
            return SparseReadout(expectation, count, loss, None)
        key = sum(
            _ALPHABET.index(c) << (2 * i) for i, c in enumerate(label) if c != "I"
        )
        xp = self._xp
        with (
            xp.cuda.Device(self._device) if self._device is not None else nullcontext()
        ):
            keys = xp.asarray([_words(key, self._words)], dtype=xp.uint64)
            if (
                self._paths is not None
                and not (return_terms or cutoff or error_budget)
                and max_terms is None
            ):
                paths = 1 << self._rotations
                blocks = (paths + 255) // 256
                partial = xp.empty((blocks, 2), dtype=xp.float64)
                self._paths(
                    (blocks,),
                    (256,),
                    (
                        keys,
                        self._shifts,
                        self._delta,
                        self._factor,
                        self._branch,
                        self._changes,
                        self._flags,
                        xp.int32(self._words),
                        xp.int32(len(self._rules)),
                        xp.int32(paths),
                        partial,
                    ),
                )
                value, count = partial.get().sum(axis=0)
                return SparseReadout(float(value), int(count), 0.0, None)
            pending = self._launch_frontier(keys, cutoff, max_terms, error_budget)
            return self._finish(
                keys, pending, cutoff, max_terms, error_budget, return_terms
            )

    def _launch_frontier(
        self,
        keys: Any,
        cutoff: float = 0.0,
        max_terms: int | None = None,
        error_budget: float | None = None,
    ) -> tuple[Any, Any, Any] | None:
        """Enqueue the bounded prefix without waiting for its final size."""
        if self._frontier is None:
            return None
        xp = self._xp
        buffers = xp.empty((4096 * self._blocks, self._words), dtype=xp.uint64)
        coeffs = xp.empty(4096 * self._blocks, dtype=xp.float64)
        status = xp.empty((self._blocks, 6), dtype=xp.float64)
        buffers[::4096] = keys
        coeffs[::4096] = 1.0
        adaptive = error_budget is not None and not cutoff and max_terms is None
        self._frontier(
            (self._blocks,),
            (256,),
            (
                buffers,
                coeffs,
                self._shifts,
                self._delta,
                self._factor,
                self._branch,
                self._changes,
                self._modes,
                xp.int32(self._words),
                xp.int32(len(self._rules)),
                xp.int32(self._rotations),
                xp.float64(cutoff),
                xp.int32(min(max_terms or 2048, 2048)),
                xp.float64(error_budget if adaptive else -1.0),
                status,
            ),
        )
        return buffers, coeffs, status

    def _finish(
        self,
        keys: Any,
        pending: tuple[Any, Any, Any] | None,
        cutoff: float = 0.0,
        max_terms: int | None = None,
        error_budget: float | None = None,
        return_terms: bool = False,
    ) -> SparseReadout:
        xp = self._xp
        discarded = 0.0
        remaining = self._rotations
        start = 0
        if pending is None:
            values = xp.ones(1, dtype=xp.float64)
        else:
            buffers, coeffs, status = pending
            rows = status.get()
            if self._blocks > 1:
                # Each block owns disjoint keys after the projected prefix.
                # Resume only blocks that outgrew the persistent kernel.
                parts = []
                for block, row in enumerate(rows):
                    offset, size, done, left, _, total = row
                    if not size or done == len(self._rules):
                        parts.append(SparseReadout(float(total), int(size), 0.0, None))
                    else:
                        lo = 4096 * block + int(offset)
                        live = slice(lo, lo + int(size))
                        parts.append(
                            self._resume(
                                buffers[live], coeffs[live], int(done), int(left)
                            )
                        )
                return SparseReadout(
                    math.fsum(p.expectation for p in parts),
                    sum(p.term_count for p in parts),
                    0.0,
                    None,
                )
            offset, size, done, left, dropped, total = rows[0]
            start, remaining, discarded = int(done), int(left), float(dropped)
            if error_budget is not None and discarded > error_budget:
                raise CapabilityError(
                    "Pauli truncation exceeds the requested error budget"
                )
            if not size:
                return SparseReadout(0.0, 0, discarded, {} if return_terms else None)
            if start == len(self._rules) and not return_terms:
                return SparseReadout(float(total), int(size), discarded, None)
            live = slice(int(offset), int(offset + size))
            keys, values = buffers[live], coeffs[live]
        return self._resume(
            keys,
            values,
            start,
            remaining,
            discarded,
            cutoff,
            max_terms,
            error_budget,
            return_terms,
        )

    def _resume(
        self,
        keys: Any,
        values: Any,
        start: int,
        remaining: int,
        discarded: float = 0.0,
        cutoff: float = 0.0,
        max_terms: int | None = None,
        error_budget: float | None = None,
        return_terms: bool = False,
    ) -> SparseReadout:
        xp = self._xp
        for stop, rule in enumerate(self._rules[start:], start + 1):
            if not rule.generator and stop != len(self._rules):
                continue
            # Two adjacent halves let the tiled path consume branches
            # directly. Hard caps retain the stable general selector.
            candidates = None
            if (
                self._kernel is not None
                and rule.generator
                and max_terms is None
                and 8192 <= len(values) < 2**30
            ):
                candidates = xp.empty(2 * len(values), dtype=xp.float64)
            keys, values, extra = self._apply(keys, values, start, stop, candidates)
            start = stop
            if not rule.generator:
                break
            allowance = 0.0
            if error_budget is not None and not cutoff and max_terms is None:
                allowance = (error_budget - discarded) / remaining
            remaining -= 1
            change = self._changes[stop - 1]
            loss = 0.0
            if candidates is not None:
                from flagquantum.simulation.kernels.pauli_radix import compact
                from flagquantum.simulation.kernels.pauli_sparse import (
                    merge_partners,
                )

                if stop in self._overlap:
                    merge_partners(keys, change, values, extra)
                keys, values, loss = compact(
                    keys, candidates, change, cutoff, allowance
                )
            else:
                keys, values = _merge(
                    xp,
                    keys,
                    values,
                    extra,
                    change,
                    stop in self._overlap,
                    self._kernel is not None,
                )
                if (
                    cutoff
                    or allowance
                    or (max_terms is not None and len(keys) > max_terms)
                ):
                    keys, values, loss = _prune(
                        xp, keys, values, cutoff, max_terms, allowance
                    )
            discarded += loss
            if error_budget is not None and discarded > error_budget:
                raise CapabilityError(
                    "Pauli truncation exceeds the requested error budget"
                )
            if not len(keys):
                break
        diagonal = ((keys & xp.uint64(0x5555555555555555)) == 0).all(axis=1)
        expectation = float(xp.where(diagonal, values, 0.0).sum())
        terms = None
        if return_terms:
            terms = {
                "".join(
                    _ALPHABET[(k[i // 32] >> (2 * (i % 32))) & 3]
                    for i in range(self._width)
                ): v
                for k, v in zip(keys.tolist(), values.tolist(), strict=True)
            }
        return SparseReadout(expectation, len(keys), discarded, terms)
