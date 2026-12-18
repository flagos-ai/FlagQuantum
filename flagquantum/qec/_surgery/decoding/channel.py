"""Joint logical Pauli samples from decoded encoded-reference experiments."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import torch

from flagquantum.qec._surgery.decoding.distance import _decoded_batches, _product
from flagquantum.qec._surgery.execution.program import _Register
from flagquantum.qec._surgery.planning.transport import (
    _DEFAULT_HARDWARE,
    _Hardware,
    _transfer,
)

if TYPE_CHECKING:
    import stim


def _channel(gate: str, d: int, p: float) -> stim.Circuit:
    """Label output Z and X faults in adjacent bit pairs, low pair first.

    Each data patch is initially maximally entangled with a noiseless
    reference. Pull each output Pauli back through the ideal logical gate
    to get its reference partner. Injection needs only Z on the consumed
    target, measured destructively, so bit two is unused in that case.
    """

    if (
        gate not in ("h", "cx", "inject", "storage")
        or type(d) is not int
        or d < 3
        or d % 2 == 0
        or not 0 <= p < 0.5
    ):
        raise ValueError("invalid channel, distance or noise")
    if gate == "inject":
        return _window(1, (), d, p, inject=0)
    if gate == "storage":
        return _window(1, (), d, p, wait=d)
    wires = (0,) if gate == "h" else (0, 1)
    return _window(len(wires), ((gate, wires),), d, p)


_Gates = tuple[tuple[str, tuple[int, ...]], ...]


def _window(
    data: int,
    gates: _Gates,
    d: int,
    p: float,
    *,
    inject: int | None = None,
    wait: int = 0,
    hold: int = 0,
    hardware: _Hardware = _DEFAULT_HARDWARE,
    schedule: Callable[[_Register, stim.Circuit], None] | None = None,
) -> stim.Circuit:
    """Maintain one syndrome history until the next destructive feedback bit."""
    import stim

    if wait < 0 or hold < 0 or (inject is None and hold):
        raise ValueError("invalid storage duration")
    width = data + int(inject is not None)
    r = _Register(width, d, p, initialize=False)
    ref = r.bridge.stop + 1

    def logical(q: int, a: str) -> str:
        return _product(
            a, tuple(q * r.n + i * (d if a == "X" else 1) for i in range(d))
        )

    generators = []
    for q in range(width):
        for i, (a, w) in enumerate(r.checks):
            r.history[q, i] = set()
            generators.append(
                stim.PauliString(_product(a, tuple(q * r.n + j for j in w)))
            )
        for a in "XZ":
            generators.append(stim.PauliString(f"{logical(q, a)}*{a}{ref + q}"))
    # Leave the reusable scratch space in |0>.
    generators.extend(stim.PauliString(f"Z{j}") for j in range(width * r.n, ref))
    r.c += stim.Tableau.from_stabilizers(generators).to_circuit()
    if hardware.couplings is not None:
        r.c.append("TICK")
    begin = len(r.c)
    ideal = stim.Circuit()
    if schedule is not None:
        schedule(r, ideal)
    for name, wires in gates:
        if name == "h":
            r.single(wires[0], "h")
        elif name == "cx":
            _transfer(r, data, wires[0], wires[1], hardware)
        else:
            raise ValueError("window accepts only H and CX")
        ideal.append(name, wires)
    if wait:
        r.rounds(tuple(range(data)), cycles=wait)
    if inject is not None and schedule is None:
        if hardware.ideal_injection:
            # Keep preceding gates, data waits and transfer noise unchanged.
            from flagquantum.qec._surgery.decoding.distance import _extractor

            r.p = 0.0
            r.extract = _extractor(r.bridge.stop, 0.0)
        if hold:
            r.rounds((data,), cycles=hold)
        _transfer(r, data, inject, data, hardware)
        ideal.append("CX", [inject, data])

    if hardware.couplings is not None:
        hardware.check_gates(r.c[begin:])

    def measure(term: str) -> int:
        r.c += stim.Circuit("MPP " + term)
        r.count += 1
        return r.count - 1

    for q in range(width):
        if q == data:
            continue
        for i, (a, w) in enumerate(r.checks):
            bit = measure(_product(a, tuple(q * r.n + j for j in w)))
            r.parity(r.history[q, i] | {bit})
    for q in range(width):
        for i, a in enumerate("XZ"):
            if q == data and a == "X":
                continue
            # (P tensor (U† P U)^T) stabilizes the encoded Choi state.
            # Transposition flips each Y. Account for the resulting sign
            # by inverting the first reference measurement factor.
            pulled = stim.PauliString(width)
            pulled[q] = a
            pulled = pulled.before(ideal)
            negative = (pulled.sign.real < 0) ^ (sum(v == 2 for v in pulled) % 2 == 1)
            partner = "*".join(
                f"{'IXYZ'[v]}{ref + j}" for j, v in enumerate(pulled) if v
            )
            if negative:
                partner = "!" + partner
            if q == data:
                bits = r.read(q, "Z") | {measure(partner)}
            else:
                bits = r.frame[q, a] | {measure(logical(q, a) + "*" + partner)}
            r.c.append(
                "OBSERVABLE_INCLUDE",
                [stim.target_rec(j - r.count) for j in sorted(bits)],
                2 * q + i,
            )
    return r.c


def _residuals(c: stim.Circuit, shots: int, seed: int) -> torch.Tensor:
    """Decode joint output bits without using reference results as features."""
    return torch.cat(
        [
            (predicted ^ actual).flatten()
            for predicted, actual in _decoded_batches(c, shots, seed, decompose=True)
        ]
    )
