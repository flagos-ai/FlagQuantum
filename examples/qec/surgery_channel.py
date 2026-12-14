"""Joint logical Pauli samples from decoded encoded-reference experiments."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from examples.qec.encoded_surgery import _product
from examples.qec.surgery_distance import _decoded_batches
from examples.qec.surgery_program import _Register

if TYPE_CHECKING:
    import stim


def _channel(gate: str, d: int, p: float) -> stim.Circuit:
    """Label output Z and X faults in adjacent bit pairs, low pair first.

    Each data patch is initially maximally entangled with a noiseless
    reference. Pull each output Pauli back through the ideal logical gate
    to get its reference partner. Injection needs only Z on the consumed
    target, measured destructively, so bit two is unused in that case.
    """
    import stim

    if (
        gate not in ("h", "cx", "inject", "storage")
        or type(d) is not int
        or d < 3
        or d % 2 == 0
        or not 0 <= p < 0.5
    ):
        raise ValueError("invalid channel, distance or noise")
    width = 1 if gate in ("storage", "h") else 2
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
    if gate == "storage":
        r.rounds((0,))
    elif gate == "h":
        r.single(0, "h")
    else:
        r.cx(0, 1)

    def measure(term: str) -> int:
        r.c += stim.Circuit("MPP " + term)
        r.count += 1
        return r.count - 1

    for q in range(width):
        if gate == "inject" and q == 1:
            continue
        for i, (a, w) in enumerate(r.checks):
            bit = measure(_product(a, tuple(q * r.n + j for j in w)))
            r.parity(r.history[q, i] | {bit})
    for q in range(width):
        for i, a in enumerate("XZ"):
            if gate == "inject" and q == 1 and a == "X":
                continue
            dual = "Z" if a == "X" else "X"
            partner = f"{dual if gate == 'h' else a}{ref + q}"
            if width == 2 and ((q == 0 and a == "X") or (q == 1 and a == "Z")):
                partner += f"*{a}{ref + 1 - q}"
            if gate == "inject" and q == 1:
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
