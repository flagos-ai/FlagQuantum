"""Circuit-level CSS memory probes with full depolarizing gate faults."""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from typing import Any

from flagquantum.qec.adapters.stim import (
    compile_stim_sampler,
    memory_to_stim_text,
    stim_circuit_to_dem_text,
)
from flagquantum.qec.circuits.memory import build_memory_circuit
from flagquantum.qec.codes import RotatedSurfaceCode
from flagquantum.qec.decoders._ai.joint_osd import DecoderProfile
from flagquantum.qec.decoders._ai.pauli_pairs import CorrelatedDecoder, decode_channels
from flagquantum.qec.dem.model import DetectorErrorModel
from flagquantum.qec.noise import PhenomenologicalNoise
from flagquantum.qec.pauli import Pauli

__all__ = (
    "CircuitPauli",
    "CorrelatedDecoder",
    "DecoderProfile",
    "compile_pauli_memory",
    "run_circuit_pauli",
)


@dataclass(frozen=True)
class CircuitPauli:
    """Total fault probabilities per operation, shared across qubits."""

    single: float = 0.001
    cx: float = 0.003
    reset: float = 0.001
    readout: float = 0.005

    def __post_init__(self) -> None:
        if any(
            type(p) not in (int, float) or not 0 <= p < 0.5
            for p in asdict(self).values()
        ):
            raise ValueError("circuit fault probabilities must be in [0, 0.5)")


def _schedule(
    code: RotatedSurfaceCode, rounds: int, basis: str, noise: CircuitPauli
) -> tuple[str, tuple[int, ...]]:
    # All-X is a logical representative on an odd rotated patch. It also
    # requests preparation and terminal rotation on every data qubit.
    product = Pauli(x_qubits=code.data_qubits) if basis == "x" else None
    memory = build_memory_circuit(code, rounds=rounds, product=product)
    ancillas = {
        c.ancilla_qubit
        for c in code.checks
        if bool(c.stabilizer.x_qubits) == (basis == "x")
    }
    keep = tuple(
        d.index
        for d in memory.detectors.detectors
        if any(r.qubit in ancillas for r in d.parity)
    )
    source = memory_to_stim_text(memory, noise=PhenomenologicalNoise())
    lines = []

    def fault(name: str, p: float, qubits: str) -> None:
        if p:
            lines.append(f"{name}({p}) {qubits}")

    # The native schedule starts in |0> with implicit initial resets.
    fault(
        "X_ERROR",
        noise.reset,
        " ".join(map(str, (*code.data_qubits, *code.ancilla_qubits))),
    )
    for line in source.splitlines():
        op, *targets = line.split()
        qubits = " ".join(targets)
        if op == "CX":
            # A grouped instruction can reuse the ancilla. Interleave faults.
            for a, b in zip(targets[::2], targets[1::2], strict=True):
                lines.append(f"CX {a} {b}")
                fault("DEPOLARIZE2", noise.cx, f"{a} {b}")
        elif op == "H":
            lines.append(line)
            fault("DEPOLARIZE1", noise.single, qubits)
        elif op == "R":
            lines.append(line)
            fault("X_ERROR", noise.reset, qubits)
        elif op == "M":
            fault("X_ERROR", noise.readout, qubits)
            lines.append(line)
        elif op == "DETECTOR" or op.startswith("OBSERVABLE_INCLUDE("):
            lines.append(line)
        else:
            raise ValueError(f"unexpected memory operation {op}")
    return "\n".join(lines) + "\n", keep


def compile_pauli_memory(
    code: RotatedSurfaceCode, rounds: int, basis: str, noise: CircuitPauli
) -> tuple[str, DetectorErrorModel, tuple[int, ...]]:
    """Return the Stim circuit, full detector model and CSS projection indices."""
    if basis not in ("x", "z") or type(rounds) is not int or rounds < 2:
        raise ValueError("expected x or z basis and at least two rounds")
    text, keep = _schedule(code, rounds, basis, noise)
    return text, DetectorErrorModel.from_stim_text(stim_circuit_to_dem_text(text)), keep


def run_circuit_pauli(
    *,
    distance: int,
    rounds: int,
    shots: int,
    seed: int,
    noise: CircuitPauli,
    device: str = "cpu",
) -> dict[str, Any]:
    """Sample the noisy extraction circuits and compare paired logical errors."""
    if (
        any(type(i) is not int for i in (distance, rounds, shots, seed))
        or distance not in (3, 5, 7)
        or rounds not in (2, 3)
        or not 1 <= shots <= 65536
        or not 0 <= seed < 2**32 - 1
    ):
        raise ValueError("invalid circuit Pauli study bounds")
    code = RotatedSurfaceCode(distance)
    rows = {}
    for offset, basis in enumerate(("z", "x")):
        text, dem, keep = compile_pauli_memory(code, rounds, basis, noise)
        with compile_stim_sampler(text, seed=seed + offset) as sampler:
            batch = sampler.sample(shots=shots)
            decoded = decode_channels(dem, keep, batch.detectors, device=device)
            truth = batch.observables.flatten().bool()
            before = decoded.independent != truth
            after = decoded.joint != truth
            extended = decoded.extended != truth
            correlated = decoded.correlated != truth
            rows[basis] = dict(
                correlated=dict(
                    bp_device=device,
                    errors=int(correlated.sum()),
                    rate=int(correlated.sum()) / shots,
                    rescued=int((extended & ~correlated).sum()),
                    regressed=int((correlated & ~extended).sum()),
                    osd_shots=decoded.fallbacks["joint_to_separate"]
                    - decoded.triple_hits,
                    osd_unique=decoded.osd_unique,
                    osd_seconds=decoded.osd_seconds,
                ),
                seed=seed + offset,
                circuit=text,
                sha256=hashlib.sha256(text.encode()).hexdigest(),
                detectors=dem.num_detectors,
                primary_detectors=len(keep),
                mechanisms=len(dem.errors),
                mixed_mechanisms=sum(
                    bool(set(e.detectors) & set(keep))
                    and bool(set(e.detectors) - set(keep))
                    for e in dem.errors
                ),
                raw_flips=int(truth.sum()),
                independent_errors=int(before.sum()),
                joint_errors=int(after.sum()),
                independent_rate=int(before.sum()) / shots,
                joint_rate=int(after.sum()) / shots,
                rescued=int((before & ~after).sum()),
                regressed=int((after & ~before).sum()),
                fallbacks=decoded.fallbacks,
                higher_order=dict(
                    errors=int(extended.sum()),
                    rate=int(extended.sum()) / shots,
                    rescued=int((after & ~extended).sum()),
                    regressed=int((extended & ~after).sum()),
                    triple_hits=decoded.triple_hits,
                    remaining_fallbacks=decoded.fallbacks["joint_to_separate"]
                    - decoded.triple_hits,
                    baseline_seconds=decoded.baseline_seconds,
                    extra_seconds=decoded.extra_seconds,
                ),
            )
    return dict(
        distance=distance,
        rounds=rounds,
        shots_per_basis=shots,
        noise=asdict(noise),
        bases=rows,
    )
