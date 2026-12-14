"""Z-basis trajectories for a three-patch parity ansatz with X faults."""

from __future__ import annotations

import math
from typing import Any

import torch

from flagquantum.core.ir import CircuitIR
from flagquantum.core.operators.observable import Observable
from flagquantum.errors import ValidationError
from flagquantum.qec.codes import RotatedSurfaceCode
from flagquantum.qec.decoders._ai.adaptive_parity import AdaptiveParity
from flagquantum.qec.decoders._ai.logical_history import MAX_EDITS, refine_history
from flagquantum.qec.decoders._ai.surface_pairs import signatures, surface_dem
from flagquantum.qec.logical import derive_anticommuting_logical_product

_CNOTS = ((0, 2), (1, 2))
_READS = 3


def _angles(program: CircuitIR, observable: Observable) -> tuple[float, float]:
    ops = program.instructions
    if (
        program.n_wires != 3
        or program.measurements
        or program.observables
        or [(g.name, g.wires) for g in ops]
        != [("ry", (0,)), ("ry", (1,)), ("cx", (0, 2)), ("cx", (1, 2))]
        or any(g.matrix is not None or g.metadata for g in ops)
        or any(set(g.params) != {"theta"} for g in ops[:2])
        or any(g.params for g in ops[2:])
        or len(observable.terms) != 1
        or observable.terms[0].coefficient != 1
        or observable.terms[0].factors != ((2, "z"),)
    ):
        raise ValidationError(
            "logical replay requires RY(0), RY(1), CX(0,2), CX(1,2) and Z(2)"
        )
    a, b = (float(g.params["theta"]) for g in ops[:2])
    if not math.isfinite(a) or not math.isfinite(b):
        raise ValidationError("logical angles must be finite")
    return a, b


def _encode(
    code: RotatedSurfaceCode, bits: torch.Tensor, rng: torch.Generator
) -> torch.Tensor:
    """Sample uniform CSS cosets using the X stabilizer generators."""
    wires = code.data_qubits
    logical = derive_anticommuting_logical_product(code).x_qubits
    mask = torch.tensor([w in logical for w in wires])
    generators = torch.tensor(
        [
            [int(w in c.stabilizer.x_qubits) for w in wires]
            for c in code.checks
            if c.stabilizer.x_qubits
        ],
        dtype=torch.int8,
    )
    coins = torch.randint(
        2, (*bits.shape, len(generators)), generator=rng, dtype=torch.int8
    )
    return (coins @ generators % 2).bool() ^ (bits.unsqueeze(-1) & mask)


def _cx(values: torch.Tensor, pair: tuple[int, int]) -> None:
    control, target = pair
    values[:, target] ^= values[:, control]


def _trajectory(
    bits: torch.Tensor,
    data: torch.Tensor,
    checks: torch.Tensor,
    support: list[int],
    decoder: AdaptiveParity,
    faults: torch.Tensor,
    read_errors: torch.Tensor,
    bare_errors: torch.Tensor,
    check_rates: torch.Tensor,
) -> torch.Tensor:
    """Transport both the previous syndrome and logical frame through each CX."""
    ideal, bare = bits.clone(), bits.clone()
    deltas, split = [], []
    previous = torch.zeros((*bits.shape, checks.shape[1]), dtype=torch.bool)
    for stage in range(3):
        if stage:
            for values in (ideal, bare, data, previous):
                _cx(values, _CNOTS[stage - 1])
        bare ^= bare_errors[stage]
        data ^= faults[stage]
        syndrome = (data.to(torch.int8) @ checks % 2).bool()
        if stage < 2:
            # Repeated check reads with no intervening data faults.
            votes = (syndrome.unsqueeze(0) ^ read_errors[stage]).sum(0)
            split.append((votes > 0) & (votes < _READS))
            syndrome = votes > _READS // 2
        deltas.append(previous ^ syndrome)
        previous = syndrome
    history = torch.stack(deltas, dim=1)
    refined = refine_history(
        decoder, history, torch.stack(split, dim=1), check_rates, _CNOTS
    )
    baseline = decoder.exact(history.flatten(0, 2)).bool().view(len(bits), 3, 3)
    joint = baseline.clone()
    changed = (history != refined).any(-1)
    if changed.any():
        joint[changed] = decoder.exact(refined[changed]).bool()
    frames = torch.stack((baseline, joint))
    frame = frames[:, :, 0].contiguous()
    for stage, pair in enumerate(_CNOTS, 1):
        _cx(frame.flatten(0, 1), pair)
        frame ^= frames[:, :, stage]
    raw = data[:, 2, support].sum(1).remainder(2).bool()
    return torch.stack(
        (ideal[:, 2], bare[:, 2], raw, raw ^ frame[0, :, 2], raw ^ frame[1, :, 2])
    )


def logical_replay(
    program: CircuitIR,
    observable: Observable,
    *,
    energy: float,
    distance: int,
    data_rates: tuple[float, ...],
    check_rates: tuple[float, ...],
    shots: int,
    seed: int,
) -> dict[str, Any]:
    """Compare a bare circuit and three readouts of identical encoded trajectories."""
    a, b = _angles(program, observable)
    if not math.isclose(math.cos(a) * math.cos(b), energy, abs_tol=2e-6):
        raise ValidationError("bound logical circuit disagrees with verified energy")
    if (
        type(distance) is not int
        or distance not in (3, 5, 7)
        or type(shots) is not int
        or not 1 <= shots <= 1_000_000
        or type(seed) is not int
        or not 0 <= seed < 2**32
    ):
        raise ValidationError("invalid logical replay plan")
    code = RotatedSurfaceCode(distance)
    checks = signatures(code, torch.device("cpu"))
    n, m = checks.shape
    if (
        len(data_rates) != n
        or len(check_rates) != m
        or any(not 0 <= p < 0.5 for p in (*data_rates, *check_rates))
    ):
        raise ValidationError("expected one independent rate per data wire and Z check")
    decoder = AdaptiveParity(surface_dem(code, data_rates), bond=32)
    support = [code.data_qubits.index(w) for w in code.logical_observables[0].z_qubits]
    rng = torch.Generator().manual_seed(seed)
    probs = torch.tensor(
        [math.sin(a / 2) ** 2, math.sin(b / 2) ** 2, 0.0], dtype=torch.float64
    )
    px, pm = (torch.tensor(r, dtype=torch.float64) for r in (data_rates, check_rates))
    total = torch.zeros(5, dtype=torch.long)
    flips = torch.zeros_like(total)
    rescued = regressed = 0
    for start in range(0, shots, 2048):
        size = min(2048, shots - start)
        bits = torch.rand(size, 3, generator=rng, dtype=torch.float64) < probs
        data = _encode(code, bits, rng)
        uniforms = torch.rand(3, size, 3, n, generator=rng, dtype=torch.float64)
        reads = torch.rand(2, _READS, size, 3, m, generator=rng, dtype=torch.float64)
        outcomes = _trajectory(
            bits,
            data,
            checks,
            support,
            decoder,
            uniforms < px,
            reads < pm,
            uniforms[..., 0] < px.mean(),
            pm,
        )
        changed = outcomes[3] != outcomes[4]
        rescued += int((changed & (outcomes[4] == outcomes[0])).sum())
        regressed += int((changed & (outcomes[3] == outcomes[0])).sum())
        total += outcomes.sum(1)
        flips += (outcomes ^ outcomes[:1]).sum(1)
    rows = {}
    for name, ones, errors in zip(
        ("ideal", "bare", "encoded_raw", "corrected", "joint"),
        total.tolist(),
        flips.tolist(),
        strict=True,
    ):
        estimate = 1 - 2 * ones / shots
        rows[name] = dict(
            ones=ones,
            energy=estimate,
            absolute_error=abs(estimate - energy),
            flips=errors,
            flip_rate=errors / shots,
            standard_error=math.sqrt(max(0.0, 1 - estimate**2) / shots),
        )
    return dict(
        model="css_z_trajectories_x_only",
        distance=distance,
        shots=shots,
        seed=seed,
        reference_energy=energy,
        angles=[a, b],
        observable="Z2",
        logical_cx=_CNOTS,
        device="cpu",
        data_rates=data_rates,
        z_check_rates=check_rates,
        bare_rate=float(px.mean()),
        results=rows,
        history_search=dict(
            max_edits=MAX_EDITS,
            rescued=rescued,
            regressed=regressed,
            net_flip_reduction=(rescued - regressed) / shots,
        ),
        resources=dict(
            logical_qubits=3,
            data_qubits=3 * n,
            z_check_ancillas=3 * m,
            transversal_cx=2 * n,
            check_reads=2 * _READS * 3 * m,
            check_cx=2 * _READS * 3 * int(checks.sum()),
            data_fault_layers=3,
            terminal_data_measurements=3 * n,
        ),
    )
