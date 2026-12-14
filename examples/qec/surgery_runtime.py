"""Decode across logical operations and simulate finite factory queues per trajectory."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray

import flagquantum as fq
from examples.qec.surgery_channel import _Gates, _window
from examples.qec.surgery_distance import _decoded_batches
from examples.qec.surgery_feedback import _distill, _fault, _inject, _State
from examples.qec.surgery_plan import _lower
from flagquantum.core.ir import CircuitIR, ensure_circuit_ir
from flagquantum.errors import CapabilityError
from flagquantum.simulation.unitary import get_unitary

_Times = NDArray[np.int64]
_Errors = NDArray[np.uint8]


class _Supply:
    """One output slot per factory. Start only enough jobs to satisfy demand."""

    def __init__(self, attempts: _Times, lanes: int, period: int) -> None:
        if lanes < 1 or period < 1 or attempts.ndim != 2 or np.any(attempts < 1):
            raise ValueError("invalid production schedule")
        self.duration = attempts * period
        self.ready = self.duration[:, :lanes].copy()
        self.next_job = self.ready.shape[1]
        self.taken = 0

    def take(self, clock: _Times) -> tuple[_Times, _Times]:
        if self.taken == self.duration.shape[1]:
            raise RuntimeError("no outstanding factory demand")
        rows = np.arange(len(clock))
        lane = self.ready.argmin(axis=1)
        ready = self.ready[rows, lane]
        wait = np.maximum(ready - clock, 0)
        age = np.maximum(clock - ready, 0)
        if self.next_job < self.duration.shape[1]:
            self.ready[rows, lane] = clock + wait + self.duration[:, self.next_job]
            self.next_job += 1
        else:
            self.ready[rows, lane] = np.iinfo(np.int64).max
        self.taken += 1
        return wait, age


def _sample(
    width: int,
    gates: _Gates,
    d: int,
    p: float,
    inject: int | None,
    wait: int,
    hold: int,
    shots: int,
    seed: int,
    export: Path | None,
) -> tuple[_Errors, int]:
    c = _window(width, gates, d, p, inject=inject, wait=wait, hold=hold)
    if export:
        c.to_file(export)
    ideal = c.without_noise()
    _, ref = ideal.compile_m2d_converter(skip_reference_sample=True).convert(
        measurements=ideal.reference_sample()[None, :], separate_observables=True
    )
    if ref.any():
        raise RuntimeError("unexpected reference sign")
    if not p:
        ideal.detector_error_model()
        return np.zeros((shots, c.num_observables), dtype=np.uint8), c.num_detectors
    packed = torch.cat(
        [
            actual ^ prediction
            for prediction, actual in _decoded_batches(c, shots, seed, decompose=True)
        ]
    )
    return np.unpackbits(
        packed.numpy(), axis=1, bitorder="little", count=c.num_observables
    ), c.num_detectors


def _apply_window(
    state: _State,
    gates: _Gates,
    d: int,
    p: float,
    wire: int | None,
    resources: _State | None,
    wait: _Times,
    hold: _Times,
    rng: np.random.Generator,
    seed: int,
    log: list[dict[str, Any]],
    export: Path | None,
) -> NDArray[np.bool_]:
    width = state.shape[1].bit_length() - 1
    errors = np.empty((len(state), 2 * (width + int(wire is not None))), dtype=np.uint8)
    pairs, group = np.unique(np.column_stack((wait, hold)), axis=0, return_inverse=True)
    for i, (delay, age) in enumerate(pairs.tolist()):
        rows = np.flatnonzero(group.reshape(-1) == i)
        name = f"window-{len(log):04d}.stim"
        batch_seed = seed + len(log)
        errors[rows], detectors = _sample(
            width,
            gates,
            d,
            p,
            wire,
            delay,
            age,
            len(rows),
            batch_seed,
            export / name if export else None,
        )
        log.append(
            dict(
                probe=name,
                gates=gates,
                injection_wire=wire,
                wait_cycles=delay,
                resource_cycles=age,
                shots=len(rows),
                seed=batch_seed,
                detectors=detectors,
                nonzero_residuals=int(errors[rows].any(axis=1).sum()),
            )
        )
    for q in range(width):
        if q != wire:
            _fault(
                state, 1 << (width - 1 - q), errors[:, 2 * q] + 2 * errors[:, 2 * q + 1]
            )
    if wire is None:
        return np.zeros(len(state), dtype=bool)
    if resources is None:
        raise ValueError("missing injection resource")
    bits = errors[:, 2 * wire] + 2 * errors[:, 2 * wire + 1] + 8 * errors[:, -1]
    return _inject(state, 1 << (width - 1 - wire), resources, bits, rng)


def _run(
    source: object,
    d: int,
    p: float,
    shots: int,
    seed: int,
    *,
    factories: int = 1,
    factory_distance: int | None = None,
    wait_noise: bool = True,
    export: Path | None = None,
) -> dict[str, Any]:
    ir = ensure_circuit_ir(source)
    program, owners = _lower(ir)
    width = ir.n_wires
    fd = d if factory_distance is None else factory_distance
    if not 1 <= width <= 6:
        raise CapabilityError("dense reference supports one to six wires")
    if any(type(x) is not int or x < 3 or x % 2 == 0 for x in (d, fd)):
        raise ValueError("require odd distances >=3")
    if (
        not 0 <= p < 0.01
        or not 1 <= shots <= 100000
        or not 0 <= seed < 2**63
        or factories < 1
    ):
        raise ValueError("invalid noise, shots, seed or factory count")
    if export:
        export.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(seed)
    demand = sum(op.name == "t" for op in program)
    factory = None
    if demand:
        model, acceptance, _, vectors, probs = _distill(fd, p)
        attempts = rng.geometric(acceptance, (shots, demand))
        supply = _Supply(attempts, factories, 6 * fd)
        factory = dict(
            count=factories,
            distance=fd,
            qubits=factories * model.n_physical_qubits(),
            period_cycles=6 * fd,
            acceptance=acceptance,
            accepted=shots * demand,
            attempts=int(attempts.sum()),
        )
    cols = np.arange(1 << width)
    state = np.zeros((shots, len(cols)), dtype=np.complex128)
    state[:, 0] = 1
    zeros = np.zeros(shots, dtype=np.int64)
    clock = zeros.copy()
    waited = zeros.copy()
    stored = zeros.copy()
    log: list[dict[str, Any]] = []
    trace = []
    pending: _Gates = ()
    y = np.broadcast_to(np.array([1, 1j]) / np.sqrt(2), (shots, 2))
    for op, owner in zip(program, owners, strict=True):
        q = op.wires[0]
        mask = 1 << (width - 1 - q)
        name = op.name
        if name in ("h", "cx"):
            pending += ((name, op.wires),)
            if name == "h":
                state = (
                    state[:, cols ^ mask] + state * np.where(cols & mask, -1, 1)
                ) / np.sqrt(2)
                clock += d
            else:
                state = state[
                    :, cols ^ np.where(cols & mask, 1 << (width - 1 - op.wires[1]), 0)
                ]
                clock += 5 * d
        elif name in ("i", "x", "y", "z"):
            # Ideal Paulis change only the signs of propagated Pauli faults.
            if name in ("x", "y"):
                state = state[:, cols ^ mask]
            if name in ("z", "y"):
                state[:, (cols & mask) != 0] *= -1
        elif name in ("s", "t"):
            if name == "t":
                wait, hold = supply.take(clock)
                clock += wait
                waited += wait
                stored += hold
                resources = vectors.T.numpy()[rng.choice(2, shots, p=probs)]
            else:
                wait, hold = zeros, zeros + d
                resources = y
            guard = _apply_window(
                state,
                pending,
                d,
                p,
                q,
                resources,
                wait if wait_noise else zeros,
                hold if wait_noise or name == "s" else zeros,
                rng,
                seed + 1,
                log,
                export,
            )
            pending = ()
            clock += 5 * d
            if name == "s":
                _fault(state, mask, guard.astype(np.uint8))
            elif guard.any():
                selected = state[guard]
                correction = _apply_window(
                    selected,
                    (),
                    d,
                    p,
                    q,
                    y[guard],
                    zeros[guard],
                    zeros[guard] + d,
                    rng,
                    seed + 1,
                    log,
                    export,
                )
                _fault(selected, mask, correction.astype(np.uint8))
                state[guard] = selected
                clock[guard] += 5 * d
            trace.append(
                dict(
                    source_index=owner,
                    gate=name,
                    guard_true=int(guard.sum()),
                    mean_wait=float(wait.mean()),
                    mean_resource_cycles=float(hold.mean()),
                    mean_end=float(clock.mean()),
                )
            )
        else:
            raise CapabilityError(f"unsupported lowered gate {name}")
    if pending:
        _apply_window(
            state, pending, d, p, None, None, zeros, zeros, rng, seed + 1, log, export
        )
    target = get_unitary(ir, dtype=torch.complex128, device="cpu")[:, 0].numpy()
    if not np.allclose(np.linalg.norm(state, axis=1), 1, atol=1e-10, rtol=0):
        raise RuntimeError("trajectory lost normalization")
    fidelity = np.abs(state @ target.conj()) ** 2
    return dict(
        source=ir.to_dict(),
        distance=d,
        noise=p,
        shots=shots,
        seed=seed,
        wait_noise=wait_noise,
        factory=factory,
        mean_wait_cycles=float(waited.mean()),
        mean_inventory_cycles=float(stored.mean()),
        mean_cycles=float(clock.mean()),
        p95_cycles=int(np.quantile(clock, 0.95, method="higher")),
        mean_state_fidelity=float(fidelity.mean()),
        standard_error=float(fidelity.std(ddof=1) / np.sqrt(shots))
        if shots > 1
        else None,
        feedback=trace,
        windows=log,
        scope="One MWPM history through each injection readout or program end. Ideal feedback boundaries, Pauli gates, Y seeds and controller. No routing or spectator noise during active gates.",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--ir", type=Path)
    group.add_argument("--plan", type=Path)
    parser.add_argument("--distance", type=int, default=3)
    parser.add_argument("--factory-distance", type=int)
    parser.add_argument("--factories", type=int, default=1)
    parser.add_argument("--noise", type=float, default=0.001)
    parser.add_argument("--shots", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-wait-noise", action="store_true")
    parser.add_argument("--export", type=Path)
    args = parser.parse_args()
    path = args.ir or args.plan
    if path:
        data = json.loads(path.read_text(encoding="utf-8"))
        source = CircuitIR.from_dict(data["source"] if args.plan else data)
    else:
        source = fq.Circuit(2).h(0).x(1).cx(0, 1).t(1).s(0).tdg(0).cx(1, 0).to_ir()
    print(
        json.dumps(
            _run(
                source,
                args.distance,
                args.noise,
                args.shots,
                args.seed,
                factories=args.factories,
                factory_distance=args.factory_distance,
                wait_noise=not args.no_wait_noise,
                export=args.export,
            ),
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
