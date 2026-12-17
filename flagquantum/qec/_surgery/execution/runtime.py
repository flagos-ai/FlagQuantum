"""Decode across logical operations and simulate finite factory queues per trajectory."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray

from flagquantum.core.ir import ensure_circuit_ir
from flagquantum.errors import CapabilityError
from flagquantum.qec._surgery.decoding.channel import _Gates, _window
from flagquantum.qec._surgery.decoding.distance import _decoded_batches
from flagquantum.qec._surgery.execution.feedback import (
    _distill,
    _fault,
    _inject,
    _State,
)
from flagquantum.qec._surgery.planning.plan import _lower
from flagquantum.qec._surgery.planning.transport import _DEFAULT_HARDWARE, _Hardware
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
    hardware: _Hardware = _DEFAULT_HARDWARE,
    stats: dict[str, int] | None = None,
) -> tuple[_Errors, int]:
    c = _window(
        width, gates, d, p, inject=inject, wait=wait, hold=hold, hardware=hardware
    )
    if export:
        c.to_file(export)
    if hardware.full_pymatching and (p or hardware.swap_error):
        # Both arrays use flips relative to the same noiseless reference.
        import pymatching

        matcher = pymatching.Matching.from_detector_error_model(
            c.detector_error_model(decompose_errors=True)
        )
        events, actual = c.compile_detector_sampler(seed=seed).sample(
            shots, separate_observables=True
        )
        predicted = matcher.decode_batch(events)
        return (actual ^ predicted).astype(np.uint8), c.num_detectors
    ideal = c.without_noise()
    _, ref = ideal.compile_m2d_converter(skip_reference_sample=True).convert(
        measurements=ideal.reference_sample()[None, :], separate_observables=True
    )
    if ref.any():
        raise RuntimeError("unexpected reference sign")
    if not p and not hardware.swap_error:
        ideal.detector_error_model()
        return np.zeros((shots, c.num_observables), dtype=np.uint8), c.num_detectors
    if hardware.window:
        from flagquantum.qec._surgery.decoding.stream import _online

        return (
            _online(
                c,
                shots,
                seed,
                hardware.window,
                hardware.commit,
                stats,
                hardware.syndrome_bytes,
            ),
            c.num_detectors,
        )
    packed = torch.cat(
        [
            actual ^ prediction
            for prediction, actual in _decoded_batches(c, shots, seed, decompose=True)
        ]
    )
    return (
        np.unpackbits(
            packed.numpy(), axis=1, bitorder="little", count=c.num_observables
        ),
        c.num_detectors,
    )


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
    hardware: _Hardware = _DEFAULT_HARDWARE,
) -> NDArray[np.bool_]:
    width = state.shape[1].bit_length() - 1
    errors = np.empty((len(state), 2 * (width + int(wire is not None))), dtype=np.uint8)
    pairs, group = np.unique(np.column_stack((wait, hold)), axis=0, return_inverse=True)
    for i, (delay, age) in enumerate(pairs.tolist()):
        rows = np.flatnonzero(group.reshape(-1) == i)
        name = f"window-{len(log):04d}.stim"
        batch_seed = seed + len(log)
        stats: dict[str, int] = {}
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
            hardware,
            stats,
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
                **stats,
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
    guard = _inject(state, 1 << (width - 1 - wire), resources, bits, rng)
    if hardware.feedback_cycles:
        # Only past events may determine the guard. Decode storage during
        # controller latency separately, before executing the chosen branch.
        delay = np.full(len(state), hardware.feedback_cycles, dtype=np.int64)
        _apply_window(
            state,
            (),
            d,
            0.0 if hardware.ideal_feedback else p,
            None,
            None,
            delay,
            np.zeros_like(delay),
            rng,
            seed,
            log,
            export,
            hardware,
        )
        log[-1]["controller_cycles"] = hardware.feedback_cycles
    return guard


def _run(
    source: object,
    d: int,
    p: float,
    shots: int,
    seed: int,
    *,
    factories: int = 1,
    factory_distance: int | None = None,
    factory_start: int = 0,
    wait_noise: bool = True,
    export: Path | None = None,
    hardware: _Hardware = _DEFAULT_HARDWARE,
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
    if type(factory_start) is not int or not 0 <= factory_start < 2**31:
        raise ValueError("invalid factory start cycle")
    hardware.validate(width)
    routes = []
    for op in program:
        if op.name in ("cx", "s", "t"):
            control = op.wires[0]
            target = op.wires[1] if op.name == "cx" else width
            path = hardware.path(width, control, target)
            if path:
                routes.append(
                    dict(
                        gate=op.name,
                        wires=op.wires,
                        outbound=path,
                        hops=hardware.hops(width, control, target),
                    )
                )
    if export:
        export.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(seed)
    demand = sum(op.name == "t" for op in program)
    factory = None
    if demand:
        model, acceptance, _, vectors, probs = _distill(fd, p)
        if hardware.ideal_injection or hardware.ideal_factory_output:
            _, _, _, vectors, probs = _distill(fd, 0.0)
        attempts = rng.geometric(acceptance, (shots, demand))
        supply = _Supply(attempts, factories, 6 * fd)
        supply.ready += factory_start
        factory = dict(
            start_cycle=factory_start,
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
    moved = zeros.copy()
    delayed = zeros.copy()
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
                hops = hardware.hops(width, q, op.wires[1])
                moved += hops
                clock += 5 * d + hops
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
                hardware,
            )
            pending = ()
            hops = hardware.hops(width, q, width)
            moved += hops
            delayed += hardware.feedback_cycles
            clock += 5 * d + hops + hardware.feedback_cycles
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
                    hardware,
                )
                _fault(selected, mask, correction.astype(np.uint8))
                state[guard] = selected
                moved[guard] += hops
                delayed[guard] += hardware.feedback_cycles
                clock[guard] += 5 * d + hops + hardware.feedback_cycles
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
            state,
            pending,
            d,
            p,
            None,
            None,
            zeros,
            zeros,
            rng,
            seed + 1,
            log,
            export,
            hardware,
        )
    target_state = get_unitary(ir, dtype=torch.complex128, device="cpu")[:, 0].numpy()
    if not np.allclose(np.linalg.norm(state, axis=1), 1, atol=1e-10, rtol=0):
        raise RuntimeError("trajectory lost normalization")
    fidelity = np.abs(state @ target_state.conj()) ** 2
    return dict(
        source=ir.to_dict(),
        distance=d,
        noise=p,
        shots=shots,
        seed=seed,
        wait_noise=wait_noise,
        decoder=(
            "sliding_pymatching"
            if hardware.window
            else ("full_pymatching" if hardware.full_pymatching else "sparse_blossom")
        ),
        window_rounds=hardware.window,
        commit_rounds=hardware.commit,
        controller_cycles=hardware.feedback_cycles,
        swap_error=hardware.swap_error,
        blocked=sorted(hardware.blocked),
        tile_links=sorted(hardware.links) if hardware.links is not None else None,
        couplings=(
            sorted(hardware.couplings) if hardware.couplings is not None else None
        ),
        syndrome_bytes=hardware.syndrome_bytes,
        routes=routes,
        mean_transfer_cycles=float(moved.mean()),
        mean_controller_cycles=float(delayed.mean()),
        factory=factory,
        mean_wait_cycles=float(waited.mean()),
        mean_inventory_cycles=float(stored.mean()),
        mean_cycles=float(clock.mean()),
        p95_cycles=int(np.quantile(clock, 0.95, method="higher")),
        mean_state_fidelity=float(fidelity.mean()),
        standard_error=(
            float(fidelity.std(ddof=1) / np.sqrt(shots)) if shots > 1 else None
        ),
        feedback=trace,
        windows=log,
        scope="Independent histories at feedback boundaries. Ideal Pauli gates and Y seeds. No spectator noise during active gates. Routed transfers assume transversal inter-tile SWAPs. Sliding decisions approximate full matching.",
    )


def run_surgery(
    source: object,
    *,
    distance: int = 3,
    noise: float = 0.001,
    shots: int = 2000,
    seed: int = 42,
    factories: int = 1,
    factory_distance: int | None = None,
    factory_start: int = 0,
    wait_noise: bool = True,
    window: int = 0,
    commit: int | None = None,
    feedback_cycles: int = 0,
    full_pymatching: bool = False,
    route: bool = False,
    swap_error: float | None = None,
    blocked: tuple[tuple[int, int], ...] = (),
    tile_links: tuple[tuple[tuple[int, int], tuple[int, int]], ...] | None = None,
    couplings: tuple[tuple[int, int], ...] | None = None,
    syndrome_bytes: int | None = None,
    export: Path | None = None,
) -> dict[str, Any]:
    """Simulate a static Clifford+T program by lattice surgery from a circuit or CircuitIR.

    Set factory_start to delay the initial production batch by that many cycles.
    Set full_pymatching for offline PyMatching with window zero.
    Use a positive window for incremental matching. The optional syndrome_bytes
    limit caps retained detector bytes per batch, excluding simulator and graph
    memory. Set route, swap_error or undirected tile_links to enable transfers.
    Optional couplings constrain physical CX and SWAP pairs by probe qubit ID.
    Times are in modeled QEC cycles. Results include trajectories' mean output
    fidelity against the ideal zero-input circuit. Supports one to six qubits.

    Examples:
        >>> import flagquantum as fq
        >>> from flagquantum.experimental.qec import run_surgery
        >>> result = run_surgery(fq.Circuit(1).h(0), noise=0, shots=2)
        >>> result["mean_cycles"]
        3.0
    """
    if any(
        type(x) is not int for x in (window, feedback_cycles, shots, seed, factories)
    ) or (commit is not None and type(commit) is not int):
        raise ValueError("counts and seeds must be integers")
    if type(full_pymatching) is not bool:
        raise ValueError("full_pymatching must be a boolean")
    hardware = _Hardware(
        full_pymatching=full_pymatching,
        window=window,
        commit=commit if commit is not None else (max(1, window // 3) if window else 0),
        feedback_cycles=feedback_cycles,
        swap_error=(
            swap_error
            if swap_error is not None
            else (noise if route or tile_links is not None else None)
        ),
        blocked=frozenset((x, y) for x, y in blocked),
        links=(
            frozenset(((x, y), (u, v)) for (x, y), (u, v) in tile_links)
            if tile_links is not None
            else None
        ),
        couplings=(
            frozenset((a, b) for a, b in couplings) if couplings is not None else None
        ),
        syndrome_bytes=syndrome_bytes,
    )
    return _run(
        source,
        distance,
        noise,
        shots,
        seed,
        factories=factories,
        factory_distance=factory_distance,
        factory_start=factory_start,
        wait_noise=wait_noise,
        hardware=hardware,
        export=export,
    )
