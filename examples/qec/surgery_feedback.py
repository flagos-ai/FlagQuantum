"""Drive Clifford+T trajectories with decoded surgery faults and a 15-to-1 factory."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray

import flagquantum as fq
from examples.qec.surgery_channel import _channel, _residuals
from examples.qec.surgery_distillation import _factory_state
from examples.qec.surgery_injection import _magic
from examples.qec.surgery_plan import _lower
from flagquantum.core.ir import CircuitIR, ensure_circuit_ir
from flagquantum.errors import CapabilityError
from flagquantum.qec.resources.fifteen_to_one import FifteenToOneFactory
from flagquantum.simulation.unitary import get_unitary

_State = NDArray[np.complex128]
_Bits = NDArray[np.uint8]


def _fault(state: _State, mask: int, errors: _Bits) -> None:
    """Apply the low Z and X bits of one joint residual per trajectory."""
    cols = np.arange(state.shape[1])
    rows = (errors & 1) != 0
    state[np.ix_(rows, (cols & mask) != 0)] *= -1
    rows = (errors & 2) != 0
    state[rows] = state[rows][:, cols ^ mask]


def _inject(
    state: _State, mask: int, resources: _State, errors: _Bits, rng: np.random.Generator
) -> NDArray[np.bool_]:
    """Contract CX and Z readout. Only the decoded bit drives feedback."""
    bit = ((np.arange(state.shape[1]) & mask) != 0).astype(int)
    # The target's Z fault commutes with readout. Its X fault flips the
    # observed result while the unflipped Kraus index selects the data map.
    zero = state * resources[:, bit]
    p0 = np.sum(np.abs(zero) ** 2, axis=1)
    one = rng.random(len(state)) >= p0
    state[:] = np.where(one[:, None], state * resources[:, 1 - bit], zero)
    state /= np.linalg.norm(state, axis=1, keepdims=True)
    _fault(state, mask, errors)
    return one ^ ((errors & 8) != 0)


def _phase(
    state: _State, mask: int, errors: _Bits, storage: _Bits, rng: np.random.Generator
) -> int:
    y = np.broadcast_to(np.array([1, 1j]) / np.sqrt(2), (len(state), 2)).copy()
    _fault(y, 1, storage)
    guard = _inject(state, mask, y, errors, rng)
    _fault(state, mask, guard.astype(np.uint8))
    return int(guard.sum())


def _distill(
    fd: int, p: float
) -> tuple[FifteenToOneFactory, float, torch.Tensor, torch.Tensor, NDArray[np.float64]]:
    model = FifteenToOneFactory(fd, fd, fd)
    acceptance, rho = _factory_state(model, p, 0.1)
    if not 0 < acceptance <= 1 + 1e-12 or not torch.allclose(
        rho, rho.mH, atol=1e-12, rtol=0
    ):
        raise ValueError("invalid postselected factory output")
    acceptance = min(1.0, acceptance)
    weights, vectors = torch.linalg.eigh((rho + rho.mH) / 2)
    if weights.min().item() < -1e-12 or abs(weights.sum().item() - 1) > 1e-12:
        raise ValueError("expected a positive normalized factory state")
    probs = weights.clamp_min(0).numpy()
    probs /= probs.sum()
    return model, acceptance, rho, vectors, probs


def _run(
    source: object,
    d: int,
    p: float,
    shots: int,
    seed: int,
    *,
    factory_distance: int | None = None,
    export: Path | None = None,
) -> dict[str, Any]:
    ir = ensure_circuit_ir(source)
    program, owners = _lower(ir)
    if not 1 <= ir.n_wires <= 6:
        raise CapabilityError("dense logical reference requires one to six wires")
    fd = d if factory_distance is None else factory_distance
    if any(type(x) is not int or x < 3 or x % 2 == 0 for x in (d, fd)):
        raise ValueError("use odd data and factory distances >= 3")
    if not 0 <= p < 0.01 or not 1 <= shots <= 100000 or not 0 <= seed < 2**63:
        raise ValueError(
            "require noise in [0,.01), 1 to 100000 shots and a nonnegative 63-bit seed"
        )
    counts = Counter(op.name for op in program)
    needs = {
        "h": counts["h"],
        "cx": counts["cx"],
        "inject": counts["s"] + 2 * counts["t"],
        "storage": counts["s"] + counts["t"],
    }
    if export:
        export.mkdir(parents=True, exist_ok=False)
    pools = {}
    channels = {}
    for i, (gate, count) in enumerate(needs.items()):
        if count == 0:
            continue
        c = _channel(gate, d, p)
        if export:
            c.to_file(export / f"{gate}.stim")
        samples = count * shots
        if p:
            faults = _residuals(c, samples, seed + i).numpy()
        else:
            c.detector_error_model()
            _, obs = c.compile_m2d_converter(skip_reference_sample=True).convert(
                measurements=c.reference_sample()[None, :], separate_observables=True
            )
            if obs.any():
                raise RuntimeError("incorrect noiseless logical reference")
            faults = np.zeros(samples, dtype=np.uint8)
        pools[gate] = iter(faults.reshape(count, shots))
        channels[gate] = dict(
            seed=seed + i,
            probes=samples,
            detectors=c.num_detectors,
            joint_residual_counts=np.bincount(
                faults, minlength=2**c.num_observables
            ).tolist(),
        )
    rng = np.random.default_rng(seed + 4)
    factory = None
    if counts["t"]:
        model, acceptance, rho, vectors, probs = _distill(fd, p)
        consumed = counts["t"] * shots
        attempts = int(rng.geometric(acceptance, consumed).sum())
        factory = dict(
            distance=fd,
            physical_qubits=model.n_physical_qubits(),
            acceptance=acceptance,
            accepted=consumed,
            attempts=attempts,
            rejected=attempts - consumed,
            resource_infidelity=1 - torch.vdot(_magic(), rho @ _magic()).real.item(),
        )
    size = 1 << ir.n_wires
    state = np.zeros((shots, size), dtype=np.complex128)
    state[:, 0] = 1
    cols = np.arange(size)
    trace = []
    for op, owner in zip(program, owners, strict=True):
        mask = 1 << (ir.n_wires - 1 - op.wires[0])
        name = op.name
        step: dict[str, Any] = dict(source_index=owner, gate=name, wires=op.wires)
        if name == "h":
            state = (
                state[:, cols ^ mask] + state * np.where(cols & mask, -1, 1)
            ) / np.sqrt(2)
            _fault(state, mask, next(pools["h"]))
        elif name == "cx":
            target = 1 << (ir.n_wires - 1 - op.wires[1])
            state = state[:, cols ^ np.where(cols & mask, target, 0)]
            errors = next(pools["cx"])
            _fault(state, mask, errors)
            _fault(state, target, errors >> 2)
        elif name == "t":
            resources = vectors.T.numpy()[rng.choice(2, shots, p=probs)]
            guard = _inject(state, mask, resources, next(pools["inject"]), rng)
            step["conditional_s"] = int(guard.sum())
            # Reserve independent samples for both branches. Only execute S
            # on selected rows, with a fresh Y ancilla for each of them.
            selected = state[guard]
            step["conditional_z"] = _phase(
                selected,
                mask,
                next(pools["inject"])[guard],
                next(pools["storage"])[guard],
                rng,
            )
            state[guard] = selected
        elif name == "s":
            step["conditional_z"] = _phase(
                state, mask, next(pools["inject"]), next(pools["storage"]), rng
            )
        elif name in ("x", "y", "z", "i"):
            if name in ("x", "y"):
                state = state[:, cols ^ mask]
            if name in ("y", "z"):
                state[:, (cols & mask) != 0] *= -1
        else:
            raise CapabilityError(f"unsupported lowered opcode {name}")
        trace.append(step)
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
        mean_state_fidelity=float(fidelity.mean()),
        standard_error=float(fidelity.std(ddof=1) / np.sqrt(shots))
        if shots > 1
        else None,
        factory=factory,
        channels=channels,
        trace=trace,
        scope="Zero-input hybrid trajectories with independent MWPM-decoded gadgets, ideal syndrome boundaries, Pauli operations and Y seeds before noisy storage. Factory retries have no waiting noise. This is not a continuous physical simulation.",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--ir", type=Path)
    group.add_argument("--plan", type=Path)
    parser.add_argument("--distance", type=int, default=3)
    parser.add_argument("--factory-distance", type=int)
    parser.add_argument("--noise", type=float, default=0.001)
    parser.add_argument("--shots", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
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
                factory_distance=args.factory_distance,
                export=args.export,
            ),
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
