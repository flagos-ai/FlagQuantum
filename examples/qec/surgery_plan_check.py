"""Small-program ideal operator checks for the compiled surgery plan."""

from __future__ import annotations

from functools import lru_cache
from math import sqrt
from typing import Any

import torch

from examples.qec import surgery_phase
from examples.qec.surgery_injection import (
    _Branch,
    _instrument,
    _magic,
    _Pauli,
    _references,
)
from examples.qec.surgery_plan import _Protocol
from examples.qec.surgery_sequence import _append, _Frame
from flagquantum.core.ir import CircuitIR
from flagquantum.errors import CapabilityError
from flagquantum.simulation.unitary import get_unitary

_DTYPE = torch.complex128


@lru_cache(maxsize=2)
def _cx_signs(seed: int) -> tuple[bool, bool]:
    """Check both reference pairs before using the measured byproducts."""
    import stim

    circuit = stim.Circuit()
    frame = _append(circuit, _Frame(), 0, 0)
    sim = _references(seed)
    sim.do(circuit)
    bits = sim.current_measurement_record()
    x = _Pauli.resolve(frame, 1, bits).x
    z = _Pauli.resolve(frame, 0, bits).z
    for word, negative in (
        ("X30*X0*X3*X6*X18*X21*X24", z),
        ("Z30*Z0*Z1*Z2", False),
        ("X31*X18*X21*X24", False),
        ("Z31*Z0*Z1*Z2*Z18*Z19*Z20", x),
    ):
        if sim.peek_observable_expectation(stim.PauliString(word)) != (-1) ** negative:
            raise ValueError("CNOT frame disagrees with the encoded reference")
    return x, z


@lru_cache(maxsize=2)
def _single_clifford(name: str) -> torch.Tensor:
    """Validate the two physical Clifford templates on an encoded Bell pair."""
    import stim

    sim = surgery_phase._reference(42)
    if name == "s":
        accepted = surgery_phase._apply(
            sim, surgery_phase._preparation(), surgery_phase._transfer()
        )
        if not accepted or surgery_phase._recovery(sim) != "clean":
            raise ValueError("verified S did not preserve the reference")
        return torch.diag(torch.tensor([1, 1j], dtype=_DTYPE))
    if name != "h":
        raise ValueError("expected H or S")
    sim.h(*range(9))
    # Rotate the square clockwise by relabeling the two four-site cycles.
    for cycle in ((0, 2, 8, 6), (1, 5, 7, 3)):
        for target in cycle[1:]:
            sim.swap(cycle[0], target)
    for word in ("X30*Z0*Z1*Z2", "Z30*X0*X3*X6"):
        if sim.peek_observable_expectation(stim.PauliString(word)) != 1:
            raise ValueError("rotated H failed reference check")
    return torch.tensor([[1, 1], [1, -1]], dtype=_DTYPE) / sqrt(2)


@lru_cache(maxsize=8)
def _injection(incoming: _Pauli, seed: int) -> tuple[_Branch, ...]:
    return _instrument(_magic(), incoming=incoming, seed=seed)


def _apply(
    operator: torch.Tensor, wires: tuple[int, ...], gate: torch.Tensor, width: int
) -> torch.Tensor:
    """Left-multiply only the named output axes, in FlagQuantum MSB order."""
    axes = list(wires) + [i for i in range(width) if i not in wires] + [width]
    view = operator.reshape(*([2] * width), -1).permute(axes)
    result = gate @ view.reshape(gate.shape[0], -1)
    return (
        result.reshape(view.shape)
        .permute([axes.index(i) for i in range(width + 1)])
        .reshape(operator.shape)
    )


def _trace(
    steps: list[dict[str, Any]], width: int, seed: int
) -> tuple[torch.Tensor, list[dict[str, Any]]]:
    frames = [_Pauli() for _ in range(width)]
    operator = torch.eye(1 << width, dtype=_DTYPE)
    trace = []
    for step in steps:
        name = step["opcode"]
        wires = tuple(step["wires"])
        protocol = _Protocol(**step["protocol"])
        values = {"one": True}
        for j, w in enumerate(wires):
            values[f"x{j}"] = frames[w].x
            values[f"z{j}"] = frames[w].z
        gate = None
        branch = None
        if name == "cx":
            xt, zc = _cx_signs(seed)
            values.update(target_x=xt, control_z=zc)
            byproduct = torch.kron(_Pauli(z=zc).matrix(), _Pauli(x=xt).matrix())
            gate = byproduct @ torch.eye(4, dtype=_DTYPE)[[0, 1, 3, 2]]
        elif name == "t":
            branch = _injection(frames[wires[0]], seed)[seed % 2]
            values.update(
                raw=bool(branch.readout),
                target_x=branch.target_x,
                control_z=branch.control_z,
            )
            gate = branch.operator * sqrt(2)
        elif name in ("s", "h"):
            gate = _single_clifford(name)
        elif name not in ("x", "y", "z", "i"):
            raise CapabilityError(f"unexpected primitive {name}")
        result = protocol.evaluate(values)
        for j, w in enumerate(wires):
            frames[w] = _Pauli(
                result.get(f"out_x{j}", frames[w].x),
                result.get(f"out_z{j}", frames[w].z),
            )
        if branch is not None and (
            result["guard"] != branch.apply_s or frames[wires[0]] != branch.outgoing
        ):
            raise ValueError("injection frame or conditional S disagrees with plan")
        if gate is not None:
            operator = _apply(operator, wires, gate, width)
        trace.append(
            {
                "index": step["index"],
                "measurements": {key: values[key] for key in protocol.measurements},
                "conditional_s": result.get("guard"),
                "frame_xz": [[f.x, f.z] for f in frames],
            }
        )
    for w, frame in enumerate(frames):
        operator = _apply(operator, (w,), frame.matrix().mH, width)
    return operator, trace


def _verify(plan: dict[str, Any]) -> dict[str, Any]:
    """Compare two selected ideal trajectories up to one global phase each."""
    source = CircuitIR.from_dict(plan["source"])
    if plan["resources"] is None:
        raise CapabilityError("cannot verify an infeasible schedule")
    if not 1 <= source.n_wires <= 6:
        raise CapabilityError("dense reference verification supports 1 to 6 wires")
    reference = get_unitary(source, dtype=_DTYPE, device="cpu")
    runs = []
    for seed in (0, 5):
        actual, trace = _trace(plan["steps"], source.n_wires, seed)
        phase = torch.vdot(reference.flatten(), actual.flatten())
        error = float((actual - reference * phase.sgn()).abs().max())
        if not error < 1e-10:
            raise ValueError(f"plan disagrees with source unitary by {error}")
        runs.append(
            {
                "template_seed": seed,
                "max_abs_error": error,
                "Y_states_consumed": plan["resources"]["Y_states_unconditional"]
                + sum(step["conditional_s"] is True for step in trace),
                "trace": trace,
            }
        )
    return {
        "scope": "Two selected ideal logical trajectories, with reusable local Clifford templates. No physical timing or noise simulation.",
        "runs": runs,
    }
