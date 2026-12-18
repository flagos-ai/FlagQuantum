"""Emit routed distance-three Stim fragments with explicit classical branches."""

from __future__ import annotations

import argparse
import json
from functools import lru_cache
from itertools import product
from math import prod, sqrt
from pathlib import Path
from typing import TYPE_CHECKING, Any

from examples.qec import surgery_phase
from examples.qec.encoded_surgery import _CODE, _product
from examples.qec.surgery_boundary import _output, _surgery
from examples.qec.surgery_sequence import _prepare_auxiliary
from flagquantum.errors import CapabilityError

if TYPE_CHECKING:
    import stim

# rho_A = (I + (X+Y)/sqrt(2))/2. These signed coefficients are not probabilities.
_WEIGHTS = {"+": 0.5, "-": 0.5 - 1 / sqrt(2), "Y": 1 / sqrt(2)}


def _initial(state: str) -> stim.Circuit:
    import stim

    checks = [
        stim.PauliString(
            _product("X" if op.x_qubits else "Z", op.x_qubits or op.z_qubits)
        )
        for op in _CODE.stabilizers
    ]
    checks.append(
        stim.PauliString(
            {"0": "Z0*Z1*Z2", "+": "X0*X3*X6", "-": "-X0*X3*X6", "Y": "Y0*Z1*Z2*X3*X6"}[
                state
            ]
        )
    )
    circuit = stim.Circuit("R 0 1 2 3 4 5 6 7 8")
    circuit += stim.Tableau.from_stabilizers(checks).to_circuit()
    return circuit


def _remap(
    source: stim.Circuit, mapping: dict[int, int], noise: float = 0
) -> stim.Circuit:
    """Keep record references relative to their fragment. Add noise to bare gates."""
    import stim

    out = stim.Circuit()
    for op in source:
        targets = [
            mapping[t.value] if t.is_qubit_target else t for t in op.targets_copy()
        ]
        if noise and op.name in ("CX", "CY", "CZ", "SWAP"):
            # Stim fuses consecutive gates even when pairs share a wire.
            # Insert the fault before the next pair can propagate it.
            for i, (a, b) in enumerate(op.target_groups()):
                pair = targets[2 * i : 2 * i + 2]
                out.append(op.name, pair, op.gate_args_copy(), tag=op.tag)
                if a.is_qubit_target and b.is_qubit_target:
                    out.append("DEPOLARIZE2", pair, noise)
            continue
        out.append(op.name, targets, op.gate_args_copy(), tag=op.tag)
        if noise and op.name in ("S", "H", "X", "Y", "Z"):
            out.append("DEPOLARIZE1", targets, noise)
    return out


def _move(path: list[int], p: float) -> stim.Circuit:
    import stim

    circuit = stim.Circuit()
    for start, end in zip(path, path[1:], strict=False):
        pairs = [v for i in range(9) for v in (start + i, end + i)]
        circuit.append("SWAP", pairs)
        circuit.append("DEPOLARIZE2", pairs, p)
        circuit.append("TICK")
    return circuit


def _emit(layout: dict[str, Any]) -> dict[str, Any]:
    """Use one 18-wire address range per tile and per-operation local work wires."""
    if layout["selected"]["distance"] != 3:
        raise CapabilityError("gate export requires a distance-three budget fit")

    import stim

    p = layout["physical_error"]
    width = layout["grid"][0]

    def base(cell: tuple[int, int]) -> int:
        return 18 * (cell[1] * width + cell[0])

    homes = [base(cell) for cell in layout["homes"]]
    init = stim.Circuit()
    for home in homes:
        init += _remap(_initial("0"), {i: home + i for i in range(9)})
    steps = []
    for row in layout["operations"]:
        name = row["opcode"]
        home = homes[row["wires"][0]]
        path = [base(cell) for cell in row["path"]]
        aux = row["auxiliary"]
        gate = stim.Circuit()
        step = {
            "index": row["index"],
            "opcode": name,
            "start": row["start"],
            "end": row["end"],
            "home": home,
        }
        if name in ("x", "y", "z", "h", "i"):
            single = stim.Circuit()
            if name == "h":
                single.append("H", range(9))
                for cycle in ((0, 2, 8, 6), (1, 5, 7, 3)):
                    for target in cycle[1:]:
                        single.append("SWAP", [cycle[0], target])
            if name in ("x", "y"):
                single.append("X", [0, 3, 6])
            if name in ("z", "y"):
                single.append("Z", [0, 1, 2])
            gate += _remap(single, {i: home + i for i in range(9)}, p)
        else:
            work = base(aux)
            # Half-turn the two data blocks and the auxiliary together.
            mapping = {27 + i: work + 9 + i for i in range(3)}
            mapping.update({32: work + 12, 33: work + 13})
            for local, origin in (
                (0, home),
                (9, work),
                (18, path[-1] if path else work),
            ):
                for i in range(9):
                    mapping[local + i] = origin + (8 - i if aux[1] == 0 else i)
            if name in ("cx", "t"):
                if name == "t":
                    step["resources"] = {
                        state: str(
                            _remap(_initial(state), {i: path[0] + i for i in range(9)})
                        )
                        for state in _WEIGHTS
                    }
                gate += _move(path, p)
                protocol = stim.Circuit()
                _prepare_auxiliary(protocol, p)
                protocol += _surgery(p)
                _output(protocol, p)
                gate += _remap(protocol, mapping)
                if name == "cx":
                    gate += _move(path[::-1], p)
                else:
                    step["readout"] = [mapping[18 + i] for i in range(9)]
            if name in ("s", "t"):
                step["verify_y"] = str(_remap(surgery_phase._preparation(), mapping, p))
                step["transfer_y"] = str(_remap(surgery_phase._transfer(), mapping, p))
                step["phase_guard"] = "majority_z_rows" if name == "t" else "always"
                step["phase_z"] = [mapping[i] for i in (0, 1, 2)]
        step["body"] = str(gate)
        steps.append(step)
    return {
        "physical_error": p,
        "initial": str(init),
        "homes": homes,
        "weights": _WEIGHTS,
        "steps": steps,
        "scope": "Serialized Stim fragments, immediate physical feedback, ideal input and resource preparation. Signed resource terms require a classical host. No idle noise or routing inside a tile.",
    }


def _majority(bits: list[bool]) -> bool:
    return sum(sum(bits[i : i + 3]) % 2 for i in (0, 3, 6)) >= 2


@lru_cache(maxsize=64)
def _parse(text: str) -> stim.Circuit:
    import stim

    return stim.Circuit(text)


def _run(
    bundle: dict[str, Any],
    resources: tuple[str, ...],
    seed: int,
    *,
    outcomes: tuple[bool, ...] | None = None,
) -> stim.TableauSimulator | None:
    """One trajectory of one signed term. A failed Y check rejects this shot."""
    import stim

    if len(resources) != sum("resources" in step for step in bundle["steps"]):
        raise ValueError("one resource term required per T")
    sim = stim.TableauSimulator(seed=seed)
    sim.do(_parse(bundle["initial"]))
    terms = iter(resources)
    forced = iter(outcomes) if outcomes is not None else None
    for step in bundle["steps"]:
        if "resources" in step:
            sim.do(_parse(step["resources"][next(terms)]))
        sim.do(_parse(step["body"]))
        if "readout" in step:
            wires = step["readout"]
            if forced is not None:
                parity = stim.PauliString(_product("Z", tuple(wires[:3])))
                if sim.peek_observable_expectation(parity) != 0:
                    raise ValueError("expected equiprobable Z branches")
                sim.postselect_observable(parity, desired_value=next(forced))
            sim.measure_many(*wires)
        if "phase_guard" not in step:
            continue
        if step["phase_guard"] == "majority_z_rows" and not _majority(
            sim.current_measurement_record()[-9:]
        ):
            continue
        prep = _parse(step["verify_y"])
        start = len(sim.current_measurement_record())
        sim.do(prep)
        bits = sim.current_measurement_record()
        if any(bits[start + i] for i in surgery_phase._verification_bits(prep)):
            return None
        sim.do(_parse(step["transfer_y"]))
        if _majority(sim.current_measurement_record()[-9:]):
            sim.z(*step["phase_z"])
    return sim


def _observable(homes: list[int], word: str) -> stim.PauliString:
    import stim

    if len(word) != len(homes) or set(word) - set("IXYZ"):
        raise ValueError("one I,X,Y,Z per logical wire required")
    result = stim.PauliString(max(homes) + 9)
    for base, axis in zip(homes, word, strict=True):
        if axis in "XY":
            result *= stim.PauliString(_product("X", (base, base + 3, base + 6)))
        if axis in "YZ":
            result *= stim.PauliString(_product("Z", (base, base + 1, base + 2)))
        if axis == "Y":
            result *= 1j
    return result


def _sample(bundle: dict[str, Any], word: str, repetitions: int) -> dict[str, Any]:
    """Sum signed terms and both equiprobable raw branches, sampling Pauli noise."""
    observable = _observable(bundle["homes"], word)
    count = sum("resources" in step for step in bundle["steps"])
    if repetitions < 1 or 6**count * repetitions > 100000:
        raise ValueError("choose 1 to 100000 total trajectories")
    runs = rejected = 0
    estimates = []
    accepted = []
    for _ in range(repetitions):
        value = mass = 0.0
        for terms in product(bundle["weights"], repeat=count):
            weight = prod(bundle["weights"][term] for term in terms) / 2**count
            for outcomes in product((False, True), repeat=count):
                runs += 1
                sim = _run(bundle, terms, seed=runs, outcomes=outcomes)
                if sim is None:
                    rejected += 1
                    continue
                mass += weight
                value += weight * sim.peek_observable_expectation(observable)
        estimates.append(value)
        accepted.append(mass)
    mean = sum(estimates) / repetitions
    stderr = (
        (
            sum((value - mean) ** 2 for value in estimates)
            / (repetitions * (repetitions - 1))
        )
        ** 0.5
        if repetitions > 1
        else None
    )
    return {
        "standard_error": stderr,
        "observable": word,
        "trajectories": runs,
        "rejected_trajectories": rejected,
        "signed_accepted_mass": sum(accepted) / repetitions,
        "signed_joint_expectation": sum(estimates) / repetitions,
        "scope": "Undecoded logical representative, signed estimates without postselection normalization. Noisy finite samples may exceed physical bounds.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--observable", required=True)
    parser.add_argument("--repetitions", type=int, default=1)
    args = parser.parse_args()
    print(
        json.dumps(
            _sample(
                json.loads(args.bundle.read_text(encoding="utf-8")),
                args.observable,
                args.repetitions,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
