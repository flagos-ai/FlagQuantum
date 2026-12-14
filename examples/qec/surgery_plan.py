"""Compile a static Clifford+T CircuitIR into a replayable protocol plan."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import flagquantum as fq
from flagquantum.algorithms._fault_tolerant_execution import (
    _estimate_execution,
    _MachineAssumptions,
)
from flagquantum.algorithms.logical_resources import (
    CLIFFORD_T_OPCODES,
    SURFACE_CODE_MODEL,
)
from flagquantum.compiler.basis_conversion import convert_basis
from flagquantum.core.ir import CircuitIR, ensure_circuit_ir
from flagquantum.errors import CapabilityError

_DURATIONS = (
    ("i", 1),
    ("x", 1),
    ("y", 1),
    ("z", 1),
    ("h", 2),
    ("s", 4),
    ("cx", 8),
    ("t", 12),
)
_EXPAND = {
    "sx": ("h", "s", "h"),
    "sxdg": ("h", "s", "z", "h"),
    "sdg": ("s", "z"),
    "tdg": ("t", "s", "z"),
}
_BASIS = tuple(op for op, _ in _DURATIONS) + tuple(_EXPAND)


def _machine(width: int) -> _MachineAssumptions:
    """Illustrative ticks, one periodic factory and one storage slot."""
    return _MachineAssumptions(
        name="illustrative_rotated_d3",
        time_unit="illustrative_tick",
        operation_durations=_DURATIONS,
        code_model=SURFACE_CODE_MODEL,
        code_distance=3,
        logical_data_capacity=width,
        factory_count=1,
        factory_physical_qubits=810,
        factory_startup=0,
        factory_period=19,
        inventory_capacity=1,
        initial_inventory=0,
        storage_physical_qubits_per_state=17,
        physical_qubit_budget=None,
    )


def _lower(source: CircuitIR) -> tuple[CircuitIR, list[int]]:
    """Preserve original indices through fixed basis translation and adjoints."""
    if source.measurements or source.observables:
        raise CapabilityError("expected a static unitary program without readout")
    for op in source:
        if op.name not in CLIFFORD_T_OPCODES or op.matrix is not None or op.params:
            raise CapabilityError(f"expected explicit Clifford+T, got {op.name}")
    converted = convert_basis(source, gates=_BASIS)
    lengths = {
        record.instruction_index: len(record.replacement_opcodes)
        for record in converted.decompositions
    }
    indices = [
        i for i in range(len(source.instructions)) for _ in range(lengths.get(i, 1))
    ]
    gates = []
    owners = []
    for owner, op in zip(indices, converted.program, strict=True):
        for name in _EXPAND.get(op.name, (op.name,)):
            gates.append(replace(op, name=name))
            owners.append(owner)
    return replace(converted.program, instructions=tuple(gates)).validate(), owners


@dataclass(frozen=True)
class _Protocol:
    """Local x0,z0 and x1,z1 name the incoming frames in operand order."""

    actions: tuple[str, ...]
    measurements: tuple[str, ...] = ()
    # Each assignment XORs terms. Ampersands join factors within a term.
    updates: tuple[tuple[str, tuple[str, ...]], ...] = ()

    def evaluate(self, inputs: dict[str, bool]) -> dict[str, bool]:
        values = dict(inputs)
        for target, terms in self.updates:
            values[target] = bool(
                sum(all(values[f] for f in term.split("&")) for term in terms) % 2
            )
        return values


_PROTOCOLS = {
    "i": _Protocol(("identity",)),
    "x": _Protocol(("frame_x",), updates=(("out_x0", ("x0", "one")),)),
    "z": _Protocol(("frame_z",), updates=(("out_z0", ("z0", "one")),)),
    "y": _Protocol(
        ("frame_y",), updates=(("out_x0", ("x0", "one")), ("out_z0", ("z0", "one")))
    ),
    "h": _Protocol(
        ("transversal_h", "quarter_turn_patch_labels"),
        updates=(("out_x0", ("z0",)), ("out_z0", ("x0",))),
    ),
    "s": _Protocol(
        (
            "prepare_verify_y",
            "reject_before_coupling_on_failure",
            "transversal_cx",
            "vote_three_z_rows",
            "conditional_z",
        ),
        updates=(("out_z0", ("z0", "x0")),),
    ),
    "cx": _Protocol(
        (
            "prepare_plus_patch",
            "merge_split_zz",
            "merge_split_xx",
            "read_aux_z",
            "check_outputs",
        ),
        ("target_x", "control_z"),
        (("out_x1", ("x1", "x0", "target_x")), ("out_z0", ("z0", "z1", "control_z"))),
    ),
    "t": _Protocol(
        (
            "consume_A",
            "surgery_cx_to_resource",
            "read_resource_z",
            "apply_verified_s_if_guard",
        ),
        ("target_x", "control_z", "raw"),
        (
            ("m", ("raw", "target_x")),
            ("guard", ("m", "x0")),
            ("out_z0", ("z0", "control_z", "x0&guard")),
        ),
    ),
}


def _compile(
    program: object, machine: _MachineAssumptions | None = None
) -> dict[str, Any]:
    """Plan independent protocol workspaces using the existing factory scheduler."""
    source = ensure_circuit_ir(program)
    machine = machine or _machine(source.n_wires)
    if machine.code_distance != 3:
        raise CapabilityError("these concrete protocols require distance three")
    lowered, owners = _lower(source)
    report = _estimate_execution(lowered, machine)
    steps = []
    for slot in report.operations:
        i = slot.instruction_index
        op = lowered.instructions[i]
        steps.append(
            {
                "index": i,
                "source_index": owners[i],
                "opcode": op.name,
                "wires": op.wires,
                "start": slot.start,
                "end": slot.end,
                "factory_wait": slot.factory_wait,
                "predecessors": report.compiler_schedule.instructions[i].predecessors,
                "protocol": asdict(_PROTOCOLS[op.name]),
            }
        )
    return {
        "kind": "surgery_protocol_plan",
        "source": source.to_dict(),
        "estimate": report.to_dict(),
        "steps": steps,
        "frame_convention": "Operand-local x0,z0,... initially zero. one is true. XOR terms in order, & joins factors. Unassigned output bits persist.",
        "scope": "Static logical schedule. Independent auxiliary workspaces, verified Y availability and successful preparation assumed. Timing includes conditional work. Patch routing, extra workspaces, retries and physical failure rates excluded.",
        "resources": None
        if report.infeasibility
        else {
            "A_states": sum(s["opcode"] == "t" for s in steps),
            "Y_states_unconditional": sum(s["opcode"] == "s" for s in steps),
            "Y_states_conditional_max": sum(s["opcode"] == "t" for s in steps),
        },
    }


def _load_machine(data: dict[str, Any]) -> _MachineAssumptions:
    return _MachineAssumptions(
        **{
            **data,
            "operation_durations": tuple(
                tuple(pair) for pair in data["operation_durations"]
            ),
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--ir", type=Path, help="Source CircuitIR JSON")
    group.add_argument(
        "--replay", type=Path, help="Rebuild from source and assumptions in a plan"
    )
    parser.add_argument("--machine", type=Path, help="Machine assumptions JSON")
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Check small programs against the source unitary",
    )
    args = parser.parse_args()
    if args.replay and args.machine:
        parser.error("replay uses the saved machine assumptions")
    verify = args.verify
    if args.replay:
        saved = json.loads(args.replay.read_text(encoding="utf-8"))
        verify = verify or "verification" in saved
        source = CircuitIR.from_dict(saved["source"])
        machine = _load_machine(saved["estimate"]["assumptions"])
    else:
        source = (
            CircuitIR.from_dict(json.loads(args.ir.read_text(encoding="utf-8")))
            if args.ir
            else fq.Circuit(2).h(0).x(1).cx(0, 1).t(1).s(0).tdg(0).cx(1, 0).to_ir()
        )
        machine = (
            _load_machine(json.loads(args.machine.read_text(encoding="utf-8")))
            if args.machine
            else None
        )
    plan = _compile(source, machine)
    if verify and plan["resources"] is not None:
        from examples.qec.surgery_plan_check import _verify

        plan["verification"] = _verify(plan)
    print(json.dumps(plan, sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
