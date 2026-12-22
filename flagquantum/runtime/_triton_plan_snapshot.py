"""Admission and private ownership for static Triton CUDA plan operands."""

import hashlib
import json
from collections.abc import Callable, ItemsView, Iterator, Mapping, ValuesView
from copy import copy
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

from ..core.ir.circuit import (
    CircuitIR,
    Instruction,
    _canonical_plain_gate_payload,
    _instruction_to_dict,
)
from ..core.parameters import Parameter

if TYPE_CHECKING:
    from ._runtime_inputs import _BindingTemplate

_IMMUTABLE_GATE_PARAMETERS = (int, float, complex, bool, str, type(None))


def _tn_cuda_route(decision: Mapping[str, Any], program: CircuitIR) -> bool:
    return (
        decision["backend"] == "triton"
        and decision["method"] == "tensor_network"
        and str(decision["device"]).partition(":")[0] == "cuda"
        and decision["world_size"] == 1
        and not program.measurements
        and not program.observables
    )


def _static_cuda_route(decision: Mapping[str, Any], program: CircuitIR) -> bool:
    return (
        decision["backend"] == "triton"
        and str(decision["device"]).partition(":")[0] == "cuda"
        and decision["method"] == "statevector"
        and decision["world_size"] == 1
        and not decision["require_gradients"]
        and not any(request.metadata for request in program.measurements)
    )


def _static_operands(gate: Instruction) -> bool:
    # Classical control also requires metadata, which is excluded here.
    return (
        gate.matrix is None
        and not gate.metadata
        and all(
            type(value) in _IMMUTABLE_GATE_PARAMETERS for value in gate.params.values()
        )
    )


def _uses_triton_cuda_execution(payload: Mapping[str, Any], program: CircuitIR) -> bool:
    return (
        not payload["extensions"]
        and _static_cuda_route(payload["decision"], program)
        and all(map(_static_operands, program))
    )


@dataclass(frozen=True, slots=True, eq=False)
class _ScalarMapping(Mapping[str, Any]):
    """Read-only view of a private encoder dictionary, compatible with deepcopy."""

    _data: dict[str, Any]

    def __getitem__(self, key: str) -> Any:
        return self._data[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def items(self) -> ItemsView[str, Any]:
        return self._data.items()

    def values(self) -> ValuesView[Any]:
        return self._data.values()


_EMPTY: Mapping[str, Any] = _ScalarMapping({})


@dataclass(frozen=True, slots=True)
class _TritonSnapshot:
    text: str
    program: CircuitIR

    @property
    def fingerprint(self) -> str:
        return hashlib.sha256(self.text.encode("utf-8")).hexdigest()

    def seal(
        self, payload: Mapping[str, object], encode: Callable[[object], str]
    ) -> str:
        # The v1 envelope has fields on both sides of "program" in sorted
        # order. Insert the exact JSON hashed above, never search user text.
        left = encode({k: v for k, v in payload.items() if k < "program"})
        right = encode({k: v for k, v in payload.items() if k > "program"})
        return "".join((left[:-1], ',"program":', self.text, ",", right[1:]))


def _encode_triton_snapshot(
    decision: Mapping[str, Any], program: CircuitIR, *, named: bool = False
) -> _TritonSnapshot | None:
    """Encode each gate once, retaining only its detached scalar operands."""
    if type(program) is not CircuitIR or not _static_cuda_route(decision, program):
        return None
    if program.observables or any(
        type(key) is not str
        or key.startswith("$")
        or type(value) not in (int, float, bool, str, type(None))
        for key, value in program.metadata.items()
    ):
        return None
    allowed = (int, float, Parameter) if named else _IMMUTABLE_GATE_PARAMETERS
    # Admit only ordinary instructions. Subclasses and tagged operands must
    # keep the standard codec's dispatch and evaluation order.
    for gate in program:
        if type(gate) is not Instruction or gate.matrix is not None or gate.metadata:
            return None
        for key, value in gate.params.items():
            if (
                type(key) is not str
                or key.startswith("$")
                or type(value) not in allowed
            ):
                return None

    instructions: list[Instruction] = []

    def encode_gate(gate: Instruction) -> dict[str, Any]:
        # The JSON encoder releases this row before asking for the next.
        # Only the immutable fields and a private parameter mapping survive.
        row = _instruction_to_dict(gate)
        if _canonical_plain_gate_payload(row, program.n_wires):
            owned = copy(gate)
            params = row["params"]
            object.__setattr__(
                owned, "params", _ScalarMapping(params) if params else _EMPTY
            )
            object.__setattr__(owned, "metadata", _EMPTY)
        else:
            owned = replace(gate)
        instructions.append(owned)
        return row

    header = replace(program, instructions=()).to_dict()
    header["instructions"] = program.instructions
    text = json.dumps(
        header,
        default=encode_gate,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    )
    owned_program = replace(
        program,
        instructions=tuple(instructions),
        measurements=tuple(replace(request) for request in program.measurements),
    )
    return _TritonSnapshot(text, owned_program)


def _named_snapshot(
    program: CircuitIR,
    decision: Mapping[str, object],
    resolved: Mapping[str, object],
    extension: Mapping[str, object],
) -> tuple[_TritonSnapshot | None, "_BindingTemplate | None"]:
    """Guard the canonical live layers before retaining a private snapshot."""
    from ._runtime_inputs import prepare_binding_template, validate_runtime_decision
    from .execution_plan_contract import runtime_inputs_extension

    if extension.get("kind") != "runtime_inputs" or not _static_cuda_route(
        decision, program
    ):
        return None, None
    binding = prepare_binding_template(program)
    if (
        binding is None
        or not binding.direct
        or extension != runtime_inputs_extension(program)
    ):
        return None, None
    validate_runtime_decision(program, decision, resolved)
    return _encode_triton_snapshot(decision, program, named=True), binding
