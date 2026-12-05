"""Inspect actual call edges rather than a separately supplied type list."""

from importlib import import_module as _optional_import

from tests._reference_dependencies import unavailable_reference as _missing_reference

try:
    _optional_import("numpy")
except ModuleNotFoundError as _dependency_error:
    _missing_reference(_dependency_error)


from dataclasses import replace

import pytest
from flagquantum_validation._component_type_checks import check_component_types
from flagquantum_validation.example_checks import CheckStatus

from flagquantum import Circuit
from flagquantum.compiler.registers.component_builder import ComponentProgramBuilder
from flagquantum.compiler.registers.component_gate_function import bit_gate_function
from flagquantum.core.ir.program import (
    FunctionRecord,
    Operation,
    ProgramRecord,
    ValueRef,
)
from flagquantum.core.ir.program.register_types import (
    opaque_register_type,
    signed_register_type,
    unsigned_register_type,
)
from flagquantum.core.ir.program.registers import Register, RegisterType
from flagquantum.core.ir.program.signatures import Signature

pytestmark = [pytest.mark.unit, pytest.mark.ftqc_reference]


@pytest.mark.parametrize(
    "producer,consumer,expected",
    (
        (unsigned_register_type(3), unsigned_register_type(3), CheckStatus.PASS),
        (unsigned_register_type(3), signed_register_type(3), CheckStatus.UNVERIFIED),
        (opaque_register_type(3), signed_register_type(3), CheckStatus.UNVERIFIED),
    ),
)
@pytest.mark.parametrize("shape", ((), (2,), (2, 0)))
def test_actual_edge_types_and_original_severity(
    producer: RegisterType,
    consumer: RegisterType,
    expected: CheckStatus,
    shape: tuple[int, ...],
) -> None:
    from qualtran import (
        QAny,
        QDTypeCheckingSeverity,
        QInt,
        QUInt,
        check_dtypes_consistent,
    )

    native = {"uint": QUInt(3), "signed": QInt(3), "opaque": QAny(3)}
    source_status = CheckStatus.PASS
    for severity in QDTypeCheckingSeverity:
        if not check_dtypes_consistent(
            native[producer.encoding],
            native[consumer.encoding],
            type_checking_severity=severity,
        ):
            source_status = (
                CheckStatus.FAIL if severity.name == "LOOSE" else CheckStatus.UNVERIFIED
            )
            break
    assert source_status is expected
    callee = FunctionRecord("leaf", (), registers=(Register("q", consumer, shape),))
    builder = ComponentProgramBuilder(
        Signature((Register("q", producer, shape),)), (callee,)
    )
    outputs = builder.call_dict("leaf", builder.inputs)
    record = builder.finalize(outputs)
    result = check_component_types(record)
    assert result.status is (CheckStatus.PASS if 0 in shape else expected)
    if result.status is CheckStatus.UNVERIFIED:
        assert result.message.startswith(
            "STRICT" if producer.encoding == "opaque" else "ANY"
        )
    bad = replace(
        record,
        functions=(replace(record.functions[0], name="other"), *record.functions[1:]),
    )
    with pytest.raises(ValueError):
        check_component_types(bad)


@pytest.mark.parametrize("mismatch", (False, True))
def test_mixed_primitive_and_typed_calls(mismatch: bool) -> None:
    from qualtran import QDTypeCheckingSeverity, QInt, QUInt, check_dtypes_consistent

    circuit = Circuit(1)
    circuit.h(0)
    dtype = RegisterType("bit", 1)
    function = bit_gate_function("main", (Register("q", dtype),), circuit.to_ir())
    block = function.blocks[0]
    assert block.return_values is not None
    predecessor = ValueRef("entry", 100, "register")
    result = ValueRef("entry", 101, "register")
    leaf = FunctionRecord(
        "leaf",
        (),
        registers=(
            Register(
                "word",
                signed_register_type(3) if mismatch else unsigned_register_type(3),
            ),
        ),
    )
    record = ProgramRecord(
        (
            replace(
                function,
                registers=(
                    Register("q", dtype),
                    Register("word", unsigned_register_type(3)),
                ),
                blocks=(
                    replace(
                        block,
                        arguments=(*block.arguments, predecessor),
                        operations=(
                            *block.operations,
                            Operation("call", (predecessor,), (result,), callee="leaf"),
                        ),
                        return_values=(*block.return_values, result),
                    ),
                ),
            ),
            leaf,
        )
    )
    checked = check_component_types(record)
    source_status = CheckStatus.PASS
    for severity in QDTypeCheckingSeverity:
        if not check_dtypes_consistent(
            QUInt(3),
            QInt(3) if mismatch else QUInt(3),
            type_checking_severity=severity,
        ):
            source_status = (
                CheckStatus.FAIL if severity.name == "LOOSE" else CheckStatus.UNVERIFIED
            )
            break
    assert checked.status is source_status
    if mismatch:
        assert checked.message.startswith("ANY")


def test_primitive_measurement_and_rebinding_metadata() -> None:
    from flagquantum.compiler.registers.component_rebindings import (
        join_word_function,
        split_word_function,
    )
    from tests.unit.test_program_owned_measurement import measured_function

    for function in (
        measured_function(),
        split_word_function("main", unsigned_register_type(3)),
        join_word_function("main", unsigned_register_type(3)),
    ):
        assert (
            check_component_types(ProgramRecord((function,))).status is CheckStatus.PASS
        )
