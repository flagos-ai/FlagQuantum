"""Inspect actual call edges rather than a separately supplied type list."""

from dataclasses import replace

import pytest

from flagquantum.compiler.registers.component_builder import ComponentProgramBuilder
from flagquantum.core.ir.program import FunctionRecord
from flagquantum.core.ir.program.register_types import (
    opaque_register_type,
    signed_register_type,
    unsigned_register_type,
)
from flagquantum.core.ir.program.registers import Register, RegisterType
from flagquantum.core.ir.program.signatures import Signature
from flagquantum.testing._component_type_checks import check_component_types
from flagquantum.testing.example_checks import CheckStatus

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
