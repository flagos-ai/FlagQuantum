"""Actual format-owned example codecs and frozen assertion-stage failures."""

from importlib import import_module as _optional_import

from tests._reference_dependencies import unavailable_reference as _missing_reference

try:
    _optional_import("numpy")
except ModuleNotFoundError as _dependency_error:
    _missing_reference(_dependency_error)


from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import pytest
from flagquantum_validation._example_serialization import check_component_serialization
from flagquantum_validation.component_examples import ComponentExample
from flagquantum_validation.example_checks import CheckStatus

from flagquantum.compiler.formats.component_library.arguments import ComponentArgument
from flagquantum.compiler.formats.component_library.library import (
    ComponentDeclaration,
    ComponentLibrary,
    ComponentLibraryEntry,
    deserialize_component_library,
    serialize_component_library,
)

pytestmark = [pytest.mark.unit, pytest.mark.ftqc_reference]


def library() -> ComponentLibrary:
    return ComponentLibrary(
        "fixture",
        (
            ComponentLibraryEntry(
                0,
                ComponentDeclaration(
                    "Hadamard", (ComponentArgument("phase", complex(0.5, -0.25)),)
                ),
            ),
        ),
    )


def test_actual_component_codec_reuses_complete_object_metadata() -> None:
    example = ComponentExample(library, "fixture", ComponentLibrary)
    result = check_component_serialization(
        example, serialize_component_library, deserialize_component_library
    )
    assert result.status is CheckStatus.PASS and not result.message
    changed = check_component_serialization(
        example,
        serialize_component_library,
        lambda data: replace(deserialize_component_library(data), name="changed"),
    )
    assert changed.status is CheckStatus.FAIL
    assert changed.message.startswith("Roundtrip equality failed.")


@pytest.mark.parametrize("stage", ("encode", "decode"))
def test_source_stage_failure_diagnostic(
    stage: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from qualtran import testing
    from qualtran.bloqs.basic_gates import Hadamard
    from qualtran.serialization import bloq as source_codec

    failure = ValueError("codec fixture")

    def fail(*args: Any, **kwargs: Any) -> Any:
        raise failure

    monkeypatch.setattr(
        source_codec,
        "bloqs_to_proto" if stage == "encode" else "bloqs_from_proto",
        fail,
    )
    with pytest.raises(testing.BloqCheckException) as original:
        testing.assert_bloq_example_serializes(SimpleNamespace(make=Hadamard))
    example = ComponentExample(library, "fixture", ComponentLibrary)
    native = check_component_serialization(
        example,
        fail if stage == "encode" else serialize_component_library,
        fail if stage == "decode" else deserialize_component_library,
    )
    assert native.status.name == original.value.check_result.name == "FAIL"
    assert native.message == original.value.msg


def test_factory_and_cancellation_exceptions_propagate() -> None:
    def fail_factory() -> ComponentLibrary:
        raise ValueError("factory fixture")

    with pytest.raises(ValueError, match="factory fixture"):
        check_component_serialization(
            ComponentExample(fail_factory, "bad", ComponentLibrary),
            serialize_component_library,
            deserialize_component_library,
        )

    def cancel(component: ComponentLibrary) -> bytes:
        raise KeyboardInterrupt("cancel fixture")

    with pytest.raises(KeyboardInterrupt, match="cancel fixture"):
        check_component_serialization(
            ComponentExample(library, "fixture", ComponentLibrary),
            cancel,
            deserialize_component_library,
        )


def test_equality_uses_source_assertion_semantics() -> None:
    class AssertionValue:
        def __eq__(self, other: object) -> bool:
            raise AssertionError("comparison fixture")

        def __ne__(self, other: object) -> bool:
            raise ValueError("must compare equality")

    value = AssertionValue()
    result = check_component_serialization(
        ComponentExample(AssertionValue, "assertion", AssertionValue),
        lambda item: b"fixture",
        lambda data: value,
    )
    assert result.status is CheckStatus.FAIL
    assert result.message.startswith("Roundtrip equality failed.")
