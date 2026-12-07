"""Original curve adjoints retain exact owned calls after SDK-free transport."""

import sys
from functools import cache
from importlib import import_module
from typing import Any
from unittest.mock import patch

import pytest

from tests._reference_dependencies import unavailable_reference

try:
    import_module("cirq")
    from qualtran._infra.adjoint import Adjoint
    from qualtran.bloqs.arithmetic.addition import Add
    from qualtran.bloqs.cryptography.ecc import ec_add
    from qualtran.bloqs.cryptography.ecc.ec_add_r import ECWindowAddR
    from qualtran.bloqs.cryptography.ecc.ec_point import ECPoint
except ModuleNotFoundError as error:
    unavailable_reference(error)

from flagquantum.compiler.formats.component_library.library import (
    deserialize_component_library,
    serialize_component_library,
)
from flagquantum.compiler.formats.component_library.resolution import (
    resolve_component_program,
)
from flagquantum.compiler.registers.arithmetic.addition_component import (
    addition_component_program,
)
from flagquantum.compiler.registers.component_definition_match import (
    component_definition_matcher,
)
from flagquantum.core.ir.program import ProgramRecord, verify_program_record
from flagquantum.ecosystem._elliptic_curve_adjoint_library import (
    elliptic_curve_adjoint_factories,
)
from tests.unit.test_component_hierarchy_control import compare_layers
from tests.unit.test_ecc_addition_model import frozen_source as frozen_source
from tests.unit.test_ecc_symbolic_multiplication_window import _reachable
from tests.unit.test_legacy_arithmetic_factories import _library
from tests.unit.test_multi_control_component import atomic_leaves

pytestmark = [pytest.mark.unit, pytest.mark.ftqc_reference]


def compare_curve_layers(
    record: ProgramRecord,
    source: Any,
    terminals: set[str],
    *,
    certificates: frozenset[str] = frozenset(),
) -> dict[str, Any]:
    """Traverse directional curve parents instead of treating them as atoms."""
    functions = {function.name: function for function in record.functions}
    while True:
        pairs = compare_layers(record, source, terminals)
        expand = set()
        for name, child in pairs.items():
            if (
                name in certificates
                or name not in terminals
                or not functions[name].blocks
            ):
                continue
            while type(child).__name__ in {"Adjoint", "Controlled", "ControlledViaAnd"}:
                child = child.subbloq
            if type(child).__module__ in {
                "qualtran.bloqs.cryptography.ecc.ec_add",
                "qualtran.bloqs.cryptography.ecc.ec_add_r",
            }:
                expand.add(name)
        if not expand:
            return pairs
        terminals -= expand


def assert_curve_inverse(
    record: ProgramRecord, source: Any, *, root_certificate: ProgramRecord | None = None
) -> dict[str, Any]:
    record = _reachable(record, record.functions[0].name)
    match = component_definition_matcher(record)
    terminals = atomic_leaves(record)
    certified_roots: set[str] = set()
    if root_certificate is not None:
        for function in record.functions:
            if function.registers == root_certificate.functions[0].registers and match(
                function.name, root_certificate
            ):
                terminals.add(function.name)
                certified_roots.add(function.name)
    add_directions: dict[str, bool] = {}
    templates = {}
    for function in record.functions:
        registers = function.registers or ()
        if tuple(r.name for r in registers) != ("a", "b"):
            continue
        a, b = registers
        for inverse in (False, True):
            key = (a.dtype, b.dtype, inverse)
            if key not in templates:
                templates[key] = addition_component_program(
                    a.bitsize,
                    b.bitsize,
                    left_dtype=a.dtype,
                    right_dtype=b.dtype,
                    adjoint=inverse,
                )
            if match(function.name, templates[key]):
                # These complete Add owners are already numerically certified.
                # Their independent a/b Split order differs from source Adjoint.
                terminals.add(function.name)
                add_directions[function.name] = inverse
                break
    pairs = compare_curve_layers(
        record, source, terminals, certificates=frozenset(certified_roots)
    )
    for name, inverse in add_directions.items():
        if name not in pairs:
            continue
        child = pairs[name]
        assert isinstance(child, Adjoint) is inverse
        assert isinstance(child.subbloq if inverse else child, Add)
    for name in certified_roots & pairs.keys():
        assert pairs[name] == ec_add.ECAdd(3, 3, 1).adjoint()
    return pairs


@cache
def resolved(kind: str, depth: int) -> tuple[Any, ProgramRecord]:
    arguments = {"n": 3, "mod": 3}
    if kind not in {"_ECAddStepOne", "_ECAddStepSix"}:
        arguments["window_size"] = 1
    source = getattr(ec_add, kind)(**arguments).adjoint()
    encoded = serialize_component_library(_library(source, depth))
    library = deserialize_component_library(encoded)
    assert serialize_component_library(library) == encoded
    denied = {
        name: None
        for name in sys.modules
        if name.split(".", 1)[0] in {"qualtran", "cirq", "kickmix"}
    }
    with patch.dict(sys.modules, denied):
        record = resolve_component_program(
            library, 0, elliptic_curve_adjoint_factories()
        )
    return source, record


@pytest.mark.parametrize(
    "kind,calls",
    (
        ("_ECAddStepOne", 20),
        ("_ECAddStepTwo", 24),
        ("_ECAddStepThree", 24),
        ("_ECAddStepFour", 28),
        ("_ECAddStepFive", 16),
        ("_ECAddStepSix", 61),
        ("ECAdd", 6),
    ),
)
def test_complete_curve_inverse_constructors_and_available_source_dependencies(
    kind: str, calls: int
) -> None:
    source, record = resolved(kind, 0)
    assert verify_program_record(record) == ()
    assert len(record.functions[0].blocks[0].operations) == calls
    assert_curve_inverse(record, source)


def test_flag_inverse_does_not_construct_unrelated_dirty_product() -> None:
    source = ec_add._ECAddStepOne(3, 5).adjoint()
    record = resolve_component_program(
        _library(source, 0), 0, elliptic_curve_adjoint_factories()
    )
    assert verify_program_record(record) == ()
    assert len(record.functions[0].blocks[0].operations) == 20
    pairs = assert_curve_inverse(record, source)
    assert len(pairs) > 1
    assert all(
        type(child).__name__ != "DirtyOutOfPlaceMontgomeryModMul"
        for child in pairs.values()
    )


def test_expanded_root_inverse_preserves_original_stage_constructors() -> None:
    source, record = resolved("ECAdd", 1)
    assert len(record.functions[0].blocks[0].operations) == 6
    _, certificate = resolved("ECAdd", 0)
    assert_curve_inverse(record, source, root_certificate=certificate)


@pytest.mark.parametrize("depth", (0, 1))
def test_window_inverse_pairs_lookup_and_erasure_by_original_owner(depth: int) -> None:
    source = ECWindowAddR(3, ECPoint(0, 1, 3, 0), 1, 1).adjoint()
    encoded = serialize_component_library(_library(source, depth))
    library = deserialize_component_library(encoded)
    denied = {
        name: None
        for name in sys.modules
        if name.split(".", 1)[0] in {"qualtran", "cirq", "kickmix"}
    }
    with patch.dict(sys.modules, denied):
        record = resolve_component_program(
            library, 0, elliptic_curve_adjoint_factories()
        )
    assert len(record.functions[0].blocks[0].operations) == 5
    _, certificate = resolved("ECAdd", 0)
    assert_curve_inverse(record, source, root_certificate=certificate)


def test_symbolic_width_root_retains_named_source_refused_inverse_stages() -> None:
    import sympy
    from qualtran import DecomposeTypeError

    source = ec_add.ECAdd(sympy.Symbol("n"), 3, 1).adjoint()
    library = _library(source, 0)
    record = resolve_component_program(library, 0, elliptic_curve_adjoint_factories())
    pairs = compare_layers(record, source, atomic_leaves(record))
    functions = {f.name: f for f in record.functions}
    assert len(record.functions[0].blocks[0].operations) == 6
    for name, child in pairs.items():
        if not functions[name].blocks:
            with pytest.raises(DecomposeTypeError):
                child.decompose_bloq()


@pytest.mark.parametrize("kind", ("_ECAddStepThree", "_ECAddStepFour"))
def test_bound_inverse_complex_image_all_histories_and_work_zero(kind: str) -> None:
    from itertools import product

    from flagquantum.compiler.registers.layout.register_binding import (
        bind_register_program,
    )
    from tests.unit.measurement_checks import certified_and_channel_map
    from tests.unit.sparse_register_execution import execute_sparse_register

    _, record = resolved(kind, 0)
    record = _reachable(record, record.functions[0].name)
    names = (
        ("ctrl", "a", "b", "x", "y", "lam")
        if kind == "_ECAddStepThree"
        else ("x", "y", "lam")
    )
    sizes = (1, 3, 3, 3, 3, 3) if kind == "_ECAddStepThree" else (3, 3, 3)
    offset = 0
    layout = []
    for size in sizes:
        layout.append(tuple(range(offset, offset + size)))
        offset += size
    inputs = tuple(layout)
    bound = bind_register_program(
        record,
        inputs,
        clean=tuple(range(offset, offset + 100)),
        input_ownership=tuple((q, False) for q in range(offset)),
        allow_workspace_outputs=True,
    )
    used = max(w for event in bound.events for w in event.qubits) + 1
    bound = bind_register_program(
        record,
        inputs,
        clean=tuple(range(offset, used)),
        input_ownership=tuple((q, False) for q in range(offset)),
        allow_workspace_outputs=True,
    )
    source = getattr(ec_add, kind)(3, 3, 1).decompose_bloq()
    originals = (
        tuple(product(range(2), *(range(3) for _ in range(5))))
        if kind == "_ECAddStepThree"
        else tuple(product(range(3), range(8), range(3)))
    )
    images_list = []
    for row in originals:
        outputs = source.on_classical_vals(**dict(zip(names, row, strict=True)))
        images_list.append(tuple(outputs[name] for name in names))
    images = tuple(images_list)
    assert len(set(images)) == len(originals)

    def pack(words: tuple[int, ...], ports: tuple[tuple[int, ...], ...]) -> int:
        return sum(
            ((word >> (len(wires) - i - 1)) & 1) << (used - wire - 1)
            for word, wires in zip(words, ports, strict=True)
            for i, wire in enumerate(wires)
        )

    before = tuple(pack(row, inputs) for row in images)
    after = tuple(pack(row, bound.outputs) for row in originals)
    rows, events = certified_and_channel_map(
        bound.circuit.instructions,
        tuple(
            tuple((value >> (used - q - 1)) & 1 for q in range(used))
            for value in before
        ),
    )
    assert events == sum(op.name == "measure" for op in bound.circuit.instructions)
    assert (
        tuple(sum(bit << (used - q - 1) for q, bit in enumerate(row)) for row in rows)
        == after
    )
    amplitudes = (0.5, -0.5, 0.5j, -0.5j)
    indices = (0, 4, 17, len(before) - 1)
    state = {before[i]: a for i, a in zip(indices, amplitudes, strict=True)}
    expected = {after[i]: a for i, a in zip(indices, amplitudes, strict=True)}
    for seed in (0, 19):
        assert execute_sparse_register(
            bound.circuit, state.copy(), seed=seed
        ) == pytest.approx(expected, abs=2e-12)


def test_symbolic_width_window_inverse_retains_original_five_calls() -> None:
    import sympy

    source = ECWindowAddR(sympy.Symbol("n"), ECPoint(0, 1, 3, 0), 1, 1).adjoint()
    library = _library(source, 0)
    denied = {
        name: None
        for name in sys.modules
        if name.split(".", 1)[0] in {"qualtran", "cirq", "kickmix"}
    }
    with patch.dict(sys.modules, denied):
        record = resolve_component_program(
            library, 0, elliptic_curve_adjoint_factories()
        )
    assert len(record.functions[0].blocks[0].operations) == 5
    compare_layers(record, source, atomic_leaves(record))


@pytest.mark.parametrize(
    "kind,calls",
    (
        ("_ECAddStepOne", 20),
        ("_ECAddStepTwo", 24),
        ("_ECAddStepThree", 24),
        ("_ECAddStepFour", 28),
        ("_ECAddStepFive", 16),
        ("_ECAddStepSix", 61),
        ("ECAdd", 6),
    ),
)
def test_symbolic_modulus_inverse_constructor_and_exact_declared_roles(
    kind: str, calls: int
) -> None:
    import sympy

    arguments = {"n": 3, "mod": sympy.Symbol("p")}
    if kind not in {"_ECAddStepOne", "_ECAddStepSix"}:
        arguments["window_size"] = 1
    source = getattr(ec_add, kind)(**arguments).adjoint()
    previous = None
    for depth in (0, 1):
        encoded = serialize_component_library(_library(source, depth))
        library = deserialize_component_library(encoded)
        assert serialize_component_library(library) == encoded
        denied = {
            name: None
            for name in sys.modules
            if name.split(".", 1)[0] in {"qualtran", "cirq", "kickmix"}
        }
        with patch.dict(sys.modules, denied):
            record = resolve_component_program(
                library, 0, elliptic_curve_adjoint_factories()
            )
        if previous is not None:
            assert component_definition_matcher(record)(
                record.functions[0].name, previous
            )
        previous = record
    assert len(record.functions[0].blocks[0].operations) == calls
    assert_curve_inverse(record, source)
    from flagquantum.compiler.registers.layout.register_binding import (
        bind_register_program,
    )

    with pytest.raises(ValueError, match="component bodies"):
        bind_register_program(_reachable(record, record.functions[0].name), ())
