"""Symbolic modular subtraction inverses retain two distinct constant roles."""

from importlib import import_module as _optional_import

from tests._reference_dependencies import unavailable_reference as _missing_reference

try:
    _optional_import("numpy")
except ModuleNotFoundError as _dependency_error:
    _missing_reference(_dependency_error)


import pytest
import sympy

from flagquantum.compiler.formats.legacy_symbolic_modular_controls import (
    symbolic_modular_subtraction_program,
)
from flagquantum.compiler.registers.register_binding import bind_register_program
from flagquantum.core.ir.program.register_types import montgomery_register_type
from tests.unit.test_curve_adjoint_constructor_context import assert_curve_inverse

pytestmark = [pytest.mark.unit, pytest.mark.ftqc_reference]


@pytest.mark.parametrize("control", (None, 0, 1))
def test_symbolic_inverse_calls_and_explicit_load_unload_roles(
    control: int | None,
) -> None:
    from qualtran import QMontgomeryUInt
    from qualtran._infra.adjoint import Adjoint
    from qualtran.bloqs.arithmetic.addition import AddK
    from qualtran.bloqs.mod_arithmetic.mod_subtraction import CModSub, ModSub

    modulus = sympy.Symbol("p")
    graph = symbolic_modular_subtraction_program(
        montgomery_register_type(3),
        modulus,
        control_value=control,
        adjoint=True,
    )
    source = (
        ModSub(QMontgomeryUInt(3), modulus)
        if control is None
        else CModSub(QMontgomeryUInt(3), modulus, cv=control)
    ).adjoint()
    pairs = assert_curve_inverse(graph, source)
    calls = graph.functions[0].blocks[0].operations
    assert len(calls) == 5
    load, unload = calls[1].callee, calls[3].callee
    assert load is not None and unload is not None and load != unload
    assert "load_complement" in load and "unload_complement" in unload
    assert isinstance(pairs[load], AddK) and pairs[load].k == modulus + 1
    assert isinstance(pairs[unload], Adjoint)
    assert isinstance(pairs[unload].subbloq, AddK)
    assert pairs[unload].subbloq.k == modulus + 1
    inputs = ((0, 1, 2), (3, 4, 5)) if control is None else ((0,), (1, 2, 3), (4, 5, 6))
    with pytest.raises(ValueError, match="component bodies"):
        bind_register_program(graph, inputs)


def test_symbolic_kaliski_inverse_reuses_only_exact_accepted_step_owners() -> None:
    from qualtran import DecomposeTypeError
    from qualtran.bloqs.mod_arithmetic import mod_division

    from flagquantum.compiler.formats.legacy_modular_inverse_factories import (
        _SIMPLE_ADJOINT_BUILDERS,
        _symbolic_inverse_program,
    )
    from flagquantum.compiler.registers.component_definition_match import (
        component_definition_matcher,
    )
    from tests.unit.test_component_hierarchy_control import compare_layers
    from tests.unit.test_multi_control_component import atomic_leaves

    p = sympy.Symbol("p")
    graph = _symbolic_inverse_program("_KaliskiModInverseImpl", 3, p, adjoint=True)
    match = component_definition_matcher(graph)
    terminals = atomic_leaves(graph)
    known = {}
    for kind, builder in _SIMPLE_ADJOINT_BUILDERS.items():
        template = builder(3)
        for function in graph.functions:
            if function.registers == template.functions[0].registers and match(
                function.name, template
            ):
                terminals.add(function.name)
                known[function.name] = getattr(mod_division, kind)(3).adjoint()
    source = mod_division._KaliskiModInverseImpl(3, p).adjoint()
    pairs = compare_layers(graph, source, terminals)
    observed = known.keys() & pairs.keys()
    assert observed
    assert {type(pairs[name].subbloq).__name__ for name in observed} == set(
        _SIMPLE_ADJOINT_BUILDERS
    )
    for name in observed:
        assert pairs[name] == known[name]

    functions = {function.name: function for function in graph.functions}
    for name, child in pairs.items():
        if not functions[name].blocks:
            with pytest.raises((DecomposeTypeError, NotImplementedError)):
                child.decompose_bloq()
