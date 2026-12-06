"""Verify frozen argument descriptors, serializers, and wire bytes."""

import ast
import hashlib
from importlib import import_module
from io import BytesIO
from itertools import product
from pathlib import Path
from typing import Any

import pytest
import torch

from tests._reference_dependencies import unavailable_reference

try:
    import numpy as np
    import sympy
    from numpy.typing import NDArray
except ModuleNotFoundError as _reference_import_error:
    unavailable_reference(_reference_import_error)

from examples.algorithms.control_predicate_catalog import PredicateExample
from flagquantum.compiler.formats.component_library import argument_codec as native
from flagquantum.compiler.formats.component_library.library import (
    deserialize_component_library,
    serialize_component_library,
)
from flagquantum.compiler.formats.component_library.registers import (
    deserialize_register,
    serialize_register,
)
from flagquantum.compiler.registers.control.control_predicate import ControlRegister
from flagquantum.core.types.registers import Register
from flagquantum.core.value_math import SymbolicInt
from flagquantum.errors import SerializationError
from tests.unit.measurement_checks import forced_branch
from tests.unit.test_control_predicate_file import _physical_pair

pytestmark = [pytest.mark.unit, pytest.mark.ftqc_reference]
REFERENCE = Path(__file__).resolve().parents[3] / "ftqc-reference-env/qualtran"
BLOBS = {
    "protos/args.proto": "f967f4a41c47ba005fe82e8018f08a67e43d1303",
    "protos/args_pb2.py": "65f741b5a144f58b8914479cd609be3be1cc60b2",
    "protos/args_pb2.pyi": "5ea037cbb4d22a74df33f76f14ac1708726e44dc",
    "serialization/__init__.py": "a79cdd57a577d220fc8fa47a94186302dfda6aa0",
    "serialization/args.py": "68c2b3136d36287d07c2814ed520eaecd98d2425",
    "serialization/args_test.py": "d099ec8fde0a01f3443218c362556bd4f8a85b15",
}


def test_frozen_schema_generated_descriptors_and_stub() -> None:
    for name, digest in BLOBS.items():
        data = (REFERENCE / name).read_bytes()
        assert hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest() == digest
    schema = (REFERENCE / "protos/args.proto").read_text()
    assert 'syntax = "proto3";' in schema
    assert "oneof val {" in schema
    source = import_module("qualtran.protos.args_pb2")
    stubs = {
        node.name: node
        for node in ast.parse((REFERENCE / "protos/args_pb2.pyi").read_text()).body
        if isinstance(node, ast.ClassDef)
    }
    assert tuple(stubs) == ("IntOrSympy", "NDArray", "Complex")

    for name, factory, names, types in (
        (
            "IntOrSympy",
            native._integer_message,
            ("int_val", "sympy_expr"),
            ("INT64", "STRING"),
        ),
        ("NDArray", native._array_message, ("ndarray",), ("BYTES",)),
        ("Complex", native._complex_message, ("real", "imag"), ("FLOAT", "FLOAT")),
    ):
        expected = [
            (field, tag, tp)
            for tag, (field, tp) in enumerate(zip(names, types, strict=True), 1)
        ]
        for descriptor in (getattr(source, name).DESCRIPTOR, factory().DESCRIPTOR):
            assert [
                (field.name, field.number, types[index])
                for index, field in enumerate(descriptor.fields)
                if field.type == getattr(field, f"TYPE_{types[index]}")
            ] == expected
            assert [oneof.name for oneof in descriptor.oneofs] == (
                ["val"] if name == "IntOrSympy" else []
            )
        constructor = next(
            item
            for item in stubs[name].body
            if isinstance(item, ast.FunctionDef) and item.name == "__init__"
        )
        assert tuple(arg.arg for arg in constructor.args.kwonlyargs) == names
        for field, tag, tp in expected:
            assert f"{tp.lower()} {field} = {tag};" in schema
    source_adapter = ast.parse((REFERENCE / "serialization/args.py").read_text())
    source_complex = next(
        n
        for n in source_adapter.body
        if isinstance(n, ast.FunctionDef) and n.name == "complex_from_proto"
    )
    annotation = source_complex.args.args[0].annotation
    assert isinstance(annotation, ast.Attribute) and annotation.attr == "IntOrSympy"


def test_serialization_namespace_retains_docstring_only_initialization() -> None:
    root = Path(__file__).resolve().parents[2]
    for path in (
        REFERENCE / "serialization/__init__.py",
        root / "flagquantum/compiler/formats/__init__.py",
    ):
        initializers = ast.parse(path.read_text())
        assert ast.get_docstring(initializers)
        assert len(initializers.body) == 1


x, y, z = sympy.symbols("x y z")
INTEGERS = (
    0,
    1,
    -(1 << 63),
    (1 << 63) - 1,
    sympy.Integer(0),
    sympy.Symbol("_c0"),
    sympy.Symbol("_n1") + 2 * sympy.Symbol("_c0"),
    sympy.Piecewise((sympy.Symbol("_n1"), sympy.Symbol("_c0") > 0), (0, True)),
    x * y + z / 10,
    sympy.legendre_symbol(x, 3),
    sympy.jacobi_symbol(x, 3),
    sympy.kronecker_symbol(x, y),
    sympy.Rem(x, y),
    sympy.erf2(x, y),
    sympy.erf2inv(x, y),
    sympy.LeviCivita(x, y, z),
    sympy.hn1(x, y),
    sympy.hn2(x, y),
    sympy.Piecewise((sympy.erf2(x, y), x > 0), (sympy.Rem(x, y), True)),
    sympy.frac(x),
    sympy.marcumq(x, y, z),
    sympy.stieltjes(x, y),
    sympy.riemann_xi(x),
    sympy.mobius(x),
    sympy.totient(x),
    sympy.reduced_totient(x),
    sympy.divisor_sigma(x),
    sympy.divisor_sigma(x, y),
    sympy.primeomega(x),
    sympy.primenu(x),
    sympy.primepi(x),
    sympy.partition(x),
    sympy.tribonacci(x),
    sympy.tribonacci(x, y),
    sympy.genocchi(x),
    sympy.genocchi(x, y),
    sympy.andre(x),
    sympy.carmichael(x),
    sympy.Piecewise((sympy.totient(x), x > 0), (sympy.frac(x), True)),
    sympy.exp_polar(x),
    sympy.Ynm(x, y, z, 1),
    sympy.Znm(x, y, z, 1),
    sympy.mathieuc(x, y, z),
    sympy.mathieus(x, y, z),
    sympy.mathieucprime(x, y, z),
    sympy.mathieusprime(x, y, z),
    sympy.Piecewise((sympy.mathieuc(x, y, z), x > 0), (sympy.exp_polar(x), True)),
    sympy.LambertW(x),
    sympy.LambertW(x, 2),
    sympy.polylog(x, y),
    sympy.lerchphi(x, y, z),
    sympy.Li(x),
    sympy.li(x),
    sympy.betainc(x, y, 0, z),
    sympy.betainc_regularized(x, y, 0, z),
    sympy.Piecewise((sympy.betainc(x, y, 0, z), x > 0), (0, True)),
    sympy.Piecewise((sympy.polylog(2, x), x > 0), (sympy.LambertW(x), True)),
    sympy.Limit(sympy.sin(x) / x, x, 0),
    sympy.Limit(1 / x, x, 0, dir="-"),
    sympy.Limit(x**2, x, 0, dir="+-"),
    sympy.Limit(1 / x, x, sympy.oo),
    sympy.Subs(sympy.sin(x), x, y),
    sympy.Subs(x + y, (x, y), (y, x)),
    sympy.Order(x**2, x),
    sympy.Order(x * y, (x, 0), (y, 0)),
    sympy.Lambda(x, x**2),
    sympy.Lambda((x, y), x + y),
    sympy.hyper((1, x), (y,), z),
    sympy.hyper((), (), x),
    sympy.meijerg(((1,), ()), ((2,), ()), x),
    sympy.meijerg(((x,), (y,)), ((z,), ()), x),
    sympy.appellf1(x, 1, 2, y, x, z),
    sympy.Piecewise((sympy.hyper((x,), (y,), z), x > 0), (0, True)),
    sympy.Sum(x**2, (x, 1, y)),
    sympy.Sum(x + y, (x, 1, z), (y, 0, z)),
    sympy.Product(x + y, (x, 1, z)),
    sympy.Integral(sympy.sin(x), x),
    sympy.Integral(x * y, (x, 0, z), (y, 1, 2)),
    sympy.Derivative(sympy.sin(x), x),
    sympy.Derivative(x**2 * y, (x, 2), y),
    sympy.Piecewise((sympy.Sum(x, (x, 1, y)), y > 0), (0, True)),
    sympy.re(x),
    sympy.im(x),
    sympy.conjugate(x),
    sympy.arg(x),
    sympy.polar_lift(x),
    sympy.besselj(y, x),
    sympy.fresnels(x),
    sympy.Heaviside(x),
    sympy.Heaviside(x, sympy.Rational(1, 3)),
    sympy.DiracDelta(x),
    sympy.DiracDelta(x, 2),
    sympy.SingularityFunction(x, y, 2),
    sympy.Piecewise((sympy.Heaviside(x), x > 0), (sympy.DiracDelta(x), True)),
    sympy.fresnelc(x),
    sympy.jn(y, x),
    sympy.yn(y, x),
    sympy.jacobi(y, 1, 2, x),
    sympy.gegenbauer(y, 2, x),
    sympy.chebyshevt(y, x),
    sympy.chebyshevu(y, x),
    sympy.legendre(y, x),
    sympy.assoc_legendre(y, z, x),
    sympy.hermite(y, x),
    sympy.hermite_prob(y, x),
    sympy.laguerre(y, x),
    sympy.assoc_laguerre(y, z, x),
    sympy.Piecewise((sympy.legendre(y, x), x > 0), (sympy.laguerre(y, x), True)),
    sympy.elliptic_k(x),
    sympy.elliptic_f(x, y),
    sympy.elliptic_e(x),
    sympy.elliptic_e(x, y),
    sympy.elliptic_pi(x, y),
    sympy.elliptic_pi(x, y, z),
    sympy.Piecewise((sympy.elliptic_f(x, y), x > 0), (sympy.elliptic_k(y), True)),
    sympy.bessely(y, x),
    sympy.besseli(y, x),
    sympy.besselk(y, x),
    sympy.hankel1(y, x),
    sympy.hankel2(y, x),
    sympy.airyai(x),
    sympy.airybi(x),
    sympy.airyaiprime(x),
    sympy.airybiprime(x),
    sympy.Piecewise((sympy.besselj(y, x), x > 0), (sympy.airyai(x), True)),
    sympy.periodic_argument(x, 2 * sympy.pi),
    sympy.principal_branch(x, 2 * sympy.pi),
    sympy.Piecewise((sympy.re(x), y > 0), (sympy.im(x), True)),
    sympy.floor(x / 2) + sympy.sqrt(y),
    sympy.log(x) + sympy.sin(y),
    sympy.Float("0.123456789012345678901", 25) * x,
    sympy.Piecewise((1, x < y), (2, True)),
    sympy.Piecewise((1, sympy.Eq(x, y)), (2, True)),
    sympy.Piecewise((1, sympy.Ne(x, y)), (2, True)),
    sympy.Piecewise((1, (x <= 4) & (y > 1)), (2, True)),
    sympy.Piecewise((1, sympy.Eq(x, 0) | (x < y)), (2, True)),
    sympy.Piecewise((1, (x > 0) ^ (y > 0)), (2, True)),
    sympy.Piecewise((sympy.Piecewise((1, x > y), (2, True)), y > z), (3, True)),
    sympy.Mod(x, y),
    sympy.binomial(x, 2),
    sympy.KroneckerDelta(x, y),
    sympy.catalan(x),
    sympy.harmonic(x),
    sympy.harmonic(x, y),
    sympy.fibonacci(x),
    sympy.fibonacci(x, y),
    sympy.lucas(x),
    sympy.bernoulli(x),
    sympy.bernoulli(x, y),
    sympy.euler(x),
    sympy.euler(x, y),
    sympy.bell(x),
    sympy.bell(x, y),
    sympy.Piecewise((sympy.catalan(x), x > 0), (sympy.harmonic(y), True)),
    sympy.factorial(x),
    sympy.factorial2(x),
    sympy.subfactorial(x),
    sympy.rf(x, y),
    sympy.ff(x, y),
    sympy.Piecewise((sympy.rf(x, y), x > 0), (sympy.subfactorial(x), True)),
    sympy.Catalan,
    sympy.GoldenRatio,
    sympy.TribonacciConstant,
    x + sympy.Catalan + sympy.GoldenRatio + sympy.TribonacciConstant,
    sympy.Piecewise((sympy.Catalan, x > 0), (sympy.GoldenRatio, True)),
    sympy.EulerGamma,
    x + sympy.EulerGamma,
    sympy.gamma(x),
    sympy.sinh(x),
    sympy.cosh(x),
    sympy.tanh(x),
    sympy.coth(x),
    sympy.sech(x),
    sympy.csch(x),
    sympy.asinh(x),
    sympy.acosh(x),
    sympy.atanh(x),
    sympy.acoth(x),
    sympy.asech(x),
    sympy.acsch(x),
    sympy.cot(x),
    sympy.sec(x),
    sympy.csc(x),
    sympy.acot(x),
    sympy.asec(x),
    sympy.acsc(x),
    sympy.Piecewise((sympy.asinh(x), x > 0), (sympy.coth(x), True)),
    sympy.atan2(x, 2),
    sympy.erf(x),
    sympy.erfc(x),
    sympy.erfi(x),
    sympy.erfinv(x),
    sympy.erfcinv(x),
    sympy.loggamma(x),
    sympy.polygamma(1, x),
    sympy.beta(x, y),
    sympy.zeta(x),
    sympy.dirichlet_eta(x),
    sympy.lowergamma(x, y),
    sympy.uppergamma(x, y),
    sympy.sinc(x),
    sympy.Si(x),
    sympy.Ci(x),
    sympy.Shi(x),
    sympy.Chi(x),
    sympy.Ei(x),
    sympy.expint(2, x),
    sympy.Piecewise((sympy.lowergamma(x, y), x > 0), (sympy.erfc(x), True)),
    sympy.Piecewise((sympy.gamma(x), x > 0), (sympy.erf(x), True)),
)


@pytest.mark.parametrize("value", INTEGERS)
def test_integer_oneof_and_safe_expression_bytes(value: SymbolicInt) -> None:
    source = import_module("qualtran.serialization.args")
    proto = source.int_or_sympy_to_proto(value)
    data = native.serialize_integer_argument(value)
    assert data == proto.SerializeToString(deterministic=True)
    original = source.int_or_sympy_from_proto(proto)
    decoded = native.deserialize_integer_argument(data)
    assert decoded == original
    assert type(decoded) is type(original)


def test_piecewise_dimensions_and_counts_reach_existing_consumers() -> None:
    source = import_module("qualtran")
    register_codec = import_module("qualtran.serialization.registers")
    arg_codec = import_module("qualtran.serialization.args")
    library_proto = import_module("qualtran.protos.bloq_pb2")
    predicate = import_module("qualtran.bloqs.mcmt.ctrl_spec_and")
    resource = import_module("qualtran.resource_counting")
    dimension = sympy.Piecewise((3, x < 0), (4, True))
    source_register = source.Register("ctrl_0", source.QBit(), shape=(dimension,))
    data = register_codec.register_to_proto(source_register).SerializeToString()
    register = deserialize_register(data)
    assert register.shape_symbolic == (dimension,)
    decoded_dimension = register.shape_symbolic[0]
    assert isinstance(decoded_dimension, sympy.Expr)
    assert serialize_register(register) == data

    original = library_proto.BloqLibrary(name="piecewise count")
    row = original.table.add(bloq_id=0)
    row.bloq.name = "fixture"
    row.bloq_counts[0].CopyFrom(arg_codec.int_or_sympy_to_proto(dimension))
    counts_wire = original.SerializeToString(deterministic=True)
    library = deserialize_component_library(counts_wire)
    assert library.entries[0].counts == ((0, dimension),)
    assert serialize_component_library(library) == counts_wire

    for value, expected_width in ((-1, 3), (0, 4)):
        width = int(decoded_dimension.subs(x, value))
        assert width == expected_width
        activation = tuple(i % 2 for i in range(width))
        specialized = Register(register.name, register.dtype, shape=(width,))
        native_predicate = PredicateExample(
            (specialized,), (ControlRegister(1, activation),)
        )
        source_predicate = predicate.CtrlSpecAnd(source.CtrlSpec(cvs=list(activation)))
        _, forward, erase = _physical_pair(native_predicate, source_predicate)
        work = width - 1
        forward_model = resource.get_cost_value(
            source_predicate, resource.QECGatesCost()
        )
        erase_model = resource.get_cost_value(
            source_predicate.adjoint(), resource.QECGatesCost()
        )
        t_count = sum(g.name in {"t", "tdg"} for g in forward)
        assert t_count == forward_model.total_t_count() == 4 * work
        assert (
            sum(g.name == "measure" for g in erase) == erase_model.measurement == work
        )
        assert resource.get_cost_value(source_predicate, resource.QubitCount()) == (
            width + work
        )
        indices = torch.arange(1 << width, dtype=torch.float64)
        amplitudes = torch.complex(indices + 1, 5 - indices)
        inputs = torch.zeros(1 << (width + work), dtype=torch.complex128)
        inputs[:: 1 << work] = amplitudes / amplitudes.norm()
        computed = forced_branch(inputs, forward, ())
        for history in product((0, 1), repeat=work):
            torch.testing.assert_close(
                forced_branch(computed, erase, history),
                inputs / 2 ** (work / 2),
                atol=2e-12,
                rtol=0,
            )


def test_unsupported_symbolic_code_missing_value_and_overflow() -> None:
    source = import_module("qualtran.protos.args_pb2")
    with pytest.raises(SerializationError, match="selected value"):
        native.deserialize_integer_argument(b"")
    with pytest.raises(SerializationError, match="signed int64"):
        native.serialize_integer_argument(1 << 63)
    for text in (
        "__import__('os')",
        "Limit(x, x, 0, dir=__import__('os'))",
        "Limit(x, x, 0, dir='unknown')",
        "Limit(x, x, 0, evaluate=True)",
        "Subs(x, (x,), (y.real,))",
        "Lambda(x, __import__('os'))",
        "hyper((__import__('os'),), (), x)",
        "meijerg(((x.real,), ()), ((y,), ()), z)",
        "Sum(x, (x, 0, __import__('os')))",
        "Integral(x, (x, 0, y.real))",
        "Derivative(x, (x, y[0]))",
        "__builtins__",
        "_c0.__class__",
        "_c0(1)",
        "_c0[0]",
        "x.__class__",
        "x[0]",
        "unknown(x)",
        "Eq(x, y)",
        "x < y",
        "Piecewise((1, __import__('os')), (2, True))",
        "Piecewise((x.__class__, x > y), (2, True))",
        "Piecewise((1, x[0]), (2, True))",
        "Piecewise((1, x, y))",
    ):
        with pytest.raises(SerializationError, match="Unsupported"):
            native.deserialize_integer_argument(
                source.IntOrSympy(sympy_expr=text).SerializeToString()
            )
    with pytest.raises(SerializationError, match="exponent"):
        native.deserialize_integer_argument(
            source.IntOrSympy(sympy_expr="2**99999999").SerializeToString()
        )
    for text, match in (
        ("Piecewise((2**99999999, x < 0), (1, True))", "exponent"),
        ("factorial(10**100)", "factorial"),
        ("gamma(10**100)", "gamma"),
        ("binomial(2**1000, 10000)", "binomial"),
    ):
        with pytest.raises(SerializationError, match=match):
            native.deserialize_integer_argument(
                source.IntOrSympy(sympy_expr=text).SerializeToString()
            )


@pytest.mark.parametrize(
    "array",
    [
        np.arange(100, dtype=np.float64),
        np.array(5, dtype=">i4"),
        np.empty((0, 3), dtype=np.complex64),
        np.asfortranarray(np.arange(12).reshape(3, 4)),
        np.array([(3, 2j)], dtype=[("label", ">i4"), ("value", "<c8")]),
    ],
)
def test_arrays_match_exact_source_npy_bytes(array: NDArray[Any]) -> None:
    source = import_module("qualtran.serialization.args")
    proto = source.ndarray_to_proto(array)
    data = native.serialize_array_argument(array)
    assert data == proto.SerializeToString(deterministic=True)
    decoded = native.deserialize_array_argument(data)
    np.testing.assert_array_equal(decoded, source.ndarray_from_proto(proto))
    assert decoded.dtype == array.dtype
    assert decoded.flags.f_contiguous == array.flags.f_contiguous


def test_object_arrays_and_malformed_containers_are_refused() -> None:
    source = import_module("qualtran.protos.args_pb2")
    array = np.array([object()], dtype=object)
    with pytest.raises(SerializationError, match="Invalid array argument"):
        native.serialize_array_argument(array)
    with BytesIO() as stream:
        np.save(stream, array, allow_pickle=True)
        object_payload = stream.getvalue()
    with BytesIO() as stream:
        np.savez(stream, value=[1, 2])
        zip_payload = stream.getvalue()
    for payload in (object_payload, zip_payload, b"not an array"):
        with pytest.raises(SerializationError, match="NumPy array"):
            native.deserialize_array_argument(
                source.NDArray(ndarray=payload).SerializeToString()
            )


@pytest.mark.parametrize(
    "value", [1j, complex(np.complex64(1j)), complex(-0.0, 0.0), 1 / 3 + 1j / 7, 3e38j]
)
def test_complex_has_source_float32_precision_and_bytes(value: complex) -> None:
    source = import_module("qualtran.serialization.args")
    proto = source.complex_to_proto(value)
    data = native.serialize_complex_argument(value)
    assert data == proto.SerializeToString(deterministic=True)
    assert native.deserialize_complex_argument(data) == source.complex_from_proto(proto)


@pytest.mark.parametrize(
    "text", ("log2(n)", "ceiling(log2(n + 1))", "ceiling(log2(floor(n) + 1))")
)
def test_source_base_two_width_expression_preserves_wire_and_meaning(text: str) -> None:
    from qualtran.protos.args_pb2 import IntOrSympy
    from sympy.codegen.cfunctions import log2

    wire = IntOrSympy(sympy_expr=text).SerializeToString(deterministic=True)
    value = native.deserialize_integer_argument(wire)
    assert native.serialize_integer_argument(value) == wire
    assert isinstance(value, sympy.Expr)
    assert value.has(log2)
    source_decoder = import_module("qualtran.serialization.args")
    original_decoded = source_decoder.int_or_sympy_from_proto(
        IntOrSympy(sympy_expr=text)
    )
    assert str(original_decoded) == str(value)
    assert not original_decoded.has(log2)
    for n in (1, 2, 3, 7, 8, 15, 16, 31):
        numerical = value.subs(sympy.Symbol("n"), n).evalf()
        original = (
            sympy.sympify(text, locals={"log2": log2})
            .subs(sympy.Symbol("n"), n)
            .evalf()
        )
        assert numerical == original


@pytest.mark.parametrize(
    "text",
    (
        "log2()",
        "log2(n, 2)",
        "log2(n, base=2)",
        "log2.__call__(n)",
        "log2(__import__('os'))",
    ),
)
def test_base_two_parser_retains_call_and_code_execution_refusals(text: str) -> None:
    from qualtran.protos.args_pb2 import IntOrSympy

    with pytest.raises(SerializationError):
        native.deserialize_integer_argument(
            IntOrSympy(sympy_expr=text).SerializeToString()
        )


@pytest.mark.parametrize(
    "text",
    [
        "polygamma(20000, x)",
        "jacobi(20000, 1, 2, x)",
        "gegenbauer(20000, 2, x)",
        "chebyshevt(20000, x)",
        "chebyshevu(20000, x)",
        "legendre(20000, x)",
        "assoc_legendre(20000, 2, x)",
        "hermite(20000, x)",
        "hermite_prob(20000, x)",
        "laguerre(20000, x)",
        "assoc_laguerre(20000, 2, x)",
        "zeta(-20000)",
        "dirichlet_eta(-20000)",
        "lowergamma(20000, x)",
        "uppergamma(20000, x)",
        "expint(20000, x)",
        "loggamma(20000)",
    ],
)
def test_special_function_eager_integer_budget(text: str) -> None:
    source = import_module("qualtran.protos.args_pb2")
    wire = source.IntOrSympy(sympy_expr=text).SerializeToString()
    with pytest.raises(SerializationError, match="decode budget"):
        native.deserialize_integer_argument(wire)


@pytest.mark.parametrize(
    "text",
    (
        "factorial2(20000)",
        "factorial2(-20001)",
        "subfactorial(20000)",
        "RisingFactorial(x, 20000)",
        "FallingFactorial(x, -20000)",
        "RisingFactorial(2**1000, 100)",
        "FallingFactorial(2**1000, 100)",
    ),
)
def test_combinatorial_products_retain_eager_evaluation_budget(text: str) -> None:
    source = import_module("qualtran.protos.args_pb2")
    wire = source.IntOrSympy(sympy_expr=text).SerializeToString()
    with pytest.raises(SerializationError, match="decode budget"):
        native.deserialize_integer_argument(wire)


@pytest.mark.parametrize(
    "text",
    (
        "factorial2(-3)",
        "factorial2(7)",
        "subfactorial(6)",
        "RisingFactorial(3, 4)",
        "RisingFactorial(3, -2)",
        "FallingFactorial(5, 3)",
        "FallingFactorial(5, -2)",
    ),
)
def test_combinatorial_numeric_wire_matches_unchanged_source(text: str) -> None:
    source = import_module("qualtran.serialization.args")
    proto = import_module("qualtran.protos.args_pb2").IntOrSympy(sympy_expr=text)
    original = source.int_or_sympy_from_proto(proto)
    decoded = native.deserialize_integer_argument(proto.SerializeToString())
    assert decoded == original
    assert type(decoded) is type(original)


@pytest.mark.parametrize(
    "name",
    (
        "catalan",
        "harmonic",
        "fibonacci",
        "lucas",
        "bernoulli",
        "euler",
        "bell",
        "mobius",
        "totient",
        "reduced_totient",
        "divisor_sigma",
        "primeomega",
        "primenu",
        "primepi",
        "partition",
        "tribonacci",
        "genocchi",
        "andre",
        "carmichael",
        "stieltjes",
    ),
)
def test_combinatorial_sequences_bound_eager_evaluation(name: str) -> None:
    source = import_module("qualtran.protos.args_pb2")
    for argument in ("20000", "-20000"):
        wire = source.IntOrSympy(sympy_expr=f"{name}({argument})").SerializeToString()
        with pytest.raises(SerializationError, match="decode budget"):
            native.deserialize_integer_argument(wire)


@pytest.mark.parametrize(
    "text",
    (
        "catalan(6)",
        "harmonic(7)",
        "harmonic(5, 2)",
        "fibonacci(-7)",
        "fibonacci(5, x)",
        "lucas(-5)",
        "bernoulli(6)",
        "bernoulli(4, x)",
        "euler(6)",
        "euler(4, x)",
        "bell(5)",
        "bell(4, x)",
        "mobius(30)",
        "totient(30)",
        "reduced_totient(30)",
        "divisor_sigma(12)",
        "divisor_sigma(12, 2)",
        "primeomega(12)",
        "primenu(12)",
        "primepi(30)",
        "partition(8)",
        "tribonacci(8)",
        "tribonacci(5, x)",
        "genocchi(6)",
        "genocchi(4, x)",
        "andre(6)",
        "carmichael(561)",
    ),
)
def test_combinatorial_sequences_numeric_and_polynomial_wire(text: str) -> None:
    source = import_module("qualtran.serialization.args")
    proto = import_module("qualtran.protos.args_pb2").IntOrSympy(sympy_expr=text)
    original = source.int_or_sympy_from_proto(proto)
    decoded = native.deserialize_integer_argument(proto.SerializeToString())
    assert decoded == original
    assert type(decoded) is type(original)


@pytest.mark.parametrize(
    "text",
    (
        "re(2+3*I)",
        "im(2+3*I)",
        "conjugate(2+3*I)",
        "arg(-1)",
        "polar_lift(-1)",
        "periodic_argument(-1, 2*pi)",
        "principal_branch(-1, 2*pi)",
    ),
)
def test_complex_projection_wire_matches_unchanged_source(text: str) -> None:
    source = import_module("qualtran.serialization.args")
    proto = import_module("qualtran.protos.args_pb2").IntOrSympy(sympy_expr=text)
    original = source.int_or_sympy_from_proto(proto)
    decoded = native.deserialize_integer_argument(proto.SerializeToString())
    assert decoded == original
    assert type(decoded) is type(original)


@pytest.mark.parametrize(
    "text",
    (
        "besselj(0, 0)",
        "legendre_symbol(2, 3)",
        "jacobi_symbol(2, 9)",
        "kronecker_symbol(2, -3)",
        "Rem(7, 3)",
        "Rem(-7, 3)",
        "erf2(0, 1/3)",
        "erf2inv(0, 1/3)",
        "LeviCivita(1, 2, 3)",
        "LeviCivita(2, 1, 3)",
        "hn1(2, 1/3)",
        "hn2(2, 1/3)",
        "frac(7/3)",
        "frac(-7/3)",
        "marcumq(1, 0, 0)",
        "stieltjes(0)",
        "stieltjes(0, 2)",
        "riemann_xi(2)",
        "exp_polar(1/3)",
        "Ynm(2, 1, 1/3, 1/4)",
        "Znm(2, 1, 1/3, 1/4)",
        "mathieuc(2, 0, 0)",
        "mathieus(2, 0, 0)",
        "mathieucprime(2, 0, 0)",
        "mathieusprime(2, 0, 0)",
        "RootSum(t**3 + t + 3, Lambda(t, exp(t)))",
        "RootSum(t**5 - t + 1, Lambda(t, sin(t)))",
        "CRootOf(x**3 - x + 1, 0)",
        "CRootOf(x**5 - x + 1, 1)",
        "CRootOf(x**3 - x + 1, -1)",
        "LambertW(0)",
        "LambertW(-1/10, -1)",
        "polylog(2, 1/3)",
        "lerchphi(1/3, 2, 1/2)",
        "Li(3)",
        "li(3)",
        "betainc(2, 3, 0, 1/3)",
        "betainc(2, 3, 1/4, 1/2)",
        "betainc_regularized(2, 3, 0, 1/3)",
        "betainc_regularized(2, 3, 1/4, 1/2)",
        "fresnels(1/3)",
        "Heaviside(-1)",
        "Heaviside(0, 1/3)",
        "Heaviside(1)",
        "DiracDelta(1)",
        "DiracDelta(-1, 2)",
        "SingularityFunction(2, 1, 2)",
        "SingularityFunction(0, 1, -1)",
        "fresnelc(1/3)",
        "jn(2, 1/3)",
        "yn(2, 1/3)",
        "jacobi(3, 1, 2, x)",
        "gegenbauer(3, 2, x)",
        "chebyshevt(3, x)",
        "chebyshevu(3, x)",
        "legendre(3, x)",
        "assoc_legendre(3, 1, 1/2)",
        "hermite(3, x)",
        "hermite_prob(3, x)",
        "laguerre(3, x)",
        "assoc_laguerre(3, 2, x)",
        "elliptic_k(1/2)",
        "elliptic_f(1/3, 1/2)",
        "elliptic_e(1/2)",
        "elliptic_e(1/3, 1/2)",
        "elliptic_pi(1/4, 1/2)",
        "elliptic_pi(1/4, 1/3, 1/2)",
        "bessely(0, 1)",
        "besseli(1, 2)",
        "besselk(1, 2)",
        "hankel1(1, 2)",
        "hankel2(1, 2)",
        "airyai(0)",
        "airybi(0)",
        "airyaiprime(0)",
        "airybiprime(0)",
    ),
)
def test_special_function_numeric_and_library_transport(text: str) -> None:
    source = import_module("qualtran.serialization.args")
    proto = import_module("qualtran.protos.args_pb2").IntOrSympy(sympy_expr=text)
    original = source.int_or_sympy_from_proto(proto)
    decoded = native.deserialize_integer_argument(proto.SerializeToString())
    assert decoded == original
    assert type(decoded) is type(original)
    assert isinstance(decoded, sympy.Expr)
    substitutions = {x: sympy.Rational(1, 3), y: 2, z: 1}
    assert complex(decoded.subs(substitutions).evalf()) == complex(
        sympy.sympify(original).subs(substitutions).evalf()
    )
    library_proto = import_module("qualtran.protos.bloq_pb2").BloqLibrary(
        name="special"
    )
    row = library_proto.table.add(bloq_id=0)
    row.bloq.name = "fixture"
    row.bloq_counts[0].CopyFrom(source.int_or_sympy_to_proto(original))
    wire = library_proto.SerializeToString(deterministic=True)
    restored = deserialize_component_library(wire)
    assert restored.entries[0].counts == ((0, original),)
    assert serialize_component_library(restored) == wire


@pytest.mark.parametrize(
    "text",
    (
        "RootSum(t**3 + t + 3, Lambda(t, exp(t)))",
        "RootSum(t**5 - t + 1, Lambda(t, sin(t)))",
        "CRootOf(x**3 - x + 1, 0)",
        "CRootOf(x**5 - x + 1, 1)",
        "x + CRootOf(y**3 - y + 1, 2)",
        "Piecewise((CRootOf(x**3 - x + 1, 0), y > 0), (1, True))",
    ),
)
def test_algebraic_root_source_bytes_and_exact_node(text: str) -> None:
    source = import_module("qualtran.serialization.args")
    value = sympy.sympify(text)
    wire = source.int_or_sympy_to_proto(value).SerializeToString()
    decoded = native.deserialize_integer_argument(wire)
    assert decoded == source.int_or_sympy_from_proto(
        source.int_or_sympy_to_proto(value)
    )
    assert type(decoded) is type(value)
    assert native.serialize_integer_argument(decoded) == wire


@pytest.mark.parametrize(
    "text",
    (
        "RootSum(x**65 + x + 1, Lambda(x, exp(x)))",
        "RootSum(x*y + 1, Lambda(x, exp(x)))",
        "RootSum(x**3 + x + 1, exp(x))",
        "CRootOf(x**65 + x + 1, 0)",
        "CRootOf(x**3 - x + 1, y)",
        "CRootOf(x*y + 1, 0)",
        "CRootOf(x**3 - x + 1, 3)",
        "CRootOf(x**3 - x + 1, 1/2)",
        "CRootOf(sin(x), 0)",
        "CRootOf(x**3 - x + 1, 0, radicals=True)",
    ),
)
def test_algebraic_root_rejects_invalid_or_unbounded_construction(text: str) -> None:
    proto = import_module("qualtran.protos.args_pb2").IntOrSympy(sympy_expr=text)
    with pytest.raises(SerializationError):
        native.deserialize_integer_argument(proto.SerializeToString())


@pytest.mark.parametrize(
    "text",
    (
        "KroneckerDelta(i, j, (0, 3))",
        "KroneckerDelta(i, j, (x, y))",
        "bell(n, k, (x, y))",
        "bell(n, k, (x, y, z))",
        "x + bell(n, k, (x, y))",
        "Piecewise((bell(n, k, (x, y)), x > 0), (KroneckerDelta(i, j, (0, 3)), True))",
    ),
)
def test_tuple_function_arguments_preserve_source_bytes_and_values(text: str) -> None:
    source = import_module("qualtran.serialization.args")
    value = sympy.sympify(text)
    wire = source.int_or_sympy_to_proto(value)
    restored = native.deserialize_integer_argument(wire.SerializeToString())
    assert isinstance(restored, sympy.Expr)
    assert restored == source.int_or_sympy_from_proto(wire)
    assert type(restored) is type(value)
    assert native.serialize_integer_argument(restored) == wire.SerializeToString()
    substitution = {
        sympy.Symbol(key): value
        for key, value in {
            "n": 3,
            "k": 2,
            "x": 2,
            "y": 4,
            "z": 5,
            "i": 1,
            "j": 1,
        }.items()
    }
    assert restored.subs(substitution) == value.subs(substitution)


@pytest.mark.parametrize(
    "text",
    (
        "sin((x, y))",
        "bell(n, k, ((x, y), z))",
        "bell(n, k, (__import__('os'), y))",
        "KroneckerDelta(i, j, (x.real, y))",
        "KroneckerDelta(i, j, (x[0], y))",
    ),
)
def test_tuple_function_arguments_keep_expression_refusals(text: str) -> None:
    wire = native._integer_message()(sympy_expr=text).SerializeToString()
    with pytest.raises(SerializationError):
        native.deserialize_integer_argument(wire)


@pytest.mark.parametrize(
    "text",
    (
        "AccumBounds(0, 1)",
        "AccumBounds(-oo, oo)",
        "AccumBounds(-oo, 3)",
        "AccumBounds(1/3, 2/3)",
        "AccumBounds(pi, 2*pi)",
        "x + AccumBounds(0, 1)",
        "2*AccumBounds(-1, 3)",
        "sin(AccumBounds(0, pi))",
        "Piecewise((AccumBounds(0, 1), x > 0), (AccumBounds(-1, 0), True))",
    ),
)
def test_accumulation_bounds_preserve_source_transport(text: str) -> None:
    source = import_module("qualtran.serialization.args")
    value = sympy.sympify(text)
    wire = source.int_or_sympy_to_proto(value)
    expected = source.int_or_sympy_from_proto(wire)
    assert isinstance(expected, sympy.Expr)
    actual = native.deserialize_integer_argument(wire.SerializeToString())
    assert actual == expected
    assert type(actual) is type(expected)
    assert native.serialize_integer_argument(actual) == wire.SerializeToString()
    assert isinstance(actual, sympy.Expr)
    assert sympy.sympify(actual).subs(x, 2) == sympy.sympify(expected).subs(x, 2)
    library = import_module("qualtran.protos.bloq_pb2").BloqLibrary(name="bounds")
    row = library.table.add(bloq_id=0)
    row.bloq.name = "fixture"
    row.bloq_counts[0].CopyFrom(wire)
    payload = library.SerializeToString(deterministic=True)
    restored = deserialize_component_library(payload)
    assert restored.entries[0].counts == ((0, expected),)
    assert serialize_component_library(restored) == payload


@pytest.mark.parametrize(
    "text",
    (
        "AccumBounds(2, 1)",
        "AccumBounds(I, 1)",
        "AccumBounds(0)",
        "AccumBounds(0, 1, 2)",
        "AccumBounds(x.real, 1)",
        "AccumBounds(0, 1, evaluate=False)",
    ),
)
def test_accumulation_bounds_retain_invalid_input_refusal(text: str) -> None:
    wire = native._integer_message()(sympy_expr=text).SerializeToString()
    with pytest.raises(SerializationError):
        native.deserialize_integer_argument(wire)


@pytest.mark.parametrize(
    "text",
    (
        "LaplaceTransform(sin(x), x, s)",
        "InverseLaplaceTransform(1/(s + 1), s, x, 0)",
        "FourierTransform(exp(-x**2), x, s)",
        "InverseFourierTransform(exp(-s**2), s, x)",
        "SineTransform(exp(-x), x, s)",
        "InverseSineTransform(1/(s**2 + 1), s, x)",
        "CosineTransform(exp(-x), x, s)",
        "InverseCosineTransform(1/(s**2 + 1), s, x)",
        "MellinTransform(exp(-x), x, s)",
        "InverseMellinTransform(gamma(s), s, x, 0, 1)",
        "HankelTransform(exp(-x), x, s, 0)",
        "InverseHankelTransform(exp(-s), s, x, 0)",
        "2 + LaplaceTransform(sin(x), x, s)",
        "Piecewise((FourierTransform(exp(-x**2), x, s), s > 0), (0, True))",
    ),
)
def test_integral_transform_arguments_match_unchanged_source(text: str) -> None:
    source = import_module("qualtran.serialization.args")
    proto = import_module("qualtran.protos.args_pb2")
    value = source.int_or_sympy_from_proto(proto.IntOrSympy(sympy_expr=text))
    wire = source.int_or_sympy_to_proto(value)
    expected = source.int_or_sympy_from_proto(wire)
    actual = native.deserialize_integer_argument(wire.SerializeToString())
    assert actual == expected
    assert type(actual) is type(expected)
    assert native.serialize_integer_argument(actual) == wire.SerializeToString()
    library = import_module("qualtran.protos.bloq_pb2").BloqLibrary(name="transform")
    row = library.table.add(bloq_id=0)
    row.bloq.name = "fixture"
    row.bloq_counts[0].CopyFrom(wire)
    payload = library.SerializeToString(deterministic=True)
    restored = deserialize_component_library(payload)
    assert restored.entries[0].counts == ((0, expected),)
    assert serialize_component_library(restored) == payload


@pytest.mark.parametrize(
    "text",
    (
        "LaplaceTransform(x[0], x, s)",
        "InverseLaplaceTransform(1/s, s, x)",
        "FourierTransform(x.real, x, s)",
        "MellinTransform(x[0], x, s)",
        "HankelTransform(__import__('os'), x, s, 0)",
        "LaplaceTransform(sin(x), x, s, evaluate=False)",
    ),
)
def test_integral_transform_arguments_preserve_invalid_refusals(text: str) -> None:
    wire = native._integer_message()(sympy_expr=text).SerializeToString()
    with pytest.raises(SerializationError):
        native.deserialize_integer_argument(wire)
