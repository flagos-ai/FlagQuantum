"""Check the Triton source subtree under its future standalone package name."""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.unit
def test_triton_source_loads_as_tritonq(tmp_path: Path) -> None:
    source = (
        Path(__file__).resolve().parents[2] / "flagquantum/simulation/kernels/triton"
    )
    shutil.copytree(
        source, tmp_path / "tritonq", ignore=shutil.ignore_patterns("__pycache__")
    )
    probe = """
import importlib
import sys
import types
from pathlib import Path

sys.modules['flagquantum'] = None
sys.modules['triton'] = None
sys.path.insert(0, str(Path.cwd()))
import tritonq

assert sys.modules['triton'] is None
assert not any(name.startswith('tritonq.extensions') for name in sys.modules)

# Stub the compiler so this checks module wiring on every CPU runner.
def package(name):
    module = types.ModuleType(name)
    module.__path__ = []
    return module

triton = package('triton')
triton.language = package('triton.language')
experimental = package('triton.experimental')
gluon = package('triton.experimental.gluon')
gluon_language = package('triton.experimental.gluon.language')
nvidia = package('triton.experimental.gluon.language.nvidia')
ampere = package('triton.experimental.gluon.language.nvidia.ampere')
triton.experimental = experimental
experimental.gluon = gluon
gluon.language = gluon_language
gluon_language.nvidia = nvidia
nvidia.ampere = ampere
identity_decorator = lambda fn=None, **kwargs: fn if fn is not None else lambda f: f
triton.language.constexpr = lambda value: value
triton.jit = identity_decorator
triton.autotune = lambda **kwargs: lambda f: f
triton.Config = lambda *args, **kwargs: None
gluon.jit = identity_decorator
ampere.async_copy = types.SimpleNamespace()
ampere.mma_v2 = lambda *args, **kwargs: None
for module in (
    triton,
    triton.language,
    experimental,
    gluon,
    gluon_language,
    nvidia,
    ampere,
):
    sys.modules[module.__name__] = module

for family in ('statevector', 'mps', 'numerics'):
    for path in sorted((Path('tritonq') / family).rglob('*.py')):
        if path.stem != '__init__':
            importlib.import_module('.'.join(path.with_suffix('').parts))
for name in tritonq.__all__:
    value = getattr(tritonq, name)
    if callable(value):
        assert value.__module__.startswith('tritonq.'), name
assert not any(name.startswith('tritonq.extensions') for name in sys.modules)

import torch
from tritonq.mps.one_site import apply_gate
from tritonq.numerics.complex_bmm import matmul, matmul_layout
from tritonq.statevector.diagonal import apply

left = torch.randn(2, 3, 4, dtype=torch.complex128, requires_grad=True)
right = torch.randn(2, 4, 5, dtype=torch.complex128, requires_grad=True)
expected = torch.bmm(left, right)
actual = matmul(left, right)
explicit_layout = matmul_layout(
    left, right, (0, 1, 2), (0, 1, 2), ((2,), (3,), (4,), (5,))
)
torch.testing.assert_close(actual, expected)
torch.testing.assert_close(explicit_layout, expected)
gradient = torch.randn_like(expected)
for result in (actual, explicit_layout):
    actual_grads = torch.autograd.grad(result, (left, right), gradient)
    expected_grads = torch.autograd.grad(expected, (left, right), gradient, retain_graph=True)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads):
        torch.testing.assert_close(actual_grad, expected_grad)
site = torch.randn(2, 3, 2, 5, dtype=torch.complex128)
gate = torch.randn(2, 2, dtype=torch.complex128)
torch.testing.assert_close(apply_gate(site, gate), torch.einsum("pq,blqr->blpr", gate, site))

def rejects(operation, message):
    try:
        operation()
    except ValueError as error:
        assert message in str(error), str(error)
    else:
        raise AssertionError("unsupported launch was not rejected")

rejects(lambda: matmul(left, right, accumulation_dtype=torch.float64), "explicit precision")
rejects(lambda: matmul(left, right.to(torch.complex64)), "share one device and dtype")
state = torch.zeros(1, 4, dtype=torch.complex64)
values = torch.ones(2, dtype=torch.complex64)
rejects(lambda: apply(state, values, qubits=(0,), out=state), "must not share storage")
rejects(lambda: apply(state, values, qubits=(0,)), "requires contiguous CUDA complex64")
"""
    result = subprocess.run(
        [sys.executable, "-I", "-c", probe],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=45,
        check=False,
    )
    assert result.returncode == 0, result.stderr
