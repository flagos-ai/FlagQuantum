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
triton = types.ModuleType('triton')
triton.language = types.ModuleType('triton.language')
triton.language.constexpr = object
triton.jit = lambda fn=None, **kwargs: fn if fn is not None else lambda f: f
triton.autotune = lambda **kwargs: lambda f: f
triton.Config = lambda *args, **kwargs: None
sys.modules['triton'] = triton
sys.modules['triton.language'] = triton.language

for family in ('statevector', 'mps', 'numerics'):
    for path in sorted((Path('tritonq') / family).glob('*.py')):
        if path.stem != '__init__':
            importlib.import_module(f'tritonq.{family}.{path.stem}')
for name in tritonq.__all__:
    value = getattr(tritonq, name)
    if callable(value):
        assert value.__module__.startswith('tritonq.'), name
assert not any(name.startswith('tritonq.extensions') for name in sys.modules)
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
