"""Public synthesis uses source capture hooks and imports without cycles."""

import subprocess
import sys
from importlib import import_module

import pytest

from examples.synthesis.synthesis_offline_deployment import bell
from flagquantum import synth
from flagquantum.compiler.frontends._structured.model import HybridProgram
from flagquantum.compiler.frontends.python.python import _QuantumFunction

pytestmark = pytest.mark.unit
CONSTRUCTION = "flagquantum.compiler.construction"


def test_source_capture_observes_the_implementation_hook(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class CaptureStoppedError(Exception):
        pass

    def stop_capture(definition: _QuantumFunction) -> HybridProgram | None:
        assert definition is bell
        raise CaptureStoppedError("replacement reached before lowering")

    module = import_module("flagquantum.compiler.frontends.python.quantized")
    with monkeypatch.context() as patched:
        patched.setattr(module, "try_capture_quantized", stop_capture)
        with pytest.raises(CaptureStoppedError, match="replacement reached"):
            synth.synthesize(bell)

    program = synth.synthesize(bell)
    assert program.circuit.n_wires == 2


@pytest.mark.parametrize("reverse", [False, True])
def test_construction_modules_import_in_a_fresh_interpreter(reverse: bool) -> None:
    script = f"""
from importlib import import_module
from pathlib import Path

roots = (Path("flagquantum/compiler/construction"), Path("flagquantum/compiler/frontends/python"))
modules = sorted(
    ".".join(path.with_suffix("").parts)
    for root in roots for path in root.rglob("*.py")
    if path.name != "__init__.py"
)
assert len(modules) >= 60, modules
if {reverse!r}:
    modules.reverse()
for module in modules:
    import_module(module)
from examples.synthesis.synthesis_offline_deployment import bell
from flagquantum import synth
program = synth.synthesize(bell)
assert tuple(gate.name for gate in program.circuit.instructions) == ("h", "cx")
"""
    subprocess.run([sys.executable, "-c", script], check=True, timeout=30)
