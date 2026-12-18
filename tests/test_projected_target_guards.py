from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any

import pytest

import flagquantum as fq
from flagquantum.core.ir.circuit import CircuitIR, Instruction
from flagquantum.errors import CapabilityError

pytestmark = pytest.mark.integration

_SAMPLING_VIEW = "org.flagquantum.target-sampling-compilation-v1"
_UNITARY_VIEW = "org.flagquantum.target-unitary-compilation-v1"
_FEEDBACK_VIEW = "org.flagquantum.target-feedback-compilation-v1"
_STATIC_MODULE = "flagquantum.runtime.projected_static_execution"
_DYNAMIC_MODULE = "flagquantum.runtime.dynamic.projected_execution"
_TARGET = "example:chip"


def _marked_ir(marker: str) -> CircuitIR:
    return CircuitIR(
        1,
        (Instruction("x", (0,)),),
        metadata={marker: {}},
    )


class _StaticProjectedModule:
    def __init__(self, target: str = _TARGET) -> None:
        self.target = target
        self.qualified = object()
        self.compilations: list[tuple[CircuitIR, Any, Any]] = []
        self.executions: list[tuple[CircuitIR, Any, dict[str, Any]]] = []

    def _resolve_qualified_projected_static_target(
        self, target: object
    ) -> object | None:
        return self.qualified if target == self.target else None

    def _compile_projected_static(
        self,
        ir: CircuitIR,
        qualified: Any,
        target_qubits: Any,
    ) -> str:
        self.compilations.append((ir, qualified, target_qubits))
        return "compiled-static"

    def _execute_projected_static(
        self,
        ir: CircuitIR,
        qualified: Any,
        **kwargs: Any,
    ) -> str:
        self.executions.append((ir, qualified, kwargs))
        return "executed-static"


class _DynamicProjectedModule:
    def __init__(self, target: str = _TARGET) -> None:
        self.target = target
        self.qualified = object()
        self.compilations: list[tuple[CircuitIR, Any, Any]] = []
        self.executions: list[tuple[object, Any, dict[str, Any]]] = []

    def _resolve_qualified_projected_target(self, target: object) -> object | None:
        return self.qualified if target == self.target else None

    def _compile_projected_dynamic(
        self,
        ir: CircuitIR,
        qualified: Any,
        target_qubits: Any,
    ) -> str:
        self.compilations.append((ir, qualified, target_qubits))
        return "compiled-dynamic"

    def _execute_projected_dynamic(
        self,
        program: object,
        qualified: Any,
        **kwargs: Any,
    ) -> str:
        self.executions.append((program, qualified, kwargs))
        return "executed-dynamic"


def test_projected_markers_fail_closed_before_runtime_modules_are_loaded() -> None:
    root = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        part for part in (str(root), env.get("PYTHONPATH")) if part
    )
    script = textwrap.dedent("""
        import sys

        import flagquantum as fq
        from flagquantum.core.ir.circuit import CircuitIR, Instruction
        from flagquantum.errors import CapabilityError

        MARKERS = (
            "org.flagquantum.target-sampling-compilation-v1",
            "org.flagquantum.target-unitary-compilation-v1",
            "org.flagquantum.target-feedback-compilation-v1",
        )
        RUNTIME_MODULES = (
            "flagquantum.runtime.projected_static_execution",
            "flagquantum.runtime.dynamic.projected_execution",
        )
        assert all(name not in sys.modules for name in RUNTIME_MODULES)

        class Wrapper:
            def __init__(self, program):
                self.program = program

            def to_ir(self):
                return self.program

        for marker in MARKERS:
            program = CircuitIR(
                1,
                (Instruction("x", (0,)),),
                metadata={marker: {}},
            )
            operations = (
                lambda: fq.compile(program, target="example:chip"),
                lambda: fq.compile(Wrapper(program)),
                lambda: fq.run(program, target="example:chip"),
                lambda: fq.run(Wrapper(program)),
                lambda: fq.plan(program),
                lambda: fq.plan(Wrapper(program)),
            )
            for operation in operations:
                try:
                    operation()
                except CapabilityError:
                    continue
                raise AssertionError(f"projected marker bypassed: {marker}")
            assert all(name not in sys.modules for name in RUNTIME_MODULES)
        """)
    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=root,
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr or completed.stdout


@pytest.mark.parametrize(
    ("marker", "module_name", "module_type"),
    (
        (_SAMPLING_VIEW, _STATIC_MODULE, _StaticProjectedModule),
        (_UNITARY_VIEW, _STATIC_MODULE, _StaticProjectedModule),
        (_FEEDBACK_VIEW, _DYNAMIC_MODULE, _DynamicProjectedModule),
    ),
)
def test_projected_views_dispatch_only_to_their_qualified_target(
    monkeypatch: pytest.MonkeyPatch,
    marker: str,
    module_name: str,
    module_type: type[_StaticProjectedModule] | type[_DynamicProjectedModule],
) -> None:
    projected = module_type()
    monkeypatch.setitem(sys.modules, module_name, projected)
    program = _marked_ir(marker)

    assert fq.compile(program, target=_TARGET) == (
        "compiled-dynamic"
        if isinstance(projected, _DynamicProjectedModule)
        else "compiled-static"
    )
    assert fq.run(program, target=_TARGET, shots=8) == (
        "executed-dynamic"
        if isinstance(projected, _DynamicProjectedModule)
        else "executed-static"
    )
    assert len(projected.compilations) == 1
    assert len(projected.executions) == 1

    with pytest.raises(CapabilityError, match="qualified target"):
        fq.compile(program, target="other:chip")
    with pytest.raises(CapabilityError, match="qualified target"):
        fq.compile(program)
    with pytest.raises(CapabilityError, match="native FlagQuantum compiler"):
        fq.compile(program, compiler="external", target=_TARGET)
    with pytest.raises(CapabilityError, match="qualified target"):
        fq.run(program, target="other:chip")
    with pytest.raises(CapabilityError, match="qualified target"):
        fq.run(program)
    with pytest.raises(CapabilityError, match="native FlagQuantum compiler"):
        fq.run(program, compiler="external", target=_TARGET)
    with pytest.raises(CapabilityError, match="cannot be replanned"):
        fq.plan(program)


def test_projected_markers_are_checked_through_circuit_and_to_ir_wrappers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    program = _marked_ir(_SAMPLING_VIEW)
    circuit = fq.Circuit(1).x(0)
    monkeypatch.setattr(type(circuit), "to_ir", lambda self: program)

    class Wrapper:
        def to_ir(self) -> CircuitIR:
            return program

    for value in (circuit, Wrapper()):
        with pytest.raises(CapabilityError, match="qualified target"):
            fq.compile(value)
        with pytest.raises(CapabilityError, match="qualified target"):
            fq.run(value)
        with pytest.raises(CapabilityError, match="cannot be replanned"):
            fq.plan(value)


def test_conflicting_projected_markers_are_rejected() -> None:
    program = CircuitIR(
        1,
        (Instruction("x", (0,)),),
        metadata={_SAMPLING_VIEW: {}, _UNITARY_VIEW: {}},
    )

    with pytest.raises(CapabilityError, match="conflicting"):
        fq.compile(program, target=_TARGET)
    with pytest.raises(CapabilityError, match="conflicting"):
        fq.run(program, target=_TARGET)
    with pytest.raises(CapabilityError, match="cannot be replanned"):
        fq.plan(program)
