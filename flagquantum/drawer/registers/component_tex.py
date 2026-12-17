"""Project recorded component calls without constructing or executing a circuit."""

from collections.abc import Mapping
from math import isfinite

from flagquantum.compiler.resource_analysis.component_ranges import (
    BoundCall,
    component_ranges,
)
from flagquantum.core.ir.circuit import CircuitIR
from flagquantum.drawer.circuits._circuit_panels import stack_pictures
from flagquantum.drawer.circuits.paper_tex import source_link
from flagquantum.drawer.registers.register_tex import GateSymbol, _symbol_tex

_SYMBOLS = {
    "ControlledSelect": GateSymbol("Controlled SELECT"),
    "MajoranaY": GateSymbol(r"$\vec Z Y_{p,\sigma}$", (1,), ports=("$p$", r"$\sigma$")),
    "MajoranaX": GateSymbol(r"$\vec Z X_{q,\sigma}$", (1,), ports=("$q$", r"$\sigma$")),
    "S": GateSymbol("$S$"),
    "Z": GateSymbol("$Z$"),
}


def _picture(
    root: BoundCall,
    register: bool,
    panel: int,
    spacing: float,
    inputs: Mapping[int, str],
) -> str:
    calls = root.call.children if register else (root.call,)
    rows = {name: -spacing * i for i, (name, _) in enumerate(root.ports)}
    columns = (10, 22, 30, 42) if register else (20,)
    end = 52 if register else 40
    lines = [
        r"\begin{tikzpicture}[x=1mm,y=1mm,line width=.36pt,"
        r"box/.style={draw,fill=white,inner sep=.65mm},"
        r"every node/.style={font=\fontsize{7}{8}\selectfont}]"
    ]
    for name, qubits in root.ports:
        row = rows[name]
        default = f"{name} [{','.join(map(str, qubits))}]"
        label = inputs.get(qubits[0], default)
        lines.extend(
            (
                rf"\draw (0,{row}) -- ({end},{row});",
                source_link(f"input-{panel}-{qubits[0]}", -3, row, 5, 3),
                rf"\node[left] at (0,{row}) {{{label}}};",
            )
        )
    for column, call in zip(columns, calls, strict=True):
        lines.append(f"% fq-call {panel} {call.name} {call.start} {call.stop}")
        lines.append(
            _symbol_tex(
                _SYMBOLS[call.name],
                column,
                [rows[str(role)] for role in call.parameters],
                f"gate-{panel}-{call.start}",
            )
        )
    return "\n".join([*lines, r"\end{tikzpicture}", ""])


def component_tex(
    ir: CircuitIR, *, register: bool, spacing: float, inputs: Mapping[int, str]
) -> str:
    """Require full coverage so that a collapsed drawing never drops gates."""
    roots = component_ranges(ir)
    if not roots:
        raise ValueError("No recorded component calls. Use the primitive view.")
    if not isfinite(spacing) or spacing <= 0:
        raise ValueError("row_spacing must be positive and finite")
    if set(inputs) - {word[0] for root in roots for _, word in root.ports if word}:
        raise ValueError("Input labels must use the first qubit of a logical port")
    pictures = []
    cursor = 0
    for panel, root in enumerate(roots):
        if root.call.start != cursor or root.call.name != "ControlledSelect":
            raise ValueError(
                "Unrecorded or unsupported component. Use the primitive view."
            )
        cursor = root.call.stop
        if tuple(key for key, _ in root.ports) != (
            "control",
            "sign",
            "p",
            "q",
            "spin",
            "target",
        ):
            raise ValueError("Invalid ControlledSelect ports")
        if tuple(child.name for child in root.call.children) != (
            "MajoranaY",
            "S",
            "Z",
            "MajoranaX",
        ):
            raise ValueError("Invalid ControlledSelect calls")
        pictures.append(_picture(root, register, panel, spacing, inputs))
    if cursor != len(ir.instructions):
        raise ValueError("Unrecorded instructions. Use the primitive view.")
    return stack_pictures(pictures)
