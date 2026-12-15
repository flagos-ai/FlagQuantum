"""TikZ layout for circuits with measurement feedback and open controls."""

from collections.abc import Mapping

from flagquantum.drawer.circuits._circuit_panels import feedback_panels, stack_pictures
from flagquantum.drawer.circuits.ir_adapter import to_drawable_circuit
from flagquantum.drawer.circuits.paper_drawer import (
    CircuitGate,
    _circuit_columns,
    _measurement_spans,
)


def source_link(key: str, x: float, y: float, width: float, height: float) -> str:
    """Emit a gallery source anchor at a drawer-computed location."""
    return f"% fq-source {key} {x:g} {y:g} {width:g} {height:g}"


def paper_circuit_tex(
    program: object,
    inputs: Mapping[int, str],
    outputs: Mapping[int, str],
    *,
    gates_per_panel: int | None = None,
) -> str:
    """Render circuit columns, using narrower spacing around control symbols."""
    circuit = to_drawable_circuit(program)
    columns = _circuit_columns(circuit.op_history)
    sections = (
        [range(len(columns))]
        if gates_per_panel is None or len(columns) <= gates_per_panel
        else list(feedback_panels(columns, gates_per_panel))
    )
    pictures = []
    for panel, section in enumerate(sections):
        pictures.append(
            _paper_picture(
                circuit.n_qubits,
                columns[section.start : section.stop],
                inputs,
                outputs if section.stop == len(columns) else {},
                panel,
                section.start,
            )
        )
    return stack_pictures(pictures)


def _paper_picture(
    n_qubits: int,
    columns: list[CircuitGate],
    inputs: Mapping[int, str],
    outputs: Mapping[int, str],
    panel: int,
    offset: int,
) -> str:
    positions = []
    previous_width = 0.0
    x = 0.0
    for label, _, controls in columns:
        width = (
            5.2
            if label == "measure"
            else (
                4.7
                if label.startswith("$")
                else (2.0 if label == "X" and controls else 3.8)
            )
        )
        x += (previous_width + width) / 2 + 1.05
        positions.append(x)
        previous_width = width
    end = x + previous_width / 2 + 1.4
    spans = _measurement_spans(columns)
    positions.append(end)

    lines = [
        r"\begin{tikzpicture}[x=1mm,y=-4.6mm,line width=.36pt,",
        r"gate/.style={draw,fill=white,minimum height=3.2mm,inner xsep=.65mm,inner ysep=.25mm},",
        r"doublewire/.style={double=white,double distance=.42mm},",
        r"every node/.style={font=\fontsize{8}{9}\selectfont}]",
    ]
    for wire in range(n_qubits):
        start = 0.0
        for step, stop in spans.get(wire, {}).items():
            split = positions[step]
            if start < split:
                lines.append(rf"\draw ({start:g},{wire}) -- ({split:g},{wire});")
            start = positions[stop]
            lines.append(
                rf"\draw[doublewire] ({split:g},{wire}) -- ({start:g},{wire});"
            )
        if start < end:
            lines.append(rf"\draw ({start:g},{wire}) -- ({end:g},{wire});")
    for step, (label, target, controls) in enumerate(columns):
        x = positions[step]
        lines.append(source_link(f"gate-{panel}-{offset + step}", x, target, 4, 3))
        for wire, bit, measurement in controls:
            classical = measurement is not None
            kind = "classical" if classical else "quantum" if bit == 0 else "gate"
            lines.append(
                source_link(f"{kind}-{panel}-{offset + step}", x, wire, 2.2, 2.2)
            )
            if measurement is not None:
                lines.append(
                    source_link(
                        f"classical-{panel}-{offset + step}",
                        x,
                        (wire + target) / 2,
                        2,
                        2.6,
                    )
                )
                left = (
                    positions[measurement - offset] + 2.8
                )  # Leave the measurement symbol independently clickable.
                if left < x and step < spans[wire][measurement - offset]:
                    lines.append(
                        source_link(
                            f"classical-{panel}-{offset + step}",
                            (left + x) / 2,
                            wire,
                            x - left,
                            1.6,
                        )
                    )
            style = "[doublewire]" if classical else ""
            lines.append(rf"\draw{style} ({x:g},{wire}) -- ({x:g},{target});")
        for wire, bit, _ in controls:
            fill = "black" if bit else "white"
            lines.append(
                rf"\filldraw[fill={fill}] ({x:g},{wire}) circle[radius=.43mm];"
            )
        if label == "X" and controls:
            lines.extend(
                [
                    rf"\filldraw[fill=white] ({x:g},{target}) circle[radius=1mm];",
                    rf"\draw ({x:g},{target}) ++(-1mm,0) -- ++(2mm,0);",
                    rf"\draw ({x:g},{target}) ++(0,-1mm) -- ++(0,2mm);",
                ]
            )
        elif label == "measure":
            lines.extend(
                [
                    rf"\node[gate,minimum width=4.6mm] (meter) at ({x:g},{target}) {{\phantom{{M}}}};",
                    r"\draw (meter.center) ++(-1.35mm,-.65mm) to[bend left=55] ++(2.7mm,0);",
                    r"\draw (meter.center) ++(-.25mm,-.8mm) -- ++(1.35mm,1.85mm);",
                ]
            )
        else:
            math_label = label if label.startswith("$") else f"${label}$"
            lines.append(rf"\node[gate] at ({x:g},{target}) {{{math_label}}};")
    for labels, x, anchor in ((inputs, -0.7, "east"), (outputs, end + 0.7, "west")):
        for wire, label in labels.items():
            if wire not in range(n_qubits):
                raise ValueError("Wire labels must reference existing wires.")
            if anchor == "east":
                lines.append(source_link(f"input-{panel}-{wire}", x - 2, wire, 4, 3))
            lines.append(
                rf"\node[anchor={anchor},inner sep=.4mm] at ({x:g},{wire}) {{{label}}};"
            )
    return "\n".join([*lines, r"\end{tikzpicture}", ""])
