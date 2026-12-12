# Copyright 2023 Google LLC
# SPDX-License-Identifier: Apache-2.0
# Adapted from Qualtran v0.7.0 musical-score records and Bloq per-port glyph protocol.
# https://github.com/quantumlib/Qualtran/blob/bcb17bb25360ed68ce3bc084645db3e929799389/qualtran/drawing/musical_score.py

"""Translate register layout into musical-score presentation records and JSON."""

from __future__ import annotations

import json
from collections.abc import Callable, Collection
from graphlib import TopologicalSorter
from typing import Literal, TypedDict

from typing_extensions import NotRequired

from flagquantum.core.types.registers import Register, RegisterSide
from flagquantum.drawer.registers.register_score import (
    RegisterScore,
    RegisterStep,
    _ordered_register_dependencies,
    _register_groups,
)

SymbolClass = Literal[
    "Text", "TextBox", "RarrowTextBox", "LarrowTextBox", "Circle", "ModPlus"
]
PortSide = Literal["LEFT", "RIGHT", "THRU"]
WireSymbolSupplier = Callable[
    [RegisterStep, str | None, PortSide | None],
    tuple[SymbolClass, dict[str, str | int | bool]],
]
RegisterWireSymbolSupplier = Callable[
    [RegisterStep, Register | None, tuple[int, ...] | None],
    tuple[SymbolClass, dict[str, str | int | bool]],
]


class ScorePort(TypedDict):
    symb_cls: SymbolClass
    symb_attributes: dict[str, str | int | bool]
    ident: str
    y: int
    seq_x: int
    topo_gen: int


class ScoreHorizontalLine(TypedDict):
    y: int
    seq_x_start: int
    seq_x_end: int
    flavor: str


class ScoreLabel(TypedDict):
    text: str
    fontsize: NotRequired[int]


class ScoreVerticalLine(TypedDict):
    x: int
    top_y: int
    bottom_y: int
    label: ScoreLabel


class MusicalScoreData(TypedDict):
    max_x: int
    max_y: int
    soqs: list[ScorePort]
    hlines: list[ScoreHorizontalLine]
    vlines: list[ScoreVerticalLine]


def adjoint_qubit_symbol(
    symbol: SymbolClass, attributes: dict[str, str | int | bool]
) -> tuple[SymbolClass, dict[str, str | int | bool]]:
    """Return the locked-source adjoint glyph with caller-owned attributes.

    Text and round boxes toggle a trailing dagger. The source removes all
    leading/trailing daggers when the text ends in a dagger. Directional boxes
    exchange arrow direction while retaining their text. Other glyphs retain
    their presentation. Invalid text attributes raise TypeError.

    Examples:
        >>> adjoint_qubit_symbol("TextBox", {"text": "S"})
        ('TextBox', {'text': 'S†'})
    """
    result = dict(attributes)
    if symbol in {"Text", "TextBox"}:
        text = result["text"]
        if not isinstance(text, str):
            raise TypeError("text wire symbols require string text")
        result["text"] = text.strip("†") if text.endswith("†") else text + "†"
    if symbol == "RarrowTextBox":
        return "LarrowTextBox", result
    if symbol == "LarrowTextBox":
        return "RarrowTextBox", result
    return symbol, result


def _port_symbol(
    step: RegisterStep, register: str, side: PortSide, *, text: str | None = None
) -> tuple[SymbolClass, dict[str, str | int | bool]]:
    if step.gate == "and" and step.control_values is not None:
        if side == "THRU":
            return "Circle", {
                "filled": bool(step.control_values[step.inputs.index(register)])
            }
        return ("LarrowTextBox" if side == "RIGHT" else "RarrowTextBox"), {"text": "∧"}
    if step.gate in {"cx", "ccx"} and side == "THRU" and len(step.inputs) in {2, 3}:
        if register != step.inputs[-1]:
            return "Circle", {"filled": True}
        return "ModPlus", {}
    if step.gate == "x" and side == "THRU":
        return "ModPlus", {}
    if step.name == "qreg.control_h" and (register,) == step.inputs[:1]:
        return "Circle", {"filled": True}
    label = register if text is None else text
    if side == "LEFT":
        text = (
            "free"
            if step.gate == "free_register" or step.name == "qreg.release"
            else label
        )
        return "RarrowTextBox", {"text": text}
    if side == "RIGHT":
        text = (
            "alloc"
            if step.gate == "allocate_register" or step.name == "qreg.local"
            else label
        )
        return "LarrowTextBox", {"text": text}
    return "TextBox", {"text": label}


def _symbol_port_order(
    score: RegisterScore,
) -> dict[int, tuple[tuple[str, ...], tuple[str, ...]]]:
    """Recover source adjacency groups from existing register dependencies.

    Connections are encountered at their consumer in original call order.
    Incoming and outgoing traversal groups connections by neighboring call,
    retaining encounter order inside each group. The input and output boundaries
    use -1 and -2 respectively.
    """
    incoming: dict[int, dict[int, list[str]]] = {}
    outgoing: dict[int, dict[int, list[str]]] = {}
    producers: dict[str, int] = {
        line.register: -1 for line in score.lines if line.start == -1
    }
    for column in sorted(score.columns, key=lambda col: col.ordinal):
        destination = column.ordinal
        for key in column.step.inputs:
            origin = producers[key]
            incoming.setdefault(destination, {}).setdefault(origin, []).append(key)
            outgoing.setdefault(origin, {}).setdefault(destination, []).append(key)
        for key in column.step.outputs:
            producers[key] = destination
    final_keys = score.output_order or tuple(
        line.register for line in score.lines if line.end == len(score.columns)
    )
    for key in final_keys:
        origin = producers[key]
        outgoing.setdefault(origin, {}).setdefault(-2, []).append(key)
        incoming.setdefault(-2, {}).setdefault(origin, []).append(key)
    dependencies = {
        column.ordinal: tuple(incoming.get(column.ordinal, {}))
        for column in sorted(score.columns, key=lambda col: col.ordinal)
    }
    graph = _ordered_register_dependencies(
        dependencies, tuple(producers[key] for key in final_keys)
    )
    return {
        node: (
            tuple(key for group in incoming.get(node, {}).values() for key in group),
            tuple(key for group in outgoing.get(node, {}).values() for key in group),
        )
        for node in TopologicalSorter(graph).static_order()
    }


def register_score_data(
    score: RegisterScore,
    *,
    classical: Collection[str] = (),
    qubit_symbol: WireSymbolSupplier | None = None,
    register_qubit_symbol: RegisterWireSymbolSupplier | None = None,
) -> MusicalScoreData:
    """Create source-compatible glyph records with one symbol per through port.

    Lines retain their owned storage flavor. The optional classical set marks
    additional named lines when projecting a mixed register graph into the score.
    An explicit qubit_symbol callback supplies port glyphs and the connector label
    (register=None, side=None), analogous to the source per-component protocol.
    It receives display identities only and cannot alter geometry or execution.
    Connector symbols use Text with text and fontsize, or TextBox with text.

    Alternatively, register_qubit_symbol receives Core register metadata and
    the row-major element index, including () for scalars. Connector arguments
    are both None. Input then output adjacency groups follow the source cadence,
    including the discarded second THRU symbol. Native identities still own
    port keys. Layouts without metadata synthesize scalar opaque registers.
    The two callback forms are mutually exclusive. Grouped metadata is checked
    before callbacks run. Records follow connection-seeded topological order,
    including boundary nodes, preserving source overdraw semantics.
    Without a callback, declared register names and row-major indices label
    ports. Component titles longer than ten characters use eight plus "..".
    Plain layouts without declarations retain their display-identity labels.
    """
    if qubit_symbol is not None and register_qubit_symbol is not None:
        raise ValueError("Choose one wire symbol callback form")
    classical_names = set(classical)
    unknown = classical_names - {line.register for line in score.lines}
    if unknown:
        raise ValueError(f"Unknown classical register identities: {sorted(unknown)!r}")
    widths = {line.register: line.width for line in score.lines}
    metadata = (
        tuple(
            (
                _register_groups(
                    column.step.inputs,
                    column.step.input_registers,
                    widths,
                    column.step.outputs,
                    side=RegisterSide.LEFT,
                ),
                _register_groups(
                    column.step.outputs,
                    column.step.output_registers,
                    widths,
                    column.step.inputs,
                    side=RegisterSide.RIGHT,
                ),
            )
            for column in score.columns
        )
        if register_qubit_symbol is not None or qubit_symbol is None
        else ()
    )
    symbol_order = _symbol_port_order(score)
    output_column = len(score.columns)
    ports: list[ScorePort] = []
    hlines: list[ScoreHorizontalLine] = []
    connectors: list[ScoreVerticalLine] = []
    for line in score.lines:
        is_classical = (
            line.register in classical_names or line.flavor == "HLineFlavor.CLASSICAL"
        )
        kind = "CLASSICAL" if is_classical else "QUANTUM"
        hlines.append(
            {
                "y": line.lane,
                "seq_x_start": line.start,
                "seq_x_end": line.end,
                "flavor": f"HLineFlavor.{kind}",
            }
        )
        if is_classical:
            dtype = "CBit()" if line.width == 1 else f"CUInt({line.width})"
        else:
            dtype = "QBit()" if line.width == 1 else f"QAny({line.width})"
        for visible, side, x, generation in (
            (line.start == -1, "l", -1, 0),
            (line.end == output_column, "r", output_column, score.output_generation),
        ):
            if visible:
                ports.append(
                    {
                        "symb_cls": "Text",
                        "symb_attributes": {
                            "text": f"{line.register}/{dtype}",
                            "fontsize": 8,
                        },
                        "ident": f"dang,{line.register},{side},()",
                        "y": line.lane,
                        "seq_x": x,
                        "topo_gen": generation,
                    }
                )

    for column_index, column in enumerate(score.columns):
        step = column.step
        typed_symbols: dict[str, tuple[SymbolClass, dict[str, str | int | bool]]] = {}
        if register_qubit_symbol is not None:
            for groups, keys_in_order in zip(
                metadata[column_index], symbol_order[column.ordinal], strict=True
            ):
                contexts = {
                    key: (declaration, index)
                    for declaration, keys in groups
                    for key, index in zip(keys, declaration.all_idxs(), strict=True)
                }
                for key in keys_in_order:
                    declaration, index = contexts[key]
                    glyph_record = register_qubit_symbol(step, declaration, index)
                    typed_symbols.setdefault(key, glyph_record)
        default_labels = (
            {
                key: declaration.name
                + (f"[{', '.join(map(str, index))}]" if index else "")
                for groups in metadata[column_index]
                for declaration, keys in groups
                for key, index in zip(keys, declaration.all_idxs(), strict=True)
            }
            if qubit_symbol is None
            and register_qubit_symbol is None
            and (step.input_registers or step.output_registers)
            else {}
        )
        registers = dict.fromkeys((*step.inputs, *step.outputs))
        for register, lane in zip(registers, column.lanes, strict=True):
            side_of_port: PortSide
            if register in step.inputs:
                side_of_port = "THRU" if register in step.outputs else "LEFT"
            else:
                side_of_port = "RIGHT"
            if register_qubit_symbol is not None:
                glyph, attributes = typed_symbols[register]
            else:
                glyph, attributes = (
                    _port_symbol(
                        step, register, side_of_port, text=default_labels.get(register)
                    )
                    if qubit_symbol is None
                    else qubit_symbol(step, register, side_of_port)
                )
            ports.append(
                {
                    "symb_cls": glyph,
                    "symb_attributes": attributes,
                    "ident": f"{column.ordinal},{register},Side.{side_of_port},()",
                    "y": lane,
                    "seq_x": column.sequence,
                    "topo_gen": column.generation,
                }
            )
        if column.lanes:
            title = (
                ""
                if step.gate
                in {"cx", "ccx", "and", "allocate_register", "free_register"}
                or step.name in {"qreg.local", "qreg.release"}
                else (
                    "X"
                    if step.gate == "x"
                    else step.gate or step.name.removeprefix("qreg.")
                )
            )
            if (
                step.gate is None
                and (step.input_registers or step.output_registers)
                and len(title) > 10
            ):
                title = title[:8] + ".."
            label: ScoreLabel = {"text": title, "fontsize": 10}
            label_supplier = (
                register_qubit_symbol
                if register_qubit_symbol is not None
                else qubit_symbol
            )
            if label_supplier is not None:
                symbol, attributes = label_supplier(step, None, None)
                if (
                    symbol == "TextBox"
                    and set(attributes) == {"text"}
                    and isinstance(attributes["text"], str)
                ):
                    label = {"text": attributes["text"]}
                elif (
                    symbol == "Text"
                    and isinstance(attributes.get("text"), str)
                    and type(attributes.get("fontsize")) is int
                ):
                    label = {
                        "text": str(attributes["text"]),
                        "fontsize": int(attributes["fontsize"]),
                    }
                else:
                    raise ValueError(
                        "connector wire symbols require Text with text and fontsize or TextBox with text"
                    )
            connectors.append(
                {
                    "x": column.sequence,
                    "top_y": max(column.lanes),
                    "bottom_y": min(column.lanes),
                    "label": label,
                }
            )

    # Paint every node in source traversal order, including dangling nodes.
    records = {port["ident"]: port for port in ports}
    columns = {column.ordinal: column for column in score.columns}
    identities: list[str] = []
    for node, (inputs, outputs) in symbol_order.items():
        if node == -1:
            identities.extend(f"dang,{key},l,()" for key in outputs)
        elif node == -2:
            identities.extend(f"dang,{key},r,()" for key in inputs)
        else:
            step = columns[node].step
            for key in dict.fromkeys((*inputs, *outputs)):
                side = (
                    ("THRU" if key in step.outputs else "LEFT")
                    if key in step.inputs
                    else "RIGHT"
                )
                identities.append(f"{node},{key},Side.{side},()")
    return {
        "max_x": max(
            output_column - 1, max((line.end for line in score.lines), default=0)
        ),
        "max_y": max((line.lane for line in score.lines), default=0),
        "soqs": [records[identity] for identity in identities],
        "hlines": hlines,
        "vlines": connectors,
    }


def export_register_score_json(data: MusicalScoreData) -> str:
    """Serialize musical-score records using the upstream JSON field names."""
    return json.dumps(data, ensure_ascii=False, indent=2) + "\n"
