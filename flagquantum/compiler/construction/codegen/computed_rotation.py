"""Lower a verified fixed-point score and its single read-only rotation."""

from flagquantum.compiler.construction.composition import inverted_instruction
from flagquantum.compiler.construction.semantics.rotation_table import gray_steps
from flagquantum.compiler.construction.verification.profile import _fail
from flagquantum.compiler.frontends.structured.model import Operation
from flagquantum.core.controlled import _clean_mcx_instructions
from flagquantum.core.ir.circuit import Instruction


def _materialize(
    scores: tuple[int, ...],
    angles: tuple[float, ...],
    inputs: tuple[int, ...],
    start: int,
    capacity: int,
    op: Operation,
) -> tuple[list[Instruction], tuple[int, ...], tuple[float, ...], int]:
    # Drop constant score bits. A sparse wide score can instead use a dense
    # reversible label for each reachable value (at most 256 distinct inputs).
    varying = 0
    for score in scores:
        varying |= score ^ scores[0]
    bits = [i for i in range(varying.bit_length()) if varying & (1 << i)]
    if len(bits) > len(inputs):
        labels = {value: i for i, value in enumerate(sorted(set(scores)))}
        codes = [labels[value] for value in scores]
        width = (len(labels) - 1).bit_length()
    else:
        codes = [
            sum(((s >> bit) & 1) << i for i, bit in enumerate(bits)) for s in scores
        ]
        width = len(bits)
    selector = tuple(range(start, start + width))
    table = [0.0] * (1 << width)
    for code, angle in zip(codes, angles, strict=True):
        table[code] = angle

    # Boolean Möbius transform, all output bits in parallel. Each set bit
    # contributes one XOR monomial to a score qubit initialized to zero.
    for i in range(len(inputs)):
        mask = 1 << i
        for index in range(len(codes)):
            if index & mask:
                codes[index] ^= codes[index ^ mask]
    gates: list[Instruction] = []
    work = width
    for mask, coefficient in enumerate(codes):
        if not coefficient:
            continue
        controls = tuple(w for i, w in enumerate(inputs) if mask & (1 << i))
        extra = max(0, len(controls) - 2)
        work = max(work, width + extra)
        if start + work > capacity:
            _fail(
                "lowering.workspace", "computed score exceeds construction capacity", op
            )
        scratch = tuple(range(start + width, start + width + extra))
        for i, wire in enumerate(selector):
            if coefficient & (1 << i):
                if controls:
                    gates.extend(_clean_mcx_instructions(controls, wire, scratch))
                else:
                    gates.append(Instruction("x", (wire,)))
    return gates, selector, tuple(table), work


def computed_rotation(
    op: Operation, ports: tuple[int, ...], start: int, capacity: int, materialize: bool
) -> tuple[tuple[Instruction, ...], int]:
    selector, target = ports[:-1], ports[-1]
    axis = op.attributes["axis"]
    angles = op.attributes["angles"]
    compute: list[Instruction] = []
    work = 0
    if materialize:
        compute, selector, angles, work = _materialize(
            op.attributes["scores"], angles, selector, start, capacity, op
        )
    else:
        for bit in reversed(range(len(selector))):
            mask = 1 << bit
            if all(angle == angles[index ^ mask] for index, angle in enumerate(angles)):
                selector = (*selector[:bit], *selector[bit + 1 :])
                angles = tuple(
                    angle for index, angle in enumerate(angles) if not index & mask
                )
    gates: list[Instruction] = []
    if not selector:
        gates.append(
            Instruction("r" + axis.lower(), (target,), params={"theta": angles[0]})
        )
    else:
        if axis == "X":
            gates.append(Instruction("h", (target,)))
        for angle, bit in gray_steps(angles):
            gates.append(
                Instruction(
                    "ry" if axis == "Y" else "rz", (target,), params={"theta": angle}
                )
            )
            gates.append(Instruction("cx", (selector[bit], target)))
        if axis == "X":
            gates.append(Instruction("h", (target,)))
    if op.attributes.get("inverse"):
        gates = [inverted_instruction(gate) for gate in reversed(gates)]
    # X, CX and CCX are self-inverse. The table only reads the score.
    return (*compute, *gates, *reversed(compute)), work
