"""Execute and redraw Lee et al., arXiv:2011.03494v3, Fig. 2."""

import torch

import flagquantum as fq
from flagquantum.drawer.registers.register_tex import GateSymbol, RegisterLayout
from flagquantum.simulation.pauli import controlled_pauli

# Wire order follows the paper, including the three workspace wires.
t0, t1, a, t2, b, t3, c, index, system = range(9)
eye = torch.eye(2, dtype=torch.complex64)
x = torch.tensor([[0, 1], [1, 0]], dtype=eye.dtype)
z = torch.diag(torch.tensor([1, -1], dtype=eye.dtype))
select = torch.block_diag(x, z)
reflection = -x  # PREPARE Z-on-zero PREPARE dagger, with PREPARE = H.
# Fig. 2 advances by SELECT after reflection, the adjoint of the Fig. 1 example.
walk = select @ torch.kron(reflection, eye)

# Test all data basis states for each supported time, with clean workspace.
inputs = torch.zeros((44, 512), dtype=eye.dtype)
expected = torch.zeros_like(inputs)
for time in range(11):
    offset = sum(
        ((time >> (3 - bit)) & 1) << (8 - wire)
        for bit, wire in enumerate((t0, t1, t2, t3))
    )
    rows = slice(4 * time, 4 * time + 4)
    inputs[rows, offset : offset + 4] = torch.eye(4, dtype=eye.dtype)
    expected[rows, offset : offset + 4] = torch.linalg.matrix_power(
        walk, 2 * time - 10
    ).T

program = fq.Circuit(9, bsz=len(inputs), inputs=inputs)


def toggle(first: int, second: int, target: int, *, second_bit: int) -> None:
    """Toggle target when the first control is one and the second matches."""
    name, matrix = controlled_pauli(f"1{second_bit}", "X")
    program.gate(name, (first, second, target), matrix=matrix)


def reflect(control: int) -> None:
    program.any(
        control, index, matrix=torch.block_diag(reflection, eye), name="reflect"
    )


def select_and_toggle(control: int, target: int) -> None:
    program.cx(control, target)
    program.any(index, system, matrix=select, name="select")


def leaf() -> None:
    toggle(b, t3, c, second_bit=0)
    reflect(c)
    select_and_toggle(b, c)
    reflect(c)
    toggle(b, t3, c, second_bit=1)


def subtree() -> None:
    toggle(a, t2, b, second_bit=0)
    leaf()
    select_and_toggle(a, b)
    leaf()
    toggle(a, t2, b, second_bit=1)


program.x(t0)
toggle(t0, t1, a, second_bit=0)
subtree()
select_and_toggle(t0, a)
subtree()
toggle(t0, t1, a, second_bit=1)
program.x(t0)
toggle(t0, t2, b, second_bit=0)
program.any(index, system, matrix=select, name="select")
leaf()
select_and_toggle(t0, b)
reflect(b)
toggle(t0, t2, b, second_bit=1)

torch.testing.assert_close(program.state(), expected, atol=1e-6, rtol=1e-6)

# SELECT can share a column with the preceding gate on the workspace.
columns = []
column = 0
for gate in program.to_ir().instructions:
    if gate.name != "select":
        column += 1
    columns.append(column * 4.5)

layout = RegisterLayout(
    columns,
    {
        "x": GateSymbol(r"$\oplus$"),
        "cx": GateSymbol(r"$\oplus$", (1,)),
        "reflect": GateSymbol("$R$", (0,)),
        "select": GateSymbol("SELECT", rotate=True),
    },
    {
        t0: "$t_0$",
        t1: "$t_1$",
        t2: "$t_2$",
        t3: "$t_3$",
        index: r"$\ell$",
        system: r"$|\psi\rangle$",
    },
    buses=(index, system),
    gap_before=(index, 3.0),
    workspace_pairs=("c10x", "c11x"),
)
figure = program.draw(format="latex", layout=layout)
figure.save_source("unary-iteration.tex")
