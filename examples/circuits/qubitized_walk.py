"""Redraw Lee et al., arXiv:2011.03494v3, Fig. 1 at register level."""

import torch

import flagquantum as fq
from flagquantum.drawer.registers.register_tex import GateSymbol, RegisterLayout
from flagquantum.simulation.pauli import controlled_pauli

# One index qubit selects X or Z for the one-qubit Hamiltonian (X + Z)/2.
identity = torch.eye(2, dtype=torch.complex64)
x = torch.tensor([[0, 1], [1, 0]], dtype=identity.dtype)
z = torch.diag(torch.tensor([1, -1], dtype=identity.dtype))
# Run the primitive subcircuits on a complete basis to obtain their
# reusable matrices for the named operations in the paper's diagram.
prepare_circuit = fq.Circuit(1, bsz=2, inputs=identity).h(0)
prepare = prepare_circuit.state().T.contiguous()
select_circuit = fq.Circuit(2, bsz=4, inputs=torch.eye(4, dtype=identity.dtype))
select_circuit.x(0).cx(0, 1).x(0).cz(0, 1)
select = select_circuit.state().T.contiguous()
torch.testing.assert_close(select, torch.block_diag(x, z))
prepare_register = torch.kron(prepare, identity)
encoded = prepare_register.mH @ select @ prepare_register
torch.testing.assert_close(encoded[:2, :2], (x + z) / 2)

# Build W independently as a phase flip on |+> followed in matrix
# multiplication order by SELECT (SELECT acts first on a state).
plus_reflection = -x
walk = torch.kron(plus_reflection, identity) @ select
identity_register = torch.eye(4, dtype=identity.dtype)
basis = torch.eye(8, dtype=identity.dtype)
compact = fq.Circuit(3, bsz=8, inputs=basis).any(
    0, 1, 2, matrix=torch.block_diag(identity_register, walk), name="walk"
)
expanded = fq.Circuit(3, bsz=8, inputs=basis)
expanded.any(0, 1, 2, matrix=torch.block_diag(identity_register, select), name="select")
expanded.any(1, matrix=prepare.mH, name="prepare_dagger")
# Z on the outer control only when the index is zero.
name, matrix = controlled_pauli("0", "Z")
expanded.gate(name, (1, 0), matrix=matrix)
expanded.any(1, matrix=prepare, name="prepare")

# Figure 1 uses Z on the outer control for index zero, so its reflection
# is I - 2|+><+| = -X. The controlled phase must be kept in the comparison.
torch.testing.assert_close(compact.state(), expanded.state(), atol=1e-6, rtol=1e-6)

labels = {0: "", 1: r"$|\ell\rangle$", 2: r"$|\psi\rangle$"}
compact_layout = RegisterLayout(
    (8,),
    {"walk": GateSymbol(r"$\mathcal W$", (1,))},
    labels,
    buses=(1, 2),
    end=13,
)
expanded_layout = RegisterLayout(
    (34, 50, 61, 72),
    {
        "select": GateSymbol("SELECT", (1,)),
        "prepare_dagger": GateSymbol(r"PREPARE$^\dagger$"),
        "prepare": GateSymbol("PREPARE"),
    },
    labels,
    buses=(1, 2),
    origin=24,
    end=81,
)
figure = compact.draw(
    format="latex",
    layout=compact_layout,
    comparison=(expanded, expanded_layout),
    row_spacing=6,
)
figure.save_source("qubitized-walk.tex")
