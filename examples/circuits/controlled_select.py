"""Execute both forms of controlled SELECT in Lee et al., arXiv:2011.03494v3, Fig. 13."""

import torch

import flagquantum as fq
from flagquantum.algorithms.primitives.multiplexers import SelectedMajoranaFermion
from flagquantum.drawer.registers.register_tex import GateSymbol, RegisterLayout

control, sign, p, q, spin, *system = range(9)
dtype = torch.complex64

inputs = torch.eye(512, dtype=dtype)
expanded = fq.Circuit(9, bsz=len(inputs), inputs=inputs)
# Figure 13 applies the Y string first, then the sign and phase, then the X string.
expanded.append(
    SelectedMajoranaFermion.make_on(
        selection=(p, spin),
        target=system,
        control=(control,),
        target_gate="Y",
    )
)
expanded.s(control)
expanded.z(sign)
expanded.append(
    SelectedMajoranaFermion.make_on(
        selection=(q, spin),
        target=system,
        control=(control,),
        target_gate="X",
    )
)

# Independently evaluate the phase and bit flips on every computational basis input.
expected = torch.zeros((512, 512), dtype=dtype)
for basis in range(512):
    if basis < 256:
        expected[basis, basis] = (-1) ** ((basis >> 7) & 1)
        continue
    spin_value = (basis >> 4) & 1
    first = 2 * ((basis >> 6) & 1) + spin_value
    second = 2 * ((basis >> 5) & 1) + spin_value
    phase = -((-1) ** (((basis >> 7) & 1) + ((basis >> (3 - first)) & 1)))
    phase *= (-1) ** ((basis & 15) >> (4 - first)).bit_count()
    after_y = basis ^ (1 << (3 - first))
    phase *= (-1) ** ((after_y & 15) >> (4 - second)).bit_count()
    expected[basis, after_y ^ (1 << (3 - second))] = phase

# Circuit matrices store output amplitudes by column.
compact = fq.Circuit(9, bsz=len(inputs), inputs=inputs)
compact.any(
    control, sign, p, q, spin, *system, matrix=expected.T.contiguous(), name="select"
)

compact_states = compact.state()
torch.testing.assert_close(compact_states, expected)
torch.testing.assert_close(expanded.state(), compact_states)

labels = {
    control: "control",
    sign: r"$\theta$",
    p: "$p$",
    q: "$q$",
    spin: r"$\sigma$",
    system[0]: r"$|\psi\rangle$",
}
bus_labels = {p: r"$\log N-1$", q: r"$\log N-1$", system[0]: "$N$"}
compact_layout = RegisterLayout(
    columns=(13.5,),
    symbols={
        "select": GateSymbol(
            "SELECT",
            (1,),
            ports=(
                r"$\mathrm{In}_\theta$",
                r"$\mathrm{In}_p$",
                r"$\mathrm{In}_q$",
                r"$\mathrm{In}_\sigma$",
            ),
        ),
    },
    labels=labels,
    buses=(p, q, system[0]),
    bus_labels=bus_labels,
    grouped_qubits=(tuple(system),),
    end=18.5,
)
expanded_layout = RegisterLayout(
    columns=(38, 44, 44, 50),
    symbols={
        ("selected_majorana_fermion", "Y"): GateSymbol(
            r"$\vec Z Y_{p,\sigma}$",
            (1,),
            ports=(r"$\mathrm{In}_p$", r"$\mathrm{In}_\sigma$"),
        ),
        "s": GateSymbol("$S$"),
        "z": GateSymbol("$Z$"),
        ("selected_majorana_fermion", "X"): GateSymbol(
            r"$\vec Z X_{q,\sigma}$",
            (1,),
            ports=(r"$\mathrm{In}_q$", r"$\mathrm{In}_\sigma$"),
        ),
    },
    labels=dict.fromkeys(labels, ""),
    buses=(p, q, system[0]),
    bus_labels=bus_labels,
    grouped_qubits=(tuple(system),),
    origin=25.5,
    end=58,
)
figure = compact.draw(
    format="latex", layout=compact_layout, comparison=(expanded, expanded_layout)
)
figure.save_source("controlled-select.tex")
