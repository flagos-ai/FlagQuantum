# Statevector gates

All 38 named unitary gates have direct routes. The directories follow circuit wire count.

| Wires | Source | Gates |
| --- | --- | --- |
| 1 | [one_qubit/](one_qubit/) | I, X, Y, Z, H, S, SDG, T, TDG, SX, SXDG, RX, RY, RZ, Phase, U1, U2, U3 |
| 2 | [two_qubit/](two_qubit/) | CX, CY, CZ, CH, CSX, CSXDG, CRX, CRY, CRZ, CPhase, SWAP, iSWAP, iSWAPdg, DCX, ECR, RXX, RYY, RZZ |
| 3 | [three_qubit/](three_qubit/) | CCX, CSWAP |

The [gate table](../../catalog/statevector_gates.py) gives the exact module for each gate.
Each of the one- and two-qubit directories also provides a generic `matrix.py`.
RX, RY and RZ are in [one_qubit/rotations.py](one_qubit/rotations.py).
The kernel for ECR is in [two_qubit/ecr.py](two_qubit/ecr.py). CH, CSX and CSXDG share the [controlled-gate entry points](two_qubit/controlled.py).
