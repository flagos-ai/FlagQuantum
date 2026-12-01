# Incoming #1084 increment cf608ef

This source inspection covers the single commit from
`ff8bfe54bf459a77a4562188e08aa204f76da60e` to
`cf608efe11ba6852538c6ca589929b837e7d4d48`. All three changed blobs were
downloaded through the GitHub Git API and independently verified against
their Git blob SHA-1. No incoming test execution is claimed.

The changed files are the full-degree Hubbard development document,
`flagquantum/compiler/registers/phase/generalized_qsp_component.py`, and
`tests/unit/test_controlled_hamiltonian_gqsp_source.py`. The new component pair
constructs the forward controlled stored graph using explicit child owners,
then derives its inverse by reversing typed component calls through explicit
forward/inverse child pairs. It rejects a bodyless root. It does not infer an
erasure implementation by reversing measurement/reset instructions.

New tests compare the complete small-fixture complex operator against the
source and its adjoint, retaining absolute phase. The degree-127 Hubbard test
checks both controlled source directions recursively, binds each retained
direction to 20 logical / 30 physical wires, and checks the original three-bit
QPE graph and primitive inventory using seven controlled evolutions plus
preparation and inverse QFT. It distinguishes the actual primitive inventory
from the source power-call model 1,2,4.

The incoming document explicitly leaves Q-0634 open: the large QPE graph lacks
a complete coherent channel certificate across its seven evolutions and QFT.
Structural binding and primitive counts do not certify the complete state or
repair the existing source clean-Free defect. Q-0631 large factories remain a
separate open parent. Preserve these boundaries during migration.

The increment adds no public Core opcode/export and does not restore any
independently retired internal path. Compiler register migration must carry
the new component owner and its tests as part of the full incoming union;
this inspection is not integrated G0 acceptance or evidence that #1084 is
ready to merge. The PR remains open and draft at this observation.
