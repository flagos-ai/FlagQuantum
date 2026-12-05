# Simulation namespace cutover

The user approved removing four forwarding modules and using the existing
numerical owners directly. The package-level exports in `flagquantum.simulation`
and the numerical and wire-format contracts keep their existing interfaces.
The [dynamics layout](../../../flagquantum/simulation/dynamics/README.md) groups
Lindblad, Rydberg, and Ising implementations in their own packages.

| Removed module | Defining module |
| --- | --- |
| `flagquantum.simulation.lindblad` | `flagquantum.simulation.dynamics.lindblad.evolution` |
| `flagquantum.simulation.lindblad_adjoint` | `flagquantum.simulation.dynamics.lindblad.adjoint` |
| `flagquantum.simulation.lindblad_request` | `flagquantum.simulation.dynamics.problem` |
| `flagquantum.simulation.matrix_free_hamiltonian` | `flagquantum.simulation.numerics.matrix_free.hamiltonian` |

Pickles written after the cutover use the defining module for each callable
and type. Earlier pickles that record any of the four removed modules require
the earlier FlagQuantum version or an explicit offline conversion. For
Lindblad plans, use the versioned plan dictionary or JSON to transfer data
between releases. The compatibility tests retain the original pickle fixtures
and exercise historical behavior with an explicit, test-only type remap.

The [relocation ledger](independent-structure-moves.json) still attributes
implementation and coverage to the original source identities. The
[cutover contract](../../../contracts/simulation-namespace-cutover.json) lists
the locators that the import and pickle tests enforce.
