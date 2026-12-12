# Repeated reset numerical owner

The stationary reset-cycle density evolution implementation belongs to
`flagquantum.simulation.density_matrix.repeated_reset`. The density-matrix
executor imports it locally from its own package. The old
`flagquantum/simulation/repeated_reset.py` implementation is removed without
a forwarding module.

Only import destinations change: CircuitIR and Instruction still resolve from
Core IR, and Circuit still resolves from the existing public circuit module.
All non-import syntax, reset-channel admission checks, metadata bounds, Kraus
construction, matrix powers and numerical assertions are preserved.

Publication-worktree validation: all 45 cases in the complete
`test_synthesis_native_reset.py`, `test_synthesis_qmod_thermal_reset.py` and
`test_density_matrix_execution_capability.py` files passed with zero skips in
11.49 seconds. This includes comparison with uncompressed density evolution.
This result does not certify remote CI or the entire architecture migration.
