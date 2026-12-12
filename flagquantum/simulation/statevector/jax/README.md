# JAX statevector numerics

This package owns dependency-light JAX statevector mathematics. It does not
select devices, organize collectives, consume Runtime plans, or emit evidence.

- Start in `kernels.py` for shard initialization, gate updates, pair exchange,
  all-to-all assembly, and observable loss.
- Import the owning module directly; this package does not re-export a facade.
- `matrix_program.py` evolves supplied dense matrices and returns real/imaginary
  components for the Runtime-owned Torch/JAX VJP bridge. It chooses no devices
  or execution policies. Validate with
  `pytest tests/api_contract/test_simulation_routes.py -q`.
