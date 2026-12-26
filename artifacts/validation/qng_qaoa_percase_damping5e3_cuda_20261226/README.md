# QAOA per-case damping 5e-3 rerun

This is the per-case `damping` override verification for QAOA. The worker
pops the case-level `damping: 0.005` from the case JSON and runs `run_case` with
a manifest copy at damping 5e-3; the main fair protocol still has global
damping 1e-3. All 3 seeds × 3 methods completed with parity passing (9/9).

The merged fair comparison replacing the old 2-seed QAOA row is in
`artifacts/validation/qng_jax_fulljit_fair_qaoa_merged_cuda_20261226/`.
