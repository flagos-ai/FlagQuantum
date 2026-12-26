# QNG HVA: Triton high-performance path vs JAX jacfwd baseline (A800)

Date: 2026-12-26. Device: NVIDIA A800, `CUDA_VISIBLE_DEVICES=1` (GPU 0 was busy
with a separate benchmark). Dtype: complex64. HVA default:
`bond_resolved_phase` / `dimer_singlet`. Optimizer settings: `lr=0.03`,
`damping=1e-3`, `seed=260720`, block size = parameters per HVA layer.

Two QNG geometry implementations are compared:

- `triton_qng`: the existing fused Triton HVA forward-tangent kernel
  `heisenberg_hva_forward_tangents`; metric assembly and damped solve are Torch.
- `jax_qng`: a JAX baseline added to
  `benchmarks/qng_hva_time_to_accuracy.py`. It uses a jitted JAX state function
  and `jax.jacfwd` to obtain the full state Jacobian in one call, then builds the
  same Fubini-Study metric and solves the damped system. This is the JAX
  autodiff implementation, not repeated `fq.jvp` calls.

`geometry_seconds` covers state tangents/Jacobian, metric construction, block
mask and the damped linear solve. The first step includes JIT/kernel
compilation; the median after the first step is the steady-state reading.

## Results

### n=4, depth=2, 30 steps

| backend | time to 1e-5 | total wall | first geometry | median geometry after first |
| --- | ---: | ---: | ---: | ---: |
| triton_qng | 1.617 s | 2.596 s | 0.639 s | 1.427 ms |
| jax_qng | 7.375 s | 8.670 s | 5.857 s | 5.908 ms |

- Triton reaches 1e-5 ~4.56x faster; total wall ~3.34x faster.
- Steady-state geometry: Triton 1.427 ms vs JAX 5.908 ms, about 4.14x faster.
- Best relative errors: 4.18e-6 (Triton) and 4.32e-6 (JAX), same accuracy scale.

### n=6, depth=2, 20 steps

| backend | total wall | best relative error | first geometry | median geometry after first |
| --- | ---: | ---: | ---: | ---: |
| triton_qng | 10.621 s | 1.413e-3 | 8.459 s | 1.892 ms |
| jax_qng | 10.026 s | 1.400e-3 | 7.181 s | 6.377 ms |

- Neither backend reached 1e-5 in 20 steps; accuracy is comparable.
- Steady-state geometry: Triton 1.892 ms vs JAX 6.377 ms, about 3.37x faster.
- For this short run, the Triton first-call compile (8.459 s) is larger than
  JAX's compile (7.181 s), so total wall time is close and slightly favors JAX.
  The steady-state slope favors Triton.

## Reproduce

```bash
CUDA_VISIBLE_DEVICES=1 PYTHONPATH=.:benchmarks/src \
  python -m benchmarks.qng_hva_time_to_accuracy \
  --n-wires 4 --depth 2 --steps 30 \
  --backends triton_qng jax_qng \
  --output artifacts/validation/qng_hva_triton_vs_jax_20261226/n4_d2.json

CUDA_VISIBLE_DEVICES=1 PYTHONPATH=.:benchmarks/src \
  python -m benchmarks.qng_hva_time_to_accuracy \
  --n-wires 6 --depth 2 --steps 20 \
  --backends triton_qng jax_qng \
  --output artifacts/validation/qng_hva_triton_vs_jax_20261226/n6_d2.json
```

## Limits

Single A800 device, complex64, HVA only, short horizons, and `geometry_seconds`
includes the damped solve. These numbers are single-device development evidence,
not a scalability, general-ansatz or production performance claim.
