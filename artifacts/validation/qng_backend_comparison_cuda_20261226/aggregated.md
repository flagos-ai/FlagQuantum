| Workload | Method | Params | Steady metric (ms) | Cold first step (s) | 30-step total (s) | Time to target (s) | Final error | Metric parity max error |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4×1 | Triton (fused forward tangent) | 13 | 1.060 | 3.492 | 4.848 | — | 0.0355 | 7.5e-08 |
| 4×2 | Triton (fused forward tangent) | 26 | 1.119 | 5.864 | 7.824 | 6.418 | 1.45e-06 | 1.1e-07 |
| 6×1 | Triton (fused forward tangent) | 21 | 0.995 | 5.031 | 6.694 | — | 0.0502 | 1.5e-07 |
| 6×2 | Triton (fused forward tangent) | 42 | 1.541 | 8.948 | 11.850 | 9.689 | 0.00156 | 1.2e-07 |
| 8×1 | Triton (fused forward tangent) | 29 | 1.173 | 6.435 | 8.604 | — | 0.0614 | 2.5e-07 |
| 4×1 | JAX (jacfwd) | 13 | 1.081 | 3.297 | 4.804 | — | 0.0355 | 1e-07 |
| 4×2 | JAX (jacfwd) | 26 | 1.494 | 4.312 | 6.681 | 5.214 | 1.45e-06 | 1.9e-07 |
| 6×1 | JAX (jacfwd) | 21 | 1.587 | 3.355 | 5.265 | — | 0.0502 | 2.1e-07 |
| 6×2 | JAX (jacfwd) | 42 | 2.124 | 5.685 | 8.857 | 6.794 | 0.00156 | 2.1e-07 |
| 8×1 | JAX (jacfwd) | 29 | 1.941 | 4.308 | 6.894 | — | 0.0614 | 3e-07 |
| 4×1 | Torch (autograd Jacobian) | 13 | 63.189 | 0.468 | 3.670 | — | 0.0355 | 9.2e-08 |
| 4×2 | Torch (autograd Jacobian) | 26 | 138.510 | 0.542 | 6.683 | 1.669 | 1.6e-06 | 1.2e-07 |
| 6×1 | Torch (autograd Jacobian) | 21 | 319.093 | 0.711 | 12.177 | — | 0.0502 | 1.8e-07 |
| 6×2 | Torch (autograd Jacobian) | 42 | 630.487 | 1.036 | 23.644 | 5.844 | 0.00156 | 1.8e-07 |
| 8×1 | Torch (autograd Jacobian) | 29 | 1567.671 | 1.901 | 52.846 | — | 0.0614 | 2.8e-07 |
