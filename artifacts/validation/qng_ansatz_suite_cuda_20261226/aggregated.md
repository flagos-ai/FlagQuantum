| Ansatz | params | Method | Steady metric ms | Cold first s | 10-step total s | Time to target s | Peak RSS MiB | Parity max |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| HVA-B 4×2 c64 | 26 | Torch (autograd Jacobian) | 757.143 | 2.211 | 11.208 | 5.724 | 1065 | 1.3e-07 |
| HVA-B 4×2 c64 | 26 | Triton (generic statevector JVP) | 1095.371 | 3.649 | 16.439 | 8.391 | 1138 | 1.3e-07 |
| HVA-B 4×2 c64 | 26 | JAX (jacfwd) | 1.469 | 4.467 | 5.467 | 5.087 | 3491 | 2e-07 |
| HVA-S 4×2 c64 | 12 | Torch (autograd Jacobian) | 546.009 | 1.992 | 8.443 | 4.894 | 1061 | 3.7e-07 |
| HVA-S 4×2 c64 | 12 | Triton (generic statevector JVP) | 380.347 | 2.909 | 7.598 | 5.050 | 1135 | 4.4e-07 |
| HVA-S 4×2 c64 | 12 | JAX (jacfwd) | 1.689 | 2.495 | 3.362 | 3.107 | 3339 | 5.6e-07 |
| HEA 4×2 c64 | 16 | Torch (autograd Jacobian) | 195.046 | 1.616 | 4.351 | — | 1012 | 8.4e-07 |
| HEA 4×2 c64 | 16 | Triton (generic statevector JVP) | 364.477 | 2.947 | 7.505 | — | 1047 | 8.4e-07 |
| HEA 4×2 c64 | 16 | JAX (jacfwd) | 1.323 | 4.043 | 4.978 | — | 3384 | 8.4e-07 |
| QAOA 4×2 c64 | 4 | Torch (autograd Jacobian) | 418.403 | 0.647 | 5.614 | — | 943 | 3.7e-05 |
| QAOA 4×2 c64 | 4 | Triton (generic statevector JVP) | 118.674 | 2.560 | 4.255 | — | 1123 | 3.5e-05 |
| QAOA 4×2 c64 | 4 | JAX (jacfwd) | 1.538 | 3.873 | 4.674 | — | 3334 | 3.6e-05 |
| UCCSD H2 c64 | 3 | Torch (autograd Jacobian) | 597.661 | 3.266 | 10.660 | 6.582 | 1092 | 9e-07 |
| UCCSD H2 c64 | 3 | Triton (generic statevector JVP) | 143.656 | 4.065 | 6.410 | 5.266 | 1163 | 5.4e-07 |
| UCCSD H2 c64 | 3 | JAX (jacfwd) | 1.296 | 7.380 | 8.516 | 8.139 | 3565 | 9e-07 |
| Random 4×3 c64 | 24 | Torch (autograd Jacobian) | 199.013 | 1.520 | 4.335 | — | 973 | 2.2e-07 |
| Random 4×3 c64 | 24 | Triton (generic statevector JVP) | 754.450 | 3.315 | 12.162 | — | 1049 | 1.6e-07 |
| Random 4×3 c64 | 24 | JAX (jacfwd) | 1.274 | 4.380 | 5.414 | — | 3438 | 2.2e-07 |
| HEA-ring 6×3 c64 | 36 | Torch (autograd Jacobian) | 1822.073 | 3.051 | 23.717 | — | 1016 | 8.3e-07 |
| HEA-ring 6×3 c64 | 36 | Triton (generic statevector JVP) | 1754.218 | 4.523 | 24.782 | — | 1055 | 7.7e-07 |
| HEA-ring 6×3 c64 | 36 | JAX (jacfwd) | 2.103 | 6.499 | 7.768 | — | 3591 | 8e-07 |
| HEA 6×4 c64 | 48 | Torch (autograd Jacobian) | 3579.471 | 4.699 | 44.958 | — | 1017 | 8.3e-07 |
| HEA 6×4 c64 | 48 | Triton (generic statevector JVP) | 3064.472 | 5.800 | 40.668 | — | 1055 | 8.3e-07 |
| HEA 6×4 c64 | 48 | JAX (jacfwd) | 3.403 | 5.933 | 7.329 | — | 3544 | 8.3e-07 |
| HEA 8×2 c64 | 32 | Torch (autograd Jacobian) | 7576.802 | 8.187 | 92.244 | — | 1014 | 8.3e-07 |
| HEA 8×2 c64 | 32 | Triton (generic statevector JVP) | 1371.097 | 4.127 | 20.286 | — | 1048 | 8.1e-07 |
| HEA 8×2 c64 | 32 | JAX (jacfwd) | 1.976 | 5.197 | 6.589 | — | 3481 | 7.2e-07 |
| HVA-B 4×2 c128 | 26 | Torch (autograd Jacobian) | 784.503 | 0.993 | 10.142 | 4.282 | 938 | 2.8e-12 |
| HVA-B 4×2 c128 | 26 | Triton (generic statevector JVP) | 1114.051 | 3.978 | 17.038 | 8.866 | 1123 | 2.8e-12 |
| HVA-B 4×2 c128 | 26 | JAX (jacfwd) | 1.386 | 3.921 | 4.860 | 4.611 | 3388 | 2.8e-12 |
| HEA 4×2 c128 | 16 | Torch (autograd Jacobian) | 198.900 | 0.497 | 2.895 | — | 1030 | 4e-07 |
| HEA 4×2 c128 | 16 | Triton (generic statevector JVP) | 365.266 | 3.258 | 7.506 | — | 1178 | 4e-07 |
| HEA 4×2 c128 | 16 | JAX (jacfwd) | 1.265 | 3.035 | 3.707 | — | 3385 | 4e-07 |
