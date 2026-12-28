# Verify a backend before moving training

From a checkout run each route in its own process. The JAX extra is optional.

```bash
python -m examples.training.backend_gradient_check --backend torch --device cpu
python -m examples.training.backend_gradient_check --backend jax --device cpu
```

Each JSON report includes engine, device, versions, precision, raw wall times,
outputs and both derivatives. RY(a), CX and RY(b) give the second qubit a Z
expectation of cos(a) cos(b). The derivative reference is computed directly
from this expression. Every repetition checks both components and the forward
value. The script refuses an unexpected runtime engine or device.

| Route | Local evidence for this example |
| --- | --- |
| Torch CPU, complex64 | Forward and reverse verified |
| JAX CPU, complex64 | Forward and reverse verified with JAX 0.10.2 |
| Torch or JAX CUDA | Unverified here |
| Triton CUDA | Unverified here |
| FlagOS and multi-rank | Outside this single-device example |

On a compatible CUDA installation, repeat with `--device cuda` and the desired
backend. Use `--repeats 10` to retain more observations. A fresh process
separates the first call from warmup and subsequent iterations. First-call
time includes any compilation and setup after imports. It does not isolate
compilation. The timed region includes building the circuit, execution, reverse
differentiation and reading the output on the host. This tiny two-qubit
example checks correctness. Do not extrapolate its timings to larger workloads.
