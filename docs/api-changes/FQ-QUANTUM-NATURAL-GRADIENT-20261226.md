# A forward-mode quantum natural-gradient step

On 2026-12-26 the human owner asked for a usable quantum natural-gradient (QNG)
path built on `fq.jvp`. This adds a pure-state, statevector-only QNG step in the
algorithms optimization namespace. It does not add a root export and does not
change the Stable Core export list.

## Contract

| Entry point | Result |
| --- | --- |
| `flagquantum.algorithms.optimization.quantum_natural_gradient` | `QuantumNaturalGradientResult` |
| `QuantumNaturalGradientResult.metric` | Fubini-Study metric `Q`, same convention as `fq.gradients.metric_tensor` (`QFIM = 4 Q`) |
| `QuantumNaturalGradientResult.direction` | `(Q + damping I) direction = gradient`, or block-diagonal Q when `block_size` is set |

- `quantum_natural_gradient(circuit_builder, parameters, gradient, *, options=None, damping=1e-3, block_size=None)`.
- `parameters` and `gradient` are real tensors with the same shape. The gradient
  is supplied by the caller; the function does not compute it and does not
  mutate `parameters`.
- The metric is assembled from one `fq.jvp` per flattened parameter. Complex
  states are differentiated through `torch.view_as_real` because `fq.jvp`'s
  public contract requires a real-valued program output. The N JVPs avoid the
  `1 + 2P` state evaluations of the central-difference metric tensor.
- The returned metric, direction, and gradient are detached. This is a
  one-step calculation; stateful optimizer integration and checkpointing are
  outside this change.
- Only one pure state is accepted. Density-matrix states require the mixed-state
  quantum Fisher information (symmetric logarithmic derivative), which this
  entry point refuses. Batched, MPS, tensor-network, and stabilizer results are
  not reinterpreted as a single statevector.
- `damping` must be finite and non-negative; `block_size`, when given, must be
  a positive integer and zeros the metric entries outside each diagonal block.

## Export surface

`quantum_natural_gradient` and `QuantumNaturalGradientResult` are re-exported by
`flagquantum.algorithms` and `flagquantum.algorithms.optimization`. They are not
added to `fq.__all__` or the root namespace; the root Stable Core manifest is
unchanged. This follows the placement used by the existing metric tensor and
keeps this increment out of the protected root surface.

## Example

```python
import torch
import flagquantum as fq
from flagquantum.algorithms.optimization import quantum_natural_gradient

def ansatz(theta):
    return fq.Circuit(1, dtype=torch.complex128).ry(0, theta[0])

theta = torch.tensor([0.3], dtype=torch.float64)
gradient = torch.tensor([0.2], dtype=torch.float64)
step = quantum_natural_gradient(ansatz, theta, gradient, damping=1e-3)
theta = theta - 0.1 * step.direction
```

## Verification

`tests/unit/test_quantum_natural_gradient.py` checks that the JVP metric equals
`fq.gradients.metric_tensor` on the same point, that the direction solves the
damped system with and without `block_size`, that a simple energy decreases,
that a density-matrix result is refused, and that inputs/settings fail closed.
The optional JAX backend is compared with the PyTorch reference.

Limitations: pure state only, one unbatched state, no second-order derivative
through the QNG step, no automatic `torch.optim.Optimizer` wrapper, and no
mixed-state quantum Fisher information.

The matched Torch/Triton/JAX QNG comparison on A800 (five HVA workloads,
three seeds, three geometry routes, 30 updates; figure and tables) is recorded
in `artifacts/validation/qng_backend_comparison_cuda_20261226/README.md`. It
reports steady metric construction, cold-start and fixed-budget timings,
time-to-target, speedup and accuracy with independent parity checks.

An opt-in stateful productization of the fused Triton + CUDA-graph path is
`QNG`; see `FQ-QNG-TRITON-PLAN-20261226.md`.

A multi-ansatz follow-up (HVA bond/shared parity, hardware-efficient, QAOA
MaxCut, UCCSD H2, random circuit, larger/depth-3-4 and complex128 cases) is in
`artifacts/validation/qng_ansatz_suite_cuda_20261226/README.md`, with the same
metric notions plus process-RSS memory. That suite uses the generic Triton
statevector JVP route, not the HVA fused kernel, and records two strict
direction-parity exclusions at one ill-conditioned QAOA seed.
