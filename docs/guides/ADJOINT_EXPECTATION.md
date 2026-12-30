# Request an explicit adjoint gradient

```python
import torch
import flagquantum as fq
from flagquantum.algorithms.adjoint import adjoint_gradient

theta = fq.Parameter("theta")
c = fq.Circuit(2).ry(0, theta).cx(0, 1)
result = adjoint_gradient(c, torch.tensor([0.5]), fq.Z(1))
print(result.parameter_names, round(result.gradient.item(), 5))  # ('theta',) -0.47943
print(result.evidence["backward_status"])  # completed
```

Use one CPU statevector with the default initial state. Supply a vector matching
the circuit precision and the order of `c.parameter_names`. RX, RY, RZ and CX
are admitted. The observable may contain real weighted Z and ZZ terms plus a
constant. This separate algorithm entry requires a reversible sweep. It has
no fallback, shot sampling, noise or higher-order derivative mode.

The result holds the detached scalar value and its gradient. Read
`backward_rematerialized_gate_count` for recomputed gates and
`peak_backward_scratch_bytes` for temporary backward storage. This scratch
counter excludes the rest of the process. Checkpoint estimates are estimates.

## Choose the derivative through the root API

For the named circuit above, call `fq.gradient(c, torch.tensor([0.5]), fq.Z(1))`.
Read `result.method` and `result.evidence` to identify the completed sweep.
With `method="auto"`, unsupported gates or observables select autograd and
populate `fallback_reason`. Invalid input and execution failures propagate.
Use `method="adjoint"` to require the sweep, or `method="autograd"` to
differentiate a native expectation directly. Callable losses retain their
existing dispatch. This form accepts neither shots nor a noise model.
