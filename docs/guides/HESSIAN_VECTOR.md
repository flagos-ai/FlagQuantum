# Apply a parameter-shift Hessian to a direction

```python
import flagquantum as fq
import torch
from flagquantum.gradients import parameter_shift_hvp

def build(p):
    return fq.Circuit(2).ry(0, p[0]).ry(1, p[1]).cx(0, 1)

def measure(c):
    return fq.run(c, outputs=fq.expectation(fq.Z(1))).expectation()

v = torch.tensor([1., 0.])
print(parameter_shift_hvp(build, torch.zeros(2), measure, v).round().tolist())
# [-1.0, 0.0]
```

The measured expectation is cos(a) cos(b). At the origin both diagonal
entries are −1 and mixed derivatives vanish. The zero component of v
skips the second column. This example needs seven shifted measurements
instead of fourteen, in addition to the circuit construction probes.

For a dense direction, the number of measurements is the same as for
`parameter_shift_hessian`, but only the product is stored. Each parameter
must enter one scalar gate angle directly. Use a linear expectation and
a direction matching the input shape. Arbitrary nonlinear classical losses
are outside the shift rule. The result is detached.
