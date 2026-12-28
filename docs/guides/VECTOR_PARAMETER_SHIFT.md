# Differentiate several measurements with parameter shifts

The two rotations below share a parameter. Shifting each gate angle separately
and weighting the two derivatives by 2 and −1 recovers the derivative of a
single Y rotation. One execution returns both probabilities.

```python
import torch
import flagquantum as fq
from flagquantum.algorithms.parameter_shift import shift_jacobian

x = fq.Parameter("x")
c = fq.Circuit(1, dtype="complex128").ry(0, 2*x).ry(0, -x)

def probabilities(job):
    return fq.run(job, outputs=fq.probabilities()).probabilities.detach()

point = torch.tensor([torch.pi/2], dtype=torch.float64)
jac = shift_jacobian(c, point, probabilities)
print(jac.flatten().round(decimals=6).tolist())  # [-0.5, 0.5]
```

Supply one scalar per name in `c.parameter_names` order. The last Jacobian
axis indexes those names. Use `shift_vjp(c, point, probabilities, cotangents)`
for output weights matching the probability shape or `shift_jvp` with a
direction matching the point. VJP contracts before summing, JVP currently
forms the Jacobian.

Use real expectations or probabilities with fixed shape. Apply nonlinear
losses outside this evaluator. The static template must use differentiable
scalar expressions with declared gate shift rules. Classical expressions use
PyTorch differentiation, while the execution itself can return detached
tensors. These helpers expose first derivatives only. Calls scale with the
sum of rule lengths over gate occurrences, including repeated names.
