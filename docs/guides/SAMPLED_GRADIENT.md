# Train with a fixed measurement budget

Each row below contains a shifted circuit and its parameter coefficient.
For a single RY the two coefficients are +½ and −½. This example minimizes
the Z expectation with a fresh budget at each step.

```python
import math
import torch
import flagquantum as fq
from flagquantum.algorithms.sampled_gradient import plan_sampled_jacobian

theta = 0.8
for step in range(8):
    jobs = [(fq.Circuit(1).ry(0, theta + s * math.pi / 2), torch.tensor([s / 2]))
            for s in (1, -1)]
    plan = plan_sampled_jacobian(jobs, [fq.Z(0)], shots=1000)
    estimate = plan.evaluate(seed=10 * step)
    theta -= 0.4 * estimate.value.item()
print(plan.executions, plan.shots, math.cos(theta) < -0.9)  # 2 1000 True
```

Plan before dispatch. The total budget covers both signs, all outputs and
all basis groups. Each group needs two samples. Inspect `plan.budgets`
for shift-by-output allocations, and `estimate.records` for per-group draws.
Each output uses separate draws. Entries of the Jacobian can be correlated
when they use the same jobs. The reported standard errors are marginal,
not a covariance matrix. The result is CPU float64 in output-by-parameter
order. Apply nonlinear classical loss derivatives after this calculation.
