# Estimate a Pauli sum with a fixed shot budget

```python
import flagquantum as fq
from flagquantum.algorithms.grouped_sampling import sample_groups

pair = fq.Circuit(2).h(0).cx(0, 1)
observable = fq.Z(0) - fq.Z(1) + (fq.X(0) @ fq.X(1))
for estimate in sample_groups(pair, observable, shots=[100, 1000], seed=7,
                              pilot_per_group=10):
    print(estimate.shots, estimate.mean, estimate.standard_error)
# 100 1.0 0.0
# 1000 1.0 0.0
```

The Bell pair gives identical Z values on each shot. Computing their difference
before estimating variance retains that correlation. The second group samples
both X values. Group means add and their independent squared errors add.

Each segment is a total budget across all groups. With zero pilot draws,
shots are split evenly. Otherwise each group spends the requested pilot
budget to estimate its standard deviation. Reserve two fresh samples per
group, then apportion the rest by those deviations. All-zero deviations
give an even split. Pilots are excluded from final means to avoid selection
bias and still count toward the budget. Inspect `production_shots` for the
actual split. Constant-only observables require no samples.

Use one bound local circuit and a real Pauli observable. Native Pauli
measurement width limits apply. Estimated errors can be zero for small
samples even with nonzero population variance.
