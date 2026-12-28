# Share a statevector across matching feedback histories

```python
from flagquantum.dynamic import DynamicCircuit
from flagquantum.simulation.statevector.branch_sampling import sample_branches

c = DynamicCircuit(2).h(0).cx(0, 1).measure(0)
c.conditional("x", 1, classical_bit=0).reset(0)
result = sample_branches(c, shots=1024, seed=7)
print(result.populated_leaves, result.samples.sum().item())  # 2 0
```

A measurement partitions active shot indices. Each nonempty partition stores
one normalized state and its own classical register. A depth-first stack
reuses the common prefix. Final rows preserve shot order. Classical columns
use register indices and unwritten bits remain −1.

Use a bound batch-one noiseless local circuit with native gates and detached
angles. This sampler returns terminal samples and registers only. Keep using
the existing trajectory runner for per-shot states, noise or decoder callbacks.

Run `python -m examples.local.branch_sampling` from a checkout to compare two
depths and two shot budgets. The printed pending count measures queued state
vectors, excluding the active state, temporaries and outputs. Timings include
first-use costs. Independently drawn trajectories need not match row by row.
