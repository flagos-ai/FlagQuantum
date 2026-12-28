# Select feedback trajectories or defer measurements

```python
import flagquantum as fq
from flagquantum.dynamic import DynamicCircuit
from flagquantum.algorithms.dynamic_measurements import postselect, defer_measurements

c = DynamicCircuit(2).h(0).measure(0, classical_bit=2)
c.conditional("x", 1, classical_bit=2)
result = fq.run(c, options=fq.ExecutionOptions(shots=128, seed=7))
selected = postselect(result, {2: 1})
print(selected.probabilities().tolist())  # [1.0, 1.0]
static, records = defer_measurements(c)
print(records)  # {2: 2}
print(round(fq.run(static, outputs=fq.expectation(fq.Z(1))).expectation().item(), 6))  # 0.0
```

Selection filters final classical registers, retaining aligned samples without
replenishment. A reset of the source qubit does not erase a stored bit.
Inspect `accepted` and `total_shots` before estimating conditional probabilities.
Zero matches yield empty tensors and an explicit error on probability access.

Deferral allocates one extra qubit per measurement. It preserves joint
computational probabilities for noiseless circuits starting in the default
state with distinct register writes and X feedback controlled by one or two
bits in a single conjunction, or RX, RY and RZ controlled by one bit. Measure only the original qubits for unconditional
expectations. Gradients through the static circuit apply to these unconditional
quantities. Sampling with postselection has no gradient here. Reset, overwritten
bits, XOR, disjunctions and other conditional gates are unsupported for deferral.

## Differentiate a conditional distribution

```python
import torch
from flagquantum.dynamic import DynamicCircuit
from flagquantum.algorithms.dynamic_measurements import conditional_probabilities

theta = torch.tensor(0.4, requires_grad=True)
feedback = DynamicCircuit(2).h(0).measure(0)
feedback.conditional("ry", 1, classical_bit=0, params={"theta": theta})
p, accepted = conditional_probabilities(feedback, {0: 1})
p[:, 3].sum().backward()
print(round(accepted.item(), 5), round(theta.grad.item(), 5))  # 0.5 0.19471
```

The normalized basis distribution follows the original qubit order.
The acceptance probability stays in the graph. Zero acceptance in any
batch row raises an error. Very small probabilities amplify rounding error.
This exact simulation has exponential storage cost and does not estimate
gradients from the finite-shot records returned by `postselect`.
