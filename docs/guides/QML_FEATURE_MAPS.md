# Build batch feature maps and pool four features

```python
import torch
import flagquantum as fq
from flagquantum.algorithms.quantum_ml.feature_maps import iqp_embedding, data_reuploading
from flagquantum.algorithms.quantum_ml.convolution import quantum_convolution

x = torch.tensor([[0.1, 0.3], [0.2, -0.5]])
phase = iqp_embedding(x, qubits=[2, 0], pairs=[(0, 2)])
w = torch.full((2, 2, 2), 0.15, requires_grad=True)
c = data_reuploading(x, w)
fq.run(c, outputs=fq.expectation(fq.X(0))).expectation().sum().backward()
print(phase.bsz, tuple(w.grad.shape))  # 2 (2, 2, 2)
pooled = quantum_convolution(x.flatten(), torch.zeros(2, 3))
print(fq.run(pooled, outputs=fq.expectation(fq.Z(0))).expectation().numel())  # 1
```

IQP uses one RZ per feature and RZZ angles equal to pairwise products.
Specify physical qubit pairs or omit them for all pairs. Reuploading uses a
shared RZ and RY per feature and layer, followed by a CZ chain. Both builders
accept single rows or batches in float32 or float64.

Convolution takes one power-of-two length vector. Each level shares three
angles across disjoint pairs and retains their left members. The active
output is qubit zero. Idle qubits still count toward statevector memory.
Use unitary pooling for gradients. For local trajectories pass detached CPU
inputs, set `pooling="feedback"`, specify shots and read column zero of
`result.require_samples()`. This mode measures the discarded members and
uses their classical values to conditionally flip the retained members.
