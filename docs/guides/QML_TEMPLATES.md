# Train a two-qubit entangling layer

Build the input circuit with the existing angular encoder and append trainable
rotations on an ordered subset. The same template module exposes the existing
amplitude encoder and hardware-efficient ansatz without changing their semantics.

```python
import flagquantum as fq
from flagquantum.algorithms.quantum_ml import templates as t

circuit = t.angular_encode([0.3, -0.4], qubits=[2, 0])
weights = t.initial_weights(2, 2, seed=7, style="strong")
t.append_entangling_layers(circuit, weights, [2, 0], style="strong")
loss = fq.run(circuit, outputs=fq.expectation(fq.Z(0))).expectation().sum()
loss.backward()
print(tuple(weights.grad.shape))  # (2, 2, 3)
```

Call `entangling_shape(layers, n_qubits, style=...)` to allocate your own
weights. Basic layers accept (layers, qubits), default to X rotations, and
use one forward CX on two qubits. Strong layers take three angles in Z-Y-Z
order and use both directions on two qubits. Neither emits a CX on one qubit.

For larger registers each control targets the qubit at the given forward
distance modulo the selected width. Basic defaults to distance one. Strong
cycles from one to width minus one. Set `distances` to override each layer.
Qubit order follows the supplied list, including noncontiguous subsets.

Use `amplitude_encode` to prepare the initial state from a nonzero vector.
Its padding and normalization precede state preparation. Use
`append_angular_encode` for repeated input rotations on an existing circuit.
The standalone `hardware_efficient_ansatz` retains its flat float32 parameter
convention and linear, circular or disabled entanglement.
