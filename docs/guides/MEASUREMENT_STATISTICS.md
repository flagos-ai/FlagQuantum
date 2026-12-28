# Analytic measurement statistics

A Bell pair has a pure joint state and mixed individual qubits. Its two Z
readings agree, so their difference has zero variance even though either
reading has unit variance.

```python
import flagquantum as fq
from flagquantum.algorithms.statistics import mutual_info, purity, variance

pair = fq.Circuit(2, dtype="complex128").h(0).cx(0, 1)
print(round(variance(pair, fq.Z(0) - fq.Z(1)).item(), 6))  # 0.0
print(round(purity(pair, 0).item(), 6))                    # 0.5
print(round(mutual_info(pair, 0, 1, log_base=2).item(), 6)) # 2.0 bits
```

Each call runs the circuit once and returns a real tensor per batch. Pass
`options=` and `noise_model=` as for local execution. Finite shots are
unsupported. These algorithm helpers inherit the selected backend's native
measurement and differentiation limits. Mutual information defaults to nats
and requires disjoint selections. It requests three entropies together.
Purity stores a reduced matrix with 4^k entries for k selected qubits.
Variance forms all pairwise products of the Pauli terms before collecting
like terms. Cancellation can cause small roundoff near zero.
