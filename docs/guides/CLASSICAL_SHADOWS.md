# Reuse a randomized measurement record

```python
import flagquantum as fq
from flagquantum.algorithms.classical_shadows import classical_shadow

pair = fq.Circuit(2).h(0).cx(0, 1)
record = classical_shadow(pair, [0, 1], shots=3000, seed=25)
for observable in [fq.X(0) @ fq.X(1), fq.Y(0) @ fq.Y(1), fq.Z(0)]:
    print(record.estimate(observable))
```

The first numbers estimate +1, −1 and 0 respectively. Each second number
is the standard error estimated from the same shots. All three estimates
reuse the same data without further circuit execution. Records contain the
selected qubit order, random bases (X=0, Y=1, Z=2) and measured bits.

Each Pauli factor contributes three times the measured sign when its basis
matches and zero otherwise. The full weighted observable is evaluated per
shot before calculating uncertainty. A weight-k word matches with probability
3^(-k). A small sample can miss all matches and report zero error, so check
coverage before relying on the estimate.

The helper accepts one bound static local circuit and up to eight selected
qubits. It runs once per distinct setting, so high-weight measurements may
be expensive. The record is stored on CPU. Seeded reproducibility applies
within the same execution environment.
