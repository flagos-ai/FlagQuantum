# Compose circuit splits with native gate optimization

A stage receives a private static circuit and returns child circuits plus a
function reducing their tensor results. Here the difference between the Z
readings before and after a bit flip doubles the original expectation.

```python
import flagquantum as fq
from flagquantum.algorithms.transforms import optimize_gates, transform

def difference(circuit):
    flipped = circuit.copy().x(0)
    return (circuit, flipped), lambda values: values[0] - values[1]

source = fq.Circuit(1).h(0).h(0).ry(0, fq.Parameter("angle"))
batch = transform(source, optimize_gates, difference, difference)
jobs = batch.bind({"angle": 0.0})
results = [(i, fq.run(job, outputs=fq.expectation(fq.Z(0))).expectation())
           for i, job in enumerate(jobs)]
print(len(jobs), batch.combine(reversed(results)).item())  # 4 4.0
```

Inspect `batch.stage_counts` for gate counts and `batch.parameter_names` for
the names each leaf consumes. Bind the union of those names or execute
`batch.circuits` directly when no symbols remain. Label results with the
original indices within this batch. Missing, duplicate or unknown IDs fail
before reduction. Each stage receives its own circuit structure. Treat
shared tensors as read-only to preserve gradients. Static circuits and
tensor outputs only. This helper neither dispatches jobs nor selects devices.

For debugging, pass `capture=True` to `transform`. Inspect
`batch.snapshots[stage][child]` alongside `batch.stage_counts[stage][child]`.
Stage zero holds the input. Snapshots own circuit structure and share tensor
storage with the original, so treat parameter tensors as read-only. Capture
is off by default to avoid retaining every intermediate circuit.
