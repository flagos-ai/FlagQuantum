# Apply readout correction before extrapolation

```python
import torch
import flagquantum as fq
from flagquantum.core.noise import NoiseModel, ReadoutError, ReadoutRule
from flagquantum.algorithms.error_mitigation.readout import plan_readout_mitigation
from flagquantum.algorithms.mitigation_transforms import correct_readout, fold_extrapolation
from flagquantum.algorithms.transforms import transform

rule = ReadoutRule((0,), ReadoutError(((0.9, 0.1), (0.2, 0.8))))
plan = plan_readout_mitigation(NoiseModel(readout_rules=[rule]), n_qubits=1)
batch = transform(fq.Circuit(1).x(0), fold_extrapolation([1, 2]), correct_readout(plan))
raw = torch.tensor([[0.27, 0.73], [0.41, 0.59]], dtype=torch.float64)
print(batch.stage_counts)  # ((1,), (1, 3), (1, 3))
print(batch.combine(enumerate(raw)).round().tolist())  # [0.0, 1.0]
```

This synthetic example starts with [0, 1], adds a flip probability of 0.1
per unit of realized length and then applies the readout matrix. The first
raw distribution has total variation error 0.27. Inverting the calibration
and extrapolating at actual scales 1 and 3 removes that linear error up to
roundoff. Two circuit settings cost four gates in total. Keep the calibration
source alongside `plan.identity`, `plan.condition_number` and
`plan.sampling_overhead`. The existing planner rejects singular calibrations.

Apply optimizations before folding. Running an inverse-cancellation pass
after folding can undo the intended noise amplification. Verify the executed
gate schedule independently. Actual noise need not scale linearly. Negative
quasi-probabilities and sampling uncertainty can survive correction.
