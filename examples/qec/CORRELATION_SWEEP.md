# Learned joint faults and exact logical decoding

Run from the repository root in a CPU environment with PyTorch and Stim
(`pip install 'stim>=1.16,<2'`).

```sh
OMP_NUM_THREADS=1 python -m examples.qec.correlation_sweep --save checkpoints > results.jsonl
```

This uses the [device study](DEVICE_MEMORY.md) grid, snapshot, circuits,
sample sizes, seed streams and validation rule. No remote execution is
involved. The default is three rounds of repetition memory, distances 3 and
5. The injected fault locations are known in advance. The model estimates
their probabilities. It does not search for arbitrary hardware correlations.

## Training and inference

A small neural network maps the round index to probabilities of four
mutually exclusive extra faults on local data wires 0 and 2. Their order is
neither, only 0, only 2, both. A joint flip preserves the complete detector
signature. At distance five it toggles three detectors and cancels the two
logical flips. This is a hyperedge. At distance three it toggles two detectors.

Training samples 150 batches of 64 circuit shots and discards the logical
labels. It takes 150 full-histogram Adam steps, maximizing the likelihood of
the observed detector patterns after summing over 64 possible three-round
assignments and both logical classes. The earlier study used minibatch
updates. The sampling budget is identical, computational work differs.

The exact table tracks the probability of each detector pattern and logical
parity. Each independent reference mechanism shifts mass by its bitwise XOR
signature. Each additional round contributes a four-way mixture. This uses
float64 arithmetic with exponential storage and a hard limit of 16 detectors.
The tables answer logical queries only. They do not return physical fault
paths. Test candidates share every shot with the fixed matching decoder.

| Report key | Decision rule |
|---|---|
| fixed_map | Sum over all paths under the calibration-only reference |
| independent_map | Retain learned single-wire rates and remove their dependence |
| hypermatching | Select the most likely individual explanation including joint faults via max-product dynamic programming |
| learned_map | Sum all paths under the learned joint distribution and choose the more likely logical parity |
| oracle_map | Sum all paths under the exact simulated circuit distribution |

Only learned_map is eligible for selection. Before accessing the test set or
constructing the known-noise reference, require more validation wins than
losses and an exact two-sided paired p-value below 0.05/18. Other candidates
are diagnostics. Each candidate's hybrid_failures field counts its raw errors.
The selected policy defaults to minimum-weight matching when the gate fails.

Expected logical error rates integrate each lookup's wrong-class probability
over the entire simulated distribution. fixed_best_path uses the unmodified
max-product reference and resolves ties toward logical zero. The registry
matcher used for sampled comparisons may break ties differently. Oracle
predictions minimize expected logical error under the specified simulator.
Finite test counts can rank candidates differently. None of these comparisons
establishes an advantage on physical hardware or isolates a benefit from
neural networks over other joint probability estimators.

## Restore the selected policy

Use a trusted checkpoint from the same code version. The lookup can be
reconstructed from network parameters and the calibration-only DEM.

```python
import torch
from flagquantum.qec import DetectorErrorModel
from flagquantum.qec.adapters.stim import compile_stim_sampler
from flagquantum.qec.decoders._ai.correlated_memory import (
    JointFaultModel, base_table, decisions, extend,
)
from flagquantum.runtime.correlation_benchmark import CorrelationResult

state = torch.load("checkpoints/cell-09.pt", weights_only=True, map_location="cpu")
model = JointFaultModel()
model.load_state_dict(state["model"])
base = base_table(DetectorErrorModel.from_stim_text(state["dem"]))
lookup = decisions(extend(base, model.eval()().detach()))
report = state["report"]
policy = CorrelationResult(model, state["dem"], state["circuit"], lookup,
                           report["enabled"], report)
with compile_stim_sampler(state["circuit"], seed=report["test_seed"]) as sampler:
    batch = sampler.sample(shots=report["test"]["learned_map"]["shots"])
assert int((policy.decode(batch.detectors) != batch.observables).sum()) == report["selected_failures"]
```
