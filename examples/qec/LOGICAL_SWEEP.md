# Logical decoding benchmark

Use a CPU environment with PyTorch, the repository on PYTHONPATH and the
optional Stim dependency (`pip install 'stim>=1.16,<2'`). Run from the root.

```sh
OMP_NUM_THREADS=1 python -m examples.qec.logical_sweep --save checkpoints > results.jsonl
```

The default grid spans repetition and rotated surface codes at distances 3 and
5, three rounds, 1 and 2 microseconds per round and 25 and 150 optimizer
steps. The synthetic Twin projection follows [the predecoder example](TWIN_PREDECODER.md).
Longer rounds increase data relaxation only. The same check readout rates
apply across durations. To use an existing Twin, pass it and the correct code
layout to `flagquantum.runtime.logical_benchmark.compare_logical_decoders`.

Each row compares three predictions on identical stabilizer shots.

* Matching uses the repository's exact minimum-weight matching backend.
* Local uses the Phase 6 mechanism MLP at threshold 0.5 followed by matching.
* Graph uses five layers of neural belief propagation on the detector error
  model (DEM). Each layer learns a gain and damping factor. An output
  temperature calibrates the logical parity logit. Training minimizes binary
  cross entropy against the sampled logical observable. Inference only sees
  detector bits and the fixed DEM. The product of spin means approximates
  parity and can be inaccurate when mechanisms are conditionally correlated.

Both optimizers draw the same DEM samples in batches of 64. Budget pairs
share initial conditions, training prefixes, validation and test shots. They
are dependent observations. Each physical configuration uses a different
seed, so differences between configurations also include sampling noise.
The validation set contains 512 shots. A candidate must fix more errors
than it introduces with an exact two-sided paired p-value below 0.05 divided
by twice the grid size. Among qualifying candidates the lowest validation
error count wins. Otherwise the policy uses matching. A separate 1024-shot
test set reports raw paired outcomes and selected error rates. In each
comparison `hybrid_failures` denotes the named candidate's failures, including
the standalone graph. Test p-values are descriptive. Do not tune on them.

This is a single-process CPU study of one logical observable using synthetic
independent faults. It does not measure hardware performance. The reference
matching backend limits the number of defects per shot. More demanding
grids may raise an error. Avoid silently dropping hard shots.

## Replay a saved policy

Each JSON line corresponds to one zero-based cell checkpoint. Use a trusted
checkpoint with this version of the experimental code.

```python
import torch
from flagquantum.qec import DetectorErrorModel
from flagquantum.qec.decoders._ai.predecoder import Predecoder
from flagquantum.qec.decoders._ai.logical_graph import LogicalGraph
from flagquantum.runtime.logical_benchmark import LogicalExperiment

state = torch.load("checkpoints/cell-00.pt", weights_only=True, map_location="cpu")
local = Predecoder(DetectorErrorModel.from_stim_text(state["dem"]))
local.load_state_dict(state["local"])
graph = LogicalGraph(local)
graph.load_state_dict(state["graph"])
report = state["report"]
policy = LogicalExperiment(local.eval(), graph.eval(), report["selected"], report)
bits = local.sample(8, torch.Generator().manual_seed(8)).sample.detectors
print(policy.decode(bits), graph.decode(bits))
```
