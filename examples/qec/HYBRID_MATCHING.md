# Confidence-weighted matching on a synthetic Twin

Run from the repository root with PyTorch and Stim (`pip install 'stim>=1.16,<2'`).

```sh
OMP_NUM_THREADS=1 python -m examples.qec.hybrid_sweep --save checkpoints > results.jsonl
```

The command uses three seed blocks (101, 401, 701). Each block covers
repetition codes at distances 3 and 5, followed by rotated surface codes at
distances 3 and 5. Use `--index 3` to replay the fourth cell while retaining
the full grid's validation correction. Within a block, each cell uses four
consecutive seed values for initialization, training, validation and testing.

The memory circuit runs three rounds of two microseconds. The
[Twin projection](TWIN_PREDECODER.md) covers independent data relaxation
and symmetric check readout. This single-process CPU study excludes
gate noise, correlated faults, hardware execution and latency claims.
Call `flagquantum.runtime.hybrid_benchmark.evaluate_hybrid` with an existing
Twin to repeat the comparison on a compatible calibration.

## Interpreting the experiment

Each cell trains the Phase 7 graph for 150 steps of 64 DEM samples on logical
binary cross entropy. The model exposes its intermediate edge log odds.
The matching step is discrete and is outside gradient training.
Given a prior cost w and the model's log odds L of no fault, use

```text
confidence = abs(tanh(L / 2))
cost = w + 0.5 * confidence * (clip(L, 0, 2*w) - w)
```

This bounded heuristic keeps every cost in [0.5w, 1.5w]. It does not
guarantee calibrated probabilities. Both matchers use the same graph,
including parallel edges carrying different logical labels. A virtual
boundary terminates paths. Detector components disconnected after excluding
that boundary have independent pairing problems. The implementation solves
each component exactly, combines observable flips by XOR and verifies the
odd-degree detector set for every distinct syndrome. The 20-defect limit
still applies inside each component. Any violation fails the run.

Validation compares the hybrid candidate with fixed matching on 1536 shared
circuit shots. A win fixes a baseline failure and a loss introduces one.
Neural weights are enabled only for more wins than losses and a two-sided
paired binomial p-value below 0.05 divided by the number of planned cells.
The policy is frozen before drawing 4096 independent test shots per cell.
The raw graph prediction is a diagnostic. Only the validated policy is used
by `HybridExperiment.decode`. Group totals pool the three seeds and describe
this experiment. They do not select a model or demonstrate generalization.

## Restore a checkpoint

Use trusted checkpoints with this checkout. Each JSON line corresponds to
one zero-based cell in a complete sweep.

```python
import torch
from flagquantum.qec import DetectorErrorModel
from flagquantum.qec.decoders._ai.hybrid_matching import HybridMatching
from flagquantum.qec.decoders._ai.logical_graph import LogicalGraph
from flagquantum.qec.decoders._ai.predecoder import Predecoder
from flagquantum.runtime.hybrid_benchmark import HybridExperiment

state = torch.load("checkpoints/cell-00.pt", weights_only=True, map_location="cpu")
source = Predecoder(DetectorErrorModel.from_stim_text(state["dem"]))
graph = LogicalGraph(source)
graph.load_state_dict(state["graph"])
report = state["report"]
policy = HybridExperiment(HybridMatching(graph.eval()), report["enabled"], report)
bits = source.sample(16, torch.Generator().manual_seed(8)).sample.detectors
print(policy.decode(bits))
```
