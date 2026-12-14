# Train and validate a Twin-calibrated predecoder

Run these commands from the repository root in a FlagQuantum environment with
PyTorch and the optional Stim dependency (`pip install 'stim>=1.16,<2'`).

```sh
python -m examples.qec.twin_predecoder --code repetition --steps 1000 --seed 2026 --save repetition.pt
python -m examples.qec.twin_predecoder --code surface --steps 1000 --seed 2026 --save surface.pt
python -m torch.distributed.run --nnodes=1 --nproc-per-node=2 --master-addr=127.0.0.1 --master-port=29648 -m examples.qec.twin_predecoder --distributed --steps 1000 --seed 2026 --shots 2049 --save ddp.pt
```

The example uses distance three, three rounds, a 2 microsecond round and a
synthetic Twin. Pass `--twin snapshot.json` to load a saved Twin instead.
Map the snapshot to the code's local wire order before use. Data come first,
then check ancillas at each check's declared wire. Repetition needs 5 wires
and the rotated surface code needs 17. Matching the width alone cannot
verify that the intended physical placement was chosen.

## What the experiment measures

This offline Z-memory proxy averages both population transition probabilities
of each data wire's thermal channel, giving an independent X probability
`(1 - exp(-round_seconds / T1_seconds)) / 2` per round. Each ancilla's
two off-diagonal readout probabilities are averaged. Check rates are reported
in Z then X matrix order. Missing check readout and correlated readout are
rejected. The experiment excludes gate channels, phase errors, terminal data
readout errors and correlations. It neither routes gates nor submits QPU jobs.

The neural network learns independent detector error model (DEM) mechanisms.
CPU Gloo synchronizes gradients across distinct training streams with 128
samples per rank per step. Doubling the rank count doubles the training
budget at fixed steps. Rank zero validates a single fixed threshold on 1024
fresh DEM samples and shares the result. The example uses 0.5 to exercise
corrections. The Python training function defaults to 0.9.

The policy enables neural correction only when validation wins exceed losses
and the exact two-sided paired test gives p < 0.05. Fix the threshold before
validation. Repeated tuning on this split invalidates that interpretation.
Separate stabilizer circuit shots compare minimum-weight matching and neural
correction followed by matching on identical inputs. A win fixes a matching
failure, a loss introduces one. The global test budget is split across ranks.
The report includes both raw candidates and the policy chosen on validation.
The test-set quality_gate is a separate diagnostic. Training loss alone does
not establish a reduction in logical errors.

## Replay the selected policy

Load a trusted checkpoint in the same checkout. The model implementation
uses the repository's private experimental predecoder API.

```python
import torch
from flagquantum.qec import DetectorErrorModel
from flagquantum.qec.decoders._ai.predecoder import Predecoder
from flagquantum.runtime.qec_workflow import QECWorkflowResult

state = torch.load("repetition.pt", map_location="cpu", weights_only=True)
dem = DetectorErrorModel.from_stim_text(state["dem"])
model = Predecoder(dem)
model.load_state_dict(state["model"])
result = QECWorkflowResult(model.eval(), dem, state["report"])
bits = model.sample(16, torch.Generator().manual_seed(7)).sample.detectors
print(result.decode(bits))
```
