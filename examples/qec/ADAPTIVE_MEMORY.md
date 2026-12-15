# Adaptive precision for noisy surface memory

Run from the repository root using a CPU environment with PyTorch and
Stim (`pip install 'stim>=1.16,<2'`).

```sh
OMP_NUM_THREADS=1 python -m examples.qec.adaptive_memory > results.jsonl
```

To include the two original million-shot experiments, append
`--phase11 /path/to/phase11` before output redirection. Use the directory
containing the Phase 11 results.jsonl and the two saved Stim circuits.
The Phase 12 archive includes that directory. Use the original Stim version
and platform to reproduce the sampling stream. The replay checks circuit
hashes, shot totals, fixed-bond errors, full errors and changed decisions.

## Decision rule

Each nonnegative tensor train represents joint probabilities of a syndrome
and a logical class. Pruning paths only removes mass. For a record s, let
L0 and L1 be the retained masses, and T the unpruned probability of s after
summing both logical classes. A second, generally narrower train computes T
by removing logical labels from the fault signatures. Logical-only faults
integrate to one. An optional learned mixture shifts the same inputs in both
calculations and swaps logical labels only in the class calculation.

If twice the larger retained mass exceeds T, no assignment of the omitted
mass can change the winner. The implementation adds a float64 rounding
margin and sends ties, very small total mass and inconclusive records to
the unpruned class train. The bound applies to the specified detector model.
Floating point arithmetic is not interval certified. Exact ties in the full
train select class zero. The reference and marginal trains reject structural
truncation even when retained mass rounds to one.

Each batch returns the final predictions, a per-record refinement mask and
the raw coarse decisions. The decoder retains all three trains, so it trades
extra resident memory for fewer full contractions. The default reference
bond limit is 1024. Storage can still grow exponentially with cut width.

## Experiments

* The one-round study restores the Phase 11 learned candidates for the
  simulated X pair and the control. It uses the original bond cap of 24.
  This is a comparison of candidate computations. It does not override
  the previous validation decision to keep the independent baseline.
* The new studies run distance 5 for two and three rounds and distance 7
  for two rounds. They use a synthetic Twin with a two-microsecond period,
  independent round-boundary X faults, noisy ancilla measurements and ideal
  terminal readout. They do not inject or learn additional pairs. No device
  job is submitted. Each setting uses one independent 32768-shot seed.
* For repeated measurements, the decoder keeps each Z check's entire time
  history in reverse chronological order, including the terminal detector.
  A check measurement fault can affect adjacent rounds. X-check components
  are omitted only if no mechanism couples them to retained detectors or
  logical flips. A shared mechanism triggers an error.
* Timing covers the decoder calls and collection of predictions on identical
  deduplicated CPU batches of up to 2048 records. Four passes alternate
  execution order after warming both paths. Reports use median seconds.
  Compilation, sampling, deduplication and expanding predictions to shots
  are excluded. Counts always include repeated shots. The speed ratio is
  full time divided by adaptive time. Small contractions may run faster
  directly. These local observations are not end-to-end throughput claims.

## Replay one multi-round case

With the repository on PYTHONPATH, run from the extracted Phase 12 archive.

```python
import json
from pathlib import Path
from flagquantum.qec import DetectorErrorModel
from flagquantum.qec.adapters.stim import compile_stim_sampler
from flagquantum.qec.decoders._ai.adaptive_parity import AdaptiveParity

path = Path("circuits/d5-r3")
meta = json.loads(path.with_suffix(".json").read_text())
model = DetectorErrorModel.from_stim_text(path.with_suffix(".dem").read_text())
decoder = AdaptiveParity(model, bond=meta["bond"])
with compile_stim_sampler(path.with_suffix(".stim").read_text(), seed=meta["seed"]) as sampler:
    sample = sampler.sample(shots=meta["shots"])
records = sample.detectors[:, meta["detector_order"]]
errors = 0
for start in range(0, len(records), 2048):
    block = records[start:start+2048]
    predicted = decoder.decode(block).predictions
    assert (predicted == decoder.exact(block)).all()
    errors += int((predicted != sample.observables[start:start+2048, 0]).sum())
print(errors)
```
