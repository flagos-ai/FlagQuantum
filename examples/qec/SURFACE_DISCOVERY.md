# Hidden pair discovery with a bounded detector tensor train

Run from the repository root with PyTorch and Stim (`pip install 'stim>=1.16,<2'`).

```sh
OMP_NUM_THREADS=1 python -m torch.distributed.run --nnodes=1 --nproc-per-node=2 --master-addr=127.0.0.1 --master-port=29648 -m examples.qec.surface_discovery > results.jsonl
```

For a single CPU smoke run use `python -m examples.qec.surface_discovery --shots 4096`.
Use `--device cuda` on a supported CUDA host. Stim and model construction stay
on the host. The moment search, likelihood fit, tensor contractions and
statistics use the selected Torch device. FlagQuantum initializes the
process group and uses Gloo on CPU or NCCL on CUDA. Each rank sees the
same training and validation data. Only test shots are partitioned across
ranks. Changing world size changes the test streams. Keep the same Stim
version, world size, seeds and batch boundaries for replay.

## Scope

The default experiment is one round of distance-seven rotated surface
Z memory with 49 data and 48 check wires. It uses the synthetic Twin
[T1 and readout projection](TWIN_PREDECODER.md) at two microseconds.
It assumes perfect terminal data readout. This single round deliberately
limits the inference problem. The initial and terminal detector layers
contain the same check readout error. Their XOR cancels it, leaving 24
data parity checks from 48 detector bits. This reduction does not apply
unchanged to repeated noisy cycles. No real QPU, connectivity or timing
claims are made. The runtime also accepts a matching distance-five Twin.

The two test conditions are a simulated 2% joint X event on local wires
6 and 17 before the round and a control with no extra event. Location
and rate only enter circuit generation and reporting. The search compares
single and pair detector spin moments against calibrated expectations
for all 1176 possible wire pairs. The top score is a candidate even on
the control. Equivalent signatures are reported together. Only a unique
candidate can be enabled. This method assumes at most one extra pair.

The neural network assigns probabilities to neither, first, second and
both additional flips. Its 150 Adam iterations use the likelihood of
50000 unlabeled records. The four exported probabilities are sufficient
for inference. No hidden state or optimizer is needed to restore a policy.

## Tensor contraction and validation

At each detector the compiler incorporates independent mechanisms starting
there. It merges paths with equal future detector and logical parity.
A tensor bond carries the retained states across the cut. If the cap binds,
the compiler retains the largest marginal masses. The native tensor network
planner checks total retained probability independently. Per-record inference
contracts a batch along the chain. The reference needs peak bond 32 on this
layout. The candidate caps it at 24 and falls back to the reference for a
zero-mass record. Retained mass measures the calibration-only distribution.
A small discarded mass can still change rare logical decisions. Compilation
can remain exponential in the width of a cut. This benchmark also builds
the full reference for auditing and fallback.

The baseline maximizes logical probability under the calibrated independent
model. Both learned variants mix the same four hypotheses. Only the compressed
variant is eligible for automatic selection. It must improve on 50000
validation shots with exact two-sided paired p below 0.025, accounting for
the two conditions, and a unique candidate. Test results never select a model.
The uncompressed model is a diagnostic. The test budget is one million per
condition, with a distinct seed for each rank. A win fixes a baseline failure.
A loss adds one. The full and compressed comparisons share the same shots.

## Replay exported results

The following example uses the packaged results and matching Stim circuit
files from the two-rank run. Run it with the patched repository on PYTHONPATH.

```python
import json
from pathlib import Path
import torch
from flagquantum.qec.adapters.stim import compile_stim_sampler
from flagquantum.qec.decoders._ai.surface_pairs import SurfacePolicy

for line in Path("results.jsonl").read_text().splitlines():
    report = json.loads(line)
    policy = SurfacePolicy(report, device=torch.device("cpu"))
    circuit = Path(f"surface-{report['seed']}.stim").read_text()
    failures = 0
    for rank, seed in enumerate(report["test_seeds"]):
        size, remainder = divmod(report["shots"], report["world_size"])
        size += int(rank < remainder)
        with compile_stim_sampler(circuit, seed=seed) as sampler:
            for start in range(0, size, 16384):
                batch = sampler.sample(shots=min(16384, size - start))
                failures += int((policy.decode(batch.detectors) != batch.observables).sum())
    assert failures == report["selected_failures"]
```
