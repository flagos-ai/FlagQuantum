# Repetition memory with a historical device calibration

Run from the repository root with PyTorch and Stim (`pip install 'stim>=1.16,<2'`).

```sh
OMP_NUM_THREADS=1 python -m examples.qec.device_sweep --save checkpoints > results.jsonl
```

The default sweep uses the included calibration subset and performs no network
access or device submission. The source is the [Pittsburgh properties file](https://raw.githubusercontent.com/Qiskit/qiskit-ibm-runtime/0.49.0/qiskit_ibm_runtime/fake_provider/backends/pittsburgh/props_pittsburgh.json)
from Qiskit IBM Runtime 0.49.0, dated 2026-04-17. See the [IBM snapshot documentation](https://quantum.cloud.ibm.com/docs/en/api/qiskit-ibm-runtime/fake-provider).
To verify the subset, save that source as props.json, then run

```sh
python -m examples.qec.extract_pittsburgh props.json > extracted.json
cmp extracted.json examples/qec/pittsburgh_chain.json
```

The extractor checks the pinned source SHA-256. For another linear chain,
supply a JSON file with the same fields using `--snapshot`. Custom provenance
is caller supplied. The report records the hash of the actual input fields.

## Schedule and assumptions

Data occupy physical wires 0, 2, 4 and, for distance five, 6, 8. Odd wires
are check ancillas. The model uses three rounds of Z memory. Two disjoint
layers perform the parity interactions. All check measurements share one
readout window per round. Final data readout also includes assignment errors.
The detector and logical annotations come from FlagQuantum's memory circuit.

* Each CX uses H, CZ, H with the target ancilla's SX error as an H proxy
  assuming ideal virtual Z rotations. CZ errors are treated as symmetric.
  Treating reported gate errors as average infidelities gives total nonidentity
  Pauli probabilities 3r/2 and 5r/4 for one and two qubits respectively.
  Uniform two-qubit depolarization includes faults on both wires.
* During ancilla readout, data idle for the longest check readout duration.
  Independent X and Y factors have probability (1-exp(-t/(2T1)))/2 each.
  The Z factor has probability (1-exp(-t/T2+t/(2T1)))/2. This Pauli twirl
  removes relaxation bias. Z memory alone cannot quantify phase protection.
  No additional thermal error is applied inside gate durations.
* Average readout assignment errors are symmetric. Reset is ideal. The model
  excludes leakage, coherent drift, detailed pulse timing and routing.
  Restricting this experiment to a connected chain avoids inventing direct
  couplings for a surface code.

## Paired comparison

Each distance has three conditions. The first uses only modeled device noise.
The independent control adds an X flip on each of local data wires 0 and 2
(physical 0 and 4) independently with probability 0.01 after each round.
The correlated stress case flips both together with probability 0.01.
These injections have equal per-wire marginals. Neither rate was measured
on Pittsburgh. They are explicitly simulated perturbations.

For all conditions, fixed matching and hybrid matching use the graph from
the calibration-only circuit. The neural model trains on circuit samples
from the condition being evaluated, including injected faults. It optimizes
logical binary cross entropy for 150 batches of 64. The hybrid applies the
[bounded weighting rule](HYBRID_MATCHING.md) without adding edges for bursts.
A candidate must improve on 2048 validation shots with a two-sided exact
paired p-value below 0.05/18. Each of the three seeds per condition has 8192
separate test shots shared across decoders. The raw graph prediction is a
diagnostic. Pooled test counts describe the experiment only.

## Replay a saved test set

Use a trusted checkpoint with this checkout, the same Stim version and the
same sampling batch size. Each JSON line corresponds to one zero-based cell.

```python
import torch
from flagquantum.qec import DetectorErrorModel
from flagquantum.qec.adapters.stim import compile_stim_sampler
from flagquantum.qec.decoders._ai.hybrid_matching import HybridMatching
from flagquantum.qec.decoders._ai.logical_graph import LogicalGraph
from flagquantum.qec.decoders._ai.predecoder import Predecoder
from flagquantum.runtime.hybrid_benchmark import _compare

state = torch.load("checkpoints/cell-00.pt", weights_only=True, map_location="cpu")
graph = LogicalGraph(Predecoder(DetectorErrorModel.from_stim_text(state["dem"])))
graph.load_state_dict(state["graph"])
matcher = HybridMatching(graph.eval())
report = state["report"]
with compile_stim_sampler(state["circuit"], seed=report["test_seed"]) as sampler:
    sample = sampler.sample(shots=report["test"]["shots"])
assert _compare(matcher, sample) == report["test"]
predictions = matcher.decode(sample.detectors, enabled=report["enabled"])
```
