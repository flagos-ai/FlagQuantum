# Execute timed plans and sample logical errors

[Encoded surgery](ENCODED_SURGERY.md) · [Previous](ENCODED_SURGERY_PLANNING.md) · [Next](ENCODED_SURGERY_SAMPLING.md)

## Execute a timed plan

Use the experimental VM with a compact plan or pass its absolute event
iterator as the second argument. The VM compares each incoming record
with the validated expansion and rejects missing, extra and changed events.

```python
import flagquantum as fq
from flagquantum.experimental.qec import (
    compile_surgery_execution,
    optimize_surgery_resources,
    run_surgery_vm,
)

c = fq.Circuit(1).h(0).t(0).tdg(0).h(0)
design = optimize_surgery_resources(
    c, distances=(3,), physical_error=0,
    physical_qubit_budget=100000, error_budget=0.1,
)
plan = compile_surgery_execution(c, design)
result = run_surgery_vm(plan, shots=64, seed=42, trace=True)
assert result["probabilities"]["0"] > 0.999999
```

The default statevector mode requires Stim and PyMatching. It starts in
the all-zero state and supports up to ten logical wires and a total of
2**21 amplitudes across shots. Each H, CX or resource injection uses an
independent encoded reference experiment. Stim produces detectors round by
round. The matching decoder commits a prefix of a full window and flushes
at the gate boundary. For zero simulation noise, the decoder still uses a
0.001 noise model to assign weights for injected faults. The noise argument
is independent of the error assumptions used to select the plan.

Actual logical faults affect the simulated state and resource readout.
Decoder predictions update a separate Pauli frame. Each trajectory uses
its own corrected readout to enable the conditional S and Z operations.
The reported probabilities average final Born probabilities after frame
correction, with wire zero on the left. They do not measure state fidelity.
Transfer, idle time, feedback waits, reference boundaries and supplied
resource states are ideal. The VM does not simulate continuous syndrome
history across gates or certify hardware timing.

Pass a JSON array through `--faults` or supply `faults` in Python.
For example, `[{"gate": 0, "register": "H.rotate", "round": 0, "site": 0,
"pauli": "Z"}]` inserts a Z after the first round on the first control
data site. Gate numbers refer to lowered operations. Sites and rounds
start at zero within each register. Use `{"gate": 1, "register": "A.raw",
"flip": true}` to invert a T readout. Faults affect all active trajectories
at that address. Skipped branches keep their reserved cycles.

For wide plans, replay the controller from the repository root.

```sh
python -m examples.qec.surgery_vm --plan ising.json.gz \
  --events ising.jsonl.gz --mode control --shots 8 --seed 930 --output replay.json
```

Control mode tracks locations, samples ideal equatorial resource outcomes
and propagates frames. It accepts readout flips only and returns no quantum
output distribution. Event counts refer to compact records. Transfer steps,
syndrome rounds and feedback counts sum over active shots. The injected
Pauli count records executed fault addresses before shot expansion. Use
`trace=True` to record feedback readiness and branch counts, plus detector
statistics per active syndrome instruction in statevector mode.

### Continuous syndrome extraction on serial plans

Use `mode="continuous"` to keep a joint encoded register and a sliding
matching decoder across H and CX gates, frame instructions, transfers
and storage. Compile with `parallelism=(1,)` for the joint serial register.
Overlapping plans select the parallel executor described below.
The statevector size limits above still apply.
The example CLI accepts `--mode continuous` with the same compressed inputs.

```python
import flagquantum as fq
from flagquantum.experimental.qec import (
    compile_surgery_execution,
    optimize_surgery_resources,
    run_surgery_vm,
)

c = fq.Circuit(2).h(1).h(1)
choice = optimize_surgery_resources(
    c, distances=(3,), parallelism=(1,), physical_error=0,
    physical_qubit_budget=100000, error_budget=0.1,
)
plan = compile_surgery_execution(c, choice)
r = run_surgery_vm(
    plan, mode="continuous", trace=True, window=5, commit=2,
    faults=[{"cycle": 2, "wire": 1, "site": 0, "pauli": "Z"}],
)
assert r["counts"]["probes"] == 1
assert r["syndrome_trace"][0]["detections"] == 0
assert r["syndrome_trace"][1]["detections"] > 0
assert r["probabilities"]["00"] > 0.999999
```

Here the fault follows the last extraction round of the first H. The
second H sees its syndrome using the history retained from the first H.
Absolute addresses use zero-based cycle, logical wire and patch-local
data site. They also work during feedback latency, idle periods and
movement. A fault on a data wire applies to every trajectory, including
shots that skip a conditional operation. Gate-local faults still apply
only to active trajectories.

Each data patch undergoes extraction every scheduled cycle, including
spectators during surgery and factory stalls. A transfer step takes d
rounds and adds an independent single-qubit depolarizing channel of
strength 0.8 times the noise parameter on each moved site. This is the
marginal of a two-qubit depolarizing SWAP fault with the vacated half
discarded. Spatial correlations and coupler-specific calibration are
outside this model.

The decoder flushes at destructive resource readout and program end.
A fresh encoded reference experiment starts after each such boundary,
carrying forward the logical trajectory and Pauli frame. A skipped Y
injection stores the data until the matching branch boundary. Resource
inputs and reference boundaries remain ideal. The simulator constructs
the detector graph for each segment in memory before streaming its
observations. Long segments can be expensive.

With tracing enabled, `probe` groups intervals sharing a decoder. The
last interval includes final parity checks in `detections` and reports
their contribution in `boundary_detections`. The sum of interval duration
times active shots equals `extraction_shot_cycles`, which must equal
the plan cycle count times shots. Concurrent checks on several patches
count once per trajectory and cycle.

#### Serial comparison

Each row uses the same serial schedule in both modes, distance 3, 1000
trajectories, noise 0.001, window 9 and commit 3. The circuits come from
`examples.qec.surgery_benchmark._cases`. The table reports mean target
output probability. All three noiseless cases reached 1 within numerical
precision. Sampling streams differ because the two modes group operations
differently.

| Circuit | Target | Seed | Cycles | Independent gates | Continuous |
| --- | --- | ---: | ---: | ---: | ---: |
| Bernstein-Vazirani | 1010 | 931 | 104 | 99.20% | 93.90% |
| Grover | 11 | 933 | 100 | 98.70% | 95.00% |
| Phase estimation | 011 | 935 | 639 | 87.65% | 67.20% |

This comparison changes both the noise exposure and the decoding
boundaries. It cannot isolate the effect of an individual noise source.

### Parallel syndrome extraction and decoding

Use `mode="parallel"` for a fixed decoding model across schedules.
The VM also chooses this executor for `mode="continuous"` when the
validated schedule has more than one operation in flight. The design
parameter `parallelism` bounds concurrent gate reservations. The VM
parameter `workers` bounds host decoder threads from 1 to 10 and
defaults to 4. The CLI accepts `--mode parallel --workers 4`.

```python
import flagquantum as fq
from flagquantum.experimental.qec import (
    compile_surgery_execution,
    optimize_surgery_resources,
    run_surgery_vm,
)

c = fq.Circuit(4).x(1).x(3).cx(1, 0).cx(3, 2).cx(0, 2)
choice = optimize_surgery_resources(
    c, distances=(3,), parallelism=(4,), physical_error=0,
    physical_qubit_budget=100000, error_budget=0.1,
)
plan = compile_surgery_execution(c, choice)
r = run_surgery_vm(plan, mode="parallel", workers=4, trace=True, shots=32)
assert r["peak_parallel"] == 2
assert r["counts"]["wire_shot_cycles"] == 4 * 32 * plan["cycles"]
assert r["probabilities"]["1101"] > 0.999999
```

Both initial CX reservations cover cycles [1, 34). The final CX uses
outputs from both and covers [34, 79). The 32 shots cover 2528 global
shot cycles and 10112 data-wire shot cycles, including idle wires.

A data wire maintains its history through single-wire operations and
storage. At CX entry, both histories close. A joint two-wire decoder
covers outbound movement, surgery and return. The wires then resume
independent histories. Resource readout closes only the affected history.
Logical states and Pauli frames survive these boundaries. Physical
syndromes restart from ideal encoded references. The model omits
correlated noise between independent lanes and does not measure physical
decoder latency. The ten-wire and total amplitude limits still apply.

Each worker receives a local detector history and a deterministic seed.
The dispatcher applies corrections in dependency order and keeps readout
randomness independent of worker completion order. In the trace, `wires`
identifies the data wires covered by a probe, `start` is inclusive and
`end` is exclusive. For each wire at each cycle, the sum of active shots
over all covering records equals the shot count. Movement and feedback
durations can overlap, so their sums can exceed the global cycle count.

#### Schedule comparison using the parallel executor

The same three circuits use distance 3, 1000 shots, window 9, commit 3
and noise 0.001. Supply and routing use the resource optimizer defaults
with physical error set to zero for scheduling. The parallelism options
are (1,) and (4,). Both columns use independent wire histories and joint
CX channels. The table reports scheduled cycles and mean target output
probabilities. Changing the schedule can change the sampled error paths.

| Circuit | Serial cycles | Parallel cycles | Serial probability | Parallel probability |
| --- | ---: | ---: | ---: | ---: |
| Bernstein-Vazirani | 104 | 86 | 95.00% | 95.70% |
| Grover | 100 | 89 | 96.60% | 96.60% |
| Phase estimation | 639 | 565 | 67.80% | 68.75% |

All noiseless targets had probability one within numerical precision.
On the parallel schedules, one and four decoder threads gave identical
traces, frame counts and probabilities for the same seeds. Scheduled
cycles describe the simulated controller timeline. Host runtime and
statistical significance were not benchmarked.

### Hybrid logical trajectories beyond ten wires

Run `mode="hybrid"` to combine the parallel patch decoder with Stim
tableaux and FlagQuantum's batched matrix product state (MPS) simulator.
The VM finds connected components of the full lowered CX graph before
execution. A component containing any T uses MPS for its entire lifetime.
All other components use stabilizer tableaux. This conservative partition
keeps entanglement intact when the T occurs after a CX. The quantum state
starts in the all-zero state and uses the same branch decisions, Pauli
frames, per-cycle fault addresses and reference boundaries as parallel mode.

```python
import flagquantum as fq
from flagquantum.experimental.qec import (
    compile_surgery_execution,
    optimize_surgery_resources,
    run_surgery_vm,
)

c = fq.Circuit(100).h(0).cx(0, 1).t(0).tdg(1).cx(0, 1).h(0).x(99)
design = optimize_surgery_resources(
    c, distances=(3,), parallelism=(100,), physical_error=0,
    physical_qubit_budget=1000000, error_budget=0.1,
)
plan = compile_surgery_execution(c, design)
r = run_surgery_vm(plan, mode="hybrid", shots=8, max_bond=64)
assert r["mps_wires"] == [0, 1]
assert r["sample_counts"] == {"0" * 99 + "1": 8}
```

- `sample_counts` gives one computational-basis sample per trajectory
  with wire zero on the left. The VM preserves correlations within each
  sample. It avoids materializing the full probability table.
- `one_probabilities[q]` is the trajectory mean of the conditional Born
  probability of measuring one on wire q after frame correction. This
  quantity can differ from the fraction of ones in the sampled strings.
- `stabilizer_wires` and `mps_wires` report the mapping. `peak_bond`
  reports the largest retained MPS rank, or zero for an all-Clifford run.
  The default bond limit is 64. The SVD cutoff is 1e-13. A split with
  discarded squared weight above 1e-22 or an unmeasured truncation raises
  `CapabilityError`. The VM also checks final trajectory norms.
- Width, shots, entanglement, routing and segment lengths affect memory
  and runtime. A low bond limit can prevent a run from completing.
  A connected circuit with even one T can require MPS on every wire.

Run both 100-wire checks from the repository root with a new output path.

```sh
python -m examples.qec.surgery_hybrid --output hybrid-checks --shots 128 --workers 4
python -m examples.qec.surgery_vm --mode hybrid --max-bond 64 \
  --plan hybrid-checks/chain.json.gz --noise 0.001 --seed 931 \
  --shots 128 --trace --output replay.json
```

The benchmark uses distance 3, seed 931, physical and raw input error
zero for scheduling, and separate VM noise settings of zero and 0.001.
Both schedules reach 50 simultaneous reservations. The first circuit
prepares 50 Bell pairs, cancels opposite phases on two pairs, and
uncomputes. It uses 96 stabilizer and 4 MPS wires. The second links all
100 wires with alternating layers of CX gates. It applies T on wire zero,
reverses the CX network and undoes the initial Hadamards. In the ideal
case the first wire yields one with probability (2 − √2)/4 and the remaining
99 wires return to zero. Both circuits reached peak bond dimension 2.

| Circuit | Scheduled cycles | Checked wires | Ideal valid shots | Noisy valid shots | Mean noisy one probability on checked wires |
| --- | ---: | --- | ---: | ---: | ---: |
| Bell pairs | 166 | All 100 | 128/128 | 6/128 | 3.11% |
| Connected chain | 148 | 1 through 99 | 128/128 | 4/128 | 4.27% |

A valid sample has zero on every checked wire. The chain check separately
verifies the noiseless wire-zero marginal against the analytic value.
The noisy counts describe these finite simulations with ideal input
resources and local decoding boundaries. They do not establish a
threshold, a hardware fidelity or a general capacity for arbitrary
100-wire entanglement.

### Select distance from simulated logical outputs

Use a known output check and a fixed set of candidate distances.
Wire zero is the leftmost character. A star ignores a wire. For example,
`expected="*1"` checks only the second wire. A shot fails when at least one
checked bit disagrees. For a circuit with random ideal outputs, check only
deterministic positions or first uncompute into a known output.

```python
import flagquantum as fq
from flagquantum.experimental.qec import select_surgery_distance

c = fq.Circuit(2).h(0).cx(0, 1).cx(0, 1).h(0)
report = select_surgery_distance(
    c, expected="00", target_error=0.01,
    physical_qubit_budget=1000000, distances=(3, 5, 7),
    noise=0.001, shots=8192, seed=2027,
)
print(report["status"], report["selected_distance"])
```

Without `batch_shots` this is a fixed sweep. For each distance the
resource optimizer chooses its shortest affordable
schedule at the requested parallelism, which defaults to the wire count.
Scheduling sets the analytical noise and raw state error to zero so the
proxy score cannot filter out the distances to be tested. The hybrid VM
uses the requested noise and an independent seed per candidate. Replaying
the selected plan requires the candidate seed and the VM noise in the
report. The zero scheduling error score carries no empirical information.

The denominator is the number of trajectories. Errors on several wires
in one shot count once. The separate `mean_bit_error` averages the
per-wire marginal mismatch probabilities. Each two-sided interval in
`lower` and `upper` inverts a Bernoulli KL tail bound with tail probability
0.05 divided by twice the size of the deduplicated grid. This yields at
least 95% simultaneous coverage for one fixed sweep under independent
shots. Zero observed errors still give a positive upper limit. An
adjacent decrease or increase is reported only for disjoint intervals.
The intervals cover sampling uncertainty only.

Candidates over the physical budget are skipped. The selector requires
the upper bound to meet `target_error` and ranks eligible plans by
physical qubits, then cycles, then distance. The report includes a
replayable `plan` on success. It returns a null plan when the budget
excludes every candidate or no tested upper bound meets the target.
An interval crossing the target is inconclusive. The grid can be
nonmonotone. No improvement beyond the observed grid is assumed.

Run the two reference sweeps from the repository root with new output
directories. Each selected plan receives an additional independent run
that does not affect the selection.

```sh
python -m examples.qec.surgery_scaling --workload bell --output distance-bell
python -m examples.qec.surgery_scaling --workload pairs --output distance-pairs
```

Both runs use the hybrid VM, noise 0.001, window 9, commit 3, a 1%
whole-output failure target and a budget of one million physical qubits.
The two-wire run uses 8192 shots per distance and seed 2027. The
100-wire Bell-pair circuit above uses 1024 shots per distance and seed
2026. All bits must return to zero.

| Wires | Distance | Physical qubits | Cycles | Failed shots | Failure rate | Simultaneous interval |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 3 | 342 | 72 | 313 | 3.821% | 3.201–4.512% |
| 2 | 5 | 950 | 120 | 48 | 0.586% | 0.362–0.887% |
| 2 | 7 | 1862 | 168 | 12 | 0.146% | 0.051–0.319% |
| 100 | 3 | 12810 | 166 | 993 | 96.973% | 95.016–98.347% |
| 100 | 5 | 35530 | 272 | 382 | 37.305% | 32.718–42.049% |
| 100 | 7 | 69594 | 378 | 48 | 4.688% | 2.920–7.018% |

The two-wire selector chose distance 5. Independent replay failed 44
times in 8192 shots. The 100-wire sweep returned no confirmed distance.
At distance 7 the mean mismatch per wire was 0.049% while the failure
rate across the entire output was 4.688%. These checks do not measure
arbitrary logical phase errors, establish a threshold, or include
imperfect input resources and inter-lane noise correlations.

#### Extending the 100-wire check to distances 9 and 11

Run the full grid with the same workload, noise, seed, feedback delay,
decoder window and shot count. Two decoder workers keep fewer simultaneous
graphs in memory. Use a fresh output directory.

```sh
python -m examples.qec.surgery_scaling --workload pairs \
  --distances 3 5 7 9 11 --workers 2 --shots 1024 --seed 2026 \
  --noise 0.001 --target-error 0.01 --output distance-extended
```

For generated VM channels at distance 9 and above, the VM hands the Stim
circuit directly to detector error model conversion and uses PyMatching
to construct weighted edges. The existing streaming decoder still
decides from the visible detector prefix. Smaller generated channels
also use the native path when their circuit text would exceed 1 MiB.
External circuit text retains its existing size limit. These changes
apply to the patch VM. Other runners can have different limits.

The VM shares complete repeated extraction rounds by reference and
executes every occurrence separately. This preserves measurement
ordering and avoids flattening the whole channel. Each hybrid VM keeps
at most four compiled templates for distances of at least 9. Active
workers may still hold references to evicted templates. The matching
graph, shot buffers and simulation state require additional memory.

For one routed CX on the 100-wire layout, the generated d=11 circuit
would occupy 1,507,511 UTF-8 bytes. Sharing 22 distinct round fragments
over 121 ticks reduces the number of retained Stim instruction records
from 408,489 to 74,742 including the tail. These counts measure circuit
storage only. They do not predict total process memory or wall-clock
speedup.

For the first routed CX in each of the two new schedules, an independent
pass through the flattened detector model grouped decomposed errors by
detector and observable signature and combined probabilities by parity.
All 102,594 edges at d=9 and all 192,382 at d=11 matched the native graph
with a maximum absolute probability difference below 4e-18. This checks
these generated channels only. The native path relies on PyMatching's
handling of parallel edges and is not a general-purpose model converter.

For 1024 trajectories per distance, the rerun reproduced the three
earlier failure counts. Including the two added distances changes the
multiple-comparison correction to ten one-sided tails. All five rows
below use this correction. The distances were run separately with
the same seed sequence as the full grid.

| Distance | Physical qubits | Cycles | Failed shots | Failure rate | Simultaneous 95% interval |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | 12810 | 166 | 993 | 96.973% | 94.897–98.404% |
| 5 | 35530 | 272 | 382 | 37.305% | 32.485–42.299% |
| 7 | 69594 | 378 | 48 | 4.688% | 2.842–7.154% |
| 9 | 115002 | 484 | 7 | 0.684% | 0.146–1.888% |
| 11 | 171754 | 590 | 0 | 0.000% | 0.000–0.516% |

Only distance 11 meets the 1% upper-bound rule. Distance 9 has a point
estimate below 1% but its interval crosses the target. The intervals
overlap between 9 and 11, so this sweep does not resolve the size or
direction of the final change. The decision applies to this 100-wire
Bell check with ideal input resources and local reference boundaries.
It does not certify arbitrary 100-wire algorithms or hardware.

An independent d=11 check using a separate seed produced 3 failures in
1024 shots (0.293%). Its separate two-sided 95% KL upper bound is
1.0145%, just above the 1% target. The screening decision therefore
passes while the independent check alone is inconclusive. The second
batch was excluded from the selection and the five-distance intervals.

### Adaptive sampling of logical output errors

For a compiled plan, `estimate_surgery_error` runs the hybrid VM in
bounded batches. Check deterministic output positions only. An error
means at least one checked bit was wrong, a factory delivery failed or
the controller missed its deadline. The estimate applies to the whole
compiled workload under the specified simulation model. It cannot be
interpreted directly as a per-cycle error rate or hardware guarantee.

```python
import flagquantum as fq
from flagquantum.experimental import qec

circuit = fq.Circuit(2).h(0).cx(0, 1).cx(0, 1).h(0)
design = qec.optimize_surgery_resources(
    circuit, distances=(5,), parallelism=(2,), physical_qubit_budget=1000000,
    physical_error=0, raw_state_error=0, error_budget=0,
)
plan = qec.compile_surgery_execution(circuit, design)
estimate = qec.estimate_surgery_error(
    plan, expected="00", noise=0.001, seed=2027,
    absolute_precision=0.01, confidence=0.95,
    batch_shots=128, max_shots=4096,
)
print(estimate["shots"], estimate["failure_rate"], estimate["stop_reason"])
print(estimate["lower"], estimate["upper"])
```

The denominator includes all attempted shots. The disjoint counts
`output_errors`, `aborted_shots` and `timeout_shots` sum to `failures`.
The marginal `mean_bit_error` is conditional on completion and is null
when no shot completes. The result also records the input settings,
number of batches, planned check count and cumulative check history.
Batch seeds come from successive `default_rng(seed).integers(0, 2**62)`
draws. Keep the same batch size, seed, plan, VM settings and software
versions to replay the experiment. A single fixed VM call has a different
random stream.

Checks occur after one batch, two batches, four batches and so on.
The final check always includes the remaining budget, even if the
last batch is short. For example, 128 shots per batch and a 513-shot
cap give checks at 128, 256, 512 and 513. The cap can exceed the VM
limit of 100,000 shots per call. The implementation retains cumulative
summaries and the current batch. Counts up to 2**53 - 1 are accepted.

For K planned checks and G candidate designs, each tail uses probability
`(1 - confidence) / (2 * K * G)`. Inverting the Bernoulli KL bound and
applying the union bound covers all planned checks simultaneously for
independent, identically distributed shots per design. This includes
checks skipped by early stopping. The single-plan estimator uses G = 1.
Fixed-grid selection uses K = 1. Separate experiments or targets chosen
after inspecting results need their own uncertainty accounting.

| Stop reason | Decision at the current check |
| --- | --- |
| `below_target` | The upper limit is at most `target_error`. |
| `above_target` | The lower limit exceeds `target_error`. |
| `precision` | All requested precision limits hold. |
| `max_shots` | The budget ended without meeting a stopping rule. |

A resolved threshold takes precedence over precision. The radius is
the larger distance from the observed rate to either bound. Absolute
precision limits this radius directly. Relative precision limits it to
the requested fraction of the lower bound and requires a positive lower
bound. Zero failures still give a positive upper bound and cannot satisfy
relative precision alone. With no criteria, absolute precision defaults
to 0.01. Small target rates can still require many shots.

To spend fewer shots on candidates clearly above or below a threshold,
supply `batch_shots` to the distance selector. It keeps the 95% grid
confidence level and treats `shots` as a cap per affordable candidate.

```python
decision = qec.select_surgery_distance(
    circuit, expected="00", distances=(3, 5, 7), target_error=0.02,
    physical_qubit_budget=1000000, noise=0.001, seed=2027,
    shots=4096, batch_shots=128,
)
print(decision["selected_distance"], decision["total_shots"])
```

Adaptive candidate rows include aggregate failure counts and histories.
For elastic scheduling they merge completion-time histograms over all
batches. The selector still ranks eligible plans by physical space,
cycles and distance. Candidates unresolved at the cap are inconclusive.
To replay a grid decision, repeat the full grid with the same settings.
A single-plan estimate has a different multiplicity correction.

### Importance sampling of rare logical failures

Use `estimate_surgery_importance` for static hybrid VM plans with known
output bits. It biases the independent mechanisms of the Stim detector
error model (DEM). A joint error affecting multiple detectors and logical
observables stays one mechanism. The decoder uses the graph compiled at
the original physical noise setting throughout the run. Ideal resource
inputs and reference boundaries are assumed. The estimator supports
PyMatching and native sliding decoding. Fused extraction, factory
supply errors, controller deadlines and elastic retiming are outside
this estimator.

```python
import flagquantum as fq
from flagquantum.experimental import qec

c = fq.Circuit(1).h(0).h(0)
design = qec.optimize_surgery_resources(
    c, distances=(3,), parallelism=(1,), physical_qubit_budget=100000,
    physical_error=0, raw_state_error=0, error_budget=0,
)
plan = qec.compile_surgery_execution(c, design)
result = qec.estimate_surgery_importance(
    plan, expected="0", noise=1e-6, odds_multiplier=8000,
    nominal_fraction=0.1, shots=32768, batch_shots=512, seed=2027,
)
print(result["failure_rate"], result["standard_error"])
print(result["lower"], result["upper"])
print(result["mean_weight"], result["failure_effective_sample_size"])
```

Choose the odds multiplier for the specific circuit and noise. The large
factor above is for a short distance-three check. For larger programs,
start with a small factor and test separately on pilot shots. A factor of
one leaves the DEM unchanged. A large factor can make the biased samples
almost irrelevant even when many fail. Fix the final multiplier, shot
budget and evaluation seed before the reported run. The default nominal
fraction is 0.1. The accepted range is double-precision machine epsilon
through one, and the multiplier ranges from one through 10^15, subject
to preserving numerical support.

For target mechanism probability p and odds multiplier r, the tilted
probability is `r*p/(1+(r-1)*p)`. A shot draws its mixture component
once for the whole trajectory. For each executed lane with K active
mechanisms, add `K*log(r) - sum(log1p((r-1)*p))` to the shot's log
likelihood ratio L. Guarded operations update only their participating
shots. Ideal logical measurements and feedback rules are unchanged.
For a single multiplier and nominal fraction a, the weight is `1/(a+(1-a)*exp(L))`. The estimator
averages the weighted failure indicators across all requested trajectories.
It does not divide by the realized sum of weights. The finite-sample
estimate can exceed one.

| Field | Interpretation |
| --- | --- |
| `proposal_failures` | Raw number of failures under the mixture, before weighting |
| `failure_rate` | Estimated output mismatch probability at the target noise |
| `mean_weight` | Expected to be one under correct sampling |
| `effective_sample_size` | Squared weight sum divided by sum of squared weights |
| `failure_effective_sample_size` | Same diagnostic restricted to failed shots |
| `underflowed_weights` | Weights numerically rounded to zero |
| `standard_error` | Empirical standard error of the weighted average, null without a measurable failure contribution or with one shot |
| `lower`, `upper` | Conservative fixed-budget KL limits clipped to the probability range |

The defensive mixture bounds the weighted indicator by 1/a. The interval
rescales it to [0, 1] and allocates half the error probability to each
tail. With unchanged sampling or zero physical noise the bound is one.
The limits can be much wider than the empirical standard error suggests.
A small estimate alone cannot certify a target. Inspect failure effective
sample size, weight underflow and agreement across independently seeded
runs. Zero failures do not establish zero risk. The interval assumes
independent trajectories and covers only the specified sampling model.
For ordinary adaptive sampling use `estimate_surgery_error` instead.

#### Select and fit a mixture of odds multipliers

Omit `odds_multiplier` to scan the plan and fit a mixture before the
evaluation. For example, reuse the compiled plan above.

```python
result = qec.estimate_surgery_importance(
    plan, expected="0", noise=1e-6, seed=2027,
    shots=15360, pilot_shots=1024, batch_shots=512,
)
print(result["multipliers"], result["mixture_shares"])
print(result["total_shots"], result["component_shots"])
print(result["failure_effective_sample_size"], result["max_failure_share"])
```

The call spends 1,024 extra pilot trajectories and evaluates the frozen
mixture on 15,360 independent trajectories. Only evaluation shots enter
the estimate, standard error and KL interval. When tuning is enabled,
two child streams of `SeedSequence(seed)` separate the pilot from the
evaluation. For a fixed total budget subtract the pilot allocation from
the evaluation count. The call returns the actual total in `total_shots`.

| Odds argument | Default pilot | Behavior |
| --- | --- | --- |
| Omitted or `None` | `min(shots, 1024)` | Compute a grid from the plan and fit its proportions |
| Tuple such as `(100, 500, 1000)` | 0 | Use equal shares unless a positive pilot count is supplied |
| Scalar such as `8000` | 0 | Use the original single-factor estimator |

A zero pilot count fixes equal shares. Explicit factors must be distinct.
Tuning needs at least two factors, nonzero noise and a nominal fraction
below one. Automatic mode skips the pilot if any of these conditions fail.
A positive pilot request on an explicit inactive grid raises an error.

The planner sums nominal mechanism probabilities over the scanned lanes
to obtain a load L. Both outcomes of guarded operations contribute to
this heuristic. At distance d, the grid starts at one plus each of
0.5, 1, 2 and 4 times `max((d+1)/2, sqrt(L)) / L`, capped at 10^15.
Zero load uses ordinary sampling. This rule reduces tilt for high-load
circuits. It makes no assumption that every failure requires a specified
minimum number of faults.

Each shot chooses one component for its entire trajectory. For every
component j, accumulate the log likelihood ratio L_j over the lanes
actually executed by that shot, including conditional feedback. With
tilted shares s_j and nominal fraction a, the weight is
`1 / (a + (1-a) * sum_j s_j exp(L_j))`. Mixing happens after the
lane contributions have been added. Computing the mixture separately
per lane would describe a different sampling distribution.

The pilot starts with equal shares. Each failed trajectory assigns its
target-weighted mass to components in proportion to `s_j exp(L_j)`.
The normalized allocation receives weight `0.8 * E / (E + 8)` in the
final shares, where E is the pilot failure effective sample size. The
remaining allocation stays uniform. If no weighted failures occur, all
shares stay equal. This single update favors components that explain
failures under the target law while retaining every proposal.

`mixture_shares` sums to one within the tilted group. The first entry
of `component_shots` counts nominal draws. The rest follow the order of
`multipliers`. The separate `pilot` report contains the pilot counts,
or null when skipped. `max_failure_share` reports the largest fraction
of estimated failure mass contributed by one shot, or null without
positive failure weight. A value near one or a small failure effective
sample size indicates concentration. Check independent replicates before
interpreting a tiny rate. Automatic selection can underperform a tuned
single multiplier and cannot guarantee that the important error patterns
were observed. Compiling additional proposals also costs time and memory.

### Targeting shortest logical boundary paths

For rare failures, set `path_fraction` to a value in [0, 1). The default
zero leaves the preceding sampler unchanged. Try this with a static plan
for two H gates on one logical wire and Z readout.

```python
result = qec.estimate_surgery_importance(
    plan, expected="0", noise=1e-6, shots=15360, pilot_shots=1024,
    path_fraction=0.9, seed=2027,
)
print(result["path_lengths"], result["directed_shots"])
print(result["failure_rate"], result["failure_effective_sample_size"])
```

With the default nominal fraction of 0.1, this example assigns 10% to
nominal trajectories, 9% to global odds multipliers and 81% to a local
proposal. The pilot adapts only the relative global shares. With positive
`path_fraction`, the last entry of `component_shots` counts local draws
(`path_shots`). Each selects a uniform wire and cycle. Its containing
decoder lane uses the local proposal, with all other lanes sampled at
nominal noise. A lane without eligible paths stays nominal. The number
actually targeted is `directed_shots`. Zero noise or an entirely nominal
allocation disables targeting.

Detector components are identified using Stim decomposition. For each
consistent observable parity, split the boundary into two classes and
find shortest paths between them. The reported `path_lengths` are the
distinct lengths found across visited lanes. These projected lengths
are heuristics for choosing faults, not certified circuit distances.
All draws and likelihoods use the original independent DEM mechanisms,
preserving joint detector and observable flips.

* 20% of local draws choose a path family uniformly and walk its shortest
  paths with outgoing probabilities proportional to mechanism probabilities.
  A uniform subset of ceil(length / 2) steps fires. Other mechanisms in
  this shortest-path graph stay off. Outside mechanisms remain nominal.
* 80% condition the whole lane on exactly ceil(shortest length / 2)
  active mechanisms. This covers failures outside the walks. A suffix
  table sums products of odds to normalize and sample distinct subsets.
  If a mechanism is certain, the local proposal uses only walks.

The likelihood sums over compatible walks, including unobserved steps.
For a realized trajectory the local density ratio is the average of lane
ratios weighted by their wire-cycle areas, including guarded lanes.
Combine that average with the global mixture and nominal component
before inverting once. The same nominal decoder and defensive weight
bound apply. Extra graph construction and likelihood evaluation cost
time and memory. Check multiple seeds, failure effective sample size
and maximum failure share. A high raw failure count alone can hide
large uncertainty from failures outside the selected fault count.

### Learning the allocation across global odds, walks and fixed counts

Use `path_fraction="auto"` to adapt all three strategies together on
independent pilot shots. For example, for a static single-wire plan
with two H gates and Z readout, use

```python
result = qec.estimate_surgery_importance(
    plan, expected="0", noise=1e-6, path_fraction="auto",
    shots=28672, pilot_shots=4096, batch_shots=512, seed=2033,
)
print(result["pilot"]["strategy_shares"], result["strategy_shares"])
print(result["off_walk_failures"], result["off_walk_failure_share"])
```

The nominal fraction stays fixed. Within the remaining budget the pilot
starts with 10% on global odds (split equally across factors), 18% on
shortest walks and 72% on fixed counts. A single explicit multiplier
also works. The default pilot size is min(shots, 1024). Setting
`pilot_shots=0` freezes the initial allocation. Zero noise or a fully
nominal allocation skips adaptation.

For each failed pilot trajectory, evaluate every component on the same
realized history. Multiply the squared importance weight by the posterior
share of each component within the non-nominal mixture. Sum these values
to obtain M for each component. Given initial shares a, normalize
sqrt(a × M) to form the proposed shares. This minimizes the estimated
second moment for disjoint supports and provides a heuristic for
overlapping proposals. Blend the proposed shares into the initial
allocation with strength 0.6 E / (E + 8), where E is the pilot failure
effective sample size. Each component keeps at least 40% of its initial
share. Without positive failure mass the allocation stays unchanged.

The evaluation uses a separate random stream and frozen shares. The
returned `strategy_shares` gives the allocation within non-nominal draws.
The numeric `path_fraction` is the sum of walk and count shares.
`mixture_shares` is conditional on global odds and `component_shots`
still combines local draws in its last entry. Replay with the original
"auto" argument, seed and pilot budget. A numeric path fraction uses
the fixed local split described above.

In automatic mode, `off_walk_failures` counts observed failed trajectories
with zero density under the walk proposal. `off_walk_failure_share` is
their fraction of weighted failure mass, or null without positive mass.
A small value can also mean the run missed rare failures away from the
walks. Compare seeds and budgets before interpreting the estimate.
Pilot fitting cannot guarantee a variance reduction.

For example, in a distance-seven two-H experiment at noise 1e-6, three
runs of 131,072 shots each (including 8,192 pilot shots) gave a median
failure ESS above 5,000. Almost all observed weighted failures were
covered by walks. A separate sample of 1,048,576 patterns conditioned
on exactly four active mechanisms found three failures, two outside
the walks. That separate check used a repeated circuit with 13,377
mechanisms. The execution model merges identical effects at repeat
boundaries and has 12,567 mechanisms. These representations can agree
on observable flips while assigning different probabilities to a given
fault count. Use the execution model for comparisons by order.
