# Compile Clifford+T programs and run SDK examples

[Encoded surgery](ENCODED_SURGERY.md) · [Next](ENCODED_SURGERY_PLANNING.md)

## Compile a static Clifford+T program

The source-checkout example composes FlagQuantum basis conversion, compiler
dependencies, the internal factory scheduler and the protocol examples above.
It produces a logical plan and optional ideal operator checks. No public API,
hardware backend or physical routing contract is added.

Run from the checkout. Verification needs Stim 1.16 and PyTorch. Planning
alone does not import Stim.

```sh
python -m examples.qec.surgery_plan --verify > plan.json
python -m examples.qec.surgery_plan --replay plan.json > replay.json
cmp plan.json replay.json
python -m pytest -q tests/qec/test_surgery_plan.py
```

For an existing circuit, pass `--ir input.json` and optionally
`--machine machine.json`. These files contain a serialized CircuitIR and
the machine assumptions object, respectively. Both are included in the
plan as `source` and `estimate.assumptions`. Replay rebuilds from those
inputs, ignoring saved steps, timings and trace values. A saved verification
section requests fresh verification. Byte equality assumes the same software
environment and seeded simulator behavior.

```python
import json
from pathlib import Path
import flagquantum as fq

program = fq.Circuit(3).h(2).cx(2, 0).t(0).sdg(1).swap(0, 1)
Path("input.json").write_text(json.dumps(program.to_ir().to_dict()), encoding="utf-8")
```

### Reading the schedule

The source must be static and unitary. The planner accepts the repository's
19 Clifford+T opcodes, including the two inverse phase gates. It refuses
measurements, observables, custom matrices, channels and unsynthesized
rotations. Plans use distance-three rotated patch templates. The optional
dense unitary comparison is limited to one through six logical wires.
Larger programs can still be planned.

The basis converter supplies source decomposition records. Remaining
square-root X gates expand to H S H or H S Z H. S-dagger becomes S Z and
T-dagger becomes T S Z. The repository's exact ECR decomposition includes
two inverse T gates to retain global phase. Counts follow the emitted
program and do not represent a minimum T count.

Each scheduled step refers to both its original instruction and the
lowered instruction index. Follow predecessor indices rather than array
positions because independent wires may start out of source order. The
inventory records identify each consuming operation. Capacity failure
yields reasons and no partial steps.

The default two-wire example has seven source operations and nine scheduled
steps. Its illustrative factory delivers at ticks 19 and 38 for the two
injections. It finishes at tick 63. Changing the machine changes this
estimate. The default factory footprint and period use the example values
810 and 19 from the (7,3,3) model as fixed assumptions. No stochastic
factory run, latency calibration or synchronization with a device is implied.
A periodic supply constrains A states. The plan counts unconditional and
maximum conditional Y demand but assumes Y states are ready. Timings charge
the full injection slot even if S is skipped. The estimate covers provisioned
data patches, A storage and factories only. Independent scratch space for
concurrent protocols, routing, retries and a failure budget remain unmodeled.

### Feedback and verification

The first wire is operand zero. Each step reads local X and Z frame bits.
The constant one is true. Evaluate updates sequentially by XORing terms and
ANDing factors within each term. Unwritten output bits remain unchanged.
Paulis only update the frame. H exchanges X and Z, S adds X into Z, and
CNOT propagates X forward and Z backward, including the two measured
byproducts. For T, the raw magic readout and the CNOT target byproduct
determine the corrected bit. The guard selects the checked Y protocol.
The final frame is applied before comparing logical operators.

The checker runs two deterministic trajectories using reusable local
templates. It checks H and S on references, extracts CNOT byproducts from
the encoded circuit, and uses the complex T injection maps. It compares
the composed logical operator with the independent FlagQuantum source
unitary up to one global phase. A trace records the measurement inputs,
conditional decisions and outgoing frames. This checks selected branches,
not all combinations or a simultaneous physical execution of the register.

### Route patches and sample noisy fragments

Run the following from the checkout with Stim 1.16 installed. Choose a new
file for each gate export. The layout command rebuilds the schedule from
the saved source and machine assumptions.

```bash
python -m examples.qec.surgery_plan > plan.json
python -m examples.qec.surgery_layout plan.json --emit gates.json > layout.json
python -m examples.qec.surgery_tiles gates.json --observable ZX --repetitions 16
python -m examples.qec.surgery_layout plan.json --physical-error 0.001 --storage-budget 0.001
python -m pytest -q tests/qec/test_surgery_layout.py
```

On a three-row grid, wire i lives at (2i+1, 1). Repeat
`--blocked X Y` to remove tiles. The planner checks both seam orientations
and searches neighboring tiles breadth first. CNOT moves the target to
the XX seam and back. T moves a resource from (0, 1) to the seam for
destructive readout. A hop exchanges nine physical pairs. Each operation
reserves its entire corridor until completion. Earlier reservations can
delay a step even if they begin later. This conservative heuristic
preserves dependencies and recomputes inventory on delayed consumption.
A disconnected route fails explicitly.

The default example occupies 15 tiles and finishes at tick 68 including
movement. The model charges d cycles per protocol tick or hop and tests
odd distances from 3 through 63. It multiplies total tile-cycles by the
Gidney-Fowler memory error estimate and selects the first distance within
the storage budget. Factory and external inventory footprints stay fixed.
The default gives distance 3, 204 cycles and 1,097 physical qubits.
The tighter example above gives distance 13 and supports estimation only.
These figures omit operation and injection failure budgets. Tick lengths
are illustrative and independent of the depth of the Stim fragments.

The exporter uses 18 wire addresses per tile at distance 3. The host runs
operations in start order with immediate physical corrections. Couplings
inside and between neighboring tiles are assumed available. The simulation
includes noisy movement and protocol gates, ideal input and A resource
preparation, and no idle noise. It does not model factory faults or compile
to a device coupling graph.

For each T the host expands the A density matrix into the projectors on
+, minus and +i with coefficients 1/2, 1/2 minus 1/sqrt(2), and 1/sqrt(2).
It enumerates both equiprobable Z outcomes for each term. A repetition
uses 6 raised to the T count trajectories, capped at 100,000 trajectories
across repetitions. Failed Y verification contributes zero. Read the
Pauli word in wire order. The signed joint expectation includes acceptance
and uses an undecoded logical representative. Its standard error measures
variation across repetitions. The signed accepted mass is reported
separately. Raw rejection counts ignore the signed weights. Neither the
joint expectation nor the rejection fraction estimates logical infidelity.

### Odd-distance Bell surgery with MWPM

The dedicated Bell experiment accepts odd distances starting at three.
Install Stim 1.16 and a FlagQuantum build with the native Sparse Blossom
extension. Choose a fresh export directory.

```bash
python -m examples.qec.surgery_distance --distances 3 5 7 --noise 0.002 \
    --shots 50000 --seed 42 --export bell-distance > distance.jsonl
python -m pytest -q tests/qec/test_surgery_distance.py
```

Each distance produces separate XX and ZZ destructive readouts. Wire
blocks in order hold the control, auxiliary and target, each with d²
sites. The simulator reuses d bridge sites and one serial check ancilla.
Initialization prepares X, X and Z product states with positive signs.
Each of five stages takes d rounds of stabilizer extraction, including on
the spectator patch. The stages are initialization, ZZ merge, split, XX
merge and split. The second merge rotates the boundary construction by a
quarter turn and exchanges X and Z. Each merge adds d+1 seam checks and
extends d-1 boundary checks. CNOT pairs are ordered to limit propagation
of ancilla errors along logical strings.

The first seam outcomes are random. Later rounds compare consecutive
measurements. Across a split, bridge readouts account for the difference
between extended and original checks. The Bell observable combines the
final matching seam parity, the opposite split endpoint and the two
output strings. ZZ also uses the auxiliary Z string. This accounts for
byproducts in postprocessing. Tests flip an input logical sign and check
absolute parities independently of Stim's reference sample.

Noise p flips each reset and readout and applies two-qubit depolarization
after each CNOT. Each circuit retains the CSS detector sector relevant to
its observable. The FlagQuantum Stim adapter converts the exact detector
model into a matching graph. Sparse Blossom predicts the logical flip
from packed detection events. Failures count disagreements with the
sampled observable. Each JSON line includes the seed, raw flips, decoded
rate, marginal 95% Wilson interval and shortest graphlike error length.
Stim sampling may vary across builds or processor architectures.

A local Stim 1.16.0 run at p = 0.002 gave these counts per 50,000 shots.

| Distance | XX failures | ZZ failures | Shortest graphlike error in each sector |
| --- | ---: | ---: | ---: |
| 3 | 961 | 1,035 | 3 |
| 5 | 258 | 293 | 5 |
| 7 | 36 | 75 | 7 |

Both marginal error rates decrease across these sampled distances. This
single noise setting does not establish a threshold. The two experiments
do not measure a joint Bell failure rate or an arbitrary-input CNOT
channel. The serial ancilla assumes unrestricted coupling and no idle
noise. The routed Clifford+T fragment exporter remains distance three.

### Finite-distance noise scan

Use the same Bell protocol at every point. The second command increases
the shot count around the observed crossings and uses fresh seeds.

```bash
python -m examples.qec.surgery_scan > scan.json
python -m examples.qec.surgery_scan --shots 20000 --seed 2200 \
    --noise .006 .007 .008 .009 .010 .012 > refined.json
```

Rows report the two marginal failure rates separately. For each adjacent
distance pair, a bracket begins at the last sampled noise level where the
larger distance has a lower rate with disjoint 95% Wilson intervals. It
ends at the next point showing the opposite ordering with disjoint
intervals. An empty list indicates insufficient evidence on that grid.
This descriptive rule has no simultaneous confidence guarantee. The
refined grid is exploratory because the initial scan informed its choice.

| Distances | XX bracket | ZZ bracket |
| --- | --- | --- |
| 3 and 5 | 0.6% to 0.8% | 0.6% to 0.8% |
| 5 and 7 | 0.7% to 0.9% | 0.7% to 1.0% |

These finite-size observations use the specified Bell noise model. They
cannot determine an asymptotic threshold or a hardware error budget.

### Compile a logical program with variable distance

The serial example shares the static compiler's CircuitIR lowering. Give
it a source IR or the source field of an existing plan. The default builds
a three-wire GHZ circuit with H on wire zero and CNOTs from 0 to 1 and
from 1 to 2. Choose a new path for each export.

```bash
python -m examples.qec.surgery_program --distance 5 --observable XXX \
    --shots 10000 --seed 75 --export ghz.stim > ghz.json
python -m examples.qec.surgery_program --ir source.json --observable ZIZ
python -m examples.qec.surgery_program --plan saved.json --observable ZZ
python -m pytest -q tests/qec/test_surgery_program.py
```

Supply a deterministic product of I, X and Z in wire order with at least
one measured wire. The input starts in logical zero. The lowered gates
may be I, X, Y, Z, H and CX. Phase and magic-state protocols remain
outside this backend. It rebuilds from the source, without using the
plan's distances, schedule, resource assumptions or tile routes. Use
the distance and noise arguments to set physical parameters explicitly.

One auxiliary patch and one bridge are reused across logical CNOTs.
The compiler carries check histories through merges, splits and Hadamard
quarter turns. A product of same-axis checks relates opposite boundary
strings. The tracked parity includes these changes, bridge endpoints,
seam measurements and auxiliary readouts. Absolute reference signs are
checked against the lowered logical tableau. A repeated Stim block holds
the stationary rounds after each boundary change. Large programs remain
subject to the Stim adapter's source and expanded instruction limits.

Both detector sectors enter one Sparse Blossom graph. Stim decomposition
suggestions approximate correlated faults by independent components for
matching weights only. The sampler uses the original noisy circuit. The
Bell model's reset, measurement and two-qubit noise also apply here, with
single-qubit depolarization after H. Pauli gates and patch permutations
are ideal. Inactive wires incur no idle faults. No postselection is used.

For the default GHZ program at p = 0.002, 10,000 shots per distance and
seed 70 plus the distance, XXX failed 405, 112 and 30 times at distances
3, 5 and 7. This measures one deterministic parity per run. It does not
estimate a full logical channel or certify non-Clifford execution.

### Hybrid Clifford+T feedback with independent decoded channels

Use `surgery_feedback` for small programs with S and T injections. It
accepts the same source IR or saved plan as the serial example and
rebuilds from the source. The default source is H(0), X(1), CX(0,1),
T(1), S(0), T-dagger(0), CX(1,0). Both the data and factory distances
default to three. Setting just the data distance also sets the factory
distance unless explicitly overridden.

```bash
python -m examples.qec.surgery_feedback --distance 5 --noise 0 --shots 256
python -m examples.qec.surgery_feedback --distance 5 --noise .001 \
    --shots 5000 --seed 600 --export probes-d5 > feedback-d5.json
python -m examples.qec.surgery_feedback --plan plan.json --distance 3 \
    --factory-distance 7 --noise .001 --shots 5000 --seed 360
python -m pytest -q tests/qec/test_surgery_feedback.py
```

The input is all zero. Use one to six wires, odd distances starting at
three, 1 to 100,000 shots and physical noise in [0, 0.01). Large probe
circuits remain subject to the Stim adapter's size limits. The output
metric is the average squared overlap with the independent FlagQuantum
source unitary applied to zero. The standard error is across trajectories
and excludes model uncertainty. This metric is input specific.

#### Physical probes and logical execution

A fresh export directory receives one Stim reference experiment per
required channel. Each data block begins in an encoded Bell pair with
an ideal reference. H and CNOT use the variable-distance register.
The injection probe includes destructive target Z readout. The storage
probe runs d check rounds for the Y resource. Noiseless final checks
close the syndrome history on surviving blocks. Sparse Blossom receives
detection events only. Stim decomposition suggestions determine graph
weights while the original circuit supplies correlated samples.

The histogram index packs the residual after matching. Bits 0 and 1 are
Z and X faults on the first output. Bits 2 and 3 are Z and X on the
second. Injection omits bit 2 and uses bit 3 for a readout flip. Each
trajectory keeps the joint data and readout faults from one sample.
Independent probes supply successive operations. The probes use ideal
preparation and final syndrome boundaries. They do not propagate a
continuous syndrome history across logical operations. Pauli operations,
patch relabeling and Y seeds are ideal. There is no movement, idle or
controller latency noise.

The logical host contracts the injection CNOT and resource measurement
using the resource amplitudes. A readout fault flips the feedback bit
without changing the underlying measurement projection. A decoded one
on T triggers a fresh S injection on that trajectory only. S uses a Y
state after decoded storage and applies Z for a decoded one. The trace
counts actual corrections for each lowered source operation. Probe
histograms include preallocated samples for unselected branches.

Each T consumes one accepted state from the native five-wire 15-to-1
density-matrix model with equal X, Z and measurement distances and
error-rate scaler 0.1. The simulation samples eigenstates of the full
postselected density matrix. Independent geometric draws count factory
attempts until acceptance. Factory qubits describe one factory. The
model omits scheduling and waiting costs and does not simulate the
factory as a routed physical circuit.

#### Reproduction points

At physical noise 0.001, run 5,000 trajectories per row with seed
120 times the data distance. Changing only the factory distance reuses
the data-channel draws. Each row consumes 10,000 accepted A states.

| Data d | Factory d | Mean fidelity | Standard error | Factory attempts |
| ---: | ---: | ---: | ---: | ---: |
| 3 | 3 | 0.85070 | 0.00500 | 11,420 |
| 3 | 7 | 0.93550 | 0.00341 | 10,130 |
| 5 | 5 | 0.97390 | 0.00224 | 10,319 |
| 7 | 3 | 0.89979 | 0.00424 | 11,478 |
| 7 | 7 | 0.99640 | 0.00084 | 10,165 |

Stim and numerical library builds can change exact samples. These
results do not establish an end-to-end fault-tolerance threshold.

### Decode until feedback and schedule finite factory supply

The runtime example uses one detector history across consecutive H and
CX operations, data waiting rounds and the next injection. It closes the
history at a destructive resource readout or the end of the program.
The classical host then applies the sampled joint residual, resolves the
guard and schedules any conditional S. Each subsequent window starts with
an ideal syndrome boundary. This is offline MWPM within feedback windows.
There is no streaming decoder spanning a feedback decision.

The example accepts the same static IR and saved plan sources as
`surgery_feedback`. A saved plan supplies its source only. For the
following comparison, create a circuit with consecutive T demands.

```python
import json
from pathlib import Path
import flagquantum as fq

source = fq.Circuit(2).h(0).cx(0, 1).t(0).t(1).tdg(0).cx(1, 0)
Path("source.json").write_text(json.dumps(source.to_ir().to_dict()), encoding="utf-8")
```

```bash
for n in 1 2
do
    python -m examples.qec.surgery_runtime --ir source.json --shots 4000 \
        --seed 318 --factory-distance 5 --factories "$n" \
        --export "probes-$n" > "run-$n.json"
    python -m examples.qec.surgery_runtime --ir source.json --shots 4000 \
        --seed 318 --factory-distance 5 --factories "$n" \
        --no-wait-noise > "control-$n.json"
done
python -m pytest -q tests/qec/test_surgery_runtime.py
```

Each factory has one output slot. The first jobs start at cycle zero.
Each attempt costs six times the factory distance in cycles. Geometric
attempt counts use the 15-to-1 model's acceptance probability. A T takes
the earliest available state and releases that slot for the next pending
job. Production stops at the known total demand. A late delivery adds
noisy extraction rounds on every data patch. An early delivery adds
storage rounds on the resource at data distance until consumption.
The control option removes both kinds of A-related storage noise while
retaining queue timing and Y storage. A changed feedback bit can alter
subsequent completion times.

The serial clock charges d cycles for H and 5d for each CX or injection,
including a conditional S only on trajectories taking that branch.
Paulis have zero cost. Y resources are assumed ready after d rounds of
storage in parallel with data work. Ages are accumulated across consumed
A states and are not extra elapsed time. Each exported Stim file groups
trajectories with the same window and storage durations. Its ticks include
resource checks that overlap other work. Use the runtime clock for elapsed
time. No hardware routing, controller delays or idle noise on spectator
patches during active gates are simulated.

At data distance 3 and p = 0.001 the local runs gave the following
results. Factory footprints exclude data and scratch patches. The two
runs use the same attempt counts, with 12,373 attempts for 12,000 states.

| Factories | Factory qubits | Mean wait | Mean summed A age | Mean cycles | P95 cycles | Mean state fidelity |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 770 | 29.75 | 0.00 | 145.38 | 180 | 0.8960 |
| 2 | 1540 | 12.93 | 36.10 | 128.50 | 150 | 0.8953 |

The control runs both gave 0.9066. The two noisy means differ by less
than one individual standard error (about 0.0047). This comparison
supports a latency improvement for this workload. It does not resolve
a fidelity advantage. Shot grouping and seeds can couple runs, so the
reported single-run errors should not be used as paired intervals.

### Unified example runner with incremental MWPM, transport and feedback delay

Install the optional Stim and PyMatching extras for incremental decoding.
The Python entry point below and the CLI use the same runtime. This
example does not change FlagQuantum's stable exports.

```python
import json
from pathlib import Path
import flagquantum as fq
from examples.qec.surgery_runtime import run

source = fq.Circuit(2).h(0).cx(0, 1).t(1)
Path("input.json").write_text(json.dumps(source.to_ir().to_dict()), encoding="utf-8")
result = run(source, distance=3, noise=.001, shots=3000, seed=381,
             window=9, commit=3, route=True, feedback_cycles=4)
print(result["mean_cycles"], result["mean_state_fidelity"])
```

```bash
python -m examples.qec.surgery_runtime --ir input.json --shots 3000 --seed 381 \
    --window 9 --commit 3 --route --feedback-cycles 4 --export probes
python -m pytest -q tests/qec/test_surgery_stream.py
```

The runner also accepts a CircuitIR in Python or a saved plan through
`--plan`. The plan supplies its source only. All resource, gate and
input restrictions from the preceding runtime example still apply.

**Incremental matching.** Window zero selects full-history Sparse Blossom
within each feedback segment. A positive window selects PyMatching.
Stim's flip simulator advances one tick at a time. Only ticks containing
detectors count as rounds, including any final detector tail. The matcher
uses the precompiled graph and detector bits released so far. It commits
corrections beginning in the first commit rounds and carries endpoint
parities into the retained overlap. Remaining rounds flush at the end.
Logical flips are used only to score the final prediction.

The requested window is a minimum. If any edge starting in the proposed
commit band reaches a future detector, the decoder defers the decision
until that detector arrives. A spectator can create a long gap between
checks. Read `peak_rounds` for actual buffering and `commits_before_flush`
for the number of early decisions. The graph and simulator can still
retain full-experiment data. This causal simulation gives neither a
hard memory bound nor a real-time processing guarantee. Matching in the
overlap approximates unseen edges by the lightest boundary candidate.
As before, decomposition approximates correlations in decoder weights.

**Transport.** Routing is off by default. Enable it with `--route` or
`--swap-error P`. The latter overrides the default physical noise for
transfers. Repeat `--blocked X Y` to exclude corridor tiles. For each
CNOT, move the target to the neighboring pad, remap its surgery gates
there, then reverse the path. Both A and Y travel from the resource port
and return there for readout. Each hop costs one modeled cycle and
executes d² parallel SWAP pairs with two-qubit depolarization. The
clock also charges hops for each conditional S actually taken. The
serial schedule assumes transversal coupling between neighboring
tiles. No device-level coupling or spectator noise is modeled.

**Feedback.** Each T and S readout, including a conditional S, incurs
the specified number of controller cycles. The readout decision is
frozen first. An independent noisy storage experiment covers all data
patches through the delay before applying the correction. Extra factory
production during that time can change the next state delivery. The
delay is an input parameter, independent of host decoding speed.

A local run of the example above gave the following means. The first two
rows set feedback delay to zero. The last row omits window and commit.

| Matching | Transport | Feedback cycles per readout | Mean cycles | Mean fidelity |
| --- | --- | ---: | ---: | ---: |
| Sliding | Off | 0 | 43.205 | 0.9170 |
| Sliding | On | 0 | 55.784 | 0.9208 |
| Sliding | On | 4 | 61.823 | 0.9198 |
| Full | On | 4 | 61.698 | 0.9197 |

The delayed sliding run buffered up to 25 rounds with a nominal window
of nine. Each fidelity standard error was about 0.005. The comparison
cannot resolve small accuracy differences or establish a routing benefit.

## Running surgery from the experimental SDK

Install the local wheel with the `stim` and `pymatching` extras. The runner
ships inside the package and takes a Circuit or CircuitIR with one to six
wires, zero input and static Clifford+T operations. The stable root API is
unchanged. The benchmark and CLI below run from a source checkout.

```python
import flagquantum as fq
from flagquantum.experimental.qec import run_surgery

result = run_surgery(
    fq.Circuit(2).h(0).cx(0, 1), shots=1000, window=9, commit=3,
    syndrome_bytes=524288, route=True, feedback_cycles=2,
)
print(result["mean_state_fidelity"], result["mean_cycles"])
```

With a positive window, `syndrome_bytes` caps the retained uint8 detector
history per batch. The decoder first computes how many columns a trajectory
needs, including delayed commits across long edges. It rejects budgets
below that minimum and splits larger shot counts into batches. Inspect
`syndrome_buffer_bytes`, `decoder_batch_shots`, `decoder_batches` and
`peak_rounds` in each noisy window. Batch boundaries affect random streams.
The budget excludes incoming arrays, simulator state, matching graphs,
solver workspace and Python overhead. Long dependencies can still require
history proportional to circuit length.

Pass `--topology mesh.json` to `python -m examples.qec.surgery_runtime`
alongside `--window 9 --commit 3 --syndrome-bytes 524288`. The JSON object
accepts either or both of the following undirected allowlists.

- `tile_links` lists adjacent coordinate pairs. For a two-wire CX,
  `{"tile_links":[[[3,1],[2,1]],[[2,1],[2,0]],[[2,0],[1,0]],[[1,0],[1,1]]]}`
  permits the transfers and both seam connections. Supplying this list
  enables routing. Disconnected layouts fail.
- `couplings` lists physical probe wire pairs such as `[[0,1],[1,2]]`.
  The runner checks CX and SWAP operations in the adaptive probe windows,
  including repeated checks. Missing pairs fail. This check assumes the
  existing wire assignment and does not synthesize a device mapping.
