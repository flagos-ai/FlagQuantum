# An ideal encoded CNOT and a missed readout error

Run these commands from a source checkout with the Stim extra and pytest.
The [example](../../examples/qec/encoded_surgery.py) uses FlagQuantum code
definitions and the QEC sampler with Stim 1.16 projective measurements.
It is a local CPU reference (single_device_fast_path). It adds no SDK API.

```sh
python -m examples.qec.encoded_surgery
python -m pytest -q tests/qec/test_encoded_surgery.py
```

The input is logical plus on control and logical zero on target.
After CNOT, both Bell stabilizers have expectation +1. The sampler reports
flips relative to its noiseless reference. The independent tableau check
fixes the absolute signs.

| Auxiliary Z readout | Shots | Final detector events | ZZ flips | XX flips |
|---|---:|---:|---:|---:|
| Ideal | 64 | 0 | 0 | 0 |
| Always inverted | 64 | 0 | 64 | 0 |

An inverted readout changes a logical X correction. It commutes with all
output code checks and reverses the Bell ZZ sign. Every shot is retained.
This deterministic counterexample rules out a single-fault tolerance claim.
It does not estimate an error rate.

## Protocol and record order

Each distance-three patch uses local index 3y+x. Control, auxiliary plus and
target start at offsets 0, 9 and 18. The logical Z representative is the
first row and logical X is the first column. Qubits 27 through 29 form a
reusable bridge. These 30 wires exclude any check extraction ancillas.
Initialization uses ideal stabilizer states.

For ZZ, stack patch A over patch B, initialize the bridge in plus, and
project four commuting Z products. The subscripts below are local indices.

| Record | A | Bridge | B |
|---|---|---|---|
| 0 | 6,7 | 0,1 | |
| 1 | 8 | 2 | |
| 2 | | 0 | 0 |
| 3 | | 1,2 | 1,2 |

Multiplying the four checks cancels every bridge factor and gives the
bottom Z row of A times the top Z row of B. These represent logical ZZ
on the code space. Bit 1 denotes eigenvalue minus one. XOR the four bits
to obtain parity. Equal computational inputs give zero, unequal inputs
give one. Individual seam bits carry additional random gauge outcomes.

Split by reading the bridge in X order 0,1,2, giving bits u,v,w. Apply Z
on A8 for v XOR w and on B1,B2 for u XOR v. These clear the two truncated
X check signs. Apply logical Z on B for u to restore the conjugate logical
correlation through bridge column zero. XX exchanges X and Z and rotates
each patch by (x,y) to (2-y,x). Reset the bridge before reuse.

For CNOT measure ZZ on control and auxiliary (p), then XX on auxiliary
and target (q), then auxiliary logical Z (r). In the 15-bit record p uses
bits 0–3, q uses 7–10 and r uses 14. Apply target X for p XOR r and control
Z for q. All corrections are applied immediately. No pending frame survives.

## Verification boundary

The [tests](../../tests/qec/test_encoded_surgery.py) exhaust 128 outcomes
for each complementary input (++ for ZZ and 00 for XX). Each next bit is
unbiased given its predecessors. Each branch therefore has weight 1/128.
Tests check both patches and the conjugate correlation after the split.
A separate test entangles the two inputs with reference qubits and checks
the four CNOT Pauli images over 96 samples covering all eight logical
feedback triples. This is sampled coverage of the composed gate.

The example rejects overlapping or unknown patch offsets, unsupported
bases and unknown input labels. Only the fixed distance-three layout is
implemented. There is no circuit-level syndrome schedule, repeated noisy
extraction, time-boundary decoding, magic-state injection or hardware run.

## Correcting isolated readout flips

Run `python -m examples.qec.surgery_readout` with Stim and the compiled
Sparse Blossom extension. This second example retains ideal projections
and gates. Each of the 15 measurements is repeated three times before
moving to the next observable. These 45 results yield 30 temporal detectors.
No shot is discarded. The original single-readout example remains available.

For outcomes a,b,c the detector pair is (a XOR b, b XOR c). In the live
tableau simulation only 01 flips the last bit before conditional gates,
equivalent to majority vote. The last auxiliary readout occupies slots
42 through 44. A flip anywhere in that triple is corrected. Two flips
produce the wrong majority. Three flips evade both temporal checks.
Tests inject one fault at each of the 45 locations, check its exact detector
pattern and verify both output patches and all four reference correlations.

The offline experiment uses the last raw bit for each conditional operation.
Sparse Blossom predicts the final Bell observable flips from the temporal
detectors on those same shots. This corrects the reported observables only.
With independent 1% record flips, seed 42, Stim 1.16 and one batch of 10,000
shots, 1,045 shots had either Bell parity wrong before matching and 35 after.
Counts can vary with the sampler version and batch partition. These are
observations for the stated noise model. Neither experiment protects against
faulty gates, data errors or correlated measurement failures.

## Gate-level extraction and space-time decoding

From a checkout with the Stim extra, choose a new output path and run

```sh
python -m examples.qec.surgery_extraction --faults surgery-faults.csv
```

The CSV is optional. The example uses a local CPU. It expands the eight
seam products and the final auxiliary Z product in the three-readout
schedule. Every Z product resets ancilla 32 to zero, applies data-to-ancilla
CNOTs and measures Z. Every X product prepares plus, reverses those CNOTs
and measures X. The split bridge measurements stay direct. Feedback uses
the last raw readout of each triple. There is no online majority vote in
this experiment.

Three sequential rounds of output checks follow the surgery. D0 through
D29 compare the repeated surgery measurements. D30 through D45 compare the
first 16 output checks with the expected positive stabilizers, first on
control then target. The next two sets of 16 compare each check with the
same check one round earlier. Each extraction CNOT carries an independent
two-qubit depolarizing channel of total probability 0.001. The 81 surgery
and 144 output-check gates are the only noisy locations. Preparation,
reset, single-qubit measurements, classical control, corrections and the
terminal joint Bell measurements are ideal. There is no idle noise.

Up to four detectors can fire from one fault. The example uses strict
Stim detector error model conversion and FlagQuantum BP with ordered
statistics (BP-OSD) to retain these correlations. The decoder only sees
detector indices and the model. Repeated syndromes reuse a prediction.
It corrects reported Bell parities offline. A failure means either parity
differs from the expected Bell pair. No shots are discarded.

| Population | Raw failures | Silent raw failures | Corrected | Newly wrong | Residual |
|---|---:|---:|---:|---:|---:|
| All 3,375 single gate faults | 1,296 | 160 | 808 | 163 | 651 |
| 10,000 independent-noise shots | 778 | 100 | 461 | 104 | 421 |

These local results used Stim 1.16 and seed 42 for one batch. The first
row enumerates each nonidentity Pauli pair once per gate, with all other
noise disabled. The second allows zero or multiple faults per shot.
Silent failures are included in raw failures. Residual equals raw minus
corrected plus newly wrong. Neither row estimates general CNOT fidelity.

Gate indices are zero-based in extraction order. The CSV lists Pauli
letters in control-target order. For instance, lane 41 applies Z on
bridge 27 immediately after its interaction with ancilla 32 at gate 2.
It reverses XX with no detector event. Of the 160 silent faults, 106
occur during surgery and 54 during the last output round. Further work
should check complementary stabilizers during the merge and close the
final measurement boundary. Changing the decoder alone cannot distinguish
these events from a clean shot.

Tests verify the noiseless CNOT on entangled references, replay 90 fault
locations and Pauli combinations using independent explicit error circuits,
and check detector indices across time and between surgery and output.

## Flagged merge and closed readout boundaries

Run the follow-up with a fresh optional CSV path.

```sh
python -m examples.qec.surgery_boundary --faults flagged-faults.csv
python -m pytest -q tests/qec/test_encoded_surgery.py
```

The earlier experiment remains a reproducible counterexample. This variant
changes the schedule, terminal measurement and decoder together.

* In each of three cycles per merge, measure the four seam products and
  both patches' 16 checks. Compare seam outcomes across cycles. Extend the
  two complementary checks that terminate at the seam onto the adjacent
  bridge pairs. Their positive input signs persist throughout the merge.
* For each weight-four product, bracket the middle two interactions with
  two CNOTs between syndrome ancilla 32 and flag 33. For a Z check, the
  flag starts in plus, controls both CNOTs and is measured in X. The dual
  check exchanges bases and direction. The flag reports propagation from
  the syndrome ancilla that could otherwise resemble a different data fault.
* Check the auxiliary patch before measuring logical Z. Measure all nine
  auxiliary data wires in Z after the three parity readings. Check its Z
  stabilizers and compare the logical row with the last reported parity.
* After three output rounds, apply nine transversal CNOTs, then measure
  control in X and target in Z. Compute eight terminal check parities
  and the two logical correlations from the 18 outcomes. This consumes
  both blocks. It does not deliver a corrected quantum state for reuse.

Every one of the 770 extraction, flag and terminal CNOTs has an independent
two-qubit depolarizing channel of probability 0.001. Initial encoding,
reset, measurement, idle time and classical feedback are ideal. This is
a local CPU experiment. The previous schedule had 225 noisy CNOTs.

### Verification and limits

The lookup table comes from FlagQuantum's strict detector error model
conversion. The fault sweep separately propagates the 15 nonidentity
Pauli pairs at every gate using Stim's flip simulator. Unknown signatures
leave the raw bits unchanged and count toward the denominator. The optional
second pass tries unordered pairs of independent mechanisms for unmatched
signatures, summing products of probability odds per predicted frame.
It prefers the smaller frame mask on ties. This bounded decoder can
miscorrect multiple faults that imitate simpler ones.

| Population | Raw Bell failures | Residual | Unmatched |
|---|---:|---:|---:|
| 11,550 single faults | 3,192 | 0 | 0 |
| 10,000 shots, single signatures | 1,865 | 827 | 1,685 |
| Same shots, add pair search | 1,865 | 231 | 369 |

The sampled rows use Stim 1.16, seed 42 and one batch. Pair search
corrected 1,639 failures and introduced five. These are observations for
the whole configuration. They do not isolate the effect of any one change.

The test maps the original gate order by seam axis, check, cycle and
interaction order, then checks both operands against all 225 original
locations. All 160 formerly silent cases produced detector events. Of
these, 146 required a Bell correction and 14 preserved both parities.
For a separate channel diagnostic, two independent references replace
the Bell input. Ideal final checks and four joint Pauli observables
replace destructive readout. All 11,415 single faults on the remaining
761 noisy CNOTs have the predicted observable flips. The diagnostic
does not test noisy reference preparation or arbitrary hardware faults.

## Chaining logical CNOTs without measuring the data

Run `python -m examples.qec.surgery_sequence` to swap logical plus and
logical zero. The fixed distance-three example appends CNOTs with control
blocks 0, 1 and 0. The second operation exchanges the wire labels of the
two patches and assumes both connectivities are available. No layout or
routing cost is included. Neither data block is reset or directly read
between gates.

Each operation prepares auxiliary wires 9 through 17 in plus, projects
the four Z checks, clears each negative sign with a corner X and verifies
all eight checks. Split corrections stay immediate. Logical byproducts
remain as parity expressions over absolute measurement indices. Given
control c, target t, ZZ parity p, XX parity q and auxiliary result r, update

```text
X[t] ^= X[c] ^ p ^ r
Z[c] ^= Z[t] ^ q
```

Other frame bits are unchanged. This rule is for CNOT. It cannot carry
a Pauli correction unchanged through a non-Clifford operation.

The noiseless demonstration applies pending corrections once after the
third gate and checks both output signs without measuring the data.
The noisy experiment instead measures block 0 in Z and block 1 in X
and XORs the appropriate frame bits into the observables. These are
separate runs. Syndrome decoding corrects terminal results offline.
No inter-gate hardware decoder or real-time recovery is assumed.

### Checks and observed limits

Tests compare six successive prefixes against independent ideal Pauli
propagation on entangled references. Two single-fault sweeps cover the
same 2,427 noisy CNOTs, including the repeated auxiliary preparation.
Each uses all 36,405 nonidentity gate and Pauli combinations. One reads
the two output signs, the other uses ideal terminal stabilizer checks
and four reference correlations. For both boundaries every single fault
has a known signature and the predicted observable flips agree with
the simulated flips. This verifies the stated observations under the
restricted CNOT noise model. It does not certify hardware fault tolerance.

With seed 42 and Stim 1.16, the same 2,000 shots at independent CNOT
depolarization probability 0.001 produced 665 incorrect raw outputs.
One or both measured logical signs counted as a single failure per shot.

| Offline search | Corrected | Newly wrong | Unmatched | Residual |
|---|---:|---:|---:|---:|
| Up to two mechanisms globally | 276 | 3 | 770 | 392 |
| Also try separate connected groups | 570 | 6 | 150 | 101 |

For previously unmatched syndromes, connect active detectors sharing
a model mechanism. Try the same bounded search within each connected
component, then XOR the predictions. If any component fails to match,
keep the whole raw result. Every shot counts. Inactive detectors can
hide cancellations between faults, so this grouping is a heuristic.
Preparation of the initial data, resets, measurements, single-qubit
feedback and idling remain ideal. Results depend on sampler version,
noise assumptions and batch size.

## Logical T injection with a resolved Pauli frame

Run the following from the checkout with Stim and PyTorch.

```sh
python -m examples.qec.surgery_injection
python -m pytest -q tests/qec/test_surgery_injection.py
```

This local CPU example consumes one logical resource vector
`|A> = (|0> + exp(i pi/4)|1>)/sqrt(2)` per injection. It assumes the
resource is available. No physical factory, encoding of a noisy resource
or distillation circuit is simulated.

### Recovering the conditional operators

The data and resource code blocks each start entangled with a reference.
Stim executes a sampled ideal Clifford surgery CNOT with the data as
control. The example retains both possible raw logical Z readouts of the
resource and checks the parity against the nine measured data wires.
It samples the internal surgery records, so the two reported branches
cover the final logical measurement for that trajectory.

The physical input convention is X^x Z^z times the logical data state.
Resolve the incoming frame against the preceding measurement log. Let a
be the new target X byproduct and b the new control Z byproduct from the
CNOT, computed without the incoming frame. All sums below are XOR.

```text
m       = raw XOR a
apply S = m XOR x
x_out   = x
z_out   = z XOR b XOR (x AND NOT m)
```

The default conditional S consumes a checked Y resource as described below.
The direct reference path computes the first row's Z parity onto wire 2,
applies S there, then reverses the parity gates. For x=1 and m=0 the
identity S T = Z T-dagger accounts for the extra outgoing Z. The output
code checks must all retain positive sign.

For each raw outcome the remaining logical data and two references
define a three-qubit Choi state. All 64 Pauli expectations reconstruct
its density matrix. The code checks purity and extracts a vector with
one common phase. PyTorch contracts the resource leg with the supplied
complex amplitudes, preserving the relative phase of the input columns.
The factor sqrt(2) accounts for two normalized Bell pairs and the
one-half probability of the projected Choi branch. The resulting map K
retains its weight. For input v the branch probability is ||K v||^2.
No branch is discarded, including zero-weight outcomes for other inputs.

### Verification boundary

The tests check all four incoming frames and both raw outcomes against
the full T matrix up to a common phase per branch. For the ideal resource
each corrected operator has K-dagger K = I/2. Two physical branch maps
compose to S/2 after resolving only the outer frames. A separate test
uses the recorded SWAP frame. The transfer between these experiments is
at the logical operator level. Stim does not propagate a physical magic
state through a non-Clifford statevector circuit.

Two negative controls expose the limits. A logical Z on the resource
changes the output to Z T. On the direct path a Z on wire 2 just after S
propagates through uncomputation to Z0 Z1 Z2, a logical Z invisible to
the output checks. The ideal injection is therefore a correctness
reference. The preceding CNOT single-fault results do not extend to T.

## Verified conditional S and noisy 15-to-1 resources

Run the two CPU examples from the source checkout with Stim and PyTorch.

```sh
python -m examples.qec.surgery_phase
python -m examples.qec.surgery_distillation
python -m pytest -q tests/qec/test_surgery_distillation.py
```

### Rejecting a bad Y state before its first data interaction

The S branch reuses auxiliary wires 9 through 17. It prepares encoded
plus, computes the row parity onto wire 11, phases it and uncomputes.
Eight code checks and a flagged logical Y measurement verify this resource.
A Z on the parity wire after S propagates to a logical Z on the auxiliary
block. The logical Y sign now catches it. The injected fault raises an
explicit rejection in the T example. The lower-level test retries with a
fresh auxiliary and verifies that the same data and reference survive.

Nine transversal CNOTs couple data to the accepted Y block. Measure all
nine auxiliary wires in Z. Vote across the three row parities and apply
logical Z to the data for an odd majority. This completes S on the data.
The direct parity circuit remains available for the negative control.

| Injected slot | Rejected before coupling | Clean | Ideal recovery needed | Failed |
|---|---:|---:|---:|---:|
| Preparation and verification | 1,374 | 180 | 45 | 0 |
| Transfer and readout | 0 | 54 | 108 | 0 |

These are counts of isolated Pauli insertions, not physical rejection
probabilities. The sweep varies every nonidentity Pauli on each operation's
quantum operands after gates and resets or before measurements. For a
classically controlled slot it inserts the data error regardless of the
control value. Some insertions have identical or trivial effects. It uses
a seeded stabilizer trajectory per case, ideal classical processing and
ideal final Z feedforward. Recovery selects a weight-one correction using
only ideal output stabilizer signs, then verifies both reference correlations.
This diagnostic recovery is separate from the running injection circuit.
It excludes correlated multi-location faults and noisy recovery.

### From a factory density matrix to the T channel

The independent Z model enumerates the 32,768 binary patterns with columns
1 through 15 of the four-bit parity check matrix. Keep zero XOR syndrome,
and count odd accepted weight as a logical Z. There are 2,048 accepted
patterns, none of weight one or two and 35 of weight three. At 1% independent
input Z probability the perfect-check acceptance is 0.86009033 and conditional
logical Z probability is 0.0000360877.

The separate native model uses FifteenToOneFactory.to_ir, the CPU complex128
density-matrix executor and error-rate scaler 0.1. Project the four low-order
check wires onto plus and divide the retained output by its acceptance.
This preserves the two-by-two density matrix, including off-diagonal terms.
For each occupied eigenstate, sum the unnormalized injection maps over both
measurement outcomes and weight the resulting Choi matrix by its eigenvalue.
Tests compare acceptance and conditional infidelity with the native factory
estimate and verify trace preservation of the injected channel.

| Factory distances (X, Z, measurement) | Physical error | Acceptance | T entanglement infidelity |
|---|---:|---:|---:|
| (7, 3, 3) | 0.0001 | 0.99694626 | 4.3941e-8 |
| (9, 3, 3) | 0.001 | 0.75919017 | 2.6099e-4 |
| (17, 7, 7) | 0.001 | 0.98511277 | 4.5065e-8 |

The factory model includes its own effective injection and storage noise.
Downstream surgery, the verified S and the interface between factory and
data are ideal in this table. The S fault sweep is a separate experiment.
These figures cannot be interpreted as end-to-end physical T error rates.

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

## Known-answer algorithm benchmarks

```sh
python -m examples.qec.surgery_benchmark --shots 1000 --noise 0.001 --syndrome-bytes 524288 --output algorithms.json
```

Use a new output path. Each case checks the full register against a dense
unitary and 16 noiseless trajectories before simulating noise. All three
clean fidelities were one within rounding. The local distance-three run
used seeds 930 through 932, a nine-round window, three-round commits,
two feedback cycles and a mesh missing the link from (2,1) to (3,1).
Only tile connectivity was constrained in this benchmark.

| Algorithm | Target | Mean fidelity ± standard error | Mean cycles | Peak history bytes | Peak rounds |
| --- | --- | ---: | ---: | ---: | ---: |
| Bernstein-Vazirani | 1010 | 0.9820 ± 0.0042 | 70 | 524032 | 42 |
| Grover | 11 | 0.9780 ± 0.0046 | 68 | 232000 | 13 |
| Phase estimation | 011 | 0.6826 ± 0.0143 | 458.2 | 523920 | 214 |

The targets include the restored oracle ancilla for secret 101 and the
eigenstate wire for phase 1/4. Fidelity here averages the probability of
the target state across trajectories. These are hybrid simulation results
with idealized boundaries and modeled cycle counts. A single distance
and noise point cannot establish error suppression with increasing distance.

## Phase estimation across code distances

From a source checkout with the Stim and PyMatching extras, run

```sh
python -m examples.qec.surgery_qpe_sweep --larger-factories --output qpe.json
```

Use a new path. Add `--distance 5` to run only the distance-five group.
The sweep checks the ideal target 011 and uses full-history PyMatching
within each adaptive segment, with independent seeds per condition.
This offline reference has no streaming memory cap. Compare distances
using the new baseline at each distance. The previous sliding-window
benchmark uses a different decoder and sampling scheme.

Each baseline uses matching data and factory distances, one factory,
six accepted T states, two feedback cycles per readout and the same
missing tile link as the algorithm benchmark. Four controls preserve
the scheduling rules. Actual branch decisions and queue times can vary.

| Mode | Noise removed | Still modeled |
| --- | --- | --- |
| ideal_factory_output | Errors in each accepted T state at delivery from the factory | Retries, storage and injection |
| ideal_injection | Accepted T state errors, T and S resource storage, injection CX surgery and destructive readout | Preceding gates, data waits, transfers and controller storage |
| ideal_transport | Depolarization on transfer SWAPs | Original transfer paths, durations and surgery checks |
| ideal_feedback | Storage noise during the two controller cycles | Latency and its effect on factory inventory |

The first two interventions overlap. Do not add their gains. The optional
larger-factory trials instead change the physical model by increasing
factory distance while holding data distance fixed. They retain all
noise terms and recompute acceptance, production period and queue times.

The JSON includes each trial's seed, topology, window statistics and mean
target probability. The three contrast lists compare adjacent baselines,
individual noise controls against their baseline and factory upgrades
against the same data distance. A gain of 0.01 means one percentage point.
Intervals use the difference of independent means plus or minus 1.96 times
the root sum of squared standard errors. These pointwise approximations
can be unreliable near unit fidelity or for small samples. They do not
adjust for multiple comparisons or systematic modeling errors.

### Local phase estimation results

With 1,000 trajectories per condition at physical noise 0.001, raising
both distances from three to five increased mean fidelity by 25.14
percentage points. Raising both from five to seven added 6.10 points.
The table also includes changes to the factory alone.

| Data distance | Factory distance | Factory qubits | Mean fidelity |
| ---: | ---: | ---: | ---: |
| 3 | 3 | 282 | 0.6781 |
| 3 | 5 | 770 | 0.8210 |
| 3 | 7 | 1498 | 0.8315 |
| 5 | 5 | 770 | 0.9295 |
| 5 | 7 | 1498 | 0.9745 |
| 7 | 7 | 1498 | 0.9905 |

At distance three, ideal accepted states raised fidelity to 0.8235.
Idealizing the entire injection path raised it to 0.9275. Turning off
transfer or feedback storage noise separately gave 0.6655 and 0.6766.
Both of the latter differences had intervals spanning zero. This run
supports prioritizing injection quality for this circuit. The model
omits spectator noise during active gates and uses idealized reference
boundaries. One noise setting and one circuit cannot establish a threshold.

## Selecting a configuration under a qubit budget

The experimental optimizer takes a static program, a target mean state
fidelity and a physical-qubit budget. It uses the same zero input,
Clifford+T lowering and serial feedback model as the runner. Install both
the Stim and PyMatching extras. The stable API remains unchanged.

```python
import flagquantum as fq
from flagquantum.experimental.qec import optimize_surgery, run_surgery

circuit = fq.Circuit(2).h(0).cx(0, 1).t(1)
report = optimize_surgery(circuit, target_fidelity=0.8, physical_qubit_budget=1200)
choice = report["selected"]
if choice is not None:
    replay = run_surgery(circuit, **choice["run_options"])
    print(choice["qubits"], replay["mean_cycles"])
else:
    print(report["status"], report["minimum_physical_qubits"])
```

For the phase estimation example on the mesh with one missing link, run

```sh
python -m examples.qec.surgery_optimize --target 0.75 --budget 1500 --cycle-ns 1000 --output decision.json
```

Use a fresh output path. Supply `--ir circuit.json` for a different
CircuitIR on the complete rectangular tile grid. The Python entry point
also accepts a custom adjacent tile link allowlist. Unsupported routes
raise an error. This is an offline simulation search and may be slow.

- Data and factory distances independently range over 3, 5 and 7 by
  default. Set `distances` to change the grid. Factory count ranges from
  one to the smaller of T demand and `max_factories` (default two).
  Programs with no T demand reserve zero factories and zero inventory.
- Each grid tile costs twice the squared data distance. The mesh reserves
  all three rows and twice the wire count plus one columns. Each factory
  adds its modeled 15-to-1 footprint and one data-distance inventory tile.
  Distance conversion, control electronics and hardware calibration are
  outside this model. Over-budget options are skipped before simulation.
- Eager factories start at cycle zero. Aligned factories start one nominal
  period before the first T request, clipped at zero. Identical schedules
  are evaluated once. Retries and conditional corrections remain active.
- Each remaining candidate runs full PyMatching with the same seed and
  shot count. For M candidates, the one-sided lower limit q for sample
  mean p solves N times binary KL(p || q) equal to log(M / 0.05). The
  union bound gives simultaneous 95% coverage under independent bounded
  trajectories within each configuration. Correlation across configurations
  is allowed. Even a perfect sample gives a lower limit below one.
- The eligible option with the lowest sampled mean cycles wins. Ties favor
  fewer physical qubits, then a higher lower limit. Cycle estimates are
  modeled execution times. Only specifying `cycle_ns` enables nanosecond
  estimates. The report includes the 95th percentile, routes, feedback
  summary, replay settings and every candidate's status.
- A null selection with `insufficient_budget` means no footprint fits.
  With `insufficient_fidelity`, no in-budget option passed the statistical
  screen. Neither result rules out solutions beyond the search grid.

## Wide-circuit resource estimates

Use the experimental analytical entry point for static Clifford+T programs
that exceed the six-wire trajectory limit. This path constructs no dense
state or unitary. The simulator and its fidelity optimizer retain their
existing scope. For compound operations such as CCX, first choose an
explicit Clifford+T decomposition.

```python
import flagquantum as fq
from flagquantum.experimental.qec import estimate_surgery_resources

circuit = fq.Circuit(1000)
for wire in range(1000):
    circuit.h(wire).t(wire)
report = estimate_surgery_resources(
    circuit, distance=15, max_parallel=64,
    factory_distances=(7, 15), factory_counts=(64, 8),
    physical_qubit_budget=700000, cycle_ns=1000,
)
print(report["status"], report["cycles"], report["qubits"])
```

The compiler supplies per-wire predecessors after lowering. The dispatcher
processes completions and factory deliveries before gate starts at the same
cycle. It gives the earliest eligible lowered index priority and skips a
waiting T when an independent operation can run. Each gate takes one slot.
The default slot count equals the wire count. Set `trace=True` to include
start and end cycles, wires and source indices. With G lowered operations
and E dependencies, dispatch takes O(E + G log G) time and O(G + E) space.

A Pauli or identity costs one cycle, H costs d and CX costs 5d. An S
injection costs 5d plus the feedback delay. Each T reserves twice that
duration to include a conditional S. Lowered adjoints also pay for their
explicit correction gates. The report gives the dependency-only critical
path, the serial gate sum, actual peak concurrency and the scheduled
makespan. Supply-blocked cycles count elapsed intervals with at least one
free slot and a ready T lacking stock. They can overlap other work.

Factory tuples run from raw inputs to the final outputs. Each 15-to-1
lane consumes 15 states and emits one after six times its code distance
in cycles. For n downstream lanes and m upstream lanes, collect
b = ceil(15n/m) complete upstream batches, discarding any excess. Add
(b - 1) upstream periods and the downstream processing latency to the
upstream first-output time. The new period is the larger of b upstream
periods and the downstream latency. Faster upstream production is paced
to this demand. Each new final batch replaces unused inventory. Counts
cover batches delivered through the last T request, excluding unfinished
work. The model assumes unlimited raw supply, successful distillation,
free distance conversion, all-to-all connectivity and no physical routing.

A tile costs twice its squared distance. Reserve one data tile per wire,
two work tiles per slot, a data-distance inventory tile per final lane,
and 15 upstream-distance staging tiles per downstream lane. Factory
footprints use FifteenToOneFactory. Programs without T gates reserve no
factories or buffers. A budget marks oversized designs as `over_budget`
while retaining the estimate. Timing and space do not imply fidelity.

### Reproduce the wide examples

```sh
python -m examples.qec.surgery_scale --widths 100 1000 --output scale.json
```

Use a new output path. Each adder uses two equally sized registers, a
carry wire and an overflow wire. Each CCX uses the compiler's seven-T
decomposition. The open Ising chain uses four first-order steps of
nearest-neighbor ZZ rotations and transverse X rotations by pi/4.
Data distance is 15, stage distances are 7 and 15, and each final lane
has eight first-stage lanes. Each cycle is modeled as one microsecond.

| Wires | Workload | 1 slot, 1 final lane | 64 slots, 1 final lane | 64 slots, 8 final lanes |
| ---: | --- | ---: | ---: | ---: |
| 100 | Ripple carry | 190391 | 132931 | 129731 |
| 100 | Ising | 193984 | 71893 | 9253 |
| 1000 | Ripple carry | 1938191 | 1351081 | 1318631 |
| 1000 | Ising | 1950784 | 719893 | 90253 |

Entries are predicted cycles. At 1000 wires the three configurations
reserve 471614, 528314 and 673312 physical qubits respectively. The
widest adder reaches its dependency-only critical path in the last
configuration. Further factory throughput cannot shorten that path.

## Selecting routed designs for wide programs

`optimize_surgery_resources` adds budgeted design search to the wide
scheduler. Use it for an analytical comparison. For small circuits that
need a sampled fidelity screen, use `optimize_surgery` instead. The two
error criteria are different.

```python
import flagquantum as fq
from flagquantum.experimental.qec import optimize_surgery_resources

program = fq.Circuit(1000)
for wire in range(1000):
    program.h(wire).t(wire)
report = optimize_surgery_resources(
    program, physical_qubit_budget=8_000_000, error_budget=0.01,
    physical_error=0.001, raw_state_error=0.001, cycle_ns=1000,
)
if report["selected"] is not None:
    choice = report["selected"]
    print(choice["layout"], choice["factory_counts"], choice["cycles"])
else:
    print(report["status"], report["minimum_physical_qubits"])
```

Lower the program once. Compare data distances 23, 25, 27 and 29, up to
16 or 64 simultaneous gates, one or four final lanes, two placements
and five retry plans. Each tuple in `retry_plans` lists the maximum
attempts including the initial attempt, from raw inputs to final states.
The defaults are (4,), (5,), (7,), (5, 2) and (7, 2). Both the number
of levels and the retry limits are configurable. Each upstream stage
has eight times as many lanes and a distance two less than the next
stage, down to three. Without T gates the factory is removed.

### Placement and timing

Data occupy odd row and column coordinates. The grid has ceil(sqrt(n))
data columns and enough rows for all wires, with intervening tracks and
an outer border. Number wires in row order or reverse every other row.
A CX uses the horizontal track above the control and, if required, the
vertical track left of the target. T delivery uses the vertical track
left of its destination from an ideal top-edge distribution bus. Other
operations use local workspaces. Charge d cycles per visited corridor
tile for T delivery and twice that for a round-trip CX. Reserve all
visited tiles for the full gate duration. Shared routes serialize in
lowered order. This policy can delay otherwise independent gates.

Use `trace=True` for the winner's operations. Each corridor entry is
a row-major cell ID, decoded using divmod with the layout width.
`transfer_gate_cycles` sums transfer costs across gates and can exceed
elapsed cycles due to overlap. The score uses the scheduled makespan.

### Retry and error model

Within a stage every lane reserves all its attempts, keeping the first
accepted result in a dedicated tile. Reserve fresh inputs for each
attempt. A cap of a adds a minus one single-attempt periods to the
first-output time and multiplies the period by a. The next stage uses
this updated timing. `raw_state_capacity` counts reserved raw inputs
through the last requested output batch. It is not expected consumption.

The model score is the sum of three terms. It can exceed one.

- `tile_error` sums the Gidney-Fowler logical rate per tile-cycle over
  the full schedule, including idle grid cells, workspaces, inventory,
  staging, retry storage and factory footprints at their own distances.
  Convert each stage's factory footprint to whole tiles, rounding up.
- `retry_exhaustion` sums the rejection probability raised to each
  attempt cap over the lane jobs reserved at all levels.
- `magic_error` multiplies T demand by the final conditional error.
  The illustrative channel assumes 15 independent inputs. It rejects
  exactly one or two faulty inputs and counts all higher weights as
  accepted errors. The next stage uses this conditional error as its
  input rate. Logical tile faults are charged separately.

These are planning assumptions. This proxy does not simulate the
distillation circuit, correlated noise, hardware control, distance
conversion or physical factory-to-bus placement. The error budget
screens modeled costs and cannot certify output fidelity.

Skip schedules above the physical budget. Among remaining candidates
with scores at most the error budget, minimize cycles, then qubits,
then error score. If no candidate qualifies the selection is null.
The status distinguishes an insufficient footprint budget from an
insufficient error budget on the searched grid.

### Reproduce the design search

```sh
python -m examples.qec.surgery_design --output designs.json
python -m examples.qec.surgery_design --error-budget 0.001 --output tighter.json
```

Both commands use the same 1000-wire programs and a limit of eight
million physical qubits. Use fresh output paths. The assumed cycle
duration is one microsecond.

The local runs evaluated 160 designs per circuit and budget before
qubit pruning. All four winners used snake placement and 16 slots.

| Workload | Error budget | Distance | Lanes | Attempts | Physical qubits | Reserved cycles | Score |
| --- | ---: | ---: | --- | --- | ---: | ---: | ---: |
| Ripple carry | 1% | 25 | 4 | 7 | 5406650 | 18652857 | 0.4005% |
| Ripple carry | 0.1% | 27 | 32 / 4 | 5 / 2 | 7024482 | 20143225 | 0.0834% |
| Ising | 1% | 23 | 4 | 4 | 4576218 | 1105733 | 0.4532% |
| Ising | 0.1% | 25 | 32 / 4 | 5 / 2 | 6014770 | 5519269 | 0.0744% |

Pairs in the table list upstream and final stages in order. These
cycle counts include routing and reserved retries. The all-to-all
example above omits those terms and uses different distances.

## Exporting a patch execution plan

Compile a selected wide design with its original static circuit. This
interface targets a patch controller model. It does not produce calibrated
device pulses, execute a decoder or simulate a measurement outcome.

```python
import flagquantum as fq
from flagquantum.experimental.qec import (
    compile_surgery_execution, iter_surgery_instructions,
    optimize_surgery_resources, validate_surgery_execution,
)

c = fq.Circuit(3).h(0).cx(0, 1).t(1).s(2)
design = optimize_surgery_resources(
    c, physical_qubit_budget=1_000_000, error_budget=0.01,
)
plan = compile_surgery_execution(c, design)
print(validate_surgery_execution(plan))
for event in iter_surgery_instructions(plan):
    print(event["gate_index"], event["start"], event["end"], event["op"])
```

From the source checkout, export a selected row of the design benchmark
using new output paths. For an individual optimizer report from a custom
program, also pass `--ir circuit.json` with its original CircuitIR.

```sh
python -m examples.qec.surgery_design --output designs.json
python -m examples.qec.surgery_execution --report designs.json --index 1 \
    --plan ising.json.gz --events ising.jsonl.gz
```

The gzip JSON plan contains the physical tile budget, accepted factory
schedule, row-major data homes, timed gate reservations, repeated check
supports and relative instruction templates. The optional gzip JSON Lines
file contains absolute events sorted by start cycle. Read it with the
plan for the stabilizer tables and logical gate context. Indices start at
zero. The optional traced optimizer result must match the rebuilt schedule.
New design reports bind the compiler schedule identity. Older reports
without this field can be checked against timing, layout and resource
totals but cannot uniquely establish the source program.

### Controller conventions

- Intervals are half-open. A zero-duration instruction is a boundary
  marker. At a shared boundary, finish the previous reservation before
  processing the next gate. Preserve intra-gate instruction order.
- Each workspace slot reserves a local auxiliary and resource patch.
  The first wire is control, the second is the CX target. Move events
  carry the origin and ordered destinations. Step k begins at start plus
  k times `cycles_per_step`. CX moves the control out and back. T draws
  one unique final batch and lane and enters from the ideal supply bus.
  A rejected final delivery aborts execution in this model.
- Each syndrome instruction repeats the named check set once per cycle
  for the stated rounds. Apply the patch set separately on each named
  patch. In merged sets, local blocks of d squared data sites refer to
  control, auxiliary and target or resource in that order. The remaining
  d sites form the bridge. Each check is an axis and an ordered list of
  support indices. The bridge uses the complementary preparation and
  readout basis. The controller supplies extraction and decoding circuits.
- Registers are scoped to `gate_index`. Decode the local merge and split
  history with the auxiliary readout to update Pauli frames. Feedback
  takes the resource Z readout corrected for its decoded X frame. For T,
  `need_s` gates the entire Y injection, including its own feedback.
  Apply Z only when `need_z` is set inside the active branch. False guards
  retain their allotted time. The assumed feedback delay is a parameter.
- The validator checks resource exclusivity, slot capacity, wire order,
  route adjacency, state availability, template integrity, timing and
  budget totals. It cannot certify electrical couplers, syndrome quality,
  spectator storage, factory internals or real-time controller latency.

### Export validation on the 1000-wire designs

| Workload | Model error budget | Gates | Timed events | Reserved syndrome rounds | Feedback events |
| --- | ---: | ---: | ---: | ---: | ---: |
| Adder | 1% | 22955 | 290428 | 3168775 | 16966 |
| Adder | 0.1% | 22955 | 290428 | 3422277 | 16966 |
| Ising | 1% | 23988 | 287824 | 2942160 | 15992 |
| Ising | 0.1% | 23988 | 287824 | 3198000 | 15992 |

The event counts retain repeated measurement rounds and consecutive
move steps as compact instructions. Round counts sum across operations
including conditional reservations and may overlap across slots.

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

### Stratifying by the total number of active mechanisms

For a fixed H, CX and Pauli schedule, use
`estimate_surgery_stratified` to budget each fault count independently.
The example below assumes a one-wire, distance-three plan with two H
gates, ideal Z output zero and the usual PyMatching dependencies including
SciPy.

```python
from flagquantum.experimental import qec

report = qec.estimate_surgery_stratified(
    plan, expected="0", noise=1e-6,
    shots_by_order=(1, 700, 250000, 65536, 8192),
    batch_shots=2048, seed=2041, confidence=0.95,
)
for row in report["strata"]:
    print(row["order"], row["exact"], row["mass"], row["contribution"])
print(report["covered_failure_rate"], report["tail_mass"])
print(report["lower"], report["upper"])
```

Entry k of the budget tuple covers exactly k active independent DEM
mechanisms across all decoder lanes. Repeated uses of a lane have
separate fault coordinates. A joint detector and observable flip from
one mechanism counts once. The model uses the same round assembly and
nominal decoder as the importance sampler. Injection and feedback are
unsupported because the set of active lanes must be fixed. Both
`pymatching` and `native` are supported.

The estimator computes the Poisson-binomial count probabilities with
a separate overflow bin. For deterministic checked outputs, if all
subsets of size k fit the budget, it enumerates them and weights them
by their actual probabilities. The raw failure fraction in such a row
can differ from `conditional_rate`. Otherwise it independently draws
subsets with probability proportional to the product of their odds.
Each order has a separate random stream. Changing one budget leaves
the other orders' samples unchanged. Intrinsically random ideal outputs
are sampled jointly to preserve correlations. Impossible counts above
the mechanism count are omitted and `total_shots` reports actual work.

For exact orders one and two the estimator can precompute each mechanism's
packed detector and logical observable flips. The two-fault replay
combines these masks by XOR before passing the result to the same
window decoder. Shared flips cancel. Both faults retain their own
probabilities, including when they affect different lanes. The
enumerator visits every unordered pair of distinct positive-probability
mechanisms once. It generates only one batch of pair indices at a time.

The row's `packed_effects` flag reports use of this optimization.
If the lookup table would exceed 32 MiB, the estimator uses ordinary
Stim replay with the same enumeration budget. The limit covers the
lookup table alone. Batch buffers and the decoder require additional
memory. Sampling and exact higher orders continue to use Stim replay.

During stratified replay, PyMatching can consume complete records
directly in little-endian packed form when every round has a multiple
of eight detectors. This applies to both Stim output and precomputed
effects. The decoder inspects only the current window and uses the
same commit boundaries as the round stream. It skips rows with zero
syndrome in that window and applies corrections to future endpoints
in a private packed copy. Multiple toggles in one byte accumulate by
XOR. Active isolated detectors still raise an error. Unaligned rounds
use the ordinary PyMatching round stream.

With `matching_backend="native"`, the Sparse Blossom packet reader
accepts packed records even when rounds cross byte boundaries. Each
batch starts a fresh syndrome stream. Batches of the same program in
one estimate reuse the native matcher and its bounded window cache.
The handle is private to the estimate and is rebuilt on resume. These
optimizations are independent of the `packed_effects` flag.

For CPU parallelism within a batch, set `decoder_workers` from 2 to 10
with native matching. For example, keep the sampling batch fixed while
varying the decoder thread limit.

```python
report = qec.estimate_surgery_stratified(
    plan, expected="0", noise=1e-6, shots_by_order=(1, 256, 256, 2048, 65536),
    matching_backend="native", decoder_workers=4, batch_shots=2048,
    certify_triples=True, seed=2041,
)
```

The default is one worker. The caller draws faults and builds detector
records in the original order. Workers decode contiguous trajectory
ranges with independent native matchers and window caches. The caller
joins predictions in row order before updating the logical frame. Each
parallel range contains at least two shots to preserve the native
multi-shot matching path. Batches below four shots run on the caller.
Threads are reused across batches and joined before the estimate exits.

The report includes `decoder_workers` only for parallel requests. It is
a limit, not a count of active cores. Additional matchers can increase
memory use, and small batches may run faster serially. Keep the same
`batch_shots` when resuming a checkpoint. The worker limit may change
because it affects only decoding after random draws.

#### Experimental Apple GPU matching

For short, byte-aligned windows, use the Metal device with the native
backend. This requires a PyTorch build with `torch.mps.compile_shader`,
an available Apple GPU and the native Sparse Blossom extension. The CPU
remains the default.

```python
report = qec.estimate_surgery_stratified(
    plan, expected="0", noise=1e-6, shots_by_order=(1, 256, 256, 2048, 65536),
    matching_backend="native", decoder_device="mps", decoder_workers=4,
    batch_shots=2048,
    certify_triples=True, seed=2041,
)
print(report["decoder_records"], report["decoder_fallback_records"])
```

Use a compatible plan such as a distance-seven two-H execution with
window 9 and commit 3. The counts refer to lane records processed in
this invocation, including any pilots. A resumed estimate excludes
previously completed stages from these two counters.

On Metal, `decoder_workers` limits the CPU threads for unresolved
records. The default is one. With the default synchronous schedule, the
caller keeps small retries local. For at least
96 unresolved records and multiple workers, the estimator splits the
retries into contiguous groups of at least 48 records. The pool reuses
a private matcher per thread and scatters predictions back to the
original positions. Changing this limit on resume preserves sampling
and does not count a retried record twice.

Set `decoder_pipeline=True` with `decoder_device="mps"` to overlap
CPU retries for one batch with sampling and Metal matching for the
next. For example, keep the same estimator options as above and add
the pipeline flag.

```python
report = qec.estimate_surgery_stratified(
    plan, expected="0", noise=1e-6, shots_by_order=(1, 256, 256, 2048, 65536),
    matching_backend="native", decoder_device="mps", decoder_workers=4,
    decoder_pipeline=True, batch_shots=2048, certify_triples=True, seed=2041,
)
```

The caller runs the Metal kernel and reads its result before submitting
the unresolved rows to the native worker pool. Even a single retry
group can run in the background. At most two batches are in flight.
The estimator applies frames in input order and drains pending work
at the end of each sampling group before interval updates or checkpoint
writes. A retry error propagates to the caller. A restart can switch
the pipeline on or off without changing the random streams. The report
includes `decoder_pipeline=True` only when enabled.

Allow memory for a second batch of lane records and predictions.
Single-batch groups cannot overlap. Measure both schedules for your
workload as scheduling costs can outweigh the savings.

The CPU precomputes shortest paths for each clipped window using the
native integer cost scale. Each path carries the XOR of committed
observable labels and future detector toggles. A Metal thread processes
one trajectory in causal window order. Within each connected component
of the graph without the shared boundary, it minimizes over pairings by
subset dynamic programming. Pair paths can pass through the boundary,
and an odd defect count adds a boundary endpoint. A tie with conflicting
frame updates, an unresolved cost, more than eight defects in a component
or more than 32 defects in a window sends the original trajectory back
to native CPU decoding. The fallback starts with an unmodified record.

Unsupported graph shapes raise an error. Each detector round must
contain a multiple of eight bits. The implementation supports 1 to 30
observables and positive quantized edge weights. In each window the
observable bits followed by the span of carried detector positions from
the commit cut must fit in 64 bits. The sum of squared window sizes
(including one boundary per window) is capped at four million pair
entries per program. Each entry occupies 16 bytes on device.

Measure end-to-end time including table preparation, GPU transfers,
CPU fallback and sampling. Large batches can amortize dispatch costs.
Compare against native CPU decoding with the same sampling configuration
and inspect the fallback fraction before selecting a device.

#### Automatic decoder selection

Set `decoder_device="auto"` with native matching to select CPU, CUDA
or Metal. The default remains CPU. Explicit devices retain their original
requirements and never switch to another device under this policy.

```python
report = qec.estimate_surgery_stratified(
    plan, expected="0", noise=1e-6, shots_by_order=(1, 32, 32, 64, 1048577),
    direct_four=True, batch_shots=8192, seed=2041, matching_backend="native",
    decoder_workers=4, decoder_device="auto", decoder_pipeline=True,
)
print(report["decoder_device"], report["decoder_auto_reason"],
      report["decoder_auto_cpu_records"])
```

The initial policy targets a single deterministic lane with a successful
directed fourth-order partition. It counts the fixed fourth-order budget
and the fifth-order budget if the fifth-order partition succeeded.
Adaptive reallocation, sequential stopping, other layouts and unavailable
accelerators stay on CPU. A requested pipeline runs only when an accelerator
is selected. Operator selection remains independent and explicit.

| Device | Minimum batch size | Minimum directed rows with cached tables | Minimum directed rows without cached tables |
| --- | ---: | ---: | ---: |
| CUDA with Triton | 2,048 | 65,536 | 1,048,576 |
| Metal | 8,192 | 65,536 | 1,048,576 |

These are conservative heuristics informed by H800 and Apple M5 runs,
not guaranteed crossover points. The cache check does not build tables
or change hit counters. A CPU choice leaves an empty accelerator cache
empty. Use an explicit GPU call to warm a smaller recurring workload.
Automatic selection does not enable optional FlagOS or FlagGems providers.

`decoder_device` reports the initial choice. `decoder_auto_reason` reports
the initial decision, such as `small_workload`, `cold_tables`,
`cached_tables` or `large_workload`. Before each directed batch, if at
least 2,048 records have been submitted and at least 25% have required
native retry, the remaining directed batches go straight to CPU.
`decoder_auto_cpu_records` counts these bypassed rows only. They are
excluded from `decoder_records` and `decoder_fallback_records`. A run
that starts on CPU reports zero bypassed rows. The retry guard is a
heuristic and does not persist across estimates. Kernel execution errors
propagate to the caller.

#### Reusing directed sampling preparations

For directed single-wire, single-lane requests, `estimate_surgery_stratified`
reuses the flattened detector error model and byte-padded probabilities
by compiled program identity. Each call gets independent copies. A second
entry stores fault-count masses and the overflow probability by program
and initial cutoff. Changing the cutoff reuses the model. Plan validation
and schedule dispatch still run on every call.

For deterministic outputs with a sampled fourth order, the estimator
also reuses host preparations for directed sampling. A certificate and a partition occupy
separate entries. The partition includes the packed effects and the
conditional fourth-order and optional fifth-order distributions.
Calls with and without `bound_eight=True` can reuse the same base
partition. Each proof request still consults the independent eight-edge
proof cache. On success the estimator binds the residual to a private
view and updates the fourth- and fifth-order weights. The original
partition stays unchanged. A failed proof can be retried.

The certificate key uses the compiled program identity, matching backend,
window, commit and a digest of the mechanism probabilities. Recompiling
or restoring a program creates a new identity tied to its circuit and
graph. The partition also distinguishes effective length-eight splitting,
support bounds, refinement mode and fifth-order sampling. Changes to
shot budgets can change these choices. Seeds and batch sizes do not
identify a preparation. Calls retain independent generators, decoder
state, mutable report fields and counters. CUDA sampling uses a separate
device cache for conditional tables.

```python
info = qec.surgery_cache_info()
host = info["preparations"]
print(host["entries"], host["bytes"], host["hits"], host["waits"])
```

The shared LRU retains at most 16 entries and 128 MiB of estimated
host data. Accounting includes Python payloads and NumPy backing arrays,
counting shared storage once within each entry. The native Stim model
estimate adds 128 bytes per instruction and the length of its text
representation. This is an estimate of retained data, not a process
memory limit. Accounting excludes cache
bookkeeping, transient builds, live references after eviction and device
allocations. Oversized entries serve the current request without being
retained. Concurrent requests for one key share one build. Exceptions
are propagated to waiters and the next request can retry. Calling
`qec.invalidate_surgery_cache(version=info["version"])` also releases
this layer. The preparations themselves are never written to disk.

#### Reusing CUDA sampling tables

With `sampling_device="cuda"`, repeated estimates automatically share
read-only sampling tensors for the same host partition key and concrete
CUDA device index. Torch and Triton can use the same tensors across
changes of seed, batch size and pipeline settings. Each call still creates
its own generator and record counter. A hit skips conditional CDF
construction and the upload of sampling data, including the packed
effects and length-eight tables. Other decoder transfers can still occur.

```python
info = qec.surgery_cache_info()
sampling = info["sampling_tables"]
print(sampling["hits"], sampling["misses"], sampling["bytes"])
```

The ordinary sampling LRU holds at most eight entries and 128 MiB of tensor
storage across all CUDA devices, independently of host preparations and
matching tables. The four length-eight path distributions share the same
compact layout for Torch and Triton. Each row stores only the first edge
at each distinct positive cumulative probability. Normalization happens
before compaction to preserve the original double-precision thresholds
and right-sided search results. Rows with no completion mass are empty.
A large mixed-order partition can evict other entries.
Oversized tables are usable by the current estimate without retention.
Concurrent misses for one key share one build. Uploads finish before
publication, and each consumer records its stream on the shared tensors.
The budget excludes temporary allocations, allocator reserves and tensors
still used by active estimates after eviction. To release this cache
along with the other local layers, call
`qec.invalidate_surgery_cache(version=info["version"])`.

Successful eight-edge proofs use a separate CUDA sampling cache.
`info["proof_sampling_tables"]` reports its occupancy and lookup counts.
It retains up to two complete sets of tensors with a combined limit of
384 MiB per process across all devices. The key includes the identity
of the live host proof, the base partition, the concrete device and
the sixth-order sampling mode. A replacement proof cannot retrieve a
retired proof's tensors. Eviction from the host proof cache can leave
the old device entry resident until its own eviction or invalidation.

For a process pool each worker maintains its own caches. Statistics
and in-memory invalidation apply to the calling process. Close the pool
to release all worker allocations. CUDA allocator reservations can
outlive individual tensors.

#### Reusing accelerator matching tables

Metal and Triton reuse immutable pair distances, correction masks and
window plans across calls to `estimate_surgery_stratified` in one process.
Each call still checks the requested runtime and creates its own decoder
state, native retries and counters. The cache key includes the full
decoding graph (including probabilities and labels), ordered detector
widths, window, commit and concrete device type and index. Equivalent
graphs can share tables across seeds, batch sizes and pipeline settings.
When the window strictly exceeds the number of rounds, only the final
cut runs. Such schedules share a table for any valid commit size. A
window equal to the number of rounds can still commit a prefix and
keeps its own key. Automatic routing uses the same rule as replay.

The optional native Sparse Blossom extension builds shortest-path
tables on the CPU before upload. The builder releases the GIL during
the search and preserves integer costs, frame differences and tie
ordering. If the extension or its path builder is unavailable, the
Python search constructs the same packed format. Rebuild the extension
after upgrading to enable the faster builder. This optimization leaves
the matching device, retry policy and Triton compilation unchanged.

```python
info = qec.surgery_cache_info()
tables = info["accelerator_tables"]
print(tables["hits"], tables["misses"], tables["waits"], tables["bytes"])
```

The process holds at most eight entries and 128 MiB of pair and plan
tensors in total across devices. The least recently used entries are
evicted first. This budget excludes graph keys, temporary allocations,
allocator reserves and tensors held by active estimates after eviction.
Concurrent lookups of the same key share one build. Waiters are counted
separately. Failed builds are not retained.

`qec.invalidate_surgery_cache(version=info["version"])` releases the
current version's cached tables along with other surgery cache layers.
It also prevents unfinished builds from repopulating that generation.
Existing callers can finish with their original tensors. Statistics
remain cumulative. Device tables are never written to disk. If a cache
directory is configured, changing the directory or rotating its version
generation prevents reuse of earlier entries.

#### Experimental Triton matching

Set `decoder_device="cuda"` for the Triton kernel on the current PyTorch
CUDA device. PyTorch ROCm builds also use the CUDA device interface.
This path needs a compatible accelerator, the optional Triton runtime
with `triton.language.gather`, and the native Sparse Blossom extension.
It does not automatically select a different device. CPU and Metal
estimates do not import the optional kernel.

```python
report = qec.estimate_surgery_stratified(
    plan, expected="0", noise=1e-6, shots_by_order=(1, 256, 256, 2048, 65536),
    matching_backend="native", decoder_device="cuda", decoder_workers=4,
    decoder_pipeline=True, batch_shots=2048, certify_triples=True, seed=2041,
)
print(report["decoder_records"], report["decoder_fallback_records"])
```

Triton shares Metal's 32-defect window limit, native weight scale and
checkpoint rules. The first kernel handles components of up to eight
defects. If it encounters nine to fourteen defects, it marks the trajectory
for GPU replay. A second kernel on the same stream reads the markers
and restarts only those rows from the original packed input. Replaying
from the first window reconstructs earlier frame updates and detector
toggles without copying intermediate state to the CPU. Each launched
kernel runs one program per row. The replay kernel shares one matching
loop across component sizes and selects the number of candidate groups
at runtime. Unused pairs occupy padding slots and contribute zero cost.

A prefix sum gathers defects by component, adding a boundary endpoint
for odd counts. For one or two defects the kernel reads the only
possible pair directly from the path table, including its ambiguity
flag. Three to eight defects use the 105 perfect matchings on eight
slots. Unused slots may pair only with each other. For nine or ten
defects, Triton tries each of nine partners for the last slot and
evaluates the same 105 patterns on the remaining eight slots. This
covers all 945 matchings. For eleven or twelve defects it first chooses
one of eleven partners for slot 11, then matches the remaining ten
slots. The kernel evaluates all 10,395 matchings in 99 groups using
the same eight-slot pattern table. For thirteen or fourteen defects,
slot 13 has thirteen possible partners. Matching the other twelve
slots for each choice covers 135,135 matchings in 1,287 groups.
The kernel compares costs and frame updates across groups, so equal-cost
optima with conflicting frames remain unresolved. Components above
fourteen defects retry on the CPU. Metal retains its
eight-defect component limit.

For multiple windows, a third Triton kernel revisits unresolved rows.
A single cut has no later window in which distinct frames could merge.
The host checks the plan length and skips compilation and launch of
this kernel for single-cut plans without synchronizing the device.
This tie replay handles components with at most twelve defects. It keeps
up to three distinct minimum-cost frame updates, including
observable labels and future detector toggles. Two paths can disagree
at one window and still produce the same final prediction. Each incoming
state advances independently. Equal states merge after each window.
The kernel accepts only a unique final frame. A fourth distinct candidate,
unreachable matching, size overflow or unresolved final tie sends the
original packed row to the native CPU decoder. Metal still retries ties
directly on the CPU.

For single-lane counts on CUDA, only observable 1 affects the final
X frame. The matcher can omit detector components that cannot change
that observable. It follows physical detector edges across the entire
graph, including edges that carry corrections to later windows. The
shared boundary can absorb defects independently. A component is kept
if any edge can toggle observable 1 or any visible detector lacks a
finite path to the boundary in any window. The matching table cache
accounts for both device and host copies of the packed mask.

The full two-observable table has two hard representation limits. It
may contain at most 4,000,000 packed pair-table rows in total, and a
future-detector carry must fit below bit 64 of the native table word.
Crossing either limit on a CUDA two-observable matcher activates the
experimental split-table path.

The split path partitions the physical detector components into the
components that can change observable 1 and their complement. Each
view keeps the original detector order. Only possible window starts
and the end of the record need byte alignment. A window may end
inside a byte because both matching passes mask out later bits.
The two views are disjoint and together
cover every physical detector. If either view would have an empty
detector round, the split is rejected. The same 4,000,000-row budget is
shared by both views. Each split window stores one triangle including
the diagonal. Reversing an undirected path preserves the cost and
the set of possible XOR frame updates. The virtual boundary is the
last endpoint. With `n` endpoints including that boundary, each window
uses `n * (n + 1) // 2` rows plus ambiguity metadata. The host still
builds a square scratch table per window, subject to a 4,000,000-entry
limit on its dense part. Unsplit tables retain their square layout.

For a distance-eleven H-Z-H plan with 24 rounds of 60 detectors per
view, a final-only window uses 2,077,922 rows before ambiguity metadata.
The square layout would require 4,152,962 rows. Both `window=25, commit=3`
and `window=18, commit=8` fit the split budget for this example.

For the distance-eleven two-Hadamard example below, a streaming
alternative is `window=17, commit=7`. The first cut commits seven
rounds and the final cut decodes the remaining sixteen. In each view,
the first 420 projected bits occupy 424 bits after alignment. The two
windows span 1,024 and 960 bits. The shared triangular requirement is
`1025 * 1026 + 961 * 962` rows, plus ambiguity metadata. The table
budget and certification are independent checks. A shorter window
can require more tables because overlapping cuts repeat detectors.

A full decode runs both projections on the current CUDA stream and XORs
their final frame predictions. An ambiguity or unreachable matching in
either view marks the complete row for a native CPU retry from the
original unpacked record. A single-lane count runs only the view that
can change observable 1 and skips the complementary launch. The other
view is still checked when the tables are built, so it cannot hide an
impossible syndrome that would make that optimization unsound.

CPU retries start from the original records. For CUDA single-lane
counts, native multi-shot decoding solves components independently,
so the retry worker applies the same mask to a private copy. The
decoder keeps the full graph, weight quantization, edge order and
window schedule. A single retry from a larger batch retains the two
copies used to preserve multi-shot semantics. A true single-shot solve
can combine components and keeps all detectors. Full predictions also
keep all detectors. The host mask only reduces retry work and does
not affect which rows are sent back by the device.

For projected CUDA counts with at least 4096 records per batch and
up to 256 detector bytes per record, matchers can reuse native decisions
across estimates, including runs with different seeds. The split path
raises this width to 512 detector bytes. On the first eligible CPU
retry, a cold matcher allocates a table on the GPU. It stores the
projected detector bytes and the predicted observable 1 bit. A
subsequent unresolved row must match every projected byte before the
GPU can use that bit. Hash collisions can evict entries. The current
record supplies its own actual frame and baseline. Full predictions
and small batches bypass this table.

Sharing requires the same process, device, CUDA stream, decoding graph,
round widths, window, commit length, edge budget and projection mask.
A matcher skips its attached table on other streams. A row hit counts
as a device decision. CPU retry counts can vary with device assignment,
previous estimates and when prior batches finish. Misses still use the
native decoder, including its handling of equal-cost choices.

Each table has 32,768 slots and an array of writer indices. At 90
detector bytes these tensors use 2.97 MiB. The process retains up to
four tables within a separate 16 MiB LRU budget. The
`decision_tables` entry in `qec.surgery_cache_info()` reports table
lookups and retained tensor bytes. Its hit count measures table reuse,
not individual row matches. Calling `qec.invalidate_surgery_cache`
with the current version clears local cache references. Active matchers
can finish with tables they still hold, even after eviction. Persistent
workers have their own caches, released when the pool closes.

The shared path table stores one representative frame for each pair
and up to two XOR differences from that frame. A single difference
that fits in 31 bits stays in the ambiguity field. A wider difference
or a pair of differences uses one extra row in the same window table.
These rows count toward the table limit and cache size. An overflow
marker records more than three distinct optimal path frames.

Equal-cost matching alternatives contribute a union of possible frames.
Independent paths in one matching instead combine by XOR. For example,
two independent paths with the same three choices can produce four
distinct results. In that case replay falls back to native decoding.

For 512-slot matching blocks on NVIDIA compute capability 9.0, the
three matching passes use two warps per program. Other block sizes
and targets keep four warps. The block still covers the same detector
slots and matching candidates.

The split-table path is experimental evidence for the two-observable
CUDA workflow in this guide. It does not establish universal support
for arbitrary detector graphs, hardware timing, or production-level
fault tolerant quantum computing. A CPU result remains semantic
validation and is not device-performance evidence.

For a device check, run
`python -m pytest -q tests/qec/test_surgery_triton.py -m gpu`
with interpreter mode disabled. Check for skipped tests and compare the
full output against the native CPU reference before timing a new target.
In a separate process, use
`TRITON_INTERPRET=1 python -m pytest -q tests/qec/test_surgery_triton.py -k interpreter`
for CPU semantic checks. The estimator rejects interpreter mode for
a device request. Offline compilation and interpreter tests provide no
device throughput measurements.

#### Parallel directed fault sampling

On a certified directed fourth-order partition, set `sampling_workers=4`
in `estimate_surgery_stratified` to prefetch fault IDs on four CPU
threads. The same pool handles directed fifth-order and length-eight
draws when available. Ordinary draws and exact strata are unchanged.
This option works independently of the decoder device and retry pool.

The default (`0`) preserves the original per-group stream and report.
Values from 1 to 32 select `sampling_stream="directed-batch-v1"` and
report the requested `sampling_workers`. Use 1 as the inline reference.
Each batch has a separate generator keyed by seed, order, pilot or
inference stage, subgroup and batch index. A fixed seed can therefore
give different results when switching from zero to a positive value.
Keep the batch size and stream mode fixed for checkpoint resume.
Changing between positive worker counts preserves draw order, including
partial final batches, and permits reuse of the same checkpoint.

The sampler queues at most twice the worker count in batches, separate
from decoder queues. Budget host memory for those IDs and concurrent
rejection draws. Thread contention and small groups can limit throughput.

#### Experimental single-device CUDA fault sampling

To sample, pack and decode on the current CUDA device, pass these options
to `estimate_surgery_stratified` with an eligible distance-seven plan:

```python
report = qec.estimate_surgery_stratified(
    plan, expected="0", noise=1e-6,
    shots_by_order=(1, 32, 32, 64, 65537, 196608),
    direct_five=True, batch_shots=8192,
    matching_backend="native", decoder_workers=4,
    decoder_device="cuda", decoder_pipeline=True, sampling_device="cuda",
)
```

For fourth order alone use `direct_four=True` and omit the final budget.
The sampler requires a certified single lane with two observables and a
directed partition for orders four and five when requested. To sample
order six, keep `direct_five=True` and append a seventh budget entry,
for example `shots_by_order=(1, 32, 32, 64, 65537, 196608, 262144)`.
Leave `sampling_workers` and `effect_backend` at their defaults.
For adaptive allocation or staged stopping, supply an explicit
`decoder_devices` tuple, even for a single GPU. CUDA can extend the
cutoff through order six with `auto_extend=True`. Higher automatic cutoffs and
checkpoint resume still require CPU sampling. The fixed distance-eleven
case below can explicitly sample order seven. Incompatible options raise an error.

The host prepares conditional CDFs and the packed effect table. A private
Torch generator draws double precision uniforms on the device. Tensor
operations select window proposals, reject invalid edge sets, sample
length-eight paths and resolve parallel mechanisms. Fifth-order draws
include the mixture with one invisible mechanism. Device indexing and
XOR pack the effects directly for the decoder. Rejection and variable
mixture sizes still synchronize with the host. Ambiguous syndromes use
native CPU retries. The length-eight sampler stores four compact double-precision
CDFs with per-state offsets and original edge indices, in addition to
the transition table.

By default, order six samples the full distribution conditional on exactly six
faults. Each distinct mechanism subset has weight proportional to the
product of its six odds. The host builds six normalized suffix tables
from the same recurrence used for CPU draws. The device uses independent
double-precision uniforms to select increasing mechanism indices by
inverse CDF, including mechanisms with no visible effect. The sampler
skips zero-probability entries. Both kernels use Torch for these draws.
The Triton path fuses the six effect lookups and XORs. The sixth-order
row has one failure count and no directed subgroups.

#### Refining fourth-order CUDA draws

Both the estimator and the single-host process pool accept
`refine_four=True` for the first-edge compatibility test and
`refine_four="pair"` for the additional second-edge test. The
conditional index selected by `"direct"` remains CPU-only. Use
`bound_eight=True` independently to exclude certified corrections
from the length-eight group. For example, inside a CUDA pool:

```python
report = pool.estimate(
    plan, expected="0", noise=1e-6, seed=2041,
    shots_by_order=(1, 32, 32, 64, 209715201),
    batch_shots=100000, sampling_kernel="triton",
    direct_six=True, refine_four="pair", bound_eight=True,
    target_width=1e-19, auto_extend=True,
)
print(report["paired_four"], report["bound_eight"], report["target_met"])
```

The host computes the same proof and subgroup masses as in CPU
sampling. Inspect the returned flags to check which tests succeeded.
The device draws either three successors of the first edge or two
successors of a pair starting at the same detector. It excludes overlap
before resolving parallel mechanisms. The Triton kernel filters and
compacts projected proposals in draw order. For a successful eight-edge
proof the device selects a surviving word by its cumulative weight and
resolves all four original mechanisms conditionally. The same restrictions
apply to lifted fifth- and sixth-order draws.

Each device stores its own tables. A successful eight-edge proof adds
16 bytes per surviving word. A hit in the proof sampling cache skips
uploading the residual. First use and cache misses still pay setup costs. Compare complete estimates at the same
width target. For staged runs the pool also accepts `tilted=True` or
`tilted="multiscale"` to use the corresponding odds tests.

#### Certifying the leading order at distances nine and eleven

For a single deterministic two-observable lane, fixed budgets can
extend the triple certificate. Use a two-Hadamard plan at distance nine
or eleven and choose a window wide enough for the proof. The example
uses a full record at distance eleven. For the same circuit and noise,
try `window=17, commit=7` for two cuts and check the certificate again.

```python
d = plan["distance"]
k = (d + 1) // 2
report = qec.estimate_surgery_stratified(
    plan, expected="0", noise=1e-8, matching_backend="native",
    window=11 if d == 9 else 24, commit=3, seed=2041,
    direct_five=True, direct_six=(d == 11),
    shots_by_order=(1,) + (8,) * (k - 1) + (65536,),
    batch_shots=4096, sampling_device="cpu",
)
print(report["triple_certificate"].get("corrected_through"))
print(report["strata"][k].get("subgroups"), report["upper"])
```

Each cut must separate the commit from unseen detectors by more than
`2*t` edges. Distinct boundary labels must also be farther apart than
`2*t`. Every window must satisfy `t * max_cost < (t + 1) * min_cost`
with a numerical margin. A successful extension records
`corrected_through=t` and uses the zero-fault reference through that
order without consuming samples. The code distance alone cannot certify
a particular decoder, noise model or window schedule.

When the checked component has shortest boundary paths of length
`2*t + 1`, the sampler counts each distinct set of `t + 1` edges on
such a path once. Its complement is correctable, so `path_flip` has
the opposite logical outcome. Fewer distinct visible edges give
`corrected`. Only `residual` consumes draws. Its confidence interval
and the unsampled higher-order tail still contribute to the upper bound.
A zero residual count does not establish a zero failure probability.

CPU sampling remains the default. For one GPU, set
`decoder_device="cuda"` and select the proposal device separately.

| Sampling device | Leading-order residual | Effect packing |
| --- | --- | --- |
| `cpu` | NumPy on the host | NumPy by default |
| `cuda` | Torch on the decoder device | Torch or fused Triton XOR |

For fixed CUDA sampling, end the budget at the leading order or append
one ordinary order. To spend 131,072 draws across both orders, replace
the budget in the example with
`shots_by_order=(1,) + (8,) * (k - 1) + (126976, 4096)` and set both
`sampling_device="cuda"` and `decoder_device="cuda"`. Keep
`direct_six=(d == 11)`. At distance nine this samples all of order six
conditionally on six faults. At distance eleven it does the same for
order seven. The suffix CDF includes hidden and parallel mechanisms,
excludes zero-probability padding and selects distinct mechanism IDs.
The additional order has its own random stream.

To evaluate the tradeoff, add `tail_mass` to the sum of the stratum
upper contributions, capped at one. The new order replaces part of the
tail with a confidence interval. Both sampled rows now share the error
budget, so the leading interval can widen even with unchanged samples.
Compare complete bounds at a fixed cost before choosing a cutoff.


The CPU still certifies the lane and computes exact masses. The GPU
draws visible mechanisms by odds, rejects repeated projected edges and
shortest-path subsets, then passes packed effects directly to the decoder.
Here `sampling_kernel="triton"` only fuses packing. Compare distributions
across CPU and CUDA, as their random streams differ.

Check `sampling_records` against the total draws across sampled orders. For this device path,
`resident_detector_records` includes retries and `device_counted_records`
excludes them. Check `decoder_fallback_records` for native retries across
all orders, including the reference. Adaptive budgets, target widths and
multi-device decoding retain their existing partitions. Missing proofs
can leave order five on ordinary CPU draws. CUDA sampling requires a
supported directed partition and fails if none is available.

#### Directing sixth-order samples to unresolved cases

Set `direct_six=True` on `estimate_surgery_stratified` or
`SurgeryProcessPool.estimate` to request the fifth-order partition and
sample only the unresolved part of order six. The distance-eleven
case above can certify order five in full with fixed budgets. The
construction below requires a certified fifth-order partition and
supports fixed budgets, pilot allocation and staged stopping, including
automatic extension to order six. For example:

```python
report = qec.estimate_surgery_stratified(
    plan, expected="0", noise=1e-6, direct_six=True,
    shots_by_order=(1, 32, 32, 64, 65537, 196608, 262144),
    batch_shots=8192, matching_backend="native",
    decoder_device="cuda", decoder_devices=(0, 1), sampling_device="cuda",
)
print(report["directed_six"], report["strata"][6]["subgroups"])
```

A visible mechanism projects onto the detector component carrying the
checked observable. Given six faults, three or fewer visible mechanisms
are covered by the triple certificate. Four visible mechanisms can be
paired with two distinct invisible ones, and five with one. The sampler
uses the existing fourth- and fifth-order proofs for those projections.
It keeps every six-visible subset in the sampled group. The relative
weight of a projection includes the sum of products of odds over its
possible invisible extensions.

The three subgroups are `path_flip`, `residual` and `corrected`.
Only `residual` consumes samples. Its mixture probabilities follow the
conditional mass of each remaining class. Its failure count is a binomial
observation within that group. Use the weighted `conditional_rate` and
interval of the whole row to interpret order six. Dividing the raw
failure count by the row budget ignores the two exact contributions.
A smaller sixth-order interval may have little effect on the overall
width when other orders dominate. Mixture selection also adds work.

#### Triton sampling kernels

Set `sampling_kernel="triton"` alongside `sampling_device="cuda"` to
fuse conditional binary searches, edge projection, ordering and rejection
tests for each proposal batch. A second kernel follows all four transitions
of a length-eight path and resolves the mechanism for each selected edge.
The default `sampling_kernel="torch"` uses the original tensor operations.
Both paths use the same Torch uniform draws and preserve the order of
accepted candidates. The Triton sampler computes a prefix sum within
each tile of 128 proposals and uses cumulative tile counts to compact
the accepted rows in order. At low acceptance, consecutive draws can
reach the same proposal limit. The Triton sampler groups up to four
such rounds, retaining each original random draw and reading the last
two cumulative counts together. The penultimate count verifies that
the final draw still needed the full limit. If the draw should have
shrunk or sampling should have stopped, the sampler restores its private
generator and repeats the first round alone. This trades temporary
storage for fewer host waits. Other rounds read one count at a time.

A stable sort groups fifth-order
mixture rows and transfers both group boundaries together. A Triton
kernel gathers and XORs all four or five packed effects in one launch
per batch without materializing intermediate packed rows. The single-lane
CUDA decoder uses the retry count
already returned by its summary for fixed-size retry selection.
The fused path requires Triton and incurs a first-use compilation cost.
Its report adds `sampling_kernel="triton"`.

Without `decoder_devices`, the report identifies
`sampling_stream="torch-cuda-group-v1"`.
`sampling_records` excludes the exact baseline included in
`decoder_records`. Keep the software stack, hardware, seed and batch size
fixed for repeatability. CPU and CUDA streams differ. To check decoder
parity, capture the sampled mechanism IDs and replay those same batches
on CPU as in [the device sampling tests](../../tests/qec/test_surgery_device_sampling.py).

#### Experimental directed replay across local CUDA devices

Pass a nonempty tuple of distinct visible CUDA indices to
`decoder_devices`. For example, use a deterministic single-wire plan
at distance seven with two Hadamard gates.

```python
report = qec.estimate_surgery_stratified(
    plan, expected="0", noise=1e-6, seed=2041, direct_four=True,
    shots_by_order=(1, 32, 32, 64, 1048577), batch_shots=8192,
    matching_backend="native", decoder_device="cuda",
    decoder_devices=(0, 1), decoder_pipeline=True, decoder_workers=4,
)
print(report["decoder_distribution"]["shards"])
```

This path requires NumPy effects and a successful directed fourth-order
partition with one final lane and two observables. It also distributes
directed fifth-order batches when enabled. By default the caller draws mechanism
IDs from the per-group stream. Device threads receive disjoint batches
in round-robin order, gather packed effects on the host and match on their
assigned devices. The caller sums integer failures before computing group
rates and confidence bounds. Changing the device tuple leaves the draw
order and batch boundaries intact. Keep the same seed and batch size
for parity checks. Ordinary groups and the zero-fault baseline use CPU.

For device-local sampling, add `sampling_device="cuda"` and optionally
`sampling_kernel="triton"` to the example above. Each device draws
mechanisms, packs their effects, decodes and counts failures locally.
The host collects counts and processes unresolved records. Proposal
counts and mixture boundaries still require host synchronization.
Each device retains its own sampling and matching tables.

An explicit device tuple, including `(0,)`, selects
`sampling_stream="torch-cuda-batch-v1"` with CUDA sampling.
A private generator is seeded by the run seed, order, subgroup and
batch index. Rejections in one batch cannot shift another batch's draws.
To compare runs, keep the GPU model, software, seed and batch size fixed.
Change only the tuple of indices. Omitting the tuple preserves the
original single-device group stream and can produce different samples.
The total and per-shard `sampling_records` exclude the exact baseline,
as does `decoder_records` for explicit device tuples.

The implementation uses one host process, one submission thread per
device and a shared native retry pool bounded by `decoder_workers`.
Within one estimate, all devices reuse the compiled program's graph
topology for CPU retries. Each CPU thread keeps its own native matcher
across batches from different devices. Each retry creates a fresh
syndrome stream. Device counters and batch ownership remain separate.
At most one batch per requested device is outstanding on average, or
two with pipelining. With multiple explicit devices, CUDA sampling and
`decoder_pipeline=True`, each device can start its next assigned subgroup
without waiting for the other devices to finish the preceding one.
This includes the transition from fourth to fifth order. Only range
descriptors are queued ahead of time. Each device still processes batches
in its original order and the host reduces results in subgroup order.
A short group can leave some devices idle. All
devices retain full matching tables. Device indices are local to the
visible set and can be reordered. The API rejects invalid indices and
does not select a replacement device after failure.

`decoder_records` and `decoder_fallback_records` aggregate directed rows
and native retries for this invocation. `decoder_distribution` reports
one process, the data-parallel ownership model and each device's batch,
record and retry counts. No distributed process group is required.
A larger device count does not increase the maximum supported graph
size. Host draws, memory transfers, retry work and setup can limit
throughput. Measure a single-device tuple first using the same total
workload and compare complete estimates before interpreting timings.

#### Reusing CUDA processes for directed estimates

For repeated runs, the experimental `SurgeryProcessPool`
starts one Python process per visible CUDA index you supply. The regular
estimator keeps its single-process default. Run this example in a Python
file with an importable main module. The guard prevents spawned workers
from starting their own pools.

```python
import flagquantum as fq
from flagquantum.experimental import qec


if __name__ == "__main__":
    circuit = fq.Circuit(1).h(0).h(0)
    resources = qec.optimize_surgery_resources(
        circuit, distances=(7,), parallelism=(1,),
        physical_qubit_budget=100000, error_budget=0,
        physical_error=0, raw_state_error=0,
    )
    plan = qec.compile_surgery_execution(circuit, resources)
    with qec.SurgeryProcessPool((0, 1), decoder_workers=4) as pool:
        for seed in (2041, 2042):
            report = pool.estimate(
                plan, expected="0", noise=1e-6, seed=seed,
                shots_by_order=(1, 32, 32, 64, 262145, 786432),
                split_eight=True, bound_four=True,
                batch_shots=100000, sampling_kernel="triton",
            )
            print(report["upper"], report["decoder_distribution"]["shards"])
```

The pool requires the same certified plans as CUDA device sampling,
native matching and pipelined CUDA decoding. A five-entry budget selects
directed order four, a six-entry budget adds directed order five and
a seven-entry budget adds conditional sampling at order six.
The sampling kernel defaults to `"torch"`. The total CPU retry thread
budget defaults to one per device and is divided as evenly as possible
among processes, with one to ten threads each.

Calls on a pool run serially. Each process receives the plan and maintains
its own tables. Global batch indices determine ownership and random streams
as in the explicit device tuple above. Even an idle process contributes
a zero count when the parent combines subgroup failures. The report gives
the process count in `decoder_distribution["world_size"]` and the per-process
thread budgets in `workers_per_rank`.

To tune CPU retries, compare pools with different total thread budgets
under the same CPU quota. For example, on two GPUs, compare
`decoder_workers=4` and `decoder_workers=8` if the host has spare cores.
Warm each pool with the same plan and proof options before timing.
Alternate which pool runs first for each seed, keeping the batch size,
sampling kernel and stopping rule fixed. Compare complete call times
and check the interval endpoints, shot counts and total
`decoder_fallback_records`. A small fraction of retries can still delay
a batch while the GPU waits for the CPU. If profiling, separate the
wait for queued device work from the time to copy retry rows to the
host. CPU retries can overlap subsequent batches, so adding thread
times to GPU times overstates elapsed time.

For a fixed total cost, pass `adaptive=True` to `pool.estimate` to use
an independent pilot when the sampled budget can fund it. Pilot draws
count toward `total_shots` and are excluded from inference. Alternatively,
pass `target_width` for staged allocation using time-uniform confidence
sequences. This takes precedence over the pilot. For example, inside the
same context manager:

```python
report = pool.estimate(
    plan, expected="0", noise=1e-6, seed=2041,
    shots_by_order=(1, 32, 32, 64, 2621441, 7864320),
    batch_shots=100000, sampling_kernel="triton", target_width=6e-18,
)
print(report["total_shots"], report["stop_reason"], report["stages"][-1]["width"])
```

The target applies to the full interval including the omitted tail.
Check `target_met` before interpreting a run that consumed its budget.
Each stage uses only earlier observations to choose the next allocation.
Within an adaptive subgroup, a free process claims the next batch from
a shared counter. The parent checks coverage and combines failure counts
before releasing the next subgroup. Per-device counts can vary with load.
With the same hardware and software, seed and batch size, the batch
streams match the explicit device tuple regardless of which process
runs them. Small groups can leave devices idle and frequent barriers
can cost more than the saved sampling work. Fixed runs retain round-robin
assignment and cross-subgroup pipelining.

To check the omitted tail before spending the sampling budget, pass
`auto_extend=True` with `target_width`. Start at order four with five
budget entries. For example, inside the same pool:

```python
try:
    report = pool.estimate(
        plan, expected="0", noise=1e-6, seed=2041,
        shots_by_order=(1, 32, 32, 64, 10485761),
        batch_shots=100000, sampling_kernel="triton",
        target_width=6e-18, auto_extend=True,
    )
except ValueError as exc:
    print(exc)
else:
    print(report["cutoff"], report["tail_mass"], report["target_met"])
```

When the fourth-order tail is at least the target, CUDA checks order
five and then order six if necessary before drawing any samples. The
sampled orders share the original sampling budget. The report preserves
the requested `shots_by_order` and records the selected order in `cutoff["final"]`.
A six-entry budget starts the check at order five. For example,
change the target above to `1e-19` to request a width below the fifth-order
tail for this plan. This selects order six. A seven-entry budget starts
at order six.

If the sixth-order tail is at least the target, no width remains for
sampling uncertainty. The estimator raises `ValueError` with the tail and
target. When all workers agree on that rejection, the pool remains usable.
Increase the target or use CPU sampling with automatic cutoff extension
for higher orders. Passing the tail check still leaves statistical
uncertainty, so inspect `target_met` after sampling. With the default
`auto_extend=False`, the original cutoff is retained and a tight target
can consume the entire budget.

The default 300-second timeout applies separately to startup responses
and each group of replies. A worker failure, timeout or disagreement
closes the pool and raises an exception. Start a new pool to retry.
Include startup and replicated memory costs when deciding whether to
use this single-host option.

#### Experimental FlagOS and FlagGems support

Set `decoder_device="flagos"` with `matching_backend="native"` to select
the current Torch-FL device through the platform registry. The vendor
Triton driver must support that device, the kernel operations above and
the current device index. Installing Torch-FL alone does not establish
kernel compatibility. A missing platform raises a capability error.

Independently, `effect_backend="flaggems"` requests strict registration
of ATen `index_select` on the device reported by FlagGems. The default
is `"numpy"`. For example, use the distance-seven single-lane plan with
a successful triple certificate and directed fourth-order sampling.

```python
report = qec.estimate_surgery_stratified(
    plan, expected="0", noise=1e-6, shots_by_order=(1, 32, 32, 64, 513),
    matching_backend="native", decoder_device="cpu", direct_four=True,
    effect_backend="flaggems", batch_shots=127, seed=2041,
)
print(report["effect_vendor"], report["effect_device"], report["effect_records"])
```

The packed table is transferred once per call. Each batch gathers one
row per selected fault and XORs the rows on device using PyTorch.
This applies to packed exact
orders one and two and directed orders four and five. Ordinary sampling
stays on CPU. A missing table or unavailable operator raises an error.
`effect_records` counts rows gathered in this invocation, including pilot
batches. A completed checkpoint can report zero. Operator registration
and row counts alone do not establish vendor kernel execution or speedup.
Use a device profiler to verify dispatch and account for transfers.

When lookup and matching use the same device type and index, packed
detector rows stay on that device. Set `decoder_device="flagos"` or
`"cuda"` in the example above to use a compatible Triton device.
Triton reads a contiguous detector view or a device-local copy. Metal
takes a private device copy because it writes carry bits into the input.
Ordinary replay returns observables and predictions to the host.
Only unresolved detector rows return for native retries. CPU matching or a different
device retains host staging. This optimization also applies with
`decoder_pipeline=True`.

With FlagGems and accelerator matching, `resident_detector_records`
counts detector rows passed directly from lookup to matching, summed
over lanes. `resident_retry_records` counts the subset copied back for
CPU retry. Both exclude restored checkpoint work. Ordinary sampling
can increase `decoder_records` without increasing either counter.
These counts measure routing, not physical bus traffic or elapsed time.

For directed fourth- and fifth-order sampling on one deterministic
wire with one final lane, the matching device also compares observable
1 against the prediction and the no-fault result. It returns two
32-bit integers per batch, the failure count for resolved rows and the
number of unresolved rows. The latter rows return with their packed
observable byte for native decoding and counting on CPU. A batch still
synchronizes to read the summary. Compacting retries may also synchronize.

`device_counted_records` counts rows included in these device reductions
during the current call. It excludes CPU retries and exact enumeration,
which needs individual failure flags for probability weighting. For a
purely directed set of resident batches, adding `resident_retry_records`
to this count gives `resident_detector_records`. These counters do not
measure wall-clock speedup.

Run `python -m pytest -q -rs tests/qec/test_surgery_flagos.py` on the
target. Check the FlagGems and Torch-FL tests separately for skips.
The Metal stub exercises PyTorch operations and estimator wiring only.

For an end-to-end comparison, use identical per-order budgets, seed,
noise, window, commit, batch size and sampling options. Keep separate
checkpoints for different backends. Inspect `triple_certificate`,
`conditional_four`, `directed_five` and `bound_eight` to see which
checks and samplers were active. If a previous native run fell back to
ordinary sampling and the new run certifies the first three orders,
start a fresh checkpoint because the sampling allocation changed.

For example, the distance-seven two-H execution model at noise 1e-6
has 12,567 mechanisms. A budget of 78,958,461 for entry two covers all
pairs. The required budget depends on the compiled schedule, so check
`report["strata"][2]["exact"]` before interpreting a zero count.
Pair coverage alone does not bound the contribution from triples or
higher orders.

The reported `conditional_lower` and `conditional_upper` are two-sided
Clopper-Pearson limits with Bonferroni correction over sampled orders.
Exact orders have zero interval width. Multiplication by `mass` yields
the per-order contribution bounds. The top-level bounds sum these
limits and include all unexamined probability in the upper bound.
`covered_failure_rate` estimates only the sum through the cutoff.
Zero observed failures can still leave a large upper bound in a
high-probability stratum. Set budgets before sampling. Repeatedly
increasing budgets in response to observations requires a separate
coverage analysis.

### Certifying orders one through three by graph components

Use `certify_triples=True` to try a sufficient correction test for a
deterministic checked output on a fixed PyMatching or native plan. The budgets
remain active if the test is inconclusive. For example, with a
distance-seven two-H plan and Z readout, run

```python
report = qec.estimate_surgery_stratified(
    plan, expected="0", noise=1e-6, certify_triples=True,
    shots_by_order=(1, 256, 256, 131072, 2097152, 65536, 8192),
    window=9, commit=3, batch_shots=2048, seed=2041,
)
print(report["triple_certificate"])
print(report["strata"][3], report["lower"], report["upper"])
```

On success the estimator replays the zero-fault reference and uses
its mismatch indicator for orders one through three. Those rows have
`exact=True`, `certified_patterns` equal to the combination count and
zero sampled shots and observed failures. A wrong expected bit can
therefore yield conditional rate one even in a certified row. Only
sampled orders consume the statistical error budget. A failed check
reports a reason and runs the original estimator with the original
random streams. It does not imply that a particular triple fails.

The certificate assumes the compiled detector error model and minimum
weight decoding in each window. It checks the following
conditions on the actual graph and decision schedule.

1. Remove the common boundary vertex and treat boundary ends as
   independent terminals. Each positive-probability mechanism must
   project to at most one edge in each connected component. XOR of
   the projected observable labels must reproduce the complete
   mechanism. Grouping by edge identity preserves cancellations.
   `triples_by_odd_edges` counts triples leaving zero through three
   odd edges in a component. Each component partitions the same
   triples. Never add counts across components.
2. Internal edge labels must be consistent with vertex parities.
   This rules out a logical cycle inside a component. After shifting
   the labels to the terminals, a path between different terminal
   labels must use at least seven edges, including the terminal edges.
3. In each actual decision the distance from any committed detector
   to an unseen detector must exceed six edges. A null gap means no
   unseen detector is reachable. Probe the compiled matcher with every
   single-edge syndrome. Let L and H be the minimum and maximum
   returned costs. Require positive costs and 3 H < 4 L.

With `matching_backend="native"`, each certificate window records
`backend="native"`. The proof reconstructs the visible graph, choosing
the cheapest edge per clipped endpoint pair, and probes the bundled
Sparse Blossom solver with its own weight discretization. The objective
probes omit frame labels, which do not affect costs. The component test
uses the original labels. On a binary graph cache hit, the program retains
the serialized payload so the proof can recover the exact graph without
recompiling the circuit. Four- and eight-edge cost checks use the same
backend. Eight-edge certificates have separate memory and disk cache
keys for the two solvers.

To see why these checks suffice, consider one component with at most
three residual edges. Its visible syndrome is feasible using the
projected edges, truncating edges leaving the window at the boundary.
Each has a correction costing at most H. Every edge used by a minimum
correction costs at least L, since its own syndrome has minimum cost
at least L. The correction can therefore use no more edges than the
residual errors, even with ties.

Lift temporary boundary edges back to their physical endpoints. The
symmetric difference of the correction and residual errors has at most
six edges. Any part touching the commit cannot reach an unseen detector.
It has even degree at every detector and trivial logical parity by the
terminal and cycle tests. Replacing just that part of the error by the
correction cannot increase its edge count. Otherwise the original
edges would give a cheaper correction there by the same cost inequality.
Discarding the committed correction preserves the bound for the next
window. Induction gives zero residual logical parity after the last
decision. This argument applies separately to all components and lanes,
even when one physical mechanism affects several of them.

The test is sufficient only for the stated model and matching
assumptions. It gives no hardware threshold or guarantee for higher
fault orders. Changes to noise, graph weights, decoder or overlap
require fresh checks.

### Directing the fourth-order budget

For a deterministic single-wire plan such as two successive H gates at
distance seven, try the following allocation.

```python
result = qec.estimate_surgery_stratified(
    plan, expected="0", noise=1e-6, direct_four=True,
    shots_by_order=(1, 256, 256, 131072, 2097152, 65536, 8192),
    batch_shots=2048, seed=2041,
)
if result["directed_four"]:
    for group in result["strata"][4]["subgroups"]:
        print(group["name"], group["share"], group["contribution"])
```

The option also requests the triple certificate. It requires a successful
certificate, one decoder lane, a single component carrying observable 1,
and a shortest projected logical path of length seven. Full enumeration
takes priority when affordable. The implementation limits the packed
effect table to 32 MiB and the projection to 4096 distinct edges. All
three groups must have positive mass and the proposal must have acceptance
above 1%. If a check fails, the fourth order uses its usual estimator and
`directed_four` is false. A successful lower-order proof still applies.

Project each mechanism onto the checked component. Let the reference be
the zero-fault mismatch indicator. The proof above gives three cases.

* `corrected` has the reference outcome. Invisible or repeated projected
  edges leave at most three odd edges. For four distinct edges, assign
  the set to the first window committing an endpoint. If an entire edge
  is still unseen there, at most three edges are visible at the first
  commit touching an error or correction, even if a correction comes
  first. The local replacement argument above applies. At least one
  edge leaves the residual, so the triple proof covers the rest.
* `shortest` has the opposite outcome. Four edges on one seven-edge
  logical path have a three-edge complement with identical syndrome
  and opposite logical parity. The six detector vertices span at most
  five hops, inside the certified gap at the first endpoint commit.
  The decoder corrects the complement by the triple proof.
* `other_visible` contains all remaining sets. Only these use the
  fourth-order shots. Replay retains the joint effects of each original
  mechanism across components.

Conditional on four faults, a set has weight proportional to the product
of its four odds, each equal to p / (1 − p). Sum odds on parallel
projections. In each window, subtract the fourth elementary symmetric
sum on edges starting in the overlap from that on all visible edges.
This counts each visible set in its first commit window. Within that
mass, count chains of four compatible edges in shortest-path order.
Multiple completions of one chain contribute only once.

Draw a window proportionally to the fourth power of its total visible
odds, then draw four mechanisms independently by odds. Reject repeated
projections, sets owned by a later window and shortest chains. Each
accepted set has 24 permutations with equal weight. The reported
`failures` counts sampled mismatches only. Use the weighted
`conditional_rate` and `contribution` for the whole order. The residual
uses one simultaneous interval allocation, with exact contributions
added to both limits. The omitted tail still enters the upper limit.

### Separating eight-edge paths

Pass `split_eight=True` in the example above to request `direct_four`
and split its sampled group. Inspect `result["split_eight"]` to see
whether the split ran. Existing calls keep their original allocation.
When active, `length_eight` contains four projected edges that lie on
at least one eight-edge logical path and on no seven-edge path.
`other_visible` excludes both path groups. Each eight-edge path has
seven detector vertices, at most six hops apart, so the certified gap
places its selected edges in the same visible block at first commit.

The split requires at least two fourth-order shots, at most 2048
projected edges, and every projected vertex on a shortest path.
It also requires positive eight-edge mass and residual proposal
acceptance above 1%. Otherwise the estimator keeps the allocation
it would use with `direct_four=True` alone.

Assign each vertex its distance from the first terminal. An eight-edge
path advances seven levels and takes exactly one step within a level.
Order selected edges by level, placing a sideways step before an
advancing step at the same level. Between selections, prefer a connector
that only advances. If a sideways step is necessary, remember that it
has been used. If a selected sideways edge works in both orientations,
retain the union of possible destinations. Every vertex has an advancing
suffix to the other terminal. Thus a selection that still permits a
purely advancing completion belongs to the shortest group.

This gives each accepted set a unique sequence of transitions regardless
of how many paths realize it. A backward recurrence sums the products of
edge odds over all valid suffixes. Sample each edge by its odds times its
suffix mass and then select a mechanism on that edge by its relative
odds. The residual sampler rejects sets accepted by the same transitions.

The four complementary edges have the same syndrome and opposite logical
parity. Equal edge counts do not determine the minimum-weight decoder's
choice. Both sampled groups replay the actual decoder with separate
random streams and separate simultaneous interval allocations.
For a fourth-order budget B, the eight-edge group receives
`max(1, B // 32)` shots. The remaining shots go to `other_visible`.
This fixed allocation leaves most shots available to bound rare residual
failures. A zero failure count there still contributes an upper limit.

### Bounding the residual fourth-order contribution

Set `bound_four=True` to request the eight-edge split and a stronger
cost test. Check `result["bound_four"]` before interpreting the new
allocation. When active, `result["strata"][4]["cost_margins"]` records
one positive margin per window. The `corrected` group gains the newly
certified mass. The `length_eight` group gets `max(1, B // 4)` shots
from the fourth-order budget B. The rest go to the reduced
`other_visible` group. This option is off by default. If the test is
inconclusive, the estimator behaves as with `split_eight=True` alone.

The projected edges must cover the entire checked decoder component.
In each actual matching window, let L and H be the minimum and maximum
single-edge syndrome costs used for the triple test. Let I be the
minimum such cost for internal edges of the checked component. The
additional test requires a strictly positive margin
`3 I + 2 L − 4 H` with a numerical guard.

Consider the first commit touching an error or correction in this
component. Split the symmetric difference of the visible errors and
the lifted correction into simple cycles and paths between terminals.
Each piece can be switched separately without changing the visible
syndrome. For a piece with k error edges, its correction edges cost
at most k H by optimality. The k single-edge syndrome solutions give
a feasible replacement even when the window merges boundary edges.
Each correction edge costs at least its own single-edge syndrome
minimum. The triple test therefore bounds the correction count by k
for k up to three. For k equal to four, any five correction edges
include at least three internal edges since a path has at most two
terminal edges. The new margin excludes that case.

Any logical piece touching the commit now requires all four errors,
on a seven- or eight-edge path. An escaping piece needs at least seven
steps from the commit to an unseen detector. Two unseen ends would
require at least fourteen steps. With one unseen end there is room
only for a physical boundary edge at the committed detector and a
seven-step shortest connection to the cut. Absent both kinds of
pieces, switch just the pieces touching the commit. This preserves
logical parity and cannot increase the error count. Discarding any
committed correction leaves at most three residual errors, covered by
the triple certificate. If no correction is committed, the earliest
affected detector must have even error degree. Keep all selections
with two or more edges starting at that detector.

To implement this sufficient test, sort four distinct projected edges
by first detector, breaking ties by edge index. Keep repeated earliest
detectors and any chain whose consecutive pairs can each lie on a
logical path of at most eight edges or in the family of shortest
connections from a common committed port to a cut. Different pairs may
use different paths. This deliberately keeps a superset of possible
failures. Sum products of odds over increasing chains in the owning
window, counting unrestricted suffixes for the repeated-detector case.
Remove the already counted shortest and eight-edge groups. Use the same
predicate for rejection sampling. Require a positive reduction, positive
remaining mass and proposal acceptance above 1%. The supported residual
still needs decoder replay and its own statistical interval.

### Refining fourth-order paths and cancellations

Pass `refine_four=True` to request the cost bound above and a second
cover. Check `result["refine_four"]` for activation. Use it together
with `direct_five=True` to propagate the revised four-edge weights into
the fifth-order mixture. It also works with staged allocation.

```python
result = qec.estimate_surgery_stratified(
    plan, expected="0", noise=1e-6,
    shots_by_order=(1, 256, 256, 131072, 2097152, 73728),
    direct_five=True, refine_four=True, tilted=True,
    target_width=1.25e-18, auto_extend=True, seed=2041,
)
```

Sort four distinct projected edges a, b, c, d by first detector with edge
index breaking ties. The window committing the first detector owns the
selection. Among visible selections keep the union of two classes.

1. Each of b, c, d can share a short logical or escaping path with a.
   Include escape paths from earlier windows too, since a correction
   can be committed before the first error. A shortest escape decreases
   distance to the cut by one at each step. Propagate reachable edges
   from the cut back toward each port to exclude incompatible branches.
   Different pairs can still use different paths.
2. The first two edges start together and a silent commit is possible
   under a necessary parity test. If c and d also start together, retain
   the selection conservatively. Otherwise the earliest remaining
   committed endpoint of a or b must equal the start of c, treating all
   endpoints outside the commit and physical ports as one sentinel.
   Indeed, the shared starts cancel, the two remaining physical detector
   endpoints cannot coincide on distinct projected edges, and d starts
   too late to cancel an earlier odd detector.

The cost proof above puts every possible failure in this union. The two
covers need not be nested. Use the new one only if its residual mass is
positive and smaller and its proposal acceptance exceeds 1%. Otherwise
retain the previous estimator. The new cover uses quadratic storage in
the number of projected edges, subject to the existing 2048-edge limit.

Sum products of edge odds over increasing compatible triples after a.
Then add the second class outside the first by summing eligible d
weights for each a, b, c. Sample three compatible successors of a or
two visible successors of the repeated pair a, b independently with
replacement. Divide the respective proposal weights by six and two
to account for permutations. Reject duplicates and assign overlaps to
the first proposal only. Resolve parallel mechanisms by their relative
odds and reject shortest and eight-edge classes already accounted for.
The residual still requires replay. The proof applies only to the
certified model and decoder configuration.

### Checking both leading edges of a fourth-order selection

Pass `refine_four="pair"` in a new experiment to tighten the
`other_visible` cover. The estimator first tries the single-edge
refinement above. When that succeeds and window right cuts are
nondecreasing, it also requires c and d to be compatible with b in
the path class. Every four-edge subset of a common short logical or
escaping trail passes all five pair checks. The second edge sees at
least as far as the first, and the path table includes earlier cuts.
The silent-commit class remains unchanged.

For each a, restrict the adjacency matrix to its later compatible
neighbors. For each b in that matrix, sum the products of odds over
increasing pairs c,d in its row and multiply by the odds of a and b.
Add the silent candidates outside this smaller class, subtracting
overlaps using the common neighbors of a,b. This uses quadratic
storage and work proportional to the sum of squared neighbor counts
for the path mass. It retains the original proposal ownership when
rejecting samples. A silent candidate that used to qualify on a path
still enters through that proposal alone.

Check `result["paired_four"]` to see whether the new cover was used.
It must reduce the positive residual mass and retain over 1% proposal
acceptance. Otherwise the previous eligible cover remains in use. The
same partition feeds the lifted order-five sampler. Keep the chosen
mode unchanged on checkpoint resume.

For fixed independent draws, let M be the residual probability mass
and F the mass of outcomes differing from the certified reference in
that group. Excluded patterns are corrected, so F stays fixed. The
variance of the weighted contribution per draw is F times (M - F),
including when the reference itself disagrees with the expected bit.
Shrinking M therefore reduces this variance for positive F. Rejection
and setup costs can increase, and the total staged width also depends
on the other groups and the observed failure counts.

### Drawing directly from the paired cover

For many fourth-order draws, request `refine_four="direct"` in a new
experiment. Check `result["conditional_four"]` for actual use and
`result["paired_four"]` for the underlying cover. The direct sampler
has the same subgroup probabilities as `"pair"`. It changes the random
stream, so the observations and later allocations may differ. Keep the
same option when resuming. The checkpoint also records whether the
conditional index was available.

Choose the first two edges a,b in proportion to their odds product
times the total eligible suffix weight. On the path branch, store
only their common successors in increasing order. Choose c with weight
equal to its odds times the sum of odds strictly after it. Draw d from
that suffix in proportion to its odds. On the silent branch, the upper
limit is the window cut or the end of the tie at c. If a,b,c already
meet the path checks, omit common successors from this last draw and
from the corresponding weight of c. Thus each eligible selection has
one owner and its probability is proportional to the product of its
four odds. Resolve parallel mechanisms as before.

Every proposal now belongs to the paired cover. The sampler still
rejects shortest and eight-edge path selections accounted for in
other subgroups. The lifted fifth-order sampler reuses the new draws.

Building the index takes time and memory. Each of the sparse successor
and dense repeated-pair tables is limited to eight million entries.
A distance-seven two-Hadamard run allocated about 237 MiB of additional
index arrays. Peak process memory can be higher. If a table exceeds
its cap or the indexed mass disagrees with the cover, the ordinary
paired proposal remains available. For small runs use `"pair"` to
avoid the index construction cost.

### Certifying corrections on eight-edge logical paths

Set `bound_eight=True` to request the fourth-order cost bound and
test individual four-edge selections in `length_eight`. This option
is independent of `refine_four`. Both may be used in the same call.
The flag defaults to false. Check `result["bound_eight"]` to see if
the residual sampler was installed.

```python
result = qec.estimate_surgery_stratified(
    plan, expected="0", noise=1e-6,
    shots_by_order=(1, 256, 256, 131072, 2097152, 73728),
    refine_four=True, bound_eight=True, direct_five=True,
    auto_extend=True, tilted=True, target_width=1.25e-18, seed=2041,
)
```

Expand the same deterministic transitions used for the eight-edge
split, skipping prefixes that cannot finish in this class. Each
selection occurs once regardless of the number of completions. Two
sufficient conditions move probability mass to `corrected`.

1. Two adjacent selected edges can be replaced by the third side of a
   triangle. Internal cycles have trivial logical parity by the triple
   certificate. A triangle through a terminal uses ports with the same
   logical label. The replacement preserves the syndrome and logical
   parity, leaving at most three errors in the checked component.
2. Otherwise require a unique earliest detector and rule out escaping
   trails with the window path test. The unique start forces a nonzero
   committed syndrome unless a correction was already committed. By
   the fourth-order proof, a logical piece touching that first commit
   would have to use all four errors. Seven-edge completions have
   already been removed. For an eight-edge completion the four
   correction edges must connect the five gaps before, between and
   after the four selected edges.

For each projected edge probe its single-edge syndrome in every
visible decoding window, including truncation at the cut. The smallest
such cost lower-bounds the cost of that edge in a correction. The
largest bounds the cost of an alternative reproducing its visible
syndrome. Sum shortest distances for the five gaps using the lower
costs. Allowing arbitrary connecting walks can only lower this bound.
Advancing edges have fixed orientation. Try both orientations for the
possible sideways edge. In both cases require the lower bound to
strictly exceed the sum of the four selected upper costs, with a
relative guard of 1e-12. Such a logical piece contradicts local
optimality. Ties and inconclusive comparisons remain sampled unless
the triangle test independently applies.

Weight each remaining selection by the product of its projected odds,
then draw the original mechanisms conditionally to preserve correlations
across components. The membership test for the full eight-edge class
remains unchanged, so the other fourth-order sampler still excludes
all of it. With `direct_five=True`, a fifth invisible mechanism uses
the same revised weights and residual sampler.

The preprocessing limit is 16 million projected selections. The stored
residual needs 16 bytes per selection plus temporary enumeration,
distance and transition tables. Preprocessing does not spend decoder
replay shots and may dominate short runs. If the limit is exceeded,
the weight check fails, or either partition is empty, keep the
original eight-edge split.

### Reusing eight-edge certificates

Successful `bound_eight=True` calls automatically reuse the projected
residual selections, cumulative weights and surviving mass fraction
within a process. Each estimate still checks eligibility and uses
the mechanism mapping of its own base partition. Random
streams, sampled counts, decoder state and intervals belong to the
current estimate.

```python
info = qec.surgery_cache_info()
print(info["eight_proofs"], info["proof_sampling_tables"])
qec.invalidate_surgery_cache(version=info["version"])
```

A lookup compares the immutable decoding graph including probabilities
and observable labels, the ordered projected edges, the window cuts
and gaps, the exact grouped odds and total eight-edge weight. Equivalent
circuits can share a certificate when those inputs agree. Changing
the seed, shot allowance, expected bit or precision alone does not
invalidate it. A different physical mechanism ordering can share the
same projected distribution because mechanism resolution is local.

The two-entry least-recently-used cache retains up to 256 MiB of
read-only array data. The `bytes` and `budget` fields refer to those
arrays, excluding keys, temporary workspaces and arrays still used by
active estimates. Concurrent callers for the same key share one build.
An unsuccessful proof or exception leaves no retained entry. The
`eight_proofs` counters are cumulative. A waiting caller increments
`waits` separately from hits and misses.

#### Sharing certificates across processes

Set `FQ_SURGERY_CACHE_DIR` to a trusted private directory before starting
the workers. Without it, only process-local reuse is enabled. With it,
a memory miss checks a disk slot before enumerating the projections.
Use the same directory for later processes.

```sh
export FQ_SURGERY_CACHE_DIR="$PWD/.fq-cache"
```

Inspect the two layers independently after a `bound_eight=True` call.

```python
info = qec.surgery_cache_info()
print(info["eight_proofs"], info["eight_proofs_disk"])
```

A process loading an existing record reports a memory miss and a disk
hit. A memory hit skips the disk lookup. The disk key includes the
proof inputs above, the format revision, the FlagQuantum release and
generation, NumPy and SciPy versions, and the PyMatching version or
native solver revision. Local memory
epochs and random seeds do not enter the disk key.

The `surgery-eight_proofs_disk` directory holds four direct-mapped
`.fqe` slots. The same grouped odds, edges and window cuts map to
adjacent slots (wrapping at four) for PyMatching and native matching.
Alternating the two backends preserves both records. Other workloads
can still evict them. Older records in a different slot are rebuilt on
demand. Each slot stores the residual mass fraction and four little-endian
16-bit edge indices per surviving selection, up to 16 million selections.
The limit is 128,000,144 bytes per slot including metadata. Allow extra
space for temporary files during publication. The reader checks the
full key, release tag, length, SHA-256 checksum and index bounds. It
reconstructs the cumulative weights from the current grouped odds and
checks the resulting total against the stored fraction. Physical draws,
decoder state and empirical results remain local.

Missing or damaged records trigger a fresh proof. Write failures leave
the estimate available. Checksums detect corruption but do not authenticate
writers. Only share the directory with trusted processes. POSIX workers
coordinate through the same slot-lock protocol as graph compilation.
Publication uses a temporary file followed by atomic replacement.
Invalidating the running release retires the disk generation and drops
local entries. Active estimates may finish. Use
`qec.prune_surgery_cache(dry_run=True)["eight_proofs_disk"]` to preview
retired proof records on POSIX systems.

### Directing the fifth-order budget

Enable `direct_five` to request the fourth-order cost bound and direct
the fifth-order shots to the remaining uncertain outcomes.

```python
result = qec.estimate_surgery_stratified(
    plan, expected="0", noise=1e-6, direct_five=True,
    shots_by_order=(1, 256, 256, 131072, 2097152, 65536, 8192),
    batch_shots=2048, seed=2041,
)
if result["directed_five"]:
    for group in result["strata"][5]["subgroups"]:
        print(group["name"], group["share"], group["contribution"])
```

The option is off by default. The split requires an active fourth-order
cost bound, positive mass in all three fifth-order groups and acceptance
above 1% for the five-distinct-edge proposal. Affordable full enumeration
still takes priority. When the split is unavailable, `directed_five`
is false and the ordinary fifth-order estimator applies. The lower-order
options requested by `direct_five` can still take effect.

Project the five distinct mechanisms onto the checked component. Count
only edges of odd multiplicity. Three cases determine the allocation.

* Up to three odd edges give the zero-fault outcome by the triple proof.
* Four odd edges require four distinct projections and one mechanism
  invisible in this component. The fifth mechanism can affect other
  components. The fourth-order proof classifies the exact outcomes.
  Both uncertain fourth-order groups require replay with the invisible
  mechanism included.
* Five odd edges require five distinct projections. If all five lie on
  one logical path of length seven or eight, its two- or three-edge
  complement has the same syndrome and opposite logical parity. The
  triple proof guarantees a flip. Other five-edge sets require replay.

The `path_flip` and `corrected` groups have opposite and identical
outcomes respectively relative to the zero-fault reference. Their rates
therefore also cover a target that disagrees with that reference.
The conditional weights are products of mechanism odds. Sum the odds
of mechanisms mapping to the same edge before calculating the fifth
elementary symmetric sum for distinct projections. For common paths,
run the eight-edge transition recurrence for five selections and accept
every valid terminal state. A set admitting both path lengths counts
once. For each four-edge group with distinct projections, multiply its
unnormalized weight by the sum of invisible odds. Assign the leftover
mass, including parity cancellations, to `corrected`.

The `residual` sampler chooses each uncertain case in proportion to its
mass. It draws five visible mechanisms independently by odds, rejecting
repeated projections and paths of length at most eight, or draws from
the corresponding fourth-order sampler and adds one invisible mechanism
by odds. Each accepted five-edge set has 120 equally weighted orderings.
Replay combines all five original detector and observable records.
The resulting independent mixture uses one binomial interval allocation
and the full fifth-order budget. Use the weighted contribution when
combining orders. The raw failure count describes residual draws only.

### Allocating a pooled budget with an independent pilot

Set `adaptive=True` to let the estimator redistribute shots between
sampled orders and their sampled subgroups. This option is independent
of the proof and directed sampling options. For example, use both
options on the distance-seven plan above.

```python
result = qec.estimate_surgery_stratified(
    plan, expected="0", noise=1e-6,
    direct_five=True, adaptive=True,
    shots_by_order=(1, 256, 256, 131072, 2097152, 65536, 8192),
    batch_shots=2048, seed=2041,
)
for row in result["allocation"]:
    print(row["order"], row["subgroup"], row["pilot_shots"],
          row["pilot_failures"], row["shots"])
assert result["total_shots"] == result["pilot_shots"] + sum(
    row["shots"] for row in result["strata"]
)
```

Eligibility for full enumeration and proofs is determined from the
original `shots_by_order` request. Exact orders retain their actual
costs. The estimator pools the budgets for all remaining orders. If
the fourth-order split is active, the two sampled groups participate
separately. The fifth-order residual mixture remains one group. The
pool replaces the fixed fractions described above.

With B pooled shots and G sampled groups, each group gets
`min(4096, B // (32 * G))` pilot shots. If G is below two or the pilot
would be empty, the original allocation is used, `adaptive` is false,
`pilot_shots` is zero and `allocation` is empty. Omitting the option
preserves the fixed-budget output format.

For a group of unconditional mass m, pilot mismatch fraction p and
planned inference size n, the allocation heuristic estimates the
contribution to the interval width as

```text
m * sqrt((a/n)^2 + 4*z^2*p*(1-p)/n)
```

Here a is the negative natural logarithm of half the per-group error
probability and z is the corresponding upper standard normal quantile.
The first term approximates the zero-hit limit. Each group starts with
one inference shot. The group with the largest predicted marginal
reduction gets the next increment, approximately 1/128 of its current
size rounded down, with at least one shot and capped by the remaining
budget. A pilot with no failures can still receive substantial budget.

Pilot draws use separate random streams. Once allocation is fixed, only
fresh inference draws enter the point estimates and Clopper–Pearson
intervals. Conditional on the pilot, the same simultaneous coverage
argument and unexamined tail bound apply. The width model is used only
for planning. Rare events missed by a short pilot and ordinary sampling
variation can yield wider intervals than a fixed allocation.

The returned `shots_by_order` preserves the request. When adaptive
allocation runs, `allocation` records each sampled group's order,
subgroup name (or `None`), unconditional mass, pilot shots, pilot
failures and inference shots. The stratum and subgroup counts exclude
pilot draws. The overall `total_shots` includes them.
### Stopping at a target interval width

Pass `target_width` to use repeated allocation and a time-uniform
confidence sequence. The target is the **full absolute width** on
the total mismatch probability, including all unexamined tail mass.
Choose a value in (0, 1]. This mode works with ordinary strata or with
the directed options. The example uses the distance-seven plan above.

```python
result = qec.estimate_surgery_stratified(
    plan, expected="0", noise=1e-6, direct_five=True,
    target_width=1.25e-18,
    shots_by_order=(1, 256, 256, 131072, 2097152, 65536, 8192),
    batch_shots=2048, seed=2041,
)
print(result["stop_reason"], result["total_shots"])
for look in result["stages"]:
    print(look["total_shots"], look["lower"], look["upper"], look["width"])
```

The original budgets still determine enumeration and proof eligibility.
Exact rows run once. Pool the budgets of the sampled orders. For a pool
of B shots and G sampled groups, the first look uses
`min(2048, max(1, B // (16 * G)))` draws per group. Each new stage adds
roughly half the cumulative sampled count, with at least one draw per
group and a hard cap at the remaining budget. A remainder too small to
fund a separate look goes into the current stage. The marginal width
heuristic from the pilot allocator now uses cumulative observations
and starts from the existing counts. Each stage uses fresh random
streams. All draws contribute to estimation, including the first look.

For a group with s failures in n trials and candidate probability p,
mix the Bernoulli likelihood over a Beta(a, a) distribution with
a = 0.1. The likelihood ratio is

```text
M(p) = Beta(s+a, n-s+a) / (Beta(a,a) * p^s * (1-p)^(n-s))
```

Here Beta denotes the beta function. For background, see [Howard et al. on
time-uniform confidence sequences](https://arxiv.org/pdf/1810.08240).
For the true conditional probability
this is a nonnegative martingale starting at one, or a supermartingale
at the endpoints. By Ville's inequality, the probability of ever
reaching 1/alpha is at most alpha. Invert this test in log space with
alpha equal to the total error allowance divided by G. The union bound
covers all groups at every look, even when their sample counts depend
on previous outcomes. Exact contributions enter both limits. Add the
tail to the upper limit. Compute the width as the sum of weighted group
widths and the tail to avoid cancellation near probability one.

The first look meeting the target returns `target_met=True` and
`stop_reason="target_width"`. Otherwise the estimator returns
`stop_reason="budget_exhausted"` and the achieved interval. A target
below the omitted tail is unreachable at this cutoff. Even a completely
enumerated run reports one look. The `shots` and `failures` arrays at
each look are cumulative and follow the order of `allocation`. Look
totals also include exact replay costs. `interval_method` is
`"beta_mixture_cs"`. Supplying `adaptive=True` alongside `target_width`
uses this staged mode with zero pilot cost. Omitting `target_width`
preserves the previous inference modes.

For large replay budgets, pass `tilted=True` with `target_width` to try
`interval_method="tilted_odds_cs"`. Choose the method before looking at
the data. Selecting the narrower method after a run would require a
separate adjustment for multiple testing. The default remains the beta
mixture. The tilted method can be wider on small samples or at particular
failure rates. It changes the confidence sequence and allocation rule,
while retaining the same conditional fault samplers and budget cap.

For each candidate failure probability p, multiply its odds by exp(t).
After s failures in n draws the log likelihood ratio is

```text
t*s - n*log1p(p*expm1(t))
```

Before sampling, fix positive magnitudes starting at 8 and divide by
1.6 until the last magnitude is at most 4/sqrt(B), where B is the
sampled budget. Test both signs. Split 60% of the group's alpha equally
among these tests, with 20% each for the all-failure and no-failure
alternatives. The latter gives an upper bound of
`1 - (alpha/5)**(1/n)` when no failures occur. Each likelihood ratio
under p is a nonnegative martingale (a supermartingale at the endpoints).
Invert each test at the reciprocal of its assigned error allowance and
intersect the intervals. Ville's inequality and a union bound over tests
and groups cover all looks, including adaptive stopping.

For allocation only, use log(5/alpha) for the zero-failure coefficient.
For interior rates replace the normal quantile by
`sqrt(2*log(2*J/(0.6*alpha)))`, where J counts positive magnitudes.
This quadratic approximation guides the marginal allocation heuristic.
Reported limits use the likelihood ratios directly.

Time-uniform intervals can be wider than fixed-sample intervals. The
confidence guarantee concerns coverage at the stopping time. The
empirical point estimate may be biased by stopping. Decide on the
desired precision before running comparisons.

### Reserving finer odds tests for long runs

For a new staged experiment, pass `tilted="multiscale"` to select
`interval_method="multiscale_odds_cs"`. This is useful when later budget
extensions may exceed the initial pool by orders of magnitude. With a
fixed grid, even the smallest tilt leaves a positive limiting interval
width at interior empirical rates. The multiscale family includes tilts
approaching zero. It can give slightly wider intervals at first.

For each sampled group, keep the two endpoint bets at 20% each and
divide 48% of its error allowance equally among the signed original
tests. Reserve 12% for all finer magnitudes. Number these from j = 1
and divide the preceding magnitude by 1.6 each time. Each sign gets
`0.12 * alpha / (2 * j * (j + 1))`. The series of weights
`1/j - 1/(j+1)` sums to one. The same union bound therefore covers
every future scale and look, even under adaptive allocation.

At group count n, evaluate the original tests and enough finer tests
to reach a magnitude at most `4/sqrt(n)`. Omitting the remaining tests
can only widen the interval. Earlier thresholds never change. The
allocator keeps the original grid heuristic for both odds methods.
Forecasts use the selected tests at each projected group count. For
multiscale odds the projected floor is the omitted tail, subject to
finite precision and the maximum replay budget.

Choose the method before sampling. An existing fixed-grid checkpoint
cannot be converted into a multiscale run. Use a fresh path and
independent draws for a new inferential experiment.

### Restarting staged estimates and extending the budget

Pass `checkpoint` together with `target_width`. Use one trusted JSON file
per experiment. The first call creates the file and any missing parent
directories after the first complete stage. Run the same call again to
resume. An already complete estimate returns the same results without
replaying trajectories.

```python
from pathlib import Path

options = dict(
    expected="0", noise=1e-6,
    shots_by_order=(1, 256, 256, 131072, 2097152, 73728),
    direct_five=True, refine_four=True, bound_eight=True,
    auto_extend=True, tilted=True, target_width=1e-22,
    batch_shots=2048, seed=2041,
    checkpoint=Path("experiments/d7-seed2041.json"),
)
result = qec.estimate_surgery_stratified(plan, **options)
if result["stop_reason"] == "budget_exhausted" and result["allocation"]:
    result = qec.estimate_surgery_stratified(
        plan, extra_shots=1_048_576, **options
    )
print(result["total_shots"], result["stages"][-1]["width"])
```

Keep `shots_by_order` unchanged. The optional `extra_shots` is the
**cumulative** increase over the original sampled budget. Calling with
the same value twice is safe. Omitting it keeps the last saved cap.
To add another 1,048,576 draws after exhausting the first extension,
pass 2,097,152. Each increase must fund at least one new draw per sampled
group. Finish an interrupted run before increasing its cap. The estimator
rejects reductions and increases after the precision target has been met.
If the first stage of an extension was interrupted before publication,
repeat the call with the requested increase.

The original order cutoff, strata, per-group error allowances and
preassigned test family remain fixed. Added draws use fresh stage numbers.
The time-uniform guarantees therefore extend to the additional looks.
A larger budget cannot remove the omitted tail. Starting a new run
with larger initial allowances may change the first stage, cutoff,
test grid and allocation. Its random trajectory need not match an
extended run. The stage history and `total_shots` include all restored
work. After an extension the report includes `extra_shots` and, when
`auto_extend` is enabled, the revised `cutoff["sampled_budget"]`.

The file contains cumulative counts, per-order and subgroup results,
the stage history, an experiment fingerprint and a checksum. It excludes
individual trajectories and live simulator state. The estimator rebuilds
the model and checks the configuration before restoring work. Keep the
same software versions, plan, decoder settings, noise, seed, batch size,
confidence, target and sampling options. Incompatible or damaged files
raise an error. The checksum detects accidental damage and does not
authenticate the writer.

Use a single writer per path. A completed stage is flushed to a temporary
file in the same directory and published by atomic replacement. A failed
write raises an error. If interrupted, only the unfinished stage needs
to be repeated. No work is saved before the first successful publication.
Checkpoint files are independent of `FQ_SURGERY_CACHE_DIR` and survive
cache invalidation. The fixed-budget pilot mode does not use checkpoints.

### Forecasting remaining replay work

Use a trusted checkpoint path or the complete staged result dictionary.
Forecasting reads the last completed look without running the simulator
or changing the checkpoint. Older checkpoints lack the planning settings.
Pass the estimator result for those runs. The next saved look adds the
settings automatically.

```python
forecast = qec.forecast_surgery_budget(
    options["checkpoint"], target_width=2.35e-19,
    shots_per_second=1_777_220 / 15.033446,
)
print(forecast["status"], forecast["additional_shots"],
      forecast["additional_seconds"])
```

The example uses draws per CPU second measured on a previous segment.
Measure local throughput for comparable work. Wall-clock throughput
gives wall-clock seconds. Without a rate the time field is null.
Startup and cache costs can dominate small extensions.

The default target is the original interval width goal. An override
only explores another goal. Keep the original target when resuming.
The forecast holds empirical failure rates fixed, rounds projected hits
and reuses the staged allocator, interval method and original tilt grid.
Zero observed failures may lead to optimistic estimates. The forecast
finds a passing partial stage under these assumptions. It cannot guarantee
a minimum sample count or actual coverage of the planning goal.

- `target_met` means the observed width already meets the requested goal.
- `projected` gives additional draws from the current look, including any
  unspent budget. Actual stopping is checked only at complete looks.
  For an exhausted run eligible for extension, add these draws to the
  previous cumulative `extra_shots`. Check the new width and forecast again.
- `tail_floor` means the omitted probability mass prevents further
  sampling from reaching the goal with this cutoff.
- `projected_grid_floor` means the fixed odds tests leave too much
  width at the observed rates even as sample counts grow. Rates may
  change. Do not substitute a new grid in a running experiment.
- `budget_limit` means no crossing was found within the replay cap.

The last three statuses leave projected draws, width and time null.
Only actual observations contribute to the estimator's confidence interval.

### Extending the cutoff before staged sampling

If the omitted tail alone exceeds the requested full width, no amount
of sampling at that cutoff can meet the target. Set `auto_extend=True`
with `target_width` to select a higher cutoff before allocating shots.
For example, start with the distance-seven plan and a budget specified
only through order five.

```python
result = qec.estimate_surgery_stratified(
    plan, expected="0", noise=1e-6, direct_five=True,
    target_width=1.25e-18, auto_extend=True,
    shots_by_order=(1, 256, 256, 131072, 2097152, 73728),
    batch_shots=2048, seed=2041,
)
print(result["cutoff"], result["tail_mass"])
print(result["total_shots"], result["target_met"], result["stop_reason"])
```

This example moves from order five to six. The tail falls from about
3.56e-18 to 1.88e-21. A target of 1e-22 requires order seven. The
reduced tail leaves room for statistical uncertainty, but the available
shots may still be insufficient to meet the requested precision.

The estimator computes the original overflow probability using the
independent mechanism rates. If it exceeds the target, grow the range
of the Poisson-binomial recurrence geometrically and sum back from the
overflow bin to find the first higher order with a tail strictly below
the target. Recompute the masses at that cutoff. This avoids subtracting
a nearly unit cumulative probability from one. The cutoff and the
simultaneous error allocation are fixed before the first random draw.

The original `shots_by_order` remains in the result. New sampled orders
share the existing pool. Each new order initially requires one draw,
unless certified. Charge exact singleton enumeration against the same
budget. If the original sampled pool cannot fund one draw per order,
release unused allowances from exact and certified orders within the
original cap. An optional extra fourth-order subgroup requires a spare
draw. A `ValueError` before replay indicates insufficient budget if
even the minimum allocation cannot fit. The cap excludes orders above
the number of active mechanisms.

When requested, `cutoff` reports the initial and final orders, the
original `initial_tail` and the resulting `sampled_budget` before early
stopping. The final tail is `tail_mass`. When the original tail already
fits, only this diagnostic is added. Omitting `auto_extend` keeps the
explicit cutoff and the previous output format.
### Single-stage A-state supply during hybrid execution

Set `factory_noise` in `run_surgery_vm` or `select_surgery_distance` to
sample the reserved factory slots. Omit it to keep ideal resource inputs.
Both the selection and the independent replay accept the same rate.

```sh
python -m examples.qec.surgery_vm --plan selected.json.gz --mode hybrid \
  --noise 0.001 --factory-noise 0.001 --workers 2 --shots 1024 \
  --seed 1636767308333337990 --output noisy-supply.json
```

The rate feeds the existing five-logical-wire 15-to-1 density-matrix
model. Projecting four checks onto plus gives the acceptance probability
and the normalized output state. The simulator twirls this state in the
A basis, sampling an unheralded Z with probability
`1 - <A|rho|A>`. During injection that Z propagates to the control
without telling the decoder. This approximation drops off-diagonal
coherence in the A basis. Y inputs and reference boundaries remain ideal.
Non-hybrid modes reject this option. Cascaded supply is described below.

Every requested lane draws independent attempts up to the plan limit.
A state produced early waits until its scheduled pickup. During that
wait, independent logical Z errors at the Gidney-Fowler per-cycle rate
r give an odd parity probability of `(1 - (1 - 2r)^age) / 2`. Data wires
already accumulate idle noise under the fixed schedule. No gate is
advanced on early success or delayed beyond its reserved deadline.
The factory report counts all requested slots, even if a different
slot fails in the same shot. Storage faults count odd parities.
Faulty deliveries include cancellations between storage and injection
errors by counting only the final Z parity.

One exhausted slot aborts the shot. Only completed shots contribute to
data histories, output samples and bit marginals. With no completions
the sample histogram is empty and marginals are null. The selector
counts aborted shots plus completed shots with an output mismatch,
divided by all requested shots. Its confidence intervals use this total.
The planner still uses its original resource estimates.

For a single wire with H, T, T-dagger and H, use distance 3, one
parallel slot, zero planner noise and `retry_plans=((cap,),)`.
The following fixed schedules used 8192 shots each, seed 2026, two
workers and 0.001 for both VM rates. The expected result is zero.

| Attempts allowed | Cycles | Supply aborts | Wrong outputs | Total failure | Wrong outputs with ideal supply |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 119 | 1976 | 915 | 35.291% | 393 |
| 2 | 137 | 252 | 1342 | 19.458% | 421 |
| 4 | 173 | 2 | 1881 | 22.986% | 451 |

Two attempts gave the lowest observed total here. From two to four
attempts, the sum of accepted-state waiting times increased from
289490 to 1169536 cycles. The storage model and fixed deadlines matter
when comparing policies. These results do not establish a general
retry limit.

Replaying the 100-wire distance-11 plan with the command above gave
51 retries across 4096 requested states, zero aborts and zero faulty
deliveries. Both this run and the ideal-supply run returned all zeros
in all 1024 shots. They reuse the screening seed, so this comparison
does not independently validate the 1% target. A separate supply-only
simulation with seed 20261214 drew 100000 sets of four states. It
produced 4088 retries, no exhausted sets and 11 faulty deliveries
among 400000 states. That simulation excludes data-wire errors.

### Cascaded distillation and dispatch across lanes

The hybrid VM also accepts plans with several 15-to-1 stages. The first
stage uses noisy raw injections. Subsequent stages keep local rotation
and storage noise and use the 15 delivered states as inputs. This avoids
charging each stage for a fresh set of raw injection errors. A cached
five-wire density matrix gives the joint distribution of the four X
checks and the A-basis output. Each input Z toggles the corresponding
rotation's Pauli word. The simulator assigns inputs in increasing order
of their nonzero four-bit check masks. The output bit makes each word
odd weight. Combining words by XOR before deciding acceptance detects
every weight-one and weight-two input pattern in the ideal circuit.
There are 35 undetected weight-three patterns that invert the output.

Each downstream lane has eight upstream lanes. By default it requests
eight states in the first wave and seven in the second. With
`pooled=True`, it requests eight in both waves and uses the first 15
accepted outputs in wave and lane order. Fewer than 15 starves the
parent slot, which can try again at the next reserved opportunity.
The first wave waits one additional upstream period. Accepted states
also accumulate storage noise from unused retry time at their own
stage's distance. At the final stage, spare lanes can cover missing
deliveries in the same batch. Unsuccessful lanes retry only while
the batch has unmet demand. Dispatch uses only heralded acceptance.

The policy changes who supplies each state. Gate times, route reservations,
the cycle budget and the physical footprint stay fixed. The model assumes
ideal switching within a pool and discards extra states at the deadline.
It has no inter-batch inventory. Under `factory.stages`, counted attempts
exclude starved slots. Rejections count failed checks and discarded states
count accepted outputs left unused. Raw-state counts cover sampled work
feeding requested attempts. They exclude speculative upstream work for
cancelled retries. Use the plan's raw-state capacity for the reservation
bound. Only the original single-stage reserved path reports the analytical
abort probability.

### Joint selection of distance, factory width and retry limits

Supply both `final_lanes` and `retry_plans` to `select_surgery_distance`
for a circuit using magic states. Each retry tuple lists stage limits
starting at the raw inputs. Include the same `pooled` and `factory_noise`
arguments when replaying the selected plan. Omitting both grid arguments
preserves the original one-design-per-distance search.

```sh
python -m examples.qec.surgery_scaling --workload pairs --distances 3 5 \
  --final-lanes 1 2 --retry-plan 1 --retry-plan 2 --retry-plan 2 2 \
  --noise 0.001 --factory-noise 0.001 --pooled --shots 1024 \
  --target-error 0.1 --output pooled-pairs
```

The confidence correction covers the full Cartesian product, including
over-budget designs. Equal duplicate choices are collapsed. The selector
minimizes physical qubits, then cycles, then distance among designs meeting
the upper-bound target. A joint report omits adjacent-distance comparisons
because adjacent rows may differ in several parameters. A grid with no
passing design returns no plan. Each dispatch policy has its own grid.

A single-wire H, T, T-dagger, H example used distances 3 and 5, one or
two final lanes, and retry plans (1), (2), (4) and (2, 2). Both physical
error rates were 0.001. With 2048 shots per candidate, seed 2026,
two workers, a 100000-qubit budget and an illustrative 9% failure target,
each policy selected one distance-5 lane with two attempts, 1420 physical
qubits and 221 cycles. Fresh runs with seed 20261214 yielded 141 failures
in 4096 reserved shots and 151 in 4096 pooled shots. With one lane and one
stage the two policies have identical capacity. Their samplers consume
randomness differently.

For a separate comparison using two lanes at distance 5 and a single
attempt, both policies used 2290 physical qubits and 191 cycles. The
reserved run had 130 aborts and 51 wrong outputs in 2048 shots. The
pooled run had 8 aborts and 67 wrong outputs. The corresponding total
failure rates were 8.84% and 3.66%. These finite estimates apply to
this workload and scheduler.

### Elastic data execution with bounded inventory

Set `elastic=True` and a numeric `factory_noise` in hybrid mode. This
opt-in policy includes pooled dispatch. It uses the validated plan as
a source of dependencies, routes, instruction durations and capacity.
The supplied plan stays unchanged. Absolute event files and cycle-specific
faults have fixed timestamps and are rejected in this mode. Gate-local
faults still use the original lowered indices. The circuit must request
magic states.

```sh
python -m examples.qec.surgery_vm --plan selected.json.gz --mode hybrid \
  --noise 0.001 --factory-noise 0.001 --elastic --shots 128 \
  --seed 2026 --trace --output elastic.json
```

The simulator schedules a full production calendar for all reserved
batches, including gaps between requests. Each output lane stops after
its first success within the batch. Earlier successes become available
immediately. The calendar never adds extra batches. The data scheduler
observes heralded arrivals and gate completions. It dispatches ready
gates in lowered order, letting independent gates pass blocked gates.
Every gate must have a free workspace, wires and route cells. Gates
sharing a wire retain their original order. A T gate takes the oldest
available state. Simultaneous arrivals can go directly to consumers.
After dispatch, keep the freshest surplus in the plan's inventory,
one tile per final lane. Storage Z parity uses the actual time between
production and consumption. The dispatcher cannot see these hidden
faults. If production is exhausted before all requests are filled,
the shot aborts.

The execution groups shots with identical arrival calendars. Each
successful group runs hybrid decoding over its own retimed histories,
including idle periods. Many distinct calendars can be expensive. The
dispatcher models zero classical scheduling delay and ideal switching.
This is an event simulation, not a device controller. The planner's
error score and cycle budget describe its original fixed schedule.

* `reserved_cycles` is the input plan duration. VM `cycles` is the longest
  observed data completion time. `mean_cycles` and `cycle_histogram` use
  only completed shots. With no completions the two duration statistics
  are null and the histogram is empty. Factory work can outlast the data.
* `factory.cross_batch_deliveries` counts deliveries on completed shots
  used at or after the next batch's first possible output instant.
  `peak_inventory` excludes direct handoffs. The reported raw-state
  usage can increase when the plan has gaps between requests.
* With tracing, `schedules` stores group sizes, absolute operations,
  observed feedback and syndrome records. T operations identify the
  actual producing batch, lane and production cycle.
* `select_surgery_distance` and both command-line examples accept the
  same elastic policy. The selector ranks eligible plans by physical
  qubits and then mean completion time. Candidate `cycles` still records
  the fixed plan duration. `max_cycles` records the observed maximum.
  Aborts contribute to the failure-rate bound. Reapply the same policy
  when running a selected plan.

The following H, T, T-dagger, H runs used one final lane, seed 2026,
two workers, zero planner noise and 0.001 for each execution noise rate.
The comparison uses pooled fixed deadlines and elastic execution. Total
failure includes aborts and completed shots with a nonzero result.

| Distance | Attempts by stage | Shots | Fixed cycles | Elastic mean | Fixed failure | Elastic failure |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 3 | 1 | 4096 | 119 | 120.70 | 33.86% | 18.04% |
| 3 | 2 | 2048 | 137 | 122.24 | 20.17% | 17.38% |
| 5 | 2 | 2048 | 221 | 192.71 | 3.27% | 3.08% |
| 5 | 2, 2 | 2048 | 415 | 372.90 | 81.54% | 80.86% |

In the first row, filling a previously unused batch raised raw-state
demand from 122880 to 184320. There were 767 cross-batch deliveries.
Of 3918 completions, 371 took 137 cycles and the rest took 119. These
are finite simulations. The two policies consume random draws differently.
Small observed differences in failure rates may be sampling variation.

### Shared feedback decoder and response deadlines

For elastic runs, `run_surgery_vm` and `select_surgery_distance` accept
three optional integer parameters. Defaults keep the previous execution
model. Both CLI examples expose the same settings, including the independent
replay after selection.

```sh
python -m examples.qec.surgery_vm --plan selected.json.gz --mode hybrid \
  --elastic --factory-noise 0.001 --noise 0.001 --shots 128 --trace \
  --controller-latency 1 --decoder-rounds-per-cycle 8 \
  --feedback-deadline 6 --output timed.json
```

* `decoder_rounds_per_cycle` is the positive throughput of a single
  first-in, first-out decoder shared across injection lanes in one shot.
  Each A or Y readout submits all five syndrome blocks at once. At
  distance d this reserves ceil(5d / throughput) cycles. Omitting the
  parameter gives zero service time. Simultaneous requests use lowered
  gate index order. VM worker count controls host parallelism only.
* `controller_latency` is the nonnegative delay after decoding, default
  zero. Communication for one job can overlap decoding of the next.
* `feedback_deadline` is the maximum allowed interval from resource
  readout to availability of the decision. It includes queueing, service
  and post-decode latency. Equality passes. The default has no deadline.
  A missed reservation aborts the shot immediately upon admission to
  the queue. This conservative check also reserves conditional Y jobs
  when their quantum branch will be skipped.

Only response time beyond the plan's feedback allowance extends a gate.
The dispatcher holds the affected wires, workspace and route until the
updated end. It shifts subsequent readouts and operations and simulates
the longer histories, including storage of waiting resources. Jobs enter
the queue in readout order even when their gates started in a different
order. Independent lanes can continue. No deadline is applied to the
unused portion of an existing feedback allowance.

The `controller` report counts reservations through the first failure,
including the job that would violate the deadline. The response histogram
and sums of queue, service and extra cycles count jobs across all shots.
Overlapping waits must not be summed to infer the elapsed circuit time.
Use `mean_cycles` for completion time conditional on success of scheduling.
With tracing, `schedules[].controller_jobs` gives per-group readout times,
response components and deadline status. The VM partitions requested
shots into completed shots, `factory.aborted_shots` for exhausted supply
and `controller.timeout_shots` for missed reservations. The selector
adds both abort categories to completed output mismatches. The first
observed failure determines the category, so a tighter deadline can
reduce the number of shots reaching a later supply failure.

This model covers injection feedback only. It omits competing background
decoder traffic, partial decoding before readout, transport contention
and hardware-specific execution times. The results describe simulated
capacity requirements, without measuring wall-clock decoder throughput.

#### Example with concurrent injections

Two independent wires each apply H, T, T-dagger and H. Use distance 3,
two lanes, two attempts, two parallel slots, zero planner noise and
0.001 for both execution rates. The 512 shots use seed 2026. With one
cycle of post-decode latency and a six-cycle deadline, two simultaneous
15-round jobs need a throughput of at least eight rounds per cycle.
At seven, each job takes three cycles and the second response takes
seven. At eight, each takes two and the second response takes five.
A sweep of integer rates 1 through 15 first observed zero missed
reservations at eight. Other circuits may have different bursts.

With throughput five, disabling the deadline yielded 25 supply failures
and 138 wrong outputs. Enforcing the deadline yielded 409 timeouts,
12 supply failures and 24 wrong outputs. At throughput 15 with the
deadline, there were no timeouts, 25 supply failures and 127 wrong
outputs. These counts illustrate why reported completion time alone
cannot establish reliability.

### Incremental service, decoder pools and local calibration

The hybrid VM already pushes detector rounds through a causal sliding
matching window. Elastic controller timing can now overlap service with
extraction. Both `run_surgery_vm` and `select_surgery_distance` accept
`streaming=True`, `decoder_count` and `decoder_profile`. Without these
options the original single-decoder timing is preserved. The number
of modeled decoders is independent of host worker threads.

An injection with 5d rounds releases its first segment after the window
fills, then releases more at the commit interval and flushes at readout.
With an analytical rate the cost per segment is the number of new
rounds divided by the rate, rounded up. A window covering the whole
injection reduces to one release at readout. The analytical release
grid assumes no stalls. A measured profile uses observed decision
boundaries instead. The dispatcher assigns the first segment to the
earliest available decoder, breaking ties by decoder index. All later
segments of that injection stay on that decoder to preserve matching
state. Other injections may use intervening gaps. Each lane serves
released work in arrival order, breaking ties by gate index. Only the
final response is tested against the readout deadline.

With tracing, each controller job records its decoder and segment
arrival, service start and end cycles. Queue time sums segment waits.
The response time runs from readout until the last segment completes
plus controller latency. The aggregate `decoder_busy_cycles` counts
all segment reservations, including work on partially processed jobs
when another job causes an abort. The job histogram counts only jobs
that reached their last segment.

Generate a calibration in a fresh output file and replay a matching
plan with the same decoder window and commit settings.

```sh
python -m examples.qec.surgery_calibrate --distances 3 5 --samples 100 \
  --warmup 10 --cycle-ns 1000000 --output profile.json
python -m examples.qec.surgery_vm --plan selected.json.gz --mode hybrid \
  --elastic --factory-noise 0.001 --noise 0.001 --streaming \
  --decoder-count 2 --decoder-profile profile.json --controller-latency 1 \
  --feedback-deadline 5 --trace --output calibrated.json
```

Pass the parsed JSON as `decoder_profile` in Python. A profile replaces
`decoder_rounds_per_cycle`. The requested distance must have an entry.
An explicit cycle duration in the plan must agree with the profile.
The calibration times one-shot Stream.push and Stream.finish calls on
an isolated injection graph, including matching graph construction
inside the decision. It excludes graph compilation for the probe,
Stim sampling, detector conversion and stream initialization. The
calibration uses the higher empirical 95th percentile of each segment.
For streaming, round each cost up to a whole simulated cycle. For
batch service, sum those same costs and round up once at readout.
A sum of segment percentiles does not estimate an end-to-end percentile.

This model extrapolates isolated host timings to independent decoder
lanes. It does not measure parallel speedup, contention, communication
jitter or hardware performance. Full VM histories can include movement
and idle prefixes absent from the calibration graph. Recalibrate after
changing the decoder, host or window. A cycle duration is a modeling
input, not an inferred clock frequency.

In a two-wire H, T, T-dagger, H simulation at distance 3, a local ARM64
calibration with window 9 and commit 3 produced segment boundaries at
rounds 9, 12 and 15. The measured segment costs were 550876, 791167 and
1219207 ns. At an illustrative 1 ms per cycle, the three services cost
one, one and two cycles. Batch service costs three cycles. With one
cycle of controller latency and a five-cycle deadline, 512 shots at
seed 2026 gave the following results. Both noise rates were 0.001.

| Policy | Lanes | Max response | Timeout | Supply abort | Wrong output | Correct output |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Batch | 1 | 7 | 505 | 7 | 0 | 0 |
| Streaming | 1 | 5 | 0 | 25 | 137 | 350 |
| Batch | 2 | 4 | 0 | 25 | 149 | 338 |
| Streaming | 2 | 3 | 0 | 25 | 138 | 349 |

The first row has no completed data trajectories. A separate schedule
check with two synchronized T gates and two streaming decoders took
2558 response cycles at 1 microsecond per cycle, far beyond the same
deadline. Zero timeouts at 1 ms do not establish microsecond readiness.

### Reusing compiled windows and measuring native CPU service

The patch VM and its online decoder reuse compiled sliding windows.
A program owns the graph, detector adjacency and the farthest nonboundary
endpoint at each detector. The latter preserves the rule that an unseen
endpoint postpones a decision. Within one graph, cache keys include the
left edge, commit boundary, visible right edge and backend. Each worker
retains at most 64 windows and 32768 matching edges per graph per backend. Oversize
windows are compiled without retention. The mutable solver is local to
the calling thread. Frames, syndrome rows and carry bits belong to each
stream. The syndrome byte limit covers the detector buffer separately.

PyMatching remains the default. Select `matching_backend="native"` in
the hybrid VM or distance selector to use FlagQuantum's bundled C++
Sparse Blossom solver. Both VM and selector examples expose
`--matching-backend native`. After rebuilding the extension, each
native push copies a binary detector block into the C++ stream. Window
selection, clipping, matching, parity transfer and buffer compaction
run with the Python interpreter lock released. Each worker owns its
graph cache. A graph mutex serializes access to shared solver arenas.

Up to 64 combined logical and carry labels fit in the native mask.
Wider windows recover parity by tracing matched paths through the
bundled search graph. This covers the 82-label distance-5 injection
window. The standalone Sparse Blossom batch API keeps its 64-label
limit. Wide windows require extra search storage beyond the syndrome
buffer. The dense input path makes one Python call and byte copy per detector block.

```sh
python -m examples.qec.surgery_calibrate --distances 3 5 --backend native \
  --samples 100 --warmup 10 --cycle-ns 1000 --output native.json
python -m examples.qec.surgery_throughput --distance 3 --backend native \
  --batch 1024 --repeats 128 --workers 1 2 4 --trials 5 --output cpu.json
```

Calibration reuses the same graph across samples. Warmup populates the
cache. Recalibrate when switching backends or changing builds. A timing
profile controls the simulated service costs. The matching backend
selects the solver that actually decodes sampled histories. Configure
both when evaluating a deployment. The one-shot statistics below sum
all timed push and finish calls within each trial before taking the
higher empirical 95th percentile. They exclude graph preparation,
simulator sampling, stream construction and transport.

Historical measurements before moving the window loop to C++

| Distance | Previous PyMatching P95 | Cached PyMatching P95 | Python-managed native P95 |
| ---: | ---: | ---: | ---: |
| 3 | 2576.29 us | 74.42 us | 67.30 us |
| 5 | 19063.75 us | 149.54 us | Unsupported |

On the same ARM64 host, a separate replay alternated cache-disabled and
warm-cache runs on identical detector rows. Without retention the window
compiler accounted for 72.4% of measured stream time at distance 3 and
63.0% at distance 5. That timer excludes lazy initialization in the
first decode call. The cache also avoids that repeated initialization.

The throughput command pre-samples one batch, compares each worker's
predictions against uncached PyMatching, warms all worker-local caches
and synchronizes workers with a barrier. The same total number of
replays is split between real threads. The timed interval covers stream
construction, input pushes and final decisions. Results are median
injection trajectories per second over five trials.

Historical throughput with Python-managed windows

| Distance | Backend | Shots per batch | One thread | Two threads | Four threads |
| ---: | --- | ---: | ---: | ---: | ---: |
| 3 | Native | 1 | 17370 | 15697 | 13509 |
| 3 | Native | 1024 | 703889 | 1308404 | 1784901 |
| 3 | PyMatching | 1024 | 800926 | 815771 | 718676 |
| 5 | PyMatching | 512 | 119338 | 118462 | 109280 |

Threading helped the large native batch on this host. It reduced
throughput for single-shot replay. These figures exclude fresh detector
generation and do not establish closed-loop hardware timing. In the
two-synchronized-T scheduling check, the earlier distance-3 native profile
gave 63 cycles at 1 microsecond per cycle and 4 at 10 microseconds,
with two streaming decoder lanes and one cycle of controller latency.
Only the latter met the five-cycle deadline. The original profile in
this comparison was remeasured before the change on the same host.

### Native streaming measurements

On the ARM64 development host with Python 3.12.14, Stim 1.16.0 and
PyMatching 2.4.0, 100 single-shot injection trials after ten warmups
gave these whole-stream times. Both backends used seed 2026 and noise
0.001. Host scheduling affects tail latency.

| Distance | PyMatching median | PyMatching P95 | C++ median | C++ P95 |
| ---: | ---: | ---: | ---: | ---: |
| 3 | 75.46 us | 80.29 us | 12.54 us | 33.67 us |
| 5 | 163.71 us | 375.87 us | 41.63 us | 98.50 us |

Native trajectories per second with the same replay procedure

| Distance | Batch | Replays per trial | One thread | Two threads | Four threads |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | 1 | 2048 | 83538 | 26806 | 13008 |
| 3 | 1024 | 128 | 755973 | 1205417 | 2056050 |
| 5 | 512 | 48 | 101486 | 161507 | 260926 |

For two simultaneous T requests, two streaming decoders and one
controller cycle, simulated worst responses at 1, 5 and 10 microseconds
per cycle were 32, 4 and 3 cycles at distance 3 and 94, 9 and 4 at
distance 5. These simulations use per-segment P95 service times.
They exclude device I/O and do not guarantee hardware deadlines.

A separate replay checked injection, CX, H and storage at distances
3, 5 and 7 with noise 0.003, windows of 9 and 5 rounds and commits
of 3 and 1 respectively. All 98304 trajectories agreed with PyMatching
on final logical frames. Commit positions, decision counts and peak
buffer dimensions agreed after each push. Both matchers use the same
underlying decoding algorithm. This check measures implementation
agreement and does not establish a logical error threshold.

### Packed native syndrome input

Native hybrid probes group consecutive detector rounds up to the next
possible commit, flushing any partial group when the VM requests a
prefix or a final result. Rounds still enter the matching window in
order. A deferred commit retries as soon as another round arrives.
Multi-shot probes can use Stim's detector-major packed records directly.
Single-shot probes pack detectors across round boundaries. The private
stream interface also accepts individual dense rows.

The native packet uses little-endian bits with zero padding at the end
of each row. Each packet carries its round widths separately. The decoder
checks the total width, payload size, padding and fixed buffer capacity
before consuming any rounds. Fixed-capacity windows use one byte per shot
and detector. The capacity check accounts for intervening commits.
Dynamic native windows retain sorted detector indices.

To time ready-to-consume single-shot packets, rebuild the C++ extension
and run the following command. Omit `--packed` to time dense pushes.

```sh
python -m examples.qec.surgery_calibrate --distances 3 5 --backend native \
  --packed --samples 300 --warmup 20 --cycle-ns 1000000 --output packed.json
```

The calibration planner replays zero events to locate prefix decisions
from graph topology and round widths. It merges the terminal readout
with the last segment. The profile records the input mode in `packed`.
The measured interval includes pushes and final decoding. It excludes
packing, sampling, transport, graph construction and stream creation.
A VM requesting intermediate prefixes can cause extra packet flushes.

A separate paired ARM64 replay rotated the execution order of three
input paths on identical injection samples. Each path had 20 warmups
and 300 measurements at noise 0.001. The table shows whole-stream P95
times using the higher empirical percentile. The final column includes
NumPy concatenation, packing and conversion to bytes. Round widths and
group boundaries were precomputed. This replay flushes every decision
and the remaining tail separately, so its packet counts can exceed
the number of calibration segments.

| Distance | Pushes dense / packed | Payload bytes dense / packed | Dense | Prepacked | Pack and push |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | 16 / 4 | 340 / 43 | 23.00 us | 12.38 us | 21.79 us |
| 5 | 26 / 7 | 1644 / 207 | 62.88 us | 41.46 us | 64.29 us |

The distance-5 gain disappeared when converting dense NumPy blocks
inside the timed loop. The byte counts exclude width metadata. The
two-injection scheduling simulation using prepacked calibration and
two streaming decoders yielded 13 and 82 cycles at a 1 microsecond
cycle for distances 3 and 5 respectively. Neither met five cycles.
At 10 microseconds per cycle the responses were 2 and 4 cycles.
These results describe a CPU replay and simulated feedback.

### Reading packed Stim records directly

Native hybrid probes now borrow the packed NumPy arrays exported by
Stim 1.16.0 for the duration of each decoder call. Stim still materializes
the export. The bridge
removes Python-side row concatenation, repacking and conversion to bytes.
It counts the new events as it fills the window, before applying any
carry corrections. The dense and prepacked interfaces remain available.

A single shot uses a detector bit vector, including prefixes ending in
the middle of a byte. Multiple shots use detector-major packed rows.
The decoder checks the cumulative detector count against its own stream
position and consumes only the new suffix. For small tails whose prior
history is more than eight times the new width, individual row reads
avoid repeated large exports when the prefix exceeds 4096 detectors or
its detector-major representation exceeds 64 KiB. These cutoffs are
CPU heuristics. The buffer capacity still applies to the working window.

Run the paired measurement and the separate calibration as follows.

```sh
python -m examples.qec.surgery_record_replay --distances 3 5 --shots 1 19 128 \
  --samples 300 --warmup 20 --output paired.json
python -m examples.qec.surgery_calibrate --distances 3 5 --backend native \
  --stim-record --samples 300 --warmup 20 --cycle-ns 1000000 --output record.json
```

The paired measurement rotates three implementations over the same live
injection prefixes. Each interval includes detector export, raw event
counting, ingestion and decoding through the final frame. Times exclude
simulation steps, graph construction and stream initialization. The
middle column of timings uses the revised read strategy while retaining
the previous copy operations. Values below are empirical P95 in
microseconds per batch on the ARM64 development host, with rounding
to the higher sample and 300 trials after 20 warmups.

| Distance | Shots | Previous | Revised reads with copies | Borrowed arrays |
| ---: | ---: | ---: | ---: | ---: |
| 3 | 1 | 22.17 | 15.17 | 12.63 |
| 3 | 19 | 52.00 | 45.92 | 47.46 |
| 3 | 128 | 192.42 | 190.58 | 190.00 |
| 5 | 1 | 115.00 | 62.25 | 54.46 |
| 5 | 19 | 324.21 | 291.13 | 286.88 |
| 5 | 128 | 1433.62 | 1375.92 | 1374.38 |

Most single-shot savings came from the revised tail reads. Borrowing
arrays gave little additional benefit at 128 shots. At distance 3 with
19 shots the copy control had a slightly lower P95 than borrowing.

The separate `--stim-record` calibration includes export. The older
`--packed` calibration assumes the input bytes are ready. Both combine
terminal readout with the last service segment. For two simultaneous T
requests, two streaming decoders and one controller cycle, the record
profile yielded simulated responses of 9 and 48 cycles at distances
3 and 5 with a 1 microsecond cycle. At 2 microseconds distance 3 took
4 cycles. At 5 microseconds distance 5 took 5 cycles. These are modeled
responses based on per-segment P95 values, without device transport.

### Fused Stim frame simulation and matching

Select `matching_backend="fused"` in the experimental hybrid VM or
distance selector. Both example CLIs accept `--matching-backend fused`.
This requires the optional embedded Stim build on macOS arm64 or Linux
x86-64. Python Stim is still used to construct circuits and derive
detector graphs. PyMatching remains the default. The existing `native`
path remains available with an ordinary Sparse Blossom build.

```sh
FQ_BUILD_EMBEDDED_STIM=1 python setup.py build_ext --inplace
python -m examples.qec.surgery_fused_replay --distances 3 5 --shots 1 19 128 \
  --samples 300 --warmup 20 --output paired.json
```

The fused path compiles each program's extraction fragments and terminal
readout once. Each probe owns a simulator, RNG and matching stream.
Within one requested advance, C++ processes each fragment, injects
ordered faults after its extraction tick, and reads the simulator's
SIMD-padded detector rows directly into the matching window. It reuses
the detector storage for the next fragment and keeps measurement history
according to the circuit's maximum lookback. The Python interpreter lock
is released during this loop. Only counters and the terminal observable
frame cross the bridge. The matcher retains uncommitted events
across advances. Advancing beyond a VM boundary requires a new call.

In the paired CPU replay, native and fused probes use the same seeds,
shots and decision boundaries. The run order alternates within each pair.
The timer includes simulated extraction, fault processing, incremental
decoding and final frame readout. It excludes circuit compilation, probe
construction, first-use cache setup after warmup and result comparisons.
Each row summarizes five ARM64 runs with 20 warmups and 300 recorded
injection trials per run. Times are the median across runs of each
run's higher empirical 95th percentile in microseconds per batch.

| Distance | Shots | Native P95 | Fused P95 | Runs with lower fused P95 |
| ---: | ---: | ---: | ---: | ---: |
| 3 | 1 | 154.50 | 120.04 | 5/5 |
| 3 | 19 | 188.50 | 149.42 | 5/5 |
| 3 | 128 | 361.67 | 317.71 | 5/5 |
| 5 | 1 | 718.21 | 583.25 | 4/5 |
| 5 | 19 | 970.92 | 805.17 | 5/5 |
| 5 | 128 | 2847.00 | 2643.25 | 4/5 |

These measurements include the cost of generating the detector data.
They cannot be substituted for decoder-only latency or a hardware
feedback guarantee. One distance-5 single-shot run had higher P95 on
the fused path. A separate same-host replay of 98304 trajectories across
distances 3, 5 and 7 agreed with PyMatching on VM prefix counters, peak
window dimensions, observed flips and final predictions. Stim seeds
may give different samples across versions or SIMD configurations.

### Sparse input and incremental overlap corrections

Dynamic native and fused streams now maintain a sorted list of fired
detectors per shot. Packed records skip zero bytes. At a decision, the
stream drops committed events, rebases the surviving indices and toggles
only the predicted carry destinations. An empty syndrome can skip
matching. Fixed-capacity streams retain the byte-bounded detector
buffer, including its dense scan. Detector capacity does not include
matcher workspace, event lists or caches.

The private native `_Stream.push_sparse(events, width)` accepts one
round of sorted, unique (shot, detector) pairs as an N by 2 NumPy int64
array. Detector indices are zero-based within the round. Supply the full
width even when no detector fires. The decoder checks pair order and
bounds before committing any part of that round. Coordinate input can
be mixed with packed and dense pushes. Its byte snapshot costs 16 bytes
per event. Use the existing packed input when that is smaller.

A cached compiled window can remember up to 128 corrections for
component syndromes with at most four events and eight flipped labels. The exact
event list must match within the same graph, left boundary, commit
boundary and visible right edge. Hash collisions cause replacement.
The cache is worker-local, bounded by the lifetime of the window, and
disabled when the graph edge budget prevents retention. Each table
uses about 14 KiB on a 64-bit host. No partially solved matching is
carried into a different graph. See the component counters below for
the distinction between shot windows and individual solver calls.

```sh
python -m examples.qec.surgery_sparse_replay --distances 3 5 --shots 1 128 \
  --warmup 15 --samples 150 --output inputs.json
```

This command times prepared input, pushes and final decoding. It excludes
event generation and conversion into the input format. Each mode owns a
separate cache. At distance 5 for batches of 128, the coordinate payload
averaged 41261 bytes versus 26304 detector-major packed bytes at noise
0.001. A sparse internal representation does not require sending
coordinates.

A separate ARM64 replay compared the previous extension at 63ce8114
and 6b3afe8d using identical inputs in alternating order. Each
of three runs used the same seeds, 30 warmups and 300 new measured
batches. Values below are medians of the three empirical P95 times in
microseconds per batch. Packed service starts with prepared packets.
Fused service includes Stim simulation. Both exclude stream construction.

| Distance | Shots | Packed previous | Packed updated | Fused previous | Fused updated |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | 1 | 5.38 | 5.38 | 119.29 | 119.21 |
| 3 | 128 | 192.08 | 140.46 | 321.54 | 264.63 |
| 5 | 1 | 32.83 | 31.50 | 547.50 | 548.33 |
| 5 | 128 | 1420.75 | 1180.75 | 2105.71 | 1852.00 |

At 128 shots, exact reuse accounted for 4.93% and 0.32% of nonempty
shot windows at distances 3 and 5. Empty windows are excluded from
these rates. The paired timings include all changes to ingestion and
matching. Single-shot fused service showed little change. These CPU
measurements do not establish a hardware feedback deadline.

### Matching independent detector components

For each retained window, the native decoder partitions the clipped graph
using only edges between real detectors. The virtual boundary can absorb
arbitrarily many defects, so it imposes no shared parity constraint.
A connected component without a boundary still needs even parity.
The decoder preserves detector order within each component and uses
the original window's weight scale, label space and matcher. Shared
logical labels and carry corrections combine by XOR.

A new shot can reuse an unchanged component while another component
requires matching. The event indices identify the component within
that exact window. Moving a window can change connectivity, weights or
carry labels, so it always requires a separate lookup. An uncached
window uses the original whole-syndrome solve. The additional retained
index uses space linear in detector count, edges and their labels.

For a component with exactly two fired detectors, let the lightest
incident weights at the two detectors be a and b. Every alternative
to their direct edge uses two distinct incident edges, including a
solution that sends both defects to the boundary. All weights are
nonnegative. A direct edge strictly lighter than a + b is therefore
optimal. The index checks this sufficient condition after integer
quantization. Ties and inconclusive bounds go through normal matching
or exact cache lookup.

The private native stream exposes two sets of counters.

- `matching_stats()` classifies each shot window once. A solve includes
  a direct pair or a Blossom call. Reuse means every active component
  hit the cache. Empty windows have no events.
- `component_stats()` separates Blossom calls, component cache hits and
  direct pairs. The partial window counter counts windows with both
  cache hits and newly computed corrections. It overlaps the first
  counter's solved windows. With retention disabled, a whole nonempty
  window counts as one Blossom call.

#### Single-shot commits and full injection replay

A paired ARM64 CPU replay compared 6b3afe8d with component matching
on identical inputs. The injection circuit used noise 0.001, a nine-round
window and a three-round commit. All entries are medians of three P95
measurements in microseconds, using the higher order statistic in each
run. The same seeds repeat across runs. A positive change means slower
service. Graph creation, stream creation and hardware I/O are excluded.

The first experiment times a single prepared, detector-major round
push that commits one window. It excludes noncommitting pushes and
final drain. After 30 warmups each run used 1,000 shots with retained
windows or 100 shots with fresh graphs. Fresh graphs include window
compilation in the timed call. Commits within a shot are correlated.

| Distance | Window | Commits per run | Previous | Component | Change |
| ---: | --- | ---: | ---: | ---: | ---: |
| 3 | Retained | 3000 | 1.167 | 1.375 | +17.8% |
| 3 | Fresh | 300 | 187.958 | 200.209 | +6.5% |
| 5 | Retained | 6000 | 4.625 | 4.708 | +1.8% |
| 5 | Fresh | 600 | 1145.834 | 1176.125 | +2.6% |

The second experiment times all packets and final drain for one batch.
Packed service uses prepared detector data. Fused service includes Stim
simulation. Each run used 30 warmups and 300 measured batches. The last
column counts runs with a lower P95 out of three.

| Distance | Shots | Mode | Previous | Component | Change | Faster runs |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 3 | 1 | packed | 5.21 | 5.92 | +13.6% | 0 |
| 3 | 1 | fused | 102.46 | 102.17 | -0.3% | 1 |
| 3 | 128 | packed | 138.12 | 103.88 | -24.8% | 3 |
| 3 | 128 | fused | 248.54 | 217.17 | -12.6% | 3 |
| 5 | 1 | packed | 28.46 | 28.83 | +1.3% | 0 |
| 5 | 1 | fused | 548.58 | 550.42 | +0.3% | 0 |
| 5 | 128 | packed | 1060.75 | 964.12 | -9.1% | 3 |
| 5 | 128 | fused | 1617.58 | 1509.29 | -6.7% | 3 |

Component counters describe algorithmic work. They do not predict a
deadline. Partitioning, indexing and multiple small solves add costs,
particularly on fresh windows. Replay results depend on the device,
the graph, the error model and the fraction of reusable syndromes.

### Adaptive selection for single-shot streams

For a retained native window with one shot, the decoder sends up to
two events directly to the whole-window correction lookup. A certified
direct edge is still eligible. For more events it inspects the active
components. If none contains exactly two events, it uses the complete
syndrome as one key and makes at most one Blossom call. Otherwise it
uses component matching so independent pairs can take the shortcut.
A two-event component is only a candidate. The strict integer weight
test still applies. Multiple shots keep component reuse, skipping
grouping when both events of a two-event syndrome share a component.
These are fixed heuristics, without hardware-specific timing thresholds.

Both routes share the exact event cache. A nonempty key restricted to
one component is valid on either route because other components have
no events in a whole-window lookup for that same key. The window owns
the group scratch storage and clears it even when matching fails. The
graph mutex serializes use. This retains scratch capacity between streams
until window eviction. The input byte limit excludes this memory.
Existing component counters count a whole solve or whole cache hit as
one unit. No public API or decoder option changes.

The following ARM64 replay compares 6b3afe8d (whole), 50ae8d82 (local)
and adaptive dispatch on identical injection inputs, cycling through
all six execution orders. Noise was 0.001 with nine visible rounds and
three committed rounds. The table reports the median P95 in microseconds
across three runs with identical seeds and 30 warmups. Each percentile
uses the higher order statistic. Change is relative to local matching.
Positive values mean slower service.

| Distance | Shots | Service | Whole | Local | Adaptive | Change | Faster runs vs local |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 3 | 1 | warm | 3.167 | 3.500 | 3.167 | -9.5% | 3/3 |
| 3 | 1 | cold | 436.708 | 462.625 | 479.542 | +3.7% | 2/3 |
| 5 | 1 | warm | 11.250 | 11.166 | 11.375 | +1.9% | 0/3 |
| 5 | 1 | cold | 2666.042 | 2682.625 | 2755.333 | +2.7% | 0/3 |
| 3 | 1 | packed | 9.958 | 10.833 | 10.042 | -7.3% | 3/3 |
| 3 | 1 | fused | 196.916 | 192.959 | 193.250 | +0.2% | 2/3 |
| 3 | 128 | packed | 237.167 | 181.208 | 177.583 | -2.0% | 2/3 |
| 3 | 128 | fused | 470.667 | 410.667 | 418.042 | +1.8% | 1/3 |
| 5 | 1 | packed | 65.500 | 63.375 | 63.834 | +0.7% | 1/3 |
| 5 | 1 | fused | 983.833 | 981.375 | 998.333 | +1.7% | 2/3 |
| 5 | 128 | packed | 2439.500 | 2281.292 | 2315.667 | +1.5% | 0/3 |
| 5 | 128 | fused | 3617.875 | 3359.791 | 3358.291 | -0.0% | 1/3 |

Warm and cold rows time one prepared detector-major push that commits
one window. Warm runs use 1,000 shots with retained windows. Cold runs
use 100 shots with fresh graphs, including compilation of each window
on first use. Commits within a shot are correlated. Packed and fused
rows cover the complete circuit and drain for 300 batches per run.
Packed inputs are prepared in advance. Fused service includes simulation.
Graph and stream construction and hardware communication are excluded.
These measurements do not establish a feedback deadline.

### Preparing native windows before detector input

Native and fused surgery probes prepare matchers when a probe is created.
A program caches the sizes of detector-bearing rounds, including the
tail. The planner uses those sizes and the graph's reach constraint to
enumerate the same commit boundaries as online decoding. The final
drain is included. Preparation never simulates shots, advances a frame
or consumes a detector result. It leaves the input buffer, prediction
and matching counters untouched.

A private native stream can call `stream.prewarm(widths)` before its
first round. Supply a tuple describing every round that will be pushed,
including zero widths if empty rounds will be pushed explicitly. The
return value is the number of cache hits and new builds during planning.
Both contribute to the worker's graph cache counters. Streams that skip
this call continue to build windows on demand. No public option changes.

Preparation stops before exceeding 64 windows or the worker's edge
budget. A zero budget disables preparation. An unretained suffix,
a different schedule or intervening eviction can cause online builds.
The exact window key is checked on every decision. Preparation does
not reserve memory for shot buffers or remove input capacity checks.
If the VM creates a probe during execution, that stage pays the setup
cost. Only calls after probe construction benefit from preparation.

#### Paired native replay against f31051df

These are ARM64 CPU timings in microseconds for one injection shot at
noise 0.001 with a nine-round window and three-round commits. Each row
compares the previous and prepared streams on the same packets. Values
are medians of three empirical P95s using the higher order statistic.
Fresh graphs use 100 shots per run and retained graphs use 300, after
ten warmups. Order alternates and seeds repeat across runs.

| Distance | Graph | Phase | Previous | Prepared |
| ---: | --- | --- | ---: | ---: |
| 3 | Fresh | Setup | 0.708 | 773.792 |
| 3 | Fresh | First committing push | 272.500 | 3.417 |
| 3 | Fresh | Service through drain | 1047.541 | 16.042 |
| 3 | Fresh | Setup plus service | 1048.166 | 785.958 |
| 3 | Retained | Setup | 0.209 | 0.750 |
| 3 | Retained | First committing push | 1.250 | 1.209 |
| 3 | Retained | Service through drain | 8.084 | 7.958 |
| 3 | Retained | Setup plus service | 8.250 | 8.583 |
| 5 | Fresh | Setup | 2.084 | 11323.166 |
| 5 | Fresh | First committing push | 834.625 | 9.333 |
| 5 | Fresh | Service through drain | 11353.375 | 83.250 |
| 5 | Fresh | Setup plus service | 11354.292 | 11375.041 |
| 5 | Retained | Setup | 0.250 | 1.334 |
| 5 | Retained | First committing push | 3.584 | 3.542 |
| 5 | Retained | Service through drain | 40.500 | 40.375 |
| 5 | Retained | Setup plus service | 40.708 | 41.625 |

The first committing push is part of service. Setup includes stream
construction and matcher preparation. The total measures setup through
drain directly. Separate percentiles are not additive. Timing excludes
graph creation, schedule extraction, input generation, teardown and
hardware communication. All four windows at distance three and seven
windows at distance five fit the default budget. Fresh prepared streams
built no matchers during service. This shifts work to setup and does
not establish a hardware deadline.

### Reusing compiled histories across VM executions

Repeated calls to `run_surgery_vm` in the same Python process can reuse
compiled gate and lane programs. The cache is automatic. A lane key
includes distance, noise, matching backend, register width, injection
wire and the ordered sequence of local operations, operands, stages,
patch roles, move counts and durations. Gate keys include the channel,
distance and noise. Absolute time, sampled flips, seeds, shot counts
and injected faults belong to the current execution. Window boundaries
are still checked separately by each matcher.

The process keeps at most 12 templates. Their combined
number of edges, detectors and extraction rounds is limited to 131,072.
Oversized entries bypass retention. This limit is a count, not a byte
limit. Active tasks can hold evicted templates until they finish.
Concurrent requests for the same missing key share a compilation.
A failed compilation is not retained.

The in-memory cache uses GreedyDual-Size-Frequency eviction. Each load
measures the time to restore or compile the program, including optional
disk publication. A program's weight is this duration (at least 1 ms)
divided by its unit count (at least one). Priority starts at the last
evicted priority plus this weight. Each direct hit refreshes priority
using that same eviction floor plus weight times the number of accesses,
capped at 32 accesses. The lowest priority leaves first, with the least
recently used entry breaking ties. As entries leave, the rising floor
lets new programs displace formerly popular ones. Concurrent waiters do
not increase frequency. The timing measurements can change eviction
order between runs. The memory section of `surgery_cache_info()` reports
the policy and cumulative eviction count. Explicit invalidation resets
priorities and leaves the counters intact.

Each retained native or fused template keeps up to two idle native graphs.
A probe takes exclusive ownership of one graph or creates its own if
all are busy. Only successful completion returns a graph to the pool.
The native extension clears correction entries before reuse. The new
probe has its own stream, counters, simulator or frame cursor, and seed.
Individual native graphs retain the existing window and edge limits.
PyMatching keeps its worker-local decoder storage. Rebuild the bundled
extension when updating the Python package.

#### Repeated VM jobs on ARM64

Two isolated interpreters loaded the preceding wheel at 4102a223 and
the updated wheel. Each call used an H on wire zero followed by CX
from zero to one. Each hybrid job used two workers, 32 shots, noise
0.001, window nine and commit three. Order alternated between versions.
The two warmups and 24 measured jobs per configuration used changing
seeds. All paired results matched, including traces. Each timing covers
one complete VM call, including worker creation and teardown. Plan
construction and process startup are excluded.

| Distance | Backend | Previous P50 ms | Reuse P50 ms | Previous P95 ms | Reuse P95 ms |
| ---: | --- | ---: | ---: | ---: | ---: |
| 3 | native | 191.104 | 1.573 | 194.808 | 1.760 |
| 3 | fused | 193.787 | 1.496 | 200.619 | 1.622 |
| 5 | native | 828.443 | 18.367 | 847.579 | 19.177 |
| 5 | fused | 837.400 | 17.675 | 867.762 | 19.030 |

Percentiles use the higher order statistic. The small sample makes P95
sensitive to individual runs. These measurements apply to repeated
histories that fit in the cache. A new process, new schedule, different
noise model or eviction may require fresh compilation. The measurements
do not predict physical device feedback latency.

### Reusing decoding graphs after a process restart

Set `FQ_SURGERY_CACHE_DIR` to a private, writable directory before
starting the VM. Leave it unset or empty to disable disk access. For
example, run the same surgery workload in two separate interpreters
with this environment setting.

```sh
export FQ_SURGERY_CACHE_DIR="$PWD/.fq-cache"
```

The first process publishes each eligible graph under `surgery-graphs/`.
The next process can skip the detector error model and graph conversion.
In-memory program reuse takes precedence. Changing the environment does
not flush existing in-memory entries. The disk cache contains edge
endpoints, probabilities and observable labels. It does not persist
shots, corrections, simulator state or live matchers. Each process validates the graph
and prepares native windows. VM jobs can also restore round templates
as described below.

A SHA-256 key covers the format revision, FlagQuantum and Stim versions,
PyMatching version for native graph conversion, conversion path, noise,
dimensions and generated circuit. Ordered instructions include tags,
targets, unrounded arguments and nested repeat blocks. A changed key is
a miss. Bump the format revision for incompatible graph compiler changes
within one release. Old files remain eligible for replacement.

Each of 128 slots holds at most one 4 MiB record with at most 131,072
edges. Larger graphs bypass storage. The complete key and a checksum
cover the binary payload. A reader reconstructs validated graph objects
using the current circuit dimensions. A missing, corrupt or incompatible
entry triggers compilation. A temporary file in the same directory is
atomically renamed on publication. POSIX workers coordinate cold misses
through the slot locks described below.
Slot collisions replace a record and can reduce hit rates. Failed writes
leave normal execution available. The checksum detects damage and does
not authenticate writers. Use a trusted directory. Stop writers before
removing the cache subdirectory to reclaim space.

#### First VM call in a fresh process with the original JSON format

The ARM64 test launches a new isolated Python interpreter for every
measurement. It runs H on wire zero followed by CX from zero to one.
Each hybrid VM call uses 32 shots, two workers, noise 0.001, a nine-round
window and a three-round commit. Each configuration has five matched
triples with a new seed and empty directory per triple. The writer exits
before the reader starts. The off run alternates between first and last.
Every graph lookup in the reader was a hit. All three results in each
triple matched, including execution traces.

| Distance | Backend | Off ms | First write ms | Reload ms | Whole process off ms | Whole process reload ms |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 3 | native | 278.28 | 286.47 | 175.16 | 974.62 | 870.57 |
| 3 | fused | 261.10 | 275.77 | 185.74 | 929.43 | 910.03 |
| 5 | native | 1087.57 | 1185.34 | 468.41 | 1794.41 | 1148.78 |
| 5 | fused | 1080.72 | 1078.38 | 466.84 | 1740.30 | 1128.54 |

Entries are medians. VM time excludes imports and plan construction.
Whole-process time includes startup, imports, plan creation, the VM
call, result hashing, IPC and shutdown. The three modes use the same
wheel. These measurements describe this circuit and host only.

#### Binary graph reload for native and fused jobs

Revision two replaces the JSON payload. The directory setting, checksums,
limits and atomic publication policy are unchanged. Revision one keys
miss on the first run, which regenerates the graph. Rebuild the bundled
Sparse Blossom extension for direct native loading. The Python reader
also accepts the new format.

After the 32-byte key and 32-byte checksum, the payload starts with
`FQG2` and an unsigned 32-bit edge count. Each edge stores two unsigned
32-bit detector endpoints, a binary64 probability, an unsigned 32-bit
label count and that many unsigned 32-bit labels. Fields are little
endian without padding. The readers check counts, endpoints, probabilities,
canonical order, label bounds and complete consumption of the payload.
Native loading computes matching weights from the original probabilities.
Only immutable edges are shared. Each active matcher owns its workspace.
This avoids building Python edge objects and a second Python adjacency
index on native and fused VM hits. The graph-only path still prepares the graph key,
frame plan and native windows.

The following ARM64 comparison uses two isolated wheel installations,
3dc13a28 for JSON and the updated wheel for binary. Each configuration
used separate cache directories, one writer per version and five reload
pairs. All 48 calls ran in fresh processes. Both versions returned the
same full result for each pair. The two-qubit circuit applies H then CX
in hybrid mode with 32 shots, noise 0.001, a nine-round window and
three-round commits. A single worker keeps the three read intervals
disjoint. The versions alternate order with matching seeds in each pair.

| Distance | Backend | JSON read ms | Binary read ms | JSON VM ms | Binary VM ms | JSON KiB | Binary KiB |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | native | 5.587 | 0.321 | 166.791 | 160.888 | 98.558 | 59.453 |
| 3 | fused | 5.781 | 0.356 | 172.767 | 163.122 | 98.558 | 59.453 |
| 5 | native | 27.741 | 0.715 | 449.321 | 420.921 | 584.062 | 331.918 |
| 5 | fused | 27.002 | 0.628 | 457.675 | 413.248 | 584.062 | 331.918 |

Values are medians of five cache hits per configuration. Read time sums
three file reads, checksums and payload conversions in each job. VM
time includes these reads, key generation, matcher setup and execution.
It excludes interpreter startup, imports and execution plan creation.
The small sample and single host limit generalization. The earlier
two-worker JSON results use a different timing setup.

### Reusing generated Stim rounds after restart

The same optional `FQ_SURGERY_CACHE_DIR` setting enables VM round
templates. Keep this directory private. Templates reveal generated
circuit instructions and parameters. Disable disk caching by unsetting
the variable before starting the process. To remove stored data, stop
writers and remove the `surgery-templates`, `surgery-graphs` and
`surgery-eight_proofs_disk` subdirectories.

A template contains losslessly serialized Stim fragments, their ordered
indices including the unticked tail, and the full key for the separate
binary graph. Repeated fragments share a table entry. The schedule key
includes the gate or lane inputs, distance, noise, backend, generator
revision, graph schema and FlagQuantum, Stim and PyMatching versions.
Bump the generator revision whenever the same schedule can produce
different rounds. Seeds, sampled results and injected faults remain
local to each execution. The graph and template each use a separate
128-slot table with a 4 MiB limit per file. A template has at most
131,072 fragment references.

On a hit the VM parses the distinct fragments, restores their order,
derives graph dimensions and validates the referenced graph. This skips
channel generation, tick splitting and circuit hashing. It also supplies
the original round text to fused frame preparation. Each process still
creates its own native matchers, frame plan and live shot state. Missing
or incompatible records fall back to compilation. A valid graph can
still be reused when its round table is missing. Standalone graph
construction continues to use the graph-only path.

#### First VM call after restart

The ARM64 comparison uses the graph-only wheel at b484ef7f and the
template wheel. Each of four configurations has one initial writer per
version and five fresh reader processes per version. The paired calls
use the same seeds and alternate execution order. The workload is H on
wire zero followed by CX from zero to one, with 32 hybrid shots, one
worker, noise 0.001, a nine-round window and three-round commits. All
24 paired results matched. Every new reader restored all three templates.

| Distance | Backend | Graph VM ms | Template VM ms | Graph process ms | Template process ms | Graph KiB | Template plus graph KiB |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | native | 175.461 | 14.690 | 899.373 | 694.738 | 59.453 | 118.772 |
| 3 | fused | 167.362 | 15.510 | 833.671 | 690.752 | 59.453 | 118.772 |
| 5 | native | 441.293 | 48.368 | 1225.956 | 747.151 | 331.918 | 516.567 |
| 5 | fused | 433.312 | 51.336 | 1100.354 | 709.915 | 331.918 | 516.567 |

The table reports reload medians. VM time excludes interpreter startup,
imports and plan construction. Process time also includes those steps,
result hashing, communication and shutdown. First writers pay for
serialization. The measurements cover five reloads per configuration
on one CPU host and do not imply a hardware feedback deadline.

### Precompile and inspect a static VM plan

Use the experimental entry points with the same mode, backend, noise
and window settings as the execution. Both calls default to statevector
mode with PyMatching. The example assumes a compiled execution plan.

```python
from flagquantum.experimental import qec

options = dict(mode="hybrid", matching_backend="native", noise=0.001,
               window=9, commit=3)
warm = qec.precompile_surgery(plan, **options)
before = qec.surgery_cache_info()
result = qec.run_surgery_vm(plan, shots=32, seed=51, **options)
after = qec.surgery_cache_info()
print(warm, after["memory"]["hits"] - before["memory"]["hits"])
print(after["templates"], after["graphs"])

# Retire this release when its compiled data should be rebuilt.
qec.invalidate_surgery_cache(version=after["version"])
```

Planning visits both outcomes of guarded Y operations without sampling
shots. Control mode has no decoder programs. The request count includes
repeated lane lookups. Statevector mode requests each gate kind once.
Retained native and fused programs also prepare decoder windows. Fused
programs prepare the embedded frame plan. PyMatching creates its matchers
during execution. Large plans can evict earlier programs, and controller
or factory retiming can introduce histories absent from the static plan.

Lookup counters accumulate in the current process across directories and
invalidations. Each layer reports hits divided by hits plus misses, or
null before the first lookup. Concurrent callers waiting for a pending
compile in memory count as waits. A disk wait can also produce a hit
or miss after the slot is checked again. A memory hit bypasses both disk layers. A
template hit requires a valid referenced graph. Memory units sum edges,
detectors and rounds. File and byte counts include all occupied slots in
the configured directory, including obsolete records. These counts can
change while other workers publish files.

Invalidation matches an exact FlagQuantum version. For the running
version it releases local retained programs and eight-edge certificates. In a configured directory
it atomically changes that version's generation marker. Processes using
this protocol observe the change on subsequent lookups. Active work
can finish. Without a directory only the calling process is affected.
Old slots are overwritten during normal replacement. To reclaim space
immediately, stop writers and remove the three cache subdirectories. Keep
generation markers while records remain. Older builds that predate
generation markers cannot honor this operation.

### Reclaim retired disk records

After invalidation, preview the recoverable space for a version and
remove its retired slots when convenient. These operations use the
configured private directory. A disabled disk cache yields zero counts.

```python
from flagquantum.experimental import qec

version = qec.surgery_cache_info()["version"]
preview = qec.prune_surgery_cache(version=version, dry_run=True)
print(preview["templates"], preview["graphs"], preview["eight_proofs_disk"])
cleanup = qec.prune_surgery_cache(version=version)
print(cleanup["removed"], cleanup["reclaimed_bytes"])
```

Pruning defaults to the running package version. Each layer reports
eligible file counts and bytes. The top-level totals count actual
removals and logical file lengths. A preview performs no removals.
Concurrent work can change the eligible set between calls.

New graph and template records append two SHA-256 digests covering the
release name and generation token respectively. The 64-byte trailer
counts toward the 4 MiB slot limit. A domain-separated checksum covers
the key, payload and trailer. Readers strip the trailer before decoding.
Legacy records remain readable. Pruning skips untagged records,
unverified checksums, symlinks, other releases and the current generation.
Without a generation marker there is no proven retirement to reclaim.
A damaged marker raises an error. Use a trusted cache directory.

Pruning requires POSIX directory locks. It holds one layer's lock during
the scan, serializing publication while readers continue. A job that
started before invalidation may publish a retired record after the scan.
A later pass can reclaim it. Stop older writers before pruning because
they do not take the lock and may replace tagged records. Older readers
treat tagged records as misses. For full removal including legacy data,
stop writers and remove the three data subdirectories.


### Share cold compilation across processes

Point workers at the same trusted local directory before starting them.
On POSIX filesystems with working advisory locks the VM coordinates
cold template, graph and eight-edge proof requests automatically.

```sh
export FQ_SURGERY_CACHE_DIR="$PWD/.fq-cache"
export FQ_SURGERY_CACHE_WAIT_SECONDS=30
```

A valid disk hit needs no compilation lock. After a miss, the worker
claims the corresponding slot and rechecks its full key and checksum.
Only a continuing miss requires compilation. A template holds its slot
while building the graph and publishing the round table. The two layers
have separate lock files, and graph builders never acquire template
locks. Unrelated slots can compile concurrently. Slot collisions may
serialize unrelated keys. Native matcher state stays process-local.

The wait limit applies separately to each slot. The default is 30 seconds.
Values from 0 to 3600 seconds are accepted, including fractions. Invalid
values use the default. Zero tries the lock once without waiting. On
timeout or lock failure, the worker checks the slot one last time and
can compile locally without publishing to that slot. Other layers can
still cache their own results. Failed builds release the lock. The OS
releases a crashed owner's lock once the last open descriptor closes.
A waiter can then build any missing record. Timeouts, uncacheable results,
invalidations and publication failures can lead to duplicate work.

The hidden `.surgery-locks` directory holds at most 128 lock files per
layer under the default layout. They remain after invalidation and
pruning so all workers lock the same inode. Leave these files in place
until workers stop. They are excluded from reported data bytes. Systems
without POSIX support keep atomic publication and may compile in parallel
on a miss. Use `surgery_cache_info()` to check `process_locking` and
`wait_seconds`. The flag reports configuration and platform support.
Consult the disk layer counters to detect actual filesystem failures.

| Counter in each disk layer | Meaning in this process |
| --- | --- |
| `waits` | Lookups that encountered a busy slot, including zero-timeout attempts |
| `coalesced` | Initial misses served by a valid record on recheck, included in hits |
| `timeouts` | Wait limits reached before obtaining the slot |
| `lock_errors` | Failures opening or acquiring the compilation lock |
| `read_errors`, `write_errors` | Record I/O failures and failed publication attempts |
| `invalid_records` | Failed length, checksum or graph decoding checks |
| `collisions` | Slot reads with a different full key |

Hit and miss counts cover logical lookups. Record diagnostics count
individual checks, so a damaged slot can be observed twice during a
single lookup. A template checks its referenced graph as a separate
graph lookup. An ordinary absent file is a miss without a read error.
