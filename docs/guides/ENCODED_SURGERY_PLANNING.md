# Benchmark algorithms, choose resources and export plans

[Encoded surgery](ENCODED_SURGERY.md) · [Previous](ENCODED_SURGERY_PROGRAMS.md) · [Next](ENCODED_SURGERY_EXECUTION.md)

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
