# Offline training, deployment and surface memory

## Install and run

Use Python 3.10–3.12 in a fresh environment from the repository root.
The editable build requires the project native build toolchain. The dev
extra includes the tools for the regression checks below.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev,stim]' numpy
```

The example uses a synthetic calibration fixture and submits no jobs.

```bash
export PYTHONPATH=.:tools/validation/src
export OMP_NUM_THREADS=1
python -m examples.training.unified_runtime --output run/local
python -m torch.distributed.run --standalone --nproc-per-node=2 \
  -m examples.training.unified_runtime --device cpu --shots 4097 --output run/two
python -m examples.training.unified_runtime --max-discarded-mass 0.005 --output run/budget
```

The default device is auto. Use `--device cpu` or `--device cuda` to pin
training and decoding. CUDA requires an available device per local rank.
Launch distributed runs explicitly with torchrun. The runtime owns its
process group and rejects an already initialized group. Sampling and the
final deployment checks run on CPU. Only rank zero writes files.

## Reuse a process group

For sequential requests, save this example as `repeat.py` in the repository
root and run `python -m torch.distributed.run --standalone --nproc-per-node=2 repeat.py`.
Set the device to `cuda` for two local GPUs.

```python
from examples.training.sharded_twin_routing import training_workflow
from examples.training.unified_runtime import calibration_views
from flagquantum.compiler import CouplingMap
from flagquantum.compute.remote.package import CloudBackendProfile
from flagquantum.experimental.workflows import MemoryPlan, SparsePlan, UnifiedRuntime

route, memory = calibration_views(17)
backend = CloudBackendProfile(
    provider="quafu", name="fixture", n_qubits=3, coupling_map=CouplingMap.line(3)
)
with UnifiedRuntime("cpu").session() as runner:
    for shots in (129, 257):
        result = runner.run(
            training_workflow(),
            initial={"theta": 0.4, "phi": 0.2},
            steps=4,
            backend=backend,
            twin=route,
            memory_twin=memory,
            memory=MemoryPlan(distance=3, rounds=2, shots=129, pilot_shots=64),
            sparse=SparsePlan(distance=5, rounds=3, shots=shots),
        )
        if result is not None:
            print(result.report["sparse_memory"]["bases"]["x"]["shots"])
```

Rank zero prints 129 and 257. All ranks must enter the session and call
`run` in the same order. The session owns one group until context exit.
It shares device setup and the group, while each request trains anew and
builds its own decoders. A tuning cache can be configured separately.
Nested sessions and calls on a closed session are rejected.

During rank-zero verification the other ranks wait for a success or
failure signal. A replay exception reaches the originating rank and
peers receive a validation error. Handle failures on every rank before
continuing. The group timeout still applies to replay. Process death,
transport faults and exceptions in caller code outside `run` are outside
this agreement. The ordinary one-shot call still closes the group before
verification. For latency measurements time the entire call externally,
including the final agreement and any application output.

## Schedule a CUDA batch

Use the experimental launcher before torchrun. Set CUDA_VISIBLE_DEVICES
to one or two full GPU UUIDs from your allocation. Obtain the identifiers
with `nvidia-smi --query-gpu=index,uuid --format=csv`. Numeric masks and
unrestricted visibility are rejected. This example requires NVIDIA
telemetry and does not reserve GPUs.

```bash
export PYTHONPATH=.:tools/validation/src OMP_NUM_THREADS=1
# After setting CUDA_VISIBLE_DEVICES to two allocated GPU UUIDs
for cards in 1 2 2 1 auto; do
  python -m examples.training.scheduled_runtime --runs run/schedule \
    --cards "$cards" -- --repeat 2 --distance 3 --shots 129 --pilot-shots 64 \
    --sparse-distance 5 --sparse-shots 1025
done
```

The first four launches collect local baselines. The last chooses one or
two workers for the whole batch and prints its output directory, worker
count, reason and elapsed worker seconds. Each successful directory has
a receipt.json, a stdout.log and two numbered directories with reports,
QASM and Stim circuits. With the default repeat count of one, outputs
are directly in the launch directory. The regular unified_runtime CLI
also accepts `--repeat` without the scheduler, including on CPU.

The launcher measures worker creation through teardown, including output
and torchrun where applicable. It records only completed batches with
consistent worker counts, sharding, CUDA placement, fidelity, QASM digest
and shot counts. Failed launches do not contribute samples. Receipts include
GPU UUIDs and local paths. Use a trusted private directory for each code
revision and cache regime. Changing the contents of a tuning cache at the
same path does not change the key.

### Selecting a placement objective

Pass `--objective latency`, `--objective balanced` or `--objective cost`
before the workflow separator. All three modes share compatible verified
timings. The objective is recorded in receipt.json and does not change
the workflow fingerprint. Older receipts default to latency. Explicit
`--cards 1` or `--cards 2` overrides the objective and still requires
eligible devices.

| Objective | Estimated score for a worker time T on N cards | Dual selection outside trials |
| --- | --- | --- |
| latency (default) | T | At least 8% faster |
| balanced | 0.75 T + 0.25 N T | More than 20% faster |
| cost | N T | More than 50% faster |

Card-seconds approximate occupied capacity for equal-priced matching
devices. The score excludes electricity prices, utilization and billing
granularity. A tie favors one card. The common 8% latency safeguard still
applies. Only latency mode performs speculative calibration or width
trials. The other objectives rely on existing timings and fall back to
one card if evidence is insufficient. Populate both widths with explicit
runs when needed.

For example, use the same settings and private history as above and
replace `--cards "$cards"` with `--objective balanced`. For predicted
single and dual times of 26 and 23 seconds, latency selects two cards,
while balanced and cost select one. At 18 seconds on two cards, balanced
also selects two while cost continues to select one.

### Stabilizing balanced placement

With a private history containing at least two verified runs at each width
for the same configuration, try the optional scheduler flag before `--`.

```bash
python -m examples.training.scheduled_runtime --runs run/history \
  --objective balanced --hysteresis -- --distance 3 --rounds 2 \
  --shots 129 --pilot-shots 64 --logical --circuit-pauli \
  --sparse-distance 9 --sparse-rounds 6 --sparse-shots 50001 \
  --sparse-batch-size 48 --sparse-workspace-mib 512 \
  --sparse-balance --sparse-balance-interval auto
```

The first measured decision uses the usual 20% threshold. Later decisions
retain the previous width when the estimated reduction in worker time is
between 18% and 22%, inclusive. For example, a 21% reduction keeps one
worker after a single-worker decision. Above 22% the scheduler selects
two eligible workers. Below 18% it selects one.

Only verified automatic decisions made with this flag and the exact
profile within seven days supply the previous width. Timings remain
shared. Explicit card counts, device availability and predictions for a
new workload take precedence. A forced run can refresh a timing without
changing the remembered width. The receipt records `hysteresis`,
`previous_width` and, when retaining the width inside the band,
`hysteresis_single` or `hysteresis_dual` as the decision reason.

The option defaults to off and requires `--objective balanced`. Each
launch updates only the selected width. A performance change on the
unused width can go unnoticed until fresh measurements are collected.
Use explicit trials at both widths after a change in operating conditions.

### Rechecking a previously faster width

Use the optional `--adaptive-recovery` flag with `--objective balanced`.
It can use one scheduled job to recheck a width that became slow and was
subsequently left idle. The default is off. Count the current job when
setting `--expected-runs`. Use a private history and serialize launches.

```bash
python -m examples.training.scheduled_runtime --runs run/history \
  --objective balanced --hysteresis --adaptive-recovery --expected-runs 4 \
  -- --distance 3 --rounds 2 --shots 129 --pilot-shots 64 --logical \
  --circuit-pauli --sparse-distance 9 --sparse-rounds 6 --sparse-shots 50001 \
  --sparse-batch-size 48 --sparse-workspace-mib 512 \
  --sparse-balance --sparse-balance-interval auto
```

For example, suppose the last three single-worker timings were 31 seconds
after five 25-second runs. Three subsequent dual-worker runs took 21
seconds each. The balanced score for dual is 26.25, so the old single
baseline was better. The estimated penalty of 4.75 fits a four-job
budget of 10.5. Expect `recovery_trial` on one worker. The job produces a
normal verified result and its entire cost counts toward the batch.

- A recheck requires exact verified history, fixed sparse sizing, more
  than 64 shots, one repeat, automatic placement and two eligible devices.
  The last three launches must use the currently preferred width. The
  other width must have three consecutive timings at least 10% above its
  preceding three-to-five-sample median and a better historical balanced
  score. This rule does not detect an unobserved speedup from a stable
  baseline.
- At least three runs must remain. The estimated excess balanced score
  cannot exceed 10% of the current score times the smaller of the
  remaining run count and five. This is an estimate, not a hard cap on
  elapsed time. A trial blocks another for eight matching results, and
  cannot itself be one of the three slow observations. Use `--probe off`
  to suppress new trials. Explicit card counts override recovery.
- A result within 8% above the old baseline or faster, and at least 10%
  faster than the slow median, confirms recovery. During subsequent
  adaptive estimates, the three slow observations get zero weight while
  the trial is among the latest five observations at its width. The
  underlying receipts stay intact. The first decision immediately after
  confirmation uses the ordinary 20% boundary before resuming hysteresis.
  An unsuccessful trial leaves the ordinary timing window in place.

The `adaptive_recovery` receipt field records whether recovery was
requested. The optional `recovery` field records `trial`, `defer` or
`discount` along with the width, old and slow medians, estimated penalty
and budget. A null `recovery` value indicates no recovery action. Do not
interpret the trial as an additional calibration subprocess.

### Predicting a new sparse shot count

Auto starts with one worker. Outside the bounded two-worker trial
described below, a second worker requires a predicted or measured time
reduction of at least 8% and more than one 64-shot block per basis. Each estimate uses at most the last five successful timings
per width and size within seven days. The hardware pool, versions,
native extension digest, working directory, OMP thread setting and
non-sparse workflow arguments must match. The first interpolation
step varies only the sparse shot count within a fixed configuration.

At each width, two or more timings at the requested size take priority
and supply the median. To predict a missing estimate, the launcher
finds the nearest smaller and larger sizes with at least two samples
per width, excluding single-block sizes. Both median curves must be
nondecreasing between those endpoints. It linearly interpolates the
worker time for each width against shots per basis. One observation
at the target updates the estimate with one-third weight. Further
successful observations supply the local median and eventually a
new endpoint. This step does not extrapolate beyond measured shot counts.

To seed the model, run the preceding example with cards 1, 2, 2, 1
at both 1025 and 8193 sparse shots, keeping all other options fixed.
Then run it once with cards auto at 4097 sparse shots. Inspect
`decision.anchors`, `decision.single_seconds`, `decision.dual_seconds`
and `prediction_error_seconds` in the receipt. The signed error is
observed minus estimated time for the selected width. The error is
null without an estimate. The next launch reads completed receipts.
Choose nearby endpoints and collect new trials where cache changes or
batch boundaries introduce discontinuities. Predictions are estimates,
and the margin is a scheduling preference, not a confidence interval.

### Estimating a new fixed-batch workload

The launcher can use nearby workloads when exact measurements and
shot-count interpolation at the requested configuration are unavailable.
Set an explicit sparse batch size. Automatic sizing, adaptive runs and
autotuning use separate histories and never transfer across configurations.
The scheduler chooses the worker count. It preserves the requested
distance, rounds, batch size and workspace. The decoder still checks
whether the batch fits the workspace on each rank.

1. Match all profile fields except sparse shots, distance, rounds,
   batch size and workspace MiB. For each other configuration use
   paired medians at the target shots or interpolate between paired
   measurements at that configuration. Inferred times are never
   stored as observed samples.
2. On the four configuration coordinates, exclude any candidate more
   than a factor of two away on any axis. Keep up to four nearest by
   Euclidean distance in log2 coordinates. Require at least two and
   check that the target lies within their range on every axis and on
   the proxy `(distance**2 - 1) * rounds`. These are range checks,
   not a guarantee that every combination has been observed.
3. Weight estimates by inverse squared distance. At a width with
   local observations, use the same one-sample update and median
   precedence as above. Device eligibility and the 8% rule still apply.

For example, fix 32769 sparse shots. Collect two single-worker and two
dual-worker runs each at (distance, rounds, batch, MiB) values
(7, 5, 128, 256) and (11, 3, 256, 512). Request (9, 4, 192, 384)
with auto. Inspect `decision.neighbors` in receipt.json for normalized
weights and the measured endpoints. An empty list means this estimate
did not use other configurations. Latency can change sharply at batch
boundaries. Check new regions with direct trials.

### Diagnosing repeated single-worker fallback

If `decision.reason` is `insufficient_history`, inspect both the local
timings and the eligible reference range. A single-worker launch only
updates the single-worker history. Repeating it cannot supply a missing
two-worker measurement. For a long run of independent requests, pass a
decreasing `--expected-runs` count so the launcher can budget a trial.

For example, a target (11, 6, 122, 512) excludes (7, 3, 256, 256)
because 256 exceeds twice 122. Even with paired timings at
(11, 6, 120, 512), this leaves only one eligible reference. Collect
paired measurements at the target or add a second in-range reference
such as (7, 3, 224, 256). Use the same device pool and environment.
Check the next verified receipt for `decision.neighbors` or measured
timings at both widths. The measured times determine the choice.

### Trying two workers with insufficient history

With latency mode, automatic cards and `--probe auto`, the scheduler may use up to two
requested jobs to collect the missing two-worker measurements. It requires
two eligible matching devices, an explicit fixed sparse batch, at least
32,768 shots per basis, one request per launch and no usable estimate for
the second width. The latest two local single-worker measurements must
each be within 10% of their rolling median. No separate job is launched.

If sparse memory work took less than half the worker time in each of
the two latest matching single-worker runs, the scheduler skips dual
exploration with reason `low_sparse_share`. This heuristic limits the
risk of paying for a second process when other stages dominate. The
receipt records `sparse_seconds` for a single request. Missing or invalid
stage times disable this check, preserving the historical behavior.
Known two-worker timings still participate in placement.

The scheduler reserves half the single-worker median for each missing
measurement as an estimate of extra latency. The sum must fit within
10% of the remaining single-worker time, including this launch. This
requires ten remaining launches for two missing samples or five for one.
The estimate does not bound actual delay or GPU consumption. A first
two-worker sample as slow as the single-worker median or slower stops
further trials while that evidence remains applicable. Once both medians
exist, the normal 8% rule applies. Use `--probe off` to disable trials.

For example, after two consistent single-worker timings of 26 seconds,
ten remaining requests allow a total estimated overhead of 26 seconds.
The trial receipt records `decision.reason=sample_dual` and the cost and
budget in `sampling`. A denied request keeps `insufficient_history` with
`sampling.reason` set to `short_horizon`, `unstable_single`, `low_sparse_share` or `slow_dual`
when the scheduler evaluated the trial. The worker time is already
included in the paired benchmark. A stopped trial can leave too few
observations for a retrospective accuracy estimate.

### Compare paired placement runs

The workflow accepts 1 through 65,536 sparse shots per basis. The shared
parser checks `--sparse-shots` before scheduling workers or creating a trace.

Use a private directory of verified scheduler receipts and a fresh output
path. Reserve two matching CUDA devices by full UUID as described above.
Use the same environment that created the history. The following example
compares automatic calibration with disabled probing. It starts 36 worker
jobs and may launch additional timing probes.

```bash
export PYTHONPATH=.:tools/validation/src OMP_NUM_THREADS=1
python -m examples.training.placement_benchmark \
  --history run/history --output run/comparison --pairs 18 \
  --probe-cost-seconds 10.95 -- --distance 3 --rounds 2 --shots 129 \
  --pilot-shots 64 --logical --circuit-pauli --sparse-distance 7 \
  --sparse-rounds 5 --sparse-shots 35001 --sparse-batch-size 132 \
  --sparse-workspace-mib 512 --sparse-balance --sparse-balance-interval auto
python -m examples.training.placement_gate --case run/comparison auto off
```

The example cost is a planning hint. Use an estimate appropriate for the
allocation. Each arm starts with a copy of the same receipt history and
receives feedback only from its own launches. Order alternates by pair.
The decreasing horizon counts independent launches. Wall time includes
probe time, process setup and verification. The second command rechecks
the saved trace on CPU. Keep traces private since profiles identify local
paths and devices.

Expect a JSON summary. Supply one or more `--case DIRECTORY CANDIDATE BASELINE`
triples, each with its own directory. Use distinct Python identifiers for
the arm names. Each trace needs times.json in chronological order, one
row of [arm, remaining launches, cards, elapsed seconds] per launch, and
the matching scheduler output folders under each named arm. Start with
the candidate. Keep seed receipts separate from measured reports.

Pass `--objective` to placement_benchmark to select the candidate mode.
The baseline uses latency with probing disabled. The gate reads one
consistent objective per arm. For balanced or cost, `--min-saved-percent`
applies to `objective_saved_percent`. The score combines measured wall
time and worker card-seconds with the weights above. Add single-device
probe seconds to the card-seconds. The separate `saved_percent` always
describes wall time and can be negative when the objective improves.

By default each case must avoid a score regression, agree on at least
90 percent of candidate launches with the measured width preference, and
spend at most 10 percent of candidate wall time probing. Override these
operating thresholds using `--min-saved-percent`, `--min-accuracy` and
`--max-probe-fraction`. The preference uses pooled worker medians and the
same objective-specific preference as the scheduler. It is a retrospective consistency
check sensitive to load and selection bias. It requires two observations
at each width. If both policies always choose the same width, the trace
cannot establish that preference and the gate returns an input error.

Negative transfer rate counts slower comparisons among cases that actually
applied a transfer adjustment. It is null when none applied. A case can
fail independently of the average. Exit codes are 0 for pass, 1 for a
threshold failure and 2 for invalid or insufficient evidence when auditing.
The focused PR tests replay deterministic decisions and exercise malformed
traces on CPU. Hardware timings require an explicit benchmark run and do
not form a release or scalability claim.

### Budgeting calibration across launches

Pass `--expected-runs N` before the workflow separator. Count the
current launch and subsequent independent launches of the same job
in the next 24 hours, within the lifetime of a new probe result. The
default is one. For four planned commands pass 4, 3, 2 and 1 in turn.
This hint does not launch extra work. The separate `--repeat` option
reuses a worker group within one command. Such batches remain outside
active calibration.

A valid cached probe is free to reuse. For a new probe the scheduler
uses the median of up to five recent successful measurements from
verified jobs with the same fixed workload and environment. Costs for
the current probe reference take priority over the broader workload
median. The receipt records the source and sample count. Probe costs
can come from different sparse shot counts because the probe itself
uses a fixed sample count. Cost history lasts seven days. A cache hit
never counts as a new measurement. With no measurements the scheduler
budgets the 60-second timeout. To supply your own estimate, use
`--probe-cost-seconds` with a positive finite number up to 86400. It
overrides the estimate without changing the actual timeout.

For each reference, the scheduler asks whether using its timing estimates
with the existing local samples would change the choice under the 8% rule
and save time. It then simulates ordinary launches at the current width
using that reference's time. The simulation uses the same first-sample
blend and local median as placement. Savings stop at the first predicted
switch or when both widths have local medians. After five identical
observations the rolling median is stationary. If the choice still depends
on a prediction and never switches, the opportunity can persist for the
whole requested horizon. No additional jobs are launched by this calculation.

The scheduler weights these limited savings by reference similarity.
A fresh probe still requires savings strictly above cost and all risk
checks below. Reference times are scenarios, not calibrated probabilities.
Actual probes may be noisy and subsequent choices may change again.

For cold decisions, verified history can correct opportunity estimates.
First look for the same target workload and environment from the last
seven days. A different shot count within a factor of 1.25 qualifies if a cold
forecast used the same initial width, ordered reference workloads, exact
versus interpolated support and feedback limits. Each count needs at least
two verified timings for each width starting with the forecast launch.
A one-sided history supplies no observed switching benefit.

For each qualifying count, compare the two recent worker medians under
the selection rule. Divide the recoverable worker time by the original
unadjusted first-launch opportunity and cap the ratio at two. Use one
ratio per count and the most recent five counts. With n ratios, the
multiplier is (2 + n times the median ratio) / (2 + n). Two neutral
observations temper sparse evidence. The multiplier applies to savings
before the payback search. It leaves placement, risk checks and cached
probe reuse unchanged. These observational comparisons cannot identify
the causal savings from a probe. The receipt exposes `paired_shot_counts`,
`gain_multiplier` and `raw_opportunity_per_run`.

When the target has no verified history at any shot count, the scheduler
can borrow a bounded correction from similar workloads. The same environment,
age, paired timing, shot proximity, reference support and feedback checks
apply. A source must have the same workspace and be within a factor of
4/3 in distance, rounds, batch size and spacetime volume. Workloads already
used as timing references are excluded from this correction.

Each source contributes its median ratio. Group those ratios by distance
and rounds, then take the median of the group medians. At least two
distinct geometries must qualify. All source ratios must lie strictly on
the same side of one, with a total spread of at most 0.5. Otherwise use
the unadjusted forecast. With g geometries, the weight given to the
group estimate is the smaller of 0.25 and g / (g + 8). This heuristic
weight limits the adjustment to 25 percent in either direction. It does
not estimate a probability. The cost estimate, risk checks, worker timing
predictions and cache remain separate.

For a probe or cost skip, inspect `economics.transfer` for the reason,
number of contributing workloads and geometries, weight and multiplier.
Any target history blocks borrowing, including one-sided data. Local
correction still requires paired evidence. For example, with two eligible
geometries each reporting a ratio of two, the multiplier is 1.2. If one
ratio falls below one, it returns to 1.0.

Inspect `economics.action` in receipt.json. The values are `skip_cost`,
`probe` or `reuse`. A null economics field means there was no economic
decision. For a fresh probe or cost skip, `feedback_limits` follows the
decision's neighbor order. Zero means no initial opportunity, a positive
count limits the credited launches, and null means no predicted correction.
`opportunity_per_run` reports only the first launch. `minimum_runs` gives
the first profitable integer horizon up to 1,000,000, or null if none.
`projected_net_seconds` is the modeled gain after subtracting one probe.
To measure actual savings compare complete commands under independent
histories. Do not add the projections of overlapping horizons.

### Bounded calibration for uncertain decisions

The launcher defaults to `--probe auto`. Use `--probe off` before
the workflow separator `--` to disable new probes, reuse and width trials,
especially for a single latency-sensitive invocation. Automatic
calibration can cost more than the time saved on the first request.
The normal unified runtime CLI does not start probes.

Only single-request automatic launches with an eligible pair and a
fixed-batch transfer estimate can start a probe. The assessment is
a heuristic, not a probability. A new measurement requires all of
the following conditions.

* Each basis has at least 32,768 shots. The predicted two-worker
  time divided by the one-worker time is within 0.08 of 0.92.
* The reference workloads disagree on the 8% worker-count rule.
* The nearest reference fits the requested workspace budget.
  Its batch size or spacetime check count differs by a factor
  of at least 1.2 from the target.

A separate process on one eligible device prepares the target and
nearest reference. It executes one warmup pair and four alternating
pairs of 1,024 shots per basis per workload. Only sampling and decoding
time enter the paired difference. Scale its median to the requested
shot count. Add the resulting change to the nearest reference's
single-worker estimate and half the change to its two-worker estimate.
This assumes balanced parallel work. Local observations still take
priority. The probe launches no full training or comparison job.

A timeout after 60 seconds, invalid values, a median absolute deviation
above 5% of the reference single-worker time or an absolute correction
above 50% of that time discards the correction. After a new probe the
launcher queries device eligibility again. A changed pool aborts the
launch. The normal load limits still apply.

Inspect `assessment` for the initial decision and `probe.status` for
`skipped`, `measured`, `cached` or `rejected`. The launcher reuses a
measurement from a verified receipt for less than 24 hours under the
same profile and nearest reference, even if local feedback moved the
initial estimate away from the threshold. Cache hits do not extend
expiry. The receipt separates `probe.seconds` from worker `seconds`.
Measure the parent process externally for total wall time.

### Checking a one-sided timing history

A batch can keep choosing two workers after a costly reference overestimates
both widths. Only the chosen width then receives local measurements. With
`--probe auto`, the scheduler can run a requested job on one worker to
establish the missing local median. It launches no extra job. This applies
only to automatic, single-request launches with two eligible devices, a
fixed batch, at least 32,768 shots per basis and an initially uncertain
transfer that favored two workers. A launch using a timing probe or its
cached result cannot also take a trial.

A lone two-worker measurement must beat the original two-worker estimate
by at least 16%. With more observations, both the latest two and the local
median must beat it by at least 8%. The current choice must still favor
two workers. A one-worker observation that already supports the 8% dual
advantage stops exploration. Two one-worker measurements end sampling.

The scheduler prices each outstanding trial at the positive difference
between the original single-worker prediction and observed two-worker
time. The sum must fit within 10% of the estimated remaining worker time
at the observed two-worker rate, including the current launch. At least
two subsequent jobs must remain after the trials. This check estimates
exposure and cannot guarantee a wall-time bound. Use decreasing
`--expected-runs` values. The default horizon of one disables trials.

A one-worker trial records `decision.reason=sample_single`. The `sampling`
field records the estimate, budget, remaining samples and whether the trial
was allowed. Time belongs to the requested worker and is already included
in wall time. Use `--probe off` to disable sampling as well as calibration.

### Device eligibility

Eligible devices must have utilization at most 20% and at least the
requested workspace plus 2048 MiB free. The least busy device wins, with
more free memory breaking ties. A pair must have matching model names.
A busy peer falls back to one worker in auto mode. If no device qualifies
or a requested trial cannot run, the launcher fails before starting work.
These conservative defaults are heuristics. Other jobs can change device
load after the snapshot. The scheduler never resizes a running group.
Changing the worker count can change training roundoff and ordinary
memory seeds. See the report for the actual placement.

## Data flow and ownership

| Stage | Input | Output and owner |
| --- | --- | --- |
| Training | Workflow, parameters and observable | Training ranks agree on updated parameters |
| Routing and verification | Bound circuit, backend and routing Twin | Rank zero selects a route and verifies the package |
| Surface memory | Matching calibration view and memory plan | Ranks evaluate a separate decoder experiment |
| Optional sparse study | Explicit Pauli rates and sparse plan | Each rank samples its assigned blocks and shares counts and digests |
| Reporting | Deployment and experiment receipts | Only rank zero returns a result and writes the example artifacts |

Use the experimental module `flagquantum.experimental.workflows` for workflow
types, plans, execution and standalone circuit decoding. The stable root
namespace is unchanged. QEC owns circuit compilation and decoder state.
The runtime owns device selection, scheduling and report assembly.
The optional logical replay and the memory study answer different questions.
Memory error rates alone cannot certify the deployed energy.

## Regression checks

```bash
export OMP_NUM_THREADS=1 PYTHONPATH=.:tools/validation/src
python -m pytest -q tests/unit/test_pr_ci_plan.py tests/integration/test_{workflow_contract,sparse_runtime,circuit_pauli,unified_runtime}.py
python -m pytest -q tests/distributed/test_unified_runtime.py
```

The CPU checks bound workspace estimates and verify that warm batches
avoid fault searches. The two-rank check compares circuit, input and
prediction digests with a single process across batch sizes. Communication
counts describe successful collectives per basis inside the sparse stage.
Workspace estimates exclude allocator overhead. These checks establish
neither throughput nor multi-node scaling.

## Python entry point

Use the workflow, backend and calibration views built in
[unified_runtime.py](unified_runtime.py) with the following call.

```python
from flagquantum.experimental.workflows import MemoryPlan, UnifiedRuntime

result = UnifiedRuntime(device="auto").run(
    training_workflow(), initial={"theta": 0.4, "phi": 0.2}, steps=4,
    backend=backend, twin=route, memory_twin=memory, memory=MemoryPlan(),
)
if result is not None:
    print(result.report["surface_memory"]["selected"])
```

The three-wire VQE workflow compares three routing strategies using the
Twin's predicted total variation. It replays the selected compilation with
statevector, MPS, tensor network and density matrix simulators. The larger
Twin view shares calibration on the overlapping wires. It drives a separate
rotated surface memory experiment with independent X and check readout
errors. This experiment does not encode the VQE circuit or estimate its
fault-tolerant energy.

## Interpreting report.json

- Check the SHA-256 of the bytes of `verified.qasm` against
  `deployment.qasm_sha256`. The package artifact has a separate digest.
- Supported (distance, rounds) pairs are (3, 2), (3, 3), (5, 2), (5, 3)
  and (7, 2). Bond limits range from 2 to 1024.
- A separate pilot stream on each rank times eligible decoders three times
  after warmup. The smallest worst-rank median wins. Timing can change the
  winner between runs. Without truncation only full decoding is needed.
  Adaptive decoding refines uncertain cases with the full model.
- By default every prediction must match full decoding. Compressed-only
  decoding is eligible when a positive budget covers discarded probability
  mass plus the numerical guard. This budget gives no direct guarantee on
  the observed logical error rate.
- Test shots are split across ranks including any remainder. Changing the
  rank count changes the sample streams. Compare `failures` with sampled
  observables and `disagreements` with full predictions on those same shots.
  The full audit always runs. Throughput uses the slowest rank's accumulated
  decoding time and excludes sampling, pilot selection and the audit.
  Use top-level `elapsed_seconds` for total runtime.

## Replay the trained parity ansatz on three surface patches

```bash
OMP_NUM_THREADS=1 PYTHONPATH=.:tools/validation/src python -m examples.training.unified_runtime \
  --logical --distance 3 --shots 32768 --output run/logical
```

Pass `logical=True` to the Python runtime for the same opt-in study. Rank
zero runs this additional CPU replay after the deployment checks. The
independent memory benchmark still runs. Its decoder selection, rounds
and compression budget apply only to that benchmark. Logical replay
accepts distances 3, 5 and 7 and up to one million shots.

The input is the trained source IR before routing. Replay requires exactly
RY on wires 0 and 1, CX from 0 to 2, CX from 1 to 2 and a Z2 observable.
The runtime checks cos(theta) times cos(phi) against the verified energy.
The exported QASM remains the ordinary three-wire deployment.

For this circuit all operations after preparation permute computational
basis states and all measurements are diagonal. Sampling independent
logical bits with probabilities sin²(angle/2) therefore preserves the
requested Z statistics. Each bit selects a CSS coset generated by random
X stabilizers and the logical X representative. A transversal CX applies
pairwise XOR across aligned patches. This assumes ideal logical state
preparation and connectivity. It does not synthesize fault-tolerant RY
gates or simulate arbitrary coherent circuits.

The same Twin patch calibration is reused independently on each block.
Each data wire receives an independent X fault opportunity after preparation
and after each CX. The bare reference uses the mean patch data rate at
the same three times and shares the input bits and first-wire uniforms.
Before each CX the model takes three independent noisy Z-check reads
without intervening data faults and uses majority voting. Terminal data
readout is ideal. The previous syndrome and logical correction frame
propagate through each CX. The full single-layer data decoder processes
the syndrome differences. Residual vote errors can affect two differences.
This decoder is not optimal for the joint time history.

In `logical_vqe.results`, raw and corrected readouts share every physical
trajectory. Each energy is 1 minus twice the observed fraction of ones.
Absolute error uses the verified energy. Flips compare against the paired
noiseless bit. The reported standard error is the plug-in sampling estimate
for a single energy. Compare code distances at fixed rates before drawing
scaling conclusions because the example calibration varies by wire.

Resource counts assume one reusable ancilla per Z check per patch and one
CX per check edge per read. These counts exclude state preparation, phase
checks, routing and resets. Check gates are counted analytically. The model
omits gate faults, phase faults, leakage and correlated noise. It cannot
establish hardware fault tolerance.

### Joint check history search

The same `--logical` run reports both `results.corrected` (layer-by-layer
majority baseline) and `results.joint` (history search). Both use the
same encoded trajectories, physical resources and final data readout.
The search sees only the check differences, split-vote flags, gate
schedule and calibrated rates. The paired audit counts baseline errors
fixed in `history_search.rescued` and new errors in `regressed`. Their
difference divided by shots gives the absolute reduction in flip rate.

For a candidate sequence of true syndromes, propagate each patch through
the next CX and XOR it with the next syndrome. Each resulting difference
has the likelihood of a fresh independent layer of data faults. The
untruncated tensor train sums both logical classes for that likelihood.
Changing a control vote changes three factors, its current difference and
the next differences of both control and target. Other votes affect two.

Start with majority votes. For each 2:1 vote with read error probability p,
score the alternative by summing the affected log likelihood changes and
subtracting log((1-p)/p). Accept the largest positive gain per shot and
rescore the remaining votes. After at most four changes, decode the
resulting differences and propagate the logical frame. With perfect check
reads the two paths agree shot for shot.

This bounded search keeps unanimous votes fixed, never revisits an edit,
and conditions on one estimated history. It does not marginalize all
histories or guarantee optimal decisions. The extra work is classical.
The separate surface memory pilot does not select between these paths.

## Circuit-level Pauli memory probes

```bash
OMP_NUM_THREADS=1 PYTHONPATH=.:tools/validation/src python -m examples.training.unified_runtime \
  --logical --circuit-pauli --distance 5 --rounds 2 --shots 32768 --output run/pauli
```

Set `circuit_pauli=CircuitPauli(single=0.001, cx=0.003, reset=0.001, readout=0.005)`
in the Python runtime to configure the same study. The default is off.
Use at most 65,536 shots per basis. Rank zero runs two separate CPU memory
experiments. The output includes `memory_x.stim`, `memory_z.stim` and a
`circuit_pauli` report containing the text, seeds and SHA-256 digests.
The two bases require separate preparations and incompatible terminal measurements.

Each probe uses the repository's serial rotated patch check schedule. Logical
X uses the all-X representative on the odd patch. Logical Z uses the declared
row. Initial and subsequent resets have an independent flip probability.
Each H is followed by uniform X/Y/Z depolarization and each CX by a uniform
draw over the 15 nonidentity two-wire Pauli products with the stated total
fault probability. Each measurement has an independent classical bit flip.
These synthetic rates are independent of the Twin. No idle, leakage, crosstalk
or coherent error is included. The probes leave the separate logical VQE
replay and its ideal state preparation unchanged.

For each basis, the sampler executes the noisy circuit. The decoder reads
the undecomposed detector error model (DEM) and only the detection events.
The independent path projects onto checks pinned by the preparation basis.
The joint path also uses the opposite checks across rounds. Both sum the
odds of explanations with zero, one or two independent DEM mechanisms per
logical class. This bound counts DEM terms, which need not coincide with
physical gate faults. It can miss higher-order explanations even when a
low-order explanation exists.

For an uncovered joint record, use the projected prediction. Uncovered
projected records use the in-tree minimum weight matcher up to 12 defects
and belief propagation with ordered statistics beyond that. Fallback counts
are reported separately and can overlap. All rates include these records.
Compare rescued and regressed decisions on identical samples. These memory
tests do not establish a fault-tolerance threshold or an encoded VQE gate set.

### Three-mechanism extension and finite-size scan

The circuit probe also reports `higher_order`. The two-mechanism decoder
keeps its original decisions wherever it has an explanation. For other
records, the extension sums the odds products for all unordered triples of
distinct DEM mechanisms that reproduce the complete syndrome. A detector
that fired must occur in one or three of the mechanisms. Indexing mechanisms
by detector and signature avoids enumerating the full cubic search space.
Each explanation contributes once, even if all three share the first
detector. Remaining records retain the projected fallback.

This is a bounded extension. A hit means an explanation exists, not that
three faults actually occurred. The extension does not reconsider records
already explained by one or two mechanisms. The original fallback path
still runs for comparison. `baseline_seconds` measures both original CPU
decoders including their fallback work. `extra_seconds` measures incremental
search and prediction work. Neither includes circuit sampling. A smaller
fallback count does not imply faster execution.

Run the fixed grid from the repository root with the same environment.

```bash
python -m examples.qec.pauli_threshold --rounds 2 --output run/rounds2.csv
python -m examples.qec.pauli_threshold --rounds 3 --output run/rounds3.csv
```

Each CSV contains 30 cells covering distances 3, 5 and 7, both readout
bases and CX error probabilities 0.003, 0.006, 0.009, 0.012 and 0.018.
All four noise probabilities scale together in the default ratio.
Each cell has its own seed and 2048 shots by default. Set `--shots` and
`--seed` to repeat at higher precision with another seed range.
The rate is the probability of a wrong logical prediction for the full
memory experiment. The intervals are pointwise 95% Wilson intervals.
Check fallback fractions alongside crossings. Fixed round counts, changing
decoder coverage and finite sampling preclude interpreting a crossing as
an asymptotic fault-tolerance threshold.

### Full-channel decoding beyond three mechanisms

The `--circuit-pauli` report now includes `bases.x.correlated` and
`bases.z.correlated`. The two- and three-mechanism results remain in
place for paired comparisons. An explanation found by the bounded joint
search keeps its decision. Each distinct unresolved record goes to a
sparse BP-OSD decoder on the complete, undecomposed detector model.
No readout labels or projected corrections enter the new decision.
An inconsistent syndrome raises an error.

The implementation contracts binary parity factors by damped sum-product
message passing for eight iterations on at most 128 unique syndromes per
batch. Ordered statistics then processes columns by increasing posterior
log odds. Packed binary elimination gives a feasible explanation and
dependent columns give alternative explanations with the same syndrome.
The decoder sums prior likelihoods by logical class for the base solution
and up to 32 single null-vector changes. There is no limit of three on the
number of faults in a solution. The finite list and loopy messages still
approximate the full posterior. This specialized implementation differs
from the general min-sum BP-OSD decoder. Small test models use exact tensor
trains and the existing BP-OSD decoder as independent checks.

For standalone CPU decoding, the experimental
`CorrelatedDecoder(model, cache_size=0).decode(detectors)`
returns one boolean per record. It skips the projected MWPM/BP comparison
and accepts a binary shot matrix in DEM detector order. The initial pair
search now uses the indexed lookup described below. The memory
probe retains its existing bounds and does not claim hardware scalability.

In the scan CSV, `errors`, `rate` and `fallback_rate` retain their
three-mechanism meanings. Use `joint_errors`, `joint_rate` and
`joint_lower95` through `joint_upper95` for the new end-to-end results.
`joint_osd_shots` counts records routed to full-channel inference,
including repeats. `joint_osd_unique` counts distinct solves.
`joint_osd_seconds` is incremental wall time inside the paired audit.
The original projected path runs for every comparison. Its fallback
counts are not fallback counts for the new path. Compare errors on the
same records with `joint_rescued` and `joint_regressed`.

### Sparse decoding and larger memory experiments

For repeated batches on the same detector model, use the experimental
`CorrelatedDecoder` from `flagquantum.experimental.workflows`.
Construct a new instance for each model, including any change of rates.

```python
from flagquantum.experimental.workflows import CorrelatedDecoder

decoder = CorrelatedDecoder(model, device="cpu", batch_size=32, cache_size=4096)
predictions = decoder.decode(detectors)
```

The input is a binary shots-by-detectors tensor. The result is a CPU
boolean vector in shot order. One instance owns the sparse BP tensors,
fault index and a bounded host cache. Use a separate instance per worker.
A cache size of zero disables cross-batch decision reuse. Repeated records
within a batch are still solved once. The cumulative hit counter counts
shots already in the cache at entry to a call.

For a nonzero syndrome, only one of the two fault masks contains its first
active detector. Scan that detector's posting list and look up the XOR
complement by mask. For the zero syndrome, accumulate equal-mask pairs
while constructing the index. This avoids the global pair enumeration.
Work still depends on detector degree and the number of distinct records.
The BP edge lists come directly from DEM mechanisms without a dense
detector-by-mechanism matrix.

The dedicated memory command supports odd distances 3 through 11 and
two through seven rounds. Larger settings do not enlarge the separate
bounded tensor-train memory planner or the three-patch VQE replay.

```bash
OMP_NUM_THREADS=1 PYTHONPATH=.:tools/validation/src python -m examples.qec.sparse_decode \
  --distance 11 --rounds 5 --basis z --batch-size 32 --batches 32 --seed 20110
```

Pass `--device cuda` on a CUDA host. The BP updates and posterior ranking
run on the requested device. Sampling, mask lookup, ordered-statistics
elimination and final decisions remain on CPU. The unified circuit probe
also passes its training device to sparse BP. Explicit CUDA requests on
unavailable hardware fail. Floating-point reductions can differ by device.

Use one process per configuration on Linux or macOS. The command times
decoder setup separately, warms up once with seed + 1 and times fresh
batches with the requested seed. Latency includes host/device transfers
and device synchronization, excluding sampling and error counting.
The p95 is the nearest-rank batch quantile. Peak RSS covers the entire
process including Python, PyTorch and sampling. The device allocation
snapshot is taken at the end and does not measure peak device memory.
These local measurements do not establish a threshold or GPU speedup.

### Shard a large sparse study in the unified runtime

Use `--sparse-distance` to add circuit-level X and Z memory probes to the
same run as training, calibrated memory, route comparison and verification.
For example, compare one and two CPU ranks on identical sparse records.

```bash
export PYTHONPATH=.:tools/validation/src OMP_NUM_THREADS=1
python -m examples.training.unified_runtime --device cpu --logical \
  --distance 3 --rounds 2 --shots 257 --pilot-shots 64 \
  --sparse-distance 11 --sparse-rounds 5 --sparse-shots 257 \
  --sparse-workspace-mib 64 --output run/single
python -m torch.distributed.run --standalone --nproc-per-node=2 \
  -m examples.training.unified_runtime --device cpu --logical \
  --distance 3 --rounds 2 --shots 257 --pilot-shots 64 \
  --sparse-distance 11 --sparse-rounds 5 --sparse-shots 257 \
  --sparse-workspace-mib 32 --output run/two
```

In Python, pass `sparse=SparsePlan(distance=11, rounds=5, shots=257)` to
`UnifiedRuntime.run`. Import `SparsePlan` from `flagquantum.experimental.workflows`.
The plan defaults to 1024 shots **per basis**, five rounds and a 64 MiB
BP workspace budget per rank. Supported distances are 3, 5, 7, 9 and 11.
Use 2 to 7 rounds and 1 to 65,536 shots. The optional plan uses fixed
`CircuitPauli` noise, configurable with `SparsePlan(noise=...)`. The
existing Twin-calibrated memory, VQE replay and optional decoder comparison
keep their own settings. A distance-11 memory probe does not encode the
VQE program at distance 11.

Each rank builds a local index and reuses a decoder across its assigned
blocks. By default, for block i and basis offset b (Z=0, X=1), the owner is
(i+b) modulo world size and the seed is plan.seed + 2*i + b. Blocks
contain 64 records except for a possible short tail. A rank can be idle
when there are fewer blocks than workers. Device placement follows the
training context. On CUDA, launch one rank per available GPU. Sparse BP
and posterior sorting use that rank's local device. Sampling, lookup,
binary elimination and final decisions stay on CPU.

By default each rank chooses the largest BP batch that fits its workspace
budget (64 MiB by default), capped at 256 and the local shot count for
that basis, with a minimum of one. Set `--sparse-batch-size` in the unified
CLI or `--batch-size` in the scaling diagnostic to request 1 to 256.

A decoder call groups up to ceil(batch_size / 64) locally owned blocks.
The decoder splits the input into BP batches internally, so a limit of
153 can receive 192 records in one call. Predictions are split back into
the original blocks for hashing. Cache hit counts can vary with grouping.
Each placement reports `batch_mode`, `batch_size`, `free_device_bytes`,
`budget_bytes`, `decoder_calls` and `largest_input_batch`.

The planner estimates fixed bytes as 16 per incidence plus 8 per mechanism, and
per-record bytes as 96 per incidence, 64 per mechanism and 32 per detector.
When CUDA free memory is available the budget is also capped at half the
reported free bytes. An oversized explicit batch or insufficient room for
one record raises an error. This is a tensor workspace estimate. Python
indices, caches, sampling, training, collectives and allocator overhead
are outside the estimate. It does not bound process RSS or prevent OOM.

The runtime reduces block counts, error counts and hashes, and rejects
missing or repeated blocks. Compare `sparse_memory.bases` in both reports.
For each basis, the input digest hashes the ordered concatenation of
SHA-256 block digests of row-major detector bytes followed by observable
bytes. Predictions are hashed the same way using only predicted bytes.
Use the same Stim version and platform. These digests cover only the sparse
study. The older calibrated experiment has rank-dependent streams.
`placements` lists each worker's actual shot count, BP batch limit, device,
workspace estimate and local decoding time. Only rank zero writes
`report.json`, `verified.qasm`, `sparse_x.stim` and `sparse_z.stim`.

### Optional batch tuning

Use `--sparse-autotune` with `--sparse-distance` in the unified workflow,
or run this diagnostic on an idle device from the repository root:

```bash
python -m examples.qec.sparse_scaling --device cuda --distance 11 --rounds 3 \
  --shots 4097 --workspace-mib 512 --reuse-circuits --autotune --output tuned.json
```

`SparsePlan(autotune=True)` is incompatible with a fixed batch size.
Each rank probes each basis only when its automatic limit exceeds 64.
For example, a limit of 153 gives 64, 128 and 153. A small budget may
leave no choice. The first 12 owned blocks at most are replayed with
cross-call caching disabled. Each candidate gets one warmup and three
timed decodes on identical records. Different predictions fail the run.
Among candidates within the budget and reaching at least 95% of the best
eligible median throughput, choose the lowest incremental CUDA allocation
peak, breaking ties by smaller batch. CPU uses smaller batches to break
near ties without measuring memory. Probing resets device-wide PyTorch
peak counters. Use an isolated process and avoid concurrent GPU workloads.

Placements report `tuning_trials`, original `calibration_seconds` and
`tuning_seconds` paid on this call. The unified workflow includes tuning
in elapsed time. The diagnostic requires circuit reuse for tuning. The
prepared callable caches measurements per basis, rank, world size, device
and automatic limit. It rechecks the budget before selection. A cache
hit has zero tuning time. The initial probe normally occurs during
warmup (`rank_zero_warmup_seconds` also includes the first sparse run).
Timed repetitions measure steady state. A changed limit can trigger a
new probe and reset allocator counters during a repetition. Check the
reported placements before comparing peaks. For short, one-off studies
the probe can cost more than it saves. Tuning is off by default.

### Reusing calibration across processes

For a trusted, writable cache directory, run the following command twice
with different output names. Keep the inputs and device assignment fixed.

```bash
python -m examples.qec.sparse_scaling --device cuda --distance 11 --rounds 3 \
  --shots 4097 --workspace-mib 512 --reuse-circuits --autotune \
  --tuning-cache ./sparse-cache --output cold.json
```

In the unified workflow add `--sparse-autotune --sparse-tuning-cache
./sparse-cache` to the matching sparse study. In Python pass
`autotune=True, tuning_cache="./sparse-cache"` to `SparsePlan`. The directory requires explicit autotuning.
Omit it to avoid all persistent cache I/O.

Each file contains candidate limits, durations, extra allocation peaks
and a checksum. Keys cover the plan (except directory), circuit digest,
rank, world size, device and model, automatic limit, host architecture,
CPU hostname for CPU studies, thread count, software versions and native
extension digest. Records are replaced atomically. A miss or invalid
record triggers calibration. Writes are best effort. The checksum detects
accidental corruption and does not authenticate the writer. Keep the
directory private. There is no expiry or eviction. Choose a fresh directory
after untracked changes such as driver updates, clock policy changes or
local Python decoder edits without a version bump.

Inspect `warmup_placements` in scaling reports and the basis placements
in unified reports. The `tuning_source` values are `probe` (measured),
`disk` (loaded), `memory` (prepared callable), `write_failed` (measured
but not persisted) and `none` (no probe needed). Timed scaling placements
usually show memory hits. The runtime always rechecks the current budget
before selection. Disk hits skip probe decoding but still construct
the production decoder and verify the actual blocks. The original
`calibration_seconds` remains visible on a hit while `tuning_seconds`
is zero. Warmup and workflow elapsed time include cache lookup overhead.

### Monitoring a running decode

Enable `--sparse-adaptive` alongside `--sparse-autotune` for a unified
study. For a standalone run use the matching flags below.

```bash
python -m examples.qec.sparse_scaling --device cuda --distance 11 --rounds 3 \
  --shots 4097 --workspace-mib 512 --reuse-circuits --autotune \
  --tuning-cache ./sparse-cache --adaptive --output adaptive.json
```

In Python pass `adaptive=True, autotune=True` to `SparsePlan`. Monitoring
is off by default. The calibration key stays compatible with unmonitored
runs. Each rank handles both bases independently without extra collectives.

* Before each group, cap the original budget at half the currently
  available CUDA memory when reported. Reduce the BP limit immediately
  using the workspace estimate and proportional scaling of the measured
  peak. Restore the target after three consecutive checks with sufficient
  headroom. If no record fits, fail the study. This heuristic does not
  reserve memory or retry an OOM. Pressure alone never updates calibration.
* For a disk or prepared-memory hit, skip the first call and compare
  full target groups by decode time per record. Four consecutive calls
  above 1.5 times the cached cost can trigger one fresh probe per rank
  and basis per invocation, with the original budget available and at
  least four blocks left. A successful probe replaces the measurements
  and selects the target again. A shorter run might never qualify.
* Batch changes rebuild the decoder and clear its decision cache.
  Existing predictions stay committed. The next group begins at the
  next owned sampling block, preserving block ownership and seeds.

The placement fields `initial_batch_size`, `minimum_batch_size` and
`batch_size` describe initial, lowest and final limits. The workspace
estimate refers to the final limit against the original budget.
Inspect `minimum_budget_bytes`, `pressure_reductions` and
`pressure_recoveries` to diagnose temporary pressure. `tuning_source`
identifies the original source. `refresh_seconds` is included in
`tuning_seconds`. After a refresh the reported trials and calibration
duration reflect the replacement. Check `refresh_write_failed` for a
failed disk update. A refresh can keep the same batch size. Scaling
reports include `adaptive_by_repeat` in addition to warmup placements.
A probe resets allocator counters. Discard peak comparisons for any
timed repetition with nonzero tuning time.

### Balancing uneven rank speeds

Add `--sparse-balance` to the unified command with a sparse distance, or
use `SparsePlan(balance=True)`. For a two-device standalone diagnostic:

```bash
python -m torch.distributed.run --standalone --nproc-per-node=2 \
  -m examples.qec.sparse_scaling --device cuda --distance 11 --rounds 3 \
  --shots 8193 --workspace-mib 512 --batch-size 192 --reuse-circuits \
  --balance --output balanced.json
```

This opt-in policy can be combined with a fixed BP batch, autotuning,
or adaptive batch sizing. A single rank or fewer than 20 blocks per
rank on average keeps the static assignment without a speed exchange.
Otherwise, for each basis:

1. Each rank processes its first 12 round-robin blocks. They count toward
   the requested shots. Time sampling and decoding per block, excluding
   the first decoder call and any calibration. Keep calibration inputs
   and cache keys independent of the assignment of subsequent blocks.
2. Exchange integer nanoseconds per block in an extra all-gather. If
   the slowest cost is at most 115% of the fastest, retain round-robin
   ownership. Otherwise assign each block in the next window to the rank with
   the earliest predicted completion, limiting modeled cost ratios to
   4:1. Break ties in cyclic order from the original owner.
3. Each rank samples only its own blocks using the original seeds. The
   merged report checks complete, unique coverage and restores block
   order before hashing. A recoverable local exception before the
   exchange signals failure to peers through the same collective.

The basis field `balance` is null when disabled or ineligible. Otherwise
`tail_owners[j]` gives the rank for block `12 * world_size + j`.
`ns_per_block` records the initial costs, and `moved_blocks` counts
changes from the static schedule. Scaling reports include
`balance_by_repeat`. By default there is one assignment after the prefix.

#### Periodic reassignment

For changing speeds, keep `--balance` and add `--balance-interval 12`.
The unified equivalents are `--sparse-balance --sparse-balance-interval 12`.
In Python use `SparsePlan(balance=True, balance_interval=12)`. The
fixed interval is an integer from 8 to 64 in average blocks per rank. It
controls global window width, independent of the local decoder batch.

After the 12-block prefix on each rank, every window uses the previous
window's measured costs. Each window covers interval times world size
consecutive global blocks. If the leftover work would be less than
eight blocks per rank on average, include it in the final window.
Groups stop at the window boundary. All ranks exchange costs once
before each new window, even if the previous window was balanced.
No completed block changes hands. A recoverable failure before a
scheduled exchange signals peers before the final status reduction.

Each entry in `balance.windows` records inclusive `start`, exclusive
`stop` and the vector `ns_per_block` used to allocate that window.
The extra synchronization and one-window measurement lag can hurt
performance on homogeneous devices or during rapid reversals. A
partially filled final group can also bias the next speed measurement.
Compare static, single-exchange and periodic scheduling on the workload.

#### Automatically choosing the reassignment interval

Use `--balance --balance-interval auto` in the scaling diagnostic,
`--sparse-balance --sparse-balance-interval auto` in the unified CLI,
or `SparsePlan(balance=True, balance_interval="auto")`. This option
controls synchronization frequency and can be used with any BP batch
policy. Omitting the interval still selects a single exchange.

Each basis starts at 12 blocks per rank after an even prefix, or 8 if
the prefix already shows an imbalance. Every rank
uses the same gathered integer costs to make the following decision.

* Compare each rank's current cost with its previous cost. If the largest
  ratio exceeds 1.25 times the smallest, or the group crosses the 15%
  imbalance threshold, reset the interval to 8 and clear the stable count.
  Equal proportional changes across all ranks do not trigger a reset.
* Keep the interval at 8 while the group is uneven. A steady imbalance
  can be expensive if the faster rank suddenly becomes slower.
* After two consecutive stable and even comparisons, double the interval up to
  32 and restart the count. The usual final-window folding rule applies.

The window fields `interval` and `decision` show the requested size
before folding and the reason (`initial`, `hold`, `extend`, `skew`, or `change`).
Use `stop - start` for actual global block count. In auto mode the
distributed report's `communication_per_basis.all_gather` maps `z`
and `x` to their respective counts including the final statistics
gather. Other modes keep the existing scalar count. Auto mode needs
no additional control collective. A change occurring within a long
window is only visible at the next exchange. Prefer a short fixed
interval when bounding reaction time matters more than synchronization
overhead.

## Single-node sparse scaling diagnostic

Use one idle CUDA device per process on the same host. The example
requires identical GPU models with distinct UUIDs. Use the same checkout,
hardware, environment and workload for both commands. Adjust the visible
device indices to the assigned GPUs. Run from the source tree with Stim.

```bash
export OMP_NUM_THREADS=1 PYTHONPATH=.:tools/validation/src
CUDA_VISIBLE_DEVICES=0 python -m examples.qec.sparse_scaling \
  --shots 2048 --output one.json
CUDA_VISIBLE_DEVICES=0,1 python -m torch.distributed.run --standalone \
  --nproc-per-node=2 -m examples.qec.sparse_scaling \
  --shots 2048 --baseline one.json --output two.json
```

For a CPU control add `--device cpu` to both example commands. CUDA is the
default and unavailable devices cause an error. Each process runs one
warmup and five timed repetitions. Each repetition rebuilds both circuits
and decoders and includes host sampling, indexing, sparse BP when needed,
host inference and sparse-stage collectives. No VQE training or optimizer
runs here. The process group timeout is 180 seconds. Launch and the
diagnostic barrier and timing exchange are outside the timed region.

Throughput divides the total X and Z shots by the median of the slowest
rank durations. Comparison requires matching circuits, inputs, predictions,
error counts, workload and runtime metadata. Efficiency is the median
speedup divided by rank count. Rank placement statistics describe the
last repetition. CUDA peaks are absolute PyTorch allocated and reserved
bytes per rank after resetting the peak counters for each repetition.
They include live tensors and allocator caches and exclude external
allocations. CPU reports leave these values null. These timings are
diagnostics only and provide no multi-node or release guarantee.

### Repeated circuit studies

Pass `--reuse-circuits` to both scaling commands to prepare the X and Z
circuits and detector models once per process. The default still includes
compilation on every repetition. The two modes require separate baselines.
For a larger workload append `--distance 7 --rounds 3 --shots 1024
--batch-size 32 --repeats 3` in place of the original shot argument.

In Python, `execute = prepare_sparse(plan)` from
`flagquantum.experimental.workflows` returns a callable. Invoke `execute(ctx)`
on every participating rank. It holds both compiled models for the lifetime
of the callable. Rebuild it when any plan field changes. Each invocation
uses fresh samplers and decoders with the same block seeds. Repetitions
are timing trials on identical data and do not increase the sample size.

The maximum per-rank initial preparation time is reported separately as
`preparation_seconds`. The slowest rank in each timed trial supplies the
stage measurements. Compilation includes detector model conversion and
hashing. Sampling includes sampler construction. Communication includes
waiting for peers and moving collective results to the host. Other time
includes decoder construction, integrity checks and report assembly.
Use the default mode to estimate one-off throughput.

### Profiling full-channel decoding

Run the diagnostic separately from the throughput trials. Choose X or Z
and use the same seed and batch count when comparing versions.

```bash
python -m examples.qec.sparse_decode --device cuda --profile --distance 11 \
  --rounds 3 --basis z --batch-size 32 --batches 32
```

The optional `DecoderProfile` from `flagquantum.qec.execution.circuit_pauli`
accumulates counters when passed as `profile=` to `CorrelatedDecoder`.
The example subtracts warmup counters. Search includes input conversion,
deduplication and fault lookup. Packing prepares a batch of parity signs.
BP and sorting use synchronized wall time including dispatch. Download
includes making the requested index range contiguous. Unpacking and
ordered elimination run on the CPU. Transfer sizes count tensor payloads,
excluding allocator and protocol overhead. Synchronization changes timing,
so compare throughput with profiling disabled.

The stable order stays on the device. The host first reads up to 256
indices per row. Early exit requires a solved syndrome and 32 dependent
cycles. Any unfinished rows fetch their remaining indices in one batch
and repeat the original solve with the complete order. Models with fewer
than 32 cycles can therefore require the complete list. The profile counts
these retries and the bytes of a full index transfer for comparison.

### Sparse search and CUDA scheduling

Before enumerating pairs or triples, the decoder greedily selects
detector bits that cannot share a single fault. If their count exceeds
the number of available faults, the candidate is impossible. This
necessary condition also applies after subtracting the first fault.
The surviving candidates retain their original enumeration order.

Elimination uses sparse sets of mechanism indices for paths. Costs are
summed in ascending mechanism order. In unprofiled CUDA execution the
next batch of belief propagation and sorting is submitted before host
elimination of the previous batch. At most one previous ranking remains
available for exact tail reads. The final batch is drained immediately.
The CPU and synchronized profiling paths run serially. Workloads with
only one batch have no opportunity for overlap.

### Native sparse decoding

The package build includes a C++20 extension for one-, two- and three-fault search,
bounded caching and batched ordered elimination. It uses the CPython 3.10 limited API. Rebuild
the editable install after changing the C++ source. A source checkout
without the extension keeps the Python implementation. Import errors from
an installed but broken extension propagate.

```python
from flagquantum.experimental.workflows import CorrelatedDecoder

decoder = CorrelatedDecoder(model, device="cuda", batch_size=32, native=True)
assert decoder.native_enabled
predictions = decoder.decode(detectors)
```

The default selects native execution on little-endian hosts when the
extension is present and the independent model fits 1,024 detectors and
65,536 mechanisms. Explicit True requires this path. Use False for the
reference implementation. Both backends use the same PyTorch BP and
stable ranking. Ambiguous results use the Python reference index, which
is created on demand. The native index and LRU cache are per decoder.
Only completed batches update the cache, in first-occurrence order.
Each occurrence of a record present at batch entry counts as a hit.
A duplicate of a newly solved record within the same batch saves work
without counting as a hit. A zero capacity disables retention.
The per-rank BP workspace budget excludes this host index.

The sparse scaling report includes `native_enabled` for each placement
and the entire study. Mixed modes fail the comparison. Compare Python
and native speed in separate single-rank runs with matching fingerprints.
Measure scaling with a one-rank baseline from the same implementation.


### Comparing larger decoder batches

```bash
python -m examples.qec.sparse_batch_sweep --device cuda --distance 11 \
    --shots 16384 --repeats 3 --output sweep.json
```

The sweep requires the native extension. It samples a fixed Z-basis
dataset once, warms all shapes, and rotates the order of 32, 128 and 256
shots per batch. Each timed trial starts with an empty cache. Batch size
also limits the internal BP batch. The timer covers decoding and result
concatenation, excluding sampling and model construction. The script
checks exact predictions across all sizes. Cache hits can vary with
batch boundaries. Use the recorded Unix timestamps to align external
GPU utilization samples. These sizes apply to the single-device decoder.
The sharded workflow assigns 64-shot blocks and groups them locally for decoding.
