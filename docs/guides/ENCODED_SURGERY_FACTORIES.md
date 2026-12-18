# Schedule factories and model decoder deadlines

[Encoded surgery](ENCODED_SURGERY.md) · [Previous](ENCODED_SURGERY_CERTIFICATION.md) · [Next](ENCODED_SURGERY_REPLAY.md)

## Single-stage A-state supply during hybrid execution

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

## Cascaded distillation and dispatch across lanes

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

## Joint selection of distance, factory width and retry limits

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

## Elastic data execution with bounded inventory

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

## Shared feedback decoder and response deadlines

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

### Example with concurrent injections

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

## Incremental service, decoder pools and local calibration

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
