# Statevector complete-forward replay A/B on A800

## Scope

This artifact measures the final complete-forward replay candidate
`9dbba4a1620d8409a1056714ffc4ef566f0e8741` against current main
`78d3b76ec489f71717093be1b92f433bbcb23c19` with the same probe,
environment, eight scored complex64 world-8 cases, precision, complete-output
semantics, and timing boundaries.

The experiment is an internal candidate-versus-main check. It does not replace
the separate comparison against an external statevector implementation.

## Result

The frozen analyzer accepted all 48 case records.

| Metric | Result |
| --- | ---: |
| Geometric-mean candidate speedup | `1.2293x` |
| Minimum case speedup | `1.0165x` (`dense-28-8`) |
| Maximum case speedup | `1.7304x` (`hea-24-8`) |
| Maximum absolute error | `2.5637e-07` |
| Maximum relative L2 error | `5.1295e-07` |

All eight cases improved. The measured speedups were `1.7304x` for
`hea-24-8`, `1.0994x` for `hea-28-8`, `1.6951x` for `islands-24-8`,
`1.1070x` for `islands-28-8`, `1.1638x` for `dense-24-8`, `1.0165x` for
`dense-28-8`, `1.2125x` for `fanout-24-8`, and `1.0185x` for
`fanout-28-8`.

Each arm ran three separate process-level phases with eight warmups and thirty
measured repetitions per case. The phase order was baseline, candidate,
candidate, baseline, baseline, candidate. The analyzer pooled the resulting
ninety per-iteration maximum-rank host times per arm and case.

## Inputs and verification

The preregistered inputs are under `inputs/`. The remote launcher checks the
probe hash before executing it. Every record checks the expected imported
runtime source hashes on every rank, the absence of dynamic int8 transport,
complete-output correctness against a single-GPU reference, and the exact
warmup and repetition counts. The analyzer checks every record, exit status,
empty GPU occupancy before and after each phase, protocol metadata, and
source binding.

The command that reproduces the statistics from the archived raw directory is:

```sh
python3 inputs/analyze_ab.py \
  --results-dir raw/world8_jp172 \
  --world 8 \
  --output /tmp/analysis_world8.json \
  --markdown /tmp/RESULTS_WORLD8.md
```

## Excluded collection attempts

The initial collection ran on `jp-a800-171`. Phases 1 through 4 completed.
Phase 5 was rejected because another user's process appeared on GPU 1 after
the idle preflight. A retry was rejected for the same external interference.
The NVML guard produced no timing record from either rejected phase.

Before inspecting or analyzing any timing values, the protocol was amended to
move the entire world-8 collection to the same-model `jp-a800-172` host and
restart at phase 1. All records from the initial host are excluded from every
statistic. Their operational raw copy, including stack traces that contain an
unrelated account path, is retained outside the repository to avoid
publishing unrelated user information. The amendment is preserved in
`PREREGISTRATION.md`.

## Boundary

The world-16 A/B collection and the `islands-28` final-commit 8-to-16-GPU
strong-scaling measurement are not included in this artifact. At collection
time the two-node run required `jp-a800-171`, which remained occupied by an
external job. No 1.90x strong-scaling result is claimed for this commit.
