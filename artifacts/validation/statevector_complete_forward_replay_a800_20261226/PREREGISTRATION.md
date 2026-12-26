# Final complete-forward candidate A/B preregistration

## Purpose

Measure the final candidate commit against the current main commit under one
frozen probe, executable environment, circuit suite, precision, output
semantics, and timing protocol. This experiment answers whether the candidate
retains the complete-forward speedup after the port and cleanup commits. It is
an internal regression and benefit check, not a new external-baseline claim.

## Frozen inputs

| Role | Identity |
| --- | --- |
| Baseline source | `78d3b76ec489f71717093be1b92f433bbcb23c19` |
| Candidate source | `9dbba4a1620d8409a1056714ffc4ef566f0e8741` |
| `probe_final_vs_main.py` SHA-256 | `a84a1ae2abdf175a3217e5b374774117440610869019f5c449b9461407a5caaf` |
| `suite-complex64-v1.json` SHA-256 | `be932057480138c537f12b3c0bd77c722d26a3d5cc7dcf4b88e51e0ae8ab5025` |
| `run_ab_remote.sh` SHA-256 | `e3f56b8c8eff1cfc4a32f27109e643d26bfe645aa8b0563dd422db4846d66914` |

The probe binds the expected runtime source hashes for both arms. Every rank
must report the expected hashes before its record is accepted.

## Environment and scope

- Hosts: `jp-a800-171` only for world 8, and `jp-a800-171` plus
  `jp-a800-172` for world 16.
- GPUs: eight NVIDIA A800-SXM4-80GB devices per host, all visible GPUs idle
  before each phase.
- Python: the existing isolated
  `/nfs/lvyufeng/flagquantum_codex_16gpu/cuquantum-venv/bin/python`.
- World-8 scored cases: `hea-24-8`, `hea-28-8`, `islands-24-8`,
  `islands-28-8`, `dense-24-8`, `dense-28-8`, `fanout-24-8`, and
  `fanout-28-8`.
- World-16 scored cases: the corresponding eight `-16` cases.
- Precision and semantics: IEEE binary32 complex arithmetic and complete
  distributed `2**n` state output. The probe independently checks every
  timed result against a single-GPU reference.
- Environment controls: no dynamic int8 transport, no TF32 state arithmetic,
  `CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7`, `NCCL_IB_HCA='^=mlx5_102'`,
  `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `PYTHONNOUSERSITE=1`, and
  `FQ_STATEVECTOR_CUT_CACHE_FACTORS=1`.

## Collection order and timing

Each arm receives three separate process-level phases. The phase order is
baseline, candidate, candidate, baseline, baseline, candidate. The pattern
balances first and second execution positions and places identical arms next
to each other in the middle of the sequence. Each phase uses the frozen
standard settings of eight warmups and thirty measured repetitions per case.

The reported sample for each measured iteration is the maximum host elapsed
time over all participating ranks. The timed region is the probe's strict
complete-forward region: `timed_sweep.run()` plus final
`torch.cuda.synchronize()`. It includes all gates, communication, complete
output writeback, and completion ordering from a fresh empty rank shard.
Sweep construction, input preparation, the pre-timing barrier and device
synchronization, auxiliary CUDA events, and per-iteration full-output
reverification remain outside the timed region.

All samples from the three phases for an arm are pooled by case. The primary
point estimate is the pooled median. The candidate-to-baseline speedup is the
baseline pooled median divided by the candidate pooled median. A geometric
mean over the eight scored cases is reported. Per-phase medians and the
spread of the three medians are reported as drift diagnostics.

## Acceptance and failure rules

- Every expected record must be present and pass the probe's source-hash,
  precision, complete-output, and correctness checks.
- The geometric mean candidate speedup must be greater than `1.0`.
- Every individual case's candidate speedup must be at least
  `0.9523809523809523`, corresponding to no more than five percent slowdown.
- Any non-idle preflight, missing or malformed record, source mismatch,
  timeout, probe error, or correctness failure invalidates the collection.
  No failed phase is replaced without a timestamped disclosure.

The strong-scaling comparison uses the same world-8 and world-16 recipes.
Its preregistered case remains `islands-28`, and its target is a world-8 to
world-16 candidate speedup ratio of at least `1.90x`.

## Amendment 2026-12-26T07:34:46Z: world-8 host

The first world-8 collection on `jp-a800-171` completed phases 1 through 4.
Phase 5 was rejected by the probe's NVML guard because another user's process
appeared on GPU 1 after the idle preflight. The rejected record is preserved
under
`results_world8/failed_contaminated_phase05_20261226T073058Z/`. A disclosed
retry on the same host was rejected by the same guard for a second external
process on GPU 1. No timing values from that host have been analyzed.

The entire world-8 collection is therefore moved to the authorized
`jp-a800-172` host, which is the same A800-SXM4-80GB model and remains in the
same frozen software environment. All records previously collected on
`jp-a800-171`, including the four successful phases, are excluded from the
formal world-8 result and retained unchanged. The six phases above start
again from phase 1 on `jp-a800-172`. This amendment was made before inspecting
or analyzing any timing value.
