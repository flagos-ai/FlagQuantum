# Eight-GPU Variable-Bond MPS Capacity Example

Current support boundaries and evidence are published in the
[capability catalog](../../docs/generated/CAPABILITIES.md).

This example evolves and differentiates one open-boundary MPS. It does not use
a large batch, data-parallel replicas, or full-MPS reconstruction.

The capacity profile contains 12,288 physical sites, batch size one, and a
maximum bond dimension of 512. Its dense complex64 MPS tensors require about
48 GiB before reverse-tape and optimizer memory, so an A100 40GB cannot hold
the logical state. With eight GPUs, each rank owns one continuous interval of
1,536 sites and about 6 GiB of the initial MPS.

First run the bounded smoke profile:

```bash
timeout --signal=TERM --kill-after=30s 10m \
  torchrun --standalone --nproc-per-node=8 \
  examples/distributed_mps/variable_bond_capacity_8gpu.py \
  --profile smoke --output /tmp/fq-mps-smoke.json
```

Measure the single-A100 capacity failure:

```bash
CUDA_VISIBLE_DEVICES=0 timeout --signal=TERM --kill-after=30s 30m \
  torchrun --standalone --nproc-per-node=1 \
  examples/distributed_mps/variable_bond_capacity_8gpu.py \
  --profile capacity --output /tmp/fq-mps-capacity-1gpu.json
```

Run the same single-state workload on eight A100 40GB GPUs:

```bash
timeout --signal=TERM --kill-after=30s 2h \
  torchrun --standalone --nproc-per-node=8 \
  examples/distributed_mps/variable_bond_capacity_8gpu.py \
  --profile capacity --output /tmp/fq-mps-capacity-8gpu.json
```

The JSON remains fail-closed: it records measured capacity behavior but does
not enable a release or general scalability claim by itself.

## Measured reference

On 2026-07-12 the capacity profile used 51,469,702,464 logical MPS bytes. One
A100 40GB failed with CUDA OOM at 41,859,156,992 peak allocated bytes. The
eight-A100 run completed one forward/backward/Adam step in 47.1–47.3 seconds;
all ranks reported useful work and peak allocation was 25.7–25.8 GB per rank.
The compact measured record is stored in
`results/capacity_a100_8gpu_summary.json`.

For the general entangling capacity gate with dynamic bond truncation and all
seven rank boundaries active, run:

```bash
# Record the matched one-GPU capacity failure.
CUDA_VISIBLE_DEVICES=0 timeout --signal=TERM --kill-after=30s 30m \
  torchrun --standalone --nproc-per-node=1 \
  benchmarks/internal/evidence/general_mps_capacity.py \
  --profile capacity \
  --output /tmp/issue092-capacity-1gpu.json

# Record the same logical workload on four GPUs. This artifact is accepted as
# a capacity baseline only when CUDA OOM is measured and no rank reports a
# different runtime failure.
CUDA_VISIBLE_DEVICES=0,1,2,3 timeout --signal=TERM --kill-after=30s 2h \
  torchrun --standalone --nproc-per-node=4 \
  benchmarks/internal/evidence/general_mps_capacity.py \
  --profile capacity \
  --output /tmp/issue092-capacity-4gpu.json

# Complete the matched workload on eight GPUs and attach both baselines.
timeout --signal=TERM --kill-after=30s 2h \
  torchrun --standalone --nproc-per-node=8 \
  benchmarks/internal/evidence/general_mps_capacity.py \
  --profile capacity \
  --single-gpu-artifact /tmp/issue092-capacity-1gpu.json \
  --four-gpu-artifact /tmp/issue092-capacity-4gpu.json \
  --raw-log /tmp/issue092-capacity-8gpu.log \
  --gpu-samples /tmp/issue092-capacity-8gpu-samples.csv \
  --output /tmp/issue092-capacity-8gpu.json
```

Keep generated payloads outside the source tree or publish a curated result
under `artifacts/benchmarks/` only after review and sanitization.
The current frozen capacity profile is not assumed to fail on four GPUs.
If it completes, the emitted artifact correctly records no four-GPU capacity
failure and the eight-GPU `capacity_gate` remains blocked. Select and freeze a
larger matched workload before collecting promotion evidence; never edit a
measured artifact into an expected OOM.

### Capacity versus ranks

The commands above measure one rank count. To measure how the achievable
capacity moves as ranks are added, hold the workload fixed and vary only
`WORLD_SIZE`.

`--target-world` is the frozen geometry the circuit's gates are laid out for:
one `ry` per slice and one two-qubit gate per interior slice boundary. It is
workload identity, not deployment, and it travels into `topology_fingerprint`.
So every leg of one series passes the **same** `--target-world` while the
launcher's rank count changes. A leg run at a different `--target-world` trained
a different circuit and is refused when it is offered as a baseline for this
one.

```bash
# One series at the geometry frozen for sixteen slices. Each leg is a fresh
# torchrun: continuing after a CUDA OOM can leave NCCL unreliable.
for ranks in 1 2 4 8; do
  timeout --signal=TERM --kill-after=30s 2h \
    torchrun --standalone --nproc-per-node=$ranks \
    benchmarks/internal/evidence/general_mps_capacity.py \
    --profile a800_capacity --target-world 16 \
    --output /tmp/issue708-capacity-world$ranks.json
done

# The completion at the frozen geometry, pairing the baselines the gate names.
timeout --signal=TERM --kill-after=30s 2h \
  torchrun --standalone --nproc-per-node=16 \
  benchmarks/internal/evidence/general_mps_capacity.py \
  --profile a800_capacity --target-world 16 \
  --single-gpu-artifact /tmp/issue708-capacity-world1.json \
  --four-gpu-artifact /tmp/issue708-capacity-world8.json \
  --raw-log /tmp/issue708-capacity-world16.log \
  --gpu-samples /tmp/issue708-capacity-world16-samples.csv \
  --output /tmp/issue708-capacity-world16.json
```

Because the rank boundaries nest -- every cut a narrower world makes is also a
cut a wider one makes -- the legs differ in how many pieces the chain is in and
not in where it is divided, which is what lets the series be read as one
workload against a varying rank count.

Each leg below the completion is a measured baseline and seals with
`scalability_claim_allowed: false`. Adding intermediate legs does not add gate
conditions: `capacity_gate.required_failure_world_sizes` stays one rank plus
half the completion's ranks, so sealing a richer series never retroactively
blocks a completion that already paired those two.

`--four-gpu-artifact` keeps its name for compatibility with the eight-rank
runbook above; it carries the widest baseline below the completion, which is
eight ranks in a sixteen-rank series.

## Scientific VQE limit probe

`benchmarks/distributed_mps_heisenberg_vqe.py` trains an open-boundary
antiferromagnetic XXZ Heisenberg chain from a configurable Neel-like or random
isometric MPS warm start with an even/odd Hamiltonian variational ansatz.  The
linear Hamiltonian energy uses one five-channel distributed MPO scan for all
on-site Z and adjacent XX/YY/ZZ terms, rather than one full MPS scan per Pauli
term.  It reports qubits, requested and realized bond
dimension, ansatz depth, actual two-qubit gate depth, energy trajectory,
truncation, time, memory, communication, and rank ownership.  Each sweep point
must use a fresh `torchrun`, since continuing after a CUDA OOM can leave an
NCCL process group in an unreliable state.

For example, one 8-GPU point is:

```bash
timeout --signal=TERM --kill-after=30s 30m \
  torchrun --standalone --nproc-per-node=8 \
  benchmarks/distributed_mps_heisenberg_vqe.py \
  --n-sites 256 --depth 16 --max-bond 512 --steps 3 \
  --output /tmp/fq-heisenberg-n256-p16-chi512.json
```

Sweep one axis at a time (for example sites `64,128,256,512,1024`, bond
`64,128,256,512,1024`, and HVA depth `2,4,8,16,32`) before refining the first
failing interval.  A point is capacity evidence only when every rank completes;
a scalability claim additionally needs a matched one-GPU OOM baseline and the
repository release audit.
