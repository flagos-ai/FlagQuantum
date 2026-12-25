# FlagQuantum and CUDA-Q comparison on two A800 hosts

This report reads `cudaq_backend_compare_a800_20261225.json` and
`cudaq_gradient_capability_a800_20261225.json`, the measurement payloads named by
`contracts/cudaq-parity-matrix.toml`. The capture supersedes the 2026-09-30
CUDA-Q 0.16.0.post1 record, whose timing conclusions no longer describe the
current FlagQuantum JAX path.

Recorded on 2026-12-25 on `jp-a800-172`
(`bm-baai-dx-zone1-lc-a800-80g-15-172`) and `jp-a800-171`
(`bm-baai-dx-zone1-lc-a800-80g-15-171`). Each host executed one NVIDIA
A800-SXM4-80GB, driver 580.126.20, Python 3.12.13, PyTorch 2.13.0+cu130,
JAX 0.10.2, and CUDA-Q 0.17.0. Every timed case ran at revision
`829ed6ae363f0dc869a7234e7cb476b76269732a`.

The two captures used different image histories. On `172`, CUDA-Q 0.17.0 was
installed into the existing FlagQuantum development image
(`tovx/flagquantum:0.2.0-dev`, image digest
`sha256:bce47a929a36ed60a3a199183aead552b8466818839325ac149c28be9f02f2b5`),
and GPU 0 was assigned to the benchmark container. On `171`, the timed capture
used the local snapshot `fq-cudaq017-bench-171:with-jax` (image digest
`sha256:2b6bf24e8af23ac0c3ac2c504e1bd40fdfd7d530f84c176fa3682de3eef970c2`)
of the earlier CUDA-Q 0.17.0 runtime container, derived from
`flagquantum/sc27-pennylane:frozen-e07a642` (base digest
`sha256:9465e1fca0a8c22af1b2ee657c8a6ee7e9f9f8e74d873b0add84b274da58b9e2`;
image revision `e07a642de9e10fc948c4c131210a243ec13b7c01`).
GPU 0 on `171` was occupied by another workload, so the snapshot container ran
on idle GPU 1. The snapshot preserves the installed software state and is not a
pristine base image.

The gradient capability probe ran three times per host against CUDA-Q 0.17.0:
on `172` inside the FlagQuantum development image, and on `171` inside the
original runtime container whose image digest is recorded in the payload.

## Protocol

Both sides evaluate the same parameterized circuit: a linear hardware-efficient
ansatz with `rx`, `ry`, and `rz` on each wire and a `cx` ladder per layer. The
observable, `complex64` precision, batch size 1, layer count 2, and gradient
strategy are matched per case. The FlagQuantum side is a JAX kernel behind the
PyTorch interface. The CUDA-Q side runs through the `nvidia` target except for
one `qpp-cpu` case. CUDA-Q uses its `ParameterShift` gradient strategy.

The capture fixes a steady-state protocol before timing:

| Workload | Warmup iterations | Timed iterations |
| --- | ---: | ---: |
| Forward-only | 5 | 20 |
| Value and gradient | 5 | 10 |

Every case is retained only when both sides agree within
`loss_atol = grad_atol = 1e-4`. All 12 cases passed on both hosts. The largest
loss deviation is `2.38e-05` and the largest gradient deviation is `3.98e-06`,
which establishes numerical agreement for the ratios reported below.

Wall-clock timing encloses the whole forward or value-and-gradient call after
warmup and averages over the timed iterations. Host-side call structure is
therefore part of what is measured on each side.

## Cross-host agreement

| Case | FlagQuantum `172` | FlagQuantum `171` | Spread | CUDA-Q `172` | CUDA-Q `171` | Spread |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| forward, ising, 8 wires | 0.562 ms | 0.553 ms | 1.7% | 1.366 ms | 1.355 ms | 0.9% |
| forward, ising, 14 wires | 1.020 ms | 1.002 ms | 1.8% | 2.258 ms | 1.917 ms | 17.7% |
| forward, ising, 18 wires | 1.382 ms | 1.364 ms | 1.3% | 2.384 ms | 2.376 ms | 0.3% |
| forward, ising, 22 wires | 3.687 ms | 3.644 ms | 1.2% | 3.840 ms | 3.839 ms | 0.0% |
| forward, z_sum, 8 wires | 0.536 ms | 0.522 ms | 2.6% | 1.418 ms | 1.633 ms | 15.2% |
| forward, z_sum, 18 wires | 0.949 ms | 0.912 ms | 4.0% | 2.487 ms | 2.228 ms | 11.6% |
| forward, z_sum, 22 wires | 1.255 ms | 1.255 ms | 0.0% | 2.885 ms | 2.978 ms | 3.2% |
| forward, ising, 14 wires, JIT off | 343.838 ms | 349.520 ms | 1.7% | 2.795 ms | 1.964 ms | 42.3% |
| value and gradient, ising, 8 wires | 1.264 ms | 1.201 ms | 5.2% | 132.311 ms | 132.432 ms | 0.1% |
| value and gradient, ising, 14 wires | 1.929 ms | 1.922 ms | 0.3% | 320.168 ms | 337.118 ms | 5.3% |
| value and gradient, ising, 18 wires | 3.302 ms | 3.295 ms | 0.2% | 509.477 ms | 530.306 ms | 4.1% |
| value and gradient, qpp-cpu, 6 wires | 0.976 ms | 0.890 ms | 9.6% | 162.539 ms | 176.580 ms | 8.6% |

Every FlagQuantum timing agrees across hosts to within 10%. CUDA-Q readings
below 3 ms and the JIT-off reading show larger relative spread, from 11.6% to
42.3%. The two hosts still give the same ordering and the same conclusion for
every case, so the ratios below are reported for each host rather than averaged
across them.

## Forward-only execution

Ratios above one mean FlagQuantum was faster.

| Observable | Wires | FlagQuantum `172` | FlagQuantum `171` | CUDA-Q `172` | CUDA-Q `171` | Ratio `172` | Ratio `171` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ising | 8 | 0.562 ms | 0.553 ms | 1.366 ms | 1.355 ms | 2.43x | 2.45x |
| ising | 14 | 1.020 ms | 1.002 ms | 2.258 ms | 1.917 ms | 2.21x | 1.91x |
| ising | 18 | 1.382 ms | 1.364 ms | 2.384 ms | 2.376 ms | 1.73x | 1.74x |
| ising | 22 | 3.687 ms | 3.644 ms | 3.840 ms | 3.839 ms | 1.04x | 1.05x |
| z_sum | 8 | 0.536 ms | 0.522 ms | 1.418 ms | 1.633 ms | 2.65x | 3.13x |
| z_sum | 18 | 0.949 ms | 0.912 ms | 2.487 ms | 2.228 ms | 2.62x | 2.44x |
| z_sum | 22 | 1.255 ms | 1.255 ms | 2.885 ms | 2.978 ms | 2.30x | 2.37x |
| ising, JIT off | 14 | 343.838 ms | 349.520 ms | 2.795 ms | 1.964 ms | 0.008x | 0.006x |

With JAX JIT enabled, FlagQuantum posts a higher ratio on all seven forward-only
configurations. Six carry a material margin, from 1.73x to 2.65x on `172` and
from 1.74x to 3.13x on `171`. The 22-wire Ising ratios of 1.04x and 1.05x are
at parity: the difference is smaller than the cross-host consistency of this
protocol and does not support a speed advantage claim. The `z_sum` observable
reaches 2.30x and 2.37x at 22 wires, and 2.65x and 3.13x at 8 wires. Within this
measured statevector matrix, FlagQuantum holds a material forward-path lead
over the CUDA-Q `nvidia` target on six of seven JIT-enabled configurations,
with parity at 22-wire Ising.

JAX JIT is a precondition for every FlagQuantum forward result above. Disabling
JIT on the 14-wire Ising case raises the FlagQuantum time from 1.020 ms to
343.838 ms on `172` and from 1.002 ms to 349.520 ms on `171`, which makes
CUDA-Q faster by 123x and 178x on that configuration. The payload records the
JIT-off case separately and never mixes it into the JIT-enabled ranges.

The 22-wire `z_sum` case isolates observable work from state evolution. At the
same width, changing the observable from `z_sum` to the Ising Hamiltonian moves
CUDA-Q from 2.885 ms to 3.840 ms on `172` and from 2.978 ms to 3.839 ms on
`171`; FlagQuantum moves from 1.255 ms to 3.687 ms and from 1.255 ms to 3.644
ms. Observable evaluation therefore accounts for a different share of the
total on each framework, which is why both observables are recorded.

## Value and gradient

| Observable | Wires | CUDA-Q target | FlagQuantum `172` | FlagQuantum `171` | CUDA-Q `172` | CUDA-Q `171` | Ratio `172` | Ratio `171` |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ising | 8 | `nvidia` | 1.264 ms | 1.201 ms | 132.311 ms | 132.432 ms | 104.7x | 110.3x |
| ising | 14 | `nvidia` | 1.929 ms | 1.922 ms | 320.168 ms | 337.118 ms | 166.0x | 175.4x |
| ising | 18 | `nvidia` | 3.302 ms | 3.295 ms | 509.477 ms | 530.306 ms | 154.3x | 160.9x |
| ising | 6 | `qpp-cpu` | 0.976 ms | 0.890 ms | 162.539 ms | 176.580 ms | 166.6x | 198.4x |

The FlagQuantum fused value-and-gradient call is faster per invocation by 104.7x
to 198.4x across the four gradient cases and both hosts. This ratio measures the
end-to-end call structure of each framework. CUDA-Q's Python `ParameterShift`
issues one host-side `observe` call per shifted parameter, while FlagQuantum
issues one compiled XLA program that fuses value and gradient. The ratio is
evidence of a training-path advantage for this interface and workload. It is
not a pure simulator-throughput ratio and does not establish that the
underlying state evolution is 100x faster.

The `qpp-cpu` case is an interface comparison with the CUDA-Q target on CPU and
the FlagQuantum side on GPU, so it is not a CPU-versus-GPU measurement.

## Gradient capability survey

CUDA-Q 0.17.0 exports `CentralDifference`, `ForwardDifference`,
`ParameterShift`, and `gradient` through its public Python surface on both
hosts. Three independent runs per host returned the same capability record. The
matched reverse-mode symbol list is empty, and no public symbol provides a
value and a full reverse-mode gradient in one call. The survey records only the
exported symbols of the installed release and is not a timing measurement.

## What this does not establish

- One A800 per host ran one logical workload. No workload was partitioned
  across ranks, and `scalability_claim_allowed` and `release_gate_allowed` are
  false in both payloads.
- The timed matrix covers statevector simulation at `complex64`, batch size 1,
  and two layers. It does not cover MPS, tensor networks, `complex128`,
  batched workloads, CUDA-Q multi-GPU targets, or `mqpu`.
- The `nvidia` target is measured at the recorded widths only. No conclusion
  follows about CUDA-Q beyond those widths, observables, or targets.
- The capability survey reports which gradient strategies CUDA-Q exports. The
  value-and-gradient ratios do not by themselves prove that a fused
  reverse-mode gradient is absent from CUDA-Q.
- The capture refreshes performance evidence. The export contract and
  compatibility pins in this repository describe their own pinned releases and
  are not changed by this record.

## Reproduce

With CUDA-Q 0.17.0 installed in the container, a forward-only capture and a
value-and-gradient capture use the following invocations:

```bash
python benchmarks/cudaq_backend_compare.py \
  --device cuda --n-wires 22 --layers 2 --batch-size 1 \
  --observable ising --mode statevector --forward-only \
  --iters 20 --warmup 5 --cudaq-target nvidia \
  --container-digest <image-digest> \
  --json-output fwd_nvidia_w22_n02.json

python benchmarks/cudaq_backend_compare.py \
  --device cuda --n-wires 18 --layers 2 --batch-size 1 \
  --observable ising --mode statevector \
  --iters 10 --warmup 5 --cudaq-target nvidia \
  --cudaq-gradient-method parameter-shift \
  --container-digest <image-digest> \
  --json-output grad_nvidia_w18_n02.json
```

This is a local cross-framework comparison, not scalability or release evidence.
