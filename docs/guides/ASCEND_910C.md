# Huawei Ascend 910C through Torch-FL

FlagQuantum supports native PyTorch quantum workflows on Huawei Ascend 910C
through Torch-FL's `flagos` device. The supported source configuration includes
the numerical, communication and runtime fixes pinned below. The previously
published wheels alone do not provide this support.

This is measured hardware development support. It does not promote the recorded
workloads to production, performance, capacity or hardware certification. The
[acceptance record](../../artifacts/validation/ascend_910c_20261030.json) identifies source
commits, binary digests, test reports and remaining boundaries. The older
[split-FP32 record](../../artifacts/validation/ascend_910c_20261029.json) remains historical
evidence for its original scope.

## Validated functions

| Workflow | Measured scope |
| --- | --- |
| Native circuit simulation | Statevector, MPS, tensor network and density matrix; complex64 and complex128; probabilities, expectations, gradients and seeded samples |
| Gates and quantum diagnostics | Registered gate families, non-adjacent wires, entropy and gradient methods, checked against CPU references |
| Hybrid training | `fq.Module`, PyTorch autograd, classical layers, SGD and Adam; quantum parameters and gradients remain on the requested device |
| Noise and TEBD | Noise-channel comparisons and matrix-exponential evolution in both complex precisions |
| Native dynamics | Ising braid execution and instruments; Lindblad and Rydberg RK2, Crank–Nicolson and Krylov evolution, control gradients, optimizer trajectories, adjoint cotangents and sampled-presence replay |
| QEC neural predecoder | Device training, gradient/update parity and exact optimizer/RNG checkpoint restart; the global combinatorial decoder is an explicit CPU boundary |
| Sharded training | Statevector, MPS and tensor network; owner-sharded gradients and optimizer updates; CPU numerical references |
| Communication and restart | Pure FlagOS FlagCX collectives, P2P, asynchronous Work/Future completion, two-host training and shared-filesystem checkpoint restart |

The single-node training ladder uses 2, 4 and 8 logical NPUs. On these 910C
hosts, one physical card exposes two logical NPUs: the eight-device run uses
four physical cards. The two-host tests use one logical NPU on each host.
These small correctness workloads do not establish a maximum qubit count,
capacity expansion or speedup.

## Fixed software configuration

| Component | Qualified configuration |
| --- | --- |
| Hardware | Huawei Ascend 910C, SoC `Ascend910_9382`, Linux aarch64 |
| Python / PyTorch | 3.11.15 / 2.10.0+cpu |
| CANN / host driver | 9.0.0 / 25.5.0 |
| FlagQuantum implementation | `55987ed85267b1d00cff05e0bb9ee3516632f563` |
| Torch-FL implementation | `3aebd0c888789f35bb281435ddd44d5f1ff8cc55` |
| FlagTree / FlagGems | 0.7.0+ascend3.5 / 5.4.0, installed from published wheels |
| FlagCX source | Official v0.14.1, `6fe36310fb5c9bd2396f531d7bf78c08fc792340`, with the checked-in Ascend/FlagOS patch |
| FlagCX built version | 0.14.2.dev0+dirty; the source revision and patch identify the build |

Tested Torch-FL wheel SHA-256:
`7abe32e668f4aeca69dfbcfd215b6c86cb7e33bf6221db0e76c423975a25d3ca`.
Tested FlagCX wheel SHA-256:
`35f635bd9b752ea3a50af42613d1c86bd69d1151a1d96472268f0623449052f3`.
Builds on a different toolchain may have different binary digests and require
fresh validation. Preserve the source pins and test the resulting artifacts.

Native complex storage, arithmetic, factorization, sampling and dynamics use
device operators. FP64/complex128 reductions use lossless int64 transport plus
device FP64 arithmetic because this HCCL configuration lacks native FP64
reduction. This path is blocking, uses bounded scratch storage, and broadcasts
once per rank per tensor. Its communication cost is explicit; it is not a claim
of native HCCL FP64 reduction or optimized performance.

## Install in a dedicated environment

Use a provisioned CANN 9.0.0 environment with the selected devices and matching
driver libraries mounted. Use one dedicated acceptance container per host;
overlapping test containers that expose the same NPUs caused driver resource
conflicts during validation. Retain other users' containers and environments.

The real `torch_npu` extension and Torch-FL both claim PyTorch's PrivateUse1
backend. Use an environment without the real extension and import `torch_fl`
before `torch`. Torch-FL may install an internal compatibility shim named
`torch_npu`; that shim is distinct from loading the vendor extension.

```bash
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
source /usr/local/Ascend/ascend-toolkit/set_env.sh
python -m pip install 'torch==2.10.0' --index-url https://download.pytorch.org/whl/cpu
python -m pip install --no-deps \
  --index-url https://resource.flagos.net/repository/flagos-pypi-ascend/simple \
  'flagtree==0.7.0+ascend3.5'
python -m pip install --no-deps \
  --index-url https://resource.flagos.net/repository/flagos-pypi-hosted/simple \
  'flag_gems==5.4.0'
python -m pip install 'PyYAML==6.0.1' 'SQLAlchemy==2.0.55' \
  'numpy==2.4.4' 'pybind11==3.1.0' packaging setuptools wheel \
  'setuptools_scm==9.2.2'
```

Build Torch-FL from the pinned source with a C++ compiler and CMake available:

```bash
git clone https://github.com/FlagQuantum/Torch-FL.git torch-fl-910c
git -C torch-fl-910c checkout 3aebd0c888789f35bb281435ddd44d5f1ff8cc55
cd torch-fl-910c
FLAGOS_ACCELERATOR=ascend FLAGOS_BUILD_FLAGGEMS_CPP=0 FLAGOS_BUILD_JOBS=4 \
  python -m pip wheel --no-build-isolation --no-deps . -w dist
python -m pip install --no-deps dist/torch_fl-*.whl
cd ..
```

Build the compatible FlagCX dependency from a fresh checkout. The published
Ascend wheels inspected during acceptance required the real `torch_npu`
extension and could not serve the pure Torch-FL path. The patch fixes ACL event
flags, paired send/receive ordering and Work/Future completion for Ascend/FlagOS.
Other vendor paths retain their existing behavior.

From the FlagQuantum checkout containing this guide:

```bash
git clone https://github.com/flagos-ai/FlagCX.git /tmp/flagcx-910c
git -C /tmp/flagcx-910c checkout 6fe36310fb5c9bd2396f531d7bf78c08fc792340
mkdir -p /tmp/flagcx-json-include/nlohmann
curl --fail --location --max-time 60 \
  https://raw.githubusercontent.com/nlohmann/json/a0e9fb1e638cfbb5b8b556b7c51eaa81977bad48/single_include/nlohmann/json.hpp \
  -o /tmp/flagcx-json-include/nlohmann/json.hpp
export DEVICE_HOME=/usr/local/Ascend/ascend-toolkit/latest
python docker/ascend/build_flagcx.py \
  --source /tmp/flagcx-910c --json-include /tmp/flagcx-json-include \
  --wheel-dir /tmp/flagcx-910c-wheels
python -m pip install --no-deps /tmp/flagcx-910c-wheels/flagcx-*.whl
python -m pip install --no-build-isolation .
```

The build helper verifies the FlagCX revision, checks the single-header digest,
applies [the patch](../../docker/ascend/patches/flagcx-v0.14.1-flagos.patch) and
limits compilation to four workers. It is intended for a fresh source checkout;
reapplying a patch to an already modified tree fails explicitly.

## Run your first circuit on one NPU

After installing the runtime, select `device="flagos:0"` with the normal circuit
API. This example uses native complex tensors and runs without the experimental
FlagTree opt-in.

```python
import torch_fl
import torch
import flagquantum as fq

torch.set_float32_matmul_precision("highest")
theta = torch.tensor(0.25, dtype=torch.float64, device="flagos:0", requires_grad=True)
optimizer = torch.optim.Adam([theta], lr=0.02)
for _ in range(3):
    optimizer.zero_grad()
    circuit = fq.Circuit(2, device="flagos:0", dtype=torch.complex128)
    circuit.ry(0, theta).cx(0, 1)
    loss = circuit.expectation_z()[0, 0]
    loss.backward()
    assert theta.grad.device.type == "flagos"
    optimizer.step()
```

## Experimental FlagTree statevector kernel

On Ascend 910C, FlagQuantum automatically selects FlagTree for eligible gates
when FlagTree `0.7.0+ascend3.5` and a Torch-FL build advertising selected-stream
blocking copies are installed. See [Torch-FL #1057](https://github.com/flagos-ai/Torch-FL/pull/1057).

The FlagTree acceptance run used the isolated CANN 9.0.1 container
`swr.cn-south-1.myhuaweicloud.com/ascendhub/cann:9.0.1-a3-ubuntu22.04-py3.12`
with Python 3.11.17, PyTorch 2.10.0+cpu, FlagTree 0.7.0+ascend3.5 and
FlagGems 5.4.0. Torch-FL was built from the source in #1057.

CANN 8.5 is not a supported FlagTree path for this stack. In that environment,
even a minimal FP32 device factory fails before FlagQuantum dispatches a kernel:

```python
torch.zeros(8, device="flagos:0", dtype=torch.float32)
```

The failure reports `dialect 'func' does not implement the bytecode interface`
and `bytecode version 6 produced by MLIR22.0.0git`. This is a
FlagTree/Torch-FL/CANN/Bishengir compatibility boundary. The statevector's
complex operands and an alternative split-real representation cannot bypass it.

Save this example as `flag_tree_demo.py`. It runs a batched single-qubit RX
gate followed by a two-qubit controlled-RX gate.

```python
import logging

import torch_fl  # Registers the flagos device.
import torch
import flagquantum as fq

# Optional diagnostics for FlagTree kernel selection.
logger = logging.getLogger("flagquantum.simulation.statevector.forward_variant_dispatch")
logger.addHandler(logging.StreamHandler())
logger.setLevel(logging.DEBUG)

circuit = (
    fq.Circuit(3, bsz=3, dtype=torch.complex64)
    .rx(0, theta=torch.tensor([0.2, -0.7, 1.1], dtype=torch.float32))
    .crx(0, 2, theta=torch.tensor([0.4, 0.6, -0.9], dtype=torch.float32))
)
options = fq.ExecutionOptions(
    mode="statevector",
    backend="pytorch",
    device="flagos:0",
    precision="complex64",
    allow_backend_fallback=False,
)
state = fq.run(circuit, options=options).state
assert state is not None
assert state.shape == (3, 8)
assert state.device == torch.device("flagos:0")
print(state.shape, state.device, state.dtype)
```

Run the example with the configured runtime.

```bash
python flag_tree_demo.py
```

When both gates use FlagTree, the diagnostic output includes these lines.

```text
FlagTree Ascend launched the 1q statevector kernel on flagos:0
FlagTree Ascend launched the 2q statevector kernel on flagos:0
```

The result's device shows where the state lives. The log messages show which
gates used FlagTree. `allow_backend_fallback=False` governs backend selection.
FlagTree kernel selection happens within the PyTorch backend.

The accelerated path covers forward-only batched dense gates with contiguous
`complex64` operands. If the build capability, target, inputs, or current ACL
stream fail the eligibility checks, the gate uses the regular PyTorch path on
the requested device.

Run the hardware test in a fresh process. With a wheel built from the linked
Torch-FL PR plus its capability probe, six cases passed in 148.81 seconds on
Ascend 910C. They cover adjacent, nonadjacent, and reversed wires with and
without FlagTree on a non-default stream. Each case checks device residency and
compares a blocking readback with CPU amplitudes. The published 910C runtime
still needs a build with the fix and capability probe to select this path
automatically.

```bash
FLAGQUANTUM_TEST_ASCEND_910C=1 FLAGOS_LOG=fallback python -m pytest -q tests/integration/test_ascend_flagtree_statevector.py
```

## Validate the hardware configuration

Run the checked-in accelerator tests in a fresh process:

```bash
python -m pip install pytest
FLAGQUANTUM_TEST_ASCEND_910C=1 FLAGOS_LOG=fallback \
  python -m pytest tests/test_ascend_910c_training.py \
  tests/integration/test_ascend_circuit_workflows.py \
  tests/integration/test_ascend_native_dynamics.py -q

FLAGOS_DIST_STAGED_GLOO=0 FLAGCX_TORCH_BACKEND=flagos \
  python tools/validation/validate_flagos_statevector_training.py \
  --world-sizes 2,4,8 --steps 3 --output /tmp/ascend-training.json
```

For the tested two-host CANN network, set both `FLAGCX_SOCKET_IFNAME` and
`HCCL_SOCKET_IFNAME` to the reachable inter-host interface (`business` in the
acceptance environment). Set `HCCL_HOST_SOCKET_PORT_RANGE=auto`,
`HCCL_NPU_SOCKET_PORT_RANGE=auto` and `HCCL_CONNECT_TIMEOUT=120`. Fixed default
HCCL ports collided with other users' jobs; acceptance used automatic port
selection instead of changing those jobs.

The hardware tests compare bounded CPU references explicitly. Checkpoint I/O,
serialization, metadata and the global QEC decoder also have explicit host
boundaries. These operations are distinct from a hidden numerical CPU fallback.
The provider suite contains an intentional integer-matmul CPU-fallback logging
test; zero-fallback assertions apply to the recorded quantum workflows, not to
every operator in PyTorch.

Optional JAX accelerators, CUDA-specific external simulators and quantum-cloud
providers retain their own backend requirements. This configuration does not
translate those third-party runtimes to Ascend. Compilation, circuit drawing and
other host-side utilities remain host operations.

## Repeatable native regression

The **FlagOS Hardware Regression** workflow has an explicit `ascend-910c`
selection. Its default remains the existing CUDA reference lane. A maintainer
can dispatch the Ascend selection on the revision being reviewed; it uses the
dedicated `flagquantum-ascend-910c` runner and concurrency group. The workflow is
manual so shared NPU resources are used only for an explicitly requested run.

The provisioned Linux ARM64 environment must expose two logical NPU devices,
declare `FLAGQUANTUM_ACCELERATOR_MODEL=Ascend910C`, and install Torch-FL and
FlagCX wheels in its active Python environment. The initial lane uses the
qualified candidate builds from [Torch-FL #690](https://github.com/flagos-ai/Torch-FL/pull/690)
and [FlagCX #686](https://github.com/flagos-ai/FlagCX/pull/686). Official wheel
qualification follows their upstream merge and publication; the immutable
source pins above continue to identify the original acceptance.

`docker/ascend/Dockerfile.ci` builds the runner environment from a qualified
ARM64 CANN/PyTorch base. Supply a dedicated build directory containing
`runner.tar.gz` (the official ARM64 runner), the two qualified wheels under
`wheels/`, and their checked `wheels.sha256` manifest. The Dockerfile checks
the runner archive and wheel digests, installs the providers in an independent
virtual environment, and runs as UID/GID 1000. Register the runner after image
construction; registration credentials belong to the running container rather
than the image. The provisioner exposes only the reserved logical devices and
mounts the host driver and firmware read-only.

Run the same entry point locally from a clean checkout after installing this
checkout in that environment:

```bash
python -m pip install --no-deps --no-build-isolation -e .
FLAGQUANTUM_ACCELERATOR_MODEL=Ascend910C \
  python tools/ci/run_ascend_910c.py \
  --expected-devices 2 --output-dir /tmp/ascend-native-regression
```

Use a new output directory for each run. The entry point verifies the source
identity, Python package locations, pure Torch-FL runtime and native complex128
gradient execution. It runs the checked-in circuit, noise, QEC, dynamics,
training and cold-process replay regressions under the existing watchdog.
Every selected test must run successfully: an empty report, skipped case,
failure or observed numerical CPU fallback fails the lane. Raw environment
logs, the source revision, per-case JUnit results and watchdog diagnostics are
retained as CI artifacts.

This lane covers the single-device native workflows. The separate two-host
acceptance and owner-sharded training ladder above cover distributed semantics;
production capacity and performance promotion retain their existing gates.
