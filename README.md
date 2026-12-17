<div align="center">
  <img src="docs/assets/logo_flagquantum.png" alt="FlagQuantum" width="520">

<p><strong>Quantum computing, built for learning.</strong></p>
<p>A PyTorch-first framework for differentiable quantum computing and quantum AI.</p>

[Qubit ordering](#qubit-ordering-qubit-0-is-the-most-significant-bit) · [Quick start](#install-and-train-your-first-quantum-model) · [Backends and devices](#simulation-backends-and-devices) · [Documentation](docs/README.md) · [Wiki](https://github.com/flagos-ai/FlagQuantum/wiki) · [Examples](examples/README.md)

</div>

Turn quantum circuits into trainable models. FlagQuantum brings PyTorch learning,
multiple simulation representations, and hardware execution into one workflow.
Its long-term goal is a continuous path from local scientific exploration to
distributed training, device modeling, and fault-tolerant quantum computing research.

- **Train with PyTorch.** Compose quantum and classical layers with autograd and
  familiar optimizers.
- **Choose the representation.** Statevector, matrix product state (MPS), and
  tensor-network simulation for different circuit structures and resource budgets.
- **Connect simulation to hardware.** Keep the circuit and requested observable
  explicit as you move between supported execution targets.

Support is specific to each backend and workload. Local training and selected
distributed paths have correctness evidence.
See the [validation scope](docs/reference/PUBLICATION_VALIDATION.md) for what has
been tested and what remains a research goal.

## Qubit ordering: qubit 0 is the most-significant bit

> [!IMPORTANT]
> **FlagQuantum uses big-endian qubit order.** For an `n`-qubit register,
> basis states are written as `|q0 q1 ... q(n-1)>`; qubit `0` is the
> most-significant bit (MSB), and qubit `n-1` is the least-significant bit (LSB).

By default, a circuit starts in `|00...0>`, with amplitude `1` at statevector
index `0` and `0` everywhere else. For example, applying `X` to qubit `0` of
`|000>` produces `|100>` at index `4`; applying it to qubit `2` produces
`|001>` at index `1`.
This matches the tensor-product notation
`|q0> ⊗ |q1> ⊗ ... ⊗ |q(n-1)>`, keeping equations, matrices, and qubit
lists in the same left-to-right order.

| Framework or service | Exposed qubit/result order | Compared with FlagQuantum |
| --- | --- | --- |
| **[FlagQuantum](https://flagquantum.com)** | Qubit `0` is the MSB | Native convention |
| [Cirq](https://quantumai.google/reference/python/cirq/StateVectorMixin) | The first qubit in `qubit_order` is the MSB | Same when ordered `[q0, q1, ...]` |
| [PennyLane](https://docs.pennylane.ai/en/stable/code/api/pennylane.BasisState.html) | Basis-state digits follow the supplied qubit sequence | Same when ordered `[0, 1, ...]` |
| [Qiskit](https://quantum.cloud.ibm.com/docs/en/guides/bit-ordering) | Qubit `0` is the LSB | Opposite significance |
| [NVIDIA cuStateVec](https://docs.nvidia.com/cuda/cuquantum/24.08.1/custatevec/overview.html#bit-ordering) | Index bit `0` is the LSB | Opposite significance |
| [Jiuding QuantumAI Cloud](https://cloud.flagquantum.com) | Runs FlagQuantum remotely and returns FlagQuantum-ordered results | Same |
| [Quafu](https://quafu.com.cn) | Provider count strings are converted to logical qubit order, with qubit `0` on the left | Normalized to the same order |
| [Amazon Braket](https://aws.amazon.com/braket/) | Ascending qubit order, with qubit `0` as the MSB | Same |
| [Azure Quantum](https://learn.microsoft.com/azure/quantum/overview-azure-quantum) | Depends on the selected Azure target and hardware provider | No platform-wide convention |

Endianness affects statevector, matrix, and bitstring indexing, not the
`(control, target)` order of gate arguments. Convert representations at framework
boundaries instead of reversing gate arguments. Cloud services commonly expose
measurement results rather than raw statevectors, so the service rows describe
the order visible at FlagQuantum's result boundary.

## Install and train your first quantum model

Requires Python **3.10–3.12**. Choose the command for your computer.

**macOS (Apple Silicon):**

```console
python -m pip install flagquantum
```

This release publishes macOS wheels for Apple Silicon only; Intel macOS is
not a supported binary installation target.

**Linux or Windows, CPU only:**

```console
python -m pip install "torch>=2.13,<2.15" --index-url https://download.pytorch.org/whl/cpu
python -m pip install flagquantum
```

FlagQuantum's compiled extension uses PyTorch's Stable ABI and is tested with
PyTorch 2.10.x through 2.14.x in compatibility CI. New CPU/CUDA environments
should use the recommended 2.13.x or 2.14.x runtime above. The first CPU install downloads about 200 MB of
PyTorch. On a clean GitHub Ubuntu runner it took about 16 seconds; slower
networks will take longer.

**NVIDIA GPU:** Select a PyTorch 2.13.x or 2.14.x CUDA command from the
[PyTorch installer](https://pytorch.org/get-started/locally/), then run:

```console
python -m pip install flagquantum
```

Installing from source? Follow the short setup in [CONTRIBUTING.md](CONTRIBUTING.md).

**Native accelerator support:** FlagQuantum runs directly on the following
vendor-provided PyTorch runtimes.

|  |  |
| --- | --- |
| **NVIDIA CUDA** | Upstream PyTorch |
| **Hygon DCU** | Vendor PyTorch runtime |
| **Moore Threads MUSA** | Vendor PyTorch runtime |
| **MetaX** | Vendor PyTorch runtime |
| **Biren** | Vendor PyTorch runtime |
| **Huawei Ascend 910C** | Torch-FL with the [pinned Ascend and FlagCX fixes](docs/guides/ASCEND_910C.md) |

Keep the vendor runtime installed, then run `python -m pip install flagquantum`.
The core requirement accepts `torch>=2.10,<2.15`, including local version labels
such as `2.10.0+metax3.8.1.0`; do not replace a managed runtime with an upstream
CPU/CUDA wheel. Avoid `--upgrade`/`--upgrade-strategy eager` when retaining a
managed runtime. The `invertible` extra still requires PyTorch 2.13.x and is not
a vendor-runtime installation shortcut.

**Huawei Ascend 910C support through Torch-FL:** Native complex64/complex128
statevector, MPS, tensor-network and density-matrix execution, autograd and hybrid
training, noise, TEBD, native dynamics and QEC predecoder training have hardware
validation. Sharded statevector/MPS/TN training, two-host communication and
checkpoint restart are also covered. Install the fixed source configuration in
the [910C guide](docs/guides/ASCEND_910C.md); previously published wheels alone
do not contain the required fixes.

```console
FLAGQUANTUM_TEST_ASCEND_910C=1 python -m pytest \
  tests/integration/test_ascend_circuit_workflows.py \
  tests/integration/test_ascend_native_dynamics.py -q
```

Quantum state, gradients and optimizer updates remain on `flagos`. The
[acceptance record](artifacts/validation/ascend_910c_20261030.json) states the measured
functions and topology. This is hardware development support; production,
performance and capacity certification remain outside the claim. Optional
third-party runtimes retain their own hardware requirements.

To build a CPU or GPU environment with QSteed and optional JAX, follow the
[container guide](docker/dev/README.md).

Build a two-qubit circuit and learn its rotation angle by minimizing ⟨Z₀⟩. `fq.Module` exposes the quantum model to PyTorch; `outputs` selects what
to measure after training.

```python
import torch
import flagquantum as fq


def circuit(parameters):
    return fq.Circuit(2).ry(0, parameters[0]).cx(0, 1)


model = fq.Module(circuit, n_parameters=1, init=torch.tensor([0.25]))
training = fq.train(
    model,
    optimizer=torch.optim.Adam(model.parameters(), lr=0.05),
    objective=lambda z: z.mean(),
    steps=10,
)

trained_circuit = circuit(next(model.parameters()).detach())
measurement = fq.expectation(fq.Z(0))
result = fq.run(trained_circuit, outputs=measurement)
print(result.expectation())
```

For a complete classical–quantum model, follow the
[hybrid training example](examples/training/quick_start.py). The published wheel contains
the `flagquantum` package only, so `examples/` comes from a clone of this
repository: `git clone https://github.com/flagos-ai/FlagQuantum.git` and run the
examples from that working copy.

## Simulation backends and devices

The [agreed interface design](docs/api-changes/FQ-SIMULATION-BACKEND-DEVICE-20261209.md)
separates two choices: `backend` selects
the numerical execution implementation, and `device` selects the execution
environment. `method` selects the simulation algorithm, such as `statevector`,
`mps`, or `tensor_network`; its availability depends on the selected route.
Use `method` in options and serialized plans. The previous `mode` selector
is no longer accepted; recreate saved plans that use the old field.

> [!NOTE]
> Pass `backend` and `device` through `fq.ExecutionOptions`, not as additional
> `fq.run` keywords. Torch routes use existing device integrations. The unified
> JAX route currently admits noiseless, single-device, unbatched statevector
> execution, with CPU scalar runtime inputs and first-order gradients. Existing
> JAX expert interfaces remain available for other representations.
> The `triton`/`cuda` route uses CUDA PyTorch and upstream Triton. It can run without
> Torch-FL or FlagTree. The `triton`/`flagos` route runs complex64 matrix state evolution
> through FlagTree TLE loads, including reverse state evolution for first-order
> gradients. It supports noiseless, single-device, unbatched statevector execution
> without shots; gate-matrix construction and matrix VJPs use Torch.
> CUDA and FlagOS require their corresponding installed runtimes and hardware.
> CPU tests do not certify accelerator execution.

| `backend` | `device` | Execution route |
| --- | --- | --- |
| `torch` | `cpu` | PyTorch CPU, including eligible FlagQuantum C++ kernel optimizations |
| `torch` | `cuda` | PyTorch CUDA |
| `torch` | `flagos` | Torch-FL |
| `triton` | `cuda` | Native Triton on NVIDIA CUDA |
| `triton` | `flagos` | Triton-TLE |
| `jax` | `cpu` | JAX CPU |
| `jax` | `cuda` | JAX CUDA, with a compatible JAX installation and GPU |

### Native Triton on CUDA

With CUDA PyTorch and upstream Triton installed, select the CUDA route explicitly.
The initial scope is noiseless, single-device `complex64` statevector simulation
with batch size one, without shots. Use `cuda:1` to select another GPU.

```python
import flagquantum as fq

circuit = fq.Circuit(2, dtype="complex64").h(0).cx(0, 1)
options = fq.ExecutionOptions(
    backend="triton", device="cuda:0", method="statevector"
)
result = fq.run(circuit, options=options)
assert result.runtime["simulation_engine"] == "triton_cuda_statevector"
```

The Linux x86_64 release wheel includes precompiled statevector kernels for
NVIDIA A100-SXM4-40GB (SM80), H800 and H100 80GB HBM3 (SM90) with upstream
Triton 3.7.1. The CUDA route loads compatible kernels automatically, including
fused kernels when the planner selects them.
No local build or kernel directory setting is needed. Other devices, unsupported
schedules and source installations can still use Triton JIT. CUDA initialization
and circuit planning still contribute to the first call. For 28–31 qubits, the planner
uses separate launch timings for A100-SXM4-40GB and H800 with PyTorch
2.13.0+cu126 and Triton 3.7.1. It considers the physical bit positions and
available memory before grouping disjoint two-qubit operations. H100 does
not reuse the H800 cost model.

On H800, the CUDA route can fuse scalar controlled phases with a subsequent
one-qubit operation and combine RZZ layers with independent rotation groups
at 28–30 qubits. At 28 qubits it also compares staggered layers of adjacent
pairs against the cost of separate launches.

For 28–30 qubits initialized to zero on H800, the planner also looks for
two independent groups of up to 16 qubits each. In circuits such as
Brickwork, it can move local gates ahead of the first interaction between
groups while preserving gate order on every qubit. It evolves each group
on the CPU and combines the results on the GPU before applying the remaining
gates. Repeated runs can reuse the small vectors when the gates and their
parameters match. These optimizations are automatic with matching precompiled
kernels. Unsupported layouts use the existing schedule.

For scalar circuits on the same 28–30 qubit H800 profile, two-qubit CX,
CZ and RXX gates may connect arbitrary pairs of wires. The planner weights each
edge by gate count and searches for a split with up to 16 wires per side.
It checks the original order, a spectral ordering and clusters grown from
each wire. Nearest-neighbor chains retain a direct scan. This bounded search
can miss a useful partition.

The planner considers 128–1,200 instructions. For n qubits it first tries
a whole-circuit split with at least 3n two-qubit gates, at most 11 crossings
and at most 24 full-state operations before fusion. If the graph has no
eligible cut or there are fewer than 3n two-qubit gates, a second search
can handle dense matching layers with at least 2n two-qubit gates in total.

For these layers the planner compares partitions of the first two through
five complete matchings. It follows dependencies beyond each window to
estimate how many operations can run on compact states. The savings estimate
charges for restoring wire order and contracting the product terms. This
heuristic can reject all candidates.

Precompiled Triton kernels evolve the two factors on the GPU, expanding up
to eight crossing gates into at most 256 product terms without truncation.
A complex64 PyTorch matrix multiply sums the terms once. Subsequent gates
operate on the entangled full state. The planner combines updates on the
same pair when no intervening gate touches either wire. It can also fold
a final single-qubit gate into the last pair touching that qubit.
For long suffixes the planner looks ahead up to 16 operations and compares
disjoint four-gate groups against the original schedule using calibrated
launch costs. The SM90 precompiled four-gate kernel processes two factors
at a time and transposes the tile between pairs. A final permutation
restores logical wire order when needed. Missing kernels, insufficient
memory or reduced matrix multiplication precision retain the existing path.

For a single-GPU process on a multi-GPU host, use the scheduler's device mask
or set `CUDA_VISIBLE_DEVICES` before starting Python if you control the device
allocation. A single visible GPU is addressed as `cuda:0` inside the process.
FlagQuantum leaves the process's device visibility unchanged.

From a source checkout, run
`python -m examples.simulation.routes.triton_cuda_statevector --device cuda:0`
to verify the forward result, gradient, SGD update and serialized plan replay.
The [simulation route examples](examples/simulation/routes/README.md) cover the
other backend and device combinations.

```python
options = fq.ExecutionOptions(backend="jax", device="cpu", method="statevector")
result = fq.run(fq.Circuit(2).h(0).cx(0, 1), options=options)
assert result.statevector().shape == (1, 4)
```

The convention has three backend names (`torch`, `triton`, `jax`) and three
device names (`cpu`, `cuda`, `flagos`), with the implemented combinations above.
Unsupported new built-in combinations fail explicitly; existing vendor routes,
`pytorch` aliases and third-party backend registrations remain compatible. In particular,
`jax` with `flagos` requires a separately implemented and validated JAX device
integration before it can be added.

FlagQuantum's C++ CPU extension remains part of the `torch`/`cpu` route, rather
than a separate `cpp` backend. It uses PyTorch tensors and the PyTorch gradient
integration. Eligible operations use validated C++ kernels; other operations
use general PyTorch CPU operators. Internal diagnostic and disable controls
allow developers to inspect and compare the implementations.

`flagos` is the logical device entry for the FlagOS integration; device adaptation
resolves the actual hardware and runtime. The `triton`/`flagos` route specifically
means a TLE implementation. Compiling ordinary Triton source with FlagTree alone
does not establish TLE execution.

The FlagOS adapter activates Torch-FL and preserves the requested device index.
TLE admission queries the active FlagTree compiler target and checks its `load`
primitive; it never maps every FlagOS device to CUDA. Missing vendor support
raises a capability error before execution. Runtime evidence records the compiler
distribution and target. JAX evidence records its platform and device ID.
See [hardware route acceptance](tests/gpu/SIMULATION_ROUTES.md) for dedicated
lanes covering forward execution, gradients, optimizer updates and plan replay.
TLE/FlagTree completion follows the [implementation handoff](docs/development/TLE_FLAGTREE_HANDOFF.md),
which maps the existing code boundaries, remaining device work and acceptance
criteria. The TLE route remains experimental pending real hardware validation.
See [route scope and maintenance](docs/development/SIMULATION_ROUTE_MAINTENANCE.md)
for the verification baseline, ownership and contributor checks.

JAX remains an optional numerical backend behind the shared circuit and model
interfaces. Existing PyTorch/JAX data and gradient bridges allow supported JAX
workloads to participate in PyTorch training. Each route must declare its
supported simulation methods, operations, precision, and gradient capabilities.
An explicit route request must report missing capabilities; switching to another
route requires explicit permission through execution policy and must be recorded.

## Same circuit. Different execution targets.

The experimental adapters can evaluate the same observable on a
[Jiuding QuantumAI Cloud](https://cloud.flagquantum.com) GPU workspace or Quafu
quantum hardware. Configure the
[Jiuding QuantumAI Cloud workspace and credentials](docs/guides/JIUDING.md) or
the [Quafu token](docs/guides/QUAFU_BACKEND.md) before running the corresponding
call.

```python
# Managed GPU simulation on Jiuding QuantumAI Cloud
jiuding_result = fq.run(
    trained_circuit, target="jiuding:gpu", outputs=measurement,
)

# Quantum hardware: service compilation and estimation from measured shots
quafu_result = fq.run(
    trained_circuit, target="quafu:Baihua",
    outputs=measurement, shots=1024,
)
```

The Jiuding QuantumAI Cloud call above needs `JIUDING_WORKSPACE` set to the
running workspace name when it is invoked from outside that workspace; inside
the workspace the name is discovered automatically. See
[repeated low-latency workspace execution](docs/guides/JIUDING.md#repeated-low-latency-workspace-execution).

Direct Quafu submission is available in the 0.3 release line. Install
`flagquantum==0.3.0` for this path. With the older 0.2.0 release, use the
documented local QSteed compilation path instead: pass `compiler="qsteed"` after installing the
separate
[FlagQuantum Compiler QSteed](https://github.com/FlagQuantum/FlagQuantum-Compiler-QSteed)
plugin, as described in
[optional local compiler plugin](docs/guides/QUAFU_BACKEND.md#optional-local-compiler-plugin).
The `quafu` extra does not install that plugin.

Jiuding QuantumAI Cloud computes a simulated expectation; Quafu estimates it
from hardware measurements. The training example runs on your local machine;
these calls evaluate the trained circuit remotely. Live provider access is
required and is not certified by the local or A800 checks.

## Go further

**Connect simulation with device observations.** Use [QPU digital twins](flagquantum/twin/README.md)
to compare calibration-based model predictions with measured counts. See the
experiment guide for task binding and the scope of hardware validation.

**Toward fault-tolerant quantum computing.** Start with a local
[QEC memory experiment](flagquantum/qec/README.md) connecting syndrome extraction,
decoding, and correction. Logical operations and hardware feedback are longer-term
research goals.

**Build and inspect register algorithms.** Browse the
[register component library](docs/reference/registers/index.rst) for arithmetic,
lookup and phase operations composed through `circuit.append(op)`. The
[resource model guide](docs/development/COMPONENT_RESOURCE_MODEL.md) distinguishes
analytical estimates from instructions emitted by an executable decomposition.

[Quantum AI tutorials](examples/single_machine_quantum_ai/README.md) ·
[Distributed statevector](examples/distributed_statevector_topologies/README.md) ·
[Distributed MPS](examples/distributed_mps/README.md) ·
[ARCHITECTURE.md](ARCHITECTURE.md)

## Documentation and Wiki

Start with the [Wiki home](https://github.com/flagos-ai/FlagQuantum/wiki) or browse the
[Wiki Directory](https://github.com/flagos-ai/FlagQuantum/wiki/Wiki-Directory) for the
full learning path. Find a guide by topic:

| Topic | Wiki guides |
| --- | --- |
| Get started and understand the basics | [Installation and Compatibility](https://github.com/flagos-ai/FlagQuantum/wiki/Installation-and-Compatibility) · [Quick Start](https://github.com/flagos-ai/FlagQuantum/wiki/Quick-Start) · [Core Concepts](https://github.com/flagos-ai/FlagQuantum/wiki/Core-Concepts) · [Qubit Ordering and Result Conventions](https://github.com/flagos-ai/FlagQuantum/wiki/Qubit-Ordering-and-Result-Conventions) |
| Build circuits and train models | [Building and Simulating Circuits](https://github.com/flagos-ai/FlagQuantum/wiki/Building-and-Simulating-Circuits) · [Training Parameterized Circuits](https://github.com/flagos-ai/FlagQuantum/wiki/Training-Parameterized-Circuits) · [Hybrid Classical-Quantum Models](https://github.com/flagos-ai/FlagQuantum/wiki/Hybrid-Classical-Quantum-Models) |
| Choose simulation and compute resources | [Choosing a Simulation Method](https://github.com/flagos-ai/FlagQuantum/wiki/Choosing-a-Simulation-Method) · [Accelerator Setup](https://github.com/flagos-ai/FlagQuantum/wiki/Accelerator-Setup) · [Distributed Simulation and Training](https://github.com/flagos-ai/FlagQuantum/wiki/Distributed-Simulation-and-Training) |
| Compile circuits and model noise | [Circuit Compilation and Interoperability](https://github.com/flagos-ai/FlagQuantum/wiki/Circuit-Compilation-and-Interoperability) · [Noise and Open-System Simulation](https://github.com/flagos-ai/FlagQuantum/wiki/Noise-and-Open-System-Simulation) |
| Explore QEC, cloud execution, and device models | [Quantum Error Correction Experiments](https://github.com/flagos-ai/FlagQuantum/wiki/Quantum-Error-Correction-Experiments) · [Cloud and Quantum Hardware Execution](https://github.com/flagos-ai/FlagQuantum/wiki/Cloud-and-Quantum-Hardware-Execution) · [QPU Digital Twins](https://github.com/flagos-ai/FlagQuantum/wiki/QPU-Digital-Twins) |
| Reproduce results, troubleshoot, and contribute | [Reproducibility and Benchmarks](https://github.com/flagos-ai/FlagQuantum/wiki/Reproducibility-and-Benchmarks) · [Troubleshooting and FAQ](https://github.com/flagos-ai/FlagQuantum/wiki/Troubleshooting-and-FAQ) · [Development and Contribution Guide](https://github.com/flagos-ai/FlagQuantum/wiki/Development-and-Contribution-Guide) · [Documentation Guide](https://github.com/flagos-ai/FlagQuantum/wiki/Documentation-Guide) |

The Wiki guides currently target **FlagQuantum 0.3.1** and state their verification
scope. For versioned API contracts, executable examples, and support boundaries,
use the [repository documentation](docs/README.md), [examples](examples/README.md),
and [capability catalog](docs/generated/CAPABILITIES.md) matching your installed
release; `main` can describe newer development.

## Citing FlagQuantum

If you use FlagQuantum in work you publish, cite the software through
[`CITATION.cff`](CITATION.cff). GitHub renders it under **Cite this
repository** in APA and BibTeX, and `cffconvert` produces other formats from
the same file, so a citation does not have to be assembled by hand.

Cite the version you ran rather than `main`: a result is reproducible against
the release it was measured on. The file records 0.3.1; adjust the version and
date if you ran an earlier release.

When using adapted algorithm components, also cite the relevant
[upstream software and papers](docs/reference/UPSTREAM_SOFTWARE.md).
Source attribution is retained in [NOTICE](NOTICE) and the adapted modules.

<!-- BEGIN GENERATED CAPABILITY_SUMMARY -->
Support varies by execution path. See the [capability catalog](docs/generated/CAPABILITIES.md) for maturity and limitations.
<!-- END GENERATED CAPABILITY_SUMMARY -->

<!-- BEGIN GENERATED PERFORMANCE_CLAIMS -->
[Benchmarks and validated results](docs/generated/CAPABILITIES.md#validated-public-performance-claims)
<!-- END GENERATED PERFORMANCE_CLAIMS -->

---

[Contributing](CONTRIBUTING.md) · [Apache License 2.0](LICENSE)
