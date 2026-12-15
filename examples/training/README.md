# Training examples

These source examples demonstrate supported FlagQuantum workflows. They are not
production implementation modules and are not included as a public import API.
Run them from the repository root with the documented environment and optional
dependencies required by each example. Remote or hardware examples require
their stated credentials and resources; local tests do not submit paid jobs.

| Example | Module command |
| --- | --- |
| [ascend_910c_training.py](ascend_910c_training.py) | `python -m examples.training.ascend_910c_training` |
| [benchmark_static_program.py](benchmark_static_program.py) | `python -m examples.training.benchmark_static_program` |
| [hybrid_jax_torch_training.py](hybrid_jax_torch_training.py) | `python -m examples.training.hybrid_jax_torch_training` |
| [hybrid_model_acceptance.py](hybrid_model_acceptance.py) | `python -m examples.training.hybrid_model_acceptance` |
| [quantum_transformer.py](quantum_transformer.py) | `python -m examples.training.quantum_transformer` |
| [quick_start.py](quick_start.py) | `python -m examples.training.quick_start` |
| [save_experiment.py](save_experiment.py) | `python -m examples.training.save_experiment` |
| [sharded_twin_routing.py](sharded_twin_routing.py) | `python -m torch.distributed.run --nnodes=1 --nproc-per-node=2 --master-addr=127.0.0.1 --master-port=29648 -m examples.training.sharded_twin_routing` |
| [train_boson_coupling.py](train_boson_coupling.py) | `python -m examples.training.train_boson_coupling` |
| [train_parameterized_circuit_then_deploy.py](train_parameterized_circuit_then_deploy.py) | `python -m examples.training.train_parameterized_circuit_then_deploy` |
| [train_piecewise_drive.py](train_piecewise_drive.py) | `python -m examples.training.train_piecewise_drive` |
| [train_rydberg_controls.py](train_rydberg_controls.py) | `python -m examples.training.train_rydberg_controls` |
| [unified_runtime.py](unified_runtime.py) ([guide](UNIFIED_RUNTIME.md)) | `python -m examples.training.unified_runtime` |
| [vqe_switch_sv_mps_tn.py](vqe_switch_sv_mps_tn.py) | `python -m examples.training.vqe_switch_sv_mps_tn` |

For a change, keep the example on public FlagQuantum entry points and run its
existing integration test. Preserve the original numerical and gradient checks.

## Verify a trained circuit before local deployment

From a checkout with PyTorch and FlagQuantum's dependencies installed, run:

```bash
PYTHONPATH=.:tools/validation/src python -m examples.training.train_parameterized_circuit_then_deploy
```

This two-qubit CPU example uses one observable for VQE, exact replay and
sampled energy estimation. Before sampling, it checks the bound energy against
the final training energy and compares the compiled state with the bound
state up to global phase. It executes the deployment package's gates with
statevector, MPS, tensor-network and density-matrix simulation. A mode change,
fallback or energy mismatch stops the workflow.

Expect fidelity near 1 and four energies near -1.2 (absolute tolerance 1e-6).
The in-memory provider then samples 1,024 shots. Its estimate can fluctuate.
The checks cover the prepared state with unchanged wire order on this small
CPU example. They do not certify arbitrary layouts, QASM round trips or a
physical device. Full-state comparisons grow exponentially with qubit count.

### Reuse the SDK workflow

See [the runnable notebook](verified_vqe.ipynb) for training and offline Twin prediction.
Use the source checkout containing this module. No provider account is required.

```python
import flagquantum as fq
from flagquantum.experimental.workflows import Workflow

circuit = fq.Circuit(2).ry(0, fq.Parameter("theta")).cx(0, 1)
result = Workflow(circuit, fq.Z(0)).run(initial={"theta": 0.25}, steps=100)
print(result.energy, result.fidelity)
for method, replay in result.verification.items():
    print(method, replay.expectation(), replay.plan.method)
```

The workflow trains named parameters with Adam through `run_vqe`. Supply every
parameter by name. A circuit with no symbolic parameters skips training and
returns `training=None`. Inspect `result.training.history` for pre-update losses
and `result.energy` for the bound final energy. Pass `methods=("mps",)` for one
compiled replay. The reference still requires a full statevector. The local
guard allows up to 10 qubits with a density matrix or Twin, otherwise 20.
Only single, zero-initialized CPU circuits are accepted. These limits bound
the checks in this workflow and do not describe simulator capacity.

Pass a `CloudBackendProfile` as `backend` to select the compilation topology.
The optional `twin` must match the provider, backend name and ordered physical
qubits 0 through n-1. Its frozen calibration is used for a separate prediction
of the compiled gates. By default it does not choose the route or update the calibration.
The package in `result.package` is ready for separate inspection. The SDK
workflow never submits it. The shot count is recorded for subsequent sampling.

### Select a route using a frozen Twin

Call `workflow.run(backend=device, twin=twin, twin_routing=True)` with an
explicit circuit-width coupling map and an identity-mapped Twin. The notebook
compares two calibrations on the same line of three qubits. Training runs once.
The compiler tries `restore_after_each_gate`, `persistent_layout` and `sabre`,
restoring logical order. The workflow translates SWAP and CX into H and CZ,
checks the target basis and calibrated durations, and verifies each package.
If any route cannot be compiled, verified or predicted, the request fails.
No default strategy silently replaces the comparison.

The winner minimizes the Twin's predicted total variation from the ideal
computational-basis distribution. Exact ties prefer fewer exported gates,
then the order above. This does not optimize arbitrary observables or estimate
hardware fidelity. Ranking uses CPU complex128 simulation, including a
task-local precision override during prediction. The supplied noise model is
unchanged. Invalid probability normalization stops the comparison.

Inspect `result.route_scores` in ascending order, `result.selected_route`
and `result.prediction`. The selected artifact digest matches
`result.package.metadata["deployment_artifact_sha256"]`. The routing plan
counts operations before CZ expansion. Each score counts exported gates.
A provider may recompile a submitted circuit, so these are offline predictions
for the returned package only.

## Train on two ranks and select one deployment package

Run the following from the checkout on a host with Gloo available. On macOS,
set `GLOO_SOCKET_IFNAME=lo0` for a single-host loopback test if necessary.
Choose another free local port if 29648 is in use.

```bash
python -m torch.distributed.run --nnodes=1 --nproc-per-node=2 --master-addr=127.0.0.1 --master-port=29648 \
  -m examples.training.sharded_twin_routing --device cpu
```

The three-qubit example uses two independent named rotations and measures
Z on qubit 2. Each rank holds four complex64 amplitudes. After four Adam
updates both ranks report identical angle values. The last loss precedes the
final update, so the trainer evaluates the updated parameters on the shards
once more. Only rank zero verifies the final energy, ranks the three routes
and obtains the package. The calibration is synthetic. No QPU task is sent.

Use `--device flagos` only in a configured Torch-FL environment with one
visible device per local rank and a working FlagOS process group. CUDA uses
`--device cuda` and NCCL. The training device comes from the distributed
context. The CPU template, local verification and Twin prediction stay on
CPU. A Gloo test does not qualify accelerator execution or demonstrate scaling.

```python
from examples.training.sharded_twin_routing import training_workflow, synthetic_twin
from flagquantum.compiler import CouplingMap
from flagquantum.compute.remote.package import CloudBackendProfile
from flagquantum.experimental.workflows import init_torch_distributed, destroy_torch_distributed

job = training_workflow()
ctx = init_torch_distributed(device="cpu", timeout_seconds=60)
try:
    fit = job.train_sharded(ctx, initial={"theta": 0.4, "phi": 0.2}, steps=4, lr=0.1)
finally:
    destroy_torch_distributed()

if ctx.rank == 0:
    target = CloudBackendProfile(
        provider="quafu", name="fixture", n_qubits=3, coupling_map=CouplingMap.line(3)
    )
    result = job.run(fit=fit, backend=target, twin=synthetic_twin(), twin_routing=True)
    print(result.selected_route, result.package.qasm)
```

Use a live default group with at least two ranks and the same template,
initial values and training options everywhere. This path accepts direct
scalar parameters, a single unit-weight Z term, and one zero-initialized
statevector. It checks the circuit hash and observable before rebinding.
`fit.report` records the trainer's local shard size and communication counts.
Those counters exclude workflow checks and the final energy evaluation.

Training is separate from full-state verification. Above the local limits
(10 qubits with Twin or density replay, 20 otherwise), use
`fit.bind(job.circuit, job.observable)` to recover the bound circuit for
separate compilation. This does not verify or rank large circuits.
