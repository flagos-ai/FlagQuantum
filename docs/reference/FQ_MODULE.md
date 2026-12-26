# `fq.Module` And `ExecutionResult`

`fq.Module` is the stable PyTorch-native owner of quantum parameters, circuit
construction, observable selection, runtime policy, and precision. Provider or
deployment binding belongs to an application model or `flagquantum.deployment`,
not to the quantum layer.
Its `forward()` method returns a tensor, so optimizers and ordinary PyTorch
training loops work without adapters. `execute()` returns `fq.ExecutionResult`
with stable value, state, samples, plan, accuracy, metrics, provenance, runtime,
and compatibility fields.

`fq.Module` owns one end-to-end precision choice. Its `PrecisionPolicy`
determines the real parameter dtype and the complex circuit/execution dtype;
circuit builders that omit `dtype` inherit that choice. An explicit
`ExecutionOptions.precision` or circuit dtype must agree with it, otherwise the
module fails before execution instead of silently casting. Software-expanded
precision such as Double-Single is a backend representation of the requested
logical precision, not a second user-facing module precision.

```python
import flagquantum as fq
import torch

def circuit(parameters, inputs=None):
    program = fq.Circuit(2, device=parameters.device)
    return program.ry(0, parameters[0]).cx(0, 1).ry(1, parameters[1])

model = fq.Module(circuit, 2, policy=fq.RuntimePolicy(observable_qubits=(1,)))
optimizer = torch.optim.Adam(model.parameters())
loss = model().sum()
loss.backward()
optimizer.step()
result = model.execute()
```

Request several per-qubit Z features in one execution by selecting multiple
observable qubits. The result keeps the observable axis instead of reducing it:

```python
features = fq.Module(
    circuit,
    2,
    policy=fq.RuntimePolicy(observable="z", observable_qubits=(0, 1)),
)()
assert features.shape == (1, 2)
```

The leading dimension is the circuit batch dimension, so unbatched circuits
return `(1, observable_count)` and batched circuits return
`(batch_size, observable_count)`. Use
`observable="z_sum"` when the observable axis should be summed. Vector-valued Z
execution is supported by the local PyTorch statevector, MPS, and
tensor-network fast paths. JAX and distributed statevector execution remain
single-observable and fail closed when fallback is disabled.

`forward()` uses a tensor-only local training path: it reuses the compiled
circuit builder and skips `ExecutionResult`, IR snapshot, topology hash,
provenance, and runtime-summary construction. Call `execute()` whenever those
audit fields are required.

`fq.jvp(program, parameters, tangents)` and
`torch.autograd.forward_ad.dual_level()` work through the ordinary Module call
for the PyTorch statevector, MPS, and tensor-network representations:

```python
parameters = model.parameters_tensor.detach()
tangent = torch.tensor([1.0, 0.0], dtype=parameters.dtype)
value, product = fq.jvp(
    lambda theta: model(parameters=theta), parameters, tangent
)
```

```python
from torch.autograd import forward_ad

with forward_ad.dual_level():
    dual = forward_ad.make_dual(parameters, tangent)
    value, product = forward_ad.unpack_dual(model(parameters=dual))
```

`fq.jvp` returns the `(value, product)` pair like `torch.func.jvp` and
`jax.jvp`. A builder first captured inside a `torch.func` transform is evaluated
directly for that call and compiled on the next ordinary call; the cached
builder program therefore keeps propagating dual tangents afterwards.

`torch.func.jvp` works on the PyTorch routes too. When a functorch transform is
active, the CUDA statevector single-qubit and CX-sequence fast paths skip their
Triton kernels and use generic Torch operations; `torch.func.jvp` was verified
for PyTorch statevector, MPS and tensor-network Modules. It remains unsupported
on the JAX and Triton backends: functorch wraps its inputs and those backends
need access to tensor storage. Use `fq.jvp` or
`torch.autograd.forward_ad.dual_level()` there.

For a `fq.Module` whose policy selects `backend="jax"`, `fq.jvp` (or
`torch.autograd.forward_ad.dual_level()`) dispatches the forward-mode request
inside the JAX kernel to `jax.jvp`. The same dispatch serves the unified
`fq.run` JAX statevector route.

The optional JAX policy uses the same ordinary Torch-shaped static builder.
No private kernel or bridge is needed:

```python
def batched_circuit(theta, x):
    return fq.Circuit(1, bsz=x.shape[0], device=theta.device).ry(
        0, theta[0].square() + theta[1] * torch.sin(x[:, 0]))

layer = fq.Module(
    batched_circuit, 2, dtype=torch.float64,
    init=torch.tensor([0.2, -0.3], dtype=torch.float64),
    policy=fq.RuntimePolicy(
        options=fq.ExecutionOptions(backend="jax")),
)
optimizer = torch.optim.Adam(layer.parameters(), lr=0.03)
for step in range(4):
    x = (torch.linspace(-0.3, 0.5, 4, dtype=torch.float64)[:, None]
         + step * 0.01).requires_grad_()
    optimizer.zero_grad(set_to_none=True)
    layer(x).square().mean().backward()
    optimizer.step()
with torch.no_grad():
    details = layer.execute(x)
print(details.runtime["builder_lowering"])
print(details.runtime["jax_kernel_build_count"])
```

With optional JAX installed, this reports canonical IR binding and one kernel
object. Lazy derivative/validation JIT variants have separate first-use costs;
the object count is not their compilation count. execute().runtime also reports
an exclusion reason when an older JAX builder route is necessary. Backend,
gradient interface, JIT and precision remain visible there. JAX is first-order;
retain the default Torch policy for higher-order derivatives. This example makes
an explicit route discoverable and does not establish a universal speed ranking
or completion of the training-performance budgets.

Under an initialized multi-rank process group, the same statevector module and
result surface automatically use the native sharded statevector runtime.
Distribution topology comes from the execution environment, not from a second
mode vocabulary. PyTorch is always the stable default. A non-PyTorch backend
request either fails explicitly or records an explicitly authorized PyTorch
compatibility fallback in the result. With `allow_backend_fallback=True`, a JAX
or Triton backend failure records `fallback_used=True`, the requested and
selected backends, and a reason; the default remains fail closed.

An opt-in `backend="auto"` request lets the Module choose among the currently
available implementations using recorded CPU and CUDA development evidence:

```python
model = fq.Module(
    circuit, 2,
    policy=fq.RuntimePolicy(
        options=fq.ExecutionOptions(backend="auto"),
    ),
)
```

CPU evidence covers complex128 statevector workloads and considers PyTorch and
JAX. CUDA evidence covers `statevector`, `mps`, `density_matrix` and
`tensor_network` workloads in complex64 and complex128. The recorded costs
include PyTorch and JAX for every method, plus Triton for the new method
artifacts; the original complex128 statevector artifact has no Triton cost.
A request without matching evidence stays on PyTorch. `execute()` reports the decision in
`runtime["execution_selection"]` with its reason, exclusions, expected call
count and evidence identifier. `fq.train` supplies its step count as one fixed
horizon; standalone calls may re-check the decision when the observed call
count reaches the recorded break-even. Explicit backends remain authoritative
and the default policy is still PyTorch. The A800 development artifacts are
[`module_auto_selection_cuda_c64_20261226`](../../artifacts/validation/module_auto_selection_cuda_c64_20261226/README.md)
and
[`module_auto_selection_cuda_c128_20261226`](../../artifacts/validation/module_auto_selection_cuda_c128_20261226/README.md).

An explicit `backend="triton"` request executes through the unified Triton
Runtime route. On CUDA it serves noiseless batch-one statevector, MPS,
density_matrix and tensor-network methods; on FlagOS/TLE only statevector is
admitted. It serves `z`, `z_sum` and `hamiltonian` observables. On CUDA,
statevector, MPS, density_matrix and tensor-network accept both complex64 and
complex128; the FlagOS/TLE statevector route remains complex64. Triton
admission still requires world size one and declared batch one, and rejects
noise, shots and external states. On CPU, `backend="auto"` selects only PyTorch
or JAX. On CUDA complex64 statevector requests with matching evidence, Triton
is also a candidate. The method-aware evidence lookup now covers all four
auto-eligible execution methods, with a contract test requiring both precisions
to have 50 rows per method; a future `ExecutionOptions` method fails that test
until matching CUDA evidence is recorded. On the A800 suite the smallest
`density_matrix` case reaches the Triton break-even, while the MPS,
tensor-network and statevector cases select JAX only at their recorded
break-even; a shape without evidence stays on PyTorch.

The simulation representation can also be left to the shared planner:

```python
model = fq.Module(
    circuit, 2,
    policy=fq.RuntimePolicy(
        options=fq.ExecutionOptions(
            method="auto",
            memory_limit_bytes=8192,
        ),
    ),
)
```

With the PyTorch backend, `method="auto"` ranks the existing statevector, MPS
and tensor-network representations using the circuit's interaction graph,
gradient demand and the declared memory limit. The chosen representation is
used for that call and recorded as usual in the result's `mode`; its complete
planner decision is in `runtime["method_selection"]`, and `compatibility`
reports `requested_method="auto"` and `selected_method`. The request policy is
restored after the call, so the Module still reports `method="auto"` afterwards.
A route that cannot satisfy the declared constraint is not replaced by a
silent approximation.

`method="density_matrix"` is served for `backend="pytorch"`, `"torch"`,
`"auto"` (which resolves to PyTorch for this method) and `"jax"` through the
unified Runtime, for `z`, `z_sum` and `hamiltonian` observables. The JAX
density-matrix route is limited to noiseless unitary circuits with batch one,
world size one and no shots or classical control; the density matrix is built
from the JAX-evolved pure state. Other JAX density-matrix requests are refused.
The `stabilizer` method is an explicit Runtime workflow for Clifford circuits
rather than a parameterized Module training representation. `backend="torch"`
is accepted as an alias of `"pytorch"`.

The `ExecutionOptions.device` field is a constraint for `fq.Module`, not an
implicit transfer instruction. When it is set to a concrete device, the module
and its inputs must already be on that device; a mismatch raises a
`CapabilityError` and names the actual tensor device. Move them explicitly with
`Module.to(...)` first. `None` and `"auto"` leave the tensor device in charge.
The same no-hidden-transfer rule applies to explicit unsupported backends and
methods.

Construct `fq.Module` directly. Legacy layer adapters are intentionally not
part of the stable API; integrations must provide a circuit builder and an
explicit runtime policy.

Module parameters and policy participate in `state_dict()` save/load. The
circuit builder remains application code and must be supplied when
reconstructing the module, matching normal PyTorch module class construction.
Application models that own deployment binding must include it in their own
extra-state contract.

`copy.deepcopy(module)` follows the standard PyTorch state protocol: transient
compiler, JAX and training caches are reset in the copied state while
parameters, policy and Hamiltonian are copied independently. The copy can
execute and backpropagate without sharing any parameter storage with the
original. After copying, execute the copy once before `save_checkpoint`, as with
a freshly constructed Module, so its captured builder source is rebuilt.

Named parameter groups remove positional-index bookkeeping for larger circuits:

```python
def named_circuit(parameters):
    return (fq.Circuit(2)
            .ry(0, parameters["encoder"][0])
            .rx(1, parameters["readout"]))

model = fq.Module(
    named_circuit,
    parameters={"encoder": (4,), "readout": ()},
    init={"encoder": "uniform", "readout": 0.1},
    seed=42,
)
```

`init="uniform"` samples angles from `[0, 2π)`, while `init="normal"`
samples from a zero-mean normal distribution with standard deviation `0.01`.
Both work for flat and named parameters; `seed` uses a module-local generator
and does not reset PyTorch's global random state.

A symbolic circuit can be used directly. Its `fq.Parameter` names are inferred,
registered as scalar PyTorch parameters, and bound automatically on execution:

```python
theta = fq.Parameter("theta")
template = fq.Circuit(1).ry(0, theta)
model = fq.Module(template, init={"theta": 0.2})
```

Gate requirements are discoverable without reading implementation code:

```python
from flagquantum.core.operators.schema import gate_info

info = gate_info("u3")
print(info.n_qubits)         # 1
print(info.parameters)       # ("theta", "phi", "lbd")
print(info.parameter_shapes) # each parameter is scalar: ()
```

An operator that is not built in is declared once, in a value that is readable
and never mutates the built-in table, and it still runs as the matrix it carries.
The declaration also installs the spelling, so the call site reads like a
built-in gate and accepts the qubit names the declaration chose:

```python
import torch
import flagquantum as fq
from flagquantum.core.operator_schema import OPERATOR_SCHEMAS
from flagquantum.compiler.construction.operator_registration import register_operator

register_operator(
    "cphase_quarter", arity=2, adjoint="self_inverse",
    qubit_convention=("control", "target"),
)
print("cphase_quarter" in OPERATOR_SCHEMAS)   # False

matrix = torch.diag(torch.tensor([1, 1, 1, 1j], dtype=torch.complex128))
circuit = fq.Circuit(2).h(0).h(1).cphase_quarter(control=0, target=1, matrix=matrix)
print([round(float(abs(value)), 4) for value in circuit.state().reshape(-1)])
# [0.5, 0.5, 0.5, 0.5]
```

The registration is a declaration, not a new opcode in the IR: the matrix is what
makes the instruction valid, and a backend still refuses the operator by name
until a capability is declared for it. `flagquantum/core/operators/README.md` states
both contracts and the test that pins each.

`fq.train()` is silent by default. Set one positive interval to enable concise
terminal progress without a redundant `verbose` flag:

```python
result = fq.train(
    model,
    optimizer=optimizer,
    objective=lambda value: value.mean(),
    steps=100,
    log_interval=10,
    callback=lambda step, loss, execution: record(step, loss),
)
```

The first and last steps are always printed when logging is enabled. The
callback runs after every optimizer step and is independent of `log_interval`.
The silent default keeps the loss history on the execution device and transfers
it once after training. Logging and callbacks materialize the reported loss on
the host, so leave both disabled on synchronization-sensitive fast paths.
