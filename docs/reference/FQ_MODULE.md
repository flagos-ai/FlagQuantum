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
        execution_options=fq.ExecutionOptions(backend="jax")),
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
compatibility fallback in the result.

Construct `fq.Module` directly. Legacy layer adapters are intentionally not
part of the stable API; integrations must provide a circuit builder and an
explicit runtime policy.

Module parameters and policy participate in `state_dict()` save/load. The
circuit builder remains application code and must be supplied when
reconstructing the module, matching normal PyTorch module class construction.
Application models that own deployment binding must include it in their own
extra-state contract.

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
