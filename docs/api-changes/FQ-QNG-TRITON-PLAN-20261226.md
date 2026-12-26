# An opt-in CUDA-graph Triton QNG plan

On 2026-12-26 the owner asked to productize the fused Triton QNG forward-tangent
path. This adds a stateful opt-in plan in
`flagquantum.algorithms.optimization`; it is re-exported by
`flagquantum.algorithms` but is not a root `fq.*` export. The existing
`quantum_natural_gradient` function remains the default/Eager API.

## Contract

```python
from flagquantum.algorithms.optimization import QNG

plan = QNG(
    circuit_builder,
    parameters,
    damping=1e-3,
    block_size=None,
    use_cuda_graph=True,
)
metric = plan.metric(parameters)
result = plan.direction(parameters, gradient)
```

- `parameters` fixes the construction shape and the CUDA device; later calls
  must keep that shape/device.
- The pure-state gate plan is derived at construction by autograd-tracing gate
  angles. Each parameterized gate angle must depend affinely on exactly one
  parameter; all parameters must occur in at least one gate. Static circuit
  structure is checked at a second parameter point.
- Supported rotations are `rx/ry/rz/rxx/ryy/rzz`; static gates are
  `h/x/z/cx` plus fixed-angle rotations. Other structures fail closed with a
  `CapabilityError`; there is no silent fallback.
- The statevector route supports complex64 and complex128 circuits and
  requires CUDA plus the optional Triton package. It does not accept density
  matrices, MPS, tensor networks, batches, noise, or shots.
- `metric` returns the Fubini-Study metric, reshaped `(*parameters.shape, *parameters.shape)`;
  `direction` returns the existing `QuantumNaturalGradientResult` and solves
  `(metric + damping I) direction = gradient`.
- `QNGOptimizer(qng, lr=0.03)` is the optimizer-level wrapper. Its
  `step(objective, parameters)` / `step_and_cost(objective, parameters)` /
  `minimize(objective, parameters, steps=...)` differentiate the objective,
  call `qng.direction`, and return ``parameters - lr * direction``. The
  prepared QNG object is the only state; there is no second metric
  implementation.
- `optimize_hybrid(..., qng_plan=qng)` and `run_hybrid_vqe(..., qng_plan=qng)`
  accept a prepared plan for `OptimizationStage(method="qng")`. The plan path
  reuses `QNG.metric`; it is currently limited to one parameter group and the
  stage `block_size` must match the plan. Without `qng_plan`, the existing
  `state_function` Jacobian path is unchanged.
- With `use_cuda_graph=True` the first call warms/compiles, the second call
  captures a per-plan CUDA graph, and later calls copy current parameters into
  the static capture buffer and replay. `use_cuda_graph=False` is the eager
  control. Capture failures propagate rather than silently substituting.
- Graph buffers are per plan and per fixed shape/device. A caller that changes
  circuit structure, parameter shape, device, or stream should construct a new
  plan. This is an explicit opt-in runtime primitive, not an automatic
  `backend="auto"` route.

## Implementation

`flagquantum/algorithms/optimization/qng_triton.py` contains the plan and
automatic gate-plan derivation. The fused Triton kernels are in
`flagquantum/simulation/kernels/triton/statevector/_qng_forward_tangent.py`
(complex64 parameter/static fused kernels; complex128 uses the stable
batched-matrix path inside this first productization). The benchmark harness
`benchmarks/qng_batched_triton.py` remains the reference measurement driver.

## Evidence

`tests/unit/test_quantum_natural_gradient_triton.py` checks automatic gate-plan
derivation, rejection of nonlinear/unused parameter maps, metric parity against
`flagquantum.gradients.metric_tensor`, CUDA-graph capture and replay with changed
parameters, the damped solve, and QNGOptimizer objective-driven stepping. The
CUDA tests are skipped without CUDA and Triton; on the A800 they passed.

The fair-baseline comparison is recorded in
`artifacts/validation/qng_jax_fulljit_fair_cuda_20261226/README.md`: with a
fully jitted JAX metric the fused Triton plan without graph was slower, while
the CUDA-graph cached steady metric was faster. That evidence is a development
comparison, not a framework ranking or a production performance guarantee.
