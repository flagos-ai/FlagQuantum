# TLE and FlagTree implementation handoff

## Scope and status

The public route is `ExecutionOptions(backend="triton", device="flagos")`.
On 2026-12-09 the user assigned subsequent TLE/FlagTree completion to colleagues
and requested that this PR prepare the integration locations. The current
executor and generic matrix kernel are an experimental starting implementation.
Their presence does not certify compilation, device interoperability or
correctness on a particular accelerator. Hardware completion belongs to the
handoff below. Torch and JAX keep their existing routes.

Use the current boundaries and callable signatures. Add a new abstraction only
when a concrete implementation requires it. No extra backend name, public
provider option or vendor-specific simulator directory is needed.

## Implementation locations

All paths below are relative to the repository root.

| Responsibility | Existing location | Work for the receiving owner |
| --- | --- | --- |
| Public selection and options precedence | `flagquantum/runtime/options_resolver.py`, `flagquantum/runtime/backend_registry.py` | Keep the existing backend/device fields and compatibility aliases; do not expose FlagTree as a fourth backend. |
| Workload admission | `flagquantum/runtime/simulation_routes.py` | Keep supported precision, modes, operations and gradients aligned with hardware-proven kernels; reject unsupported workloads before execution when knowable. |
| Plan execution and result evidence | `flagquantum/runtime/plan_execution.py` | Preserve plan replay, requested device and actual engine/provider evidence. Keep lifecycle and result assembly here. |
| IR-to-matrix execution adapter | `flagquantum/runtime/executors/statevector/triton_local.py` | Keep `execute_local_triton(program, *, device, precision)` as the entry used by Runtime. Delegate numerical work to Simulation. |
| State evolution and autograd | `flagquantum/simulation/statevector/triton_program.py` | Complete and verify the first-order state/matrix VJP boundary. State application and its adjoint must execute TLE; matrix construction and matrix VJP currently use Torch. |
| Shared matrix kernel and TLE load | `flagquantum/simulation/kernels/triton/statevector/program.py` and `flagquantum/simulation/kernels/triton/extensions/tle/statevector/program.py` | Compile and validate `launch_matrix(state, matrix, qubits)` per target. Preserve wire order, complex arithmetic, device ownership and output shape. Optimize here after correctness. |
| FlagTree provenance and primitive checks | `flagquantum/simulation/kernels/flagtree.py`, `flagquantum/simulation/kernels/provenance.py` | Verify FlagTree owns the Triton namespace, discover the actual target and check required TLE primitives. Keep compiler naming aliases at this boundary. |
| Hardware activation and vendor adaptation | `flagquantum/compute/local/flagos.py`, `flagquantum/compute/local/registry.py` | Resolve Torch-FL devices and indices, streams and vendor interoperability. Add required vendor forwarding here, preserving the public FlagOS request. |
| Existing specialized TLE kernels | `flagquantum/simulation/kernels/triton/extensions/tle/statevector/gates.py`, `adjoint.py`, `transport.py` | Reuse proven kernels where applicable. Their existing CUDA/sharded contracts do not automatically establish unified FlagOS support. |
| Kernel eligibility and dispatch | `flagquantum/simulation/kernels/catalog/`, `flagquantum/simulation/kernels/dispatch.py` | Use the existing catalog/dispatch when integrating specialized kernels; do not create a parallel registry. |

Runtime activates the platform before asking Simulation for TLE capability.
Simulation must not import Compute or Runtime. Concrete device activation and
vendor forwarding belong to Compute; compiler provenance and numerical kernel
eligibility belong to Simulation.

## Internal numerical contract

The current matrix entry consumes contiguous complex64 state storage shaped
`[1, 2**n]`, a complex64 `[2**k, 2**k]` gate matrix on the same device, and an
ordered tuple of gate wires. Wire 0 is the most significant basis bit. A tuple
such as `(2, 0)` must preserve that order; it cannot be sorted. The entry returns
a new state with the same shape, precision and device, without mutating inputs.
The adjoint state application uses the conjugate transpose of the same matrix.

Current scope is one device, batch size 1, static unitary gates, complex64, no
noise, shots or external initial states. Higher-order derivatives are not
supported. Named angle inputs are CPU scalar tensors and must retain gradients
through matrix construction and device transfer. Expanding these boundaries
requires numerical tests and matching admission changes in the same change.

## Hardware completion checklist

1. Establish a reproducible environment for each concrete vendor: Torch-FL,
   vendor runtime, FlagTree wheel/version and supported TLE primitives. Check
   that the selected `flagos:N` tensor can be passed to the active compiler.
   `flagos` must never be globally rewritten to `cuda`.
2. Verify the active driver matches the selected device, including current
   device contexts, nondefault streams and index 1 on a multi-device host.
   Check whether the target needs additional pointer or stream adaptation;
   primitive availability alone does not prove tensor interoperability.
3. Compile the generic kernel and check async load semantics, masking for
   states smaller than a block, ordered/nonadjacent wires, 1/2/3-qubit gates,
   complex phases and adjoints. Resolve compiler differences inside the kernel
   or compiler boundary. Do not replace TLE state evolution with Torch.
4. Run numerical and training conformance, then the required hardware lane.
   Verify actual result device, gradients, optimizer updates, empty programs
   and serialized replay. Add coverage for each vendor-specific correction.
5. Record the concrete target and package versions with complete test output.
   Update admission, capability limitations and documentation together. Only
   mark a vendor supported after its real lane passes. Performance tuning and
   performance claims require separate measurements.

The existing `compiler_target` result value is the normalized TLE registry
target (for example, NVIDIA is `nvidia` after the compiler's `cuda` alias).
It is not a complete physical device identity. Preserve actual device evidence
and record vendor/runtime versions in the lane report.

## Tests and acceptance

| Test location | Evidence provided |
| --- | --- |
| `tests/unit/test_tle_matrix_program.py` | CPU replacement of the launch boundary; complex state/matrix VJPs and multiple parameter gradients. Does not prove the GPU kernel. |
| `tests/unit/test_flagtree_tle_provider.py` | Provenance rejection, compiler alias handling, concrete target forwarding and index preservation with substitutes. |
| `tests/api_contract/test_simulation_routes.py` | Public route validation, CPU routes, training and replay; unavailable TLE fails explicitly. |
| `tests/gpu/test_simulation_routes.py` | Actual accelerator route execution, gradients, SGD, replay and empty programs. No substituted executor. |
| `tests/gpu/test_flagtree_tle_statevector.py`, `test_flagtree_tle_adjoint.py`, `test_flagtree_tle_transport.py` | Existing specialized kernel contracts; run applicable tests when reusing these kernels. |

Use [the hardware acceptance commands](../../tests/gpu/SIMULATION_ROUTES.md).
The unified TLE lane is separate from the existing NVIDIA compiler-substitution
lane in `tests/gpu/flagtree/`: stock CUDA tensor tests alone cannot prove the
public `triton` plus `flagos` route. Explicit lane selection must fail when
dependencies or hardware are missing. Skips and CPU substitutes cannot be
reported as hardware passes.

Before handoff completion, run focused conformance plus the repository's
required runtime, architecture and API checks. Attach the hardware evidence to
the implementation PR. Keep the route experimental until that evidence exists.
