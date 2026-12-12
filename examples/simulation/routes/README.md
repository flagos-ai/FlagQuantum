# Simulation route examples

Run these modules from the repository root after installing FlagQuantum.
Each example uses the statevector method, checks an analytic state and gradient,
takes one SGD step, and replays a serialized plan. Backend and device select the
execution route. The method selects the simulation representation.

| Route | Example | Command | Required environment |
| --- | --- | --- | --- |
| Torch CPU statevector | [torch_cpu_statevector.py](torch_cpu_statevector.py) | `python -m examples.simulation.routes.torch_cpu_statevector` | CPU PyTorch; optional C++ acceleration |
| Torch CUDA statevector | [torch_cuda_statevector.py](torch_cuda_statevector.py) | `python -m examples.simulation.routes.torch_cuda_statevector` | CUDA PyTorch and GPU |
| Torch FlagOS statevector | [torch_flagos_statevector.py](torch_flagos_statevector.py) | `python -m examples.simulation.routes.torch_flagos_statevector` | Torch-FL and supported vendor runtime/device |
| Triton CUDA statevector | [triton_cuda_statevector.py](triton_cuda_statevector.py) | `python -m examples.simulation.routes.triton_cuda_statevector` | CUDA PyTorch, upstream Triton and GPU |
| Triton FlagOS statevector | [triton_flagos_statevector.py](triton_flagos_statevector.py) | `python -m examples.simulation.routes.triton_flagos_statevector` | Torch-FL, FlagTree, TLE load support and compatible hardware |
| JAX CPU statevector | [jax_cpu_statevector.py](jax_cpu_statevector.py) | `python -m examples.simulation.routes.jax_cpu_statevector` | CPU PyTorch and JAX |
| JAX CUDA statevector | [jax_cuda_statevector.py](jax_cuda_statevector.py) | `python -m examples.simulation.routes.jax_cuda_statevector` | CUDA PyTorch, CUDA JAX and GPU |

For CPU JAX, install the repository extra with `pip install -e '.[jax]'`.
CUDA requires JAX's CUDA distribution matching the host driver/runtime.
Torch-FL and FlagTree must match the vendor environment; see the
[TLE/FlagTree handoff](../../../docs/development/TLE_FLAGTREE_HANDOFF.md).

Add `--device cuda:1` or `--device flagos:1` to the corresponding command to
select another accelerator. Backend stays fixed in each file. Named angle
inputs and optimizer parameters intentionally stay on CPU; gradients flow
through gate construction and device transfer.

Expected values for all routes, within float32 tolerance:

- Initial P(11): 0.117579.
- P(11) after SGD: 0.097636.
- Updated angle: 0.635578; its gradient: 0.296821.
- `replay_verified`: true.

JSON output reports requested/actual device and runtime evidence. Accelerator
examples reject CPU placement and check indices. JAX verifies engine/platform;
TLE verifies FlagTree and compiler-target evidence. Missing prerequisites raise
an error; examples never skip or substitute another backend.

The CPU examples run locally. Accelerator examples require verification on their own hardware lanes.
Triton FlagOS remains experimental pending vendor interoperability and real TLE
compilation. CPU regression tests execute both CPU modules; the existing
[hardware suite](../../../tests/gpu/SIMULATION_ROUTES.md) executes the matching
example in each selected lane. Follow the
[maintenance guide](../../../docs/development/SIMULATION_ROUTE_MAINTENANCE.md)
when expanding support.
