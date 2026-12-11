# Simulation route examples

Each file is a complete, copyable two-qubit training example. Run these module
commands from the repository root after installing FlagQuantum. Each checks an
analytic state and gradient, takes one SGD step, and replays a serialized plan.

| Route | Example | Command | Required environment |
| --- | --- | --- | --- |
| Torch CPU | [torch_cpu.py](torch_cpu.py) | `python -m examples.simulation.routes.torch_cpu` | CPU PyTorch; optional C++ acceleration |
| Torch CUDA | [torch_cuda.py](torch_cuda.py) | `python -m examples.simulation.routes.torch_cuda` | CUDA PyTorch and GPU |
| Torch FlagOS | [torch_flagos.py](torch_flagos.py) | `python -m examples.simulation.routes.torch_flagos` | Torch-FL and supported vendor runtime/device |
| Triton CUDA | [triton_cuda.py](triton_cuda.py) | `python -m examples.simulation.routes.triton_cuda` | CUDA PyTorch, upstream Triton and GPU |
| Triton FlagOS | [triton_flagos.py](triton_flagos.py) | `python -m examples.simulation.routes.triton_flagos` | Torch-FL, FlagTree, TLE load support and compatible hardware |
| JAX CPU | [jax_cpu.py](jax_cpu.py) | `python -m examples.simulation.routes.jax_cpu` | CPU PyTorch and JAX |
| JAX CUDA | [jax_cuda.py](jax_cuda.py) | `python -m examples.simulation.routes.jax_cuda` | CUDA PyTorch, CUDA JAX and GPU |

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
