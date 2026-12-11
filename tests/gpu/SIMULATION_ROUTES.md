# Unified simulation hardware acceptance

TLE/FlagTree implementers should start with the
[implementation handoff](../../docs/development/TLE_FLAGTREE_HANDOFF.md) for
code locations, ownership, device interoperability gaps and completion criteria.

The CPU route conformance tests live in `tests/api_contract/test_simulation_routes.py`.
The accelerator routes use `tests/gpu/test_simulation_routes.py` on real
hardware. Each selected lane fails if its prerequisites are missing. Running
without a selected lane allows unavailable routes to skip for developer use.

| FQ_SIMULATION_ROUTE | Prerequisites |
| --- | --- |
| `torch:cuda` | CUDA PyTorch and a CUDA GPU |
| `jax:cuda` | CUDA PyTorch, CUDA JAX and a CUDA GPU |
| `torch:flagos` | Torch-FL and its supported vendor runtime/device |
| `triton:cuda` | CUDA PyTorch, upstream Triton and an NVIDIA GPU |
| `triton:flagos` | Torch-FL plus FlagTree owning the Triton namespace; active target with TLE load support |

Run each lane in its own process, from the repository root. To verify the
native Triton route with CUDA PyTorch and upstream Triton:

```bash
FQ_SIMULATION_ROUTE=triton:cuda FQ_SIMULATION_DEVICE=cuda:0 \
  python -m pytest tests/gpu/test_simulation_routes.py -q -rA
```

For the FlagOS/TLE route, activate its vendor environment and run:

```bash
FQ_SIMULATION_ROUTE=triton:flagos FQ_SIMULATION_DEVICE=flagos:0 \
  python -m pytest tests/gpu/test_simulation_routes.py -q -rA
```

Repeat for the other route values, selecting a device of the corresponding
family. On hosts with multiple accelerators, repeat with index 1 to check device
ownership. Do not treat skipped routes as passing evidence. These tests cover
nonadjacent reversed wires, complex phase gates, forward state, first-order
gradients, SGD updates, serialized plan replay and empty programs. TLE additionally
requires real FlagTree provenance and a supported concrete compiler target.
The CPU substitute test validates the autograd boundary but does not validate
TLE compilation or hardware execution.
The suite also runs the matching [copyable route example](../../examples/simulation/routes/README.md)
through its CLI entry, including its analytic state/gradient checks and SGD step.

Device assertions compare against Compute's resolved physical device, including
its index, and reject CPU resolution. Preserve the logical FlagOS request when
adding vendor forwarding; physical device spelling is adapter-owned. JAX lanes
also require JAX engine and GPU platform evidence. See the
[route maintenance guide](../../docs/development/SIMULATION_ROUTE_MAINTENANCE.md)
for implementation scope and the verification baseline.

Record the repository commit, command, complete pytest output, hardware model,
vendor runtime, Torch/Torch-FL/JAX/FlagTree versions and selected device. Inspect
result runtime metadata for the actual simulation engine, device, JAX platform
or TLE compiler target. No CUDA or domestic hardware result has been certified
by the CPU-only implementation environment.
