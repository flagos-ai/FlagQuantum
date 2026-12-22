# Experimental Triton tensor network on CUDA

Use an explicit single-device route. The default Triton method remains statevector.

```python
import flagquantum as fq

options = fq.ExecutionOptions(
    backend="triton", device="cuda:0", method="tensor_network",
    precision="complex64", allow_backend_fallback=False,
)
result = fq.run(fq.Circuit(2).h(0).cx(0, 1), options=options)
assert result.runtime["simulation_engine"] == "triton_cuda_tensor_network"
assert result.runtime["tn_triton_pairs"] > 0
print(result.statevector())
```

The runtime builds a circuit network with Torch, selects connected-first
greedy pairs and lowers permutations and reshapes to complex batched matrix
products. Each pair uses FP32 or FP64 arithmetic according to the plan. Torch constructs gates,
packs layouts when necessary and exposes autograd. No statevector evolution
or native einsum fallback participates in the pair schedule. A one-node
network has no pairs. First-order named-input replay is covered by
`tests/gpu/test_triton_tn_route.py`.

This route materializes the exact full state and requires memory exponential
in the register width. It supports batch size one, unitary programs without
shots, and one CUDA device. There is no external initial state,
multi-device execution or higher-order gradient guarantee. A memory limit
checks the largest contraction intermediate and does not bound allocator,
layout copy or gradient memory. A group exceeding the launch or address
limits fails explicitly.

## Double precision

Select complex128 on the explicit CUDA tensor network route. This option
does not enable double precision for Triton statevector or FlagOS TLE.
Python angles keep their double precision. Tensor angles must be dense
CPU float64 scalars. A complex128 cast cannot restore precision already
lost in a complex64 source matrix or a float32 parameter.

```python
import torch
import flagquantum as fq

options = fq.ExecutionOptions(
    backend="triton", device="cuda:0", method="tensor_network",
    precision="complex128", require_gradients=True, allow_backend_fallback=False,
)
angle = torch.tensor(0.37, dtype=torch.float64, requires_grad=True)
circuit = fq.Circuit(2, dtype=torch.complex128).ry(0, fq.Parameter("x")).cx(0, 1)
result = fq.run(circuit, options=options, inputs={"x": angle})
state = result.statevector()
assert state.dtype == torch.complex128
assert result.runtime["tn_compute_precision"] == "float64"
gradient, = torch.autograd.grad(state.real.sum(), angle)
```

The executor derives the input, intermediate and output dtypes from the
plan. Its cache key includes the dtype. A complex128 element takes 16
bytes. Graph admission and intermediate memory checks use this size,
so a double precision run can require eager execution for a circuit
that fits the capture budget at complex64. Inference and first-order
gradients are supported. The existing gradient and address limits apply.

## Compare with cuTensorNet

Install the optional cuQuantum Python bindings for the CUDA version in use.
Run from the repository root with one visible GPU. For FP32 use complex64.

```bash
python -m benchmarks.tn_triton --precision complex128 --all-angles --same-only --cases 6x2 12x4 18x6 --output double.json
python -m benchmarks.tn_triton --precision complex128 --all-angles --independent --cases 12x4 --output first.json
```

The first command compares updated inputs on a shared contraction path.
The second also measures independent planning and time to first state
from GPU operands. Use a fresh process for each startup measurement.
Warm timings exclude setup and graph capture. The JSON includes the device,
software versions, precision and state errors. These single-device results
do not establish scaling or end-to-end application performance.
