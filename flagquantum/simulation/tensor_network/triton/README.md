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

## Measured results on one A800-SXM4-80GB

The measurements in this section use one NVIDIA A800-SXM4-80GB with PyTorch
2.13.0+cu130, Triton 3.7.1 and cuQuantum 26.12.0. Timings are warm CUDA Graph
median replay times. Each cuTensorNet comparison uses the matching complex
precision. For the circuit networks, both engines contract the identical
inputs through the same explicit path. These results cover this device and
software configuration and do not establish multi-GPU or cross-architecture
performance.

### FP32 circuit networks

The network is a width-by-depth circuit with depth eight. The ratio is
FlagQuantum Triton TN time divided by cuTensorNet time, so values below one
are faster.

| Width | FlagQuantum | cuTensorNet | Triton / cuTensorNet | Relative L2 vs cuTensorNet |
| ---: | ---: | ---: | ---: | ---: |
| 10 | 2.323 ms | 3.320 ms | 0.700 | 2.57e-6 |
| 11 | 12.654 ms | 21.048 ms | 0.601 | 3.26e-6 |
| 12 | 92.072 ms | 158.117 ms | 0.582 | 4.95e-6 |

The W12 case used the compensated three-product path for all 98 eligible
kernel launches, with zero generic Triton pair routes and no backend
fallback.

### FP64 circuit network

For the width-12, depth-eight network, both engines used the same 236-pair
path and complex128 arithmetic. FlagQuantum measured 160.319 ms and
cuTensorNet measured 181.027 ms, a time ratio of 0.886 or a 1.13x speedup.
The relative L2 difference was 1.53e-14. The pair route counters were 132
generic Triton batched products, 49 three-product `32x64` kernels, seven
one-level Strassen contractions, 14 Strassen prepare kernels and seven
Strassen combine kernels. No pair was dispatched to a non-Triton backend.

### FP64 4096-cubed matrix product

The public production entry point contracted two complex128 matrices through
one level of Strassen and seven 2048-cubed three-product sub-GEMMs. It
measured 23.500 ms against 26.438 ms for cuTensorNet, a ratio of 0.889, and
won all 31 paired samples. The relative L2 difference against cuBLAS FP64
was 5.23e-15. The three-product kernel used 158 registers, zero spills and
49152 bytes of shared memory. Prepare and combine used 80 and 127 registers
with zero spills.

### FP32 three-product Split-K validation

Across 53 measured complex64 matrix shapes where the compensated Split-K
policy applied, all 53 beat cuTensorNet. The geometric mean speedup was
1.431x, the median Triton-to-cuTensorNet time ratio was 0.722, and the
largest relative L2 error against an FP64 reference was 2.88e-7. The selected
split counts were 8 for 20 shapes, 4 for 19, 16 for five, 6 for five, 3 for
three and 12 for one.

### FP64 wide tile and outer-product layout

Four large complex128 products were validated with a `32x128` output tile,
`tk=16`, four warps, three stages, a 64-row group and a three-dimensional
grid. The 254-register kernel had zero spills and used 81920 bytes of shared
memory. Relative L2 error against cuBLAS was between 2.14e-15 and 3.02e-15.
The raw kernel produced bitwise-identical output over repeated CUDA Graph
replays after input replacement; this validates the isolated kernel graph
and not a graph of the complete public tensor-network API.

For the width-12 FP64 circuit, all eight distinct outer products had
`rows=256`, `cols=65536` and `16,777,216` outputs. Writing each outer product
directly into its consumer's physical layout measured 0.146 ms instead of
0.272 ms for the linear-order kernel, a 1.86x improvement. The production
executor uses this tiled physical-order output path for the circuit result
above.

### Test coverage

On the CUDA test host, the following suites passed on the submitted branch:

```bash
python -m pytest \
  tests/unit/test_triton_complex_bmm.py \
  tests/unit/test_triton_tn_schedule.py \
  tests/gpu/test_triton_tn_route.py -q
```

Result: 237 passed. The suite covers direct strided layouts without operand
materialization, FP64 imaginary-dominant accuracy, layout scheduling,
outer-product output hints, Split-K routing and guarded precision paths.
The full repository suite was not run in this environment. Multi-GPU
execution and H100/H800 measurements were not part of this validation.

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
