# Exact batch Pauli readout

The simulation module can prepare a Clifford CircuitIR once and propagate
independent observables through its adjoint. Each call starts with the labels
supplied by the caller. The prepared plan owns the translated gates and can
serve more batches without revalidating the circuit. Prepare a new plan after
changing the circuit. The stable top-level exports are unchanged.

The CPU path needs NumPy. For a single NVIDIA GPU, install CuPy matching the
CUDA toolkit (for example, `cupy-cuda12x` on CUDA 12). Use `device="cuda"`
when preparing the plan on the desired CuPy device. Device requests never
fall back to CPU. Neither path needs the Stim SDK.

```python
import flagquantum as fq
from flagquantum.simulation.pauli_propagation.batch import PauliBatch

ir = fq.Circuit(2).h(0).cx(0, 1).to_ir()
plan = PauliBatch(ir)
assert [r.expectation for r in plan.readout(["XX", "YY", "ZZ"])] == [1, -1, 1]
assert plan.readout(["YY"])[0].phase == 2
```

For many observables, pass a uint8 array shaped `(batch, wires)` to
`readout_codes`. The codes are I=0, X=1, Z=2 and Y=3. Wire zero is the first
column. Each row represents an unsigned Pauli. The result contains output
codes, powers of i (0 or 2) and signed expectations on the zero state. The
arrays stay on the input device, and validation reads one scalar maximum from
the GPU. The CPU equivalent takes NumPy arrays.

```python
import cupy as cp

gpu = PauliBatch(ir, device="cuda")
rows = cp.asarray([[1, 1], [3, 3], [2, 2]], dtype=cp.uint8)
codes, phases, values = gpu.readout_codes(rows)
assert values.tolist() == [1, -1, 1]
```

Both paths derive their local updates from the scalar adjoint tables. CPU
packs each wire's X and Z bits across the batch and evaluates the sign as a
Boolean polynomial. CUDA assigns one observable to each thread, reads a
wire-major byte array and uses shared memory up to 768 wires, then global
memory for wider inputs. Storage grows with batch size times width plus gate
count. Split large batches if working memory is limited. The string interface
also constructs Python results on the host.

The optional comparison in `benchmarks/internal/evidence/pauli_batch.py` needs
an embedded Stim wheel built with `FQ_BUILD_EMBEDDED_STIM=1`. Run the script
against the installed wheel from outside the source checkout. It checks signed
results against the embedded Stim loop and reports synchronized single-device
timings. CUDA context startup and first-time compilation are excluded.
