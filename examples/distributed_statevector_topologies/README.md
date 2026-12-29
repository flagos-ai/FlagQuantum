# Reproducible distributed statevector topologies

## Forward simulation with default settings

Use two visible NVIDIA GPUs and an installed FlagQuantum build with PyTorch
and NCCL. From the checkout root, run the following command. Isolated Python
mode loads the installed package even when you run inside the source tree.

```bash
python -I -m torch.distributed.run \
  --master-addr=127.0.0.1 --master-port=29790 --nproc-per-node=2 \
  --no-python python -I \
  examples/distributed_statevector_topologies/forward.py
```

The [forward example](forward.py) runs the same 26-qubit circuit on all
ranks with `run_native(..., mode="distributed_statevector", device=device)`.
Each rank holds its own part of the state. With two ranks, expect
`rank_zero_state_bytes` to be 268435456 and `norm_squared` close to one.
The reported exchange volume can be zero when the planner keeps all
operations local. The first call includes planning. The median uses the
slowest rank for each of ten calls after three warmups. Timings exclude
process startup, circuit construction and the normalization check.

Set `--nproc-per-node` to 4 or 8 to use more visible GPUs. To use your
own circuit, replace `build_circuit` and keep all ranks on the same gates
and angles. This example leaves the performance settings at their defaults.

## Differentiable topology example

This example reproduces the 31-qubit, 8-layer differentiable Linear, Ring, or
Brickwork workload used in the distributed statevector evaluation. It uses the same runner as the
measurement artifacts and enables the optimized path by default in the runtime.

### Run on one machine

From the repository's `FlagQuantum/` directory:

For the CUDA-optimized path install the optional extra once:

```bash
pip install -e '.[cuda]'
```

If Triton is unavailable, FlagQuantum automatically uses its PyTorch fallback
and reports that mode in the runtime summary; correctness is unchanged.

Most users should leave the runtime in its default `auto` mode. For a
conservative non-A800 run use `FQ_SV_RUNTIME_MODE=portable`; `max_perf` is for
known, profiled topologies. The many `FQ_SV_*` variables are advanced overrides
and are not required for normal use.

```bash
NPROC=8 ./examples/distributed_statevector_topologies/run.sh
```

Select the topology with one variable:

```bash
ENTANGLEMENT=linear NPROC=8 ./examples/distributed_statevector_topologies/run.sh
ENTANGLEMENT=ring NPROC=8 ./examples/distributed_statevector_topologies/run.sh
ENTANGLEMENT=brickwork NPROC=8 ./examples/distributed_statevector_topologies/run.sh
```

Set `NPROC=2` or `NPROC=4` for smaller machines. The script checks that the
requested number of CUDA devices is visible, prints the effective runtime
configuration, and writes a JSON payload containing every timing sample,
communication counters, memory, and correctness metadata.

Every topology uses 31 qubits, 8 layers, 248 trainable parameters, complex64, and
full value plus reversible-adjoint gradient. No cuQuantum dependency is used.

To compare the safe baseline explicitly:

```bash
FQ_STATEVECTOR_PERSISTENT_WIRE_LAYOUT=0 NPROC=2 ./examples/distributed_statevector_topologies/run.sh
```
