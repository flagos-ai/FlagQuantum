# Local complex64 MPS forward comparison

Use a single free NVIDIA A800, PyTorch with CUDA and cuQuantum Python with
cuTensorNet. The tested versions are PyTorch 2.13.0+cu130 and cuQuantum
26.12.0. Run from the repository root. Both output directories must be
new. The device index below is an example.

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
export MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m benchmarks.mps_forward_cutoff_capture sweep
python -m benchmarks.mps_forward_cutoff_capture timed --screen sweep
python -m benchmarks.mps_forward_cutoff_audit sweep timed --output result.json
```

For a quick check, append `--cases 2` to both capture commands. The audit
keeps all 19 frozen cases in the result and exits unsuccessfully if any
case is missing. It also withholds the geometric mean when any case lacks
a valid pair. Run the audit in the same environment for consistent CPU
reference computations. Only use trusted tensor archives.

The first phase tries gesvd, gesvdj, gesvdp and gesvdr with absolute
cutoff unset, 1e-8, 1e-7 and 1e-6. Eligible cycle circuits add four
segmented drivers with the same cutoffs applied to both segments. Results
include invalid tensors and solver failures. The independent reference
uses the frozen gate values in double precision, checks the capped state
and compares fidelity to the ideal state. Both fidelity errors must be
at most 1e-5 and squared norm error at most 1e-4.

The second phase recomputes eligibility from those tensors. It times
prebuilt gates using run_mps and NetworkState.compute_output_state on
the same GPU per circuit. The NetworkState timing excludes construction
and gate registration and sums both segments for cycle drivers.
A warmup precedes four randomized permutations and their reverses.
Each arm must reproduce its tensor digest in all nine calls. Compare
the lowest qualifying driver median with the candidate median over the
eight measured calls. The audit checks all timed outputs against the
candidate as well as the reference, retaining the per-case fastest arm.

The 1.5x comparison threshold is one part of the release criteria. The
separate old-version crossover regression and multi-rank scaling checks
are still required. No backward pass or optimizer is included.
