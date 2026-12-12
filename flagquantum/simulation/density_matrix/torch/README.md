# Torch density-matrix numerics

This package contains the existing exact Torch implementation, moved without
changing gate/channel semantics, precision policy, sampling or differentiation.

- `evolution.py` owns state construction, circuit evolution, dynamic classical
  ensembles, channel application, partial traces and Z expectations.
- `measurement.py` owns terminal measurement adapters and instrument weights.
- `reduction.py` owns compensated complex reductions and projection products.
- `repeated_reset.py` owns the checked repeated-reset shortcut.

Catalog authorization remains in `../dispatch.py`; kernel definitions and launch
implementations remain in `simulation/kernels/`. These modules consume Core
semantics and do not select resources or organize Runtime execution.

The density-matrix package retains its published entry points. Runtime, Circuit
and algorithm consumers retain that package seam so replacing the numerical
implementation continues to work. Framework-specific imports remain inside the
implementation package.
JAX and Triton directories retain their documented reserved status; this move
adds no supported framework/device combinations.
