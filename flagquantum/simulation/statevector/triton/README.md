# Triton statevector composition

Start in [program.py](program.py) for matrix evolution and its first-order
autograd boundary. [schedule.py](schedule.py) preserves gate dependencies and
selects execution order. [tiles.py](tiles.py) compares fusion candidates using
the launch estimates in [cost.py](cost.py).

For scalar circuits, [dense.py](dense.py) precomposes local matrices and
[product.py](product.py) prepares independent prefixes. [cut.py](cut.py)
partitions controlled interactions. [layers.py](layers.py) recognizes
structured phase and rotation layers. [binding.py](binding.py) and
[bound_layers.py](bound_layers.py) update parameters without rebuilding the plan.

Kernel definitions and launch code live in [the kernel package](../../kernels/triton/statevector/).
Runtime owns graph lifetimes and device admission. Run the statevector Triton
unit tests and `tests/unit/test_tle_matrix_program.py` when changing the
composition or gradient path.
