# Native CPU kernels

This directory owns reusable CPU tensor operators, their Python dispatch wrappers
and the single private `_C` extension. It consumes PyTorch tensors and Core-owned
semantics. Statevector engine policy belongs in `simulation/statevector/`;
execution planning, distributed orchestration and evidence assembly stay with
Runtime. Do not put backend admission, credentials or new public APIs here.

The package is internal. Users keep the existing public workflow:

```python
import flagquantum as fq

state = fq.Circuit(2).h(0).cx(0, 1).state()
assert state.shape[-1] == 4
```

For a typical operator change, start with its existing Python wrapper and matching
C++ implementation, retain the explicit PyTorch fallback, and run its original
seeded numerical reference tests:

```sh
python setup.py build_ext --inplace
python -m pytest tests/unit/test_native_cpu_adjoint.py -q
python -m pytest tests/team/simulation/test_statevector_native_clifford_matching.py -q
```

A numerical test skipped because `_C` is unavailable does not validate a native
change. Installed-artifact checks must also load the real extension from a wheel
outside the source tree. Keep dispatcher names, Stable ABI flags, environment
rollback controls and unsupported-layout behavior intact. Runtime JIT compilation
is not supported. Build/installation invariants and the relocation acceptance
checklist are in
[`native-cpu-kernel-ownership.md`](../../../../docs/development/migration/native-cpu-kernel-ownership.md).
