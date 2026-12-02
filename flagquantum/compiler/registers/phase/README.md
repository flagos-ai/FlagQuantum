# Register phase operations

This package owns the shared QFT instruction recipe used by construction lowering
and Algorithms. It builds Core instructions without executing them, choosing a
backend or submitting jobs. Numerical execution belongs to Simulation.

`_fourier_kernels.py` depends on the standard library and Core Instruction.
Preserve register order, controlled-phase angles and final reversal swaps.
Existing public QFT and synthesis entry points compose this internal recipe.

From the repository root, run the contributor scenario:

```bash
python -m pytest tests/unit/test_algorithms_qft.py tests/integration/test_synthesis_native_fourier.py -q
```

The [register guide](../README.md) explains the construction workflow and the
separate arithmetic and lookup owners.
