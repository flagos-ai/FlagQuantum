# Register arithmetic

This family constructs Core instructions for addition, products and comparison.
`addition.py` owns register addition and measured carry cleanup;
`_arithmetic_kernels.py` owns shared flat recipes consumed by construction and
Algorithms. It does not execute numerical kernels or select backends.

Preserve MSB-first operands, disjoint qubit maps, arithmetic overflow semantics
and clean or borrowed workspace obligations. Public workflows use the existing
Algorithms and synthesis entry points. Start with the scenario tests:

```bash
python -m pytest tests/unit/test_algorithms_arithmetic.py tests/team/compiler/test_construction_addition.py tests/team/compiler/test_borrowed_comparison_kernel.py -q
```

The [register guide](../README.md) describes the complete synthesis example and
the separate Fourier and lookup owners.
