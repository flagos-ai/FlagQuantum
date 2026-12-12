# Dynamic construction on Circuit

The user authorized this additive change on 2026-12-07 for local
implementation and verification. Repository integration review is pending.

## User journey

Construct static and dynamic programs with `fq.Circuit` and submit both
through `fq.run`. A measurement instruction can write a classical bit that a
later gate reads. Final samples and counts remain execution output requests.

```python
import flagquantum as fq

circuit = fq.Circuit(2).h(0).measure(0, classical_bit=0)
circuit.reset(0).conditional("x", 1, classical_bit=0)
result = fq.run(circuit, outputs=fq.counts(), shots=32)
```

## Compatibility

`Circuit.measure`, `Circuit.reset`, and `Circuit.conditional` take the
parameters and defaults documented by the existing
[dynamic construction contract](../../contracts/dynamic-circuit-v1.json).
They return the receiving `Circuit` for chaining. The public
`flagquantum.dynamic.DynamicCircuit` subtype, its import and pickle locators,
and its signatures remain supported. The existing instruction constructors
and classical register validation serve both builders.

Both builders emit the same CircuitIR. Local planning and execution continue
to choose the existing dynamic path from the IR instructions. Dynamic
`Circuit.state()` requests raise `CapabilityError`, as they already do on
`DynamicCircuit`. Remote calls still go through the existing normalization or
capability checks.

The change adds methods to the existing builder. The root export list, the IR
and plan schemas, and the supported devices and execution modes stay as
reviewed. Existing users can keep the original builder without a migration
deadline.

## Verification

The integration checks exercise both local execution paths through `fq.run`,
compare seeded dynamic samples from the two builders, and cover classical
validation and cache invalidation. The dynamic API contract tests continue to
cover the established signatures and remote admission.
