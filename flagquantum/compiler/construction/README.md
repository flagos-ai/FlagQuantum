# Program construction

This package owns frontend spelling installation and program-construction
adapters. `operator_registration.py` validates a declared spelling and its
collisions; `gate_methods.py` installs its argument binder on the existing
Circuit class; `composition.py` applies construction-time inverse, power and
control rules to a recorded instruction, preserving its original refusal rules.
There is no second Circuit, pass manager, IR or execution engine here.

Allowed dependencies are Core operator/IR semantics and the existing public
Circuit interface at its construction boundary. The canonical published
`core.controlled_instructions` rule remains in Core; these adapters consume it
without a duplicate controlled-form table. Core must never import this package.
Runtime orchestration, numerical state evolution, resource selection and
provider SDKs belong to their existing domains.

Public entry points remain `fq.Circuit` construction/composition methods and
`flagquantum.compiler.construction.operator_registration.register_operator`. The two retired private Core modules
have no forwarding files. Static and dynamic construction share the existing
fluent methods and retain their public class identities and MRO.

## Ten-minute change path

```python
import flagquantum as fq

source = fq.Circuit(2).h(0).cx(0, 1)
inverse = source.adjoint()
assert inverse.n_qubits == 2
assert [gate.name for gate in inverse.to_ir().instructions] == ["cx", "h"]
```

Change the narrow adapter and run its existing scenario and contract tests:

```sh
python -m pytest tests/unit/test_circuit_gate_typing.py \
  tests/unit/test_operator_registry.py tests/unit/test_circuit_composition_contract.py \
  tests/unit/test_circuit_adjoint.py tests/unit/test_circuit_control.py \
  tests/unit/test_circuit_power.py -q
python tools/architecture/check_architecture.py
```

Frozen contracts retain their historical source identifiers; the existing
relocation ledger finds the current implementation without rewriting the
contract. The independent private move does not complete the remaining #1084
Core IR/construction/register/lowering joint integration or its final G0 gate.

## Checked construction pipeline

The former private construction tree is retired. Python source capture lives in
[../frontends/python/](../frontends/python/README.md). This package owns
analysis/, semantics/, verification/, scheduling/ and codegen/, with program_types.py
and mcx.py shared by those stages. These stages transform checked programs and
emit CircuitIR; they do not execute numerical workloads or select resources.
Run tests/team/compiler/test_construction_dependencies.py and the Python/frontend
hook tests to verify the capture-to-lowering path, then tests/team/compiler for
arithmetic, phase, Boolean, workspace and compiler scenarios. The repository
relocation ledger retains historical source identities without old import paths.

The [construction profile guide](PROFILE.md) preserves detailed admission rules,
exact semantics, implementation families and scenario-specific acceptance paths.

Native circuit gate instruction construction lives in circuit.py. The protected
public Circuit method owns builder mutation and execution-cache invalidation;
the compiler function owns checked instruction creation without execution.

Dynamic instruction construction lives in dynamic.py: measurement destinations,
reset instructions and conjunction/disjunction gate metadata. Core validates
classical semantics; the public root DynamicCircuit mutates its instruction
list and invalidates execution caches. Runtime imports that public frontend,
not Compiler. Circuit parameter enumeration and binding share circuit.py.
Run tests/unit/test_dynamic_circuit_stable.py, tests/test_dynamic_circuit.py,
tests/unit/test_parameter_binding_contract.py and the dynamic API contract suite
for the shortest construction-to-execution acceptance path.
