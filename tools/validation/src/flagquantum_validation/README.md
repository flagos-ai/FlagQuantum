Install with pip install -e tools/validation from the repository root.

# Validation tools

This package contains reusable correctness, conformance, and evidence
validation helpers. It lets repository tests and extension authors apply the
same acceptance rules without copying them into each test suite.

## Ownership

Testing owns:

- deterministic certification cases and reproducible failure artifacts;
- versioned tolerance policies;
- historical public watchdog imports, whose implementation belongs to Runtime;
- validation of MPS numerical, capacity, stability, communication, scaling,
  and portability evidence.

Testing does not execute production workloads, select devices, schedule jobs,
implement simulator mathematics, or define capability claims. Production code
must not import this package to make an execution decision.

## Ten-minute path

Run one real local certification case:

```python
from flagquantum_validation import certification_matrix, execute_certification_case

case = next(
    item
    for item in certification_matrix()
    if item.backend == "pytorch" and item.operator == "x"
)
result = execute_certification_case(case)
assert result.executed and result.passed
```

Then run the scenario test that demonstrates the same workflow:

```bash
python -m pytest tests/unit/test_correctness_properties.py -q
```

For MPS evidence validation, start with the matching
`mps_*_certification.py` module and its `tests/unit/test_mps_*_certification.py`
scenario.
Keep schema-specific validation beside its existing validator; do not add a
generic certification manager or a second representation of execution evidence.

`_finite.py` holds the one rule every validator shares, because it is a property
of the transport rather than of any schema: artifacts arrive as JSON, which
carries `NaN` and `Infinity`, and `NaN` compares false against every bound. Any
number a gate compares against passes through it first. Schema rules stay in
their own validator.

## Changing this domain

When adding a rule, include one passing artifact and one focused injected-fault
test. Keep numerical reference calculations in Simulation and execution or
evidence production in Runtime/Benchmarking. Changes to public exports or an
accepted evidence schema require the repository's API and contract review
process.


Production training imports the watchdog directly from
`flagquantum.runtime.observability.watchdog`. The three existing published types
and their historical class/method pickle locators remain available through
`flagquantum_validation.watchdog` and this namespace. That module is an explicit
public serialization facade; it defines no watchdog implementation and has no
private fallback. Runtime and Integration own this compatibility scope. Removal
requires an approved versioned public-payload migration and release-policy
window; there is no automatic 0.5.0 deletion.


## Integrated component validation

## Component example metadata

`component_examples.py` owns lazy example factories and documentation metadata.
It records the inferred name, declared return class, original docstring and
optional resource generalizers. `ComponentDocumentation` captures an iterable
of examples once and selects the first graph example by default. An explicit
`call_graph_example=None` omits the graph. This metadata never decides execution
semantics and does not replace the Compiler or Drawer.

Run `python -m examples.algorithms.component_example_catalog` to create a
documented three-bit swap and verify its nine CX gates and complete complex
state through `circuit.append(op)`. Run its source-differential checks with
`python -m pytest tests/unit/test_component_examples.py -q`.

## Register example checks

`_example_protocol_checks.check_component_example_decomposition` reports graph
or typing checks for a ComponentExample using explicit signature/decomposition
callbacks. Atomic and missing protocols retain distinct statuses. Factory errors
report ERROR, missing expansion reports MISSING, and structural failures report
FAIL. It reuses the existing graph and type checkers.

`_example_make.check_component_example_make` verifies a lazy ComponentExample
against its declared native class, preserving PASS, FAIL and factory ERROR
outcomes. Cancellation propagates. The declared class defines the component
boundary because native components have several domain-owned representations.

`_component_connection_checks.py` inspects existing interchange connection
records before Program admission. It retains source boundary, direction, dtype,
index, declaration-membership and duplicate-use checks. Source testing's absent
boundary completeness check and permissive negative index remain explicit.
Executable graph admission continues through the existing Program verifier.

`_classical_action.assert_classical_action` owns Cartesian comparison of
explicit declared and decomposed callbacks, including array results. The pytest
adapter re-exports the same function. Empty domains produce no calls, while an
empty parameter list calls each path once. Callback failures propagate.

The private `_component_type_checks.check_component_types` derives actual input
and return edges from existing finite typed-call traversal. It applies existing
register compatibility at all three severities. Empty arrays supply no edges.
`test_component_type_checks.py` compares scalar and shaped source decisions.

The private `_component_count_checks.check_component_counts` compares explicitly
independent declared and decomposed component maps. It reuses Compiler's ordered
generalizer, preserves symbolic multiplicities and reports missing, unverified,
passing and conflicting evidence. A self-only declaration supplies no independent
counts. See `test_component_count_checks.py` for source status comparisons and
actual Program call-graph consumption. These counts are separate from emitted
primitive instruction counts in `example_checks.py`.

The private `_component_graph_checks.assert_component_decomposition` invokes a
decomposition factory, checks the complete parent signature, requires a stored
entry body and delegates graph validity to the existing Program verifier. It
returns the original ProgramRecord and preserves factory exceptions. Run
`test_component_graph_checks.py` for valid and invalid ownership scenarios.

The private `_example_serialization.check_component_serialization` checks an
actual `ComponentExample` object through explicit format-owned byte codecs. It
reports encoding, decoding and equality failures separately. Factory failures
and cancellation propagate. See `test_component_serialization_checks.py` for
the existing component-library codec and unchanged source diagnostics.

The private `_wire_symbols.assert_register_wire_symbols` assertion consumes Core
registers and an existing Drawer register-symbol callback. It compares text or
complete native symbol records in source declaration/index order. Run
`tests/unit/test_register_wire_symbol_checks.py` for scalar, shaped and empty
registers, actual Hadamard presentation and source diagnostic comparisons.


`example_checks.py` owns the existing five register-example checks and their
status records. `RegisterExample` explicitly supplies its program factory,
physical lowerer, independent instruction counts and optional register-type
edges. Tools and tests consume the same `check_example` function. Pytest
skip/failure policy and classical Cartesian assertions remain in
`tests/unit/register_example_checks.py`, which re-exports the shared records for
its existing callers. Production execution never depends on these results.

Start with `tests/unit/test_reference_testing_file.py::parallel_example` and
`lower_fixture`, then run all five `CHECKS` through `check_example`. The report
consumer in `tests/unit/test_component_report.py` demonstrates this workflow
without importing pytest into the shared implementation.

## Notebook execution

The private component type checker inspects actual SSA register edges in one
verified stored body, including primitive leaves and typed calls. Core retains
admission and loose storage legality. Testing applies the original ANY/STRICT
compatibility statuses. Run tests/unit/test_component_type_checks.py for mixed
gate/call bodies, measurement and Split/Join metadata.

Count and serialization example-reporting checks wrap explicit providers and
format-owned codecs. Unexpected factory/provider/equality errors return ERROR,
codec stages retain FAIL, and cancellation propagates. The complete five-check
report scenario is in tests/unit/test_example_protocol_checks.py.

`notebook_execution.execute_notebook(name)` resolves a notebook beside the
calling Python file and delegates to the same executor with the source defaults
of 600 seconds and the python3 kernel. It preserves read and execution failures.

`flagquantum.ecosystem._notebook_execution.execute_notebook_node` owns the existing optional Jupyter
execution path shared by SDK notebook helpers and documentation exports. It
returns the executed NotebookNode and conversion resources. Its optional file
lock surrounds actual kernel/client startup, and the Jupyter setup context owns
shutdown on success and failure. Numerical execution remains with the ordinary
FlagQuantum circuit backend. Run the real complex-state append example in
`tests/unit/test_notebook_execution.py` with Jupyter installed.

## Physical circuit fuzzing

`_circuit_fuzzer.py` composes the existing Compiler builder and Simulation packed
basis executor for callback-driven conformance checks. Input and expected-output
samples contain Core immutable fixed-width integers. Assign an updated value
back to `sample[name]`. `old(name)` retains the input, and expected phases use
Compiler `PhaseAngle128`. Context management or explicit `close()` owns the
unused-sampler warning. The helper stays private and is independent of production
execution decisions.

Run `tests/unit/test_circuit_fuzzer.py` for a three-bit increment, seeded callback
sampling, measurement feedback and first-failure diagnostics. Full source-file
closure, native ownership adaptations and resource evidence are recorded in
`docs/development/CIRCUIT_FUZZER_AUDIT.md`.

`_physical_operand_cases` supplies frozen-source scalar, array and broadcast
families plus 64-lane truth-table masks. It reuses Compiler operand identities
and the existing physical numerical session. It adds no production gate logic.
Run `tests/unit/test_physical_operand_cases.py` for full family ordering and
source mask read/write comparisons. `PHYSICAL_TESTING_HELPERS_AUDIT.md` records
the separate original register-fuzz batching defect and its native correction.


`_physical_register_fuzz.assert_fuzz_testing_acts_like` checks named physical
registers against Python specifications using the existing numerical session.
It preserves source phase/work diagnostics and validates every chunk. Run
`tests/unit/test_physical_register_fuzz.py` for complete source observations and
injected later-chunk faults. The source `neg()` namespace failure remains
explicit in the audit.
