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
