# Check a local workflow before scaling it up

Use a circuit with a known answer. The two expectation values below are
cos(a) and cos(a) cos(b). Verify the result and both derivatives before
changing the execution device or representation.

```python
import torch
import flagquantum as fq

angles = torch.tensor([0.32, -0.47], requires_grad=True)
a, b = angles.unbind()
c = fq.Circuit(2).ry(0, a).cx(0, 1).ry(1, b)
r = fq.run(c, outputs=[fq.expectation(fq.Z(0)), fq.expectation(fq.Z(1))])
y = torch.stack([r.expectation(i).reshape(()) for i in range(2)])
torch.testing.assert_close(y, torch.stack([a.cos(), a.cos()*b.cos()]))
y.sum().backward()
expected = torch.stack([-a.sin()*(1+b.cos()), -a.cos()*b.sin()])
torch.testing.assert_close(angles.grad, expected)
```

Both comparisons should pass. If the second fails, check whether a circuit
builder converted an angle to a Python float or detached a measurement.

| Workflow | Local check | Scope |
| --- | --- | --- |
| Statevector, MPS and tensor network | [Gradient modes](../../tests/integration/test_gradient_modes.py) | Local expectations and derivatives |
| Sampling and feedback | [Local workflows](LOCAL_WORKFLOWS.md) | CPU counts, register alignment and final samples |
| Training | [Module contract](../../tests/api_contract/test_module_training_semantics.py) | Tensor outputs and optimizer behavior |
| JAX | [Forward mode](../../tests/unit/test_jax_forward_mode.py) | Requires the JAX extra |
| GPU or distributed hardware | Separate hardware evidence required | Unverified by the local guide test |

Run `python -m pytest -q tests/unit/test_native_workflow_guides.py` in a
checkout. It checks relative links and runs selected offline examples.
CUDA-only blocks are syntax-checked. PySCF execution requires the optional
chemistry extra. The [capability catalog](../generated/CAPABILITIES.md)
is the source for support status.

## Reproduce four CPU checks

Use a source checkout with Torch and pytest installed. The checks below apply
when the corresponding feature is present. Run the command above from the
repository root. For each available guide the test runs the published code
before checking the result and deliberately exercising an invalid input.

| Case and entry point | Expected result | Diagnostic and cost |
| --- | --- | --- |
| Sampled training in `SAMPLED_GRADIENT.md` | Eight updates give cos(theta) below -0.9 with the documented seeds | Two shifted settings per update consume 8,000 shots overall. A budget of three cannot cover two samples per setting. |
| Splits in `CIRCUIT_TRANSFORMS.md` | Four leaves reduce to 4 within 1e-6 | Drop one ID to reproduce a missing-result error. Restore the original IDs after reordering. |
| Feedback in `DYNAMIC_MEASUREMENTS.md` | Both selected bit means equal 1 exactly | Inspect the 128 recorded shots. An unwritten bit fails selection. Use the classical register index, which can differ from the wire. |
| H2 via `python -m examples.algorithms.h2_geometry_vqe` | At 0.74 angstrom, VQE agrees with fixed-sector FCI within 1e-6 Ha | The four-qubit solver makes 24 angle updates. Substituting a different molecule fails the pair-ansatz check. |

These four checks need no external solver. For the optional RHF gradient guide
install `python -m pip install '.[chemistry-pyscf]'`. Without PySCF its code
blocks are compiled only. Hardware results require separate device runs.

Run `python -m pytest -q tests/unit/test_native_workflow_coverage.py` for
the reviewed module inventory. For each present module the test checks
public top-level function names against calls in the listed test files,
both inside and outside `pytest.raises`. This is a source check, so it
cannot resolve aliases, distinguish unrelated functions with the same name,
or establish runtime coverage. Run the focused suites as well. Absent
feature modules are skipped during independent branch review.
