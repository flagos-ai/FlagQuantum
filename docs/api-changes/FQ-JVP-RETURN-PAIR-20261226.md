# `fq.jvp` returns `(value, product)` like `torch.func.jvp` and `jax.jvp`

On 2026-12-26 the human API owner directed that `fq.jvp` return the same pair as
`torch.func.jvp` and `jax.jvp`: the program's output value followed by the
Jacobian-vector product. This is an explicitly authorized pre-release breaking
change to the Stable Core vector-derivative entry point.

## Contract

| Entry point | Previous return | New return |
| --- | --- | --- |
| `fq.jvp(program, parameters, tangents)` | `Tensor` (`Jv` only) | `(value, product)` |

- `value` is the detached program output at `parameters`, in the program's own
  dtype and device.
- `product` is the detached `Jv`, shaped like `value`, in the dtype and device
  of `parameters`.
- The order is `(value, product)` and matches `torch.func.jvp` and `jax.jvp`.
- `fq.jacobian` and `fq.vjp` keep their existing return types.

## Example

```python
value, product = fq.jvp(program, parameters, tangents)
assert value.shape == program(parameters).shape
assert product.shape == value.shape
```

## Compatibility

The previous API returned only the product. Callers that indexed the result
directly must unpack the pair instead:

```python
# before
product = fq.jvp(program, parameters, tangents)

# after
value, product = fq.jvp(program, parameters, tangents)
```

There is no compatibility alias. Saved plans, checkpoints, and serialized
schemas do not carry a `jvp` result and are unaffected.

## Evidence

`contracts/gradient-api-v1-candidate.json` and the
`tests/test_vector_derivatives.py`, `tests/integration/test_gradient_modes.py`,
`tests/unit/test_module_forward_ad.py`, and `tests/unit/test_jax_forward_mode.py`
contracts are updated. The implementation now unpacks the primal together with
the forward tangent and returns both detached tensors.
