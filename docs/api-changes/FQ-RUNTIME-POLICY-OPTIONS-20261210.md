# RuntimePolicy options naming

On 2026-12-10 the user explicitly requested shortening
`fq.RuntimePolicy(execution_options=options)` to `fq.RuntimePolicy(options=options)`
in the current simulation-route PR. The session authorizes implementing naming
changes without compatibility.

Rename the constructor parameter, dataclass attribute and serialized policy key
to `options`. Do not accept the previous keyword, attribute or serialized key.
Keep the ExecutionOptions class and its schema identifier unchanged. Policy
defaults, option resolution, observable settings and execution behavior remain
unchanged. Recreate policies/checkpoints carrying the old policy key.

```python
options = fq.ExecutionOptions(backend="torch", device="cpu", method="statevector")
policy = fq.RuntimePolicy(options=options)
assert policy.options is options
assert fq.RuntimePolicy.from_dict(policy.to_dict()) == policy
```

Candidate signature contracts are updated narrowly under this authorization.
Validate policy serialization, old-key refusal, Module training, gradients and
checkpoint round trips before merging.
