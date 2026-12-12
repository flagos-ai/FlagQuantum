# Simulation method naming

On 2026-12-10 the human user explicitly authorized replacing the simulation
selector mode with method in PR #1409, without compatibility. This permits the
breaking constructor, property and serialized selector rename, with no alias
or old-payload migration. Unrelated accuracy, differentiation, feedback and
provider task modes retain their names.

ExecutionOptions.method, RuntimePolicy.method and ExecutionPlan.method use the
new name. Requested/resolved options and sealed plan decisions use method.
Old constructor arguments and serialized selector fields fail closed. Saved
plans/checkpoints using the old field must be recreated from source. None
inheritance, auto selection and numerical algorithms remain unchanged.

    options = fq.ExecutionOptions(backend="torch", device="cpu", method="statevector")
    result = fq.run(fq.Circuit(2).h(0).cx(0, 1), options=options)
    assert result.plan.method == "statevector"

This is an authorized pre-release breaking change. Candidate contracts are
updated narrowly for the rename. Raw historical scientific evidence remains
unchanged. API and execution checks must pass before merge.
