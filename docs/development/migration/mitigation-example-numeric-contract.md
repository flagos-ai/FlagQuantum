# Mitigation example numeric comparisons

Three executable example tests compare full decimal transcripts of complex128
expectations and regression results. Reproduction on this host differs from the
recorded values by floating-point rounding: the noiseless expectation is
1.0000000000000002 instead of 0.99999999999999978; PEC differs in its final printed
digit; CDR training coordinates differ at approximately 1e-16.

Use numeric comparisons for computed expectation values while retaining the
existing expected values, coordinates, ordering, labels, costs and refusal checks.
Use this test module's existing double-precision tolerance (1e-12), with relative
tolerance explicitly zero. Exact algebraic values such as the noiseless unit
expectation are compared to their mathematical value. Parse training coordinates
as literals and compare each ordered pair separately so missing or reordered
points cannot pass. Arithmetic-floor residuals use the existing 1e-15 bound,
while nonzero physical residuals retain their recorded expected values.

This is a portability correction to example output verification, not a change to
the numerical implementation, frozen scientific evidence, SDK hashes or source
stream conformance. Preserve the original failing log. Run the three affected
examples, then the complete example file after the focused checks pass.
