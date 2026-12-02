# Measured core partition timing correction

Before implementation: published head 553bdbc90c9e01e832f8eab2a39051fdb1370e63
run 46810405324 contains two successful Python 3.10 core integration jobs that
miss the less-than-600-second whole-job target. Job 143219345495 takes 729
seconds, with pytest taking 592.10 seconds. Its complete selection passes 722
cases and skips 133 unavailable cases. Job 143219345177 takes 604 seconds,
with the test step taking 433 seconds.

The first job reports vocabulary baseline and private-bucket call durations
193.36 and 157.12 seconds, compared with scheduling hints 31.8664 and 8.34.
The second reports new-parameter refusal and Cirq import-isolation call durations
177.79 and 39.96 seconds, compared with hints 8.34 and 31.59. Update exactly
these four hints and append original run/job provenance. Keep the scheduler,
complete selection, assertions, coverage and scientific budgets unchanged.

Also apply incoming 1084 commit 5127bf1d's fixture-local GIT_INDEX_FILE override
to the existing conformance source identity test. Preserve its migrated source
record owner and every source identity assertion. This prevents the temporary
fixture repository from writing an inherited checkout index.

Run existing partition, conformance and capacity-policy tests before publication.
Final acceptance requires completed jobs at the new exact head; estimates and
local tests do not prove the whole-job duration. This correction does not
certify the separate unpublished 1084 architecture integration.

Publication validation: all 80 partition/conformance/capacity-policy cases pass
in 19.43 seconds. Ruff, Black and whitespace checks pass. Only the four timing
weights, two provenance entries and fixture-local index isolation change.
