# Hosted entry routing regression synchronization

PR 1367 reserves hosted bucket 5 for source preparation and pre-commit.
Its CI exposed four stale routing assertions: two prerequisite jobs still
expected bucket 2, runtime rows still expected unreserved modulo-eight mapping,
and builds still expected three buckets after removing bucket 5.

Update the regression assertions to the declared reservation. Retain the exact
runtime row mapping, fork isolation, runner qualification, independent quality
capacity, and fail-closed job requirements. Also assert that build jobs cannot
occupy the reserved entry bucket. No workflow, execution test, scientific
contract or CI duration limit changes in this correction.
