# Bounded source range throughput

Owner: Integration. Commit declaration before transport implementation.

PR #1362 GPU run 46369168715 attempt 1 jobs 141681873116 and 141681874251
fail before tests: the official download reaches its one-minute limit and the
95-second HTTP/1 recovery deadline expires. The incremental source artifact
15353662149 contains 4,708,540 bytes. PR #1363 GPU run 46372413480 jobs
141693378526 and 141693378718 reproduce the same failure with completed
ranges and resumed partial bytes, reaching approximately 2 MB before expiry.
The earlier 75-to-95-second adjustment does not resolve this larger transfer.

Increase only the range executor limit from four to sixteen concurrent requests.
Keep 256 KiB chunks, the initial redirect/identity request, the 95-second shared
deadline, ten-second socket bounds, two retries, HTTPS and credential boundaries,
exact response ranges, artifact identity and SHA-256, and verified Git closure.
The 128 MiB total archive bound remains. No scientific test, source selection,
runner configuration or public contract changes. Original failures remain
failures; local throughput observations do not certify GPU runner networking.

Validate the real bounded in-flight request test with more than sixteen ranges,
retain every existing refusal/resumption/credential test, and run all source
download and workflow policy suites. Exercise an immutable real artifact and
verify its digest and extracted bundle bytes. Require exact-head GPU and CPU CI
and whole-job durations below 600 seconds before claiming acceptance.
