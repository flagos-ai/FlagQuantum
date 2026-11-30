# Retry transient source-helper bootstrap transport

Owner: Integration. Declaration precedes implementation.

Job 141835206488 in run 46413302881 fails before testing: the initial source
artifact action times out, then the helper bootstrap GraphQL request fails
its TLS handshake after fifteen seconds. The artifact helper's own retries
cannot run until this request succeeds.

Give the bootstrap request up to three ten-second attempts for connection
failures, incomplete responses and transient HTTP 408/429/5xx responses.
Retain the existing 110-second outer bound, authentication failure behavior,
exact workflow revision, Git blob hash and byte-size checks, separate output
directory, artifact digest verification and source validation. Apply the
same bootstrap behavior to CPU and GPU source transports. No test or scientific
budget changes. Verify transient recovery, exhausted retries, permanent errors
and rejection of corrupted helper bytes before publication.

Local verification passes 25 transport-boundary cases and all 47 source
archive cases. New cases execute the actual CPU and GPU workflow bootstrap
Python with controlled transport failures, verifying successful recovery after
a TLS error or HTTP 503, exactly three exhausted connection attempts, immediate
HTTP 403 rejection and corrupted Git blob rejection. Black, Ruff and diff
checks pass. Remote exact-head acceptance and whole-job timing remain required.
