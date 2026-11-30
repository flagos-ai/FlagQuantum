# Remote job lifecycle

## Authorization and naming

The API owner approved the proposed `fq.submit` job journey in this conversation
on 2026-09-11 (affirmative reply to the concrete proposal). This additive change introduces `submit` and
`restore_job` at the root, and `RemoteJob` in `flagquantum.remote.jobs`.
`submit` starts work, `status` queries once, `result` retrieves without polling,
`wait` explicitly polls with a deadline, and `cancel` requests cancellation.
These names describe operations independently of any provider implementation.
Existing `run` behavior, signatures, and historical API baseline stay unchanged.
Status: authorized implementation candidate; `submit` and `restore_job` are not
in the released 0.2.0 API.
The two approved root additions bring the retained core from 31 to 33 exports;
the candidate root budget was therefore 33 (previously 32) at this approval. The
later authorized `twin` root addition raised both to 34, which is what
`contracts/public-api-v1-candidate.json` records today; read that file for the
current budget. Historical exports
and signatures remain frozen; authorization is read from this proposal's
contract by both the snapshot validator and the candidate unit tests.

On 2026-09-20, the API owner authorized per-session Jiuding credentials for a
shared Quafu JupyterLab deployment. `fq.submit(..., credentials=...)` and
`fq.restore_job(..., credentials=...)` accept a `JiudingCredentials` object.
Passing it explicitly disables environment and injected-file credential
discovery. The object has a redacted representation, rejects serialization and
is never included in a receipt. The argument is rejected for Quafu jobs.
Explicit and discovered credentials converge before authentication; both use the
same HMAC exchange, token cache, expiry refresh and control-plane request path.

On 2026-10-11, the API owner authorized the provider-neutral `devices` keyword
for native Jiuding submissions. `target` selects the accelerator kind/model and
`devices=N` selects how many devices the job must both reserve and actually use.
For `N > 1`, the adapter launches exactly N torch-distributed ranks on one node;
it rejects unsupported CPU, non-power-of-two and oversized requests before the
remote experiment is created. The platform-specific `acceleratorCount` name is
kept inside the Jiuding adapter rather than exposed at the root API.

## Scope and compatibility

Remote submission is a separate user journey from synchronous execution, so two
root operations are justified. A thin job object composes existing Quafu and
Jiuding clients; it owns no simulation or compilation passes. No new dependency,
thread, event loop, service, registry, or automatic retry is introduced.
Quafu initially supports full-register counts, with service-side or explicit
local compilation. Grouped expectations must use `run`; they are rejected before
submission because multiple provider IDs need a separately designed group API.
The owner subsequently required native Jiuding job mode without SSH, using a
project and queue. The authorized candidate adds `project` and `queue` arguments
and rejects `workspace` for new submissions. Jiuding submits an inline circuit
through HTTP, runs the image-installed executor, and retrieves bounded results
through authenticated job logs. It requires an explicit image. Synchronous `run`
retains its resident-workspace behavior. No released API is removed.

Native Jiuding GPU jobs accept `devices`. Omitting it is equivalent to one
device and preserves the existing path. `devices > 1` is currently single-node
distributed statevector execution: the state evolves in rank-owned shards and
the scheduler request reserves the same number of accelerators. Compact outputs
and state export currently perform an explicit full-state gather after the
sharded computation. Result evidence records both phases, marks the gather as
replicated materialization, and therefore makes no capacity or scalability
claim for the end-to-end result path.

A job exposes `id`, `target`, `raw_status`, `status()`, `result()`,
`wait(timeout=300.0, poll_interval=3.0)`, `cancel()`, and `save(path)`.
States are `queued`, `running`, `succeeded`, `failed`, `cancelled`, or `unknown`.
Unknown states and missing job records never imply success. Result retrieval
raises an execution error when unfinished or failed. Wait raises TimeoutError
without cancellation or resubmission. Transport errors propagate; no remote side
effect is automatically retried. Cancel is a request, not proof of cancellation.

`restore_job(path, credentials=...)` reads a versioned JSON receipt and never
submits. Explicit Jiuding credentials must be supplied again after a kernel
restart; when omitted, existing local environment/workspace discovery remains
available. A new receipt stores only identity and result decoding context. It
contains no credentials or executable payload. Files are created exclusively
with owner-only access; callers retain them privately.
This preserves output names, physical mapping, and count ordering across restarts.
Jiuding receipts retain project, queue, experiment and job identities plus log
decoding context. Older development receipts remain readable through their
existing managed-workspace transport; new receipts require no workspace.

## Validation and release

Conformance tests cover both providers, unfinished/failed/unknown states,
nonblocking result access, deadlines, cancellation, save/restore and no duplicate
submission. New contracts record only the authorized additions; the historical
baseline is not regenerated. No deprecation or removal applies. Tests using fake
clients establish lifecycle semantics, not hardware or cluster availability.

A [Quafu hardware check](../../artifacts/validation/remote_jobs_quafu_20260911.json)
completed submission and separate-process restoration for one counts task.
A [native Jiuding A100 job](../../artifacts/validation/remote_jobs_jiuding_20260911.json) also completed with exact two-qubit X counts (1024
shots), using HTTP submission and separate-process log retrieval without SSH.
This is a small correctness check, not a performance or scalability claim.

A [session-credential Jiuding check](../../artifacts/validation/jiuding_explicit_credentials_20260920.json)
then submitted a fresh A100 job while environment and injected-file discovery
were deliberately blocked. It completed with exact two-qubit X counts (1024
shots), demonstrating that explicit credentials alone cover submission, polling
and result retrieval. This remains a small correctness check.
