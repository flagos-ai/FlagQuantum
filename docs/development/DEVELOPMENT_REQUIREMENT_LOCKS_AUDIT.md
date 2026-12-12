# Development requirement lock compiler audit

## Complete remaining lock inventory, 2026-12-01

A read-only metadata survey covers every pin in all seven remaining scientific
locks using the actual G2 runner search paths. Exact candidate availability
does not establish which version imports first or a coherent executable environment.

| Profile | Pins | Exact candidate | Missing distribution | Other version only |
| --- | --- | --- | --- | --- |
| dev | 250 | 130 | 71 | 49 |
| docs | 194 | 103 | 54 | 37 |
| format | 168 | 75 | 54 | 39 |
| mypy | 168 | 73 | 55 | 40 |
| pylint | 200 | 99 | 58 | 43 |
| pytest | 182 | 77 | 60 | 45 |
| runtime | 162 | 72 | 53 | 37 |

The formatter and typing locks include the complete runtime dependency input.
Their accepted direct tool witnesses therefore cannot close these environments.
The external receipt g2-full-lock-metadata-audit-20261201.json records source
SHA256 hashes, every candidate package version and unresolved active requirement
edges. These are metadata diagnostics rather than execution certificates.
All seven parents remain open. Scientific installation remains declined.
No packages were installed and no quantum resource or execution claim is added.
The initial publication attempt failed because the filesystem could not create
temporary data or the Git index lock. Existing source and evidence were retained.

## Current container migration disposition — 2026-11-30

Q-0093 and Q-0111 satisfy the approved faithful-migration closure rule after
complete recipe and wrapper review. Their native implementation was published
in e7e5a753d. Earlier open status below records the stricter real-container
certificate requirement before this individual disposition. The unavailable
platform certificate is retained separately from functional migration acceptance.

The complete Dockerfile responsibility map is Python 3.10 base selection,
/pip-compile working directory, owner-supplied pip-tools bootstrap installation,
complete dependency input copy and invocation of the accepted eight-profile
compiler. Native staging additionally supplies existing output pins and only
the four required standard-library helper modules and initializer. The original
shell responsibility map is build, acquire container identity, copy all eight
environment files from /pip-compile/envs, and remove the container with volumes.
Each role has an authoritative owner in requirement_lock_container.py.

Current source/native subprocess replacement and actual offline pip-compile
regression passes all 53 cases without skips in 17.38 seconds. It verifies both
frozen source blobs, command order, all eight outputs, staging cleanup, repeated
equal-content publication, build/create/copy/removal failures, absent bootstrap
and incomplete exports. Strict typing passes the three complete container,
compiler and container-test files. The first command used a nonexistent test
filename and collected zero cases; only the corrected run supplies evidence.
Existing process/file ownership and architecture/IR/API evidence is reused.

Read-only Docker inspection again reports client 29.6.2 on darwin/arm64, context
desktop-linux, Server null and no daemon at the configured desktop socket. No
daemon was started, image pulled or scientific dependency installed. Linux
Python 3.10 image execution, package resolution and real export remain missing
platform certificates. The separate scientific declaration/lock parents remain
open. There is no claim of Linux runtime, scientific lock or performance parity.

Native removal in finally after copy/read failure intentionally improves the
original copy-failure leak. Publication can still leave a prefix on a filesystem
write error; complete rerun is supported. Concurrency requires distinct image
tags. These explicit adaptations are preserved, not represented as identical
source failure behavior. Quantum primitives, amplitudes and work registers do
not apply to these development process modules.

## Complete source and ownership

Q-0099 and Q-0107 cover the complete pip-tools input declaration and its
seven-package frozen environment. Q-0112 is the complete `dev_tools/requirements/re-pip-compile.sh` from Qualtran
v0.7.0 `bcb17bb25360ed68ce3bc084645db3e929799389`. The test checks the unmodified
file against its original inventory blob. The native orchestration owner is
`tools/development/requirement_locks.py`. Existing process and equal-content
file helpers own subprocess execution and output writing.

The command accepts an explicit owner-supplied directory containing `deps/`
requirement inputs and an explicit output directory. It compiles the full dev
environment first. Runtime, format, pylint, pytest, mypy, docs and pip-tools
then compile in original order with the dev lock as a constraint. All eight
input lists and arguments match the complete original shell invocation.
The supplied directory defines that environment's dependency policy. The root
`pyproject.toml` retains native build, runtime and optional-extra authority.

Run `python -m tools.development.requirement_locks --source-root /path/to/requirements --output /path/to/locks --pip-compile /path/to/installed/pip-compile`.
The supplied `deps` directory must contain the original eight profile filenames.
Relative requirement/constraint includes within that copied tree retain their
meaning. Absolute external includes remain the author's responsibility. The
staged invocation uses explicit profile paths and does not inherit configuration
from the source directory's ancestors. This is an explicit native scope choice.

## Actual compiler and dependency boundary

The isolated optional acceptance environment uses pip-tools 7.5.2, build 1.3.0,
click 8.3.1, packaging 25.0, pyproject-hooks 1.2.0, tomli 2.3.0 and wheel 0.45.1
from the complete frozen pip-tools lock. Pip 25.3 and setuptools 80.9.0 are
explicit bootstrap choices because the original lock omits these unsafe pins.
Python is 3.12.14; the original generated lock header describes Python 3.10.
This acceptance does not claim platform-independent lock resolution.

These are external development tools installed into an isolated directory.
No framework runtime dependency or second production manifest is introduced.
The external dependency receipt records exact metadata, bundled license-file
hashes, frozen lock hash and the fixture wheel hash. Pip-tools and click retain
BSD notices. Build, pyproject-hooks, tomli, wheel, pip and setuptools retain
MIT notices. Packaging retains its Apache-2.0/BSD-2-Clause terms. Pip's bundled
third-party license files remain present and hash-recorded. Tool replacement
uses the installed executable argument and the same command/output contract.
Removal requires deleting this optional compiler and its documentation.

Both unchanged source and native module CLI execute actual pip-compile over
an offline local wheel with the same exact pins. A nested relative include is
resolved by both. All eight generated lock files are byte-identical. A second
native invocation seeds existing output pins into resolution and preserves
unchanged output timestamps. Only the fixture dependency is resolved in this
comparison. The full scientific dependency lock parents remain separately open.

## Failure and publication semantics

The source stops at the first failing pip-compile and can leave earlier output
locks updated. Every one of its eight failure positions is exercised unchanged.
Native compilation occurs in a temporary input/output tree. All results are
read before publication, so compiler failures, timeouts and missing generated
outputs leave the destination untouched. The temporary directory is cleaned.
Each compiler subprocess has an explicit 1,200-second bound.

Existing destination profile locks seed each staged output. This preserves the
source resolver's reuse of existing pins. Unrelated destination files remain
present. The accepted WriteIfDifferent helper publishes each changed profile
and preserves equal-file timestamps. It uses ordinary writes. A filesystem
write failure can leave a prefix of updated outputs; callers may rerun the
complete command. This is not a multi-file filesystem transaction.

## Acceptance and remaining scope

Source/default arguments, eight actual compiler outputs, nested includes,
all source/native failure positions, timeout cleanup, missing inputs/output,
existing-pin seeding, equal-content timestamps and actual CLI are covered by
`tests/unit/test_development_requirement_locks.py`. The concentrated batch
passes 350 cases with zero skips and 36 existing warnings. Final focused
acceptance passes 23 cases, including the later full-tool metadata and
patch-version counterexample. Strict typing passes both changed Python files;
Black, Ruff, Integration scope, architecture, IR, API and diff checks pass.

The compiler emits no quantum primitives and owns no state, measurements or
work registers. These resource categories do not apply. Classical resolution
and output-file counts remain separate from quantum resource estimates.

Q-0099/Q-0107 are accepted through the complete seven-pin installed environment,
all package requirement checks for Python 3.10.19/3.12.14 marker environments and actual
pip-compile execution. The marker checks are metadata checks; actual execution
uses Python 3.12.14. Build 1.3.0 requires importlib-metadata on Python
patch versions before 3.10.2; the original pip-tools lock omits that dependency.
The test preserves this exact patch-level counterexample and makes no claim
for Python 3.10.0/3.10.1 lock completeness. Q-0093 Dockerfile, Q-0111 container wrapper and the remaining
Q-0094 through Q-0110 dependency declarations/locks remain open for their own
full ownership and platform acceptance. This command's working fixture does not close those
parents. Current full-suite timeout, Algorithms NumPy ownership, copyright
order interaction and pending Proposals 116/117/118 remain tracked separately.
Q-0039 remains open pending actual-browser review after the local-URL policy
refusal.

## Subsequent complete direct inputs

Q-0095, Q-0096 and Q-0097 have since closed their complete documentation,
formatter and typing declarations through their owner audits. Q-0098 closes
its five-entry packaging declaration through
[the packaging audit](PACKAGING_DEPENDENCY_INPUT_AUDIT.md), actual native sdist,
fixture wheel, isolated interpreter and existing protobuf execution. These direct
input acceptances preserve the separate full scientific lock boundaries above.

## Container build and export owners (2026-11-29)

The complete Q-0093 Dockerfile and Q-0111 shell wrapper now have native owners:
`tools/development/requirement-locks.Dockerfile` and
`tools/development/requirement_lock_container.py`. The recipe retains Python
3.10, `/pip-compile`, installation from the owner's exact pip-tools lock and
all dependency inputs. It runs the already accepted native eight-profile lock
compiler instead of a second copied shell implementation. Only its four
standard-library helper modules and package initializer enter the staged image.
Framework packages and scientific numerical execution are not copied.

The wrapper retains build, create, copy `/pip-compile/envs`, and remove-with-volume
order. The native image tag belongs to FlagQuantum. Inputs are explicit, with
MSB order, quantum outputs and work ownership inapplicable to this development
process. The destination receives all eight exported locks through the existing
equal-content writer. It receives nothing on build/create/copy/missing-output
failure. A failure while publishing destination files may still leave a prefix,
as in the native non-container compiler. Existing source locks seed the image;
this tool does not rewrite the native framework dependency manifest.

The original shell stops without removal when copy fails. Native removal runs
in a finally block once a valid container identity exists; cleanup failure is
reported and prevents publication. Build/create/copy/removal are bounded by
1200/60/120/60 seconds. Temporary build context and copied exports are scoped.
Images remain in the daemon cache, as with the source. Concurrent builds using
the same image tag are not claimed safe; callers can select distinct tags.
No daemon is started by this command.

An actual subprocess replacement CLI executes both the unchanged original shell
and native wrapper, verifying the same four command roles, container export path
and resulting eight files. Native failure injection covers each command, absent
exported files, missing bootstrap, destination preservation and unchanged-file
timestamps. This is command/ownership evidence, not real container execution.
Original recipe and shell blobs are independently checked against inventory.

The host has Docker client 29.6.2, but the read-only version check outside the
sandbox reports no running daemon at the configured desktop socket. No image
was pulled and no container was built. Python 3.10 image installation,
full scientific lock resolution and Linux container runtime remain unverified
certificates. Q-0093/Q-0111 remain open pending complete platform acceptance;
this implementation does not close the separately inventoried dependency locks.
No quantum primitives, measurements, workspace or quantum resource model are
introduced. Existing circuit.append(op) behavior is unaffected.

The current local batch passes 53 container/lock/process/file tests without skips,
strict typing for both new Python files, Black, Ruff, Integration scope,
architecture boundaries, internal IR and whitespace checks. The first typing
invocation needed explicit namespace-package bases; the final strict invocation
uses `--explicit-package-bases` without ignoring errors. Q-0093 and Q-0111 remain
open pending actual container/platform evidence, despite the completed native
implementation. The denied heavy dependency installation is not retried.
