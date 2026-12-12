# PR checks and main acceptance

## Current policy

Pull requests targeting any branch use the complete changed-file list.
Ordinary code PRs run source hygiene, smoke and package acceptance, changed CPU
test files, and affected domain contracts. The 50-job budget includes the main
CI workflow and its companion checks. Relevant changes select SDK, distributed,
rendering, QEC, or GPU checks. Prose-only PRs run source hygiene and style
checks. Shared IR and public entry points, infrastructure, unresolvable scope,
and plans that need the full matrix use expanded validation. `CI complete`
checks every selected dependency and rejects failures, cancellations, missing
results, and unexpected jobs.

Main protection requires the GitHub Actions `CI complete` check, including for
administrators. This change does not modify live branch protection; the current
required-check configuration does not enforce a fresh base. Review approval count remains zero for the
current administrator-driven workflow. Force pushes and branch deletion remain
prohibited. The merge queue is not required. When ordinary auto-merge is enabled,
a specifically authorized PR merges after its required checks succeed.

If another PR advances `main`, update the branch and validate that new integration
before merging. A single administrator can still have concurrent PRs. New
pushes to one PR cancel its obsolete run.

## Workflow ownership

- `ci.yml`: selective pull-request CI, daily CPU regressions, and the weekly
  compatibility matrix. Manual dispatch and `ci:run-full-test-suite` select the
  full CI graph. `cpu-nightly.yml` runs the complete CPU-safe tier daily.
- `pre-commit.yaml`: manual source-hygiene diagnostics. Both it and the CI job use
  `.github/actions/source-hygiene`, so there is one implementation of the hooks.
- `local-gpu.yml`: an automatic GPU workflow for code, tests, CI, and environment
  changes, plus weekly and manual runs. Prose-only PRs do not allocate GPU jobs.
- `main-smoke.yml`: a small acceptance job for every main push. It builds and
  inspects a CPU wheel, installs it into a private environment, verifies that the
  import comes from that environment and the native extension loads, then runs
  the existing minimal circuit and autograd smoke tests outside the source tree.
  Changes to this workflow or its smoke tests also validate the job on the PR.
- Weekly hardware workflows exercise provisioned accelerator and multi-node
  tracks. Dedicated release and hardware campaigns retain manual entry points.

Ordinary PR quality checks have four dedicated hosted concurrency groups.
The other hosted jobs share the eight existing groups. Self-hosted CPU capacity remains
bounded by provisioned runners rather than a workflow parallelism cap. Device
locks protect shared hardware measurements. A runner may be idle after all
eligible jobs have started or completed; tasks are not automatically subdivided.

## Historical settings migration

1. Validate the workflow diff and aggregate failure cases. Run full PR CI and the
   new installed-wheel smoke job on the candidate revision.
2. Read and save the live branch protection, ruleset and queued PR identities.
   Preserve unrelated protection fields and concurrent changes.
3. After candidate checks succeed, replace the classic required contexts with
   GitHub Actions `CI complete`, keeping strict checks and administrator
   enforcement. The existing ruleset already requires that aggregate.
4. Remove only the merge-queue rule from the existing ruleset, preserving its
   strict aggregate requirement and empty bypass list. The reviewed target
   configuration is `tools/ci/pr-gate-main.json`; update the existing ruleset instead
   of creating a second rule authority.
5. Enable ordinary repository auto-merge. Preserve merge authorization for
   existing queued PRs when converting them to ordinary auto-merge; do not enable
   it on unrelated PRs.
6. Merge the CI change through the protected PR flow, without administrator
   bypass. Verify its main acceptance run. Record remote settings and run URLs.

The prior queue rollout used one build at a time and repeated full validation on
PR, merge-group and main-push events. Historical run links remain in the PRs;
this document describes the replacement policy rather than activating settings
merely by being checked into the repository.

## Contributor commands

After a PR has merge authorization:

```bash
PR=123  # replace with the authorized pull request
gh pr checks "$PR" --required
HEAD=$(gh pr view "$PR" --json headRefOid --jq .headRefOid)
gh pr merge "$PR" --auto --merge --match-head-commit "$HEAD"
```

Expected: required checks remain enforced. A failing check blocks the merge.
Update stale branches before integration; freshness enforcement depends on the
repository protection settings.

For an explicit full validation of the current default branch or a release
candidate:

```bash
gh workflow run ci.yml --repo flagos-ai/FlagQuantum --ref main
```

Expected: the complete CI matrix runs independently of the selective PR plan.
Weekly CI also starts that matrix automatically.
