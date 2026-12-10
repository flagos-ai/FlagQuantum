# PR checks and main acceptance

## Current policy

Pull requests targeting `main` or a `refactor/qec-restructure-*` stack base use a
changed-file plan. Ordinary code PRs run source preparation, quality checks, the
Python 3.12 core suite, and package acceptance. Shared runtime and boundary
changes add the relevant integration, distributed, SDK, reference, rendering,
and QEC checks. Documentation-only PRs keep only source preparation and style
validation. Unknown, incomplete, or non-PR scopes conservatively select the full
graph. `CI complete` verifies that every selected job succeeds and every
unselected job is intentionally skipped; a failed, cancelled, missing, or
unexpectedly running dependency fails the aggregate.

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

- `ci.yml`: selective main/QEC-stack pull-request CI, a full nightly run, and
  manual full validation. It has no `push` or `merge_group` trigger. Test
  selections and thresholds are unchanged for every job that runs.
- `pre-commit.yaml`: manual source-hygiene diagnostics. Both it and the CI job use
  `.github/actions/source-hygiene`, so there is one implementation of the hooks.
- `local-gpu.yml`: an automatic GPU workflow for code, tests, CI, and environment
  changes, plus manual dispatch. Prose-only changes do not allocate GPU jobs.
  Branch pushes and queue refs do not create duplicate hardware workflows.
- `main-smoke.yml`: a small acceptance job for every main push. It builds and
  inspects a CPU wheel, installs it into a private environment, verifies that the
  import comes from that environment and the native extension loads, then runs
  the existing minimal circuit and autograd smoke tests outside the source tree.
  Changes to this workflow or its smoke tests also validate the job on the PR.
- Existing scheduled hardware and release workflows keep their validation.
  Manual full CI retains the non-PR interpreter and slow-coverage selections.

Hosted jobs retain their capacity buckets. Self-hosted CPU capacity remains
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

Expected: the complete matrix runs independently of the selective PR plan. The
nightly schedule provides the same full graph automatically.
The FlagQuantum SDK workflow and public APIs are unchanged.
