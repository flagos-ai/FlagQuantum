# Runtime shard 67 on the qualified CPU pool

On 2026-12-28, GitHub reported the dedicated BW14 CPU05 runner offline.
Runtime shard 67 waited over five hours on both #1650 and #1669. Use
the existing qualified pool for that shard, keeping hosted bucket 1,
the locked image, recipient qualification and all result checks.

Run `python -m pytest -q tests/unit/test_cpu_runner_routing.py tests/unit/test_github_hosted_capacity_policy.py`.
The matrix must still cover 128 shards, with 68 pooled routes and 60
distinct qualified fixed destinations. Verify runner health and image
qualification before restoring a dedicated assignment.
