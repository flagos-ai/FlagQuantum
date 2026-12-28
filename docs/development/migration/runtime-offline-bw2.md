# Route six offline CPU slots through the qualified pool

On 2026-12-28 GitHub reported six offline workers on fq-bw1100-2. The
runtime jobs for PR #1595 waited on their unique labels after the other
CPU runtime jobs had finished. Use the same qualified pool already serving
the other unavailable slots.

| Runtime shard | Previous CPU slot |
| --- | --- |
| 31 | 14 |
| 79 | 06 |
| 87 | 07 |
| 103 | 09 |
| 111 | 10 |
| 127 | 12 |

All six jobs still require the locked image and recipient qualification.
Keep every test selection, worker budget, hosted bucket and result gate.
The 128 shards now use 67 pooled routes and 61 distinct fixed routes.
Check the entire matrix with
`python -m pytest tests/unit/test_cpu_runner_routing.py tests/unit/test_github_hosted_capacity_policy.py`.
If dedicated capacity returns, verify runner health and image qualification
before restoring fixed assignments.
